# Python wrappers for the C functions in build/libimgscale.so
#
# Every scale_* function takes an RGBA image as a numpy array (height, width, 4)
# and returns (output_image, compute_time, total_time) in seconds.

import ctypes
import os

import numpy as np
from PIL import Image

CHANNELS = 4

LIB_PATH = os.path.join(os.path.dirname(__file__), "..", "build", "libimgscale.so")

if not os.path.exists(LIB_PATH):
    raise ImportError(f"{LIB_PATH} not found, run 'make' in the phase-5 folder first")

# RTLD_GLOBAL: the library and mpi4py must share the same MPI symbols
lib = ctypes.CDLL(LIB_PATH, mode=ctypes.RTLD_GLOBAL)

# C types used in the function declarations
image_t = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
int_t = ctypes.c_int
float_t = ctypes.c_float
time_t = ctypes.POINTER(ctypes.c_double)

lib.scale_seq.argtypes = [image_t, image_t, int_t, int_t, float_t, time_t]
lib.scale_omp.argtypes = [image_t, image_t, int_t, int_t, float_t, int_t, time_t]

lib.scale_rows.argtypes = [image_t, image_t, int_t, int_t, float_t,
                           int_t, int_t, int_t, time_t]
lib.scale_rows_omp.argtypes = [image_t, image_t, int_t, int_t, float_t,
                               int_t, int_t, int_t, int_t, time_t]

lib.scale_mpi.argtypes = [image_t, image_t, int_t, int_t, float_t,
                          int_t, time_t, time_t]
lib.scale_mpi_omp.argtypes = [image_t, image_t, int_t, int_t, float_t,
                              int_t, int_t, time_t, time_t]

# The CUDA functions are missing if the library was built with "make CUDA=0"
HAS_CUDA = hasattr(lib, "scale_cuda")

if HAS_CUDA:
    lib.scale_cuda.argtypes = [image_t, image_t, int_t, int_t, float_t, time_t, time_t]
    lib.scale_cuda_shared.argtypes = [image_t, image_t, int_t, int_t, float_t, time_t, time_t]
    lib.select_gpu.argtypes = [int_t]
    lib.scale_rows_cuda_omp.argtypes = [image_t, image_t, int_t, int_t, float_t,
                                        int_t, int_t, int_t, int_t, int_t, time_t]
    lib.scale_mpi_omp_cuda.argtypes = [image_t, image_t, int_t, int_t, float_t,
                                       int_t, int_t, time_t, time_t]


def check(result, name):
    if result != 0:
        raise RuntimeError(f"{name} failed")


def load_image(path):
    with Image.open(path) as img:
        return np.ascontiguousarray(img.convert("RGBA"), dtype=np.uint8)


def save_image(image, path):
    Image.fromarray(image, "RGBA").save(path)


def new_size(width, height, scale):
    # Same as (int)(width * scaleFactor) in C, where scaleFactor is a float
    scale = np.float32(scale)
    return int(np.float32(width) * scale), int(np.float32(height) * scale)


def empty_output(width, height, scale):
    new_width, new_height = new_size(width, height, scale)
    return np.empty((new_height, new_width, CHANNELS), dtype=np.uint8)


# ---------- one process ----------

def scale_seq(image, scale):
    height, width = image.shape[:2]
    output = empty_output(width, height, scale)
    time = ctypes.c_double()

    check(lib.scale_seq(image, output, width, height, scale, time), "scale_seq")

    return output, time.value, time.value


def scale_omp(image, scale, threads=0):
    height, width = image.shape[:2]
    output = empty_output(width, height, scale)
    time = ctypes.c_double()

    check(lib.scale_omp(image, output, width, height, scale, threads, time), "scale_omp")

    return output, time.value, time.value


def scale_cuda(image, scale):
    height, width = image.shape[:2]
    output = empty_output(width, height, scale)
    kernel_time, total_time = ctypes.c_double(), ctypes.c_double()

    check(lib.scale_cuda(image, output, width, height, scale, kernel_time, total_time),
          "scale_cuda")

    return output, kernel_time.value, total_time.value


def scale_cuda_shared(image, scale):
    height, width = image.shape[:2]
    output = empty_output(width, height, scale)
    kernel_time, total_time = ctypes.c_double(), ctypes.c_double()

    check(lib.scale_cuda_shared(image, output, width, height, scale, kernel_time, total_time),
          "scale_cuda_shared")

    return output, kernel_time.value, total_time.value


# ---------- MPI done inside C ----------
# Must be called by all processes. Only rank 0 passes the image and gets the output.

def scale_mpi_c(image, scale, version="mpi", threads=0, comm=None):
    from mpi4py import MPI

    if comm is None:
        comm = MPI.COMM_WORLD

    if comm.Get_rank() == 0:
        height, width = image.shape[:2]
        output = empty_output(width, height, scale)
    else:
        # other ranks don't use these buffers, C only reads them on rank 0
        image = np.empty(0, dtype=np.uint8)
        output = np.empty(0, dtype=np.uint8)
        width = height = 0

    compute_time, total_time = ctypes.c_double(), ctypes.c_double()
    comm_handle = comm.py2f()

    if version == "mpi":
        result = lib.scale_mpi(image, output, width, height, scale,
                               comm_handle, compute_time, total_time)
    elif version == "mpi-omp":
        result = lib.scale_mpi_omp(image, output, width, height, scale,
                                   threads, comm_handle, compute_time, total_time)
    elif version == "mpi-omp-cuda":
        result = lib.scale_mpi_omp_cuda(image, output, width, height, scale,
                                        threads, comm_handle, compute_time, total_time)
    else:
        raise ValueError(f"unknown version: {version}")

    check(result, f"scale_{version.replace('-', '_')}")

    if comm.Get_rank() != 0:
        output = None

    return output, compute_time.value, total_time.value
