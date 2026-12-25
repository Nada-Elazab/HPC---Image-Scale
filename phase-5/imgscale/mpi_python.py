# MPI done in Python with mpi4py.
#
# Same steps as main() in scale_mpi.c, but Scatterv / Gatherv are called
# from Python. Each process then calls a C function to scale its own rows:
#
#   mpi          -> scale_rows           (from scale_mpi.c)
#   mpi-omp      -> scale_rows_omp       (from scale_mpi_omp.c)
#   mpi-omp-cuda -> scale_rows_cuda_omp  (from scale_mpi_omp_cuda.cu)

import ctypes

import numpy as np
from mpi4py import MPI

from .lib import CHANNELS, check, lib, new_size


def get_rows(rank, size, height, new_height, scale):
    # Same calculation as the C code (scaleFactor is a float there)
    scale = np.float32(scale)

    output_start = rank * new_height // size
    output_end = (rank + 1) * new_height // size

    input_start = int(np.float32(output_start) / scale)
    input_end = int(np.float32(output_end) / scale)

    if input_end > height:
        input_end = height

    return output_start, output_end, input_start, input_end


def scale_mpi_python(image, scale, version="mpi", threads=0, comm=None):
    if comm is None:
        comm = MPI.COMM_WORLD

    rank = comm.Get_rank()
    size = comm.Get_size()

    # 1. Broadcast image dimensions
    if rank == 0:
        height, width = image.shape[:2]
    else:
        width = height = None

    width, height = comm.bcast((width, height), root=0)
    new_width, new_height = new_size(width, height, scale)

    # Select a GPU for each process (before timing, like the C version)
    if version == "mpi-omp-cuda":
        local_comm = comm.Split_type(MPI.COMM_TYPE_SHARED)
        local_rank = local_comm.Get_rank()
        local_comm.Free()

        check(lib.select_gpu(local_rank), "select_gpu")

    # 2. Rows of this process
    output_start, output_end, input_start, input_end = get_rows(
        rank, size, height, new_height, scale)

    local_output_rows = output_end - output_start
    local_input_rows = input_end - input_start

    # 3. Prepare Scatterv and Gatherv information
    input_counts = []
    input_displs = []
    output_counts = []
    output_displs = []

    for p in range(size):
        first_output, last_output, first_input, last_input = get_rows(
            p, size, height, new_height, scale)

        input_counts.append((last_input - first_input) * width * CHANNELS)
        input_displs.append(first_input * width * CHANNELS)

        output_counts.append((last_output - first_output) * new_width * CHANNELS)
        output_displs.append(first_output * new_width * CHANNELS)

    # 4. Allocate local buffers
    local_input = np.empty(max(local_input_rows, 1) * width * CHANNELS, dtype=np.uint8)
    local_output = np.empty(max(local_output_rows, 1) * new_width * CHANNELS, dtype=np.uint8)

    output = None
    send_buffer = None
    recv_buffer = None

    if rank == 0:
        output = np.empty((new_height, new_width, CHANNELS), dtype=np.uint8)
        send_buffer = [image, input_counts, input_displs, MPI.UNSIGNED_CHAR]
        recv_buffer = [output, output_counts, output_displs, MPI.UNSIGNED_CHAR]

    # 5. Start timing
    comm.Barrier()
    total_start = MPI.Wtime()

    # 6. Scatter only the required input rows
    comm.Scatterv(send_buffer,
                  [local_input, local_input_rows * width * CHANNELS, MPI.UNSIGNED_CHAR],
                  root=0)

    # 7. Scale assigned output rows in C
    compute_time = ctypes.c_double()

    if version == "mpi":
        result = lib.scale_rows(local_input, local_output, width, height, scale,
                                output_start, output_end, input_start,
                                compute_time)
    elif version == "mpi-omp":
        result = lib.scale_rows_omp(local_input, local_output, width, height, scale,
                                    output_start, output_end, input_start,
                                    threads, compute_time)
    elif version == "mpi-omp-cuda":
        result = lib.scale_rows_cuda_omp(local_input, local_output, width, height, scale,
                                         output_start, output_end, input_start,
                                         local_input_rows, threads, compute_time)
    else:
        raise ValueError(f"unknown version: {version}")

    if result != 0:
        print(f"Rank {rank}: scaling failed")
        comm.Abort(1)

    # 8. Gather output rows
    comm.Gatherv([local_output, local_output_rows * new_width * CHANNELS, MPI.UNSIGNED_CHAR],
                 recv_buffer,
                 root=0)

    total_time = MPI.Wtime() - total_start

    # 9. Get maximum execution times
    max_compute_time = comm.reduce(compute_time.value, op=MPI.MAX, root=0)
    max_total_time = comm.reduce(total_time, op=MPI.MAX, root=0)

    if rank == 0:
        return output, max_compute_time, max_total_time

    return None, compute_time.value, total_time
