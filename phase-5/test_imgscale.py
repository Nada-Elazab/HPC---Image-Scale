# Checks that every version gives the same image as a simple numpy implementation.
#
#   python3 test_imgscale.py
#   mpirun --oversubscribe -np 3 python3 test_imgscale.py --mpi

import sys

import numpy as np

import imgscale

SCALES = [0.1, 0.37, 0.5, 1.0]


def numpy_scale(image, scale):
    # Box filter written with numpy, used as the expected result
    height, width = image.shape[:2]
    new_width, new_height = imgscale.new_size(width, height, scale)
    s = np.float32(scale)

    output = np.zeros((new_height, new_width, 4), dtype=np.uint8)

    for y in range(new_height):
        start_y = int(np.float32(y) / s)
        end_y = min(int(np.float32(y + 1) / s), height)

        for x in range(new_width):
            start_x = int(np.float32(x) / s)
            end_x = min(int(np.float32(x + 1) / s), width)

            block = image[start_y:end_y, start_x:end_x].astype(np.uint32)
            output[y, x] = block.sum(axis=(0, 1)) // (block.shape[0] * block.shape[1])

    return output


def test_image():
    # odd size so the rows don't divide evenly between processes
    rng = np.random.default_rng(1)
    return rng.integers(0, 256, size=(157, 203, 4), dtype=np.uint8)


def check(name, output, expected):
    ok = np.array_equal(output, expected)
    print(("PASS  " if ok else "FAIL  ") + name)
    return ok


def run_tests():
    image = test_image()
    passed = True

    for scale in SCALES:
        expected = numpy_scale(image, scale)

        passed &= check(f"seq, scale {scale}", imgscale.scale_seq(image, scale)[0], expected)

        for threads in [1, 3, 8]:
            output = imgscale.scale_omp(image, scale, threads)[0]
            passed &= check(f"omp {threads} threads, scale {scale}", output, expected)

        if imgscale.HAS_CUDA:
            passed &= check(f"cuda, scale {scale}", imgscale.scale_cuda(image, scale)[0], expected)
            passed &= check(f"cuda-shared, scale {scale}",
                            imgscale.scale_cuda_shared(image, scale)[0], expected)

    return passed


def run_mpi_tests():
    from mpi4py import MPI
    from imgscale.mpi_python import scale_mpi_python

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    image = test_image() if rank == 0 else None
    versions = ["mpi", "mpi-omp"] + (["mpi-omp-cuda"] if imgscale.HAS_CUDA else [])
    passed = True

    for scale in SCALES:
        expected = numpy_scale(image, scale) if rank == 0 else None

        for version in versions:
            c_output = imgscale.scale_mpi_c(image, scale, version, 2)[0]
            py_output = scale_mpi_python(image, scale, version, 2)[0]

            if rank == 0:
                passed &= check(f"{version} (C) {size} processes, scale {scale}",
                                c_output, expected)
                passed &= check(f"{version} (Python) {size} processes, scale {scale}",
                                py_output, expected)

    return comm.bcast(passed, root=0)


if __name__ == "__main__":
    if "--mpi" in sys.argv:
        passed = run_mpi_tests()
    else:
        passed = run_tests()

    if passed:
        print("All tests passed")
    else:
        print("Some tests FAILED")

    sys.exit(0 if passed else 1)
