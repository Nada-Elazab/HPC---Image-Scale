# Phase 5 - Python app using the C library

In this phase the C code from the previous phases is built as a shared library
(`libimgscale.so`), and a Python command-line app calls its functions with `ctypes`.

Python only reads and saves the image; all the scaling is done by the C/CUDA code.

## Files

```
csrc/                        the library (each file comes from the version with the same name)
  imgscale.h                 function declarations
  scale_seq.c                scale_seq
  scale_mpi.c                scale_mpi, scale_rows
  scale_mpi_omp.c            scale_mpi_omp, scale_rows_omp, scale_omp
  scale_cuda.cu              scale_cuda
  scale_cuda_sharedmem.cu    scale_cuda_shared
  scale_mpi_omp_cuda.cu      scale_mpi_omp_cuda, scale_rows_cuda_omp, select_gpu
imgscale/
  lib.py                     loads the library and wraps each C function
  mpi_python.py              MPI version where mpi4py does Scatterv / Gatherv
shrink.py                    the app
benchmark.py                 runs all versions and compares the times
test_imgscale.py             checks the output of every version
```

The `scaleImage` functions and CUDA kernels are the same as in the original
files. The `main()` of each version became a library function: reading and
writing the image was removed, and the image buffers are passed in from Python.

## Build

```bash
make           # needs mpicc and nvcc
make CUDA=0    # on a machine without a GPU

pip install numpy Pillow
pip install --no-binary mpi4py mpi4py
```

mpi4py has to be built with the same MPI as `mpicc`. The C MPI functions get
mpi4py's communicator with `comm.py2f()` and convert it back with
`MPI_Comm_f2c`, so both sides must use the same MPI library.

## Run

```bash
python3 shrink.py ../input.png -o output.png                  # sequential
python3 shrink.py ../input.png -v omp -t 4                    # OpenMP
python3 shrink.py ../input.png -v cuda
python3 shrink.py ../input.png -v cuda-shared

mpirun --oversubscribe -np 4 python3 shrink.py ../input.png -v mpi --mpi c
mpirun --oversubscribe -np 4 python3 shrink.py ../input.png -v mpi --mpi python
mpirun --oversubscribe -np 2 python3 shrink.py ../input.png -v mpi-omp -t 2 --mpi c
mpirun --oversubscribe -np 2 python3 shrink.py ../input.png -v mpi-omp-cuda -t 2 --mpi python
```

## Two ways to do MPI

**MPI in C (`--mpi c`)**: Python calls `scale_mpi` / `scale_mpi_omp` /
`scale_mpi_omp_cuda` once on every process. The C function does the
Scatterv, the scaling and the Gatherv, the same as the old `main()`.

**MPI in Python (`--mpi python`)**: `mpi_python.py` does the same steps
with mpi4py. Each process only calls C to scale its own rows (`scale_rows`,
`scale_rows_omp`, `scale_rows_cuda_omp`).

Both split the rows the same way and time the same part (Scatterv to
Gatherv), so `benchmark.py` can compare them.

Note: for `mpi-omp-cuda` in Python, the GPU memory is allocated inside
`scale_rows_cuda_omp`, so its total time also includes `cudaMalloc`.

## Tests and benchmark

```bash
python3 test_imgscale.py
mpirun --oversubscribe -np 3 python3 test_imgscale.py --mpi
python3 benchmark.py ../input.png --runs 5
```
