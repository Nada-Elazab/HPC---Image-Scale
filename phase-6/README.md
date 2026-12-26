# Phase 6: image shrinking in six versions

Shrinks an image by a scaling factor. All six programs are designed to give
identical pixels; they differ only in how the work is spread.

| Program | Parallelism |
|---|---|
| `scale_seq` | None (baseline) |
| `scale_mpi` | MPI processes |
| `scale_mpi_omp` | MPI processes, each with OpenMP threads |
| `scale_cuda` | GPU, one thread per output pixel |
| `scale_cuda_sharedmem` | GPU, threads share partial sums in `__shared__` memory |
| `scale_mpi_omp_cuda` | MPI processes, each using a GPU and OpenMP threads together |

The design and the reasons behind it are in `PLAN.md`; how it was built is in `AI_LOG.md`.

## Build and test on Linux

    sudo apt install build-essential openmpi-bin libopenmpi-dev
    pip install -r requirements.txt
    make            # builds what the installed compilers allow
    make test
    make sanitize   # memory and undefined-behaviour checks on scale_seq
    make bench      # ../input.png at factor 10, as in phase 5; writes bench/results.md
    make bench-full # more sizes and factors, takes much longer

The CUDA versions also need the NVIDIA driver and CUDA toolkit (`nvcc`).
Without a GPU, `make emulate` runs the CUDA kernels on CPU threads to check
their logic (needs g++ 11 or newer). That does not replace a test on a GPU.

When running as root, as in containers or Colab, Open MPI needs:

    export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1

`--oversubscribe` and `--bind-to none` are Open MPI options. With MPICH use
`make test MPIRUN="mpirun -np"`.

## Run

    build/scale_seq ../input.png out.png 10
    mpirun -np 4 build/scale_mpi ../input.png out.png 10
    mpirun --bind-to none -np 2 build/scale_mpi_omp ../input.png out.png 10 --threads 4
    build/scale_cuda ../input.png out.png 10
    build/scale_cuda_sharedmem ../input.png out.png 10
    mpirun --bind-to none -np 1 build/scale_mpi_omp_cuda ../input.png out.png 10 --threads 4 --gpu-share 90

`--bind-to none` matters: Open MPI may otherwise keep all threads of a rank on one core.

- **Factor:** any number of 1 or more. `10` turns 4000x4000 into 400x400.
- **Input:** JPEG, PNG, BMP, TGA, GIF (first frame), PSD, PNM.
- **Output:** `.png`, `.jpg`, `.jpeg`, `.bmp`, `.tga`.

| Option | Programs | Meaning |
|---|---|---|
| `--threads N` | `scale_mpi_omp`, `scale_mpi_omp_cuda` | Threads per rank. Default: `OMP_NUM_THREADS`, else cores divided by ranks |
| `--gpu-share P` | `scale_mpi_omp_cuda` | Percent of rows on the GPU. 0 needs no GPU. Default 90 |
| `--gpu-rows N` | CUDA programs | Most output rows per GPU band. Default: as many as fit |

| Exit code | Meaning |
|---|---|
| 0 | Success |
| 2 | Wrong arguments |
| 3 | Input or output file problem |
| 4 | Image too large, or out of memory |
| 5 | No usable GPU, or a GPU error |

## Reading the times

Each run prints load, setup, transfer, compute, save and total seconds.

- `transfer` is MPI communication or GPU copies; `setup` is GPU start-up.
- MPI programs report the slowest rank for each stage.
- In `scale_mpi_omp_cuda`, GPU copies overlap with CPU work and count as compute.
- Loading and saving run on one thread, so they limit the total speedup.

## Test status

Development was on a Windows laptop without a GPU. **Nothing has been run on
Linux yet**, including this Makefile.

| Part | Status |
|---|---|
| `scale_seq` | 255 of 255 tests passed (Windows, MSVC) |
| `scale_mpi` | 72 of 73 passed (Windows, Intel MPI); see below |
| `scale_mpi_omp` | 93 of 94 passed (Windows, Intel MPI); see below |
| The three CUDA programs | Compile with nvcc 13.5; **never run** |
| Makefile, `make emulate`, `bench/benchmark.py` | **Never run** |
| Speedups | **Not measured** |

The one failure in both MPI programs was the empty-text factor: the program
reported a missing argument, apparently because the MPI launcher dropped it.
That case now runs only for the programs started without MPI.

An earlier build of `scale_seq` also ran under AddressSanitizer and UBSan with
no reports. Two tests failed in that build and were then fixed; the sanitizers
have not been repeated since.

No automatic test covers: running out of memory, one MPI rank failing during
computation, a GPU error during computation, and files over 2 GB.

## Known limits

- WebP, TIFF, HEIC and AVIF are rejected with a message.
- The decoder limits image size, to about 1 GB of pixels for PNG. Output is limited to 1 GB.
- Averaging uses stored sRGB values, not linear light.
- Metadata such as EXIF and colour profiles is not copied. EXIF rotation is applied.
- The default GPU share of 90 is a guess. Use `make bench` to choose a better one.
- With a huge factor, one `scale_cuda` thread reads a very large area. A GPU that
  also drives a display may stop such a long kernel; use `scale_cuda_sharedmem`.
