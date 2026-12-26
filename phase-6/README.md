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

Linux, Open MPI, NVIDIA GPU. All 633 tests passed:

| Program | Passed |
|---|---|
| `scale_seq` | 255 of 255 |
| `scale_mpi` | 72 of 72 |
| `scale_mpi_omp` | 93 of 93 |
| `scale_cuda` | 58 of 58 |
| `scale_cuda_sharedmem` | 58 of 58 |
| `scale_mpi_omp_cuda` | 97 of 97 |

**Known problem, cause not found:** `scale_mpi_omp_cuda` gets stuck on large
images with 2 or 4 ranks and a GPU share of 90 or 100. It finished with 1 rank,
and once with 2 ranks and a share of 50. The tests above used images up to
240x160 and did not show it, so a 2000x2000 case was added afterwards. That
case has not been run yet.

`make sanitize` and `make emulate` have not been reported from Linux. An early
build of `scale_seq` ran under AddressSanitizer and UBSan on Windows with no reports.

First measurements are in `bench/results.md`. The machine's speed changed during
that run, so they are not final.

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
