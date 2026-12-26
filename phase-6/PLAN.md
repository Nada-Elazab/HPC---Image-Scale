# Phase 6 plan: image shrinking, six versions, AI-driven

Status: **implemented**. Changes made along the way are listed in `AI_LOG.md`;
what has and has not been tested is in `README.md`.

This is a new implementation. The existing source code in the repository was not
read; only file names were used, to identify the six versions.

## 1. Goal

Read an image, shrink it by a scaling factor, and write the result, in six
versions that produce **identical pixels** and differ only in how they run.

| # | Program | Parallelism |
|---|---|---|
| 1 | `scale_seq` | None. Baseline for speedup |
| 2 | `scale_mpi` | Processes, distributed memory |
| 3 | `scale_mpi_omp` | MPI processes, each with OpenMP threads |
| 4 | `scale_cuda` | GPU, one thread per output pixel |
| 5 | `scale_cuda_sharedmem` | GPU, threads cooperate through on-chip `__shared__` memory |
| 6 | `scale_mpi_omp_cuda` | MPI across processes, GPU and OpenMP threads inside each |

Out of scope: enlarging, cropping, GUI, animated output.

## 2. Usage

    scale_seq <input> <output> <factor>
    mpirun -np 4 scale_mpi <input> <output> <factor>

- `factor` is how many times smaller the image gets. It can be any number >= 1,
  including fractions: `10` turns 4000x4000 into 400x400, `2.5` gives 1600x1600.
- Output size is `max(1, floor(size / factor + 1e-9))` per side. The tiny term
  stops decimal rounding from losing a pixel (for example 11 / 1.1).
- The output format follows its extension: `.png`, `.jpg`/`.jpeg`, `.bmp`, `.tga`.
- Options: `--threads N` (versions 3, 6), `--gpu-share P` (version 6), `--help`.

Each run prints image sizes and separate times for load, compute, transfer or
communication, save, and total.

## 3. Algorithm: exact area averaging

Each output pixel is the average of the source area it covers, with partly
covered source pixels counted in proportion. No source pixel is skipped, which
avoids the jagged artefacts of picking single pixels.

For source width `W` and output width `w`, multiply all x coordinates by `w`:

- source pixel `i` covers `[i*w, (i+1)*w)`
- output pixel `x` covers `[x*W, (x+1)*W)`

Overlaps are then whole numbers, and the same holds vertically. The weights for
one output pixel always add up to `W*H`, so:

    value = (sum(wx * wy * pixel) + W*H/2) / (W*H)      // 64-bit integers

- **No floating point in pixel maths**, so CPU and GPU results are the same.
- **No overflow:** with transparency the largest sum is about `255*255*W*H`,
  roughly 2^47 at the largest image the loader accepts.
- **Transparency:** colours are weighted by alpha, so invisible pixels do not
  bleed into visible edges. Fully transparent output pixels get colour 0.
- **Factor 1** copies the pixels unchanged.

Averaging is done on stored sRGB values, as many simple resizers do, not in
linear light. This will be documented.

## 4. Structure

    phase-6/
      PLAN.md  README.md  AI_LOG.md  Makefile
      include/  scale_core.h        pixel function, shared by C and CUDA
                app.h  image_io.h  partition.h
      src/      app.c               arguments, errors, timing
                image_io.c          load, save, orientation
                partition.c         which rows each worker owns
                scale_seq.c  scale_mpi.c  scale_mpi_omp.c
                scale_cuda.cu  scale_cuda_sharedmem.cu  scale_mpi_omp_cuda.cu
      third_party/  stb_image.h  stb_image_write.h
      tests/    reference.py  run_tests.py
      bench/    benchmark.py

`scale_core.h` holds the only copy of the pixel maths. The stb headers are
public-domain libraries; fresh upstream copies will be used and their versions
recorded.

## 5. Design of each version

**1. Sequential.** Loop over output pixels and call the shared function.

**2. MPI.** Rank 0 loads the image and gives each rank a block of output rows
plus the source rows it needs. Results return with `MPI_Gatherv`.
With fractional factors, neighbouring ranks need the same boundary source row.
`MPI_Scatterv` forbids reading a root location twice, so distribution uses
`MPI_Isend`/`MPI_Recv`, where overlapping sends are allowed.

**3. MPI + OpenMP.** Same distribution; each rank runs its output rows with
`parallel for schedule(static)`, since every row costs about the same. MPI is
initialised with `MPI_THREAD_FUNNELED`: only the main thread calls MPI.

**4. CUDA.** Copy to the GPU, one thread per output pixel, copy back. If the
image does not fit in free GPU memory, it is processed in bands of rows.

**5. CUDA with shared memory.** With a large factor, version 4 has few threads
each doing a lot of work. Here several threads split one output pixel's source
area, put partial sums in `__shared__` memory, synchronise, and combine them.
Expected to help at large factors and possibly lose at small ones; the benchmark
will report whichever happens.

**6. MPI + OpenMP + CUDA.** Rows are distributed as in version 2. Each rank uses
GPU `local_rank % gpu_count` and splits its rows: one thread drives the GPU while
the others compute the remainder. `--gpu-share` sets the split (0 = CPU only,
100 = GPU only); its default will come from measurements.

## 6. Corner cases

| Case | Behaviour |
|---|---|
| Missing or extra arguments, unknown option | Usage message, exit 2 |
| Factor is text, `2abc`, empty, NaN, infinite, zero, negative, or < 1 | Clear message, exit 2 |
| Factor larger than the image | Side is clamped to 1 pixel, with a warning |
| 1x1, 1xN, Nx1 images; sizes not divisible by the factor | Handled exactly by the algorithm |
| Input missing, unreadable, a folder, empty, corrupt, or unsupported | Message with the reason, exit 3 |
| Image too large, or out of memory | Checked before allocating, exit 4 |
| Grey, grey+alpha, RGB, RGBA, palette | Supported |
| 16-bit images | Reduced to 8-bit, with a warning |
| Phone photos with EXIF rotation | Rotated upright, since the output has no EXIF |
| Transparent image saved as JPEG or BMP | Blended onto white, with a warning |
| Output extension unknown, folder missing, or disk full | Exit 3; extension checked before computing |
| Output is the same file as the input | Refused, to protect the original |
| Failure while saving | Written to a temporary file then renamed, so no partial output |
| More MPI ranks than output rows | Extra ranks get zero rows and finish normally |
| One rank fails | Status is shared before each stage; all ranks exit, no hang |
| Invalid thread count or GPU share | Exit 2 |
| No GPU, or a CUDA error | Clear message, exit 5; never a silent switch to CPU |

**Supported input:** JPEG, PNG, BMP, TGA, GIF (first frame), PSD, PNM.
**Not supported:** WebP, TIFF, HEIC, AVIF. These give a clear error (decision 2).

## 7. AI-driven process

Each step follows the same loop: **specify, write tests, generate, verify,
review**. This plan is the specification, and tests are written before the code
they check. `AI_LOG.md` records for each step the request, what the AI produced,
what failed, how it was fixed, and what a human decided.

| Step | Deliverable | Done when |
|---|---|---|
| 1 | Test images, Python reference, test runner | Reference matches hand-worked examples |
| 2 | Shared core and `scale_seq` | Matches reference; all error cases pass |
| 3 | `scale_mpi` | Identical to `scale_seq` at 1, 2, 3, 4, 7 ranks and with ranks > rows |
| 4 | `scale_mpi_omp` | Identical across rank and thread combinations |
| 5 | `scale_cuda` | Identical, including forced small bands |
| 6 | `scale_cuda_sharedmem` | Identical at small and large factors |
| 7 | `scale_mpi_omp_cuda` | Identical at GPU share 0, 50 and 100 |
| 8 | Benchmark and `README.md` | Results table filled from real runs |

I suggest a review pause after step 2, because every later version builds on it.

## 8. Verification

- **Correctness:** `reference.py` implements section 3 separately, using Python's
  unlimited integers. Every version must match it byte for byte on PNG output.
- **Inputs:** 1x1, single row, single column, prime sizes, all channel types,
  and random images, with factors 1, 1.1, 2, 2.5, 3, 10 and larger than the image.
- **Errors:** every row of section 6 that can be triggered safely has a test for
  exit code, message, and no output file left behind. The rest are listed as untested.
- **Memory safety:** C versions run under AddressSanitizer and UBSan, with
  warnings treated as errors.
- **Performance:** median of 5 runs after a warm-up, on several image sizes and
  factors. Compute-only and total times are reported separately, because loading
  and saving are not parallel and limit total speedup (Amdahl's law).

## 9. Environment

This laptop has Microsoft's C compiler and Python with NumPy and Pillow. It has
no MPI, no WSL, no CUDA toolkit and no NVIDIA GPU.

- Version 1 can be built and tested here.
- Versions 2 and 3 need MPI installed, or a Linux machine.
- Versions 4 to 6 must be built and run on a machine with an NVIDIA GPU.

The main build target is Linux with `make`. Anything not actually run will be
marked **untested** in the README, not assumed to work.

## 10. Decisions for review

1. **Where will the MPI and GPU versions run?** Assumed: Linux with an NVIDIA
   GPU, such as Google Colab. This affects the build and the benchmark.
2. **Are the listed image formats enough?** Recommended: yes. WebP, TIFF or HEIC
   would add external libraries to install on every machine.
3. **Is the factor meaning right?** Assumed: `10` means 10 times smaller, not `0.1`.
4. **Does "shared memory" in version 5 mean on-chip `__shared__` memory?**
   Assumed: yes, not memory shared between CPU and GPU.
