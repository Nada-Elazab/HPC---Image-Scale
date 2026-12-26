# HPC - Image Scale

## All phases

| Phase | Content | Files |
|---|---|---|
| 1-2 | Sequential, MPI, MPI + OpenMP | `scale_seq.c`, `scale_mpi.c`, `scale_mpi_omp.c`, `terminal.txt` |
| 3-4 | CUDA, CUDA + shared memory, MPI + OpenMP + CUDA | `scale_cuda.cu`, `scale_cuda_sharedmem.cu`, `scale_mpi_omp_cuda.cu`, `cuda-terminal.txt` |
| 5 | Python app on top of the C/CUDA code | [phase-5/](phase-5/README.md), `phase5-terminal.txt` |
| 6 | The six versions rebuilt with an AI assistant | [phase-6/](phase-6/README.md) |

Final presentation: `HPC_Image_Scaling_v6_results5.pptx`. Phases 1 to 5 only: `HPC_Image_Scaling_v5.pptx`.
Measured times are in the `*terminal.txt` files and `phase-6/bench/results.md`.

**Early CUDA draft:** `scale_cuda_mpi_omp.cu`, `CUDA_DESIGN.md` and `HPC_Image_Scaling_v4.pptx`
come from before the GPU was used and contain **simulated** GPU times. They are kept for
history. The rest of this page was also written for that draft.

---

Downscales `input.png` (4000 x 4000 RGBA) by a factor of 0.1 into `output.png` (400 x 400)
using **Box-Filter Averaging**: every output pixel is the integer average of the block of input
pixels it covers. Five implementations perform exactly the same operation.

| File | Version | Parallelism |
|---|---|---|
| `scale_seq.c` | Serial baseline | 1 CPU core |
| `scale_mpi.c` | MPI | P processes, rows split, `MPI_Scatterv` / `MPI_Gatherv` |
| `scale_mpi_omp.c` | MPI + OpenMP | P processes x T threads |
| `scale_cuda.cu` | CUDA (modes `basic` and `optimized`) | 1 GPU thread per output pixel |
| `scale_cuda_mpi_omp.cu` | CUDA + MPI + OpenMP | P processes x T threads/streams, kernels on the GPU |

Design notes and the assumptions behind the **simulated** GPU results: [CUDA_DESIGN.md](CUDA_DESIGN.md).
Presentation: `HPC_Image_Scaling_v4.pptx` (the original `HPC_Image_Scaling_v3.pptx` is kept unchanged as a backup).

> The CUDA sources have **not been compiled or run**. All CUDA and CUDA + MPI + OpenMP timings
> in this repository are **Simulated / Estimated Results — Not Actual Measurements**.

## Build (Ubuntu on WSL2)

Prerequisites: `build-essential`, `openmpi-bin libopenmpi-dev`, and the CUDA Toolkit for
WSL-Ubuntu (the driver comes from the Windows NVIDIA driver). GTX 1660 Ti = `sm_75`.

```bash
gcc -O2 scale_seq.c -o scale_seq -lm
mpicc -O2 scale_mpi.c -o scale_mpi -lm
mpicc -O2 -fopenmp scale_mpi_omp.c -o scale_mpi_omp -lm
nvcc -O2 -arch=sm_75 scale_cuda.cu -o scale_cuda
nvcc -O2 -arch=sm_75 -ccbin mpicxx -Xcompiler -fopenmp scale_cuda_mpi_omp.cu -o scale_cuda_mpi_omp
```

If `nvcc` rejects `mpicxx` as host compiler, pass the MPI paths directly (`mpicxx --showme` prints them):

```bash
nvcc -O2 -arch=sm_75 -Xcompiler -fopenmp -I/usr/lib/x86_64-linux-gnu/openmpi/include scale_cuda_mpi_omp.cu -o scale_cuda_mpi_omp -L/usr/lib/x86_64-linux-gnu/openmpi/lib -lmpi
```

Do **not** add `--use_fast_math`: approximate float division can move a box boundary and change the output.

## Run

```bash
./scale_seq
mpirun -np 4 ./scale_mpi
OMP_NUM_THREADS=4 mpirun -np 4 ./scale_mpi_omp
./scale_cuda optimized        # or: ./scale_cuda basic
OMP_NUM_THREADS=2 mpirun -np 2 ./scale_cuda_mpi_omp
```

## Timers

| Version | "Computation time" | "Total time" |
|---|---|---|
| Serial | scaling loop (`clock()`) | same |
| MPI, MPI + OpenMP | scaling step, slowest rank | Scatterv -> compute -> Gatherv, slowest rank |
| CUDA | kernel only (`cudaEvent`) | host-to-device copy + kernel + device-to-host copy |
| CUDA + MPI + OpenMP | kernel time, slowest rank | Scatterv -> GPU copies + kernel -> Gatherv, slowest rank |

Image I/O, `MPI_Init`, CUDA context creation and allocations are outside every timer; the CUDA
programs print that one-time setup separately because it is large.
