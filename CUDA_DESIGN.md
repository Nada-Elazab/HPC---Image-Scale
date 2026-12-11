# CUDA Design Notes and Simulated Benchmarks

> **Simulated / Estimated Results — Not Actual Measurements.** No CUDA code in this repository
> has been compiled or executed. CPU results at 4000 x 4000 are the measured values from the
> original presentation; everything else is estimated with the model below.

## 1. Kernel and thread/block configuration

* **One CUDA thread per output pixel.** Thread `(tx, ty)` of block `(bx, by)` computes
  `x = bx*32 + tx`, `y = by*8 + ty`, then averages input box
  `[(int)(x/s), (int)((x+1)/s)) x [(int)(y/s), (int)((y+1)/s))` (same float expressions as `scale_seq.c`).
* **Block = 32 x 8 = 256 threads.** 32 in x = one warp per row of 32 neighbouring pixels, so loads and
  stores of a warp are contiguous. 256 threads leaves room for 4 resident blocks per Turing SM.
* **Grid** = `ceil(400/32) x ceil(400/8)` = 13 x 50 = 650 blocks for the 400 x 400 output
  (24 SMs x 4 blocks = 96 resident blocks, about 7 waves).
* Output is bit-identical to the CPU versions: integer sums, truncating division, and IEEE float
  division for box boundaries (no `--use_fast_math`, no reciprocal multiply).

## 2. Memory strategy

| Memory | Where | Used for | Notes |
|---|---|---|---|
| Global | GPU GDDR6 (6 GB, 288 GB/s) | input slice and output image | Basic mode: 4 one-byte loads per pixel, warp threads 40 bytes apart. Optimized: one coalesced `uchar4` load per pixel |
| Shared | on-chip, per SM (16 KB per block here) | 8 x 512-pixel chunks of the block's input footprint | Warp `ty` copies chunk row `ty` (128 bytes per step), `__syncthreads()`, every thread sums its box from the chunk, `__syncthreads()` |
| Constant | 64 KB, cached per SM | `width, height, newWidth, newHeight, scaleFactor` | Every thread reads the same address -> one broadcast. Bad for per-thread tables (e.g. box boundaries indexed by `x`), which would serialize |
| Registers | per thread | `sum[4]`, indices, box bounds | Fastest storage; constant indices keep `sum[]` in registers |
| Pinned host | page-locked system RAM | host input/output buffers (optimized mode, hybrid) | DMA at full PCIe speed; required for async copies. Pinning costs time and RAM, so it pays off when buffers are reused |

**Is shared memory useful here?** Partly. Boxes of neighbouring output pixels do **not overlap**
(scale <= 1), so every input pixel is read exactly once: there is no data reuse between threads and
no halo is needed (the block footprint is exactly the union of its boxes). Shared memory therefore
does not reduce DRAM traffic. What it does is let the block load the footprint with fully coalesced
4-byte loads and then do the strided per-thread reads on-chip. Box width 10 gives a 2-way bank conflict
on those reads (`gcd(10, 32) = 2`); a rotated read order was checked and does not remove it, and
shared-memory latency is small next to DRAM, so it was left. Much of the simulated kernel gain would
also come from `uchar4` loads alone. The end-to-end time is dominated by the PCIe copy anyway.

## 3. CUDA + MPI + OpenMP cooperation

1. **MPI** (as in `scale_mpi_omp.c`): rank `r` owns output rows `[r*H'/P, (r+1)*H'/P)`; `MPI_Scatterv`
   sends only its input rows (straight into pinned memory), `MPI_Gatherv` returns its output rows.
2. **GPU selection**: `MPI_Comm_split_type(SHARED)` gives the node-local rank; device = local rank % GPU count.
   With one GTX 1660 Ti all ranks share the GPU (separate contexts, time-sliced).
3. **OpenMP**: each thread takes an equal band of the rank's rows and drives its own CUDA stream:
   async H2D of the band's input rows -> kernel -> async D2H. Bands use disjoint rows, so streams overlap
   copies and kernels without synchronization. `cudaSetDevice` is called in every thread (device is per host thread).
4. **CUDA**: one thread per output pixel, same optimized kernel.

## 4. Simulation model (assumptions)

| Parameter | Value |
|---|---|
| Serial time | 0.451 s at 4000², scaled linearly with pixel count |
| CPU parallel compute | measured compute at 4000², scaled with pixel count |
| CPU communication | `0.002 s + (measured comm at 4000²) x MB/64` |
| PCIe H2D / D2H, pinned | 11.5 / 12.0 GB/s (+10 µs per copy) |
| PCIe H2D / D2H, pageable (WSL2) | 6.0 / 6.0 GB/s (+10 µs) |
| Optimized kernel | 0.10 / 0.20 / 0.58 / 2.15 ms for 1000² / 2000² / 4000² / 8000² (≈40-120 GB/s effective) |
| Basic kernel | 0.16 / 0.42 / 1.32 / 5.00 ms |
| Launch + sync overhead | 0.03 ms |
| CUDA context creation (cold start) | 0.25 s, plus 0.4 ms/MB for pinned allocation + staging |
| Hybrid MPI comm | average measured CPU comm for the same rank count (2 ranks 0.1095 s, 4 ranks 0.092 s at 4000²) |
| Hybrid GPU section | CUDA-only total + 0.15 ms (2 ranks) / 0.65 ms (4 ranks) for context switching and smaller kernels |
| Hybrid kernel | CUDA-only kernel x 1.10 (2 ranks) / x 1.22 (4 ranks): one GPU, kernels are serialized |

## 5. Results at 4000 x 4000 -> 400 x 400

| Config | Source | Compute (s) | Total (s) | Speedup compute | Speedup total | Efficiency |
|---|---|---|---|---|---|---|
| Sequential | measured | 0.451 | 0.451 | 1.00x | 1.00x | 100% |
| MPI 2p | measured | 0.238 | 0.330 | 1.90x | 1.37x | 68% |
| MPI 4p | measured | 0.147 | 0.227 | 3.07x | 1.99x | 50% |
| Hybrid 2x2 | measured | 0.157 | 0.284 | 2.87x | 1.59x | 40% |
| Hybrid 4x4 | measured | 0.064 | 0.168 | 7.05x | 2.68x | 17% |
| CUDA basic | **simulated** | 0.00132 | 0.0121 | 342x | 37.1x | n/a (17% of DRAM peak) |
| CUDA optimized | **simulated** | 0.00058 | 0.0062 | 778x | 72.2x | n/a (39% of DRAM peak) |
| CUDA+MPI+OMP 2x2 | **simulated** | 0.00064 | 0.116 | 707x | 3.89x | n/a |
| CUDA+MPI+OMP 4x4 | **simulated** | 0.00071 | 0.099 | 637x | 4.56x | n/a |

(The original deck shows 3.06x / 2.88x for the measured MPI 4p / Hybrid 2x2 compute speedup; those values are kept as-is in the slides.)

Efficiency = speedup / processing units applies to CPU cores. A GPU thread is not an independent core
(threads run in 32-wide warps on 24 SMs and share memory bandwidth), so "speedup / CUDA threads" is
meaningless; we report achieved memory bandwidth vs the 288 GB/s peak instead. Hybrid resources:
P ranks x T OpenMP threads on the i7-9750H (6 cores / 12 threads) **plus one shared GTX 1660 Ti**.

Basic vs optimized breakdown (simulated, ms): H2D 10.68 vs 5.58, kernel 1.32 vs 0.58, D2H 0.12 vs 0.06, total 12.14 vs 6.25.

## 6. Image-size sweep (total time in s; all simulated except CPU at 4000²)

| Size | Serial | MPI 4p | Hybrid 4x4 | CUDA (warm) | CUDA (cold, incl. init) | CUDA+MPI+OMP 4x4 |
|---|---|---|---|---|---|---|
| 1000² | 0.0282 | 0.0161 | 0.0124 | 0.0005 | 0.252 | 0.0088 |
| 2000² | 0.1128 | 0.0583 | 0.0435 | 0.0017 | 0.258 | 0.0268 |
| 4000² | 0.451 | 0.227 | 0.168 | 0.0062 | 0.282 | 0.0989 |
| 8000² | 1.804 | 0.902 | 0.666 | 0.0247 | 0.377 | 0.387 |

## 7. Limitations

* Not compiled or run; build commands and runtime behaviour on WSL2 are unverified.
* Simulated numbers depend on assumed PCIe/WSL2 bandwidths and kernel efficiency; real values may differ by 2x or more.
* `int` counts/displacements in Scatterv (inherited from the MPI code) overflow above ~23000 x 23000 pixels.
* With one GPU the hybrid cannot add compute capacity; it is designed for multi-GPU / multi-node runs.
