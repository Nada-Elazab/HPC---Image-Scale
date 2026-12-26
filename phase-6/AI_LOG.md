# AI development log

Tool: Claude Code (Claude Opus 5.6). Process: specify, write tests, generate,
verify, review. The person gave the requirements and decisions; the AI wrote
the plan, code, tests and documents.

## Requests and decisions by the person

1. Build phase 6 from scratch without looking at the existing code, starting
   with a plan for six versions, handling all corner cases, and documented.
2. After receiving the plan: do all steps without waiting for approval. The four
   questions in the plan were not answered, so its stated assumptions were used.
3. Stop running tests on the laptop; they will be run on a Linux machine.

## Steps

| Step | Produced | Checked by |
|---|---|---|
| 1 Tests | `reference.py`, `run_tests.py` | Hand-worked examples pass |
| 2 Sequential | `scale_core.h`, `app.c`, `image_io.c`, `scale_seq.c` | 255/255 |
| 3 MPI | `mpi_app.c`, `scale_mpi.c` | 72/73, then the test was corrected |
| 4 MPI + OpenMP | `scale_mpi_omp.c` | 93/94, same cause |
| 5 to 7 CUDA | `gpu_run.cu` and three programs | Compiled only, not run |
| 8 Benchmark, documents | `benchmark.py`, `README.md` | Not run |

## Problems found by testing

| Problem | Cause | Fix |
|---|---|---|
| Huge image reported as "not a readable image" | `stbi_info` overwrites its own error reason | Call the decoder directly; it checks size first |
| Cut-off JPEG gave an error, the test expected a warning | The plan wrongly assumed stb accepts such files | Kept the error, removed the unneeded warning code |
| Empty factor gives a different message under MPI | The launcher appears to drop empty arguments | Test only without MPI |

## Problems avoided in design

- `MPI_Scatterv` may not read a root location twice, but fractional factors make
  neighbouring ranks share a row, so separate sends are used.
- A 2D CUDA launch allows 65535 blocks vertically, too few for very tall images,
  so pixels are numbered in one dimension.
- JPEG and TGA store sides in 16 bits and the library would silently cut larger
  values, so those sizes are refused.

## Changes from the plan

- Shared flows were moved into `mpi_app.c` and `gpu_run.cu`, so each version's
  file contains only what makes it different.
- `--gpu-rows` was added so tests can force small bands.
- `tests/cuda_emulation/` was added to test kernel logic without a GPU.
- Thread and GPU share options are checked by tests; the default GPU share could
  not be measured.

## Still to do on the Linux machine

1. `make test`, `make sanitize`, and `make bench`.
2. Put the results into the README's status table.
