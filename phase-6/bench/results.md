| Image | Factor | Setup | GPU setup s | Transfer s | Compute s | Work s | Total s | Compute speedup | Work speedup | Total speedup | Identical |
|---|---|---|---|---|---|---|---|---|---|---|---|
| input.png | 10 | scale_seq | 0.0000 | 0.0000 | 0.2587 | 0.2587 | 1.3454 | 1.00 | 1.00 | 1.00 | yes |
| input.png | 10 | scale_mpi ranks=2 | 0.0000 | 0.0395 | 0.1496 | 0.1874 | 1.4504 | 1.73 | 1.38 | 0.93 | yes |
| input.png | 10 | scale_mpi ranks=4 | 0.0000 | 0.0222 | 0.0759 | 0.0974 | 1.3303 | 3.41 | 2.66 | 1.01 | yes |
| input.png | 10 | scale_mpi_omp ranks=1 --threads 4 | 0.0000 | 0.0000 | 0.0863 | 0.0864 | 1.1353 | 3.00 | 3.00 | 1.18 | yes |
| input.png | 10 | scale_mpi_omp ranks=2 --threads 2 | 0.0000 | 0.0428 | 0.1066 | 0.1493 | 1.4066 | 2.43 | 1.73 | 0.96 | yes |
| input.png | 10 | scale_mpi_omp ranks=4 --threads 4 | 0.0000 | 0.0266 | 0.0612 | 0.0956 | 1.3557 | 4.23 | 2.71 | 0.99 | yes |
| input.png | 10 | scale_cuda | 0.7326 | 0.0470 | 0.0483 | 0.0947 | 1.7581 | 5.36 | 2.73 | 0.77 | yes |
| input.png | 10 | scale_cuda_sharedmem | 0.7509 | 0.0466 | 0.0365 | 0.0833 | 1.8668 | 7.09 | 3.11 | 0.72 | yes |
| input.png | 10 | scale_mpi_omp_cuda ranks=1 --threads 2 --gpu-share 100 | 0.7661 | 0.0000 | 0.0943 | 0.0943 | 1.9717 | 2.74 | 2.74 | 0.68 | yes |
| input.png | 10 | scale_mpi_omp_cuda ranks=2 --threads 2 --gpu-share 50 | 0.2635 | 0.0149 | 0.0237 | 0.0387 | 0.7757 | 10.90 | 6.69 | 1.73 | yes |
