#!/bin/bash
# Builds the library, runs the tests, every version and the benchmark.
# Everything is saved in phase5-terminal.txt
#
#   cd phase-5
#   bash run_all.sh

IMAGE=../input.png
MPIRUN="mpirun --oversubscribe"

{
echo "===== Machine ====="
nproc
nvidia-smi --query-gpu=name --format=csv,noheader
mpicc --version | head -1
nvcc --version | tail -2
python3 --version
python3 -c "from mpi4py import MPI; print(MPI.Get_library_version().splitlines()[0])"

echo
echo "===== Build ====="
make clean
make

echo
echo "===== Tests ====="
python3 test_imgscale.py
$MPIRUN -np 3 python3 test_imgscale.py --mpi

echo
echo "===== Sequential ====="
python3 shrink.py $IMAGE -o out_seq.png -v seq

echo
echo "===== OpenMP (4 threads) ====="
python3 shrink.py $IMAGE -o out_omp.png -v omp -t 4

echo
echo "===== CUDA ====="
python3 shrink.py $IMAGE -o out_cuda.png -v cuda

echo
echo "===== CUDA shared memory ====="
python3 shrink.py $IMAGE -o out_cuda_shared.png -v cuda-shared

for MODE in c python; do
    echo
    echo "===== MPI in $MODE ====="

    for NP in 2 4; do
        echo "--- mpi, $NP processes ($MODE) ---"
        $MPIRUN -np $NP python3 shrink.py $IMAGE -o out_mpi_$MODE.png -v mpi --mpi $MODE
    done

    for CONF in "2 2" "4 4"; do
        set -- $CONF
        echo "--- mpi-omp, $1 processes x $2 threads ($MODE) ---"
        OMP_NUM_THREADS=$2 $MPIRUN -np $1 python3 shrink.py $IMAGE -o out_mpi_omp_$MODE.png \
            -v mpi-omp -t $2 --mpi $MODE
    done

    for CONF in "1 2" "2 2" "4 2" "4 4"; do
        set -- $CONF
        echo "--- mpi-omp-cuda, $1 processes x $2 threads ($MODE) ---"
        OMP_NUM_THREADS=$2 $MPIRUN -np $1 python3 shrink.py $IMAGE -o out_mpi_omp_cuda_$MODE.png \
            -v mpi-omp-cuda -t $2 --mpi $MODE
    done
done

echo
echo "===== Benchmark (average of 5 runs) ====="
python3 benchmark.py $IMAGE --runs 5

} 2>&1 | tee phase5-terminal.txt
