# Image shrinking app (phase 5)
#
# Examples:
#   python3 shrink.py ../input.png
#   python3 shrink.py ../input.png -v omp -t 4
#   python3 shrink.py ../input.png -v cuda
#   mpirun -np 4 python3 shrink.py ../input.png -v mpi --mpi c
#   mpirun -np 4 python3 shrink.py ../input.png -v mpi --mpi python
#   mpirun -np 2 python3 shrink.py ../input.png -v mpi-omp-cuda -t 2

import argparse
import json
import os
import sys

import imgscale

VERSIONS = ["seq", "omp", "cuda", "cuda-shared", "mpi", "mpi-omp", "mpi-omp-cuda"]


def parse_args():
    parser = argparse.ArgumentParser(description="Shrink an image using the C library")

    parser.add_argument("input", help="input image")
    parser.add_argument("-o", "--output", default="output.png", help="output image")
    parser.add_argument("-s", "--scale", type=float, default=0.1, help="scale factor (0 < s <= 1)")
    parser.add_argument("-v", "--version", choices=VERSIONS, default="seq",
                        help="which implementation to use")
    parser.add_argument("--mpi", choices=["c", "python"], default="c",
                        help="for MPI versions: do MPI in C or in Python (mpi4py)")
    parser.add_argument("-t", "--threads", type=int, default=0,
                        help="OpenMP threads per process (0 = OMP_NUM_THREADS)")
    parser.add_argument("--json", action="store_true",
                        help="print the result as one JSON line (used by benchmark.py)")

    return parser.parse_args()


def run(args, image, comm):
    version = args.version
    scale = args.scale

    if version == "seq":
        return imgscale.scale_seq(image, scale)

    if version == "omp":
        return imgscale.scale_omp(image, scale, args.threads)

    if version == "cuda":
        return imgscale.scale_cuda(image, scale)

    if version == "cuda-shared":
        return imgscale.scale_cuda_shared(image, scale)

    if args.mpi == "python":
        from imgscale.mpi_python import scale_mpi_python
        return scale_mpi_python(image, scale, version, args.threads, comm)

    return imgscale.scale_mpi_c(image, scale, version, args.threads, comm)


def main():
    args = parse_args()

    is_mpi = args.version.startswith("mpi")

    if args.version.startswith("cuda") or args.version == "mpi-omp-cuda":
        if not imgscale.HAS_CUDA:
            print("The library was built without CUDA (make CUDA=0)")
            return 1

    comm = None
    rank, size = 0, 1

    if is_mpi:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()

    # 1. Root process reads the image
    image = None
    load_ok = True

    if rank == 0:
        try:
            image = imgscale.load_image(args.input)
        except OSError as error:
            print(f"Image loading failed: {error}")
            load_ok = False

    if is_mpi:
        load_ok = comm.bcast(load_ok, root=0)

    if not load_ok:
        return 1

    # 2. Scale the image
    try:
        output, compute_time, total_time = run(args, image, comm)
    except RuntimeError as error:
        print(error)
        if is_mpi:
            comm.Abort(1)
        return 1

    if rank != 0:
        return 0

    # 3. Save output image
    imgscale.save_image(output, args.output)

    # 4. Print results
    height, width = image.shape[:2]
    new_height, new_width = output.shape[:2]
    threads = args.threads or int(os.environ.get("OMP_NUM_THREADS", 0))

    if args.json:
        print(json.dumps({
            "version": args.version,
            "mpi": args.mpi if is_mpi else None,
            "processes": size,
            "threads": threads,
            "compute": compute_time,
            "total": total_time,
        }))
        return 0

    print(f"Original image: {width} x {height}")
    print(f"Scaled image: {new_width} x {new_height}")

    if is_mpi:
        print(f"MPI done in: {'C' if args.mpi == 'c' else 'Python (mpi4py)'}")
        print(f"MPI processes: {size}")

    if args.version in ("omp", "mpi-omp", "mpi-omp-cuda"):
        print(f"OpenMP threads per process: {threads if threads else 'default'}")

    if args.version in ("seq", "omp"):
        print(f"Execution time: {compute_time:.6f} seconds")
    elif args.version in ("cuda", "cuda-shared"):
        print(f"Kernel time: {compute_time:.6f} seconds")
        print(f"Kernel + memory copies: {total_time:.6f} seconds")
    elif args.version == "mpi-omp-cuda":
        print(f"GPU processing time (H2D + kernels + D2H): {compute_time:.6f} seconds")
        print(f"Total parallel time: {total_time:.6f} seconds")
    else:
        print(f"Computation time: {compute_time:.6f} seconds")
        print(f"Total parallel time: {total_time:.6f} seconds")

    return 0


if __name__ == "__main__":
    sys.exit(main())
