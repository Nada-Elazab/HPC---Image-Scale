# Runs every version (and both MPI designs) and compares the times.
#
#   python3 benchmark.py ../input.png
#   python3 benchmark.py ../input.png --runs 5
#
# Each run is a separate shrink.py process (with mpirun for the MPI versions).
# Every output is also compared with the sequential output.

import argparse
import json
import os
import subprocess
import sys

import numpy as np

import imgscale

MPIRUN = ["mpirun", "--oversubscribe"]

# (version, mpi, processes, threads)
TESTS = [
    ("seq", None, 1, 0),
    ("omp", None, 1, 4),
    ("cuda", None, 1, 0),
    ("cuda-shared", None, 1, 0),
]

for mpi in ["c", "python"]:
    TESTS += [
        ("mpi", mpi, 2, 0),
        ("mpi", mpi, 4, 0),
        ("mpi-omp", mpi, 2, 2),
        ("mpi-omp", mpi, 4, 4),
        ("mpi-omp-cuda", mpi, 1, 2),
        ("mpi-omp-cuda", mpi, 2, 2),
        ("mpi-omp-cuda", mpi, 4, 2),
        ("mpi-omp-cuda", mpi, 4, 4),
    ]


def run_test(input_path, version, mpi, processes, threads, output_path):
    command = [sys.executable, "shrink.py", input_path, "-o", output_path,
               "-v", version, "--json"]

    env = dict(os.environ)

    if threads:
        command += ["-t", str(threads)]
        env["OMP_NUM_THREADS"] = str(threads)

    if mpi:
        command = MPIRUN + ["-np", str(processes)] + command + ["--mpi", mpi]

    result = subprocess.run(command, capture_output=True, text=True, env=env)

    if result.returncode != 0:
        print(result.stdout, result.stderr)
        return None

    return json.loads(result.stdout.strip().splitlines()[-1])


def test_name(version, mpi, processes, threads):
    name = version

    if mpi:
        name += f" {processes}p" if not threads else f" {processes}x{threads}"
        name += " (C)" if mpi == "c" else " (Python)"
    elif threads:
        name += f" {threads}t"

    return name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("--runs", type=int, default=3, help="runs per test, the average is used")
    args = parser.parse_args()

    input_path = os.path.abspath(args.input)
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("build/bench", exist_ok=True)

    results = []
    seq_output = None

    for version, mpi, processes, threads in TESTS:
        if "cuda" in version and not imgscale.HAS_CUDA:
            continue

        name = test_name(version, mpi, processes, threads)
        output_path = f"build/bench/{name.replace(' ', '_')}.png"

        compute_times = []
        total_times = []

        for _ in range(args.runs):
            result = run_test(input_path, version, mpi, processes, threads, output_path)
            if result is None:
                break
            compute_times.append(result["compute"])
            total_times.append(result["total"])

        if not compute_times:
            print(f"{name}: FAILED")
            continue

        output = imgscale.load_image(output_path)
        if seq_output is None:
            seq_output = output

        same = np.array_equal(output, seq_output)

        compute = sum(compute_times) / len(compute_times)
        total = sum(total_times) / len(total_times)

        results.append((name, version, mpi, processes, threads, compute, total))
        print(f"{name:<28} compute {compute * 1000:9.3f} ms   total {total * 1000:9.3f} ms   "
              f"{'same as seq' if same else 'DIFFERENT from seq'}")

    if not results:
        return

    seq_time = results[0][6]

    print()
    print(f"{'Version':<28}{'Compute (ms)':>14}{'Total (ms)':>14}{'Speedup':>10}")
    print("-" * 66)
    for name, _, _, _, _, compute, total in results:
        print(f"{name:<28}{compute * 1000:>14.3f}{total * 1000:>14.3f}{seq_time / total:>9.2f}x")
    print("Speedup = sequential time / total time")

    # MPI in C vs MPI in Python
    c_results = {(r[1], r[3], r[4]): r for r in results if r[2] == "c"}
    py_results = {(r[1], r[3], r[4]): r for r in results if r[2] == "python"}

    print()
    print(f"{'MPI version':<20}{'C total (ms)':>14}{'Python total (ms)':>19}{'Difference':>12}")
    print("-" * 65)

    for key, c in c_results.items():
        if key not in py_results:
            continue

        py = py_results[key]
        version, processes, threads = key
        label = f"{version} {processes}p" if not threads else f"{version} {processes}x{threads}"
        difference = (py[6] - c[6]) / c[6] * 100

        print(f"{label:<20}{c[6] * 1000:>14.3f}{py[6] * 1000:>19.3f}{difference:>+11.1f}%")


if __name__ == "__main__":
    main()
