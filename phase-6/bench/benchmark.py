"""Measure every built version and check that all outputs are identical.

    python bench/benchmark.py --bin build
    python bench/benchmark.py --bin build --input ../input.png --factors 10

Each setup runs once to warm up, then --runs times; the table shows medians.
Writes bench/results.csv and bench/results.md, also after Ctrl+C. A run that takes
longer than --timeout is stopped and reported, so one stuck program cannot block
the rest.

"Work" is transfer + compute. Use it to compare with phase 5, which did not time
loading and saving.
"""
import argparse
import csv
import os
import re
import shlex
import signal
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

STAGES = ["load", "setup", "transfer", "compute", "work", "save", "total"]
# The same process and thread counts as phase-5/benchmark.py, so that the two can
# be compared. A GPU share of 100 matches phase 5, where the GPU did every row.
SETUPS = [
    ("scale_seq", None, []),
    ("scale_mpi", 2, []),
    ("scale_mpi", 4, []),
    ("scale_mpi_omp", 1, ["--threads", "4"]),
    ("scale_mpi_omp", 2, ["--threads", "2"]),
    ("scale_mpi_omp", 4, ["--threads", "4"]),
    ("scale_cuda", None, []),
    ("scale_cuda_sharedmem", None, []),
    ("scale_mpi_omp_cuda", 1, ["--threads", "2", "--gpu-share", "100"]),
    ("scale_mpi_omp_cuda", 2, ["--threads", "2", "--gpu-share", "100"]),
    ("scale_mpi_omp_cuda", 4, ["--threads", "2", "--gpu-share", "100"]),
    ("scale_mpi_omp_cuda", 4, ["--threads", "4", "--gpu-share", "100"]),
    ("scale_mpi_omp_cuda", 2, ["--threads", "2", "--gpu-share", "90"]),
    ("scale_mpi_omp_cuda", 2, ["--threads", "2", "--gpu-share", "50"]),
]


def make_image(path, size):
    """A smooth picture with some noise, closer to a photo than pure noise."""
    y, x = np.mgrid[0:size, 0:size]
    noise = np.random.default_rng(1).integers(0, 16, (size, size))
    planes = [x * 239 // size, y * 239 // size, (x + y) * 239 // (2 * size)]
    pixels = np.dstack([(plane + noise).astype(np.uint8) for plane in planes])
    Image.fromarray(pixels).save(path, compress_level=1)


def stop(process):
    """Stop the program and, on Linux, every MPI rank it started."""
    if os.name == "nt":
        process.kill()
    else:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(5)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.communicate()


def run(command, timeout):
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        stop(process)
        return None, f"TIMED OUT after {timeout} s"
    except KeyboardInterrupt:
        stop(process)
        raise
    if process.returncode:
        lines = [line for line in stderr.splitlines() if "error:" in line]
        return None, lines[0] if lines else f"exit {process.returncode}"
    times = {k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", stdout)}
    times["work"] = times["transfer"] + times["compute"]
    return times, None


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bin", type=Path, default=Path("build"))
    parser.add_argument("--mpi", default="mpirun --oversubscribe --bind-to none -np")
    parser.add_argument("--input", type=Path, help="use this image, not generated ones")
    parser.add_argument("--sizes", type=int, nargs="+", default=[2000, 4000])
    parser.add_argument("--factors", nargs="+", default=["2", "10", "100"])
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=60, help="seconds allowed for one run")
    options = parser.parse_args()

    rows = []
    try:
        measure(options, rows)
    except KeyboardInterrupt:
        print("\nstopped; writing the results measured so far")
    return write_results(rows)


def measure(options, rows):
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        if options.input:
            images = [options.input.resolve()]
        else:
            images = []
            for size in options.sizes:
                images.append(folder / f"{size}x{size}.png")
                make_image(images[-1], size)

        for image in images:
            for factor in options.factors:
                expected = base = None
                for name, ranks, extra in SETUPS:
                    program = (options.bin / name).resolve()
                    label = " ".join([name, f"ranks={ranks}" if ranks else "", *extra]).strip()
                    if not program.is_file():
                        print(f"{label}: NOT RUN (not built)")
                        continue
                    target = folder / "out.png"
                    command = [str(program), str(image), str(target), factor, *extra]
                    if ranks:
                        command = [*shlex.split(options.mpi), str(ranks), *command]
                    _, error = run(command, options.timeout)  # warm-up
                    samples = []
                    while not error and len(samples) < options.runs:
                        times, error = run(command, options.timeout)
                        samples.append(times)
                    if error:
                        print(f"{label}: NOT RUN ({error})")
                        continue
                    with Image.open(target) as opened:
                        pixels = np.array(opened)
                    if name == "scale_seq":
                        expected = pixels
                    same = expected is not None and np.array_equal(pixels, expected)
                    median = {s: statistics.median(t[s] for t in samples) for s in STAGES}
                    base = base or median
                    rows.append({"image": image.name, "factor": factor, "setup_name": label,
                                 **median,
                                 "compute_speedup": base["compute"] / max(median["compute"], 1e-9),
                                 "work_speedup": base["work"] / max(median["work"], 1e-9),
                                 "total_speedup": base["total"] / max(median["total"], 1e-9),
                                 "identical": same})
                    print(f"{image.name} factor {factor} {label}: compute "
                          f"{median['compute']:.4f}s work {median['work']:.4f}s "
                          f"total {median['total']:.4f}s identical={same}", flush=True)


def write_results(rows):
    if not rows:
        print("nothing was measured")
        return 1
    here = Path(__file__).parent
    with open(here / "results.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    lines = ["| Image | Factor | Setup | GPU setup s | Transfer s | Compute s | Work s | Total s "
             "| Compute speedup | Work speedup | Total speedup | Identical |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['image']} | {r['factor']} | {r['setup_name']} | {r['setup']:.4f} "
                     f"| {r['transfer']:.4f} | {r['compute']:.4f} | {r['work']:.4f} | {r['total']:.4f} "
                     f"| {r['compute_speedup']:.2f} | {r['work_speedup']:.2f} | {r['total_speedup']:.2f} "
                     f"| {'yes' if r['identical'] else 'NO'} |")
    (here / "results.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {here / 'results.csv'} and {here / 'results.md'}")
    if not all(row["identical"] for row in rows):
        print("ERROR: some outputs differ from scale_seq")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
