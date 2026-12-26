"""Measure every built version and check that all outputs are identical.

    python bench/benchmark.py --bin build
    python bench/benchmark.py --bin build --input ../input.png --factors 10

All setups run once to warm up, then --runs rounds; the table shows medians.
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
                measure_setups(options, folder / "out.png", image, factor, rows)


def measure_setups(options, target, image, factor, rows):
    """One round runs every setup once. If the machine slows down or speeds up
    during the benchmark, all setups are affected instead of only some."""
    samples, errors, same = {}, {}, {}
    expected = None
    try:
        for number in range(options.runs + 1):
            print(f"{image.name} factor {factor}: "
                  + (f"round {number} of {options.runs}" if number else "warm-up"), flush=True)
            for name, ranks, extra in SETUPS:
                program = (options.bin / name).resolve()
                label = " ".join([name, f"ranks={ranks}" if ranks else "", *extra]).strip()
                if label in errors:
                    continue
                command = [str(program), str(image), str(target), factor, *extra]
                if ranks:
                    command = [*shlex.split(options.mpi), str(ranks), *command]
                times, error = (run(command, options.timeout) if program.is_file()
                                else (None, "not built"))
                if error:
                    errors[label] = error
                    print(f"  {label}: NOT MEASURED ({error})", flush=True)
                elif number:
                    samples.setdefault(label, []).append(times)
                else:
                    with Image.open(target) as opened:
                        pixels = np.array(opened)
                    if name == "scale_seq":
                        expected = pixels
                    same[label] = expected is not None and np.array_equal(pixels, expected)
    finally:  # also after Ctrl+C
        base = None
        for name, ranks, extra in SETUPS:
            label = " ".join([name, f"ranks={ranks}" if ranks else "", *extra]).strip()
            row = {"image": image.name, "factor": factor, "setup_name": label}
            if label in errors or label not in samples:
                row["status"] = errors.get(label, "stopped before it was measured")
            else:
                median = {s: statistics.median(t[s] for t in samples[label]) for s in STAGES}
                base = base or median
                row.update(median, status="ok", identical=same[label])
                for stage in ("compute", "work", "total"):
                    row[f"{stage}_speedup"] = base[stage] / max(median[stage], 1e-9)
            rows.append(row)


def write_results(rows):
    done = [row for row in rows if row["status"] == "ok"]
    if not done:
        print("nothing was measured")
        return 1
    here = Path(__file__).parent
    fields = ["image", "factor", "setup_name", "status", *STAGES,
              "compute_speedup", "work_speedup", "total_speedup", "identical"]
    with open(here / "results.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(rows)

    lines = ["| Image | Factor | Setup | Load s | GPU setup s | Transfer s | Compute s | Work s "
             "| Total s | Compute speedup | Work speedup | Identical |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        start = f"| {r['image']} | {r['factor']} | {r['setup_name']} "
        if r["status"] != "ok":
            lines.append(start + f"| {r['status']} " + "| " * 8 + "|")
            continue
        lines.append(start + "".join(f"| {r[s]:.4f} " for s in
                                     ("load", "setup", "transfer", "compute", "work", "total"))
                     + f"| {r['compute_speedup']:.2f} | {r['work_speedup']:.2f} "
                     + f"| {'yes' if r['identical'] else 'NO'} |")

    # Every setup loads the same file on one thread, so this time should not vary.
    for image in sorted({r["image"] for r in done}):
        loads = [r["load"] for r in done if r["image"] == image]
        if max(loads) > 1.5 * min(loads):
            warning = (f"WARNING: loading {image} took from {min(loads):.2f} to {max(loads):.2f} s, "
                       "so the speed of the machine changed. Do not compare these setups.")
            print(warning)
            lines += ["", warning]
    (here / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {here / 'results.csv'} and {here / 'results.md'}")
    if not all(row["identical"] for row in done):
        print("ERROR: some outputs differ from scale_seq")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
