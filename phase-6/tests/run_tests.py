"""Test every built version against reference.py and check all error cases.

    python tests/run_tests.py --bin build
    python tests/run_tests.py --bin build --only scale_mpi --mpi "mpirun --oversubscribe --bind-to none -np"

Programs that are not built, and GPU pixel tests on a machine without a GPU,
are listed as NOT RUN. They are never counted as passed.
"""
import argparse
import os
import shlex
import signal
import struct
import subprocess
import sys
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

import reference

MODES = {1: "L", 2: "LA", 3: "RGB", 4: "RGBA"}
FACTORS = ["1", "1.1", "2", "2.5", "3", "10", "1000"]
SIZES = [(1, 1), (1, 37), (41, 1), (13, 17), (64, 48), (97, 101), (240, 160)]
USAGE, FILE, MEMORY, GPU = 2, 3, 4, 5

MPI = {"scale_mpi", "scale_mpi_omp", "scale_mpi_omp_cuda"}
CUDA = {"scale_cuda", "scale_cuda_sharedmem", "scale_mpi_omp_cuda"}
ALL = ["scale_seq", "scale_mpi", "scale_mpi_omp", "scale_cuda",
       "scale_cuda_sharedmem", "scale_mpi_omp_cuda"]


def random_image(height, width, channels, seed=0):
    rng = np.random.default_rng([seed, height, width, channels])
    image = rng.integers(0, 256, (height, width, channels), dtype=np.uint8)
    if channels in (2, 4):  # include many fully clear and fully opaque pixels
        alpha = image[..., -1]
        alpha[rng.random((height, width)) < 0.4] = 0
        alpha[rng.random((height, width)) < 0.3] = 255
    return image


def save_png(path, image):
    data = image[..., 0] if image.shape[2] == 1 else image
    Image.fromarray(data).save(path)


def read_pixels(path):
    with Image.open(path) as opened:
        data = np.array(opened)
    return data[..., None] if data.ndim == 2 else data


def run_with_timeout(command, seconds=60, **kwargs):
    """Like subprocess.run, but a stuck program becomes a failed test. mpirun is
    asked to stop first, so that it also stops its ranks."""
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, start_new_session=True,
                               **kwargs)
    try:
        stdout, stderr = process.communicate(timeout=seconds)
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            process.kill()
        else:
            os.killpg(process.pid, signal.SIGTERM)
        try:
            process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
        return subprocess.CompletedProcess(command, 124, "", f"STUCK: stopped after {seconds} s")


class Runner:
    def __init__(self, program, folder, mpi):
        self.name = program.stem
        self.program = program
        self.folder = folder
        self.mpi = mpi

    def run(self, arguments, ranks=3, **kwargs):
        command = [str(self.program), *map(str, arguments)]
        if self.name in MPI:
            command = [*self.mpi, str(ranks), *command]
        return run_with_timeout(command, cwd=self.folder, **kwargs)


# ---------- Pixel tests ----------

def pixel_cases(name):
    """Yields (height, width, channels, factor, ranks, options)."""
    # Large enough for MPI and the GPU to behave as they do with real pictures.
    # The hybrid once passed every small test and still got stuck on a large image.
    large = [["--threads", "2", "--gpu-share", share] for share in ("50", "100")] \
        if name == "scale_mpi_omp_cuda" else [[]]
    for options in large:
        yield 2000, 2000, 4, "10", 2 if name in MPI else 1, options

    if name == "scale_seq":
        for h, w in SIZES:
            for c in MODES:
                for f in FACTORS:
                    yield h, w, c, f, 1, []
        return
    # (size, channels, factor): fractional and whole factors, thin images,
    # fewer output rows than workers, and a plain copy.
    basic = [((97, 101), 4, "2.5"), ((240, 160), 3, "10"), ((97, 101), 1, "1.1"),
             ((41, 1), 2, "3"), ((1, 37), 4, "2"), ((1, 1), 3, "1"),
             ((64, 48), 4, "1"), ((64, 48), 4, "1000")]
    if name in ("scale_cuda", "scale_cuda_sharedmem"):
        setups = [(1, []), (1, ["--gpu-rows", "1"]), (1, ["--gpu-rows", "5"])]
    elif name == "scale_mpi":
        setups = [(r, []) for r in (1, 2, 3, 4, 7)]
    elif name == "scale_mpi_omp":
        setups = [(r, ["--threads", str(t)]) for r in (1, 3) for t in (1, 2, 5)] + [(2, [])]
    else:
        setups = [(r, ["--threads", "2", "--gpu-share", str(s)])
                  for r in (1, 3) for s in (0, 50, 100)] + [(2, ["--gpu-rows", "3"])]
    for ranks, options in setups:
        for (h, w), c, f in basic:
            yield h, w, c, f, ranks, options


def check_pixels(runner, index, case):
    h, w, c, factor, ranks, options = case
    label = f"{w}x{h} {MODES[c]} factor {factor} ranks {ranks} {' '.join(options)}"
    source = runner.folder / f"px{index}.png"
    target = runner.folder / f"px{index}_out.png"
    image = random_image(h, w, c)
    save_png(source, image)
    result = runner.run([source.name, target.name, factor, *options], ranks)
    if result.returncode:
        return label, f"exit {result.returncode}: {result.stderr.strip()[-300:]}"
    actual, expected = read_pixels(target), reference.shrink(image, float(factor))
    if actual.shape != expected.shape:
        return label, f"shape {actual.shape}, expected {expected.shape}"
    if not (actual == expected).all():
        return label, f"{int((actual != expected).sum())} bytes differ"
    return label, None


# ---------- Error, format and warning tests ----------

def png_header_only(width, height):
    def chunk(kind, body):
        return (struct.pack(">I", len(body)) + kind + body
                + struct.pack(">I", zlib.crc32(kind + body)))
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\0" * 64)) + chunk(b"IEND", b""))


def make_fixtures(folder):
    photo = random_image(30, 40, 3)
    save_png(folder / "ok.png", photo)
    save_png(folder / "alpha.png", random_image(30, 40, 4))
    whole = (folder / "ok.png").read_bytes()
    (folder / "empty.png").write_bytes(b"")
    (folder / "text.png").write_bytes(b"this is not an image\n" * 20)
    (folder / "cut.png").write_bytes(whole[: len(whole) // 2])
    (folder / "huge.png").write_bytes(png_header_only(100000, 100000))
    (folder / "zero.png").write_bytes(png_header_only(0, 10))
    Image.fromarray(photo).save(folder / "photo.webp")
    Image.fromarray(photo).save(folder / "photo.tiff")
    (folder / "a_folder.png").mkdir()
    Image.fromarray(photo).save(folder / "ok.jpg", quality=95)
    jpeg = (folder / "ok.jpg").read_bytes()
    (folder / "cut.jpg").write_bytes(jpeg[: len(jpeg) * 2 // 3])


def error_cases(name):
    """Yields (arguments, exit code, text expected in stderr)."""
    if name not in MPI:  # some MPI launchers drop empty arguments
        yield ["ok.png", "out.png", ""], USAGE, "factor must be"
    for bad in ("abc", "2abc", "nan", "inf", "0", "-2", "-0.5", "0.5", "1e999", "0x10"):
        yield ["ok.png", "out.png", bad], USAGE, "factor must be"
    yield [], USAGE, "expected an input"
    yield ["ok.png", "out.png"], USAGE, "expected an input"
    yield ["ok.png", "out.png", "2", "extra"], USAGE, "unexpected argument"
    yield ["ok.png", "out.png", "2", "--wrong"], USAGE, "unknown option"
    if name in ("scale_mpi_omp", "scale_mpi_omp_cuda"):
        for bad in ("0", "-1", "x", "99999999999"):
            yield ["ok.png", "out.png", "2", "--threads", bad], USAGE, "--threads must be"
        yield ["ok.png", "out.png", "2", "--threads"], USAGE, "needs a value"
    if name == "scale_mpi_omp_cuda":
        for bad in ("-1", "101", "half"):
            yield ["ok.png", "out.png", "2", "--gpu-share", bad], USAGE, "--gpu-share must be"
    if name in CUDA:
        yield ["ok.png", "out.png", "2", "--gpu-rows", "0"], USAGE, "--gpu-rows must be"
    yield ["missing.png", "out.png", "2"], FILE, "cannot open input"
    yield ["a_folder.png", "out.png", "2"], FILE, "is a folder"
    yield ["empty.png", "out.png", "2"], FILE, "is empty"
    yield ["text.png", "out.png", "2"], FILE, "unknown image type"
    yield ["cut.png", "out.png", "2"], FILE, "cannot decode"
    yield ["cut.jpg", "out.png", "2"], FILE, "cannot decode"
    yield ["zero.png", "out.png", "2"], FILE, "cannot decode"
    yield ["photo.webp", "out.png", "2"], FILE, "WebP"
    yield ["photo.tiff", "out.png", "2"], FILE, "TIFF"
    yield ["huge.png", "out.png", "2"], MEMORY, "too large"
    yield ["ok.png", "out.gif", "2"], FILE, "must end in"
    yield ["ok.png", "out", "2"], FILE, "must end in"
    yield ["ok.png", "no_such_folder/out.png", "2"], FILE, "cannot write output"
    yield ["ok.png", "a_folder.png", "2"], FILE, "is a folder"
    yield ["ok.png", "ok.png", "2"], FILE, "same file"
    yield ["ok.png", "./ok.png", "2"], FILE, "same file"


def check_error(runner, case):
    arguments, code, text = case
    label = f"error case {arguments}"
    before = (runner.folder / "ok.png").read_bytes()
    result = runner.run(arguments)
    if result.returncode != code:
        return label, f"exit {result.returncode}, expected {code}: {result.stderr.strip()[-300:]}"
    if text not in result.stderr:
        return label, f"'{text}' not in message: {result.stderr.strip()[-300:]}"
    if result.stderr.count("error:") != 1:
        return label, "expected exactly one error message"
    if (runner.folder / "ok.png").read_bytes() != before:
        return label, "input file was changed"
    return label, None


def format_checks(folder, run):
    """Loading and saving is shared by all versions, so scale_seq covers it."""
    photo = random_image(30, 40, 3)

    def expect(label, source, target, factor, expected, warning=None, tolerance=0):
        result = run([source, target, factor])
        if result.returncode:
            return label, f"exit {result.returncode}: {result.stderr.strip()}"
        if warning and warning not in result.stderr:
            return label, f"missing warning '{warning}'"
        if not warning and result.stderr:
            return label, f"unexpected message: {result.stderr.strip()}"
        if expected is None:
            return label, None
        actual = read_pixels(folder / target).astype(int)
        if actual.shape != expected.shape:
            return label, f"shape {actual.shape}, expected {expected.shape}"
        if abs(actual - expected).max() > tolerance:
            return label, f"pixels differ by up to {abs(actual - expected).max()}"
        return label, None

    small = reference.shrink(photo, 2)
    for extension in ("bmp", "tga", "ppm"):
        Image.fromarray(photo).save(folder / f"in.{extension}")
        yield expect(f"read {extension}", f"in.{extension}", f"r_{extension}.png", "2", small)
    for extension in ("bmp", "tga", "PNG"):
        yield expect(f"write {extension}", "ok.png", f"w.{extension}", "2", small)
    for extension in ("jpg", "jpeg"):
        yield expect(f"write {extension}", "ok.png", f"w.{extension}", "10",
                     reference.shrink(photo, 10), tolerance=40)

    palette = Image.fromarray(photo).quantize(16)
    for extension in ("png", "gif"):
        palette.save(folder / f"pal.{extension}")
    colours = np.array(palette.convert("RGB"))
    yield expect("palette png", "pal.png", "pal_out.png", "2", reference.shrink(colours, 2))
    opaque = np.dstack([colours, np.full(colours.shape[:2], 255, np.uint8)])
    yield expect("gif", "pal.gif", "gif_out.png", "2", reference.shrink(opaque, 2))
    frames = [Image.fromarray(random_image(8, 8, 3, s)).quantize(8) for s in (1, 2)]
    frames[0].save(folder / "anim.gif", save_all=True, append_images=frames[1:])
    first = np.array(frames[0].convert("RGB"))
    first = np.dstack([first, np.full((8, 8), 255, np.uint8)])
    yield expect("animated gif uses first frame", "anim.gif", "anim.png", "2",
                 reference.shrink(first, 2))

    deep = (random_image(20, 20, 1)[..., 0].astype(np.uint16) << 8) | 7
    Image.fromarray(deep).save(folder / "deep.png")
    yield expect("16-bit png", "deep.png", "deep_out.png", "2",
                 reference.shrink((deep >> 8).astype(np.uint8)[..., None], 2),
                 warning="reduced to 8 bits")

    # A smooth picture keeps JPEG decoder differences small.
    yy, xx = np.mgrid[0:24, 0:40]
    smooth = np.dstack([xx * 6, yy * 10, xx * 3 + yy * 5]).astype(np.uint8)
    for orientation in range(1, 9):
        exif = Image.Exif()
        exif[0x0112] = orientation
        path = folder / f"exif{orientation}.jpg"
        Image.fromarray(smooth).save(path, quality=100, subsampling=0, exif=exif)
        with Image.open(path) as opened:
            upright = np.array(ImageOps.exif_transpose(opened))
        yield expect(f"exif orientation {orientation}", path.name,
                     f"exif{orientation}.png", "1", upright, tolerance=4)
    damaged = bytearray((folder / "exif6.jpg").read_bytes())
    start = damaged.index(b"Exif\0\0") + 6
    damaged[start + 4:start + 8] = b"\xff\xff\xff\xff"
    (folder / "bad_exif.jpg").write_bytes(damaged)
    yield expect("damaged exif is ignored", "bad_exif.jpg", "bad_exif.png", "1", None)

    alpha = random_image(30, 40, 4)
    scaled = reference.shrink(alpha, 2).astype(int)
    a = scaled[..., 3:]
    blended = (scaled[..., :3] * a + 255 * (255 - a) + 127) // 255
    yield expect("alpha to bmp", "alpha.png", "alpha.bmp", "2", blended,
                 warning="blending onto white")
    yield expect("factor larger than image", "ok.png", "tiny.png", "500",
                 reference.shrink(photo, 500), warning="larger than")

    save_png(folder / "long.png", random_image(1, 70000, 1))
    result = run(["long.png", "long.jpg", "1"])
    yield "jpeg side limit", None if result.returncode == FILE and "65535" in result.stderr \
        else f"exit {result.returncode}: {result.stderr}"

    result = run(["--help"])
    yield "--help", None if result.returncode == 0 and "Usage" in result.stdout else "failed"
    yield "failed save keeps the old output", failed_save(folder, run)


def failed_save(folder, run):
    """Make the final write fail and check that nothing is damaged."""
    target = folder / "keep.png"
    target.write_bytes(b"old content")
    if os.name == "nt":
        with open(target, "rb"):  # Windows refuses to replace an open file
            result = run(["ok.png", "keep.png", "1"])
    else:
        import resource
        import signal

        def limit_file_size():
            signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
            resource.setrlimit(resource.RLIMIT_FSIZE, (500, 500))
        result = run(["ok.png", "keep.png", "1"], preexec_fn=limit_file_size)
    if result.returncode != FILE or "could not write" not in result.stderr:
        return f"exit {result.returncode}: {result.stderr.strip()}"
    if target.read_bytes() != b"old content":
        return "old output was damaged"
    return None


# ---------- Main ----------

def test_program(program, mpi, jobs):
    failures, count, not_run = [], 0, []
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        make_fixtures(folder)
        runner = Runner(program, folder, mpi)

        cases = list(pixel_cases(runner.name))
        if runner.name in CUDA:
            probe = runner.run(["ok.png", "probe.png", "2"], 1)
            if probe.returncode == GPU:
                keep = [k for k in cases if "--gpu-share" in k[5] and "0" in k[5]]
                not_run.append(f"{len(cases) - len(keep)} pixel tests (no usable GPU)")
                cases = keep

        with ThreadPoolExecutor(jobs) as pool:
            results = list(pool.map(lambda pair: check_pixels(runner, *pair), enumerate(cases)))
            results += pool.map(lambda case: check_error(runner, case), error_cases(runner.name))
        if runner.name == "scale_seq":
            results += format_checks(folder, runner.run)
        leftovers = [p.name for p in folder.iterdir() if ".tmp" in p.name]
        results.append(("no temporary files left", str(leftovers) if leftovers else None))
        results.append(("no output after an error",
                        "out.png exists" if (folder / "out.png").exists() else None))
        count = len(results)
        failures = [r for r in results if r[1]]
    return count, failures, not_run


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bin", default="build", type=Path)
    parser.add_argument("--only", nargs="*", default=ALL, choices=ALL)
    parser.add_argument("--mpi", default="mpirun --oversubscribe --bind-to none -np",
                        help="MPI launcher, ending just before the number of ranks")
    parser.add_argument("--jobs", type=int, default=4, help="tests run at the same time")
    options = parser.parse_args()
    mpi = [part.strip('"') for part in shlex.split(options.mpi, posix=os.name != "nt")]

    reference.self_check()
    failed = False
    for name in options.only:
        found = [p for p in (options.bin / name, options.bin / f"{name}.exe") if p.is_file()]
        if not found:
            print(f"{name}: NOT RUN (not built)")
            continue
        count, failures, not_run = test_program(found[0].resolve(), mpi, options.jobs)
        print(f"{name}: {count - len(failures)}/{count} passed"
              + "".join(f"; NOT RUN: {text}" for text in not_run))
        for label, reason in failures:
            print(f"  FAIL {label}\n       {reason}")
        failed = failed or bool(failures)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
