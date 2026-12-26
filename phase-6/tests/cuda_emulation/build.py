"""Turn the CUDA sources into plain C++ that uses the emulated cuda_runtime.h.

    python tests/cuda_emulation/build.py <output folder>

Only the launch syntax `kernel<<<blocks, threads>>>(...)` needs rewriting.
Compile the result as C++20, with this folder before include/ in the search path.
"""
import re
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
launch = re.compile(r"(\w+)<<<(.+?), (.+?)>>>(\(.*?\));")
sources = [*root.glob("src/*.cu"), root / "include/gpu_pixel_kernel.h"]
launches = 0
for source in sources:
    text, n = launch.subn(r"emulate(\2, \3, [&] { \1\4; });", source.read_text())
    launches += n
    (out / (source.stem + (".cpp" if source.suffix == ".cu" else ".h"))).write_text(text)
assert launches == 2, f"expected 2 kernel launches, rewrote {launches}"
