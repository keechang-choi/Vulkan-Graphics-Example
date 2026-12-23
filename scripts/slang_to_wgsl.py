"""Compiles one entry point of a Slang file to WGSL for the web build.

  python scripts/slang_to_wgsl.py <tint> <slangc> <in.slang> <entry> <out.wgsl> [slangc options]

Unlike glsl_to_wgsl.py this changes next to nothing: shaders/common/vge.slang
does what WebGPU needs. Only the work group size, which slangc cannot take from
specialization constants, is put in here. Tint checks the result.
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

from glsl_to_wgsl import run_tint

# Of GROUP_SIZE in vge.slang -> id of the constant, as in the C++ code
GROUP_SIZES = {"7919": 2, "7907": 3, "7901": 4}


def group_size(wgsl: str) -> str:
    for number, constant in GROUP_SIZES.items():
        wgsl, count = re.subn(
            rf"(@workgroup_size\([^)]*)\b{number}\b", rf"\1vge_size_{constant}", wgsl
        )
        if count:
            wgsl += f"\n@id({constant}) override vge_size_{constant} : i32 = 1i;\n"
    return wgsl


def main(tint: str, slangc: str, source: str, entry: str, target: str, *options: str):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "out.wgsl"
        result = subprocess.run(
            [slangc, source, "-entry", entry, "-target", "wgsl", "-DWEB"]
            + ["-matrix-layout-column-major", *options, "-o", str(path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if result.returncode != 0:
            raise ValueError(result.stderr[-3000:])
        wgsl = group_size(path.read_text(encoding="utf-8"))
        wgsl = re.sub(rf"\bfn {entry}\b", "fn main", wgsl)
        path.write_text(wgsl, encoding="utf-8", newline="\n")
        wgsl = run_tint(tint, path)
    # As Tint writes it for the GLSL shaders, vk_webgpu.cpp reads this.
    wgsl = re.sub(
        r"@binding\((\d+)u?\) @group\((\d+)u?\)", r"@group(\2u) @binding(\1u)", wgsl
    )
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    Path(target).write_text(wgsl, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    if len(sys.argv) < 6:
        sys.exit(__doc__)
    try:
        main(*sys.argv[1:])
    except ValueError as error:
        sys.exit(f"{sys.argv[3]}, {sys.argv[4]}: {error}")
