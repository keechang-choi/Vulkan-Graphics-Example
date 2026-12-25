"""Translates one shader to WGSL for the web build.

  python scripts/glsl_to_wgsl.py <tint> <glslang> <in.vert|frag|comp> <out.wgsl>
  python scripts/glsl_to_wgsl.py <tint> --imgui <imgui_impl_vulkan.cpp> <out dir>

glslang makes SPIR-V (with VGE_WEB defined), Tint makes WGSL from that. What
WebGPU lacks is replaced on the way. src/webgpu/vk_webgpu.cpp does the other
half of each of these:

- Combined image samplers. Tint splits them into a texture and a sampler with
  the next binding number. If that number is taken, it silently renumbers the
  bindings behind it, so every binding b becomes 2 * b first.
- More than 4 descriptor sets: sets 2 * n and 2 * n + 1 share group n, the
  bindings of the second one start at SET_STRIDE.
- Push constants, which only some browsers have and limit to 64 bytes: they
  become a uniform buffer.
- Points bigger than a pixel: a vertex shader that writes gl_PointSize becomes
  one that draws a square of 6 vertices for each instance.
- Atomic operations on images, and images that a shader both reads and writes:
  they become storage buffers.
- Arrays and work groups with the size of a specialization constant. Tint cannot
  read the former, and silently turns the latter into a size of 1.
- A clip space with y pointing down: the output of vertex shaders is flipped.
"""

import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

SPIRV_MAGIC = 0x07230203
OP_DECORATE = 71
DECORATION_BINDING = 33
DECORATION_DESCRIPTOR_SET = 34

SET_STRIDE = 400
# The size of the viewport, for points. Becomes binding 900 of group 0.
VIEWPORT_BINDING = 450
PUSH_CONSTANT_BINDING = 902  # in the WGSL, group 0
POINT_COORD_LOCATION = 15
# Stands for an array size that is a specialization constant.
SIZE_PLACEHOLDER = 7919


def points_vertex(glsl: str) -> str:
    glsl = re.sub(r"out gl_PerVertex\s*\{.*?\};", "", glsl, flags=re.DOTALL)
    glsl = glsl.replace("gl_VertexIndex", "gl_InstanceIndex")
    glsl = glsl.replace("gl_PointSize", "vge_PointSize")
    glsl = re.sub(r"\bvoid\s+main\s*\(\s*\)", "void vge_main()", glsl)
    version, rest = glsl.split("\n", 1) if glsl.startswith("#version") else (
        re.match(r"\s*(#version[^\n]*)\n(.*)", glsl, re.DOTALL).groups()
    )
    return f"""{version}
float vge_PointSize = 1.0;
layout(location = {POINT_COORD_LOCATION}) out vec2 vge_PointCoord;
layout(set = 0, binding = {VIEWPORT_BINDING}) uniform VgeViewport {{
  vec4 vge_viewport;
}};
{rest}
void main() {{
  vge_main();
  const vec2 corners[6] = vec2[](vec2(0, 0), vec2(1, 0), vec2(0, 1),
                                 vec2(0, 1), vec2(1, 0), vec2(1, 1));
  vge_PointCoord = corners[gl_VertexIndex];
  gl_Position.xy += (vge_PointCoord * 2.0 - 1.0) * max(vge_PointSize, 1.0) /
                    vge_viewport.xy * gl_Position.w;
}}
"""


def points_fragment(glsl: str) -> str:
    glsl = glsl.replace("gl_PointCoord", "vge_PointCoord")
    return re.sub(
        r"(#version[^\n]*\n)",
        rf"\1layout(location = {POINT_COORD_LOCATION}) in vec2 vge_PointCoord;\n",
        glsl,
        count=1,
    )


def images(glsl: str) -> str:
    """Replaces what WebGPU cannot do with storage textures."""
    declaration = re.compile(
        r"layout\(set = (\d+), binding = (\d+), (r32ui|rgba8)\) uniform (u?image2D) (\w+);"
    )
    macros = """
#define vge_texel(img, p) img.texels[(p).y * img.size.x + (p).x]
#define vge_load_r32ui(img, p) uvec4(vge_texel(img, p), 0u, 0u, 1u)
#define vge_load_rgba8(img, p) unpackUnorm4x8(vge_texel(img, p))
#define vge_store_r32ui(img, p, v) vge_texel(img, p) = (v).r
#define vge_store_rgba8(img, p, v) vge_texel(img, p) = packUnorm4x8(v)
#define vge_add(img, p, v) atomicAdd(vge_texel(img, p), v)
"""
    changed = False
    for m in list(declaration.finditer(glsl)):
        group, binding, texel, kind, name = m.groups()
        if texel == "rgba8" and not re.search(rf"imageLoad\({name}\b", glsl):
            glsl = glsl.replace(m[0], m[0].replace("uniform", "uniform writeonly"))
            continue
        changed = True
        glsl = glsl.replace(
            m[0],
            f"layout(std430, set = {group}, binding = {binding}) buffer vge_{name} "
            f"{{ ivec4 size; uint texels[]; }} {name};",
        )
        glsl = re.sub(rf"imageSize\({name}\)", f"{name}.size.xy", glsl)
        glsl = re.sub(rf"imageLoad\({name}\b", f"vge_load_{texel}({name}", glsl)
        glsl = re.sub(rf"imageStore\({name}\b", f"vge_store_{texel}({name}", glsl)
        glsl = re.sub(rf"imageAtomicAdd\({name}\b", f"vge_add({name}", glsl)
    if changed:
        glsl = re.sub(r"(#version[^\n]*\n)", lambda m: m[1] + macros, glsl, count=1)
    return glsl


def array_sizes(glsl: str) -> tuple[str, int | None]:
    """Returns the id of the constant that is the size of a shared array."""
    for constant, name in re.findall(
        r"constant_id\s*=\s*(\d+)\s*\)\s*const\s+int\s+(\w+)", glsl
    ):
        glsl, count = re.subn(
            rf"(\bshared\s[^;]*\[)\s*{name}\s*\]", rf"\g<1>{SIZE_PLACEHOLDER}]", glsl
        )
        if count:
            return glsl, int(constant)
    return glsl, None


def restore_array_size(wgsl: str, constant: int) -> str:
    override = re.search(rf"@id\({constant}u?\) override (\w+)", wgsl)
    if not override:
        raise ValueError(f"no override with id {constant}")
    # Tint may clamp indices with size - 1.
    wgsl = wgsl.replace(f"{SIZE_PLACEHOLDER}u", f"u32({override[1]})")
    if str(SIZE_PLACEHOLDER) in wgsl or str(SIZE_PLACEHOLDER - 1) in wgsl:
        raise ValueError("array size not replaced everywhere")
    return wgsl


def restore_workgroup_size(wgsl: str, constants: dict[str, int]) -> str:
    size = re.search(r"@workgroup_size\((\w+), (\w+), (\w+)\)", wgsl)
    if not size:
        raise ValueError("no @workgroup_size")
    names = list(size.groups())
    for axis, constant in constants.items():
        override = re.search(rf"@id\({constant}u?\) override (\w+)", wgsl)
        if not override:
            raise ValueError(f"no override with id {constant}")
        names["xyz".index(axis)] = override[1]
    return wgsl.replace(size[0], f"@workgroup_size({', '.join(names)})")


def change_bindings(spirv: bytes) -> bytes:
    words = list(struct.unpack(f"<{len(spirv) // 4}I", spirv))
    if words[0] != SPIRV_MAGIC:
        raise ValueError("not a SPIR-V file")
    sets, bindings = {}, {}  # id -> index of the word with the number
    i = 5
    while i < len(words):
        count, op = words[i] >> 16, words[i] & 0xFFFF
        if op == OP_DECORATE and words[i + 2] == DECORATION_BINDING:
            bindings[words[i + 1]] = i + 3
        if op == OP_DECORATE and words[i + 2] == DECORATION_DESCRIPTOR_SET:
            sets[words[i + 1]] = i + 3
        i += count
    for variable, at in bindings.items():
        descriptor_set = words[sets[variable]]
        words[sets[variable]] = descriptor_set // 2
        words[at] = words[at] * 2 + descriptor_set % 2 * SET_STRIDE
    return struct.pack(f"<{len(words)}I", *words)


def push_constants(wgsl: str) -> str:
    wgsl = re.sub(r"(enable|requires) immediate_address_space;\n", "", wgsl)
    return re.sub(
        r"var<immediate> ?(\w+) : ([^;]+);",
        rf"@group(0u) @binding({PUSH_CONSTANT_BINDING}u) var<uniform> \1 : \2;",
        wgsl,
    )


def drop_unused_samplers(wgsl: str) -> str:
    """Of textures that are only read with texelFetch(), see reflect()."""
    wgsl = re.sub(r"\n *_ = \w+_sampler;", "", wgsl)
    for declaration, name in re.findall(
        r"(\n@group[^\n]* var (\w+_sampler) : sampler;)", wgsl
    ):
        if len(re.findall(rf"\b{name}\b", wgsl)) == 1:
            wgsl = wgsl.replace(declaration, "")
    return wgsl


def check_bindings(wgsl: str) -> None:
    for binding, kind in re.findall(r"@binding\((\d+)u\) var[^:]*: (\w+)", wgsl):
        if (int(binding) % 2 == 1) != (kind == "sampler"):
            raise ValueError(f"unexpected binding {binding} for a {kind}")


def flip_y(wgsl: str) -> str:
    """Negates the y of @builtin(position) in the value a vertex shader returns."""
    if "@vertex" not in wgsl:
        return wgsl
    entry = wgsl.index("@vertex")
    returned = re.search(r"return (.+);\n}\s*$", wgsl[entry:])
    member = re.search(r"@builtin\(position\)\s+(?:@invariant\s+)?(\w+)\s*:", wgsl[:entry])
    direct = re.search(r"->\s*@builtin\(position\)", wgsl[entry:])
    if not returned or not (member or direct):
        raise ValueError("no position output found in the vertex shader")
    target = "vge_out" if direct else f"vge_out.{member.group(1)}"
    return (
        wgsl[: entry + returned.start()]
        + f"var vge_out = {returned.group(1)};\n"
        + f"  {target}.y = -{target}.y;\n"
        + "  return vge_out;\n}\n"
    )


def run_tint(tint: str, path: Path) -> str:
    # Without -o: with it, tint exits with 0 even after an error.
    result = subprocess.run(
        [tint, "--format", "wgsl", "--allow-non-uniform-derivatives", str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.returncode != 0:
        raise ValueError(result.stderr.strip()[-2000:])
    return result.stdout


def translate(
    tint: str,
    spirv: bytes,
    target: Path,
    size_constant: int | None = None,
    local_size: dict[str, int] = {},
) -> None:
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "in.spv"
        source.write_bytes(change_bindings(spirv))
        wgsl = drop_unused_samplers(push_constants(run_tint(tint, source)))
        check_bindings(wgsl)
        wgsl = flip_y(wgsl)
        if size_constant is not None:
            wgsl = restore_array_size(wgsl, size_constant)
        if local_size:
            wgsl = restore_workgroup_size(wgsl, local_size)
        # Still valid after the change above?
        checked = Path(directory) / "out.wgsl"
        checked.write_text(wgsl, encoding="utf-8", newline="\n")
        run_tint(tint, checked)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(wgsl, encoding="utf-8", newline="\n")


def compile_glsl(
    glslang: str, source: Path
) -> tuple[bytes, int | None, dict[str, int]]:
    glsl = source.read_text(encoding="utf-8").lstrip()
    if source.suffix == ".vert" and "gl_PointSize" in glsl:
        glsl = points_vertex(glsl)
    if source.suffix == ".frag" and "gl_PointCoord" in glsl:
        glsl = points_fragment(glsl)
    local_size = {
        axis: int(constant)
        for axis, constant in re.findall(r"local_size_([xyz])_id\s*=\s*(\d+)", glsl)
    }
    # barrier() covers shared memory by itself, in WGSL too.
    glsl = re.sub(r"memoryBarrierShared\(\);\s*barrier\(\);", "barrier();", glsl)
    glsl, size_constant = array_sizes(images(glsl))
    with tempfile.TemporaryDirectory() as directory:
        changed = Path(directory) / source.name
        changed.write_text(glsl, encoding="utf-8", newline="\n")
        result = subprocess.run(
            [glslang, "-V", "-DVGE_WEB", f"-I{source.parent}", str(changed)]
            + ["-o", str(changed) + ".spv"],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise ValueError(result.stdout[-2000:])
        return Path(str(changed) + ".spv").read_bytes(), size_constant, local_size


def imgui_shader(backend: str, stage: str) -> bytes:
    """The SPIR-V that the Vulkan backend of ImGui has as an array."""
    array = re.search(
        rf"__glsl_shader_{stage}_spv\[\] =\s*\{{(.*?)\}};", backend, re.DOTALL
    )
    if not array:
        raise ValueError(f"no {stage} shader in the ImGui backend")
    words = [int(word, 16) for word in re.findall(r"0x[0-9a-fA-F]+", array[1])]
    return struct.pack(f"<{len(words)}I", *words)


def main(args: list[str]) -> None:
    if len(args) == 4 and args[1] == "--imgui":
        backend = Path(args[2]).read_text(encoding="utf-8")
        for stage in ("vert", "frag"):
            spirv = imgui_shader(backend, stage)
            translate(args[0], spirv, Path(args[3]) / f"imgui.{stage}.wgsl")
    elif len(args) == 4:
        spirv, *sizes = compile_glsl(args[1], Path(args[2]))
        translate(args[0], spirv, Path(args[3]), *sizes)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except ValueError as error:
        sys.exit(f"{sys.argv[-2]}: {error}")
