"""Smaller copies of the assets for the web build. Needs: pip install pillow numpy

web_assets.py <assets> <output> <path in assets>...

Textures get at most 1024 pixels and become JPEG where nothing is lost by it
(no alpha, no height map), environment maps 2048. File names stay the same, the
loaders look at the content. Everything else is copied.
"""
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

TEXTURE_SIZE = 1024
HDR_WIDTH = 2048  # the cube map made from it has faces of 512


def shrink_texture(source, target):
    image = Image.open(source)
    if image.mode not in ("RGB", "RGBA") or max(image.size) <= 512:
        shutil.copyfile(source, target)
        return
    if max(image.size) > TEXTURE_SIZE:
        image.thumbnail((TEXTURE_SIZE, TEXTURE_SIZE), Image.LANCZOS)
    if image.mode == "RGB" and "height" not in source.name:
        image.save(target, "JPEG", quality=90, subsampling=0, optimize=True)
    else:
        image.save(target, "PNG", optimize=True)
    if target.stat().st_size > source.stat().st_size:
        shutil.copyfile(source, target)


def read_hdr(path):
    """Radiance file with run length encoding, as (height, width, 4) bytes."""
    data = path.read_bytes()
    end = data.index(b"\n\n") + 2
    line_end = data.index(b"\n", end)
    y_axis, height, x_axis, width = data[end:line_end].split()
    if (y_axis, x_axis) != (b"-Y", b"+X"):
        raise ValueError(f"{path}: orientation")
    height, width = int(height), int(width)
    at = line_end + 1
    pixels = np.empty((height, 4, width), np.uint8)
    for row in pixels:
        if data[at : at + 4] != bytes((2, 2, width >> 8, width & 255)):
            raise ValueError(f"{path}: encoding")
        at += 4
        for channel in row:
            x = 0
            while x < width:
                count = data[at]
                if count > 128:
                    count -= 128
                    channel[x : x + count] = data[at + 1]
                    at += 2
                else:
                    channel[x : x + count] = np.frombuffer(data, np.uint8, count, at + 1)
                    at += 1 + count
                x += count
    return pixels.transpose(0, 2, 1)


def write_hdr(path, rgbe):
    """Without runs, which photographs hardly have."""
    height, width = rgbe.shape[:2]
    with path.open("wb") as file:
        file.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y %d +X %d\n" % (height, width))
        for row in rgbe.transpose(0, 2, 1):
            file.write(bytes((2, 2, width >> 8, width & 255)))
            for channel in row:
                line = channel.tobytes()
                for x in range(0, width, 128):
                    part = line[x : x + 128]
                    file.write(bytes((len(part),)) + part)


def shrink_hdr(source, target):
    rgbe = read_hdr(source)
    factor = rgbe.shape[1] // HDR_WIDTH
    if factor <= 1:
        shutil.copyfile(source, target)
        return
    scale = np.ldexp(1.0, rgbe[..., 3:].astype(int) - 136) * (rgbe[..., 3:] > 0)
    light = rgbe[..., :3] * scale
    height, width = light.shape[0] // factor, light.shape[1] // factor
    light = light.reshape(height, factor, width, factor, 3).mean((1, 3))
    mantissa, exponent = np.frexp(light.max(-1))
    scale = np.ldexp(256.0, -exponent)[..., None] * (mantissa > 0)[..., None]
    out = np.zeros((height, width, 4), np.uint8)
    out[..., :3] = np.minimum(light * scale, 255)
    out[..., 3] = np.where(mantissa > 0, exponent + 128, 0)
    write_hdr(target, out)


def convert(source, target):
    # Also again when this script has changed
    newest = max(source.stat().st_mtime, Path(__file__).stat().st_mtime)
    if target.exists() and target.stat().st_mtime >= newest:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    kind = source.suffix.lower()
    if kind == ".hdr":
        shrink_hdr(source, target)
    elif kind in (".png", ".jpg", ".jpeg"):
        shrink_texture(source, target)
    else:
        shutil.copyfile(source, target)


assets, output = Path(sys.argv[1]), Path(sys.argv[2])
for name in sys.argv[3:]:
    source = assets / name
    files = [f for f in source.rglob("*") if f.is_file()] if source.is_dir() else [source]
    for file in files:
        convert(file, output / file.relative_to(assets))
