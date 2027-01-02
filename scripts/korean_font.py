"""A small font with only the Korean letters that the example sky shows.
Needs: pip install fonttools

korean_font.py <NotoSansKR-VF.ttf> <text file> <output.hpp>"""
import io
import re
import struct
import sys
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

source, text, output = map(Path, sys.argv[1:4])
letters = sorted(set(re.findall("[\uac00-\ud7a3]", text.read_text("utf-8"))))
font = TTFont(source)
notice = font["name"].getDebugName(0)
options = subset.Options()
options.layout_features = []
options.hinting = False
options.notdef_outline = True
options.name_IDs = [0, 1, 2, 13, 14]
subsetter = subset.Subsetter(options)
subsetter.populate(text="".join(letters))
subsetter.subset(font)
font = instantiateVariableFont(font, {"wght": 500})
data = io.BytesIO()
font.save(data)
data = data.getvalue()
size = len(data)
data += b"\0" * (-size % 4)
words = struct.unpack(f"<{len(data) // 4}I", data)
lines = [
    ", ".join(f"0x{w:08x}" for w in words[i:i + 6])
    for i in range(0, len(words), 6)
]
output.write_text(
    f"""#pragma once

// Made by scripts/korean_font.py: {len(letters)} letters of Noto Sans KR.
// {notice}
// This font is licensed under the SIL Open Font License, Version 1.1:
// https://openfontlicense.org
// clang-format off

namespace vge {{
constexpr unsigned int kKoreanFontSize = {size};  // bytes
constexpr unsigned int kKoreanFont[] = {{
"""
    + ",\n".join(lines)
    + "};\n}  // namespace vge\n",
    encoding="utf-8",
    newline="\n",
)
print(len(letters), "letters,", size, "bytes")
