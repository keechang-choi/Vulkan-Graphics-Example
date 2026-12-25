#version 450
#extension GL_GOOGLE_include_directive : require
#include "clip.glsl"

// One color, or only stencil and depth, for things that are cut at a plane
layout(push_constant) uniform Draw { layout(offset = 16) vec4 color; } draw;
layout(location = 0) out vec4 outColor;

void main() {
  clip();
  outColor = draw.color;
}
