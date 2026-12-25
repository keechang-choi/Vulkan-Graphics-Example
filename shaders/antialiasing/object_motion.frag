#version 450
#extension GL_GOOGLE_include_directive : require
#include "object.glsl"
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec2 outMotion;

void main() {
  outColor = finish(shadeObject());
  outMotion = motion(inNow, inBefore);
}
