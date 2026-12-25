#version 450
#extension GL_GOOGLE_include_directive : require
#include "inputs.glsl"
// Steps 1 and 2: the blending of the GPU does the rest,
//   new = color * alpha + old * (1 - alpha)
// which is right if everything comes from back to front.
layout(location = 0) out vec4 outColor;

void main() {
  vec4 c = fragment();
  outColor = vec4(c.rgb * c.a, c.a);
}
