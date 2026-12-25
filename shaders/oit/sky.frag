#version 450
#extension GL_GOOGLE_include_directive : require
#include "frame.glsl"
layout(location = 0) in vec2 inNdc;
layout(location = 0) out vec4 outColor;

void main() {
  outColor = vec4(skyColor(normalize(mat3(frame.inverseView) * vec3(inNdc * frame.lens.xy, 1.0))), 1.0);
}
