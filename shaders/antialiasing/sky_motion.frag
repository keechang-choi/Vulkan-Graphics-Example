#version 450
#extension GL_GOOGLE_include_directive : require
#include "frame.glsl"
#include "../common/tonemap.glsl"
layout(location = 0) in vec2 inNdc;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec2 outMotion;

void main() {
  vec3 d = mat3(frame.inverseView) * vec3((inNdc - pass.jitter) * frame.lens.xy, 1.0);
  outColor = vec4(toneMap(skyColor(normalize(d))), 1.0);
  // Infinitely far away: only the turn of the camera moves it.
  outMotion = motion(frame.viewProjection * vec4(d, 0.0), frame.previousViewProjection * vec4(d, 0.0));
}
