#version 450
#extension GL_GOOGLE_include_directive : require
#include "frame.glsl"
#include "../common/tonemap.glsl"
layout(location = 0) in vec2 inNdc;
layout(location = 0) out vec4 outColor;

void main() {
  vec3 d = mat3(frame.inverseView) * vec3((inNdc - pass.jitter) * frame.lens.xy, 1.0);
  vec3 color = skyColor(normalize(d));
  if ((pass.flags & kShowPartial) != 0) color = vec3(0.1);
  else if ((pass.flags & kHdr) == 0) color = toneMap(color);
  outColor = vec4(color, 1.0);
}
