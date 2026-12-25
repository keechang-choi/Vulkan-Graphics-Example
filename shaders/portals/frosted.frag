#version 450
#extension GL_GOOGLE_include_directive : require
#include "world.glsl"
#include "clip.glsl"

// Rough glass: a blurred copy of what is already in the picture
layout(set = 0, binding = 6) uniform sampler2D sceneCopy;
layout(location = 0) out vec4 outColor;

void main() {
  clip();
  vec2 uv = gl_FragCoord.xy / frame.lens.zw;
  // A smaller mip level is blurred, but blocky. Some points around hide that.
  float level = frame.frosted.y;
  vec2 radius = exp2(level) * 0.9 / frame.lens.zw;
  vec3 sum = vec3(0.0);
  for (int i = 0; i < 16; i++) {
    float angle = float(i) * 2.39996;  // golden angle: even points in a disk
    vec2 offset = sqrt((float(i) + 0.5) / 16.0) * vec2(cos(angle), sin(angle));
    sum += textureLod(sceneCopy, uv + offset * radius, max(level - 1.0, 0.0)).rgb;
  }
  outColor = vec4(sum / 16.0 * 0.92, 1.0);
}
