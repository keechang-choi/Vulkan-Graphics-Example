#version 450
#extension GL_GOOGLE_include_directive : require
#include "frame.glsl"
#include "air.glsl"
// Light that is left at a height, by the angle it comes from
layout(location = 0) in vec2 inNdc;
layout(location = 0) out vec4 outColor;

void main() {
  vec2 size = vec2(256.0, 64.0);
  float h, mu;
  transmittanceRay((gl_FragCoord.xy - 0.5) / (size - 1.0), h, mu);
  float way = max(wayUpTo(h, mu, kAirTop), 0.0);
  vec3 depth = vec3(0.0);
  const int steps = 60;
  float before = 0.0;
  for (int i = 0; i < steps; i++) {
    float f = float(i + 1) / float(steps), t1 = way * f * f;
    depth += airAt(heightAt(h, mu, 0.5 * (before + t1))).extinction * (t1 - before);
    before = t1;
  }
  outColor = vec4(exp(-depth), 1.0);
}
