#version 450
#extension GL_GOOGLE_include_directive : require
#include "splat.glsl"
layout(location = 0) in vec2 inPosition;
layout(location = 1) flat in vec4 inColor;
layout(location = 2) flat in uint inIndex;
layout(location = 0) out vec4 outColor;  // color times opacity, opacity
layout(push_constant) uniform Pass { int mode; } pass;
const int SOFT = 0, SOLID = 1, STOCHASTIC = 2;

uint hash(uint x) {  // PCG
  x = x * 747796405u + 2891336453u;
  x = ((x >> ((x >> 28) + 4u)) ^ x) * 277803737u;
  return (x >> 22) ^ x;
}

void main() {
  float r2 = dot(inPosition, inPosition);
  if (r2 > EXTENT * EXTENT) discard;
  float alpha = min(inColor.a * exp(-0.5 * r2), 1.0);
  if (pass.mode == SOLID) {
    // Up to one standard deviation, darker at the border
    if (r2 > 1.0) discard;
    outColor = vec4(inColor.rgb * (1.0 - 0.45 * r2 * r2), 1.0);
  } else if (pass.mode == STOCHASTIC) {
    // There or not there, as often as it is opaque: no order is needed.
    uint pixel = uint(gl_FragCoord.y) * uint(frame.size.x) + uint(gl_FragCoord.x);
    uint random = hash(pixel ^ hash(inIndex ^ hash(frame.seed)));
    if (float(random >> 8) / 16777216.0 >= alpha) discard;
    outColor = vec4(inColor.rgb, 1.0);
  } else {
    outColor = vec4(inColor.rgb * alpha, alpha);
  }
}
