#version 450
#extension GL_GOOGLE_include_directive : require
#include "frame.glsl"
layout(set = 1, binding = 0) uniform sampler2D transmittance;
layout(set = 1, binding = 1) uniform sampler2D many;
#define TRANSMITTANCE transmittance
#define MANY many
#include "air.glsl"
// The clear sky by direction, for sun and moon together
layout(location = 0) in vec2 inNdc;
layout(location = 0) out vec4 outColor;

void main() {
  vec2 place = (gl_FragCoord.xy - 0.5) / vec2(255.0, 191.0);
  float v = place.y * 2.0 - 1.0;
  float up = sign(v) * v * v * 0.5 * PI;
  float side = place.x * PI;
  vec2 sunSide = length(frame.sun.xz) > 1e-6 ? normalize(frame.sun.xz) : vec2(1.0, 0.0);
  vec2 across = vec2(-sunSide.y, sunSide.x);
  vec2 flat2 = sunSide * cos(side) + across * sin(side);
  vec3 d = vec3(flat2.x * cos(up), sin(up), flat2.y * cos(up));
  float ground = wayToGround(kEye, d.y);
  vec3 rest;
  outColor = vec4(throughAir(d, 0.0, ground > 0.0 ? ground : wayUpTo(kEye, d.y, kAirTop), 48, rest), 1.0);
}
