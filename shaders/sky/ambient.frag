#version 450
#extension GL_GOOGLE_include_directive : require
#include "frame.glsl"
layout(set = 1, binding = 0) uniform sampler2D transmittance;
layout(set = 1, binding = 1) uniform sampler2D skyView;
#define TRANSMITTANCE transmittance
#include "air.glsl"
// 2 x 1. Average light from the sky, and from the ground that it falls on
layout(location = 0) in vec2 inNdc;
layout(location = 0) out vec4 outColor;

void main() {
  vec3 average = vec3(0.0), onGround = vec3(0.0);
  const int count = 128;
  for (int i = 0; i < count; i++) {
    float up = (float(i) + 0.5) / float(count), turn = float(i) * 2.399963;
    float s = sqrt(1.0 - up * up);
    vec2 place = skyPlace(vec3(cos(turn) * s, up, sin(turn) * s));
    vec3 l = textureLod(skyView, (place * vec2(255.0, 191.0) + 0.5) / vec2(256.0, 192.0), 0.0).rgb;
    average += l;
    onGround += l * up;
  }
  average /= float(count);
  onGround *= 2.0 * PI / float(count);
  onGround += lightAt(0.0, frame.sun.y) * max(frame.sun.y, 0.0);
  onGround += frame.moon.w * lightAt(0.0, frame.moon.y) * max(frame.moon.y, 0.0);
  outColor = vec4(gl_FragCoord.x < 1.0 ? average : onGround * 0.18 / PI, 1.0);
}
