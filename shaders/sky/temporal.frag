#version 450
#extension GL_GOOGLE_include_directive : require
#include "frame.glsl"
#include "air.glsl"
// Puts the small pictures of the last frames together to one of full size.
layout(set = 1, binding = 0) uniform sampler2D clouds;
layout(set = 1, binding = 1) uniform sampler2D distances;
layout(set = 1, binding = 2) uniform sampler2D history;
layout(location = 0) in vec2 inNdc;
layout(location = 0) out vec4 outColor;

void main() {
  vec2 pixel = floor(gl_FragCoord.xy), uv = gl_FragCoord.xy / frame.size.xy;
  vec2 small = gl_FragCoord.xy / frame.steps.z;
  ivec2 at = ivec2(small), last = ivec2(frame.size.zw) - 1;
  vec4 now = textureLod(clouds, small / frame.size.zw, 0.0);
  float t = 1e6;
  vec4 mean = vec4(0.0), square = vec4(0.0);
  for (int y = -1; y <= 1; y++)
    for (int x = -1; x <= 1; x++) {
      ivec2 q = clamp(at + ivec2(x, y), ivec2(0), last);
      vec4 c = texelFetch(clouds, q, 0);
      mean += c;
      square += c * c;
      t = min(t, texelFetch(distances, q, 0).x);
    }
  mean /= 9.0;
  vec4 spread = sqrt(max(square / 9.0 - mean * mean, vec4(0.0)));
  outColor = now;
  if (frame.steps.w > 0.5) return;

  // Where it was in the frame before: the wind has moved it.
  vec3 d = directionOf(uv, frame.view, frame.lens).xyz;
  float h = heightAt(kEye, d.y, t);
  vec2 moved = frame.lowMoved.zw;
  if (h > frame.high.x - 0.5) moved = frame.highMoved.zw;
  else if (h > frame.mid.x - 0.3) moved = frame.midMoved.zw;
  vec3 before = d * t + vec3(moved.x, 0.0, moved.y);
  vec3 place = placeOf(normalize(before), frame.previousView, frame.previousLens);
  if (place.z < 0.5 || any(lessThan(place.xy, vec2(0.0))) || any(greaterThan(place.xy, vec2(1.0)))) return;
  vec4 old = textureLod(history, place.xy, 0.0);
  float wide = 1.6;
  old = clamp(old, mean - wide * spread - 1e-4, mean + wide * spread + 1e-4);

  int scale = int(frame.steps.z);
  // The small picture has looked at one pixel of each block.
  float mine = 1.0;
  if (scale > 1) {
    int blocks = scale * scale, n = int(frame.steps.y);
    int k = (n * (scale > 2 ? 7 : 1)) % blocks;
    if (scale == 2) k = k == 1 ? 3 : k == 2 ? 1 : k == 3 ? 2 : 0;
    mine = all(equal(ivec2(pixel) % scale, ivec2(k % scale, k / scale))) ? 1.0 : 0.0;
  }
  if (mine > 0.5) now = texelFetch(clouds, min(at, last), 0);
  outColor = mix(old, now, scale == 1 ? 0.09 : mine > 0.5 ? 0.22 : 0.04);
}
