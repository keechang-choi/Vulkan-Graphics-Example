#version 450
#extension GL_GOOGLE_include_directive : require
#include "../common/tonemap.glsl"
// Step 6, pass 1 of 3 (after SMAA, Jimenez et al. 2012): is there an edge to
// the pixel on the left (r) and to the one above (g)?
layout(set = 0, binding = 0) uniform sampler2D image;
layout(location = 0) out vec2 outEdges;

float luma(ivec2 offset) {
  ivec2 p = clamp(ivec2(gl_FragCoord.xy) + offset, ivec2(0), textureSize(image, 0) - 1);
  return dot(encode(texelFetch(image, p, 0).rgb), vec3(0.299, 0.587, 0.114));
}

void main() {
  float M = luma(ivec2(0));
  float L = luma(ivec2(-1, 0)), T = luma(ivec2(0, -1));
  vec2 delta = abs(M - vec2(L, T));
  outEdges = step(0.06, delta);
  if (outEdges.x + outEdges.y == 0.0) return;
  // A much stronger edge next to it is the one that the eye sees.
  float strongest = max(max(delta.x, delta.y), max(abs(M - luma(ivec2(1, 0))), abs(M - luma(ivec2(0, 1)))));
  strongest = max(strongest, max(abs(L - luma(ivec2(-2, 0))), abs(T - luma(ivec2(0, -2)))));
  outEdges *= step(strongest, 2.0 * delta);
}
