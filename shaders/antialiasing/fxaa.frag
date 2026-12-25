#version 450
#extension GL_GOOGLE_include_directive : require
#include "../common/tonemap.glsl"
// Step 5, after FXAA 3.11 (Lottes 2009). Knows nothing but the finished
// picture: finds edges in the brightness, follows them to their ends, and
// moves the place where it reads the color a little across the edge.
layout(set = 0, binding = 0) uniform sampler2D image;  // linear filter
layout(push_constant) uniform Pass { uint showEdges; } pass;
layout(location = 0) out vec4 outColor;

float lumaOf(vec3 c) { return dot(encode(c), vec3(0.299, 0.587, 0.114)); }
float luma(vec2 uv) { return lumaOf(textureLod(image, uv, 0.0).rgb); }

void main() {
  vec2 texel = 1.0 / vec2(textureSize(image, 0));
  vec2 uv = gl_FragCoord.xy * texel;
  vec3 color = textureLod(image, uv, 0.0).rgb;
  outColor = vec4(color, 1.0);
  float M = lumaOf(color);
  float N = luma(uv - vec2(0, texel.y)), S = luma(uv + vec2(0, texel.y));
  float W = luma(uv - vec2(texel.x, 0)), E = luma(uv + vec2(texel.x, 0));
  float high = max(M, max(max(N, S), max(W, E))), low = min(M, min(min(N, S), min(W, E)));
  float range = high - low;
  if (pass.showEdges == 1) outColor.rgb = vec3(0.35 * M * M);
  if (range < max(0.0312, 0.125 * high)) return;

  float NW = luma(uv - texel), SE = luma(uv + texel);
  float NE = luma(uv + vec2(texel.x, -texel.y)), SW = luma(uv + vec2(-texel.x, texel.y));
  // Which way does the edge go?
  float acrossY = abs(NW + SW - 2.0 * W) + 2.0 * abs(N + S - 2.0 * M) + abs(NE + SE - 2.0 * E);
  float acrossX = abs(NW + NE - 2.0 * N) + 2.0 * abs(W + E - 2.0 * M) + abs(SW + SE - 2.0 * S);
  bool horizontal = acrossY >= acrossX;
  float before = horizontal ? N : W, after = horizontal ? S : E;
  float slopeBefore = abs(before - M), slopeAfter = abs(after - M);
  vec2 across = horizontal ? vec2(0, texel.y) : vec2(texel.x, 0);
  float slope = max(slopeBefore, slopeAfter);
  float middle = 0.5 * (M + after);
  if (slopeBefore >= slopeAfter) { across = -across; middle = 0.5 * (M + before); }
  if (pass.showEdges == 1) { outColor.rgb = horizontal ? vec3(1.0, 0.1, 0.02) : vec3(0.05, 0.3, 1.0); return; }

  // Walk along the border between the two rows of pixels, both ways, until the
  // brightness is not the one of this edge any more.
  vec2 along = horizontal ? vec2(texel.x, 0) : vec2(0, texel.y);
  const float steps[12] = float[](1.0, 1.0, 1.0, 1.0, 1.0, 1.5, 2.0, 2.0, 2.0, 2.0, 4.0, 8.0);
  vec2 start = uv + 0.5 * across;
  float distances[2] = float[](0.0, 0.0), ends[2] = float[](0.0, 0.0);
  for (int side = 0; side < 2; side++) {
    vec2 direction = side == 0 ? -along : along;
    for (int i = 0; i < 12; i++) {
      distances[side] += steps[i];
      ends[side] = luma(start + direction * distances[side]) - middle;
      if (abs(ends[side]) >= 0.25 * slope) break;
    }
  }
  // Closer to an end: more of the color on the other side, but only at the end
  // where the edge turns towards this pixel
  int nearer = distances[0] < distances[1] ? 0 : 1;
  float offset = 0.5 - distances[nearer] / (distances[0] + distances[1]);
  if ((ends[nearer] < 0.0) == (M - middle < 0.0)) offset = 0.0;
  // Single pixels that stand out
  float average = (2.0 * (N + S + W + E) + NW + NE + SW + SE) / 12.0;
  float single = smoothstep(0.0, 1.0, clamp(abs(average - M) / range, 0.0, 1.0));
  offset = max(offset, 0.75 * single * single);
  outColor = vec4(textureLod(image, uv + across * offset, 0.0).rgb, 1.0);
}
