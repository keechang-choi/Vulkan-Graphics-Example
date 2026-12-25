#version 450
#extension GL_GOOGLE_include_directive : require
#include "../common/tonemap.glsl"
// Step 2, and the end of every method that keeps the brightness of the scene:
// the average of all pixels that belong to one of the window
layout(set = 0, binding = 0) uniform sampler2D image;
layout(push_constant) uniform Pass { uint grid; uint toneMap; } pass;
layout(location = 0) out vec4 outColor;

void main() {
  int n = int(pass.grid);
  vec3 sum = vec3(0.0);
  for (int y = 0; y < n; y++)
    for (int x = 0; x < n; x++)
      sum += texelFetch(image, ivec2(gl_FragCoord.xy) * n + ivec2(x, y), 0).rgb;
  sum /= float(n * n);
  outColor = vec4(pass.toneMap == 1 ? toneMap(sum) : sum, 1.0);
}
