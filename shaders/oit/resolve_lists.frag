#version 450
#extension GL_GOOGLE_include_directive : require
#define READ_LISTS
#include "frame.glsl"
#include "lists.glsl"
#include "layers.glsl"
// Step 4: walks along the list of the pixel, sorts it and blends.
layout(set = 1, binding = 2) uniform sampler2D opaqueDepth;
layout(push_constant) uniform Pass { uint showCount; } pass;
layout(location = 0) out vec4 outColor;

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  float behind = texelFetch(opaqueDepth, p, 0).r;
  uint node = heads[uint(p.y) * frame.size.x + uint(p.x)];
  int length_ = 0;
  // The limit is only for the case that something is broken.
  for (int i = 0; i < 1024 && node != 0; i++) {
    Node n = nodes[node - 1];
    node = n.next;
    if (n.depth >= behind) continue;
    addLayer(n.color, n.depth);
    length_++;
  }
  outColor = blendLayers();
  if (pass.showCount == 1) {
    // Blue: 1, green: 8, yellow: 16, red: 32 and more
    float t = log2(float(max(length_, 1))) / 5.0;
    vec3 c = clamp(vec3(2.0 * t - 0.6, 1.6 - abs(3.2 * t - 1.8), 1.0 - 2.0 * t), 0.0, 1.0);
    outColor = length_ == 0 ? vec4(0.0, 0.0, 0.0, 0.7) : vec4(c * c, 1.0);
  }
}
