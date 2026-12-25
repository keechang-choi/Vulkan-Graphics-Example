#version 450
layout(set = 0, binding = 0) uniform sampler2D totalImage;
layout(set = 0, binding = 1) uniform sampler2D colorImage;
layout(location = 0) out vec4 outColor;

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 sum = texelFetch(colorImage, p, 0);
  float hidden = 1.0 - exp(-texelFetch(totalImage, p, 0).r);  // exact
  // The parts were estimated one by one. Scale them so that they fit together.
  outColor = vec4(sum.rgb / max(sum.a, 1e-5) * hidden, hidden);
}
