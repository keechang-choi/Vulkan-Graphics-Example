#version 450
layout(set = 0, binding = 0) uniform sampler2D sumImage;
layout(set = 0, binding = 1) uniform sampler2D visibleImage;
layout(location = 0) out vec4 outColor;

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 sum = texelFetch(sumImage, p, 0);
  float hidden = 1.0 - texelFetch(visibleImage, p, 0).r;  // exact
  // The average color, as much of it as all layers hide together
  outColor = vec4(sum.rgb / max(sum.a, 1e-5) * hidden, hidden);
}
