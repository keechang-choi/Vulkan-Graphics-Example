#version 450
#extension GL_GOOGLE_include_directive : require
#include "object.glsl"
// Alpha to coverage by hand. The hardware covers the same samples for the same
// alpha, so of ten hairs in a pixel only the first one counts. Here every
// triangle gets other samples, as in stochastic.frag of the oit example.
layout(location = 7) flat in uint inTriangle;
layout(location = 0) out vec4 outColor;

void main() {
  vec4 c = finish(shadeObject());
  vec3 seed = vec3(gl_FragCoord.xy, float(inTriangle % 8192u) * 1.37);
  int mask = randomSamples(c.a, int(pass.flags >> 8), seed);
  if (mask == 0) discard;
  gl_SampleMask[0] = mask;
  outColor = vec4(c.rgb, 1.0);
}
