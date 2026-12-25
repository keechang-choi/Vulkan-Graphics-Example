#version 450
#extension GL_GOOGLE_include_directive : require
#include "inputs.glsl"
// Step 7 (Enderton et al. 2010): every sample of the pixel is covered or not, at
// random with the probability alpha. Then everything is opaque, the depth test
// does the sorting, and on average the color is right.
layout(push_constant) uniform Pass { uint samples; uint seed; } pass;
layout(location = 0) out vec4 outColor;

void main() {
  vec4 c = fragment();
  // Other numbers for every layer. If two layers had the same ones, the front
  // one would always hide the other one.
  float layer = float(inObject % 1024u) * 7.13 + fract(gl_FragCoord.z * 4096.0) * 311.0;
  vec3 at = vec3(gl_FragCoord.xy, layer + float(pass.seed % 4096u) * 1.37);
  int mask = randomSamples(c.a, int(pass.samples), at);
  if (mask == 0) discard;
  gl_SampleMask[0] = mask;
  outColor = vec4(c.rgb, 1.0);
}
