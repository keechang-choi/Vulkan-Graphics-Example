#version 450
#extension GL_GOOGLE_include_directive : require
#include "inputs.glsl"
// Step 3: the nearest layer behind the one of the pass before. The depth test
// finds the nearest one, this shader throws away what was there already.
layout(set = 1, binding = 0) uniform sampler2D opaqueDepth;
layout(set = 1, binding = 1) uniform sampler2D depthBefore;
layout(push_constant) uniform Pass { uint first; } pass;
layout(location = 0) out vec4 outColor;

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  float z = gl_FragCoord.z;
  if (z >= texelFetch(opaqueDepth, p, 0).r) discard;
  if (pass.first == 0 && z <= texelFetch(depthBefore, p, 0).r) discard;
  vec4 c = fragment();
  outColor = vec4(c.rgb * c.a, c.a);
}
