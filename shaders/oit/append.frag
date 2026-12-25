#version 450
#extension GL_GOOGLE_include_directive : require
#include "inputs.glsl"
#include "lists.glsl"
#ifndef VGE_WEB
// Otherwise the depth test comes after the shader, which writes to a buffer,
// and fragments behind a wall would be in the lists as well. WebGPU does not
// have this. There resolve_lists.frag sorts them out.
layout(early_fragment_tests) in;
#endif
layout(location = 0) out vec4 outColor;

void main() {
  outColor = vec4(0.0);
  vec4 c = fragment();
  if (c.a <= 0.0) return;
  uint node = atomicAdd(count, 1);
  if (node >= frame.size.z) return;  // no room left: this one is lost
  uvec2 p = uvec2(gl_FragCoord.xy);
  uint before = atomicExchange(heads[p.y * frame.size.x + p.x], node + 1);
  nodes[node].color = uvec2(packHalf2x16(c.rg), packHalf2x16(c.ba));
  nodes[node].depth = gl_FragCoord.z;
  nodes[node].next = before;
}
