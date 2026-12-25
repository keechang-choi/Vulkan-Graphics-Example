#version 450
#extension GL_GOOGLE_include_directive : require
#include "fur.glsl"

layout(location = 0) out vec3 outWorld;

void main() {
  vec2 corner = vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1) * 2.0 - 1.0;
  outWorld = vec3(corner.x * 30.0, 0.0, corner.y * 30.0) + ubo.place.xyz;
  gl_Position = ubo.projection * ubo.view * vec4(outWorld, 1.0);
}
