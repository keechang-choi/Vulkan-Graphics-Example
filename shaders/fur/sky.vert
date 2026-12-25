#version 450
#extension GL_GOOGLE_include_directive : require
#include "fur.glsl"

layout(location = 0) out vec3 outDirection;

void main() {
  vec2 ndc = vec2(gl_VertexIndex == 1 ? 3.0 : -1.0, gl_VertexIndex == 2 ? 3.0 : -1.0);
  vec3 d = vec3(ndc.x / ubo.projection[0][0], ndc.y / ubo.projection[1][1], 1.0);
  outDirection = transpose(mat3(ubo.view)) * d;
  gl_Position = vec4(ndc, 1.0, 1.0);  // behind everything
}
