#version 450

layout(location = 0) out vec2 outUv;

void main() {
  outUv = vec2(gl_VertexIndex == 1 ? 2.0 : 0.0, gl_VertexIndex == 2 ? 2.0 : 0.0);
  gl_Position = vec4(outUv * 2.0 - 1.0, 0.0, 1.0);
}
