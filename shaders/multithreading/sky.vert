#version 450

layout(set = 0, binding = 0) uniform FrameUbo {
  mat4 projection;
  mat4 view;
  vec4 lightDirection;
} frame;

layout(location = 0) out vec3 outDirection;

void main() {
  // One triangle that covers the screen
  vec2 ndc = vec2(gl_VertexIndex == 1 ? 3.0 : -1.0, gl_VertexIndex == 2 ? 3.0 : -1.0);
  vec3 viewDirection = vec3(ndc.x / frame.projection[0][0], ndc.y / frame.projection[1][1], 1.0);
  outDirection = transpose(mat3(frame.view)) * viewDirection;
  gl_Position = vec4(ndc, 1.0, 1.0);
}
