#version 450

layout(set = 0, binding = 0) uniform FrameUbo {
  mat4 projection;
  mat4 view;
  vec4 lightDirection;
} frame;

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in vec3 inColor;
layout(location = 0) out vec4 outColor;

void main() {
  // The same normal on the whole triangle, from the change of the position
  vec3 n = normalize(cross(dFdx(inWorldPos), dFdy(inWorldPos)));
  float light = abs(dot(n, frame.lightDirection.xyz));
  outColor = vec4(inColor * (0.45 + 0.9 * light), 1.0);
}
