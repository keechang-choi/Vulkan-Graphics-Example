#version 450

// The bird has no vertex buffer, its few vertices are listed here.
layout(set = 0, binding = 0) uniform FrameUbo {
  mat4 projection;
  mat4 view;
  vec4 lightDirection;  // towards the light
} frame;

// One draw call per bird, with its own values
layout(push_constant) uniform BirdConstants {
  vec4 positionPhase;
  vec4 velocityHue;
} bird;

layout(location = 0) out vec3 outWorldPos;
layout(location = 1) out vec3 outColor;

// x: right, y: up, z: forward
const vec3 vertices[8] = vec3[](
  vec3( 0.00, 0.03,  0.55),  // 0 beak
  vec3( 0.11, 0.00,  0.10),  // 1 right shoulder
  vec3(-0.11, 0.00,  0.10),  // 2 left shoulder
  vec3( 0.00, 0.00, -0.45),  // 3 tail
  vec3( 0.75, 0.00, -0.12),  // 4 right wing tip
  vec3(-0.75, 0.00, -0.12),  // 5 left wing tip
  vec3( 0.10, 0.00, -0.18),  // 6 right wing root
  vec3(-0.10, 0.00, -0.18)); // 7 left wing root

const int indices[18] = int[](
  0, 1, 3,  0, 3, 2,         // body
  1, 4, 6,  2, 7, 5,         // wings
  0, 2, 1,  6, 3, 7);

void main() {
  vec3 v = vertices[indices[gl_VertexIndex]] * 0.7;
  // Wing tips move up and down.
  v.y += abs(v.x) * 0.9 * sin(bird.positionPhase.w);

  vec3 forward = normalize(bird.velocityHue.xyz);
  vec3 right = normalize(cross(vec3(0.0, -1.0, 0.0), forward));
  vec3 up = cross(forward, right);
  vec3 world = bird.positionPhase.xyz + right * v.x + up * v.y + forward * v.z;

  float hue = bird.velocityHue.w;
  outColor = mix(vec3(0.10, 0.12, 0.17), vec3(0.75, 0.42, 0.25), hue * hue * hue);
  outWorldPos = world;
  gl_Position = frame.projection * frame.view * vec4(world, 1.0);
}
