#version 450

layout(set = 0, binding = 0) uniform sampler2D scene;
layout(location = 0) in vec2 inUv;
layout(location = 0) out vec4 outColor;

void main() {
  vec3 c = texture(scene, inUv).rgb;
  // ACES curve (fit by Narkowicz), then gamma
  c = clamp(c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14), 0.0, 1.0);
  outColor = vec4(pow(c, vec3(1.0 / 2.2)), 1.0);
}
