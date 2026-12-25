#version 450

layout(set = 0, binding = 0) uniform FrameUbo {
  mat4 projection;
  mat4 view;
  vec4 lightDirection;
} frame;

layout(location = 0) in vec3 inDirection;
layout(location = 0) out vec4 outColor;

void main() {
  vec3 d = normalize(inDirection);
  float height = -d.y;  // world up is -y
  vec3 horizon = vec3(0.98, 0.70, 0.48);
  vec3 zenith = vec3(0.27, 0.42, 0.66);
  vec3 ground = vec3(0.42, 0.36, 0.42);
  vec3 color = height > 0.0 ? mix(horizon, zenith, pow(height, 0.55))
                            : mix(horizon, ground, pow(-height, 0.4));
  float sun = max(dot(d, frame.lightDirection.xyz), 0.0);
  color += vec3(1.0, 0.75, 0.45) * (0.35 * pow(sun, 24.0) + pow(sun, 900.0));
  outColor = vec4(color, 1.0);
}
