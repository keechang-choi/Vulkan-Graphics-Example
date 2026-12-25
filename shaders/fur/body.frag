#version 450
#extension GL_GOOGLE_include_directive : require
#include "fur.glsl"
#include "light.glsl"

layout(std430, set = 0, binding = 6) readonly buffer BrushState { Brush brush; };

layout(location = 0) in vec3 inWorld;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUv;
layout(location = 0) out vec4 outColor;

void main() {
  vec3 n = normalize(inNormal);
  vec3 color = furColor(inUv, 0.0, 0.5) * 0.7;
  float light = max(dot(n, ubo.lightDirection.xyz), 0.0) * lightVisibility(inWorld, 26.0 / ubo.strand.x * 0.35);
  outColor = vec4(color * (light * ubo.lightDirection.w * 0.7 + 0.25), 1.0);
}
