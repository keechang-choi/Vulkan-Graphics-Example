#version 450
#extension GL_GOOGLE_include_directive : require
#include "fur.glsl"
#include "light.glsl"
#include "material.glsl"

layout(location = 0) in vec3 inWorld;
layout(location = 0) out vec4 outColor;

void main() {
  // Glass throws a lighter shadow.
  float light = lightVisibility(inWorld, 40.0 * (1.0 - 0.9 * ubo.material.y));
  vec3 color = vec3(0.42, 0.44, 0.47) * (0.35 + 0.65 * light * max(-ubo.lightDirection.y, 0.0));
  if (ubo.place.w > 0.5) {  // tiles, or nobody could see that the fox moves
    vec2 cell = abs(fract(inWorld.xz) - 0.5);
    vec2 blur = max(fwidth(inWorld.xz), 1e-4);
    vec2 line = smoothstep(0.5 - 0.012 - blur, vec2(0.5 - 0.012) + blur * 0.5, cell) * min(0.03 / blur, 1.0);
    color *= 1.0 - 0.35 * max(line.x, line.y);
  }
  // Fades into the background
  float fade = smoothstep(4.0, 12.0, length(inWorld.xz - ubo.place.xz));
  vec3 horizon = vec3(0.30, 0.33, 0.38);
  if (ubo.surface.z > 0.5)
    horizon = skyReflection(normalize(inWorld - ubo.cameraPosition.xyz), 0.12);
  outColor = vec4(mix(color, horizon, fade), 1.0);
}
