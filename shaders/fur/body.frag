#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#include "fur.glsl"
#include "light.glsl"
#include "material.glsl"
#include "skin.glsl"

layout(std430, set = 0, binding = 6) readonly buffer BrushState { Brush brush; };

layout(location = 0) in vec3 inWorld;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUv;
layout(location = 3) flat in uint inMaterial;
layout(location = 4) in vec3 inVertexColor;
layout(location = 0) out vec4 outColor;

void main() {
  vec3 n = normalize(inNormal);
  vec4 skin = skinColor(inMaterial, inUv, inVertexColor);
  if (skin.a < skinMaterials[inMaterial].cutoff) discard;
  vec3 color = furColor(skin.rgb, 0.0, 0.5) * 0.7;
  float roughness = max(ubo.shading.z, 0.35);
  float metallic = ubo.material.x;
  if (ubo.lay.w > 0.5) {  // bare skin between a pattern
    color = skin.rgb;
    metallic = 0.0;
  }
  vec3 glow = vec3(0.0);
  if (isOwn()) {
    vec2 surface = skinSurface(inMaterial, inUv);
    color = skin.rgb;
    metallic = surface.x;
    roughness = max(surface.y, 0.08);
    glow = skinGlow(inMaterial, inUv);
  }
  float light = max(dot(n, ubo.lightDirection.xyz), 0.0) * lightVisibility(inWorld, 26.0 / ubo.strand.x * 0.35);
  if (ubo.surface.w > 0.5) {
    // Of the same material, but rougher. Glass fibers grow from a dark core.
    vec3 V = normalize(ubo.cameraPosition.xyz - inWorld);
    vec3 F0 = mix(vec3(0.04), color, metallic);
    vec2 table = texture(brdfTable, vec2(max(dot(n, V), 0.0), roughness)).rg;
    vec3 result = surroundings(inWorld, reflect(-V, n), roughness) * (F0 * table.x + table.y);
    result += color * (1.0 - metallic) * (1.0 - 0.9 * ubo.material.y) *
              (texture(irradianceMap, n).rgb * ubo.surface.y + light * ubo.lightDirection.w * 0.7);
    // Bare skin next to a pattern is as bright as the fur, below fur it is dark.
    outColor = vec4(result * (ubo.lay.y > 0.5 || ubo.lay.w > 0.5 ? 1.0 : 0.5) + glow, 1.0);
    return;
  }
  outColor = vec4(color * (light * ubo.lightDirection.w * 0.7 + 0.25), 1.0);
}
