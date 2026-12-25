#version 450
#extension GL_GOOGLE_include_directive : require
#include "fur.glsl"
#include "light.glsl"
#include "material.glsl"

layout(location = 0) in vec3 inWorld;
layout(location = 1) in vec3 inTangent;
layout(location = 2) flat in vec3 inNormal;
layout(location = 3) in vec3 inColor;
layout(location = 4) in vec2 inAlongAlpha;
layout(location = 5) in float inAcross;
layout(location = 6) flat in vec2 inSurface;
layout(location = 7) flat in vec3 inGlow;
layout(location = 0) out vec4 outColor;

void main() {
  // Transparent hair would have to be sorted. Instead every sample of the pixel
  // is either covered or not, at random with the probability alpha. Many
  // strands on top of each other average to the right color.
  int mask = 0;
  for (int i = 0; i < 4; i++) {
    float random = hash13(vec3(gl_FragCoord.xy, float(i) * 17.0 + inWorld.x * 311.0 + inWorld.y * 173.0));
    if (random < inAlongAlpha.y) mask |= 1 << i;
  }
  if (mask == 0) discard;
  gl_SampleMask[0] = mask;
  strandMetallic = inSurface.x;
  strandRoughness = inSurface.y;
  if (isOwn()) {
    // Metal below: a wire. Anything else: hair of its color.
    vec3 T = normalize(inTangent);
    vec3 color = vec3(0.0);
    if (inSurface.x > 0.02)
      color += inSurface.x * shadeMaterial(inWorld, T, inNormal, inAcross, inAlongAlpha.y < 1.0,
                                           inColor, inAlongAlpha.x);
    if (inSurface.x < 0.98)
      color += (1.0 - inSurface.x) * shadeHair(inWorld, T, inNormal, inColor, inAlongAlpha.x);
    outColor = vec4(1.3 * color + inGlow * 4.0 * inAlongAlpha.x, 1.0);
    return;
  }
  if (ubo.surface.w > 0.5) {
    outColor = vec4(shadeMaterial(inWorld, normalize(inTangent), inNormal, inAcross,
                                  inAlongAlpha.y < 1.0, inColor, inAlongAlpha.x), 1.0);
    return;
  }
  outColor = vec4(shadeHair(inWorld, normalize(inTangent), inNormal, inColor, inAlongAlpha.x), 1.0);
}
