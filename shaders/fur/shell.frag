#version 450
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_nonuniform_qualifier : require
#include "fur.glsl"
#include "light.glsl"
#include "skin.glsl"

// Keeps only the pixels inside of a strand. All layers use the same pattern, so
// the dots of the layers stack up to strands.
layout(location = 0) in vec3 inWorld;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec3 inTangent;
layout(location = 3) in vec3 inRest;
layout(location = 4) in vec2 inUv;
layout(location = 5) in float inHeight;
layout(location = 6) flat in uint inMaterial;
layout(location = 7) in vec3 inVertexColor;
layout(location = 0) out vec4 outColor;

void main() {
  // One strand per cell of a grid in space. The place on the skin of the
  // resting model decides, so the pattern neither depends on the height nor
  // on the animation, and the model needs no good texture coordinates.
  vec3 p = inRest * ubo.shell.y;
  vec3 cell = floor(p);
  vec3 random = hash33(cell + 17.0);
  vec3 center = cell + 0.3 + 0.4 * random;
  vec3 n = normalize(cross(dFdx(inRest), dFdy(inRest)));
  vec3 d = p - center;
  float distanceToAxis = length(d - n * dot(d, n));

  float strandLength = 1.0 - ubo.strand.w * hash13(cell);
  float s = inHeight / strandLength;
  float radius = ubo.shell.z * (1.0 - s);  // a cone
  if (distanceToAxis > radius) discard;

  vec3 color = furColor(skinColor(inMaterial, inUv, inVertexColor).rgb, s, random.x);
  if (ubo.shell.w < 0.5) {
    outColor = vec4(color, 1.0);  // only the layers, no light
    return;
  }
  // Cheap shadow: the deeper, the darker
  color *= mix(0.25, 1.0, s * s);
  outColor = vec4(shadeHair(inWorld, normalize(inTangent), normalize(inNormal), color, s), 1.0);
}
