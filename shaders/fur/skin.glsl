// What the model itself looks like: textures, factors and vertex colors.
// Include after fur.glsl.

struct SkinMaterial {
  vec4 color;
  float metallic;
  float roughness;
  float cutoff;    // less opaque than this is a hole
  float pad;
};

layout(set = 0, binding = 7) uniform sampler2D modelTextures[24];  // 3 of each material
layout(std430, set = 0, binding = 15) readonly buffer SkinMaterials { SkinMaterial skinMaterials[]; };

vec4 skinColor(uint material, vec2 uv, vec3 vertexColor) {
  vec4 texel = textureLod(modelTextures[nonuniformEXT(3 * material)], uv, 0.0);
  return vec4(pow(texel.rgb, vec3(2.2)) * vertexColor, texel.a) * skinMaterials[material].color;
}

// metallic, roughness
vec2 skinSurface(uint material, vec2 uv) {
  vec4 texel = textureLod(modelTextures[nonuniformEXT(3 * material + 1)], uv, 0.0);
  return texel.bg * vec2(skinMaterials[material].metallic, skinMaterials[material].roughness);
}

vec3 skinGlow(uint material, vec2 uv) {
  return pow(textureLod(modelTextures[nonuniformEXT(3 * material + 2)], uv, 0.0).rgb, vec3(2.2));
}
