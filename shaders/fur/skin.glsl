// What the model itself looks like: textures, factors and vertex colors.
// Include after fur.glsl.

struct SkinMaterial {
  vec4 color;
  float metallic;
  float roughness;
  float cutoff;    // less opaque than this is a hole
  float pad;
};

#ifdef VGE_WEB
layout(set = 0, binding = 7) uniform sampler2DArray modelTextures;
vec4 modelTexel(uint i, vec2 uv) { return textureLod(modelTextures, vec3(uv, float(i)), 0.0); }
#else
layout(set = 0, binding = 7) uniform sampler2D modelTextures[24];  // 3 of each material
vec4 modelTexel(uint i, vec2 uv) { return textureLod(modelTextures[nonuniformEXT(i)], uv, 0.0); }
#endif
layout(std430, set = 0, binding = 15) readonly buffer SkinMaterials { SkinMaterial skinMaterials[]; };

vec4 skinColor(uint material, vec2 uv, vec3 vertexColor) {
  vec4 texel = modelTexel(3 * material, uv);
  return vec4(pow(texel.rgb, vec3(2.2)) * vertexColor, texel.a) * skinMaterials[material].color;
}

// metallic, roughness
vec2 skinSurface(uint material, vec2 uv) {
  vec4 texel = modelTexel(3 * material + 1, uv);
  return texel.bg * vec2(skinMaterials[material].metallic, skinMaterials[material].roughness);
}

vec3 skinGlow(uint material, vec2 uv) {
  return pow(modelTexel(3 * material + 2, uv).rgb, vec3(2.2));
}
