// For all stages: no textures here, the vertex shaders also draw into the
// shadow map. Include after fur.glsl.

const float PI = 3.14159265;

// texel: color of the model below
vec3 furColor(vec3 texel, float s, float random) {
  vec3 color = mix(ubo.rootColor.rgb, ubo.tipColor.rgb, s);
  color = mix(color, texel * mix(0.55, 1.15, s), ubo.rootColor.w);
  // Strands differ, or the fur looks like plastic.
  return color * (1.0 + ubo.tipColor.w * (random - 0.5));
}
