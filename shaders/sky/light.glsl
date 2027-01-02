// Depth of the clouds towards the light. Needs clouds.glsl.

// The grid of light.comp: depth from a place in the clouds to the light, without
// the first kNear km. Around the viewer, with most cells nearby, from the base of
// the low clouds to the top of the highest ones that throw shadows.
const ivec3 kGrid = ivec3(128, 128, 48);
const int kGridTurns = 16;       // frames until all slices are new
const float kGridScale = 14.0;   // km: half of the cells are closer than this
const float kNear = 0.045 * 2.85;
vec3 gridPlace(vec3 p, float h) {
  vec2 range = frame.window.zw;
  // More slices near the base, where a thin sheet would fall between them
  float up = sqrt(saturate((h - range.x) / (range.y - range.x)));
  return vec3(p.xz / (kGridScale + length(p.xz)) * 0.5 + 0.5, up);
}

// What is further up than the middle clouds begin, from the map
float depthAbove(vec3 p, float h) {
  vec3 l = frame.light.xyz;
  if (h >= frame.mid.x || l.y <= 0.02) return 0.0;
  vec4 m = highAt(p.xz + l.xz * (frame.mid.x - h) / l.y, frame.since.zw);
  return 2.2 * smoothstep(0.3, 0.9, m.x);
}
