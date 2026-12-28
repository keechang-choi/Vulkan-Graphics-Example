// The map covers all directions up to the horizon, with most places nearby.
const float kMapScale = 40.0;  // km: half of the map is closer than this
vec2 mapPlace(vec2 p) { return p / (kMapScale + length(p)) * 0.5 + 0.5; }
vec2 mapPosition(vec2 place) {
  vec2 q = place * 2.0 - 1.0;
  return q * kMapScale / max(1.0 - length(q), 0.02);
}
