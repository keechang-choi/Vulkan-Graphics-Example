// From the brightness of the scene to that of the screen (0 to 1), still
// linear: the ACES curve in the form of Narkowicz
vec3 toneMap(vec3 c) {
  c = c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14);
  return clamp(c, 0.0, 1.0);
}
// The numbers that a screen gets, where equal steps look about equal
vec3 encode(vec3 c) { return pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2)); }
vec3 decode(vec3 c) { return pow(c, vec3(2.2)); }
