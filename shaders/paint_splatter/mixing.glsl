// How paints mix. Colours are averaged in the units of the model, not as RGB:
// convert with toMix(), average, convert back with fromMix(). The liquid
// (pbf_finalize, fluid_thickness) and the canvas (deposit, resolve) share this,
// so a mixture keeps its colour when it dries.
//   0 additive     : reflectance, averages like light
//   1 subtractive  : optical density -ln(c)
//   2 Kubelka-Munk : K/S = (1-c)^2 / 2c, absorption over scattering of pigment.
//                    Blue and yellow give green, not grey.
//                    Averaged as (K/S)^strength. 1 is the full model, where the
//                    pigment that absorbs most wins and complementary colours
//                    go to a dark grey-brown. Lower keeps mixtures brighter and
//                    more colourful. A pure paint keeps its colour at any value.
// ksFloor keeps a pure pigment from absorbing everything, which would turn every
// mixture with it black.
vec3 toMix(vec3 c, int mode, float ksFloor, float strength) {
  if (mode == 0) return clamp(c, 0.0, 1.0);
  if (mode == 1) return -log(clamp(c, 1.0 / 255.0, 1.0));
  c = clamp(c, ksFloor, 0.99);
  return pow((1.0 - c) * (1.0 - c) / (2.0 * c), vec3(strength));
}
// Largest value toMix() returns.
float mixMax(int mode, float ksFloor, float strength) {
  if (mode == 0) return 1.0;
  if (mode == 1) return -log(1.0 / 255.0);
  return pow((1.0 - ksFloor) * (1.0 - ksFloor) / (2.0 * ksFloor), strength);
}
vec3 fromMix(vec3 m, int mode, float strength) {
  if (mode == 0) return clamp(m, 0.0, 1.0);
  if (mode == 1) return exp(-m);
  m = pow(max(m, 0.0), vec3(1.0 / strength));
  return clamp(1.0 + m - sqrt(m * m + 2.0 * m), 0.0, 1.0);
}
