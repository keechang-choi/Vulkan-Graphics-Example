// The atmosphere: Hillaire 2020, numbers from its table 1 (per km). Light has
// three wavelengths, 680, 550 and 440 nm, that are used as red, green and blue.
const float kGround = 6360.0;
const float kAirTop = 100.0;
const vec3 kRayleigh = vec3(5.802, 13.558, 33.1) * 1e-3;
const float kHazeScattering = 3.996e-3;
const float kHazeAbsorption = 4.40e-3;
const vec3 kOzone = vec3(0.650, 1.881, 0.085) * 1e-3;

// Height after a way t from the height h, mu: cosine to the vertical. Written
// so that 32 bits are enough: no difference of two squares of the radius.
float heightAt(float h, float mu, float t) {
  float r = kGround + h;
  float d = t * (2.0 * r * mu + t);
  return h + d / (sqrt(r * r + d) + r);
}
// Cosine to the vertical there
float cosineAt(float h, float mu, float t) {
  return ((kGround + h) * mu + t) / (kGround + heightAt(h, mu, t));
}
// Way to a shell at the height `shell`, from below or inside. Negative: none
float wayUpTo(float h, float mu, float shell) {
  float b = (kGround + h) * mu;
  float c = (h - shell) * (2.0 * kGround + h + shell);
  float s = b * b - c;
  if (s < 0.0) return -1.0;
  // The root that does not cancel out
  s = sqrt(s);
  return b > 0.0 ? -c / (b + s) : s - b;
}
float wayToGround(float h, float mu) {
  float b = (kGround + h) * mu;
  float s = b * b - h * (2.0 * kGround + h);
  if (mu >= 0.0 || s < 0.0) return -1.0;
  return h * (2.0 * kGround + h) / (sqrt(s) - b);
}
float horizonCosine(float h) {
  return -sqrt(max(h * (2.0 * kGround + h), 0.0)) / (kGround + h);
}

struct Air {
  vec3 rayleigh;    // scattering
  float haze;       // scattering
  vec3 extinction;
};
Air airAt(float h) {
  Air a;
  h = max(h, 0.0);
  a.rayleigh = kRayleigh * frame.air.x * exp(-h / 8.0);
  float haze = frame.air.y * exp(-h / 1.2);
  a.haze = kHazeScattering * haze;
  a.extinction = a.rayleigh + (kHazeScattering + kHazeAbsorption) * haze +
                 kOzone * frame.air.z * max(0.0, 1.0 - abs(h - 25.0) / 15.0);
  return a;
}
float rayleighPhase(float c) { return 3.0 / (16.0 * PI) * (1.0 + c * c); }
// Cornette-Shanks
float hazePhase(float c) {
  const float g = 0.8, g2 = g * g;
  return 3.0 / (8.0 * PI) * (1.0 - g2) * (1.0 + c * c) /
         ((2.0 + g2) * pow(1.0 + g2 - 2.0 * g * c, 1.5));
}

// The table of transmittance has more places near the horizon (Bruneton).
vec2 transmittancePlace(float h, float mu) {
  float longest = sqrt(kAirTop * (2.0 * kGround + kAirTop));
  float rho = sqrt(max(h * (2.0 * kGround + h), 0.0));
  float d = max(wayUpTo(h, mu, kAirTop), 0.0);
  float dMin = kAirTop - h, dMax = rho + longest;
  return vec2((d - dMin) / (dMax - dMin), rho / longest);
}
void transmittanceRay(vec2 place, out float h, out float mu) {
  float longest = sqrt(kAirTop * (2.0 * kGround + kAirTop));
  float rho = place.y * longest;
  h = rho * rho / (sqrt(rho * rho + kGround * kGround) + kGround);
  float dMin = kAirTop - h, dMax = rho + longest;
  float d = dMin + place.x * (dMax - dMin);
  mu = d < 1e-4 ? 1.0
                : (longest * longest - rho * rho - d * d) / (2.0 * (kGround + h) * d);
  mu = clamp(mu, -1.0, 1.0);
}

#ifdef TRANSMITTANCE
// Of the sun, which is a disc: it does not set at once.
vec3 lightAt(float h, float mu) {
  h = clamp(h, 0.0, kAirTop);
  float over = mu - horizonCosine(h);
  float visible = smoothstep(-0.0047, 0.0047, over);
  if (visible <= 0.0) return vec3(0.0);
  vec2 place = transmittancePlace(h, max(mu, horizonCosine(h) + 1e-4));
  vec2 size = vec2(textureSize(TRANSMITTANCE, 0));
  return visible *
         textureLod(TRANSMITTANCE, (place * (size - 1.0) + 0.5) / size, 0.0).rgb;
}
#endif
#ifdef MANY
// Light that was scattered twice or more, for a light of brightness 1
vec3 manyAt(float h, float mu) {
  return textureLod(MANY, (vec2(mu * 0.5 + 0.5, sqrt(saturate(h / kAirTop))) * 31.0 + 0.5) / 32.0,
                    0.0).rgb;
}
#endif
#if defined(TRANSMITTANCE) && defined(MANY)
// Light that comes out of the air for a light with the brightness 1
vec3 airGlow(Air a, float h, float up, float cosine) {
  return lightAt(h, up) * (a.rayleigh * rayleighPhase(cosine) + a.haze * hazePhase(cosine)) +
         manyAt(h, up) * (a.rayleigh + a.haze);
}

// Light from the air on the way, up to a distance; the rest that gets through
vec3 throughAir(vec3 direction, float from, float to, int steps, out vec3 rest) {
  float cs = dot(direction, frame.sun.xyz), cm = dot(direction, frame.moon.xyz);
  vec3 light = vec3(0.0);
  rest = vec3(1.0);
  float before = 0.0;
  for (int i = 0; i < steps; i++) {
    float f = float(i + 1) / float(steps);
    float t1 = f * f * (to - from);
    float dt = t1 - before, t = from + before + 0.5 * dt;
    before = t1;
    float h = heightAt(kEye, direction.y, t);
    float r = kGround + h;
    // How high the lights are over the horizon there
    float us = ((kGround + kEye) * frame.sun.y + t * cs) / r;
    float um = ((kGround + kEye) * frame.moon.y + t * cm) / r;
    Air a = airAt(h);
    vec3 s = airGlow(a, h, us, cs);
    if (frame.moon.w > 0.0) s += frame.moon.w * airGlow(a, h, um, cm);
    vec3 through = exp(-a.extinction * dt);
    light += rest * s * (1.0 - through) / max(a.extinction, vec3(1e-7));
    rest *= through;
  }
  return light;
}
#endif

// Sky by direction, with more places near the horizon. x: angle to the sun
vec2 skyPlace(vec3 d) {
  vec2 a = d.xz, b = frame.sun.xz;
  float l = length(a) * length(b);
  float angle = l > 1e-6 ? acos(clamp(dot(a, b) / l, -1.0, 1.0)) : 0.0;
  float up = asin(clamp(d.y, -1.0, 1.0)) / (0.5 * PI);
  return vec2(angle / PI, 0.5 + 0.5 * sign(up) * sqrt(abs(up)));
}

// Refraction at the horizon in radians, for an elevation as it is seen
// (Bennett 1982)
float refraction(float seen) {
  float degrees2 = max(degrees(seen), -1.0);
  return frame.air.w * radians(1.0 / tan(radians(degrees2 + 7.31 / (degrees2 + 4.4))) / 60.0);
}
