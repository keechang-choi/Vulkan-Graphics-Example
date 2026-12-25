// Shapes, sun and sky of the examples oit and antialiasing. The structures
// match vge_shapes.hpp. World up is -y.

const float PI = 3.14159265358979;

struct Vertex {
  vec4 positionU;  // xyz: position, w: u of the texture coordinates
  vec4 normalV;    // xyz: normal, w: v
};

struct Object {
  mat4 model;
  mat4 previousModel;  // in the frame before
  vec4 color;          // w: alpha
  vec4 material;       // roughness, metallic, for the pattern (2)
  uint pattern;
  uint seed;
  uint pad0;
  uint pad1;
};
const uint kPlain = 0;
const uint kChecker = 1;
const uint kTextured = 2;
const uint kSmoke = 3;
const uint kHair = 4;
const uint kBubble = 5;
const uint kFence = 6;
const uint kStar = 7;
const uint kBumpy = 8;

const vec3 kSunDirection = normalize(vec3(-0.55, -0.8, -0.5));
const vec3 kSunColor = vec3(1.5, 1.4, 1.22);

float hash13(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.zyx + 31.32);
  return fract((p.x + p.y) * p.z);
}

vec3 skyColor(vec3 d) {
  float height = -d.y;
  vec3 horizon = vec3(0.42, 0.52, 0.64), zenith = vec3(0.09, 0.20, 0.46);
  vec3 ground = vec3(0.22, 0.23, 0.25);
  vec3 sky = height > 0.0 ? mix(horizon, zenith, pow(height, 0.55))
                          : mix(horizon, ground, min(-height * 12.0, 1.0));
  float sun = max(dot(d, kSunDirection), 0.0);
  return sky + kSunColor * (0.12 * pow(sun, 24.0) + 6.0 * smoothstep(0.9994, 0.9997, sun));
}

// Light from the whole sky and the ground, as if nothing was in the way
vec3 ambientLight(vec3 n) {
  return mix(vec3(0.13, 0.12, 0.11), vec3(0.22, 0.28, 0.38), 0.5 - 0.5 * n.y);
}

float fresnel(float cosine) { return 0.04 + 0.96 * pow(1.0 - clamp(cosine, 0.0, 1.0), 5.0); }

// Reflection of the sun: the usual microfacet model (GGX), see pbr
float sunGlint(vec3 n, vec3 v, float roughness) {
  vec3 h = normalize(v + kSunDirection);
  float nl = max(dot(n, kSunDirection), 0.0), nv = max(dot(n, v), 1e-3), nh = max(dot(n, h), 0.0);
  float a2 = max(roughness * roughness * roughness * roughness, 1e-6);
  float d = nh * nh * (a2 - 1.0) + 1.0;
  float visible = 0.5 / max(nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2), 1e-4);
  return a2 / (PI * d * d) * visible * nl;
}

// Which samples of a pixel something with this alpha covers, chosen at random
// (Enderton et al. 2010). Things that overlap need other seeds: with the same
// samples the front one would always hide the other one.
int randomSamples(float alpha, int samples, vec3 seed) {
  // Spread evenly: with alpha 0.5, 2 of 4 samples are covered and not 0 to 4.
  int covered = int(floor(alpha * float(samples) + hash13(seed)));
  int start = int(hash13(seed + 91.7) * float(samples)), mask = 0;
  for (int i = 0; i < covered; i++) mask |= 1 << ((start + i) % samples);
  return mask;
}
