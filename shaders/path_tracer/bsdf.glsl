// How surfaces scatter light. Directions are in a frame around the normal:
// z is the normal, so z of a direction is the cosine of its angle.
//   V: back along the ray, towards the viewer
//   L: where the light comes from, and where the path goes on
// Each material offers three things: a random direction (sample), the
// probability density of that direction (pdf), and the part of the light that
// it scatters from L to V (evaluate).

mat3 frameAround(vec3 n) {  // Duff et al. 2017
  float s = n.z >= 0.0 ? 1.0 : -1.0;
  float a = -1.0 / (s + n.z);
  float b = n.x * n.y * a;
  return mat3(vec3(1.0 + s * n.x * n.x * a, s * b, -s * n.x),
              vec3(b, s + n.y * n.y * a, -n.y), n);
}

float luminance(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

// ---- Directions on the hemisphere ------------------------------------------

vec3 sampleUniform(vec2 u) {  // pdf: 1 / (2 pi)
  float r = sqrt(max(1.0 - u.x * u.x, 0.0));
  return vec3(r * cos(2.0 * PI * u.y), r * sin(2.0 * PI * u.y), u.x);
}

vec3 sampleCosine(vec2 u) {  // pdf: cos / pi
  // Even points on a disk, lifted up to the hemisphere (Malley)
  float r = sqrt(u.x);
  return vec3(r * cos(2.0 * PI * u.y), r * sin(2.0 * PI * u.y), sqrt(1.0 - u.x));
}

// ---- Metal and other glossy surfaces: GGX microfacets ----------------------

vec3 fresnelSchlick(vec3 f0, float cosine) {
  return f0 + (1.0 - f0) * pow(clamp(1.0 - cosine, 0.0, 1.0), 5.0);
}

float ggxD(vec3 H, float alpha) {
  float a2 = alpha * alpha;
  float d = H.z * H.z * (a2 - 1.0) + 1.0;
  return a2 / (PI * d * d);
}

float smithLambda(vec3 v, float alpha) {
  float cos2 = v.z * v.z;
  return 0.5 * (sqrt(1.0 + alpha * alpha * (1.0 - cos2) / max(cos2, 1e-8)) - 1.0);
}

// Only the micro facets that V can see (Heitz 2018)
vec3 sampleVisibleNormal(vec3 V, float alpha, vec2 u) {
  vec3 Vh = normalize(vec3(alpha * V.xy, V.z));
  float len2 = dot(Vh.xy, Vh.xy);
  vec3 T1 = len2 > 0.0 ? vec3(-Vh.y, Vh.x, 0.0) / sqrt(len2) : vec3(1.0, 0.0, 0.0);
  vec3 T2 = cross(Vh, T1);
  float r = sqrt(u.x);
  float phi = 2.0 * PI * u.y;
  float t1 = r * cos(phi);
  float t2 = r * sin(phi);
  float s = 0.5 * (1.0 + Vh.z);
  t2 = (1.0 - s) * sqrt(1.0 - t1 * t1) + s * t2;
  vec3 Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * Vh;
  return normalize(vec3(alpha * Nh.xy, max(0.0, Nh.z)));
}

// Light that hits a rough surface may bounce from micro facet to micro facet.
// The model only counts the first bounce, so rough metal gets too dark. This
// table says which part survives, for 32 values of roughness and of the cosine.
layout(std430, set = 0, binding = 12) readonly buffer EnergyTable { float energyTable[]; };

float singleBounceEnergy(float roughness, float cosV) {
  vec2 p = clamp(vec2(cosV, roughness) * 32.0 - 0.5, 0.0, 30.999);
  uvec2 i = uvec2(p);
  vec2 f = p - vec2(i);
  uint at = i.y * 32 + i.x;
  return mix(mix(energyTable[at], energyTable[at + 1], f.x),
             mix(energyTable[at + 32], energyTable[at + 33], f.x), f.y);
}

// ---- The whole surface -----------------------------------------------------

struct Surface {
  vec3 diffuse;
  vec3 f0;         // reflection at a right angle
  float alpha;     // roughness squared
  float specularChance;
  bool mirror;     // perfectly smooth: a single direction, no density
  vec3 energy;     // gives back what the model of rough metal loses
};

Surface createSurface(vec3 baseColor, float metallic, float roughness, float cosV) {
  Surface s;
  s.diffuse = baseColor * (1.0 - metallic);
  s.f0 = mix(vec3(0.04), baseColor, metallic);
  s.mirror = roughness < 0.03;
  s.alpha = max(roughness * roughness, 1e-3);
  s.energy = vec3(1.0);
  if (frame.repair.x == 1 && !s.mirror) {  // Turquin 2019
    float single = singleBounceEnergy(roughness, cosV);
    s.energy += s.f0 * (1.0 - single) / single;
  }
  // Choose between reflection and diffuse in proportion to what they return.
  float specular = luminance(fresnelSchlick(s.f0, cosV));
  float diffuse = luminance(s.diffuse);
  s.specularChance = diffuse <= 0.0 ? 1.0 : clamp(specular / (specular + diffuse), 0.1, 0.9);
  return s;
}

// Scattered part of the light times the cosine of L
vec3 evaluate(Surface s, vec3 V, vec3 L) {
  if (V.z <= 0.0 || L.z <= 0.0) return vec3(0.0);
  vec3 H = normalize(V + L);
  vec3 F = fresnelSchlick(s.f0, dot(V, H));
  vec3 result = (1.0 - F) * s.diffuse / PI * L.z;
  if (!s.mirror) {
    float G2 = 1.0 / (1.0 + smithLambda(V, s.alpha) + smithLambda(L, s.alpha));
    // D F G / (4 V.z L.z) times L.z
    result += s.energy * F * ggxD(H, s.alpha) * G2 / (4.0 * V.z);
  }
  return result;
}

float pdf(Surface s, vec3 V, vec3 L) {
  if (V.z <= 0.0 || L.z <= 0.0) return 0.0;
  // The integrator handles the reflection of a mirror itself.
  float result = (s.mirror ? 1.0 : 1.0 - s.specularChance) * L.z / PI;
  if (!s.mirror) {
    vec3 H = normalize(V + L);
    float G1 = 1.0 / (1.0 + smithLambda(V, s.alpha));
    result += s.specularChance * G1 * ggxD(H, s.alpha) / (4.0 * V.z);
  }
  return result;
}

// ---- Glass -----------------------------------------------------------------

// Part of the light that is reflected and not refracted. eta: refraction
// index of the side of V divided by the other one. Returns 1 for total
// reflection.
float fresnelGlass(float cosV, float eta, out float cosT) {
  float sin2T = eta * eta * (1.0 - cosV * cosV);
  cosT = 0.0;
  if (sin2T >= 1.0) return 1.0;
  cosT = sqrt(1.0 - sin2T);
  float parallel = (cosV - eta * cosT) / (cosV + eta * cosT);
  float orthogonal = (eta * cosV - cosT) / (eta * cosV + cosT);
  return 0.5 * (parallel * parallel + orthogonal * orthogonal);
}

// Rough glass (Walter 2007): a micro facet that V can see, and then the same
// as for smooth glass. Returns the new direction, weight: 0 for light that gets
// lost between the facets.
vec3 scatterRoughGlass(vec3 V, float alpha, float eta, vec2 u, float choice, out float weight) {
  vec3 H = sampleVisibleNormal(V, alpha, u);
  float cosT;
  float reflected = fresnelGlass(clamp(dot(V, H), 0.0, 1.0), eta, cosT);
  bool reflects = choice < reflected;
  vec3 L = reflects ? reflect(-V, H) : normalize(refract(-V, H, eta));
  weight = (L.z > 0.0) == reflects && L.z != 0.0 ? 1.0 / (1.0 + smithLambda(L, alpha)) : 0.0;
  if (reflects && weight > 0.0) {
    float a = 1.0 + smithLambda(V, alpha);
    weight = a / (a + smithLambda(L, alpha));  // both sides see the same hills
  }
  return L;
}
