// 2 and 3: what are the surface and the light that made these pictures?
//
// A ray meets the surface, a formula with material and light gives the color,
// and Slang makes the way back out of the same formula.

[[vk::binding(0)]] RWStructuredBuffer<float> parameters;
[[vk::binding(1)]] RWStructuredBuffer<float> gradients;
[[vk::binding(2)]] RWStructuredBuffer<float2> moments;  // of Adam
[[vk::binding(3)]] RWStructuredBuffer<float> rates;
// The distance to the surface at the corners of a grid, and its derivatives
[[vk::binding(4)]] RWStructuredBuffer<float> field;
[[vk::binding(5)]] RWStructuredBuffer<float> fieldGradients;
[[vk::binding(6)]] RWStructuredBuffer<float4> photos;  // w: 1 where the object is
[[vk::binding(7)]] RWStructuredBuffer<float4> results;
[[vk::binding(8)]] RWStructuredBuffer<float4> image;
struct Camera {
  float4 rows[3];  // camera to world, w: position
  float4 lens;     // tan of half the angle of view, x and y
};
[[vk::binding(9)]] StructuredBuffer<Camera> cameras;
// A model as a grid, see hidden.cpp: distance, color and roughness, metalness
[[vk::binding(10)]] StructuredBuffer<uint> hiddenGrid;

struct Pass {
  int count;  // of the parameters
  int step;   // starts with 1
  int batch;  // rays
  int seed;
  int shape;       // 0: the shape is known, 1: it is learned too
  int knownLight;  // 1: only the material is learned
  int trainCount;  // photos, those for testing come after them
  int photoCount;
  int size;  // of a photo
  int width, height;
  int changed;  // for the check
  float epsilon;
  float rate;
  float eikonal, smooth;  // weights of what is expected of a shape
  float maskWeight, sharpness;  // of the soft edge
  float materialSmooth;
  float noise;  // of the photos
  float levels;  // of the shape that are learned, the coarse ones first
  int onlyOutline;  // 1: the shape does not learn from colors yet
  float flattest;  // slope of the distance along a ray that is still used
  int compare;     // the window: 1: everything next to the right answer
  float newTurn;   // of the new light, radians
  int object;      // that is hidden. 0: a ball with a ring, 1: in the grid
};
[[vk::push_constant]] Pass pass;

#include "../common/learning.slang"

static const float kPi = 3.14159265;

// ---------------------------------------------------------------------------
// Parameters: lights, material, shape

static const int kLights = 16;
static const int kLightNumbers = 8;  // axis 3, sharpness 1, color 3, unused 1
static const int kMaterialAt = kLights * kLightNumbers;
static const int kMaterialSide = 64;  // corners of the grid
static const int kChannels = 5;       // color 3, roughness, metalness
static const int kShapeAt =
    kMaterialAt + kMaterialSide * kMaterialSide * kMaterialSide * kChannels;
// The distance is the sum of four grids. A step of a coarse one moves a whole
// piece of the surface, where one of the finest alone would only make a dent.
static const int kLevels = 4;
static const int kCells[kLevels] = {8, 16, 32, 64};
static const int kFieldSide = 65;
static const float kHalf = 1.1;  // of the cube that holds everything
static const float kCell = 2.0 * kHalf / 64.0;

int cornersOf(int level) {
  int n = kCells[level] + 1;
  return n * n * n;
}

struct Surface : IDifferentiable {
  float3 color;
  float roughness;
  float metalness;
};

[Differentiable]
float sigmoid(float x) { return 1.0 / (1.0 + exp(-x)); }

[Differentiable]
Surface learnedSurface(float3 p) {
  float3 at = clamp((p / kHalf * 0.5 + 0.5) * float(kMaterialSide - 1), 0.0,
                    float(kMaterialSide - 1) - 0.001);
  no_diff int3 low = clamp(int3(at), 0, kMaterialSide - 2);
  float3 w = at - float3(low);
  float sums[kChannels];
  [ForceUnroll]
  for (int c = 0; c < kChannels; c++) sums[c] = 0.0;
  [ForceUnroll]
  for (int k = 0; k < 8; k++) {
    no_diff int3 o = int3(k & 1, (k >> 1) & 1, k >> 2);
    float weight = (o.x == 1 ? w.x : 1.0 - w.x) * (o.y == 1 ? w.y : 1.0 - w.y) *
                   (o.z == 1 ? w.z : 1.0 - w.z);
    no_diff int3 q = low + o;
    no_diff int i =
        kMaterialAt + ((q.z * kMaterialSide + q.y) * kMaterialSide + q.x) * kChannels;
    float4 four = loadSparse4(i);
    sums[0] += weight * four.x;
    sums[1] += weight * four.y;
    sums[2] += weight * four.z;
    sums[3] += weight * four.w;
    sums[4] += weight * loadSparse(i + 4);
  }
  Surface s;
  s.color = float3(sigmoid(sums[0]), sigmoid(sums[1]), sigmoid(sums[2]));
  s.roughness = 0.15 + 0.85 * sigmoid(sums[3]);
  s.metalness = sigmoid(sums[4]);
  return s;
}

// ---------------------------------------------------------------------------
// What is to be found. The training never looks at this, except at the shape in
// step 2.

float2 hiddenParts(float3 p) {  // distance to a ball and to a ring around it
  float ball = length(p - float3(0.0, 0.05, 0.0)) - 0.52;
  float3 q = float3(p.x, 0.8776 * p.y - 0.4794 * p.z, 0.4794 * p.y + 0.8776 * p.z);
  float ring = length(float2(length(q.xz) - 0.62, q.y)) - 0.17;
  return float2(ball, ring);
}
static const int kHiddenSide = 192;
static const float kHiddenCell = 2.0 * kHalf / float(kHiddenSide - 1);
// The eight corners around a place, and their weights
int hiddenCorner(float3 p, int k, out float weight) {
  float3 at = clamp((p / kHalf * 0.5 + 0.5) * float(kHiddenSide - 1), 0.0,
                    float(kHiddenSide - 1) - 0.001);
  int3 low = clamp(int3(at), 0, kHiddenSide - 2), o = int3(k & 1, (k >> 1) & 1, k >> 2);
  float3 w = select(o == 1, at - float3(low), 1.0 - at + float3(low));
  weight = w.x * w.y * w.z;
  int3 q = low + o;
  return 3 * ((q.z * kHiddenSide + q.y) * kHiddenSide + q.x);
}
float gridShape(float3 p) {
  float sum = 0.0, weight;
  for (int k = 0; k < 8; k++) {
    int i = hiddenCorner(p, k, weight);
    sum += weight * asfloat(hiddenGrid[i]);
  }
  return sum;
}
Surface gridSurface(float3 p) {
  float4 sum = float4(0.0);
  float metalness = 0.0, weight;
  for (int k = 0; k < 8; k++) {
    int i = hiddenCorner(p, k, weight);
    uint c = hiddenGrid[i + 1];
    sum += weight * float4(float(c & 255u), float((c >> 8) & 255u), float((c >> 16) & 255u),
                           float(c >> 24)) / 255.0;
    metalness += weight * float(hiddenGrid[i + 2]) / 255.0;
  }
  Surface s;
  s.color = sum.rgb * sum.rgb;
  s.roughness = sum.a;
  s.metalness = metalness;
  return s;
}

float hiddenShape(float3 p) {
  if (pass.object == 1) return gridShape(p);
  float2 d = hiddenParts(p);
  float h = max(0.08 - abs(d.x - d.y), 0.0) / 0.08;
  return min(d.x, d.y) - 0.02 * h * h;  // round where they meet
}
Surface hiddenSurface(float3 p) {
  if (pass.object == 1) return gridSurface(p);
  float2 d = hiddenParts(p);
  float ring = smoothstep(-0.02, 0.02, d.x - d.y);
  float bands = smoothstep(-0.15, 0.15, sin(9.0 * p.x + 3.0 * p.y));
  float rough = smoothstep(-0.15, 0.15, sin(7.0 * p.y - 4.0 * p.z));
  Surface s;
  s.color = lerp(lerp(float3(0.8, 0.22, 0.12), float3(0.12, 0.32, 0.7), bands),
                 float3(0.95, 0.68, 0.3), ring);
  s.roughness = lerp(lerp(0.3, 0.7, rough), 0.35, ring);
  s.metalness = ring;
  return s;
}

// ---------------------------------------------------------------------------
// Light: spherical Gaussians, color * exp(sharpness * (cos of the angle - 1))
// (Wang et al. 2009). Their products have integrals that can be written down.

struct Lobe : IDifferentiable {
  float3 axis;
  float sharpness;
  float3 color;
};

enum LightKind { kLearned, kHidden, kNew };

static const float4 kHiddenLights[6] = {
    float4(0.5, -0.7, 0.5, 60.0), float4(-0.8, -0.3, 0.5, 25.0), float4(0.0, -1.0, 0.0, 1.6),
    float4(0.1, -0.2, -1.0, 12.0), float4(0.9, 0.1, -0.4, 30.0), float4(0.0, 1.0, 0.1, 2.0)};
static const float3 kHiddenColors[6] = {
    float3(14.0, 12.0, 9.0), float3(1.5, 3.0, 6.0), float3(0.5, 0.6, 0.8),
    float3(3.0, 1.6, 1.0), float3(4.0, 5.0, 4.0), float3(0.15, 0.12, 0.1)};
static const float4 kNewLights[3] = {
    float4(-0.6, -0.8, 0.2, 40.0), float4(0.7, 0.0, 0.7, 20.0), float4(0.0, -1.0, 0.0, 1.5)};
static const float3 kNewColors[3] = {float3(12.0, 12.0, 12.0), float3(5.0, 3.0, 2.0),
                                     float3(0.3, 0.3, 0.35)};

int lightCount(LightKind kind) {
  return kind == LightKind::kLearned ? kLights : kind == LightKind::kHidden ? 6 : 3;
}

[Differentiable]
Lobe learnedLight(no_diff int i) {
  float4 a = load4(i * kLightNumbers), b = load4(i * kLightNumbers + 4);
  Lobe lobe;
  lobe.axis = a.xyz / sqrt(dot(a.xyz, a.xyz) + 1e-12);
  lobe.sharpness = 1.5 + exp(a.w);  // what is wider is not in the formulas
  lobe.color = exp(b.xyz);
  return lobe;
}
[Differentiable]
Lobe light(no_diff int i, no_diff LightKind kind) {
  if (kind == LightKind::kLearned) return learnedLight(i);
  Lobe lobe;
  no_diff float4 a = kind == LightKind::kHidden ? kHiddenLights[min(i, 5)] : kNewLights[min(i, 2)];
  lobe.axis = no_diff normalize(a.xyz);
  if (kind == LightKind::kNew) {
    no_diff float s = sin(pass.newTurn), c = cos(pass.newTurn);
    lobe.axis = no_diff float3(c * lobe.axis.x + s * lobe.axis.z, lobe.axis.y,
                               c * lobe.axis.z - s * lobe.axis.x);
  }
  lobe.sharpness = a.w;
  lobe.color = kind == LightKind::kHidden ? kHiddenColors[min(i, 5)] : kNewColors[min(i, 2)];
  return lobe;
}

// Integral of the product of two over all directions
[Differentiable]
float product(float3 a, float l, float3 b, float m) {
  float3 sum = l * a + m * b, apart = a - b;
  float u = sqrt(dot(sum, sum) + 1e-8);
  return 2.0 * kPi * exp(-l * m * dot(apart, apart) / (u + l + m)) * (1.0 - exp(-2.0 * u)) / u;
}

// Integral of one and the cosine to the normal, where that is positive: a fit
// by S. Hill (2016)
[Differentiable]
float cosineIntegral(float cosine, float l) {
  float e = exp(-l), e2 = e * e;
  float scale = 1.0 + 2.0 * e2 - 1.0 / l, bias = (e - e2) / l - e2;
  float x = sqrt(max(1.0 - scale, 1e-6));
  float x0 = 0.36 * cosine, x1 = x / (4.0 * 0.36);
  float y = abs(x0) <= x1 ? (x0 + x1) * (x0 + x1) / x : max(cosine, 0.0);
  return max(scale * y + bias, 0.0) * 2.0 * kPi / l * (1.0 - exp(-2.0 * l));
}

// Light from the surface to the eye. The mirror direction gets a lobe too, as
// wide as the roughness makes it, with the GGX distribution close to it.
[Differentiable]
float3 shade(Surface s, float3 n, no_diff float3 toEye, no_diff LightKind kind) {
  float nv = max(dot(n, toEye), 0.05);
  float3 mirror = 2.0 * dot(n, toEye) * n - toEye;
  float alpha = s.roughness * s.roughness;
  float width = 2.0 / (alpha * alpha) / (4.0 * nv);
  float k = 0.5 * alpha;
  float hidden = nv * (1.0 - k) + k;  // by the bumps themselves (Smith)
  float3 f0 = lerp(float3(0.04), s.color, s.metalness);
  float grazing = 1.0 - min(nv, 1.0), g2 = grazing * grazing;
  float3 fresnel = f0 + (1.0 - f0) * (g2 * g2 * grazing);
  float3 mirrored = fresnel * (nv / (4.0 * hidden * hidden) / (kPi * alpha * alpha));
  float3 diffuse = s.color * ((1.0 - s.metalness) / kPi);
  float3 sum = float3(0.0);
  [MaxIters(kLights)]
  for (int i = 0; i < lightCount(kind); i++) {
    Lobe lobe = light(i, kind);
    sum += lobe.color * (diffuse * cosineIntegral(dot(lobe.axis, n), lobe.sharpness) +
                         mirrored * product(lobe.axis, lobe.sharpness, mirror, width));
  }
  return sum;
}

float3 skyOf(float3 direction, LightKind kind) {
  float3 sum = float3(0.0);
  for (int i = 0; i < lightCount(kind); i++) {
    Lobe lobe = light(i, kind);
    sum += lobe.color * exp(lobe.sharpness * (dot(lobe.axis, direction) - 1.0));
  }
  return sum;
}

// ---------------------------------------------------------------------------
// Shape

[BackwardDerivative(loadFieldBackward)]
float loadField(int i) { return field[i]; }
void loadFieldBackward(int i, float d) {
  if (d != 0.0) InterlockedAdd(fieldGradients[i], d);
}
int cornerOf(int3 q) { return (q.z * kFieldSide + q.y) * kFieldSide + q.x; }

[Differentiable]
float learnedShape(float3 p) {
  float3 at = clamp((p / kHalf * 0.5 + 0.5) * 64.0, 0.0, 63.999);
  // Once more, as int() of a broken number can be anything, and writing to any
  // place stops the GPU.
  no_diff int3 low = clamp(int3(at), 0, 63);
  float3 w = at - float3(low);
  float sum = 0.0;
  [ForceUnroll]
  for (int k = 0; k < 8; k++) {
    no_diff int3 o = int3(k & 1, (k >> 1) & 1, k >> 2);
    sum += (o.x == 1 ? w.x : 1.0 - w.x) * (o.y == 1 ? w.y : 1.0 - w.y) *
           (o.z == 1 ? w.z : 1.0 - w.z) * loadField(cornerOf(low + o));
  }
  return sum;
}

// How fast it grows in one direction, inside of the cell of the point. Two
// points next to it would do, but where they are in two cells they mix two
// slopes, and for a ray that touches the surface these differ a lot.
float slopeAlong(float3 p, float3 direction) {
  float3 at = clamp((p / kHalf * 0.5 + 0.5) * 64.0, 0.0, 63.999);
  int3 low = clamp(int3(at), 0, 63);
  float3 w = at - float3(low), sum = float3(0.0);
  for (int k = 0; k < 8; k++) {
    int3 o = int3(k & 1, (k >> 1) & 1, k >> 2);
    float3 part = select(o == 1, w, 1.0 - w), sign = select(o == 1, float3(1.0), float3(-1.0));
    sum += sign * float3(part.y * part.z, part.x * part.z, part.x * part.y) *
           field[cornerOf(low + o)];
  }
  return dot(sum, direction) / kCell;
}

float shapeAt(float3 p, bool known) { return known ? hiddenShape(p) : learnedShape(p); }

// Over two cells: the slope of a single one jumps to the next.
[Differentiable]
float3 learnedSlope(float3 p) {
  float h = kCell;
  return float3(learnedShape(p + float3(h, 0.0, 0.0)) - learnedShape(p - float3(h, 0.0, 0.0)),
                learnedShape(p + float3(0.0, h, 0.0)) - learnedShape(p - float3(0.0, h, 0.0)),
                learnedShape(p + float3(0.0, 0.0, h)) - learnedShape(p - float3(0.0, 0.0, h))) /
         (2.0 * h);
}
float3 hiddenNormal(float3 p) {
  float h = pass.object == 1 ? 1.5 * kHiddenCell : 0.002;
  return normalize(float3(hiddenShape(p + float3(h, 0.0, 0.0)) - hiddenShape(p - float3(h, 0.0, 0.0)),
                          hiddenShape(p + float3(0.0, h, 0.0)) - hiddenShape(p - float3(0.0, h, 0.0)),
                          hiddenShape(p + float3(0.0, 0.0, h)) - hiddenShape(p - float3(0.0, 0.0, h))));
}

struct Ray {
  float3 origin, direction;
};
struct Hit {
  bool found;
  float t;       // where the surface is
  float lowest;  // where the distance is smallest, if it is not found
};

Ray rayOf(Camera camera, float2 at) {  // at: -1 to 1
  float3 d = float3(at * camera.lens.xy, 1.0);
  Ray ray;
  ray.origin = float3(camera.rows[0].w, camera.rows[1].w, camera.rows[2].w);
  ray.direction = normalize(float3(dot(camera.rows[0].xyz, d), dot(camera.rows[1].xyz, d),
                                   dot(camera.rows[2].xyz, d)));
  return ray;
}

// Steps of one length, because while it is learned the field is no distance
// yet. Then the place where it changes its sign.
Hit trace(Ray ray, bool known) {
  Hit hit = {false, 0.0, -1.0};
  float middle = -dot(ray.origin, ray.direction);
  float away2 = dot(ray.origin, ray.origin) - middle * middle;
  float radius = 1.08;
  if (away2 > radius * radius) return hit;
  float half = sqrt(radius * radius - away2);
  float start = max(middle - half, 0.0);
  const int steps = 72;
  float size = (middle + half - start) / float(steps);
  // The grid of a model is a distance already, and has parts that are thinner
  // than such a step.
  bool grid = known && pass.object == 1;
  float before = shapeAt(ray.origin + start * ray.direction, known), least = before;
  hit.lowest = start;
  float last = start;
  for (int i = 1; i <= (grid ? 320 : steps); i++) {
    if (grid) size = max(0.8 * before, 0.5 * kHiddenCell);
    float t = grid ? last + size : start + float(i) * size;
    if (grid && t > middle + half) return hit;
    last = t;
    float now = shapeAt(ray.origin + t * ray.direction, known);
    if (now < least) {
      least = now;
      hit.lowest = t;
    }
    if (now < 0.0 && before >= 0.0) {
      float a = t - size, b = t, fa = before, fb = now;
      for (int k = 0; k < 24; k++) {
        float m = k % 2 == 0 ? lerp(a, b, fa / (fa - fb)) : 0.5 * (a + b);
        float fm = shapeAt(ray.origin + m * ray.direction, known);
        if (fm >= 0.0) { a = m; fa = fm; } else { b = m; fb = fm; }
      }
      hit.found = true;
      hit.t = lerp(a, b, fa / (fa - fb));
      return hit;
    }
    before = now;
  }
  return hit;
}

// Where the ray meets the surface, as a function of the surface. The search
// above is not differentiated. At the place that it found, f(o + t d) = 0, so
// when f grows by df, t has to grow by -df / (slope along the ray): the theorem
// of implicit functions. The value is t itself, only the derivative is new
// (Yariv et al. 2020).
[Differentiable]
float3 meeting(no_diff Ray ray, no_diff float t) {
  no_diff float3 p = ray.origin + t * ray.direction;
  float f = learnedShape(p);
  // The slope right here, not the one over two cells that the light sees. A ray
  // that only touches the surface would move the hit very far.
  no_diff float slope = no_diff slopeAlong(p, ray.direction);
  no_diff float along = min(slope, -pass.flattest);
  return p - ray.direction * ((f - detach(f)) / along);
}

// ---------------------------------------------------------------------------
// Loss

[Differentiable]
float3 tone(float3 c) { return c / (1.0 + c); }  // bright places do not count more

[Differentiable]
float3 colorAt(no_diff Ray ray, no_diff float t, no_diff LightKind kind) {
  float3 p = ray.origin + t * ray.direction, n;
  if (pass.shape == 1) {
    p = meeting(ray, t);
    float3 slope = learnedSlope(p);
    n = slope / sqrt(dot(slope, slope) + 1e-8);
    if (pass.onlyOutline == 1) {
      p = detach(p);
      n = detach(n);
    }
  } else {
    n = no_diff hiddenNormal(ray.origin + t * ray.direction);
  }
  return shade(learnedSurface(p), n, -ray.direction, kind);
}

// A ray that misses has a derivative too if the edge is soft: how close to the
// surface it gets decides how likely it is to hit.
[Differentiable]
float edgeLoss(no_diff float3 closest, no_diff float mask) {
  float x = -pass.sharpness * learnedShape(closest);
  // Cross entropy of sigmoid(x), without an overflow
  return pass.maskWeight / pass.sharpness *
         (max(x, 0.0) - x * mask + log(1.0 + exp(-abs(x))));
}

[Differentiable]
float lossOf(no_diff Ray ray, no_diff Hit hit, no_diff float4 wanted, no_diff float3 near) {
  float loss = 0.0;
  if (hit.found && wanted.w > 0.5) {
    LightKind kind = pass.knownLight == 1 ? LightKind::kHidden : LightKind::kLearned;
    float3 wrong = tone(colorAt(ray, hit.t, kind)) - no_diff tone(wanted.rgb);
    loss += dot(sqrt(wrong * wrong + 1e-6), float3(1.0));
    // Neighbours have the same material, more often than not.
    no_diff float3 p = ray.origin + hit.t * ray.direction;
    Surface a = learnedSurface(p), b = learnedSurface(p + near);
    float3 c = a.color - b.color;
    float2 d = float2(a.roughness - b.roughness, a.metalness - b.metalness);
    loss += pass.materialSmooth * (dot(sqrt(c * c + 1e-4), float3(1.0)) +
                                   dot(sqrt(d * d + 1e-4), float2(1.0)));
  } else if (pass.shape == 1 && hit.lowest >= 0.0) {
    loss += edgeLoss(ray.origin + hit.lowest * ray.direction, wanted.w);
  }
  return loss;
}

struct Sample {
  Ray ray;
  Hit hit;
  float4 wanted;
  float3 near;
};
Sample sampleOf(uint i) {
  uint state = (i * 1973u + uint(pass.step) * 9277u + uint(pass.seed) * 26699u) | 1u;
  random(state);
  int photo = int(random(state) % uint(pass.trainCount));
  int2 pixel = int2(random(state) % uint(pass.size), random(state) % uint(pass.size));
  Sample s;
  s.ray = rayOf(cameras[photo], (float2(pixel) + 0.5) / float(pass.size) * 2.0 - 1.0);
  s.hit = trace(s.ray, pass.shape == 0);
  s.wanted = photos[(photo * pass.size + pixel.y) * pass.size + pixel.x];
  s.near = (float3(float(random(state) >> 8), float(random(state) >> 8), float(random(state) >> 8)) /
                16777216.0 - 0.5) * 0.06;
  return s;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void inverse_train_comp(uint3 id: SV_DispatchThreadID) {
  Sample s = sampleOf(id.x);
  bwd_diff(lossOf)(s.ray, s.hit, s.wanted, s.near, 1.0 / float(pass.batch));
}

// For the check: the loss of every ray, and what it met
[shader("compute")]
[numthreads(64, 1, 1)]
void inverse_loss_comp(uint3 id: SV_DispatchThreadID) {
  changedParameter = pass.changed;
  change = pass.epsilon;
  Sample s = sampleOf(id.x);
  results[id.x] = float4(lossOf(s.ray, s.hit, s.wanted, s.near), s.hit.found ? 1.0 : 0.0,
                         s.hit.t, 0.0);
}

// ---------------------------------------------------------------------------
// Between the four grids and the field

// Corner k of the coarse cell in which corner q of the field lies
int parentOf(int level, int3 q, int k, out float weight) {
  int step = 64 / kCells[level], n = kCells[level] + 1;
  int3 low = min(q / step, n - 2);
  float3 w = float3(q - low * step) / float(step);
  int3 o = int3(k & 1, (k >> 1) & 1, k >> 2);
  weight = (o.x == 1 ? w.x : 1.0 - w.x) * (o.y == 1 ? w.y : 1.0 - w.y) *
           (o.z == 1 ? w.z : 1.0 - w.z);
  int3 p = low + o;
  return (p.z * n + p.y) * n + p.x;
}
int3 cornerAt(uint i) {
  return int3(int(i) % kFieldSide, int(i) / kFieldSide % kFieldSide,
              int(i) / (kFieldSide * kFieldSide));
}
float3 placeAt(int3 q) { return float3(q) * kCell - kHalf; }

[shader("compute")]
[numthreads(64, 1, 1)]
void inverse_bake_comp(uint3 id: SV_DispatchThreadID) {
  if (int(id.x) >= cornersOf(3)) return;
  changedParameter = pass.changed;
  change = pass.epsilon;
  int3 q = cornerAt(id.x);
  float sum = length(placeAt(q)) - 0.6;  // a ball, if nothing is learned
  int at = kShapeAt;
  for (int level = 0; level < kLevels; level++) {
    for (int k = 0; k < 8; k++) {
      float weight;
      int i = parentOf(level, q, k, weight);
      if (weight > 0.0) sum += weight * read(at + i);
    }
    at += cornersOf(level);
  }
  field[id.x] = sum;
}

// A distance grows by 1 for every step away from the surface (the eikonal
// equation), and the surface is smooth.
[Differentiable]
float expectation(no_diff int3 q) {
  float f = loadField(cornerOf(q));
  float3 after = float3(loadField(cornerOf(q + int3(1, 0, 0))), loadField(cornerOf(q + int3(0, 1, 0))),
                        loadField(cornerOf(q + int3(0, 0, 1))));
  float3 before = float3(loadField(cornerOf(q - int3(1, 0, 0))), loadField(cornerOf(q - int3(0, 1, 0))),
                         loadField(cornerOf(q - int3(0, 0, 1))));
  float3 slope = (after - f) / kCell;
  float wrong = sqrt(dot(slope, slope) + 1e-8) - 1.0;
  float bend = (after.x + after.y + after.z + before.x + before.y + before.z - 6.0 * f) / kCell;
  // Close to the surface more than far from it
  no_diff float close = exp(-abs(f) / 0.1);
  return (pass.eikonal * wrong * wrong + pass.smooth * bend * bend) * (close + 0.05);
}
[shader("compute")]
[numthreads(64, 1, 1)]
void inverse_expect_comp(uint3 id: SV_DispatchThreadID) {
  if (int(id.x) >= cornersOf(3)) return;
  int3 q = cornerAt(id.x);
  if (any(q == 0) || any(q == kFieldSide - 1)) return;
  bwd_diff(expectation)(q, 1.0 / float(cornersOf(3)));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void inverse_spread_comp(uint3 id: SV_DispatchThreadID) {
  if (int(id.x) >= cornersOf(3)) return;
  float d = fieldGradients[id.x];
  fieldGradients[id.x] = 0.0;
  if (d == 0.0 || !isfinite(d)) return;
  int3 q = cornerAt(id.x);
  int at = kShapeAt;
  for (int level = 0; level < kLevels; level++) {
    if (float(level) >= pass.levels) return;
    for (int k = 0; k < 8; k++) {
      float weight;
      int i = parentOf(level, q, k, weight);
      if (weight > 0.0) InterlockedAdd(gradients[at + i], weight * d);
    }
    at += cornersOf(level);
  }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void inverse_adam_comp(uint3 id: SV_DispatchThreadID, uint3 group: SV_GroupID,
                       uint index: SV_GroupIndex) {
  // More groups than a dispatch may have in one direction
  int i = int((group.y * 65535u + group.x) * 64u + index);
  if (i >= pass.count) return;
  float g = gradients[i];
  gradients[i] = 0.0;
  // No ray has asked for a change here.
  if (g == 0.0 || !isfinite(g)) return;
  float2 m = lerp(float2(g, g * g), moments[i], float2(0.9, 0.99));
  moments[i] = m;
  float2 unbias = 1.0 / (1.0 - pow(float2(0.9, 0.99), float(pass.step)));
  parameters[i] -= pass.rate * rates[i] * m.x * unbias.x / (sqrt(m.y * unbias.y) + 1e-12);
}

// ---------------------------------------------------------------------------
// Pictures

struct Look {
  bool found;
  float3 color;
  float3 normal;
  Surface surface;
  float3 place;
};
// known: with the hidden shape, material and light, unless the light is new
Look look(Ray ray, bool known, LightKind kind) {
  Look l;
  l.found = false;
  l.color = l.normal = l.place = float3(0.0);
  l.surface.color = float3(0.0);
  l.surface.roughness = l.surface.metalness = 0.0;
  bool knownShape = known || pass.shape == 0;
  Hit hit = trace(ray, knownShape);
  if (!hit.found) return l;
  l.found = true;
  l.place = ray.origin + hit.t * ray.direction;
  l.normal = knownShape ? hiddenNormal(l.place) : normalize(learnedSlope(l.place));
  l.surface = known ? hiddenSurface(l.place) : learnedSurface(l.place);
  l.color = shade(l.surface, l.normal, -ray.direction, kind);
  return l;
}

LightKind foundLight() { return pass.knownLight == 1 ? LightKind::kHidden : LightKind::kLearned; }

[shader("compute")]
[numthreads(8, 8, 1)]
void inverse_photos_comp(uint3 id: SV_DispatchThreadID) {
  int photo = int(id.y) / pass.size;
  int2 pixel = int2(int(id.x), int(id.y) % pass.size);
  Look l = look(rayOf(cameras[photo], (float2(pixel) + 0.5) / float(pass.size) * 2.0 - 1.0), true,
                LightKind::kHidden);
  uint state = (id.y * uint(pass.size) + id.x) * 1973u + uint(pass.seed) * 26699u;
  random(state);
  float3 color = l.color;
  for (int k = 0; k < 3; k++)
    color[k] = max(color[k] * (1.0 + pass.noise * (float(random(state) >> 8) / 8388608.0 - 1.0)), 0.0);
  photos[id.y * uint(pass.size) + id.x] = float4(color, l.found ? 1.0 : 0.0);
}

// Everything about the photos for testing, for the numbers at the end
[shader("compute")]
[numthreads(8, 8, 1)]
void inverse_measure_comp(uint3 id: SV_DispatchThreadID) {
  int photo = int(id.y) / pass.size;
  int2 pixel = int2(int(id.x), int(id.y) % pass.size);
  Ray ray = rayOf(cameras[pass.trainCount + photo], (float2(pixel) + 0.5) / float(pass.size) * 2.0 - 1.0);
  Look right = look(ray, true, LightKind::kHidden), found = look(ray, false, foundLight());
  Look newRight = look(ray, true, LightKind::kNew), newFound = look(ray, false, LightKind::kNew);
  uint at = (id.y * uint(pass.size) + id.x) * 8u;
  results[at] = float4(right.color, right.found ? 1.0 : 0.0);
  results[at + 1] = float4(found.color, found.found ? 1.0 : 0.0);
  results[at + 2] = float4(right.surface.color, right.surface.roughness);
  results[at + 3] = float4(found.surface.color, found.surface.roughness);
  results[at + 4] = float4(newRight.color, right.surface.metalness);
  results[at + 5] = float4(newFound.color, found.surface.metalness);
  results[at + 6] = float4(dot(right.normal, found.normal), found.found ? hiddenShape(found.place) : 0.0, 0.0, 0.0);
  results[at + 7] = float4(0.0);
}

// What goes in, what comes out, and what it is good for. Above: the photos, the
// object from a new place, the same under a light that no photo had. Below, what
// was found: color and shape (or roughness and metalness) of the surface, light
float4 story(int place, float2 p) {
  if (place == 0) {
    int side = int(ceil(sqrt(float(pass.trainCount))));
    float2 at = (0.5 * p + 0.5) * float(side);
    int photo = int(at.y) * side + int(at.x);
    if (photo >= pass.trainCount) return float4(float3(0.03), 0.0);
    int2 pixel = int2(frac(at) * float(pass.size));
    float4 c = photos[(photo * pass.size + pixel.y) * pass.size + pixel.x];
    return float4(c.w > 0.5 ? c.rgb : float3(0.012), 1.0);
  }
  if (place == 5) {
    float angle = p.x * kPi, height = p.y * 0.5 * kPi;
    float3 d = float3(sin(angle) * cos(height), sin(height), cos(angle) * cos(height));
    return float4(0.35 * skyOf(d, foundLight()), 1.0);
  }
  Look l = look(rayOf(cameras[pass.photoCount], p), false,
                place == 2 ? LightKind::kNew : foundLight());
  if (!l.found) return float4(place < 3 ? float3(0.012) : float3(0.09), place < 3 ? 1.0 : 0.0);
  if (place < 3) return float4(l.color, 1.0);
  if (place == 3) return float4(pow(l.surface.color, float3(1.0 / 2.2)), 0.0);
  // As if it were of plaster, with a lamp at the camera
  if (pass.shape == 1)
    return float4(float3(0.15 + 0.75 * saturate(dot(l.normal, normalize(l.place * -1.0 +
        rayOf(cameras[pass.photoCount], p).origin)))), 0.0);
  return float4(l.surface.roughness, l.surface.metalness, 0.25, 0.0);
}

// 3 x 2 pictures. Above: right, found, color of the surface. Below: roughness
// and metalness (or the normal), light, and both with a light that no photo
// had. Where a picture has two halves, the left or upper one is right.
[shader("compute")]
[numthreads(8, 8, 1)]
void inverse_view_comp(uint3 id: SV_DispatchThreadID) {
  if (any(int2(id.xy) >= int2(pass.width, pass.height))) return;
  float2 at = (float2(id.xy) + 0.5) / float2(pass.width, pass.height) * float2(3.0, 2.0);
  int2 cell = int2(at);
  float2 p = frac(at) * 2.0 - 1.0;
  int place = cell.y * 3 + cell.x;
  bool right = place == 0 || (place != 1 && p.x < 0.0);
  if (pass.compare == 0) {
    image[id.y * uint(pass.width) + id.x] = story(place, p);
    return;
  }
  float4 color = float4(0.0, 0.0, 0.0, 1.0);
  float2 pixel = 6.0 / float2(pass.width, pass.height);  // in p: a little line
  if (place == 4) {
    bool above = p.y < 0.0;
    float2 q = float2(p.x, above ? 2.0 * p.y + 1.0 : 2.0 * p.y - 1.0);
    float angle = q.x * kPi, height = q.y * 0.5 * kPi;
    float3 d = float3(sin(angle) * cos(height), sin(height), cos(angle) * cos(height));
    color = float4(0.35 * skyOf(d, above ? LightKind::kHidden : foundLight()), 1.0);
    if (abs(p.y) < pixel.y) color = float4(1.0);
  } else {
    Ray ray = rayOf(cameras[pass.photoCount], p);
    LightKind kind = place == 5 ? LightKind::kNew : right ? LightKind::kHidden : foundLight();
    Look l = look(ray, right, kind);
    color.rgb = l.found ? l.color : float3(0.012);
    if (place == 2) color = float4(l.found ? pow(l.surface.color, float3(1.0 / 2.2)) : float3(0.09), 0.0);
    if (place == 3) {
      float3 shown = pass.shape == 1 ? 0.5 * l.normal + 0.5
                                     : float3(l.surface.roughness, l.surface.metalness, 0.25);
      color = float4(l.found ? shown : float3(0.09), 0.0);
    }
    if (place != 0 && place != 1 && abs(p.x) < pixel.x) color = float4(1.0);
  }
  image[id.y * uint(pass.width) + id.x] = color;
}
