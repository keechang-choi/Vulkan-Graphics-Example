// A scene as a function: position and direction -> color and density. Learned
// from photos whose cameras are known.
//
// A group of threads is one ray, a thread is one place on it.

struct Camera {
  float4 rows[3];  // camera to world, w: position
  float4 lens;     // tan of half the angle of view, x and y
};
[[vk::binding(0)]] StructuredBuffer<uint> photos;  // 3 sizes, one after another
// Of the photos for training, for testing, and that of the viewer
[[vk::binding(1)]] StructuredBuffer<Camera> cameras;
[[vk::binding(2)]] RWStructuredBuffer<float> parameters;
[[vk::binding(3)]] RWStructuredBuffer<float> gradients;
[[vk::binding(4)]] RWStructuredBuffer<float2> moments;  // of Adam
// How much light a small cube takes away, to know where to look
[[vk::binding(5)]] RWStructuredBuffer<float> occupancy;
[[vk::binding(6)]] RWStructuredBuffer<float4> image;  // w: samples
[[vk::binding(7)]] RWStructuredBuffer<float> errors;  // for each ray
[[vk::binding(8)]] StructuredBuffer<int> checked;     // numbers to change

struct Pass {
  int count;  // of parameters
  int step;   // starts with 1
  int rays;   // for each step
  float rate;
  int photoSize;
  int level;  // 0: photos as they are, 1: half as large, 2: a quarter
  int trainCount;
  int testCount;
  int first;  // ray of this dispatch
  int width;  // of the viewer
  int height;
  int stride;  // pixels between the rays, 0: all pixels once more
  int keep;    // adds to the picture, or replaces it
  int seed;
  float epsilon;
  int wholeTest;  // all pixels of the test photos, or some
  float fogCost;  // of taking away light, for every place on a ray
};
[[vk::push_constant]] Pass pass;

#include "../common/learning.slang"

// What contains the scene. Up is -y.
static const float3 kLow = float3(-2.9, -1.95, -2.2);
static const float3 kHigh = float3(2.9, 0.35, 2.2);
static const float kLargestSide = 5.8;

// ---------------------------------------------------------------------------
// Two ways to keep the function

interface IField {
  // The color, and the density per unit of length
  [Differentiable]
  static float4 at(no_diff float3 position, no_diff float3 direction);
}

// The compiler has to know both: density is never negative, colors are 0 to 1.
[Differentiable]
float4 finish(float density, Array<float, 3> color) {
  // Black would like -infinity, where the derivative of this is inf / inf.
  float3 x = clamp(float3(color[0], color[1], color[2]), -12.0, 12.0);
  return float4(1.0 / (1.0 + exp(-x)),
                exp(clamp(density, -12.0, 8.0)));
}

// Waves, so that the network can learn fine details
void waves(float3 x, int bands, int at, inout Array<float, 64> result) {
  for (int k = 0; k < bands; k++) {
    float3 angle = 3.14159265 * float(1 << k) * x;
    for (int c = 0; c < 3; c++) {
      result[at + 6 * k + c] = sin(angle[c]);
      result[at + 6 * k + 3 + c] = cos(angle[c]);
    }
  }
}

// These numbers are also in volume.cpp.
static const int kWidth = 64;
static const int kBands = 9;           // of the position
static const int kDirectionBands = 2;  // reflections are blurred by this
static const int kFeatures = 48;
static const int kLast = 32;

// 1: one network for everything (NeRF, Mildenhall et al. 2020), but smaller
struct Network : IField {
  static Array<float, 6 * kBands> encode(float3 position) {
    Array<float, 64> all;
    waves(position / (0.5 * kLargestSide), kBands, 0, all);
    Array<float, 6 * kBands> x;
    for (int i = 0; i < 6 * kBands; i++) x[i] = all[i];
    return x;
  }
  [Differentiable]
  static float4 at(no_diff float3 position, no_diff float3 direction) {
    static const int W = kWidth, I = 6 * kBands, D = 6 * kDirectionBands;
    static const int l1 = (I + 1) * W, l2 = l1 + (W + 1) * W;
    static const int l3 = l2 + (W + 1) * W, l4 = l3 + (W + 1) * W;
    static const int l5 = l4 + (W + 1) * (kFeatures + 1);
    static const int l6 = l5 + (kFeatures + D + 1) * kLast;
    let x = no_diff encode(position);
    let a = relu(layer<I, W>(0, x));
    let b = relu(layer<W, W>(l1, a));
    let c = relu(layer<W, W>(l2, b));
    let d = relu(layer<W, W>(l3, c));
    let e = layer<W, kFeatures + 1>(l4, d);
    return colorOf<kFeatures>(l5, l6, e, direction);
  }
}

// The density comes from the place alone. Only the color also depends on the
// direction: otherwise a wrong shape could look right from every photo.
[Differentiable]
float4 colorOf<let F : int>(int first, int second, Array<float, F + 1> x,
                            no_diff float3 direction) {
  static const int D = 6 * kDirectionBands;
  no_diff Array<float, 64> encoded;
  waves(direction, kDirectionBands, 0, encoded);
  Array<float, F + D> y;
  [ForceUnroll]
  for (int i = 0; i < F + D; i++) y[i] = i < F ? x[i + 1] : encoded[i - F];
  let a = relu(layer<F + D, kLast>(first, y));
  let color = layer<kLast, 3>(second, a);
  return finish(x[0], color);
}

// 2: learned numbers at the points of 8 grids, and a small network. The fine
// grids would be too large, so a hash decides which points share their numbers
// (Instant NGP, Mueller et al. 2022).
static const int kLevels = 8;
static const int kChannels = 4;
static const int kTable = 1 << 15;  // points for each grid
static const int kHidden = 48;
static const int kGridFeatures = 15;

struct Grid : IField {
  static int sizeOf(int level) {
    return int(8.0 * pow(1.8, float(level)));  // 8 to 490
  }
  static int index(int level, int3 cell) {
    int size = sizeOf(level) + 1;
    uint i = size * size * size <= kTable
                 ? uint((cell.z * size + cell.y) * size + cell.x)
                 : (uint(cell.x) * 73856093u) ^ (uint(cell.y) * 19349663u) ^
                       (uint(cell.z) * 83492791u);
    return (level * kTable + int(i % uint(kTable))) * kChannels;
  }
  [Differentiable]
  static float4 feature(no_diff float3 position, int level) {
    no_diff float3 p =
        (position - kLow) / kLargestSide * float(sizeOf(level));
    no_diff int3 cell = int3(floor(p));
    no_diff float3 f = p - float3(cell);
    float4 sum = float4(0.0);
    [ForceUnroll]
    for (int i = 0; i < 8; i++) {
      no_diff int3 corner = int3(i & 1, (i >> 1) & 1, i >> 2);
      no_diff float3 w = lerp(1.0 - f, f, float3(corner));
      sum += w.x * w.y * w.z * loadSparse4(index(level, cell + corner));
    }
    return sum;
  }
  [Differentiable]
  static float4 at(no_diff float3 position, no_diff float3 direction) {
    static const int I = kLevels * kChannels, D = 6 * kDirectionBands;
    static const int l0 = kLevels * kTable * kChannels;
    static const int l1 = l0 + (I + 1) * kHidden;
    static const int l2 = l1 + (kHidden + 1) * (kGridFeatures + 1);
    static const int l3 = l2 + (kGridFeatures + D + 1) * kLast;
    Array<float, I> x;
    [ForceUnroll]
    for (int level = 0; level < kLevels; level++) {
      float4 f = feature(position, level);
      x[4 * level] = f.x;
      x[4 * level + 1] = f.y;
      x[4 * level + 2] = f.z;
      x[4 * level + 3] = f.w;
    }
    let a = relu(layer<I, kHidden>(l0, x));
    let b = layer<kHidden, kGridFeatures + 1>(l1, a);
    return colorOf<kGridFeatures>(l2, l3, b, direction);
  }
}

// ---------------------------------------------------------------------------
// A ray, and where to look on it

struct Ray {
  float3 origin, direction;
  float near, far;  // where it enters and leaves the box
};

Ray rayOf(int camera, float2 ndc) {
  Camera c = cameras[camera];
  float3 d = normalize(float3(ndc * c.lens.xy, 1.0));
  Ray ray;
  ray.direction =
      float3(dot(c.rows[0].xyz, d), dot(c.rows[1].xyz, d), dot(c.rows[2].xyz, d));
  ray.origin = float3(c.rows[0].w, c.rows[1].w, c.rows[2].w);
  float3 a = (kLow - ray.origin) / ray.direction;
  float3 b = (kHigh - ray.origin) / ray.direction;
  float3 low = min(a, b), high = max(a, b);
  ray.near = max(max(low.x, low.y), max(low.z, 0.05));
  ray.far = max(min(high.x, min(high.y, high.z)), ray.near);
  return ray;
}

float uniform(inout uint state) { return float(random(state) >> 8) / 16777216.0; }

static const int3 kCells = int3(96, 40, 72);
static const int kSteps = 128;  // looks at the occupancy on every ray

int cellOf(float3 p) {
  int3 c = clamp(int3((p - kLow) / (kHigh - kLow) * float3(kCells)), 0, kCells - 1);
  return (c.z * kCells.y + c.y) * kCells.x + c.x;
}

groupshared float groupTaken[kSteps];
groupshared float groupChance[kSteps + 1];
groupshared float groupPlace[kThreads + 1];

// Places close to what the ray probably sees first, and a few everywhere.
// Returns the length of the part of the ray for which this thread's place stands.
float choosePlace(Ray ray, float jitter, out float3 position) {
  float all = ray.far - ray.near;
  for (int i = thread; i < kSteps; i += kThreads)
    groupTaken[i] = occupancy[cellOf(
        ray.origin + ray.direction *
                         (ray.near + all * (float(i) + 0.5) / float(kSteps)))];
  GroupMemoryBarrierWithGroupSync();
  if (thread == 0) {
    float left = 1.0, sum = 0.0;
    for (int i = 0; i < kSteps; i++) {
      // The neighbors too, because the cubes are coarse
      float taken = max(groupTaken[i], max(groupTaken[max(i - 1, 0)],
                                           groupTaken[min(i + 1, kSteps - 1)]));
      groupChance[i] = sum;
      sum += left * taken + 0.3 / float(kSteps);
      // Not all of it: the ray may pass a cube without meeting what is in it.
      left *= 1.0 - 0.3 * groupTaken[i];
    }
    groupChance[kSteps] = sum;
  }
  GroupMemoryBarrierWithGroupSync();
  float wanted =
      (float(thread) + jitter) / float(kThreads) * groupChance[kSteps];
  int low = 0, high = kSteps - 1;
  while (low < high) {
    int middle = (low + high + 1) / 2;
    if (groupChance[middle] <= wanted)
      low = middle;
    else
      high = middle - 1;
  }
  float part = (wanted - groupChance[low]) /
               (groupChance[low + 1] - groupChance[low]);
  groupPlace[thread] = ray.near + all * (float(low) + part) / float(kSteps);
  if (thread == 0) groupPlace[kThreads] = ray.far;
  GroupMemoryBarrierWithGroupSync();
  float a = groupPlace[thread], b = groupPlace[thread + 1];
  position = ray.origin + ray.direction * 0.5 * (a + b);
  return b - a;
}

// ---------------------------------------------------------------------------
// What the camera sees: the same sum as blending from front to back, where
// alpha = 1 - exp(-density * length)

groupshared float4 groupField[kThreads];
groupshared float groupLength[kThreads];

// Also what is needed for the derivative at the place of this thread
struct Seen {
  float3 color;
  float before;  // light that gets from here to the camera
  float after;   // and from just behind
};

Seen look(float4 field, float length) {
  groupField[thread] = field;
  groupLength[thread] = length;
  GroupMemoryBarrierWithGroupSync();
  Seen seen;
  seen.color = float3(0.0);
  float left = 1.0;
  for (int i = 0; i < kThreads; i++) {
    float next = left * exp(-groupField[i].w * groupLength[i]);
    seen.color += (left - next) * groupField[i].rgb;
    if (i == thread) {
      seen.before = left;
      seen.after = next;
    }
    left = next;
  }
  return seen;
}

// d: derivative of the loss for the color of the pixel. More density here shows
// more of this color, and hides everything behind.
float4 lookBackward(Seen seen, float3 d) {
  float behind = 0.0, left = seen.after;
  for (int i = thread + 1; i < kThreads; i++) {
    float next = left * exp(-groupField[i].w * groupLength[i]);
    behind += (left - next) * dot(d, groupField[i].rgb);
    left = next;
  }
  float3 own = groupField[thread].rgb;
  return float4(d * (seen.before - seen.after),
                groupLength[thread] * (seen.after * dot(d, own) - behind));
}

// ---------------------------------------------------------------------------
// Training

float3 photoAt(int photo, int level, int2 pixel) {
  int size = pass.photoSize >> level, all = pass.trainCount + pass.testCount;
  int first = 0;
  for (int i = 0; i < level; i++)
    first += all * (pass.photoSize >> i) * (pass.photoSize >> i);
  uint c = photos[first + (photo * size + pixel.y) * size + pixel.x];
  return float3(float(c & 255u), float((c >> 8) & 255u), float((c >> 16) & 255u)) / 255.0;
}

float2 ndcOf(int2 pixel, int level) {
  return (float2(pixel) + 0.5) / float(pass.photoSize >> level) * 2.0 - 1.0;
}

// The same for all threads of a group
Ray trainingRay(uint index, out float3 wanted, out uint state) {
  state = index + uint(pass.step) * uint(pass.rays) + uint(pass.seed) * 7919u;
  random(state);
  int size = pass.photoSize >> pass.level;
  int photo = int(random(state) % uint(pass.trainCount));
  int x = int(random(state) % uint(size)), y = int(random(state) % uint(size));
  int2 pixel = int2(x, y);
  wanted = photoAt(photo, pass.level, pixel);
  return rayOf(photo, ndcOf(pixel, pass.level));
}

[Differentiable]
float4 fieldAt<Field : IField>(no_diff float3 position, no_diff float3 direction) {
  return Field.at(position, direction);
}

void train<Field : IField>(uint group, uint index) {
  thread = int(index);
  float3 wanted;
  uint state;
  Ray ray = trainingRay(group, wanted, state);
  state += index * 6151u;
  random(state);
  float3 position;
  float length = choosePlace(ray, uniform(state), position);
  float4 field = Field.at(position, ray.direction);
  Seen seen = look(field, length);
  // The loss is the square of the difference.
  float4 d = lookBackward(seen, 2.0 * (seen.color - wanted));
  // Thin fog close to a camera can explain its photo, and is wrong for all
  // others. This makes it disappear, but hardly pulls at what is solid: it is
  // the derivative of 1 - exp(-density * length).
  d.w += pass.fogCost * length * exp(-field.w * length);
  bwd_diff(fieldAt<Field>)(position, ray.direction, d);
}

// Kingma and Ba 2015. Also clears the gradients for the next step.
[shader("compute")]
[numthreads(256, 1, 1)]
void adam_comp(uint3 id: SV_DispatchThreadID) {
  int i = int(id.x);
  if (i >= pass.count) return;
  float g = gradients[i] / float(pass.rays);
  gradients[i] = 0.0;
  float2 m = lerp(float2(g, g * g), moments[i], float2(0.9, 0.99));
  moments[i] = m;
  float2 unbiased = m / (1.0 - pow(float2(0.9, 0.99), float(pass.step)));
  parameters[i] -= pass.rate * unbiased.x / (sqrt(unbiased.y) + 1e-8);
}

// One of 8 cubes at a time. What was there is forgotten slowly.
void occupy<Field : IField>(uint id) {
  int i = int(id) * 8 + pass.step % 8;
  if (i >= kCells.x * kCells.y * kCells.z) return;
  uint state = uint(i) + uint(pass.step) * 91193u;
  random(state);
  int3 cell = int3(i % kCells.x, i / kCells.x % kCells.y, i / kCells.x / kCells.y);
  float3 size = (kHigh - kLow) / float3(kCells);
  // A surface is much thinner than a cube. One point would often miss it.
  float density = 0.0;
  for (int k = 0; k < 4; k++) {
    float x = uniform(state), y = uniform(state), z = uniform(state);
    float3 position = kLow + (float3(cell) + float3(x, y, z)) * size;
    density = max(density, Field.at(position, float3(0.0, 1.0, 0.0)).w);
  }
  occupancy[i] = max(0.95 * occupancy[i], 1.0 - exp(-density * size.x));
}

// ---------------------------------------------------------------------------
// Pictures

// First every eighth pixel, then those between them, and so on
int2 viewPixel(int index) {
  int s = max(pass.stride, 1);
  if (pass.stride == 0)
    return int2(index % pass.width, index / pass.width);
  if (s == 8) {
    int columns = (pass.width + 7) / 8;
    return int2(index % columns, index / columns) * 8;
  }
  int columns = (pass.width + 2 * s - 1) / (2 * s);
  int block = index / 3, corner = index % 3 + 1;
  return int2(block % columns, block / columns) * 2 * s +
         int2(corner & 1, corner >> 1) * s;
}

void draw<Field : IField>(uint group, uint index) {
  thread = int(index);
  int2 pixel = viewPixel(pass.first + int(group));
  bool inside = all(pixel < int2(pass.width, pass.height));
  uint state = uint(pixel.y * pass.width + pixel.x) + uint(pass.seed) * 26699u;
  random(state);
  // In the middle at first, then anywhere in the pixel: smooth edges
  float2 at = float2(0.5);
  if (pass.keep == 1) {
    at.x = uniform(state);
    at.y = uniform(state);
  }
  Ray ray = rayOf(pass.trainCount + pass.testCount,
                  (float2(pixel) + at) / float2(pass.width, pass.height) * 2.0 - 1.0);
  float jitter = pass.keep == 1 ? uniform(state) : 0.5;
  float3 position;
  float length = choosePlace(ray, jitter, position);
  Seen seen = look(Field.at(position, ray.direction), length);
  if (index != 0 || !inside) return;
  int i = pixel.y * pass.width + pixel.x;
  image[i] = float4(seen.color, 1.0) + (pass.keep == 1 ? image[i] : float4(0.0));
}

// Error on photos that were not used for the training
void measure<Field : IField>(uint group, uint index) {
  thread = int(index);
  int size = pass.photoSize, i = pass.first + int(group);
  if (pass.wholeTest == 0) {
    uint state = uint(i);
    random(state);
    i = int(random(state) % uint(pass.testCount * size * size));
  }
  int photo = pass.trainCount + i / (size * size);
  int2 pixel = int2(i % size, i / size % size);
  Ray ray = rayOf(photo, ndcOf(pixel, 0));
  float3 position;
  float length = choosePlace(ray, 0.5, position);
  Seen seen = look(Field.at(position, ray.direction), length);
  float3 d = saturate(seen.color) - photoAt(photo, 0, pixel);
  if (index == 0) errors[group] = dot(d, d);
}

// ---------------------------------------------------------------------------
// Check: (loss(p + e) - loss(p - e)) / 2e. A group is one ray for one of the
// numbers.
void check<Field : IField>(uint group, uint index) {
  thread = int(index);
  float3 wanted;
  uint state;
  Ray ray = trainingRay(group % uint(pass.rays), wanted, state);
  state += index * 6151u;
  random(state);
  float3 position;
  float length = choosePlace(ray, uniform(state), position);
  changedParameter = checked[group / uint(pass.rays)];
  change = pass.epsilon;
  float3 high = look(Field.at(position, ray.direction), length).color;
  GroupMemoryBarrierWithGroupSync();
  change = -pass.epsilon;
  float3 low = look(Field.at(position, ray.direction), length).color;
  // a^2 - b^2 = (a - b)(a + b) keeps more digits.
  if (index == 0)
    errors[group] = dot(high - low, high + low - 2.0 * wanted) / (2.0 * pass.epsilon);
}

// ---------------------------------------------------------------------------
// Slang.cmake makes one shader of every function <name>_comp.

[shader("compute")]
[numthreads(64, 1, 1)]
void train1_comp(uint3 group: SV_GroupID, uint i: SV_GroupIndex) { train<Network>(group.x, i); }
[shader("compute")]
[numthreads(64, 1, 1)]
void train2_comp(uint3 group: SV_GroupID, uint i: SV_GroupIndex) { train<Grid>(group.x, i); }
[shader("compute")]
[numthreads(64, 1, 1)]
void occupy1_comp(uint3 id: SV_DispatchThreadID) { occupy<Network>(id.x); }
[shader("compute")]
[numthreads(64, 1, 1)]
void occupy2_comp(uint3 id: SV_DispatchThreadID) { occupy<Grid>(id.x); }
[shader("compute")]
[numthreads(64, 1, 1)]
void draw1_comp(uint3 group: SV_GroupID, uint i: SV_GroupIndex) { draw<Network>(group.x, i); }
[shader("compute")]
[numthreads(64, 1, 1)]
void draw2_comp(uint3 group: SV_GroupID, uint i: SV_GroupIndex) { draw<Grid>(group.x, i); }
[shader("compute")]
[numthreads(64, 1, 1)]
void measure1_comp(uint3 group: SV_GroupID, uint i: SV_GroupIndex) { measure<Network>(group.x, i); }
[shader("compute")]
[numthreads(64, 1, 1)]
void measure2_comp(uint3 group: SV_GroupID, uint i: SV_GroupIndex) { measure<Grid>(group.x, i); }
[shader("compute")]
[numthreads(64, 1, 1)]
void check1_comp(uint3 group: SV_GroupID, uint i: SV_GroupIndex) { check<Network>(group.x, i); }
[shader("compute")]
[numthreads(64, 1, 1)]
void check2_comp(uint3 group: SV_GroupID, uint i: SV_GroupIndex) { check<Grid>(group.x, i); }
