// Two small networks that learn while the picture is drawn.
//
// The cache answers: how much of the light from other surfaces does this place
// send on? A path can end there and does not have to go on (Mueller et al. 2021). The filter chooses for every pixel how far to average (from noise
// alone, Lehtinen et al. 2018).

struct Ask {  // as in learned.glsl
  float3 position;
  uint normal;
  float3 weight;
  uint view;
  float roughness;
  uint used;
  float2 pad;
};
struct Lesson {
  Ask place;
  float4 light;
};
[[vk::binding(0)]] RWStructuredBuffer<float> parameters;
[[vk::binding(1)]] RWStructuredBuffer<float> gradients;
[[vk::binding(2)]] RWStructuredBuffer<float2> adamMoments;
[[vk::binding(3)]] RWStructuredBuffer<Ask> asks;
[[vk::binding(4)]] RWStructuredBuffer<Lesson> lessons;
[[vk::binding(5)]] RWStructuredBuffer<uint2> levels;
[[vk::binding(6)]] RWStructuredBuffer<float> errors;  // of the check
[[vk::binding(7)]] StructuredBuffer<int> checked;     // numbers to change
[[vk::binding(8)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> accumulated;

// The pictures of realtime.glsl
[[vk::binding(0, 1)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> noisyLight;
[[vk::binding(1, 1)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> surfaceColor;
[[vk::binding(2, 1)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> directLight;
[[vk::binding(3, 1)]] [[vk::image_format("rgba32ui")]] RWTexture2D<uint4> guide;
[[vk::binding(7, 1)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> moments;
[[vk::binding(10, 1)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> workB;

struct Pass {
  int first;    // parameter or lesson
  int count;
  int step;     // of the training, starts with 1
  float rate;
  int2 size;    // of the picture
  float limit;  // largest brightness of a sample
  float epsilon;
  int lessons;  // that were used, for the average
  int moving;
};
[[vk::push_constant]] Pass pass;

#include "../common/learning.slang"

float luminance(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }
float3 limited(float3 c) {
  return pass.limit > 0.0 ? c * min(1.0, pass.limit / max(luminance(c), 1e-6)) : c;
}
float3 unpackDirection(uint v) {
  float2 p = max(float2(int2(v << 16, v) >> 16) / 32767.0, -1.0);
  float3 n = float3(p, 1.0 - abs(p.x) - abs(p.y));
  if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * select(n.xy >= 0.0, float2(1.0), float2(-1.0));
  return normalize(n);
}

// ---------------------------------------------------------------------------
// Cache: grids with learned numbers at their points, and a network. The numbers
// are also in networks.cpp.

static const int kGrids = 6;
static const int kChannels = 4;
static const int kTable = 1 << 15;  // points for each grid
static const float kCoarsest = 1.6;
static const int kWidth = 32;
static const int kInputs = kGrids * kChannels + 7;
static const int kLayer1 = kGrids * kTable * kChannels;
static const int kLayer2 = kLayer1 + (kInputs + 1) * kWidth;
static const int kLayer3 = kLayer2 + (kWidth + 1) * kWidth;
static const int kCacheEnd = kLayer3 + (kWidth + 1) * 3;

int indexOf(int grid, int3 cell) {
  uint i = (uint(cell.x) * 73856093u) ^ (uint(cell.y) * 19349663u) ^
           (uint(cell.z) * 83492791u);
  return (grid * kTable + int((i ^ (i >> 15)) % uint(kTable))) * kChannels;
}

[Differentiable]
float4 gridAt(no_diff float3 position, int grid) {
  no_diff float3 p = position / kCoarsest * float(1 << grid);
  no_diff int3 cell = int3(floor(p));
  no_diff float3 f = p - float3(cell);
  float4 sum = float4(0.0);
  [ForceUnroll]
  for (int i = 0; i < 8; i++) {
    no_diff int3 corner = int3(i & 1, (i >> 1) & 1, i >> 2);
    no_diff float3 w = lerp(1.0 - f, f, float3(corner));
    sum += w.x * w.y * w.z * loadSparse4(indexOf(grid, cell + corner));
  }
  return sum;
}

// Light that leaves, divided by the color of the surface
[Differentiable]
float3 cacheAt(no_diff Ask ask) {
  Array<float, kInputs> x;
  [ForceUnroll]
  for (int grid = 0; grid < kGrids; grid++) {
    float4 f = gridAt(ask.position, grid);
    x[4 * grid] = f.x;
    x[4 * grid + 1] = f.y;
    x[4 * grid + 2] = f.z;
    x[4 * grid + 3] = f.w;
  }
  no_diff float3 normal = unpackDirection(ask.normal);
  no_diff float3 view = unpackDirection(ask.view);
  static const int o = kGrids * kChannels;
  x[o] = normal.x;
  x[o + 1] = normal.y;
  x[o + 2] = normal.z;
  x[o + 3] = view.x;
  x[o + 4] = view.y;
  x[o + 5] = view.z;
  x[o + 6] = ask.roughness;
  let a = relu(layer<kInputs, kWidth>(kLayer1, x));
  let b = relu(layer<kWidth, kWidth>(kLayer2, a));
  let c = layer<kWidth, 3>(kLayer3, b);
  return exp(clamp(float3(c[0], c[1], c[2]), -10.0, 5.0));
}

// Squares and not absolute values: one path finds much too little or much too
// much, and only squares lead to the average. Dark places count as much as
// bright ones. `expected` is the answer itself, as a fixed number.
[Differentiable]
float lossOfCache(float3 answer, no_diff float3 found, no_diff float3 expected) {
  float3 d = (answer - found) / (expected + 0.02);
  return dot(d, d);
}

[Differentiable]
float cacheError(no_diff Lesson lesson, no_diff float3 expected) {
  float3 answer = cacheAt(lesson.place);
  no_diff float used = float(lesson.place.used);
  return used * lossOfCache(answer, lesson.light.rgb, expected);
}

// The paths of the lessons have ended too: one more bounce with every round
[shader("compute")]
[numthreads(64, 1, 1)]
void finishLessons_comp(uint3 id: SV_DispatchThreadID) {
  int i = int(id.x);
  if (i >= pass.count) return;
  Ask ask = asks[2 * pass.size.x * pass.size.y + i];
  float3 light = lessons[i].light.rgb;
  if (ask.used != 0) light += ask.weight * cacheAt(ask);
  lessons[i].light.rgb = limited(light);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void learnCache_comp(uint3 id: SV_DispatchThreadID, uint index: SV_GroupIndex) {
  thread = int(index);
  Lesson lesson = lessons[id.x];
  float3 expected = cacheAt(lesson.place);
  bwd_diff(cacheError)(lesson, expected, 1.0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void adam_comp(uint3 id: SV_DispatchThreadID) {
  int i = int(id.x);
  if (i >= pass.count) return;
  i += pass.first;
  float g = gradients[i] / float(pass.lessons);
  gradients[i] = 0.0;
  if (isnan(g) || isinf(g)) g = 0.0;
  float2 m = lerp(float2(g, g * g), adamMoments[i], float2(0.9, 0.99));
  adamMoments[i] = m;
  float2 unbiased = m / (1.0 - pow(float2(0.9, 0.99), float(pass.step)));
  parameters[i] -= pass.rate * unbiased.x / (sqrt(unbiased.y) + 1e-8);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void answer_comp(uint3 id: SV_DispatchThreadID) {
  int2 pixel = int2(id.xy);
  if (any(pixel >= pass.size)) return;
  int i = 2 * (pixel.y * pass.size.x + pixel.x);
  float3 all = float3(0.0);
  Ask ask = asks[i];
  if (ask.used != 0) {
    float3 light = ask.weight * cacheAt(ask);
    all = light * surfaceColor[pixel].rgb;
    noisyLight[pixel] = float4(limited(noisyLight[pixel].rgb + light), 1.0);
  }
  ask = asks[i + 1];
  if (ask.used != 0) {
    float3 light = ask.weight * cacheAt(ask);
    all += light;
    directLight[pixel] = float4(directLight[pixel].rgb + limited(light), 1.0);
  }
  accumulated[pixel] += float4(all, 0.0);
}

// ---------------------------------------------------------------------------
// Filter: how much of the light after 0 to 5 passes?

static const int kLevels = 6;
static const int kFacts = 14;
static const int kFilterWidth = 16;
static const int kFilter1 = kCacheEnd;
static const int kFilter2 = kFilter1 + (kFacts + 1) * kFilterWidth;
static const int kFilter3 = kFilter2 + (kFilterWidth + 1) * kFilterWidth;

struct Known {  // about a pixel
  float4 light[kLevels];  // w: variance
  Array<float, kFacts> facts;
};

Known knownAbout(int2 pixel) {
  Known k;
  int at = (pixel.y * pass.size.x + pixel.x) * kLevels;
  for (int i = 0; i < kLevels; i++) {
    uint2 v = levels[at + i];
    k.light[i] = float4(f16tof32(v.x & 0xffff), f16tof32(v.x >> 16),
                        f16tof32(v.y & 0xffff), f16tof32(v.y >> 16));
  }
  float first = k.light[0].w + 1e-6;
  float brightness = luminance(k.light[kLevels - 1].rgb) + 0.01;
  k.facts[0] = 0.5 * log(sqrt(first) / brightness + 1e-3);
  for (int i = 0; i + 1 < kLevels; i++) {
    // Does a wider average change more than the noise explains?
    float change = luminance(k.light[i + 1].rgb) - luminance(k.light[i].rgb);
    k.facts[1 + i] = clamp(change / sqrt(k.light[i].w + 1e-6), -4.0, 4.0) * 0.5;
    k.facts[6 + i] = 0.25 * log((k.light[i + 1].w + 1e-7) / first);
  }
  k.facts[11] = 0.3 * log(max(moments[pixel].z, 1.0));
  k.facts[12] = 0.3 * log(asfloat(guide[pixel].w));
  k.facts[13] = float(pass.moving);
  return k;
}

[Differentiable]
Array<float, kLevels> sharesOf(no_diff Array<float, kFacts> facts) {
  let a = relu(layer<kFacts, kFilterWidth>(kFilter1, facts));
  let b = relu(layer<kFilterWidth, kFilterWidth>(kFilter2, a));
  let c = layer<kFilterWidth, kLevels>(kFilter3, b);
  float largest = c[0];
  [ForceUnroll]
  for (int i = 1; i < kLevels; i++) largest = max(largest, c[i]);
  Array<float, kLevels> shares;
  float sum = 0.0;
  [ForceUnroll]
  for (int i = 0; i < kLevels; i++) {
    shares[i] = exp(c[i] - largest);
    sum += shares[i];
  }
  [ForceUnroll]
  for (int i = 0; i < kLevels; i++) shares[i] = shares[i] / sum;
  return shares;
}

[Differentiable]
float3 mixed(no_diff Known k) {
  let shares = sharesOf(k.facts);
  float3 sum = float3(0.0);
  [ForceUnroll]
  for (int i = 0; i < kLevels; i++) {
    no_diff float3 light = k.light[i].rgb;
    sum += shares[i] * light;
  }
  return sum;
}

// `found` is another path through the same pixel. It is as noisy as a picture
// gets, but not wrong on average, and it knows nothing of the noise in the
// light that is mixed here.
[Differentiable]
float filterError(no_diff Known k, no_diff float3 found, no_diff float3 scale) {
  float3 d = (mixed(k) - found) * scale;
  return dot(d, d);
}

float3 scaleOf(Known k, int2 pixel, bool used) {
  // About what the eye sees: differences of dark colors count more.
  float3 color = surfaceColor[pixel].rgb;
  float3 shown = color * k.light[kLevels - 1].rgb + directLight[pixel].rgb;
  return used ? color / (luminance(shown) + 0.1) : float3(0.0);
}

int2 pixelOf(Lesson lesson) {
  int i = max(int(lesson.place.used) - 1, 0);
  return int2(i % pass.size.x, i / pass.size.x);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void learnFilter_comp(uint3 id: SV_DispatchThreadID, uint index: SV_GroupIndex) {
  thread = int(index);
  Lesson lesson = lessons[pass.first + int(id.x)];
  int2 pixel = pixelOf(lesson);
  Known k = knownAbout(pixel);
  float3 scale = scaleOf(k, pixel, lesson.place.used != 0);
  bwd_diff(filterError)(k, lesson.light.rgb, scale, 1.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void choose_comp(uint3 id: SV_DispatchThreadID) {
  int2 pixel = int2(id.xy);
  if (any(pixel >= pass.size) || guide[pixel].z == 0) return;
  Known k = knownAbout(pixel);
  let shares = sharesOf(k.facts);
  float3 sum = float3(0.0);
  float average = 0.0;
  for (int i = 0; i < kLevels; i++) {
    sum += shares[i] * k.light[i].rgb;
    average += shares[i] * float(i) / float(kLevels - 1);
  }
  workB[pixel] = float4(sum, 1.0);
  moments[pixel].w = average;  // to look at
}

// ---------------------------------------------------------------------------
// Check of the derivatives: the same errors with one number a bit larger, and a
// bit smaller. A group is 64 lessons for one number. Each thread subtracts its
// own two errors: in the sum of all of them the difference would be lost. The
// same with large squares, so this uses a a - b b = (a - b) (a + b).

float differenceOfErrors(float3 more, float3 less, float3 found, float3 scale) {
  return dot((more - less) * scale, (more + less - 2.0 * found) * scale);
}

int groupsForNumber() { return pass.lessons / 64; }
void changeNumber(int group, float by) {
  changedParameter = checked[group / groupsForNumber()];
  change = by;
}
int checkedLesson(int group, uint index) {
  return pass.first + group % groupsForNumber() * 64 + int(index);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void checkCache_comp(uint3 group: SV_GroupID, uint index: SV_GroupIndex) {
  int g = int(group.x);
  Lesson lesson = lessons[checkedLesson(g, index)];
  float3 expected = cacheAt(lesson.place);
  changeNumber(g, pass.epsilon);
  float3 more = cacheAt(lesson.place);
  changeNumber(g, -pass.epsilon);
  float3 less = cacheAt(lesson.place);
  float3 scale = float(lesson.place.used) / (expected + 0.02);
  InterlockedAdd(errors[g / groupsForNumber()],
                 differenceOfErrors(more, less, lesson.light.rgb, scale));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void checkFilter_comp(uint3 group: SV_GroupID, uint index: SV_GroupIndex) {
  int g = int(group.x);
  Lesson lesson = lessons[checkedLesson(g, index)];
  int2 pixel = pixelOf(lesson);
  Known k = knownAbout(pixel);
  float3 scale = scaleOf(k, pixel, lesson.place.used != 0);
  changeNumber(g, pass.epsilon);
  float3 more = mixed(k);
  changeNumber(g, -pass.epsilon);
  float3 less = mixed(k);
  InterlockedAdd(errors[g / groupsForNumber()],
                 differenceOfErrors(more, less, lesson.light.rgb, scale));
}
