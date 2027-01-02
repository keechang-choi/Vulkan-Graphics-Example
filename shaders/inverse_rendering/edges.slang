// 1: the derivative of a picture when an edge moves. A blob in two dimensions,
// white on black, whose outline is to become that of another one.
//
// A pixel is white or black. When the edge moves a little, almost no pixel
// changes, so its derivative is zero, and automatic differentiation is right to
// say so. What changes is how many pixels are white.

[[vk::binding(0)]] RWStructuredBuffer<float> parameters;  // for each way
[[vk::binding(1)]] RWStructuredBuffer<float> gradients;
[[vk::binding(2)]] RWStructuredBuffer<float2> moments;  // of Adam
[[vk::binding(3)]] RWStructuredBuffer<float> pictures;  // of each way, then the target
[[vk::binding(4)]] RWStructuredBuffer<float> errors;

struct Pass {
  int size;  // of the picture
  int way;   // 0: hard edge, 1: soft edge, 2: hard edge and its motion
  int step;  // starts with 1
  float rate;
  float soft;  // width of the soft edge in pixels
  int samples;  // on the outline
  int changed;  // for the check
  float epsilon;
  int fine;  // rays of a pixel, in x and in y
};
[[vk::push_constant]] Pass pass;

// Center 2, radius 1, then cosine and sine for 2 to 6 waves around the outline
static const int kNumbers = 13;
static const int kWays = 3;
static const float kPi = 3.14159265;

typedef Array<float, kNumbers> Blob;

Blob blobOf(int way) {
  Blob blob;
  for (int k = 0; k < kNumbers; k++) {
    int at = way * kNumbers + k;
    blob[k] = parameters[at] + (at == pass.changed ? pass.epsilon : 0.0);
  }
  return blob;
}
// What is to be found
Blob hidden() {
  Blob blob = {0.12, -0.08, 0.5, 0.06, 0.03, 0.0, 0.13, 0.02, -0.03, 0.03, 0.0, 0.0, 0.02};
  return blob;
}

[Differentiable]
float radius(Blob blob, float angle) {
  float r = blob[2];
  [ForceUnroll]
  for (int k = 0; k < 5; k++)
    r += blob[3 + 2 * k] * cos(float(k + 2) * angle) + blob[4 + 2 * k] * sin(float(k + 2) * angle);
  return r;
}

// How far inside, along the line from the center
[Differentiable]
float inside(Blob blob, no_diff float2 p) {
  float2 d = p - float2(blob[0], blob[1]);
  // The direction changes too when the center moves.
  return radius(blob, atan2(d.y, d.x)) - sqrt(dot(d, d) + 1e-12);
}

[Differentiable]
float hard(float x) { return x > 0.0 ? 1.0 : 0.0; }
[Differentiable]
float soft(float x) {
  // Far from the edge exp() is infinite, and its derivative not a number.
  return 1.0 / (1.0 + exp(clamp(-x * float(pass.size) / (2.0 * pass.soft), -40.0, 40.0)));
}

float2 placeOf(int2 pixel, int k) {
  float2 at = (float2(float(k % pass.fine), float(k / pass.fine)) + 0.5) / float(pass.fine);
  return (float2(pixel) + at) / float(pass.size) * 2.0 - 1.0;
}

[Differentiable]
float sampleOf(Blob blob, no_diff float2 p) {
  float x = inside(blob, p);
  return pass.way == 1 ? soft(x) : hard(x);
}

float pixelOf(Blob blob, int2 pixel) {
  float sum = 0.0;
  int count = pass.fine * pass.fine;
  for (int k = 0; k < count; k++) sum += sampleOf(blob, placeOf(pixel, k));
  return sum / float(count);
}

int firstOf(int way) { return way * pass.size * pass.size; }

[shader("compute")]
[numthreads(8, 8, 1)]
void edge_target_comp(uint3 id: SV_DispatchThreadID) {
  pictures[firstOf(kWays) + int(id.y) * pass.size + int(id.x)] = pixelOf(hidden(), int2(id.xy));
}

// Draws the picture. errors: the square of what is wrong
[shader("compute")]
[numthreads(8, 8, 1)]
void edge_draw_comp(uint3 id: SV_DispatchThreadID) {
  int at = int(id.y) * pass.size + int(id.x);
  float c = pixelOf(blobOf(pass.way), int2(id.xy));
  pictures[firstOf(pass.way) + at] = c;
  float wrong = c - pictures[firstOf(kWays) + at];
  errors[pass.way * pass.size * pass.size + at] = wrong * wrong;
}

void add(Blob d) {
  for (int k = 0; k < kNumbers; k++)
    if (d[k] != 0.0) InterlockedAdd(gradients[pass.way * kNumbers + k], d[k]);
}

// The derivative of the loss for a pixel
float wantedAt(int2 pixel) {
  int at = pixel.y * pass.size + pixel.x;
  return 2.0 * (pictures[firstOf(pass.way) + at] - pictures[firstOf(kWays) + at]) /
         float(pass.size * pass.size);
}

// Ways 0 and 1: straight through the formula. One sample after the other, as
// the derivative of a loop has to remember every round of it.
[shader("compute")]
[numthreads(8, 8, 1)]
void edge_backward_comp(uint3 id: SV_DispatchThreadID) {
  int2 pixel = int2(id.xy);
  int count = pass.fine * pass.fine;
  float wanted = wantedAt(pixel) / float(count);
  Blob now = blobOf(pass.way), sum;
  for (int i = 0; i < kNumbers; i++) sum[i] = 0.0;
  for (int k = 0; k < count; k++) {
    var blob = diffPair(now);
    bwd_diff(sampleOf)(blob, placeOf(pixel, k), wanted);
    for (int i = 0; i < kNumbers; i++) sum[i] += blob.d[i];
  }
  add(sum);
}

[Differentiable]
float2 outline(Blob blob, no_diff float angle) {
  float r = radius(blob, angle);
  return float2(blob[0], blob[1]) + r * (no_diff float2(cos(angle), sin(angle)));
}

// Way 2: the white area grows where the outline moves outwards, by the length
// of the outline times how far it moves. So the missing derivative is an
// integral over the outline (Reynolds' transport theorem, Li et al. 2018 for
// pictures): white minus black, times the motion across the edge.
[shader("compute")]
[numthreads(64, 1, 1)]
void edge_outline_comp(uint3 id: SV_DispatchThreadID) {
  if (int(id.x) >= pass.samples) return;
  float step = 2.0 * kPi / float(pass.samples);
  float angle = (float(id.x) + 0.5) * step;
  Blob now = blobOf(pass.way);
  float2 p = outline(now, angle);
  int2 pixel = int2(floor((p + 1.0) * 0.5 * float(pass.size)));
  if (any(pixel < 0) || any(pixel >= pass.size)) return;
  // To the next place on the outline, turned by 90 degrees: outwards, as long
  // as the piece of the outline that this sample stands for
  float2 along = (outline(now, angle + 0.5 * step) - outline(now, angle - 0.5 * step));
  float2 outwards = float2(along.y, -along.x);
  // Area in pixels instead of in the coordinates -1 to 1
  float pixels = 0.25 * float(pass.size * pass.size);
  var blob = diffPair(now);
  bwd_diff(outline)(blob, angle, outwards * (pixels * wantedAt(pixel)));
  add(blob.d);
}

[shader("compute")]
[numthreads(kNumbers, 1, 1)]
void edge_adam_comp(uint3 id: SV_DispatchThreadID) {
  int at = pass.way * kNumbers + int(id.x);
  float g = gradients[at];
  gradients[at] = 0.0;
  float2 m = lerp(float2(g, g * g), moments[at], float2(0.9, 0.99));
  moments[at] = m;
  float2 unbias = 1.0 / (1.0 - pow(float2(0.9, 0.99), float(pass.step)));
  parameters[at] -= pass.rate * m.x * unbias.x / (sqrt(m.y * unbias.y) + 1e-12);
}
