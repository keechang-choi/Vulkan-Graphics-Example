// Four ways to keep one picture, and how to learn each of them.
//
// Every model is a function color(position) with numbers in it that can be
// changed. The compiler writes the derivative of the loss, bwd_diff(loss), and
// that is all that training needs.

[[vk::binding(0)]] StructuredBuffer<float4> target;
[[vk::binding(1)]] RWStructuredBuffer<float> parameters;
[[vk::binding(2)]] RWStructuredBuffer<float> gradients;
[[vk::binding(3)]] RWStructuredBuffer<float2> moments;  // of Adam
[[vk::binding(4)]] StructuredBuffer<float> rates;       // for each parameter
[[vk::binding(5)]] RWStructuredBuffer<float4> result;
[[vk::binding(6)]] RWStructuredBuffer<float> errors;  // for each 8 x 8 pixels
[[vk::binding(7)]] RWStructuredBuffer<float> numeric;

struct Pass {
  int size;   // of the picture
  int count;  // of parameters
  int step;   // starts with 1
  int batch;  // pixels for each step
  float rate;
  int bands;    // of the encoding that are used
  float shrink; // draws Gaussians smaller
  float epsilon;
};
[[vk::push_constant]] Pass pass;

// ---------------------------------------------------------------------------
// Parameters. For the compiler, reading a buffer has no derivative: these
// functions tell it that the derivative goes to another buffer.

// Only for the check: thread i changes parameter i a little.
static int changedParameter = -1;
static float change = 0.0;

float read(int i) {
  return parameters[i] + (i == changedParameter ? change : 0.0);
}

// All threads of a subgroup are at the same parameters, so one adds for all.
// Every such sum makes the threads wait, however few pixels there are. That is
// why four are done at once.
[BackwardDerivative(load4Backward)]
float4 load4(int i) {
  return float4(read(i), read(i + 1), read(i + 2), read(i + 3));
}
void load4Backward(int i, float4 d) {
  float4 sum = WaveActiveSum(d);
  if (!WaveIsFirstLane()) return;
  for (int k = 0; k < 4; k++) InterlockedAdd(gradients[i + k], sum[k]);
}

// For parameters that depend on the pixel
[BackwardDerivative(loadSparseBackward)]
float loadSparse(int i) { return read(i); }
void loadSparseBackward(int i, float d) {
  if (d != 0.0) InterlockedAdd(gradients[i], d);
}

// ---------------------------------------------------------------------------
// Network

static const int kThreads = 64;  // in the group of every training shader
static const int kLargest = 64;  // numbers that go into or out of a layer
static int thread = 0;           // in the group
groupshared float groupX[kThreads * kLargest];
groupshared float groupDy[kThreads * kLargest];

// y = W x + b, each row of W followed by its b. A derivative by hand, as
// PyTorch has one for matrix products: the generated one would keep more than
// it needs.
[BackwardDerivative(layerBackward)]
Array<float, M> layer<let N : int, let M : int>(int at, Array<float, N> x) {
  Array<float, M> y;
  for (int row = 0; row < M; row++) {
    float sum = read(at + row * (N + 1) + N);
    for (int i = 0; i < N; i++) sum += read(at + row * (N + 1) + i) * x[i];
    y[row] = sum;
  }
  return y;
}
void layerBackward<let N : int, let M : int>(
    int at, inout DifferentialPair<Array<float, N>> x, Array<float, M> dy) {
  Array<float, N> dx;
  for (int i = 0; i < N; i++) dx[i] = 0.0;
  for (int row = 0; row < M; row++)
    for (int i = 0; i < N; i++)
      dx[i] += dy[row] * read(at + row * (N + 1) + i);  // W^T dy

  // dy x^T, summed over the pixels of the group. Each thread shows its own
  // numbers to the others and then does a part of the matrix. That is several
  // times faster than a sum over the threads for one parameter after the other.
  GroupMemoryBarrierWithGroupSync();
  for (int i = 0; i < N; i++) groupX[thread * kLargest + i] = x.p[i];
  for (int i = 0; i < M; i++) groupDy[thread * kLargest + i] = dy[i];
  GroupMemoryBarrierWithGroupSync();
  for (int k = thread; k < M * (N + 1); k += kThreads) {
    int row = k / (N + 1), i = k % (N + 1);
    float sum = 0.0;
    for (int t = 0; t < kThreads; t++)
      sum += groupDy[t * kLargest + row] *
             (i < N ? groupX[t * kLargest + i] : 1.0);
    InterlockedAdd(gradients[at + k], sum);
  }
  x = diffPair(x.p, dx);
}

// The same without a derivative by hand, only to check the other one: a network
// of these is five times as large and takes ten seconds to compile.
[Differentiable]
Array<float, M> generatedLayer<let N : int, let M : int>(int at,
                                                         Array<float, N> x) {
  Array<float, M> y;
  [MaxIters(M)]
  for (int row = 0; row < M; row++) {
    float sum = loadSparse(at + row * (N + 1) + N);
    [MaxIters(N)]
    for (int i = 0; i < N; i++) sum += loadSparse(at + row * (N + 1) + i) * x[i];
    y[row] = sum;
  }
  return y;
}

[Differentiable]
Array<float, N> relu<let N : int>(Array<float, N> x) {
  Array<float, N> y;
  [ForceUnroll]
  for (int i = 0; i < N; i++) y[i] = max(x[i], 0.0);
  return y;
}

interface IModel {
  // position: -1 to 1
  [Differentiable]
  static float3 color(no_diff float2 position);
}

// These numbers are also in neural_image.cpp.
static const int kWidth = 64;
static const int kEncodedWidth = 58;
static const int kBands = 8;
static const int kGridWidth = 32;
static const int kFine = 40, kCoarse = 16, kChannels = 4;
static const int kGaussian = 8;  // numbers for each

// 1: the network gets the two coordinates
struct Mlp : IModel {
  [Differentiable]
  static float3 color(no_diff float2 position) {
    Array<float, 2> x = {position.x, position.y};
    let a = relu(layer<2, kWidth>(0, x));
    let b = relu(layer<kWidth, kWidth>(3 * kWidth, a));
    let c = relu(layer<kWidth, kWidth>(3 * kWidth + (kWidth + 1) * kWidth, b));
    let y = layer<kWidth, 3>(3 * kWidth + 2 * (kWidth + 1) * kWidth, c);
    return float3(y[0], y[1], y[2]);
  }
}

// 2: it gets waves of them, each twice as fast as the one before
struct Encoded : IModel {
  static Array<float, 4 * kBands> encode(float2 position) {
    Array<float, 4 * kBands> x;
    for (int k = 0; k < kBands; k++) {
      float2 angle = 3.14159265 * float(1 << k) * position;
      float on = k < pass.bands ? 1.0 : 0.0;
      x[4 * k] = on * sin(angle.x);
      x[4 * k + 1] = on * cos(angle.x);
      x[4 * k + 2] = on * sin(angle.y);
      x[4 * k + 3] = on * cos(angle.y);
    }
    return x;
  }
  [Differentiable]
  static float3 color(no_diff float2 position) {
    static const int W = kEncodedWidth;
    static const int first = (4 * kBands + 1) * W;
    let x = no_diff encode(position);
    let a = relu(layer<4 * kBands, W>(0, x));
    let b = relu(layer<W, W>(first, a));
    let c = relu(layer<W, W>(first + (W + 1) * W, b));
    let y = layer<W, 3>(first + 2 * (W + 1) * W, c);
    return float3(y[0], y[1], y[2]);
  }
}

// 3: learned numbers at the points of two grids, and a small network that
// turns them into colors
struct Grid : IModel {
  [Differentiable]
  static float feature(no_diff float2 position, int at, int size, int channel) {
    no_diff float2 p = (position * 0.5 + 0.5) * float(size - 1);
    no_diff int2 cell = clamp(int2(p), 0, size - 2);
    no_diff float2 f = p - float2(cell);
    int i = at + (cell.y * size + cell.x) * kChannels + channel;
    float low = lerp(loadSparse(i), loadSparse(i + kChannels), f.x);
    float high = lerp(loadSparse(i + size * kChannels),
                      loadSparse(i + (size + 1) * kChannels), f.x);
    return lerp(low, high, f.y);
  }
  [Differentiable]
  static float3 color(no_diff float2 position) {
    static const int W = kGridWidth;
    static const int coarse = kFine * kFine * kChannels;
    static const int network = coarse + kCoarse * kCoarse * kChannels;
    Array<float, 2 * kChannels> x;
    [ForceUnroll]
    for (int c = 0; c < kChannels; c++) {
      x[c] = feature(position, 0, kFine, c);
      x[kChannels + c] = feature(position, coarse, kCoarse, c);
    }
    let a = relu(layer<2 * kChannels, W>(network, x));
    let b = relu(layer<W, W>(network + (2 * kChannels + 1) * W, a));
    let y = layer<W, 3>(network + (2 * kChannels + 1 + W + 1) * W, b);
    return float3(y[0], y[1], y[2]);
  }
}

// 4: a sum of soft ellipses, without any network
struct Gaussians : IModel {
  [Differentiable]
  static float3 one(no_diff float2 position, int i) {
    // position, logarithm of the radii; angle, color
    float4 shape = load4(i * kGaussian), look = load4(i * kGaussian + 4);
    float2 away = position - shape.xy;
    float s = sin(look.x), c = cos(look.x);
    // In the axes of the ellipse, measured in its radii
    float2 q = float2(c * away.x + s * away.y, c * away.y - s * away.x) *
               exp(-shape.zw) * pass.shrink;
    return exp(-0.5 * dot(q, q)) * look.yzw;
  }
  // The derivative of a sum needs nothing of the sum. So each term can be
  // computed again and nothing has to be kept for a thousand of them.
  [BackwardDerivative(allBackward)]
  static float3 all(no_diff float2 position) {
    float3 sum = 0.0;
    for (int i = 0; i < pass.count / kGaussian; i++) sum += one(position, i);
    return sum;
  }
  static void allBackward(no_diff float2 position, float3 d) {
    for (int i = 0; i < pass.count / kGaussian; i++)
      bwd_diff(one)(position, i, d);
  }
  [Differentiable]
  static float3 color(no_diff float2 position) {
    return all(position);
  }
}

// ---------------------------------------------------------------------------
// Training

float2 positionOf(int2 pixel) {
  return (float2(pixel) + 0.5) / float(pass.size) * 2.0 - 1.0;
}

[Differentiable]
float loss<Model : IModel>(no_diff float2 position, no_diff float3 wanted) {
  float3 d = Model.color(position) - wanted;
  return dot(d, d);
}

uint random(inout uint state) {  // PCG
  state = state * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28) + 4)) ^ state) * 277803737u;
  return (word >> 22) ^ word;
}

int2 randomPixel(uint index) {
  uint state = index + uint(pass.step) * uint(pass.batch);
  random(state);
  return int2(random(state) % uint(pass.size), random(state) % uint(pass.size));
}

void train<Model : IModel>(uint index) {
  thread = int(index) % kThreads;
  int2 pixel = randomPixel(index);
  bwd_diff(loss<Model>)(positionOf(pixel),
                        target[pixel.y * pass.size + pixel.x].rgb, 1.0);
}

// Kingma and Ba 2015. Also clears the gradients for the next step.
[shader("compute")]
[numthreads(64, 1, 1)]
void adam_comp(uint3 id: SV_DispatchThreadID) {
  int i = int(id.x);
  if (i >= pass.count) return;
  float g = gradients[i] / float(pass.batch);
  gradients[i] = 0.0;
  float2 m = lerp(float2(g, g * g), moments[i], float2(0.9, 0.999));
  moments[i] = m;
  float2 unbiased = m / (1.0 - pow(float2(0.9, 0.999), float(pass.step)));
  parameters[i] -=
      pass.rate * rates[i] * unbiased.x / (sqrt(unbiased.y) + 1e-8);
}

// ---------------------------------------------------------------------------
// The whole picture

groupshared float groupErrors[64];

void evaluate<Model : IModel>(uint3 id, uint3 group, uint index) {
  int2 pixel = int2(id.xy);
  int i = pixel.y * pass.size + pixel.x;
  float3 color = saturate(Model.color(positionOf(pixel)));
  float3 d = color - target[i].rgb;
  result[i] = float4(color, 1.0);
  groupErrors[index] = dot(d, d);
  GroupMemoryBarrierWithGroupSync();
  if (index != 0) return;
  float sum = 0.0;
  for (int k = 0; k < 64; k++) sum += groupErrors[k];
  errors[group.y * (pass.size / 8) + group.x] = sum;
}

// ---------------------------------------------------------------------------
// Check: (loss(p + e) - loss(p - e)) / 2e for every parameter p

void difference<Model : IModel>(int i) {
  if (i >= pass.count) return;
  changedParameter = i;
  float sum = 0.0;
  for (int k = 0; k < pass.batch; k++) {
    int2 pixel = randomPixel(uint(k));
    float3 wanted = target[pixel.y * pass.size + pixel.x].rgb;
    float2 position = positionOf(pixel);
    change = pass.epsilon;
    float3 high = Model.color(position);
    change = -pass.epsilon;
    float3 low = Model.color(position);
    // a^2 - b^2 = (a - b)(a + b) keeps more digits.
    sum += dot(high - low, high + low - 2.0 * wanted);
  }
  numeric[i] = sum / (2.0 * pass.epsilon);
}

// The derivative of a layer by hand and the generated one, side by side
static const int kSmall = 8, kSmallCount = kSmall * (kSmall + 1);

[shader("compute")]
[numthreads(kThreads, 1, 1)]
void check_layer_comp(uint index: SV_GroupIndex) {
  thread = int(index);
  for (int i = 0; i < kSmallCount; i++) {
    parameters[i] = parameters[kSmallCount + i] = sin(float(3 * i + 1));
    gradients[i] = gradients[kSmallCount + i] = 0.0;
  }
  AllMemoryBarrierWithGroupSync();
  Array<float, kSmall> x, dy;
  for (int i = 0; i < kSmall; i++) {
    x[i] = cos(float(5 * i + thread));
    dy[i] = sin(float(7 * i + 2 * thread));
  }
  var byHand = diffPair(x);
  var generated = diffPair(x);
  bwd_diff(layer<kSmall, kSmall>)(0, byHand, dy);
  bwd_diff(generatedLayer<kSmall, kSmall>)(kSmallCount, generated, dy);
  for (int i = 0; i < kSmall && thread == 0; i++) {
    numeric[i] = byHand.d[i];
    numeric[kSmall + i] = generated.d[i];
  }
}

// ---------------------------------------------------------------------------
// Slang.cmake makes one shader of every function <name>_comp.

[shader("compute")]
[numthreads(64, 1, 1)]
void train1_comp(uint3 id: SV_DispatchThreadID) { train<Mlp>(id.x); }
[shader("compute")]
[numthreads(64, 1, 1)]
void train2_comp(uint3 id: SV_DispatchThreadID) { train<Encoded>(id.x); }
[shader("compute")]
[numthreads(64, 1, 1)]
void train3_comp(uint3 id: SV_DispatchThreadID) { train<Grid>(id.x); }
[shader("compute")]
[numthreads(64, 1, 1)]
void train4_comp(uint3 id: SV_DispatchThreadID) { train<Gaussians>(id.x); }
[shader("compute")]
[numthreads(8, 8, 1)]
void evaluate1_comp(uint3 id: SV_DispatchThreadID, uint3 group: SV_GroupID,
                    uint index: SV_GroupIndex) {
  evaluate<Mlp>(id, group, index);
}
[shader("compute")]
[numthreads(8, 8, 1)]
void evaluate2_comp(uint3 id: SV_DispatchThreadID, uint3 group: SV_GroupID,
                    uint index: SV_GroupIndex) {
  evaluate<Encoded>(id, group, index);
}
[shader("compute")]
[numthreads(8, 8, 1)]
void evaluate3_comp(uint3 id: SV_DispatchThreadID, uint3 group: SV_GroupID,
                    uint index: SV_GroupIndex) {
  evaluate<Grid>(id, group, index);
}
[shader("compute")]
[numthreads(8, 8, 1)]
void evaluate4_comp(uint3 id: SV_DispatchThreadID, uint3 group: SV_GroupID,
                    uint index: SV_GroupIndex) {
  evaluate<Gaussians>(id, group, index);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void check1_comp(uint3 id: SV_DispatchThreadID) { difference<Mlp>(int(id.x)); }
[shader("compute")]
[numthreads(64, 1, 1)]
void check2_comp(uint3 id: SV_DispatchThreadID) {
  difference<Encoded>(int(id.x));
}
[shader("compute")]
[numthreads(64, 1, 1)]
void check3_comp(uint3 id: SV_DispatchThreadID) { difference<Grid>(int(id.x)); }
[shader("compute")]
[numthreads(64, 1, 1)]
void check4_comp(uint3 id: SV_DispatchThreadID) {
  difference<Gaussians>(int(id.x));
}
