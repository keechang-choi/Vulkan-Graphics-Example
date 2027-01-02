// What the examples that learn have in common: numbers with derivatives, and
// layers of networks. To be included after
//   RWStructuredBuffer<float> parameters, gradients;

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
[BackwardDerivative(loadSparse4Backward)]
float4 loadSparse4(int i) {
  return float4(read(i), read(i + 1), read(i + 2), read(i + 3));
}
void loadSparse4Backward(int i, float4 d) {
  if (all(d == 0.0)) return;
  for (int k = 0; k < 4; k++) InterlockedAdd(gradients[i + k], d[k]);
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

[Differentiable]
Array<float, N> relu<let N : int>(Array<float, N> x) {
  Array<float, N> y;
  [ForceUnroll]
  for (int i = 0; i < N; i++) y[i] = max(x[i], 0.0);
  return y;
}

uint random(inout uint state) {  // PCG
  state = state * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28) + 4)) ^ state) * 277803737u;
  return (word >> 22) ^ word;
}
