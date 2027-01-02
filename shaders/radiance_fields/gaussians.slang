// 3: the scene as 3D Gaussians (Kerbl et al. 2023), learned from photos. No
// network: position, size, rotation, opacity and color are the numbers that are
// learned.
//
// Hardware blends, but does not tell what the derivative needs. So compute
// shaders draw here, in tiles of 16 x 16 pixels, each with a sorted list.

struct Camera {
  float4 rows[3];  // camera to world, w: position
  float4 lens;     // tan of half the angle of view, x and y
};
// What is left of a Gaussian on the screen, in pixels
struct Splat : IDifferentiable {
  float3 shape;  // see distance2()
  float opacity;
  float3 color;
  float depth;
  float2 center;
  float2 unused;  // 48 bytes
};
[[vk::binding(0)]] StructuredBuffer<uint> photos;  // 3 sizes, one after another
[[vk::binding(1)]] StructuredBuffer<Camera> cameras;
[[vk::binding(2)]] RWStructuredBuffer<float> parameters;
// Derivatives of the loss for the numbers of a splat, kScreen for each
[[vk::binding(3)]] RWStructuredBuffer<float> gradients;
[[vk::binding(4)]] RWStructuredBuffer<float2> moments;  // of Adam
[[vk::binding(5)]] RWStructuredBuffer<Splat> splats;
[[vk::binding(6)]] RWStructuredBuffer<uint> keys;    // tile, then depth
[[vk::binding(7)]] RWStructuredBuffer<uint> values;  // Gaussian
[[vk::binding(8)]] RWStructuredBuffer<uint> sortedKeys;
[[vk::binding(9)]] RWStructuredBuffer<uint> sortedValues;
[[vk::binding(10)]] RWStructuredBuffer<uint2> tiles;  // first and last + 1
[[vk::binding(11)]] RWStructuredBuffer<float4> image;
[[vk::binding(12)]] RWStructuredBuffer<float> errors;  // for each tile
[[vk::binding(13)]] RWStructuredBuffer<uint> used;     // pairs, and the most so far
[[vk::binding(14)]] StructuredBuffer<float> order;
// Four for each pixel of the picture of a training step: its color, then the
// derivatives of the loss for the three averages of its window, see Window
[[vk::binding(15)]] RWStructuredBuffer<float4> canvas;

struct Pass {
  int count;  // of Gaussians
  int step;   // starts with 1
  int width, height;
  int camera;
  int photoSize;
  int level;       // 0: photos as they are, 1: half as large, 2: a quarter
  int photoCount;  // all of them
  int pairs;       // as many are sorted
  int depthBits;
  int degree;  // of the spherical harmonics
  int firstError;
  float positionRate;
  float rate;     // of all others, as a part of what is usual
  float noise;    // moves those that are almost invisible
  float opacityCost, scaleCost;
  int absolute;  // errors: of the loss, or squares
  int seed;
  int changed;  // for the check
  float epsilon;
  // Where a Gaussian ends, as the square of a distance in standard deviations,
  // and the light behind which nothing is visible
  float reach2, enough;
  int fixedOrder;  // for the check: the depth is the place in order
  int emptyBlack;  // black pixels of photos show nothing, see targetAt()
  float structure;  // part of the loss that compares windows, not pixels
};
[[vk::push_constant]] Pass pass;

static const int kCoefficients = 9;  // harmonics of degree 0, 1 and 2
// Position 3, logarithm of the size 3, rotation 4, opacity 1, colors
static const int kNumbers = 11 + 3 * kCoefficients;
static const int kScreen = 9;
static const float kNear = 0.2, kFar = 20.0;
static const uint kNothing = (1u << 28) - 1u;

// ---------------------------------------------------------------------------
// From space to the screen. Slang makes the way back out of this.

[Differentiable]
float3 rotate(float4 q, float3 v) {
  float3 t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

[Differentiable]
Splat project(Array<float, kNumbers> g, no_diff Camera camera) {
  no_diff float3 right = float3(camera.rows[0].x, camera.rows[1].x, camera.rows[2].x);
  no_diff float3 down = float3(camera.rows[0].y, camera.rows[1].y, camera.rows[2].y);
  no_diff float3 forward = float3(camera.rows[0].z, camera.rows[1].z, camera.rows[2].z);
  no_diff float3 eye = float3(camera.rows[0].w, camera.rows[1].w, camera.rows[2].w);
  no_diff float2 focal = 0.5 * float2(pass.width, pass.height) / camera.lens.xy;

  float3 away = float3(g[0], g[1], g[2]) - eye;
  float x = dot(right, away), y = dot(down, away), z = dot(forward, away);
  Splat splat;
  splat.depth = z;
  splat.unused = float2(0.0);
  splat.center = float2(x, y) / z * focal + 0.5 * float2(pass.width, pass.height);

  // Covariance in space = M M^T, with M = rotation * size. On the screen it is
  // J M (J M)^T, where J is the derivative of the projection.
  float4 q = float4(g[6], g[7], g[8], g[9]);
  q = q / sqrt(dot(q, q));
  float3 jx = (right - forward * (x / z)) * (focal.x / z);
  float3 jy = (down - forward * (y / z)) * (focal.y / z);
  float3 m0 = rotate(q, float3(1.0, 0.0, 0.0)) * exp(g[3]);
  float3 m1 = rotate(q, float3(0.0, 1.0, 0.0)) * exp(g[4]);
  float3 m2 = rotate(q, float3(0.0, 0.0, 1.0)) * exp(g[5]);
  float3 u = float3(dot(jx, m0), dot(jx, m1), dot(jx, m2));
  float3 v = float3(dot(jy, m0), dot(jy, m1), dot(jy, m2));
  // About a pixel wide at least, or small ones fall between the pixels
  float b = dot(u, v), c = dot(v, v) + 0.3;
  // The determinant a c - b b, with a = dot(u, u) + 0.3. As a difference it has
  // no right digits for a long thin one close to the camera, and can even be
  // negative. This is the same as a sum (identity of Lagrange).
  float3 normal = cross(u, v);
  float area = dot(normal, normal) + 0.3 * (dot(u, u) + dot(v, v)) + 0.09;
  splat.shape = float3(c / area, b / c, 1.0 / c);

  splat.opacity = 1.0 / (1.0 + exp(-g[10]));
  // Real spherical harmonics with the order and signs of 3DGS files
  float3 d = away / sqrt(dot(away, away));
  float basis[kCoefficients];
  basis[0] = 0.28209479;
  basis[1] = -0.48860251 * d.y;
  basis[2] = 0.48860251 * d.z;
  basis[3] = -0.48860251 * d.x;
  basis[4] = 1.0925484 * d.x * d.y;
  basis[5] = -1.0925484 * d.y * d.z;
  basis[6] = 0.31539157 * (2.0 * d.z * d.z - d.x * d.x - d.y * d.y);
  basis[7] = -1.0925484 * d.x * d.z;
  basis[8] = 0.54627422 * (d.x * d.x - d.y * d.y);
  float3 color = float3(0.5);
  [ForceUnroll]
  for (int i = 0; i < kCoefficients; i++)
    if (i < (pass.degree + 1) * (pass.degree + 1))
      color += basis[i] * float3(g[11 + 3 * i], g[12 + 3 * i], g[13 + 3 * i]);
  splat.color = max(color, 0.0);
  return splat;
}

// The distance from the center in standard deviations, squared: d^T C^-1 d, with
// C = (a b, b c). Written as a sum of squares it is never negative, whatever is
// rounded. Otherwise exp(-r2 / 2) is huge and the splat covers everything.
float distance2(float3 shape, float2 d) {
  float x = d.x - shape.y * d.y;
  return shape.x * x * x + shape.z * d.y * d.y;
}

Array<float, kNumbers> numbersOf(int i) {
  Array<float, kNumbers> g;
  for (int k = 0; k < kNumbers; k++) {
    int at = i * kNumbers + k;
    g[k] = parameters[at] + (at == pass.changed ? pass.epsilon : 0.0);
  }
  return g;
}

int2 tileCount() { return (int2(pass.width, pass.height) + 15) / 16; }

[shader("compute")]
[numthreads(64, 1, 1)]
void splat_clear_comp(uint3 id: SV_DispatchThreadID) {
  if (id.x < uint(pass.pairs)) keys[id.x] = kNothing;
  if (id.x < uint(tileCount().x * tileCount().y)) tiles[id.x] = uint2(0, 0);
  if (id.x == 0) used[0] = 0;
}

// Every tile that a Gaussian touches gets an entry.
[shader("compute")]
[numthreads(64, 1, 1)]
void splat_project_comp(uint3 id: SV_DispatchThreadID) {
  int i = int(id.x);
  if (i >= pass.count) return;
  Splat splat = project(numbersOf(i), cameras[pass.camera]);
  splats[i] = splat;
  if (splat.depth < kNear || splat.opacity < 0.004) return;
  float3 shape = splat.shape;
  float2 variance = float2(1.0 / shape.x + shape.y * shape.y / shape.z, 1.0 / shape.z);
  float2 reach = sqrt(pass.reach2 * variance);
  float2 low = splat.center - reach, high = splat.center + reach;
  if (!(all(high > 0.0) && all(low < float2(pass.width, pass.height)))) return;
  int2 first = clamp(int2(floor(low / 16.0)), 0, tileCount() - 1);
  int2 last = clamp(int2(floor(high / 16.0)), 0, tileCount() - 1);
  uint n = uint((last.x - first.x + 1) * (last.y - first.y + 1)), at;
  InterlockedAdd(used[0], n, at);
  if (at + n > uint(pass.pairs)) return;  // see SplatField::beginFrame()
  float steps = float((1 << pass.depthBits) - 1);
  uint depth = uint(saturate((splat.depth - kNear) / (kFar - kNear)) * steps);
  if (pass.fixedOrder == 1) depth = uint(order[i]);
  for (int y = first.y; y <= last.y; y++)
    for (int x = first.x; x <= last.x; x++) {
      keys[at] = uint(y * tileCount().x + x) << pass.depthBits | depth;
      values[at++] = uint(i);
    }
}

// Where the list of each tile starts and ends
[shader("compute")]
[numthreads(64, 1, 1)]
void splat_ranges_comp(uint3 id: SV_DispatchThreadID) {
  uint i = id.x;
  if (i == 0) used[1] = max(used[1], used[0]);
  if (i >= uint(pass.pairs) || sortedKeys[i] == kNothing) return;
  uint tile = sortedKeys[i] >> pass.depthBits;
  if (i == 0 || sortedKeys[i - 1] >> pass.depthBits != tile) tiles[tile].x = i;
  if (i + 1 == uint(pass.pairs) || sortedKeys[i + 1] == kNothing ||
      sortedKeys[i + 1] >> pass.depthBits != tile)
    tiles[tile].y = i + 1;
}

// ---------------------------------------------------------------------------
// Pictures

struct Pixel {
  float3 color;
  float left;  // light that comes from behind everything
};

// How opaque a splat is here. e: exp(-r^2 / 2), 0 if it is too far away
float opacityAt(Splat splat, float2 d, out float e) {
  float r2 = distance2(splat.shape, d);
  e = r2 < pass.reach2 ? exp(-0.5 * r2) : 0.0;
  return min(splat.opacity * e, 0.999);
}

Pixel draw(uint2 range, float2 position) {
  Pixel pixel = {float3(0.0), 1.0};
  for (uint i = range.x; i < range.y && pixel.left > pass.enough; i++) {
    Splat splat = splats[sortedValues[i]];
    float e;
    float a = opacityAt(splat, position - splat.center, e);
    pixel.color += pixel.left * a * splat.color;
    pixel.left *= 1.0 - a;
  }
  return pixel;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void splat_draw_comp(uint3 group: SV_GroupID, uint3 id: SV_DispatchThreadID) {
  if (any(int2(id.xy) >= int2(pass.width, pass.height))) return;
  uint2 range = tiles[group.y * uint(tileCount().x) + group.x];
  image[id.y * uint(pass.width) + id.x] =
      float4(draw(range, float2(id.xy) + 0.5).color, 1.0);
}

uint random(inout uint state) {  // PCG
  state = state * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28) + 4)) ^ state) * 277803737u;
  return (word >> 22) ^ word;
}

float3 photoAt(int2 pixel) {
  int size = pass.photoSize >> pass.level, first = 0;
  for (int i = 0; i < pass.level; i++)
    first += pass.photoCount * (pass.photoSize >> i) * (pass.photoSize >> i);
  uint c = photos[first + (pass.camera * size + pixel.y) * size + pixel.x];
  return float3(float(c & 255u), float((c >> 8) & 255u), float((c >> 16) & 255u)) / 255.0;
}

// Where a photo is black there is nothing, but something black would look the
// same, also right in front of another camera. So whatever lets light through
// there shows another color in every step: only nothing at all is right.
float3 targetAt(int2 pixel, out float3 back) {
  float3 photo = photoAt(pixel);
  back = float3(0.0);
  if (pass.emptyBlack == 0 || any(photo != 0.0)) return photo;
  uint state = uint(pass.step) * 9277u + uint(pass.seed) * 26699u;
  random(state);
  for (int k = 0; k < 3; k++) back[k] = float(random(state) >> 8) / 16777216.0;
  return back;
}

// ---------------------------------------------------------------------------
// Structure. The mean difference of the pixels likes a blurred picture: it is a
// little wrong everywhere and nowhere much. SSIM (Wang et al. 2004) compares the
// mean, the contrast and the pattern of windows of 11 x 11 pixels.

static const int kReach = 5;  // of a window

float weightOf(int2 d) { return exp(-float(dot(d, d)) / 4.5); }  // 1.5 pixels wide

// Averages over a window around a pixel. Everything is measured from the colors
// in the middle of it: the variance is the same then, but as a difference of two
// large numbers it would have no right digits where the picture is smooth.
struct Window : IDifferentiable {
  float3 mean;     // of the picture
  float3 square;   // of its squares
  float3 product;  // of picture times photo
};

struct Middle {
  float3 color, photo;
};

// 1: the same, 0: nothing in common
[Differentiable]
float3 similarity(Window w, no_diff Middle m, no_diff float3 photoMean,
                  no_diff float3 photoSquare) {
  const float c1 = 0.01 * 0.01, c2 = 0.03 * 0.03;
  float3 variance = w.square - w.mean * w.mean;
  float3 shared = w.product - w.mean * photoMean;
  no_diff float3 photoVariance = photoSquare - photoMean * photoMean;
  float3 mean = w.mean + m.color;
  no_diff float3 wanted = photoMean + m.photo;
  return (2.0 * mean * wanted + c1) * (2.0 * shared + c2) /
         ((mean * mean + wanted * wanted + c1) * (variance + photoVariance + c2));
}

[Differentiable]
float unlike(Window w, no_diff Middle m, no_diff float3 photoMean,
             no_diff float3 photoSquare) {
  return dot(1.0 - similarity(w, m, photoMean, photoSquare), float3(1.0));
}

int canvasAt(int2 pixel) { return 4 * (pixel.y * pass.width + pixel.x); }
bool onCanvas(int2 pixel) {
  return all(pixel >= 0) && all(pixel < int2(pass.width, pass.height));
}

Window windowAt(int2 pixel, out Middle m, out float3 photoMean, out float3 photoSquare, out float sum) {
  Window w = {float3(0.0), float3(0.0), float3(0.0)};
  photoMean = photoSquare = float3(0.0);
  sum = 0.0;
  float3 back;
  m.photo = targetAt(pixel, back);
  m.color = canvas[canvasAt(pixel)].rgb;
  for (int y = -kReach; y <= kReach; y++)
    for (int x = -kReach; x <= kReach; x++) {
      int2 q = pixel + int2(x, y);
      if (!onCanvas(q)) continue;
      float weight = weightOf(int2(x, y));
      float3 photo = targetAt(q, back) - m.photo, c = canvas[canvasAt(q)].rgb - m.color;
      w.mean += weight * c;
      w.square += weight * c * c;
      w.product += weight * c * photo;
      photoMean += weight * photo;
      photoSquare += weight * photo * photo;
      sum += weight;
    }
  w.mean /= sum;
  w.square /= sum;
  w.product /= sum;
  photoMean /= sum;
  photoSquare /= sum;
  return w;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void splat_canvas_comp(uint3 group: SV_GroupID, uint3 id: SV_DispatchThreadID) {
  if (!onCanvas(int2(id.xy))) return;
  float3 back, wanted = targetAt(int2(id.xy), back);
  Pixel pixel = draw(tiles[group.y * uint(tileCount().x) + group.x], float2(id.xy) + 0.5);
  canvas[canvasAt(int2(id.xy))] = float4(pixel.color + pixel.left * back, 1.0);
}

// Slang knows how the loss of a window changes with its averages.
[shader("compute")]
[numthreads(16, 16, 1)]
void splat_windows_comp(uint3 id: SV_DispatchThreadID) {
  if (!onCanvas(int2(id.xy))) return;
  float3 photoMean, photoSquare;
  float sum;
  Middle m;
  var w = diffPair(windowAt(int2(id.xy), m, photoMean, photoSquare, sum));
  bwd_diff(unlike)(w, m, photoMean, photoSquare, 1.0);
  int at = canvasAt(int2(id.xy));
  // So that a pixel needs to know nothing of the middle
  float3 toMean = w.d.mean - 2.0 * m.color * w.d.square - m.photo * w.d.product;
  canvas[at + 1] = float4(toMean / sum, 0.0);
  canvas[at + 2] = float4(w.d.square / sum, 0.0);
  canvas[at + 3] = float4(w.d.product / sum, 0.0);
}

// And a pixel is part of 121 windows, which all want something of it.
float3 wantedByWindows(int2 pixel, float3 photo) {
  float3 c = canvas[canvasAt(pixel)].rgb, d = float3(0.0);
  for (int y = -kReach; y <= kReach; y++)
    for (int x = -kReach; x <= kReach; x++) {
      int2 q = pixel + int2(x, y);
      if (!onCanvas(q)) continue;
      int at = canvasAt(q);
      d += weightOf(int2(x, y)) *
           (canvas[at + 1].rgb + 2.0 * c * canvas[at + 2].rgb + photo * canvas[at + 3].rgb);
    }
  return d;
}

groupshared float groupError[256];

// The error of every tile: squares for the PSNR, or the loss for the check
[shader("compute")]
[numthreads(16, 16, 1)]
void splat_measure_comp(uint3 group: SV_GroupID, uint3 id: SV_DispatchThreadID,
                  uint index: SV_GroupIndex) {
  uint tile = group.y * uint(tileCount().x) + group.x;
  groupError[index] = 0.0;
  if (all(int2(id.xy) < int2(pass.width, pass.height))) {
    Pixel pixel = draw(tiles[tile], float2(id.xy) + 0.5);
    if (pass.absolute == 1) {
      float3 back, wanted = targetAt(int2(id.xy), back);
      groupError[index] = dot(abs(pixel.color + pixel.left * back - wanted), float3(1.0));
      if (pass.structure > 0.0) {
        float3 photoMean, photoSquare;
        float sum;
        Middle m;
        Window w = windowAt(int2(id.xy), m, photoMean, photoSquare, sum);
        groupError[index] = lerp(groupError[index], unlike(w, m, photoMean, photoSquare), pass.structure);
      }
    } else {
      float3 d = saturate(pixel.color) - photoAt(int2(id.xy));
      groupError[index] = dot(d, d);
    }
  }
  GroupMemoryBarrierWithGroupSync();
  if (index != 0) return;
  float sum = 0.0;
  for (int i = 0; i < 256; i++) sum += groupError[i];
  errors[pass.firstError + int(tile)] = sum;
}

// ---------------------------------------------------------------------------
// Training

// The loss is the sum of the absolute differences, and a part of the structure
// if wanted. Then the list once more from
// the front: what is needed for the derivative is computed again, because a
// place to keep it for every splat and pixel would need gigabytes.
[shader("compute")]
[numthreads(16, 16, 1)]
void splat_backward_comp(uint3 group: SV_GroupID, uint3 id: SV_DispatchThreadID) {
  uint2 range = tiles[group.y * uint(tileCount().x) + group.x];
  float2 position = float2(id.xy) + 0.5;
  bool inside = all(int2(id.xy) < int2(pass.width, pass.height));
  float3 color = float3(0.0), dColor = float3(0.0);
  if (inside) {
    float3 back, wanted = targetAt(int2(id.xy), back);
    Pixel pixel = draw(range, position);
    color = pixel.color + pixel.left * back;
    dColor = sign(color - wanted);
    if (pass.structure > 0.0)
      dColor = lerp(dColor, wantedByWindows(int2(id.xy), wanted), pass.structure);
  }
  float left = inside ? 1.0 : 0.0;
  float3 behind = color;  // what comes from this splat and those behind it
  for (uint i = range.x; i < range.y; i++) {
    if (WaveActiveAllTrue(left <= pass.enough)) break;
    uint g = sortedValues[i];
    Splat splat = splats[g];
    float2 d = position - splat.center;
    float3 toCenter = float3(0.0), toShape = float3(0.0), toColor = float3(0.0);
    float toOpacity = 0.0, e;
    if (left > pass.enough) {
      float a = opacityAt(splat, d, e);
      if (a > 0.0) {
        behind -= left * a * splat.color;
        // More opacity shows more of this color and less of all behind it.
        float dA = dot(dColor, left * splat.color - behind / (1.0 - a));
        toColor = dColor * left * a;
        toOpacity = dA * e;
        float dR2 = -0.5 * dA * a;
        // By hand, the derivatives of distance2()
        float3 shape = splat.shape;
        float x = d.x - shape.y * d.y, toX = 2.0 * shape.x * x;
        toShape = dR2 * float3(x * x, -toX * d.y, d.y * d.y);
        toCenter.xy = -dR2 * float2(toX, 2.0 * shape.z * d.y - toX * shape.y);
        left *= 1.0 - a;
      }
    }
    // One thread adds for all that run together.
    toCenter = WaveActiveSum(float3(toCenter.xy, toOpacity));
    toShape = WaveActiveSum(toShape);
    toColor = WaveActiveSum(toColor);
    if (WaveIsFirstLane() &&
        (any(toCenter != 0.0) || any(toShape != 0.0) || any(toColor != 0.0))) {
      int at = int(g) * kScreen;
      for (int k = 0; k < 3; k++) {
        InterlockedAdd(gradients[at + k], toCenter[k]);
        InterlockedAdd(gradients[at + 3 + k], toShape[k]);
        InterlockedAdd(gradients[at + 6 + k], toColor[k]);
      }
    }
  }
}

// From the screen back to the numbers of Gaussian i
Array<float, kNumbers> backToSpace(int i) {
  var pair = diffPair(numbersOf(i));
  Splat.Differential d;
  int at = i * kScreen;
  d.center = float2(gradients[at], gradients[at + 1]);
  d.opacity = gradients[at + 2];
  d.shape = float3(gradients[at + 3], gradients[at + 4], gradients[at + 5]);
  d.color = float3(gradients[at + 6], gradients[at + 7], gradients[at + 8]);
  d.depth = 0.0;
  d.unused = float2(0.0);
  for (int k = 0; k < kScreen; k++) gradients[at + k] = 0.0;
  bwd_diff(project)(pair, cameras[pass.camera], d);
  return pair.d;
}

float normal(inout uint state) {  // Box and Muller
  float a = (float(random(state) >> 8) + 1.0) / 16777217.0;
  float b = float(random(state) >> 8) / 16777216.0;
  return sqrt(-2.0 * log(a)) * cos(6.2831853 * b);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void splat_adam_comp(uint3 id: SV_DispatchThreadID) {
  int i = int(id.x);
  if (i >= pass.count) return;
  Array<float, kNumbers> g = numbersOf(i);
  Array<float, kNumbers> d;
  for (int k = 0; k < kNumbers; k++) d[k] = 0.0;
  bool visible = splats[i].depth >= kNear;
  if (visible) d = backToSpace(i);
  // The mean over the picture, as the costs below are means over all Gaussians
  float mean = 1.0 / (3.0 * float(pass.width) * float(pass.height));
  for (int k = 0; k < kNumbers; k++) d[k] = isfinite(d[k]) ? d[k] * mean : 0.0;
  float opacity = 1.0 / (1.0 + exp(-g[10]));
  d[10] += pass.opacityCost / float(pass.count) * opacity * (1.0 - opacity);
  for (int k = 3; k < 6; k++)
    d[k] += pass.scaleCost / (3.0 * float(pass.count)) * exp(g[k]);

  float2 unbias = 1.0 / (1.0 - pow(float2(0.9, 0.999), float(pass.step)));
  int at = i * kNumbers;
  for (int k = 0; k < kNumbers; k++) {
    float2 m = lerp(float2(d[k], d[k] * d[k]), moments[at + k], float2(0.9, 0.999));
    moments[at + k] = m;
    // The rates of the paper
    float rate = k < 3    ? pass.positionRate
                 : k < 6  ? 0.005 * pass.rate
                 : k < 10 ? 0.001 * pass.rate
                 : k < 11 ? 0.05 * pass.rate
                 : k < 14 ? 0.0025 * pass.rate
                          : 0.000125 * pass.rate;
    g[k] -= rate * m.x * unbias.x / (sqrt(m.y * unbias.y) + 1e-15);
  }
  // Those that are almost invisible wander until they find something to do
  // (Kheradmand et al. 2024). The step is as long as they are large.
  uint state = uint(i) * 1973u + uint(pass.step) * 9277u + uint(pass.seed) * 26699u;
  random(state);
  float4 q = normalize(float4(g[6], g[7], g[8], g[9]));
  float3 move = float3(normal(state), normal(state), normal(state));
  float3 variance = exp(2.0 * float3(g[3], g[4], g[5]));
  float4 back = float4(-q.xyz, q.w);
  move = rotate(q, variance * rotate(back, move)) * pass.noise /
         (1.0 + exp(100.0 * (opacity - 0.005)));
  for (int k = 0; k < 3; k++) g[k] += move[k];
  for (int k = 0; k < kNumbers; k++) parameters[at + k] = g[k];
}

// Only for the check: the derivatives, where the moments are otherwise
[shader("compute")]
[numthreads(64, 1, 1)]
void splat_derive_comp(uint3 id: SV_DispatchThreadID) {
  int i = int(id.x);
  if (i >= pass.count) return;
  Array<float, kNumbers> d = backToSpace(i);
  for (int k = 0; k < kNumbers; k++) moments[i * kNumbers + k] = float2(d[k], 0.0);
}
