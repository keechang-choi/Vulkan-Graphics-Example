// Shared declarations for the paint_splatter compute passes. The structs mirror
// Particle / ComputeUbo in paint_splatter.hpp (sizes are static_asserted there).

// Must match host kMaxParticles (1 << 18).
const uint kMaxParticles = 262144u;
// Cells per block of the prefix sum. Must match host kScanBlock.
const uint kScanBlock = 1024u;

struct Particle {
  vec4 pos;      // xyz position, w = wetness (<= 0: dried -> removed)
  vec4 vel;      // xyz velocity, w = density ratio (debug)
  vec4 predict;  // solver: xyz x*, w lambda. After surface.comp: render centre
  vec4 color;    // rgb paint colour, a = concentration
  vec4 shapeA;   // render ellipsoid, symmetric matrix xx, xy, xz, yy
  vec2 shapeB;   // yz, zz
  float spent;   // wetness lost since the last canvas stamp
  uint id;       // unique, in emission order: the order neighbours are summed
};

layout(std140, set = 0, binding = 1) uniform Ubo {
  float dt;  // substep dt
  uint count;
  float gravity;
  float h;
  vec4 cmin;
  vec4 cmax;
  ivec4 gridDim;  // w = numCells
  float rho0;
  float epsCFM;
  float scorrK;
  float scorrDq;
  float scorrN;
  float xsphC;
  float kPoly6;
  float kSpiky;
  float scorrDenom;
  float velDamp;
  float velClampFactor;
  float solverRelax;
  uint frame;  // since restart; phases the canvas stamps
  float dryRate;
  float depositStrength;
  float depositHeight;
  float depositRadius;
  float drySettle;
  float cohesionFloor;
  float dpClampFactor;
  float densityScale;
  float coverageK;
  int mixMode;  // 0 additive, 1 subtractive, 2 Kubelka-Munk
  float maxDensity;
  float ksFloor;
  float paintSetRate;
  float confineToCanvas;
  float confineWallHeight;
  float surfaceTension;
  float floorFriction;
  float colorDiffusion;
  float frameDt;  // whole simulated time of this frame (all substeps)
  float mixStrength;  // see mixing.glsl
  int accScale;   // canvas texels per accumulator texel, along one side
  float outlineAt;  // concentration the outline of dry paint is made for
  float relief;     // height of dry paint per unit of the pigment sum, 0 = flat
  float rim;        // extra pigment at the edge of dry paint
}
u;

// Cells are at least h wide in y and z but may be finer in x (see
// computeScaledDims on the host).
vec3 cellWidth() { return (u.cmax.xyz - u.cmin.xyz) / vec3(u.gridDim.xyz); }
ivec3 cellCoord(vec3 x) {
  return clamp(ivec3(floor((x - u.cmin.xyz) / cellWidth())),
               ivec3(0), u.gridDim.xyz - 1);
}
uint cellIndex(ivec3 c) {
  return uint((c.z * u.gridDim.y + c.y) * u.gridDim.x + c.x);
}
// `precise` throughout the solver: it forbids fusing a*b+c. The driver may
// re-optimise a pipeline while the program runs and fuse differently, which
// changes the last bit and, a second later, the whole picture.
float poly6(float r2) {
  if (r2 >= u.h * u.h) return 0.0;
  precise float t = u.h * u.h - r2;
  precise float w = u.kPoly6 * t * t * t;
  return w;
}
// Gradient of the Spiky kernel along rij = pi - pj.
vec3 spikyGrad(vec3 rij, float r) {
  if (r >= u.h || r <= 1e-6) return vec3(0.0);
  precise float t = u.h - r;
  precise vec3 g = -u.kSpiky * t * t * (rij / r);
  return g;
}

// Solid tub (confineToCanvas). To the density sum a wall looks like vacuum, so
// liquid would crowd against it and curl away from it. Instead the wall counts
// as liquid at rest density: a plane at distance d hides the part of the poly6
// kernel beyond it, which has a closed form.
float wallDensity(float d) {  // fraction of rho0
  precise float q = clamp(d / u.h, 0.0, 1.0);
  precise float q2 = q * q;
  precise float s =
      q * (1.0 + q2 * (-4.0 / 3.0 +
                       q2 * (6.0 / 5.0 + q2 * (-4.0 / 7.0 + q2 / 9.0))));
  precise float f = 0.5 - 315.0 / 256.0 * s;
  return max(f, 0.0);
}
float wallGradient(float d) {  // magnitude, towards the wall
  precise float q = clamp(d / u.h, 0.0, 1.0);
  precise float a = 1.0 - q * q;
  precise float g = 315.0 / 256.0 * a * a * a * a / u.h;
  return g;
}
// Corner radius of the tub. Keep in sync with tubCornerRadius() on the host.
float tubCorner() {
  return 0.04 * min(u.cmax.x - u.cmin.x, u.cmax.z - u.cmin.z);
}
bool insideTub(vec2 xz) {
  float rc = tubCorner();
  return distance(xz, clamp(xz, u.cmin.xz + rc, u.cmax.xz - rc)) <= rc + 5e-4;
}
// Canvas tiles, one per workgroup of resolve.comp. deposit.comp marks the ones
// it changes, all others keep their picture.
const int kTileSize = 16;
const uint kTileDirty = 1u;
const uint kTilePainted = 2u;
// Fixed-point sums must round to a whole number. Rounding down every time loses
// a third of a bright colour's tiny K/S, so round up with the probability of the
// remainder: right on average. `r` holds 4 random bytes.
uvec4 ditherRound(vec4 x, uint r) {
  vec4 t = vec4(uvec4(r, r >> 8, r >> 16, r >> 24) & 255u) / 256.0;
  return uvec4(x + t);
}
uint hash(uint x) {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  x ^= x >> 16;
  return x;
}
// A canvas stamp touches many texels, so a particle saves up its paint and
// stamps every kStampPeriod frames, in turns, and when it dries up.
const uint kStampPeriod = 8u;
bool stampsIn(uint frame, uint id, float wetness) {
  return (id + frame) % kStampPeriod == 0u || wetness <= 0.0;
}
// Beyond the edge of the canvas there is no floor: paint pours over the edge.
const float kDropBelow = 1.0;  // removed this far below the canvas
bool offCanvas(vec2 xz) {
  return any(lessThan(xz, u.cmin.xz)) || any(greaterThan(xz, u.cmax.xz));
}
// Paint that spilled over the rim and runs down the outside. The wall has no
// thickness, so it must only feel other spilled paint: otherwise the full tub
// would push it away through the wall.
bool spilled(vec3 x) {
  return u.confineToCanvas > 0.5 && u.cmax.y - x.y < u.confineWallHeight &&
         !insideTub(x.xz);
}
// Distance from the outer face of the tub, n = its outward normal.
float outsideDistance(vec2 xz, out vec2 n) {
  float rc = tubCorner();
  vec2 v = xz - clamp(xz, u.cmin.xz + rc, u.cmax.xz - rc);
  float dl = length(v);
  n = v / max(dl, 1e-6);
  return dl - rc;
}
// What the tub adds at x: `density` in units of rho0, its gradient, and for
// each axis the direction (+-1) of a wall within reach (0 = none). The planes
// overlap at edges and corners, hence the products.
void tubBoundary(vec3 x, out float density, out vec3 grad, out vec3 towards) {
  density = 0.0;
  grad = towards = vec3(0.0);
  if (u.confineToCanvas < 0.5 || !insideTub(x.xz)) return;
  vec3 dist = vec3(min(x.x - u.cmin.x, u.cmax.x - x.x), u.cmax.y - x.y,
                   min(x.z - u.cmin.z, u.cmax.z - x.z));
  if (dist.y >= u.confineWallHeight) dist.xz = vec2(u.h);  // above the rim
  vec3 dir = vec3(x.x > 0.5 * (u.cmin.x + u.cmax.x) ? 1.0 : -1.0, 1.0,
                  x.z > 0.5 * (u.cmin.z + u.cmax.z) ? 1.0 : -1.0);
  towards = mix(vec3(0.0), dir, lessThan(dist, vec3(u.h)));
  precise vec3 open = 1.0 - vec3(wallDensity(dist.x), wallDensity(dist.y),
                                 wallDensity(dist.z));
  precise vec3 g = dir * vec3(wallGradient(dist.x), wallGradient(dist.y),
                              wallGradient(dist.z)) * open.yxx * open.zzy;
  precise float covered = 1.0 - open.x * open.y * open.z;
  density = covered;
  grad = g;
}
// Drop the part of v that points away from a wall in reach.
vec3 keepOnWalls(vec3 v, vec3 towards) {
  return mix(v, vec3(0.0), lessThan(v * towards, vec3(0.0)));
}

// First and last cell of row (y, z) that the sphere of radius h around x can
// touch; `ci` is the cell of x. An untouched row gives an empty range.
ivec2 rowCells(vec3 x, ivec3 ci, int y, int z) {
  vec3 cw = cellWidth();
  vec2 lo = u.cmin.yz + vec2(y, z) * cw.yz;
  vec2 gap = max(max(lo - x.yz, x.yz - lo - cw.yz), 0.0);
  if (y == ci.y) gap.x = 0.0;  // also right for paint outside the grid
  if (z == ci.z) gap.y = 0.0;
  float reach2 = 1.0001 * u.h * u.h - dot(gap, gap);
  if (reach2 <= 0.0) return ivec2(0, -1);
  float reach = sqrt(reach2);
  ivec2 c = ivec2(
      floor((vec2(x.x - reach, x.x + reach) - u.cmin.x) / cw.x));
  c = clamp(c, 0, u.gridDim.x - 1);
  return ivec2((z * u.gridDim.y + y) * u.gridDim.x) + c;
}

// Visit every entry k of the cell-ordered arrays that can lie within h of x.
// Cells next to each other in x are consecutive in the order, so each of the 9
// rows is one contiguous range. Needs `cellStart`.
#define FOR_NEIGHBOURS(pt, ci, k)                                             \
  for (int nz = max((ci).z - 1, 0); nz <= min((ci).z + 1, u.gridDim.z - 1);   \
       nz++)                                                                  \
    for (int ny = max((ci).y - 1, 0); ny <= min((ci).y + 1, u.gridDim.y - 1); \
         ny++)                                                                \
      for (ivec2 row = rowCells(pt, ci, ny, nz), once = ivec2(0);              \
           once.x == 0; once.x = 1)                                           \
        for (uint k = cellStart[row.x], kEnd = cellStart[row.y + 1];          \
             k < kEnd; k++)
