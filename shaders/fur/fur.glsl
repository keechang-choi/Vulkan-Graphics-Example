// Shared by all shaders of the fur example. The structures match fur.hpp.

const int kPoints = 16;     // of a strand, the first one is the root
const uint kGuides = 2048;  // the first strands are the middle of the clumps

struct Vertex {       // of the animated mesh
  vec4 position;      // w: fur length factor
  vec4 normal;
  vec4 flow;          // where the fur lies, tangential to the surface
  vec4 restPosition;  // of the resting pose, moves with the skin
  vec4 uv;
};

struct Root {         // where a strand grows
  uint triangle;
  float u, v;         // place on the triangle
  float random;       // 0..1
  vec2 comb;          // lean along the tangent and bitangent, set with the brush
  float cut;          // remaining part of the length, 1: uncut
  uint clump;         // the guide strand of this one
};

struct Dye {          // color and material of the model below a strand
  vec4 color;         // w: 0 if there is a hole
  vec4 surface;       // metallic, roughness
  vec4 glow;
};

struct Life {
  float growth;       // grown part of the length, below 0: waits
  float falling;      // seconds since it fell out, 0: still has its root
  float landed;       // seconds on the ground
  float pad;
};

struct Brush {        // where the mouse touches the fur, written by pick.comp
  vec4 center;        // w: 1 if it does
  vec4 motion;        // since the last frame
  float distance;     // along the ray of the mouse
  uint nearest;       // the same as bits, for atomicMin
  float pad0, pad1;
};

layout(std140, set = 0, binding = 0) uniform FurUbo {
  mat4 projection;
  mat4 view;
  mat4 lightViewProjection;
  vec4 cameraPosition;  // w: time in s
  vec4 lightDirection;  // towards the light, w: intensity
  vec4 rootColor;       // w: amount of the texture of the model
  vec4 tipColor;        // w: random difference between strands
  vec4 strand;          // length, radius, taper, random length
  vec4 style;           // curl radius, curl turns, frizz, clumping
  vec4 physics;         // gravity, stiffness, damping, inertia
  vec4 wind;            // xyz: acceleration, w: gusts
  vec4 brush;           // radius, strength, mode, trimmed length
  vec4 shading;         // light model, shadow, roughness, fade thin strands
  vec4 shell;           // layers, cells per unit, thickness, shell shading
  vec4 mouseOrigin;     // ray through the mouse, w: 1 if a button is pressed
  vec4 mouseDirection;  // w: 1 if it was pressed right now
  vec4 step;            // time step, reset, viewport height, simulate
  uvec4 counts;         // strands, triangles, vertices, substeps
  vec4 lay;             // how flat the fur lies, pattern, its size, 1: bare skin has a texture
  vec4 material;        // metallic, transmission, index of refraction, glow
  vec4 surface;         // thin film, sky, show the sky, 1: use shadeMaterial(), 2: of the model
  vec4 plant;           // part of the strands with a head, its length, thickness, light through leaves
  vec4 plantColor;      // of the heads, w: 1: many colors
  vec4 plantMore;       // patches of other colors, difference between materials
  vec4 life;            // seconds to grow (0: off), fall out per second, grow again, start
  vec4 place;           // of the walking fox, w: 1 if it walks
  vec4 curls;           // 1: waves instead of a helix, differences, 1: the same in a clump, 1: zigzag
  vec4 noise;           // bends neighbors alike, size of its bumps, patches of short fur, undercoat
  vec4 detail;          // pieces that are drawn between two points of a strand
} ubo;

// Strands of the same material as the model below them
bool isOwn() { return ubo.surface.w > 1.5; }

// The short hairs below the others. The guides are never among them.
bool isUndercoat(uint strand, float random) {
  return strand >= kGuides && fract(random * 61.7) < ubo.noise.w;
}

const float kBrushComb = 1.0;
const float kBrushBlow = 2.0;
const float kBrushTrim = 3.0;
const float kBrushPluck = 4.0;
const float kBrushGrow = 5.0;
const float kLies = 4.0;  // seconds on the ground until it vanishes

// One value in 0..1 from three
float hash13(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.zyx + 31.32);
  return fract((p.x + p.y) * p.z);
}

vec3 hash33(vec3 p) {
  p = fract(p * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yxz + 33.33);
  return fract((p.xxy + p.yxx) * p.zyx);
}

// Smooth random values: hash33 at the corners of a grid, mixed in between
vec3 noise33(vec3 p) {
  vec3 cell = floor(p), f = smoothstep(0.0, 1.0, fract(p));
  vec3 sum = vec3(0.0);
  for (int i = 0; i < 8; i++) {
    vec3 corner = vec3(i & 1, (i >> 1) & 1, i >> 2);
    vec3 w = mix(1.0 - f, f, corner);
    sum += w.x * w.y * w.z * hash33(cell + corner + 71.0);
  }
  return sum;
}
