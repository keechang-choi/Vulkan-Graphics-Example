// Shared by all shaders of the example. The structures match world.hpp and
// portals.hpp. World up is -y.

const float PI = 3.14159265358979;

struct Vertex {
  vec4 positionU;  // xyz: position, w: u of the texture coordinates
  vec4 normalV;    // xyz: normal, w: v
};

struct Object {
  mat4 model;
  vec4 color;      // w: how much it glows
  vec4 clip;       // plane: only the part in front of it exists
  uint firstIndex;
  uint firstVertex;
  uint pattern;
  uint pad;
};
const uint kPlain = 0;
const uint kChecker = 1;
const uint kTextured = 2;

// A mirror, a pane or a portal. All of them do the same thing: they continue
// a ray (or the view of a camera) somewhere else, and `transform` says where.
struct Surface {
  vec4 center;     // w: kind
  vec4 right;      // w: half of the width
  vec4 up;         // w: half of the height
  vec4 normal;     // w: index of the surface where the ray comes out
  vec4 color;      // when it shows nothing, w: can be looked at from behind
  mat4 transform;
  mat4 inverseTransform;
};
const uint kMirror = 0;
const uint kPortal = 1;
const uint kWindow = 2;
const uint kFrosted = 3;

// What a camera sees that looks through some surfaces
struct View {
  mat4 viewProjection;
  mat4 inverseView;
  vec4 clip;       // plane: draw only what is in front of it
  vec4 pane;       // xyz: normal, w > 0: reflection in this pane of glass
  vec4 tint;
};

layout(std140, set = 0, binding = 0) uniform FrameUbo {
  vec4 lens;       // tan(fov/2) * aspect, tan(fov/2), width, height
  uvec4 counts;    // surfaces, objects, largest depth, samples so far
  uvec4 flags;     // shadows, light through surfaces, path tracing, seed
  vec4 frosted;    // roughness, mip level of the blur
  Surface surfaces[8];
} frame;
layout(std430, set = 0, binding = 1) readonly buffer Views { View views[]; };
layout(std430, set = 0, binding = 2) readonly buffer Objects { Object objects[]; };
layout(std430, set = 0, binding = 3) readonly buffer Vertices { Vertex vertices[]; };
layout(std430, set = 0, binding = 4) readonly buffer Indices { uint indices[]; };
layout(set = 0, binding = 5) uniform sampler2D modelTexture;

// ---- Two places, far away from each other in the same world ----------------

int placeOf(vec3 p) { return p.x > 30.0 ? 1 : 0; }

vec3 sunDirection(int place) {
  return place == 0 ? normalize(vec3(-0.55, -0.8, -0.5)) : normalize(vec3(0.6, -0.42, 0.55));
}
vec3 sunColor(int place) { return place == 0 ? vec3(2.1, 2.0, 1.8) : vec3(2.6, 1.35, 0.6); }

vec3 skyColor(int place, vec3 d) {
  float height = -d.y;
  vec3 horizon = place == 0 ? vec3(0.72, 0.82, 0.92) : vec3(1.0, 0.55, 0.32);
  vec3 zenith = place == 0 ? vec3(0.16, 0.34, 0.72) : vec3(0.14, 0.10, 0.30);
  vec3 ground = place == 0 ? vec3(0.42, 0.45, 0.48) : vec3(0.35, 0.22, 0.17);
  vec3 sky = height > 0.0 ? mix(horizon, zenith, pow(height, 0.55))
                          : mix(horizon, ground, min(-height * 12.0, 1.0));
  float sun = max(dot(d, sunDirection(place)), 0.0);
  return sky + sunColor(place) * (0.12 * pow(sun, 24.0) + 6.0 * smoothstep(0.9994, 0.9997, sun));
}

// Light from the whole sky and the ground, as if nothing was in the way
vec3 ambientLight(int place, vec3 n) {
  vec3 above = place == 0 ? vec3(0.42, 0.52, 0.68) : vec3(0.50, 0.34, 0.36);
  vec3 below = place == 0 ? vec3(0.24, 0.23, 0.21) : vec3(0.26, 0.17, 0.12);
  return mix(below, above, 0.5 - 0.5 * n.y);
}

vec3 surfaceColor(Object object, vec3 p, vec2 uv) {
  vec3 color = object.color.rgb;
  if (object.pattern == kChecker) {
    ivec2 tile = ivec2(floor(p.xz + 0.01));
    color *= ((tile.x + tile.y) & 1) == 0 ? 1.0 : 0.62;
  } else if (object.pattern == kTextured) {
    color *= pow(textureLod(modelTexture, uv, 0.0).rgb, vec3(2.2));
  }
  return color;
}

// Part of the light that a pane reflects: at both of its sides, many times
float paneReflection(float cosine) {
  float f = 0.04 + 0.96 * pow(1.0 - clamp(cosine, 0.0, 1.0), 5.0);
  return 2.0 * f / (1.0 + f);
}
