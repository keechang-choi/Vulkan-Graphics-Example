// Shared by all shaders of the path tracer. The structures match
// path_tracer.hpp.

const float PI = 3.14159265358979;

struct Vertex {
  vec4 positionU;  // xyz: position, w: u of the texture coordinates
  vec4 normalV;    // xyz: normal, w: v
};

struct Object {         // one instance in the acceleration structure
  uint firstIndex;
  uint firstVertex;
  uint material;
  int light;            // index in lights[], or -1
};

struct Material {
  vec4 baseColor;       // w: 1 for glass
  vec4 emission;        // light it sends out, w: index of refraction
  float metallic;
  float roughness;
  vec2 pad;
  ivec4 textures;       // base color, metallic + roughness, normal, emission; -1: none
};

struct Light {          // a parallelogram that shines from one side
  vec4 corner;          // w: area
  vec4 edge1;
  vec4 edge2;
  vec4 emission;
  vec4 normal;
};

// What the closest hit shader finds out for the ray generation shader
struct Hit {
  vec3 position;
  float t;              // distance along the ray, below 0: nothing was hit
  vec3 normal;          // for shading: interpolated and from the normal map
  uint object;
  vec3 geometricNormal; // of the triangle, towards the side that was hit
  int light;
  vec3 baseColor;
  float metallic;
  vec3 emission;
  float roughness;
  vec3 barycentrics;
  float refraction;     // index of refraction, 0: not glass
  bool frontFace;
};

layout(std140, set = 0, binding = 2) uniform FrameUbo {
  mat4 inverseView;
  mat4 view;
  mat4 projection;
  vec4 lens;            // tan(fov/2) * aspect, tan(fov/2), aperture, focus distance
  vec4 environment;     // intensity, rotation
  uvec4 frame;          // samples so far, samples per frame, seed, lights
  uvec4 mode;           // integrator, view, light strategy, largest number of bounces
  uvec4 flags;          // importance sampling, Russian roulette, antialiasing, max. brightness
  uvec4 environmentSize;// of the importance table
  uvec4 repair;         // energy of rough metal, clear shadows of glass, longest history, sky not visible
  // Only for real time
  mat4 previousViewProjection;
  vec4 previousCamera;
  vec4 jitter;          // where in the pixel, the same for all pixels; longest history in motion
  uvec4 realtime;       // on, number of the frame, picture to show, 1: there is a frame before
  uvec4 learned;        // cache of light, learned filter, lessons for each of them
} frame;

const uint kCastRays = 0;
const uint kDirectLight = 1;
const uint kWhitted = 2;
const uint kPathTracing = 3;

const uint kBsdfOnly = 0;
const uint kLightOnly = 1;
const uint kBoth = 2;
