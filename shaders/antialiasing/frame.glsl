#include "../common/scene.glsl"

layout(std140, set = 0, binding = 0) uniform FrameUbo {
  mat4 viewProjection;
  mat4 previousViewProjection;
  mat4 inverseView;
  vec4 lens;  // tan(fov/2) * aspect, tan(fov/2), near, far
  vec4 size;  // width, height of the window
} frame;
layout(std430, set = 0, binding = 1) readonly buffer Objects { Object objects[]; };
layout(std430, set = 0, binding = 2) readonly buffer Vertices { Vertex vertices[]; };
layout(set = 0, binding = 3) uniform sampler2D foxTexture;

layout(push_constant) uniform Pass {
  vec2 jitter;   // moves the picture by a part of a pixel
  float height;  // of the picture that is drawn, in pixels
  uint flags;
} pass;
const uint kCoverage = 1;    // thin things and holes as alpha
const uint kPrefilter = 2;   // patterns and glints without details that are too small
const uint kHdr = 4;         // tone mapping comes later
const uint kShowPartial = 8; // red: a triangle that covers only a part of the pixel

vec3 cameraPosition() { return frame.inverseView[3].xyz; }

// From the frame before to this one, as a part of the window
vec2 motion(vec4 now, vec4 before) { return 0.5 * (now.xy / now.w - before.xy / before.w); }
