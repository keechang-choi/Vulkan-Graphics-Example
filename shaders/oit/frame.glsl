#include "../common/scene.glsl"

layout(std140, set = 0, binding = 0) uniform FrameUbo {
  mat4 viewProjection;
  mat4 inverseView;
  vec4 lens;    // tan(fov/2) * aspect, tan(fov/2), near, far
  uvec4 size;   // width, height, room for fragments in the lists, frame
  vec4 bounds;  // distances between which everything transparent is, softness of the smoke, bias
} frame;
layout(std430, set = 0, binding = 1) readonly buffer Objects { Object objects[]; };
layout(std430, set = 0, binding = 2) readonly buffer Vertices { Vertex vertices[]; };
layout(set = 0, binding = 3) uniform sampler2D foxTexture;

vec3 cameraPosition() { return frame.inverseView[3].xyz; }

// Distance along the view direction from a value of the depth buffer
float viewDepth(float depth) {
  float near = frame.lens.z, far = frame.lens.w;
  return near * far / (far - depth * (far - near));
}
