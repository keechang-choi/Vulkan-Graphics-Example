#version 450
#extension GL_GOOGLE_include_directive : require
#include "splat.glsl"
layout(std430, set = 0, binding = 1) readonly buffer Splats { Splat splats[]; };
layout(std430, set = 0, binding = 2) readonly buffer Order { uint order[]; };
layout(location = 0) out vec2 outPosition;  // in standard deviations
layout(location = 1) flat out vec4 outColor;
layout(location = 2) flat out uint outIndex;

void main() {
  uint index = order[gl_InstanceIndex];
  Splat splat = splats[index];
  // Two triangles
  const vec2 corners[CORNER_COUNT] = vec2[](
      vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0),
      vec2(-1.0, 1.0), vec2(1.0, -1.0), vec2(1.0, 1.0));
  vec2 corner = corners[gl_VertexIndex];
  outPosition = corner * EXTENT;
  outColor = splat.color;
  outIndex = index;
  vec2 at = splat.center.xy + splat.axes.xy * outPosition.x + splat.axes.zw * outPosition.y;
  // Not visible: outside of the picture
  gl_Position = splat.center.w == 0.0 ? vec4(2.0, 2.0, 2.0, 1.0)
                                      : vec4(at, splat.center.z, 1.0);
}
