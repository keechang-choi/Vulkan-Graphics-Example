#version 450
#extension GL_GOOGLE_include_directive : require
#include "scene.glsl"

struct LineVertex { vec4 position; vec4 color; };
layout(std430, set = 0, binding = 11) readonly buffer Paths { LineVertex lineVertices[]; };
layout(location = 0) out vec4 outColor;

void main() {
  LineVertex v = lineVertices[gl_VertexIndex];
  outColor = v.color;
  gl_Position = frame.projection * frame.view * vec4(v.position.xyz, 1.0);
}
