#version 450
#extension GL_GOOGLE_include_directive : require
#include "fur.glsl"

layout(std430, set = 0, binding = 1) readonly buffer Vertices { Vertex vertices[]; };
layout(std430, set = 0, binding = 2) readonly buffer Indices { uint indices[]; };
layout(push_constant) uniform Pass { uint shadow; } pass;

layout(location = 0) out vec3 outWorld;
layout(location = 1) out vec3 outNormal;
layout(location = 2) out vec2 outUv;

void main() {
  Vertex v = vertices[indices[gl_VertexIndex]];
  outWorld = v.position.xyz;
  outNormal = v.normal.xyz;
  outUv = v.uv.xy;
  vec4 world = vec4(v.position.xyz, 1.0);
  gl_Position = pass.shadow == 1 ? ubo.lightViewProjection * world
                                 : ubo.projection * ubo.view * world;
}
