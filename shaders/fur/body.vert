#version 450
#extension GL_GOOGLE_include_directive : require
#include "fur.glsl"

layout(std430, set = 0, binding = 1) readonly buffer Vertices { Vertex vertices[]; };
layout(std430, set = 0, binding = 2) readonly buffer Indices { uint indices[]; };
layout(std430, set = 0, binding = 17) readonly buffer VertexColors { vec4 vertexColors[]; };
layout(push_constant) uniform Pass { uint shadow; } pass;

layout(location = 0) out vec3 outWorld;
layout(location = 1) out vec3 outNormal;
layout(location = 2) out vec2 outUv;
layout(location = 3) flat out uint outMaterial;
layout(location = 4) out vec3 outVertexColor;

void main() {
  Vertex v = vertices[indices[gl_VertexIndex]];
  outWorld = v.position.xyz;
  outNormal = v.normal.xyz;
  outUv = v.uv.xy;
  outMaterial = uint(v.uv.z + 0.5);
  outVertexColor = vertexColors[indices[gl_VertexIndex]].rgb;
  vec4 world = vec4(v.position.xyz, 1.0);
  gl_Position = pass.shadow == 1 ? ubo.lightViewProjection * world
                                 : ubo.projection * ubo.view * world;
}
