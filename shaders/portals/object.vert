#version 450
#extension GL_GOOGLE_include_directive : require
#include "world.glsl"

layout(push_constant) uniform Draw { uint view; } draw;
layout(location = 0) out vec3 outWorld;
layout(location = 1) out vec3 outNormal;
layout(location = 2) out vec2 outUv;
layout(location = 3) flat out uint outObject;

out gl_PerVertex {
  vec4 gl_Position;
  float gl_ClipDistance[2];
};

void main() {
  Object object = objects[gl_InstanceIndex];
  Vertex v = vertices[gl_VertexIndex];
  vec4 world = object.model * vec4(v.positionU.xyz, 1.0);
  outWorld = world.xyz;
  outNormal = mat3(object.model) * v.normalV.xyz;
  outUv = vec2(v.positionU.w, v.normalV.w);
  outObject = gl_InstanceIndex;
  gl_Position = views[draw.view].viewProjection * world;
  // The GPU cuts triangles where these get negative.
  gl_ClipDistance[0] = dot(views[draw.view].clip, world);
  gl_ClipDistance[1] = dot(object.clip, world);
}
