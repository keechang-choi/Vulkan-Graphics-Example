#version 450
#extension GL_GOOGLE_include_directive : require
#include "frame.glsl"

layout(location = 0) out vec3 outWorld;
layout(location = 1) out vec3 outNormal;
layout(location = 2) out vec2 outUv;
layout(location = 3) out float outAlpha;
layout(location = 4) flat out uint outObject;
layout(location = 5) out vec4 outNow;
layout(location = 6) out vec4 outBefore;
layout(location = 7) flat out uint outTriangle;

void main() {
  Object object = objects[gl_InstanceIndex];
  Vertex v = vertices[gl_VertexIndex];
  vec4 world = object.model * vec4(v.positionU.xyz, 1.0);
  vec4 before = object.previousModel * vec4(v.positionU.xyz, 1.0);
  outNormal = mat3(object.model) * v.normalV.xyz;
  outUv = vec2(v.positionU.w, v.normalV.w);
  outAlpha = 1.0;
  if (object.pattern == kHair) {
    // A ribbon that faces the camera
    vec3 toCamera = cameraPosition() - world.xyz;
    float radius = object.material.z * (1.0 - 0.8 * v.normalV.w);
    if ((pass.flags & kCoverage) != 0) {
      // Never thinner than a pixel, but transparent by the same amount
      float pixel = dot(-toCamera, frame.inverseView[2].xyz) * 2.0 * frame.lens.y / pass.height;
      outAlpha = min(2.0 * radius / pixel, 1.0);
      radius = max(radius, 0.5 * pixel);
    }
    vec3 across = normalize(cross(outNormal, toCamera)) * v.positionU.w * radius;
    world.xyz += across;
    before.xyz += across;
  }
  outWorld = world.xyz;
  outObject = gl_InstanceIndex;
  outTriangle = gl_VertexIndex;  // of the first corner: another one for each
  outNow = frame.viewProjection * world;
  outBefore = frame.previousViewProjection * before;
  gl_Position = outNow;
  gl_Position.xy += pass.jitter * outNow.w;
}
