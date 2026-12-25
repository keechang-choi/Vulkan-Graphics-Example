#version 450
#extension GL_GOOGLE_include_directive : require
#include "frame.glsl"

layout(location = 0) out vec3 outWorld;
layout(location = 1) out vec3 outNormal;
layout(location = 2) out vec2 outUv;
layout(location = 3) out float outAlpha;
layout(location = 4) flat out uint outObject;
invariant gl_Position;  // Depth peeling compares the depth of several passes.

void main() {
  Object object = objects[gl_InstanceIndex];
  Vertex v = vertices[gl_VertexIndex];
  vec4 world = object.model * vec4(v.positionU.xyz, 1.0);
  outNormal = mat3(object.model) * v.normalV.xyz;
  outUv = vec2(v.positionU.w, v.normalV.w);
  outAlpha = 1.0;
  if (object.pattern == kSmoke) {
    // A quad that always faces the camera
    world = object.model[3] + (frame.inverseView[0] * v.positionU.x +
                               frame.inverseView[1] * v.positionU.y) * object.model[0].x;
    outUv = v.positionU.xy;
  } else if (object.pattern == kHair) {
    // A ribbon. Thinner than a pixel it would flicker: keep one pixel of width,
    // and make it transparent by the same amount instead (see fur).
    vec3 toCamera = cameraPosition() - world.xyz;
    float radius = object.material.z * (1.0 - 0.85 * v.normalV.w);
    float pixel = dot(-toCamera, frame.inverseView[2].xyz) * 2.0 * frame.lens.y / float(frame.size.y);
    outAlpha = min(2.0 * radius / pixel, 1.0);
    world.xyz += normalize(cross(outNormal, toCamera)) * v.positionU.w * max(radius, 0.5 * pixel);
  }
  outWorld = world.xyz;
  outObject = gl_InstanceIndex;
  gl_Position = frame.viewProjection * world;
}
