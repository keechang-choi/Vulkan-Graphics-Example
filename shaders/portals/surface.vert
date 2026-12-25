#version 450
#extension GL_GOOGLE_include_directive : require
#include "world.glsl"

// The rectangle of a surface. A camera that walks through it gets so close that
// the near plane cuts a hole into it. Then it becomes a box that is open
// towards the camera.
layout(push_constant) uniform Draw {
  uint view;
  uint surface;
  float thickness;  // with the sign of the side where the camera is
  uint pad;
  vec4 color;
} draw;

out gl_PerVertex {
  vec4 gl_Position;
  float gl_ClipDistance[2];
};

// Corners of the faces of a cube, the front comes first.
const int kCorners[36] = int[](0, 1, 3, 0, 3, 2,  4, 5, 7, 4, 7, 6,  0, 1, 5, 0, 5, 4,
                               2, 3, 7, 2, 7, 6,  0, 2, 6, 0, 6, 4,  1, 3, 7, 1, 7, 5);

void main() {
  Surface s = frame.surfaces[draw.surface];
  int corner = kCorners[gl_VertexIndex];
  float x = (corner & 1) == 0 ? -1.0 : 1.0;
  float y = (corner & 2) == 0 ? -1.0 : 1.0;
  float z = (corner & 4) == 0 ? 0.0 : 1.0;
  vec4 world = vec4(s.center.xyz + s.right.xyz * s.right.w * x + s.up.xyz * s.up.w * y -
                    s.normal.xyz * draw.thickness * z, 1.0);
  gl_Position = views[draw.view].viewProjection * world;
  gl_ClipDistance[0] = dot(views[draw.view].clip, world);
  gl_ClipDistance[1] = 1.0;
}
