#version 450
#extension GL_GOOGLE_include_directive : require
#include "mixing.glsl"
// Ellipsoid splat (see surface.comp). Locally the perspective rays through the
// particle are parallel, so in the sheared coordinates (u, v, z), with (u, v)
// the offset in the plane through the centre and z along the ray, the ellipsoid
// is still an ellipsoid and its front surface has a closed form.
layout(location = 2) in vec4 inCenter;  // w = wetness, 1 = fresh
layout(location = 3) in vec4 inColor;
layout(location = 4) in vec4 inShapeA;
layout(location = 5) in vec4 inShapeB;

layout(set = 0, binding = 0) uniform GlobalUbo {
  mat4 projection;
  mat4 view;
  mat4 inverseView;
  vec4 canvasInfo;
  vec4 renderParams;  // x = size scale, y = target height px, z = max point px
  vec4 mixParams;     // x = mix mode, y = K/S floor, z = hiding, w = strength
} ubo;

layout(location = 0) flat out vec4 vMix;  // colour in mixing units, w = wetness
layout(location = 1) flat out float vEyeZ;  // eye-space z of the centre
layout(location = 2) flat out vec3 vInvS;   // outline: xx, xy, yy (sprite units)
layout(location = 3) flat out vec3 vDepth;  // xy = depth slope, z = half depth^2
layout(location = 4) flat out float vConcentration;  // pigment in the liquid

void main() {
  vec4 eye = ubo.view * vec4(inCenter.xyz, 1.0);
  gl_Position = ubo.projection * eye;
  gl_PointSize = 1.0;
  vMix = vec4(toMix(inColor.rgb, int(ubo.mixParams.x), ubo.mixParams.y,
                    ubo.mixParams.w),
              inCenter.w);
  vConcentration = inColor.a;
  vEyeZ = eye.z;
  vInvS = vec3(0.0);
  vDepth = vec3(0.0);
  if (eye.z < 0.1) {  // behind / at the camera, incl. parked slots
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }

  float radius = 0.05 * ubo.renderParams.x;
  mat3 shape = mat3(inShapeA.x, inShapeA.y, inShapeA.z,   //
                    inShapeA.y, inShapeA.w, inShapeB.x,   //
                    inShapeA.z, inShapeB.x, inShapeB.y);
  mat3 shear = mat3(1.0, 0.0, 0.0,  //
                    0.0, 1.0, 0.0,  //
                    -eye.x / eye.z, -eye.y / eye.z, 1.0);
  mat3 b = shear * mat3(ubo.view);
  mat3 m = b * shape * transpose(b) * (radius * radius);

  // Square sprite covering the outline u^T S^-1 u = 1.
  float halfSize = sqrt(max(m[0][0], m[1][1]));
  gl_PointSize = clamp(halfSize * abs(ubo.projection[1][1]) *
                           ubo.renderParams.y / gl_Position.w,
                       1.0, ubo.renderParams.z);
  mat2 invS = inverse(mat2(m[0][0], m[0][1], m[0][1], m[1][1]));
  vec2 mz = vec2(m[0][2], m[1][2]);
  vec2 slope = invS * mz;
  vInvS = vec3(invS[0][0], invS[0][1], invS[1][1]) * halfSize * halfSize;
  vDepth = vec3(slope * halfSize, max(m[2][2] - dot(mz, slope), 0.0));
}
