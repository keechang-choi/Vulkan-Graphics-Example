#version 450
#extension GL_GOOGLE_include_directive : require
layout(location = 0) flat in vec4 vMix;
layout(location = 1) flat in float vEyeZ;
layout(location = 2) flat in vec3 vInvS;
layout(location = 3) flat in vec3 vDepth;
layout(location = 4) flat in float vConcentration;

layout(set = 0, binding = 0) uniform GlobalUbo {
  mat4 projection;
  mat4 view;
  mat4 inverseView;
  vec4 canvasInfo;
  vec4 renderParams;
  vec4 mixParams;  // x = mix mode, y = K/S floor
} ubo;

layout(location = 0) out float outLinearDepth;  // eye-space z, 0 = background
layout(location = 1) out vec4 outColor;  // r = sqrt(concentration), a = wetness

void main() {
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float e = vInvS.x * c.x * c.x + 2.0 * vInvS.y * c.x * c.y +
            vInvS.z * c.y * c.y;
  if (e > 1.0) discard;
  float z = vEyeZ + dot(vDepth.xy, c) - sqrt(vDepth.z * (1.0 - e));
  outLinearDepth = z;
  // The root spends the 8 bits on watery paint. The colour itself comes from
  // fluid_thickness.frag.
  outColor = vec4(sqrt(clamp(vConcentration, 0.0, 1.0)), 0.0, 0.0, vMix.w);
  // Ellipsoids overlap heavily: resolve by their actual surface, not centre.
  vec4 clip = ubo.projection * vec4(0.0, 0.0, z, 1.0);
  gl_FragDepth = clamp(clip.z / clip.w, 0.0, 1.0);
}
