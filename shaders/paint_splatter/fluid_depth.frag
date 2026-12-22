#version 450
layout(location = 0) in vec3 vColor;
layout(location = 1) flat in float vEyeZ;
layout(location = 2) flat in vec3 vInvS;
layout(location = 3) flat in vec3 vDepth;

layout(set = 0, binding = 0) uniform GlobalUbo {
  mat4 projection;
  mat4 view;
  mat4 inverseView;
  vec4 canvasInfo;
  vec4 renderParams;
} ubo;

layout(location = 0) out float outLinearDepth;  // eye-space z, 0 = background
layout(location = 1) out vec4 outColor;

void main() {
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float e = vInvS.x * c.x * c.x + 2.0 * vInvS.y * c.x * c.y +
            vInvS.z * c.y * c.y;
  if (e > 1.0) discard;
  float z = vEyeZ + dot(vDepth.xy, c) - sqrt(vDepth.z * (1.0 - e));
  outLinearDepth = z;
  outColor = vec4(vColor, 1.0);
  // Ellipsoids overlap heavily: resolve by their actual surface, not centre.
  vec4 clip = ubo.projection * vec4(0.0, 0.0, z, 1.0);
  gl_FragDepth = clamp(clip.z / clip.w, 0.0, 1.0);
}
