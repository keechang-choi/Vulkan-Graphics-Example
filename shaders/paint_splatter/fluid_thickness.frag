#version 450
layout(location = 0) in vec3 vColor;
layout(location = 1) flat in float vEyeZ;
layout(location = 2) flat in vec3 vInvS;
layout(location = 3) flat in vec3 vDepth;
// rgb = paint colour weighted by thickness, a = thickness (additive blending).
// rgb / a is then the volume-weighted average colour along the view ray, so
// differently coloured paints blend instead of showing nearest-particle discs.
layout(location = 0) out vec4 outColorThickness;
void main() {
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float e = vInvS.x * c.x * c.x + 2.0 * vInvS.y * c.x * c.y +
            vInvS.z * c.y * c.y;
  if (e > 1.0) discard;
  float t = 2.0 * sqrt(vDepth.z * (1.0 - e));
  outColorThickness = vec4(vColor * t, t);
}
