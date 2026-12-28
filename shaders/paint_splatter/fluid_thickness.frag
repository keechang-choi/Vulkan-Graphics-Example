#version 450
layout(location = 0) flat in vec4 vMix;
layout(location = 1) flat in float vEyeZ;
layout(location = 2) flat in vec3 vInvS;
layout(location = 3) flat in vec3 vDepth;
layout(location = 4) flat in float vConcentration;
// a = amount of pigment, thickness * concentration (additive blending),
// rgb = paint colour in mixing units (mixing.glsl) weighted by it. rgb / a is then
// the average over the pigment along the view ray, so differently coloured paints blend like they do on the
// canvas instead of showing nearest-particle discs.
// Paint hides what is behind it: a yellow drop must not turn green in front of a
// blue puddle. So the weight falls off behind the front surface, more slowly if
// the paint there is watery.
// A particle about to dry up fades out, so its neighbours take over smoothly.
layout(location = 0) out vec4 outColorThickness;

layout(set = 0, binding = 0) uniform GlobalUbo {
  mat4 projection;
  mat4 view;
  mat4 inverseView;
  vec4 canvasInfo;
  vec4 renderParams;
  vec4 mixParams;  // z = hiding power per world unit, 0 for clear water
} ubo;
layout(set = 1, binding = 0) uniform sampler2D frontDepth;
layout(set = 1, binding = 1) uniform sampler2D frontColor;  // r = sqrt(concentration)

void main() {
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float e = vInvS.x * c.x * c.x + 2.0 * vInvS.y * c.x * c.y +
            vInvS.z * c.y * c.y;
  if (e > 1.0) discard;
  float t = 2.0 * sqrt(vDepth.z * (1.0 - e));
  float z = vEyeZ + dot(vDepth.xy, c) - 0.5 * t;  // front of this ellipsoid
  float front = texelFetch(frontDepth, ivec2(gl_FragCoord.xy), 0).r;
  float root = texelFetch(frontColor, ivec2(gl_FragCoord.xy), 0).r;
  float hiding = ubo.mixParams.z * root * root;
  t *= min(4.0 * vMix.w, 1.0) * exp(-hiding * max(z - front, 0.0));
  // Not quite 0: fluid_composite divides by it to get the thickness back.
  t *= max(vConcentration, 1.0 / 255.0);
  outColorThickness = vec4(vMix.rgb * t, t);
}
