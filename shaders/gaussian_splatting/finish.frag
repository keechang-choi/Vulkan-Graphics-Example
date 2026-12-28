#version 450
#extension GL_GOOGLE_include_directive : require
#include "../common/tonemap.glsl"
// Gaussians are trained on the numbers of picture files, and are also blended
// in them. compare.frag expects linear ones.
layout(set = 0, binding = 0) uniform sampler2D picture;
layout(push_constant) uniform Pass { vec4 background; } pass;
layout(location = 0) in vec2 inNdc;
layout(location = 0) out vec4 outColor;

void main() {
  vec4 color = texelFetch(picture, ivec2(gl_FragCoord.xy), 0);
  outColor = vec4(decode(clamp(color.rgb + (1.0 - color.a) * pass.background.rgb, 0.0, 1.0)), 1.0);
}
