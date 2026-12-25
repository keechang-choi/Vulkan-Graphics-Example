#version 450
// All methods end with the same thing: one color for all transparent layers of
// a pixel, multiplied with alpha. It goes over the opaque picture.
layout(set = 0, binding = 0) uniform sampler2D opaqueImage;
layout(set = 0, binding = 1) uniform sampler2D transparentImage;
layout(location = 0) out vec4 outColor;

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 c = texelFetch(transparentImage, p, 0);
  outColor = vec4(c.rgb + texelFetch(opaqueImage, p, 0).rgb * (1.0 - c.a), 1.0);
}
