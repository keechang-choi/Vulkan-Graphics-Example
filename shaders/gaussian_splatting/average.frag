#version 450
// Adds a picture to the average of those before. The blending does the rest.
layout(set = 0, binding = 0) uniform sampler2D picture;
layout(push_constant) uniform Pass {
  vec4 background;  // w: weight of this picture
} pass;
layout(location = 0) in vec2 inNdc;
layout(location = 0) out vec4 outColor;

void main() {
  vec4 color = texelFetch(picture, ivec2(gl_FragCoord.xy), 0);
  outColor = vec4(color.rgb + (1.0 - color.a) * pass.background.rgb, pass.background.w);
}
