#version 450
// The reference: one of many pictures, which blending adds up
layout(set = 0, binding = 0) uniform sampler2D image;
layout(push_constant) uniform Pass { uint count; } pass;
layout(location = 0) out vec4 outColor;

void main() { outColor = texelFetch(image, ivec2(gl_FragCoord.xy), 0) / float(pass.count); }
