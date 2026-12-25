#version 450
// Step 3: puts a layer under those that are in front of it. The blending is
//   new = old + layer * (1 - alpha of old)
layout(set = 0, binding = 0) uniform sampler2D layer;
layout(location = 0) out vec4 outColor;

void main() { outColor = texelFetch(layer, ivec2(gl_FragCoord.xy), 0); }
