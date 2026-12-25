#version 450
layout(push_constant) uniform Draw { layout(offset = 16) vec4 color; } draw;
layout(location = 0) out vec4 outColor;
void main() { outColor = draw.color; }
