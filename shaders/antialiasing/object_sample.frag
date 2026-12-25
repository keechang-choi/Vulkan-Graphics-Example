#version 450
#extension GL_GOOGLE_include_directive : require
// The same for every sample and not once per pixel: "sample" is what does it.
#define PER sample
#include "object.glsl"
layout(location = 0) out vec4 outColor;

void main() { outColor = finish(shadeObject()); }
