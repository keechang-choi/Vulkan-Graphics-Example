#version 450
#extension GL_GOOGLE_include_directive : require
// Without lens clouds, holes and the wind of the mouse. The shader is that much
// smaller that small GPUs run it for 16 pixels at once instead of 8.
#define PLAIN
#include "march.glsl"
