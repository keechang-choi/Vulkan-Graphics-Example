#version 450
#extension GL_GOOGLE_include_directive : require
// Every step walks to the light itself: slow, to compare the grid with
#define MARCH_LIGHT
#include "march.glsl"
