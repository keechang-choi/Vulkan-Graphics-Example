#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_GOOGLE_include_directive : require
#include "scene.glsl"

// The ray left the scene without a hit.
layout(location = 0) rayPayloadInEXT Hit hit;

void main() { hit.t = -1.0; }
