#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_ray_query : require
// Hybrid rendering: triangles find out what is visible, rays find the shadows.
#define RAY_QUERY
#include "object.glsl"
