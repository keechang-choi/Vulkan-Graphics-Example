#version 460
#extension GL_EXT_ray_tracing : require

// Shadow rays skip the hit shader: if this one does not run either, something
// is in the way.
layout(location = 1) rayPayloadInEXT bool visible;

void main() { visible = true; }
