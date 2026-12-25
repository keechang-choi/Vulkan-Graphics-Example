#version 450
#extension GL_GOOGLE_include_directive : require
// For object_sample.frag. Vulkan does not need this, WebGPU does.
#define PER sample
#include "vertex.glsl"
