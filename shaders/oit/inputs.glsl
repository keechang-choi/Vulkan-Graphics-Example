#include "frame.glsl"
#include "shade.glsl"
layout(location = 0) in vec3 inWorld;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUv;
layout(location = 3) in float inAlpha;
layout(location = 4) flat in uint inObject;

vec4 fragment() { return shade(objects[inObject], inWorld, inNormal, inUv, inAlpha); }
