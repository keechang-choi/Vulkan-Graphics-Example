#version 450
#extension GL_GOOGLE_include_directive : require
#include "fur.glsl"
#include "light.glsl"
#include "material.glsl"

layout(location = 0) in vec3 inDirection;
layout(location = 0) out vec4 outColor;

void main() {
  // A bit blurred: the fur is what should be looked at.
  outColor = vec4(min(textureLod(skyMap, normalize(inDirection), 1.0).rgb, 30.0) * ubo.surface.y, 1.0);
}
