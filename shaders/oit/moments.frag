#version 450
#extension GL_GOOGLE_include_directive : require
#include "inputs.glsl"
#include "moments.glsl"
layout(location = 0) out vec4 outTotal;    // both are added
layout(location = 1) out vec4 outMoments;

void main() {
  float a = absorbance(fragment().a);
  float z = momentDepth(viewDepth(gl_FragCoord.z));
  outTotal = vec4(a);
  outMoments = a * vec4(z, z * z, z * z * z, z * z * z * z);
}
