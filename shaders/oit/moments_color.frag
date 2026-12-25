#version 450
#extension GL_GOOGLE_include_directive : require
#include "inputs.glsl"
#include "moments.glsl"
layout(set = 1, binding = 0) uniform sampler2D totalImage;
layout(set = 1, binding = 1) uniform sampler2D momentImage;
layout(location = 0) out vec4 outColor;  // added

// Light that gets from this depth to the camera. Many different sets of layers
// have the same four averages. The math finds the most and the least that can
// be in front of z, and the answer lies between them.
float transmittance(float total, vec4 b, float z0) {
  b = mix(b, vec4(0.0, 0.375, 0.0, 0.375), frame.bounds.w);  // against rounding
  // Solve B * c = (1, z0, z0^2), B is the matrix of the moments, by Cholesky
  float L21D11 = b.z - b.x * b.y;
  float D11 = b.y - b.x * b.x;
  float L21 = L21D11 / D11;
  float D22 = b.w - b.y * b.y - L21D11 * L21;
  vec3 c = vec3(1.0, z0, z0 * z0);
  c.y -= b.x;
  c.z -= b.y + L21 * c.y;
  c.y /= D11;
  c.z /= D22;
  c.y -= L21 * c.z;
  c.x -= dot(c.yz, b.xy);
  // The roots of c.x + c.y * z + c.z * z^2: two layers at z1 and z2 and one at
  // z0 would have the same moments.
  float p = c.y / c.z, q = c.x / c.z;
  float r = sqrt(max(p * p * 0.25 - q, 0.0));
  float z1 = -0.5 * p - r, z2 = -0.5 * p + r;
  // How much of the total is in front of z0: all of a layer, nothing, or a
  // quarter for the one at z0 itself. A polynomial through these three values,
  // and its average is known from the moments.
  float f0 = 0.25, f1 = z1 < z0 ? 1.0 : 0.0, f2 = z2 < z0 ? 1.0 : 0.0;
  float f01 = (f1 - f0) / (z1 - z0), f12 = (f2 - f1) / (z2 - z1);
  float f012 = (f12 - f01) / (z2 - z0);
  float inFront = f0 - f01 * z0 + f012 * z0 * z1 + (f01 - f012 * (z0 + z1)) * b.x + f012 * b.y;
  return clamp(exp(-total * inFront), 0.0, 1.0);
}

void main() {
  vec4 c = fragment();
  ivec2 p = ivec2(gl_FragCoord.xy);
  float total = texelFetch(totalImage, p, 0).r;
  if (total < 1e-5 || c.a <= 0.0) discard;
  vec4 moments = texelFetch(momentImage, p, 0) / total;
  outColor = vec4(c.rgb * c.a, c.a) *
             transmittance(total, moments, momentDepth(viewDepth(gl_FragCoord.z)));
}
