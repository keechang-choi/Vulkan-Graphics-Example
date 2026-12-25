#version 450
#extension GL_GOOGLE_include_directive : require
#include "inputs.glsl"
// Step 5 (McGuire and Bavoil 2013): sums and products do not depend on the
// order. The sum of all colors is right for how much, and wrong for who is in
// front. A weight that falls with the distance makes up for a part of that.
layout(push_constant) uniform Pass { uint weight; } pass;
layout(location = 0) out vec4 outSum;     // added
layout(location = 1) out vec4 outHidden;  // old * (1 - this)

void main() {
  vec4 c = fragment();
  float z = viewDepth(gl_FragCoord.z);
  float w = 1.0;
  if (pass.weight == 1)  // equation 7 of the paper, for distances up to 500
    w = clamp(10.0 / (1e-5 + pow(z / 5.0, 2.0) + pow(z / 200.0, 6.0)), 1e-2, 3e3);
  if (pass.weight == 2) {  // made for this scene: 1000 times as much in front
    float t = clamp((z - frame.bounds.x) / (frame.bounds.y - frame.bounds.x), 0.0, 1.0);
    w = exp2(10.0 * (1.0 - t));
  }
  outSum = vec4(c.rgb * c.a, c.a) * w;
  outHidden = vec4(c.a);
}
