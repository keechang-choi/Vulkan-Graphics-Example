#version 450
// Step 7: the average of all frames since something has changed
layout(set = 0, binding = 0) uniform sampler2D noisy;
layout(set = 0, binding = 1) uniform sampler2D before;
layout(push_constant) uniform Pass { uint frames; } pass;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outHistory;

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 now = texelFetch(noisy, p, 0);
  if (pass.frames > 0) now = mix(texelFetch(before, p, 0), now, 1.0 / float(pass.frames + 1));
  outColor = outHistory = now;
}
