#version 450

// From light to a picture for the screen
layout(set = 0, binding = 0, rgba32f) uniform readonly image2D accumulated;  // sum of all samples
layout(set = 0, binding = 1, rgba32f) uniform readonly image2D realtime;
layout(push_constant) uniform Pass {
  float exposure;
  uint tonemap;
  float dim;
  float split;  // pixels left of it show the real time picture
} pass;
layout(location = 0) out vec4 outColor;

void main() {
  bool left = gl_FragCoord.x < pass.split;
  vec4 sum = left ? imageLoad(realtime, ivec2(gl_FragCoord.xy))
                  : imageLoad(accumulated, ivec2(gl_FragCoord.xy));
  vec3 c = sum.rgb / max(sum.w, 1.0) * pass.exposure;
  if (pass.tonemap == 1)  // ACES curve (fit by Narkowicz)
    c = c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14);
  c = pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2)) * pass.dim;
  if (pass.split > 0.0 && abs(gl_FragCoord.x - pass.split) < 1.0) c = vec3(1.0);
  outColor = vec4(c, 1.0);
}
