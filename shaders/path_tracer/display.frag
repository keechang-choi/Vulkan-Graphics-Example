#version 450

// From the sum of all samples to a picture for the screen
layout(set = 0, binding = 0, rgba32f) uniform readonly image2D accumulated;
layout(push_constant) uniform Pass { float exposure; uint tonemap; float dim; } pass;
layout(location = 0) out vec4 outColor;

void main() {
  vec4 sum = imageLoad(accumulated, ivec2(gl_FragCoord.xy));
  vec3 c = sum.rgb / max(sum.w, 1.0) * pass.exposure;
  if (pass.tonemap == 1)  // ACES curve (fit by Narkowicz)
    c = c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14);
  outColor = vec4(pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2)) * pass.dim, 1.0);
}
