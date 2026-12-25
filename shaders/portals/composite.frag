#version 450
// Both pictures, next to each other or their difference
layout(set = 0, binding = 0) uniform sampler2D rasterized;
layout(set = 0, binding = 1) uniform sampler2D traced;
layout(push_constant) uniform Pass { uint show; float split; float scale; float pad; } pass;
layout(location = 0) in vec2 inNdc;
layout(location = 0) out vec4 outColor;

vec3 toScreen(vec3 c) {
  c = c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14);  // ACES curve (Narkowicz)
  return pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2));
}

// The pictures are larger than the screen: average all pixels that belong here.
vec3 load(sampler2D image) {
  int n = int(pass.scale);
  vec3 sum = vec3(0.0);
  for (int y = 0; y < n; y++)
    for (int x = 0; x < n; x++)
      sum += toScreen(texelFetch(image, ivec2(gl_FragCoord.xy) * n + ivec2(x, y), 0).rgb);
  return sum / float(n * n);
}

void main() {
  vec3 color;
  float x = 0.5 + 0.5 * inNdc.x;
  if (pass.show == 0) color = load(rasterized);
  else if (pass.show == 1) color = load(traced);
  else if (pass.show == 2) {
    color = x < pass.split ? load(rasterized) : load(traced);
    if (abs(x - pass.split) < 1.5 * dFdx(x)) color = vec3(1.0);
  } else color = abs(load(rasterized) - load(traced)) * 8.0;
  outColor = vec4(color, 1.0);
}
