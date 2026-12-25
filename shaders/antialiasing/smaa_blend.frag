#version 450
// Step 6, pass 3 of 3: mixes each pixel with its neighbors
layout(set = 0, binding = 0) uniform sampler2D image;
layout(set = 0, binding = 1) uniform sampler2D weightImage;
layout(push_constant) uniform Pass { uint showEdges; } pass;
layout(location = 0) out vec4 outColor;

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy), last = textureSize(image, 0) - 1;
  vec4 here = texelFetch(weightImage, p, 0);
  float top = here.r, left = here.b;
  float bottom = p.y < last.y ? texelFetch(weightImage, p + ivec2(0, 1), 0).g : 0.0;
  float right = p.x < last.x ? texelFetch(weightImage, p + ivec2(1, 0), 0).a : 0.0;
  vec3 color = texelFetch(image, p, 0).rgb;
  // Only along the stronger one of both directions
  bool vertical = max(top, bottom) >= max(left, right);
  vec2 w = vertical ? vec2(top, bottom) : vec2(left, right);
  ivec2 step_ = vertical ? ivec2(0, 1) : ivec2(1, 0);
  vec3 a = texelFetch(image, max(p - step_, ivec2(0)), 0).rgb;
  vec3 b = texelFetch(image, min(p + step_, last), 0).rgb;
  outColor = vec4(color * (1.0 - w.x - w.y) + a * w.x + b * w.y, 1.0);
  if (pass.showEdges == 1) {
    vec3 gray = vec3(0.12 * dot(color, vec3(0.3, 0.6, 0.1)));
    outColor.rgb = gray + 2.0 * (w.x + w.y) * (vertical ? vec3(1.0, 0.1, 0.02) : vec3(0.05, 0.3, 1.0));
  }
}
