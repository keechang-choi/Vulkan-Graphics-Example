#version 450
#extension GL_GOOGLE_include_directive : require
#include "tonemap.glsl"
// Two pictures next to each other or their difference, and a magnifying glass
layout(set = 0, binding = 0) uniform sampler2D first;
layout(set = 0, binding = 1) uniform sampler2D second;
layout(push_constant) uniform Pass {
  int show;
  float split;
  int toneMap;
  float zoom;   // 0: no lens
  vec2 lensAt;  // 0 to 1
  vec2 size;
} pass;
layout(location = 0) in vec2 inNdc;
layout(location = 0) out vec4 outColor;

vec3 screen(vec4 texel) {
  return encode(pass.toneMap == 1 ? toneMap(texel.rgb) : texel.rgb);
}

vec3 pictureAt(ivec2 p, int show) {
  vec3 a = screen(texelFetch(first, p, 0)), b = screen(texelFetch(second, p, 0));
  if (show == 0) return a;
  if (show == 1) return b;
  if (show == 3) return min(abs(a - b) * 4.0, vec3(1.0));
  float x = float(p.x) + 0.5 - pass.split * pass.size.x;
  if (abs(x) < 1.0) return vec3(1.0);
  return x < 0.0 ? a : b;
}

void main() {
  vec2 p = gl_FragCoord.xy;
  vec3 color = pictureAt(ivec2(p), pass.show);
  if (pass.zoom > 0.0) {
    // One box in the lower right corner, or two: this method and the other one
    float box = floor(0.34 * pass.size.y / pass.zoom) * pass.zoom;
    int boxes = pass.show == 0 || pass.show == 1 ? 1 : 2;
    vec2 low = pass.size - vec2(box * float(boxes) + 8.0 * float(boxes), box + 8.0);
    vec2 q = p - low;
    ivec2 middle = ivec2(pass.lensAt * pass.size);
    int part = int(floor(q.x / (box + 8.0)));
    q.x -= float(part) * (box + 8.0);
    if (part >= 0 && part < boxes && q.y > -3.0 && q.x > -3.0) {
      if (q.x >= 0.0 && q.y >= 0.0 && q.x < box && q.y < box) {
        ivec2 from = middle - ivec2(0.5 * box / pass.zoom) + ivec2(q / pass.zoom);
        color = pictureAt(clamp(from, ivec2(0), ivec2(pass.size) - 1),
                          boxes == 1 ? pass.show : part);
      } else if (q.x < box + 3.0 && q.y < box + 3.0) {
        color = vec3(1.0);
      }
    }
    // What it shows
    vec2 d = abs(p - vec2(middle)) - 0.5 * box / pass.zoom;
    if (max(d.x, d.y) > 0.0 && max(d.x, d.y) < 2.0) color = vec3(1.0, 0.85, 0.1);
  }
  outColor = vec4(color, 1.0);
}
