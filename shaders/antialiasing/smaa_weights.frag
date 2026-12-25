#version 450
// Step 6, pass 2 of 3: stairs are what is left of a slanted line. From the
// length of a step and the way it turns at both ends, this finds the line
// again, and how much of each pixel is on the other side of it. (SMAA looks
// these areas up in a texture. Here they are calculated.)
layout(set = 0, binding = 0) uniform sampler2D edges;
// r: this pixel gets so much of the one above, g: that one so much of this one
// b, a: the same with the pixel on the left
layout(location = 0) out vec4 outWeights;

const int kLongest = 32;

vec2 edgeAt(ivec2 p) {
  if (any(lessThan(p, ivec2(0))) || any(greaterThanEqual(p, textureSize(edges, 0)))) return vec2(0.0);
  return texelFetch(edges, p, 0).rg;
}

// x: below the edge, y: above it. The line starts at height h1, and ends at h2.
vec2 areas(float from, float whole, float h1, float h2) {
  float middle = 0.5 * whole;
  vec2 sum = vec2(0.0);
  for (int half_ = 0; half_ < 2; half_++) {
    float a = half_ == 0 ? from : max(from, middle);
    float b = half_ == 0 ? min(from + 1.0, middle) : from + 1.0;
    if (b <= a) continue;
    float t = 0.5 * (a + b), h;
    if (h1 * h2 < 0.0) h = mix(h1, h2, t / whole);           // one slanted line
    else if (half_ == 0) h = h1 * (1.0 - t / middle);        // down to the edge
    else h = h2 * (t / middle - 1.0);                        // and up again
    sum += vec2(max(-h, 0.0), max(h, 0.0)) * (b - a);
  }
  return sum;
}

// along: direction of the edge, up: to the pixel on its other side
vec2 weights(ivec2 p, ivec2 along, ivec2 up, int kind) {
  int turn = 1 - kind;  // the other kind of edge
  float lengths[2] = float[](0.0, 0.0), heights[2] = float[](0.0, 0.0);
  for (int side = 0; side < 2; side++) {
    ivec2 direction = side == 0 ? -along : along;
    for (int i = 0; i < kLongest; i++) {
      // Between this pixel and the next one: does an edge turn off here?
      ivec2 q = p + direction * i + (side == 0 ? ivec2(0) : along);
      float below = edgeAt(q)[turn], above = edgeAt(q + up)[turn];
      if (below + above > 0.0) {
        heights[side] = 0.5 * (above - below);
        break;
      }
      if (edgeAt(p + direction * (i + 1))[kind] == 0.0) break;
      lengths[side] += 1.0;
    }
  }
  return areas(lengths[0], lengths[0] + lengths[1] + 1.0, heights[0], heights[1]);
}

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec2 here = edgeAt(p);
  outWeights = vec4(0.0);
  if (here.g > 0.0) outWeights.rg = weights(p, ivec2(1, 0), ivec2(0, -1), 1);
  if (here.r > 0.0) outWeights.ba = weights(p, ivec2(0, 1), ivec2(-1, 0), 0);
}
