// Collects the layers of one pixel in any order, and sorts them while they come
// in (insertion sort). For steps 4 and 8.
const int kMost = 64;
uvec2 layerColor[kMost];
float layerDepth[kMost];
int layerCount = 0;
// Farther than all of the others, when there are more than fit. Blended in the
// order in which they come.
vec4 rest = vec4(0.0);

void addLayer(uvec2 color, float depth) {
  if (layerCount == kMost) {
    int last = kMost - 1;
    bool nearer = depth < layerDepth[last];
    uvec2 far = nearer ? layerColor[last] : color;
    vec4 c = vec4(unpackHalf2x16(far.x), unpackHalf2x16(far.y));
    rest = vec4(c.rgb * c.a, c.a) + rest * (1.0 - c.a);
    if (!nearer) return;
    layerCount--;
  }
  int i = layerCount++;
  for (; i > 0 && layerDepth[i - 1] > depth; i--) {
    layerDepth[i] = layerDepth[i - 1];
    layerColor[i] = layerColor[i - 1];
  }
  layerDepth[i] = depth;
  layerColor[i] = color;
}

// From front to back. Multiplied with alpha
vec4 blendLayers() {
  vec4 sum = vec4(0.0);
  for (int i = 0; i < layerCount; i++) {
    vec4 c = vec4(unpackHalf2x16(layerColor[i].x), unpackHalf2x16(layerColor[i].y));
    sum += vec4(c.rgb * c.a, c.a) * (1.0 - sum.a);
  }
  return sum + rest * (1.0 - sum.a);
}
