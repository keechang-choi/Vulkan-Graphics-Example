// The light after each pass of the filter, for the network that chooses
layout(std430, set = 0, binding = 15) buffer Levels { uvec2 levels[]; };

void keepLevel(ivec2 pixel, ivec2 size, uint level, vec4 value) {
  if (frame.learned.y == 0) return;
  levels[(pixel.y * size.x + pixel.x) * 6 + level] =
      uvec2(packHalf2x16(value.xy), packHalf2x16(value.zw));
}
