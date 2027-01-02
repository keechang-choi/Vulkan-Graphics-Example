// What the rays write down for the networks of step 9 (networks.slang).

// A place where a path ends and the cache says how much more light there is
struct Ask {
  vec3 position;
  uint normal;
  vec3 weight;  // of the answer in the pixel
  uint view;    // direction back along the path
  float roughness;
  uint used;
  vec2 pad;
};
// What a path has found: teaches the cache (place: where) or the filter
// (place.used: pixel + 1).
struct Lesson {
  Ask place;
  vec4 light;
};
// Two for every pixel, then one for every lesson
layout(std430, set = 0, binding = 13) buffer Asks { Ask asks[]; };
layout(std430, set = 0, binding = 14) buffer Lessons { Lesson lessons[]; };

const int kLessonChance = 7;  // of 10 that a path starts to teach at a surface

uint packDirection(vec3 n) {
  vec2 p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
  if (n.z < 0.0) p = (1.0 - abs(p.yx)) * signNotZero(p);
  return packSnorm2x16(p);
}
