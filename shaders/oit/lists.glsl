// Step 4: every pixel has a linked list of the fragments that fell on it.
struct Node {
  uvec2 color;  // 4 half floats
  float depth;
  uint next;    // index + 1, 0: the end
};
#ifdef READ_LISTS
#define ACCESS readonly
#else
#define ACCESS
#endif
layout(std430, set = 1, binding = 0) ACCESS buffer Heads {
  uint count;    // fragments so far
  uint pad[3];
  uint heads[];  // first node of each pixel
};
layout(std430, set = 1, binding = 1) ACCESS buffer Nodes { Node nodes[]; };
