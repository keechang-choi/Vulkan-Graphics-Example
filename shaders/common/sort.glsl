// Radix sort: for 4 bits after the other, from the lowest, every key moves
// behind all keys with a smaller digit and behind those with the same digit
// that came before it. So each pass keeps the order of the passes before.
//
//   sort_count    how often is each digit in each block of 256 keys?
//   sort_reduce   sums of 256 counters, and sums of these sums, ...
//   sort_scan     the way back: every counter becomes the sum of all before it,
//                 which is the place where its first key goes
//   sort_scatter  moves the keys and the values
//
// The counters are in the order digit, block. src/base/vgeu_sort.cpp uses this.
layout(local_size_x = 256) in;

const uint BLOCK = 256u;
const uint DIGITS = 16u;

layout(std430, set = 0, binding = 0) readonly buffer KeysIn { uint keysIn[]; };
layout(std430, set = 0, binding = 1) readonly buffer ValuesIn { uint valuesIn[]; };
layout(std430, set = 0, binding = 2) writeonly buffer KeysOut { uint keysOut[]; };
layout(std430, set = 0, binding = 3) writeonly buffer ValuesOut { uint valuesOut[]; };
layout(std430, set = 0, binding = 4) buffer Counters { uint counters[]; };
layout(push_constant) uniform Pass {
  uint count;   // of keys, or of the counters of this level
  uint shift;   // of the digit
  uint level;   // where the counters of this level start
  uint parent;  // and those of the next one, 0: there is none
} pass;
