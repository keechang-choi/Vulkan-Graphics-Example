// Which keys of the block have which digit, one bit for each key. With that, a
// key only has to count the bits before its own to know its place among the
// keys with the same digit.
shared uint masks[DIGITS * 8u];

uint digitOf(uint key) { return (key >> pass.shift) & (DIGITS - 1u); }

void collectDigits(uint i, bool valid, uint digit) {
  if (i < DIGITS * 8u) masks[i] = 0u;
  barrier();
  if (valid) atomicOr(masks[digit * 8u + i / 32u], 1u << (i % 32u));
  barrier();
}
