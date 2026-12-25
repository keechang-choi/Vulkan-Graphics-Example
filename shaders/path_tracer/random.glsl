// Random numbers. Every pixel and every sample has its own sequence.
uint randomState;

// PCG hash, Jarzynski and Olano 2020
uint pcg(uint v) {
  uint state = v * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

void startRandom(uvec2 pixel, uint sampleIndex, uint seed) {
  randomState = pcg(pixel.x + pcg(pixel.y + pcg(sampleIndex + pcg(seed))));
}

float random() {  // in [0, 1)
  randomState = pcg(randomState);
  return float(randomState >> 8) * (1.0 / 16777216.0);
}

vec2 random2() {
  float x = random();
  return vec2(x, random());
}
