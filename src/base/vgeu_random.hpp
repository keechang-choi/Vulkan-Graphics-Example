#pragma once

// std
#include <cmath>
#include <cstdint>
#include <random>

namespace vgeu {

// Random numbers that are the same with every compiler. The standard fixes the
// output of std::mt19937, but not of std::default_random_engine and the
// std::*_distribution classes.
// NOTE: several calls in one expression need braces, as in glm::vec3{r(), r()},
// because the evaluation order of function arguments is unspecified.
class Random {
public:
  explicit Random(uint32_t seed) : engine(seed) {}

  // in [0, 1), a multiple of 2^-24 and therefore exact
  float uniform() {
    return static_cast<float>(engine() >> 8) * (1.f / 16777216.f);
  }

  // mean 0 and standard deviation 1, Marsaglia polar method
  float normal() {
    if (hasSpare) {
      hasSpare = false;
      return spare;
    }
    double x, y, s;
    do {
      x = 2.0 * uniform() - 1.0;
      y = 2.0 * uniform() - 1.0;
      s = x * x + y * y;
    } while (s >= 1.0 || s == 0.0);
    // double, so that differences between math libraries are rounded away
    const double scale = std::sqrt(-2.0 * std::log(s) / s);
    spare = static_cast<float>(y * scale);
    hasSpare = true;
    return static_cast<float>(x * scale);
  }

private:
  std::mt19937 engine;
  float spare = 0.f;
  bool hasSpare = false;
};

}  // namespace vgeu
