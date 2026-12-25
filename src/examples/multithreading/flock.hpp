#pragma once

// A flock of birds on the CPU (Reynolds' boids). It knows nothing about Vulkan
// or threads: one step() reads a state and writes the next one.

// libs
#define GLM_FORCE_RADIANS
#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#include <glm/glm.hpp>

// std
#include <cstdint>
#include <vector>

namespace vge {

struct Bird {
  glm::vec3 position{0.f};
  float phase = 0.f;  // of the wings
  glm::vec3 velocity{0.f};
  float hue = 0.f;
};

struct FlockParameters {
  float separation = 6.f;
  float alignment = 2.f;
  float cohesion = 1.5f;
  float viewRadius = 1.6f;
  float minSpeed = 6.f;
  float maxSpeed = 12.f;
  float worldRadius = 26.f;
};

class Flock {
public:
  static std::vector<Bird> createBirds(uint32_t count);
  // NOTE: not const, it reuses the memory of the grid.
  void step(const std::vector<Bird>& birds, std::vector<Bird>& next,
            const FlockParameters& parameters, float dt);

private:
  uint32_t cellOf(const glm::ivec3& cell) const;

  // Birds sorted by cell, so that neighbors are next to each other in memory:
  // those of cell c are sorted[cellStart[c]] ... sorted[cellStart[c + 1] - 1].
  std::vector<uint32_t> cellStart;
  std::vector<uint32_t> cellIndex;
  std::vector<Bird> sorted;
};

}  // namespace vge
