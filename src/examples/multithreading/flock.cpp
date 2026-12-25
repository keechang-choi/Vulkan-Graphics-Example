#include "flock.hpp"

#include "vgeu_random.hpp"

// std
#include <algorithm>
#include <cmath>

namespace vge {
namespace {
constexpr uint32_t kCells = 1u << 15;
// A bird watches a few neighbors, not all of a dense crowd. This also limits
// the time of a step.
constexpr uint32_t kMaxNeighbors = 10;
}  // namespace

std::vector<Bird> Flock::createBirds(uint32_t count) {
  vgeu::Random random(1);
  std::vector<Bird> birds(count);
  for (Bird& bird : birds) {
    glm::vec3 p;
    do {
      p = glm::vec3{random.uniform(), random.uniform(), random.uniform()} *
              2.f -
          1.f;
    } while (glm::dot(p, p) > 1.f);
    bird.position = p * 20.f;
    bird.velocity =
        glm::normalize(glm::vec3{-p.z, 0.3f * p.y, p.x} + 0.001f) * 8.f;
    bird.phase = random.uniform() * 6.2831853f;
    bird.hue = random.uniform();
  }
  return birds;
}

uint32_t Flock::cellOf(const glm::ivec3& cell) const {
  const uint32_t hash = static_cast<uint32_t>(cell.x) * 73856093u ^
                        static_cast<uint32_t>(cell.y) * 19349663u ^
                        static_cast<uint32_t>(cell.z) * 83492791u;
  return hash % kCells;
}

void Flock::step(const std::vector<Bird>& birds, std::vector<Bird>& next,
                 const FlockParameters& parameters, float dt) {
  const float inverseCell = 1.f / parameters.viewRadius;
  const auto gridCell = [&](const glm::vec3& p) {
    return glm::ivec3(glm::floor(p * inverseCell));
  };

  // Counting sort by cell
  cellStart.assign(kCells + 1, 0);
  cellIndex.resize(birds.size());
  sorted.resize(birds.size());
  for (size_t i = 0; i < birds.size(); i++) {
    cellIndex[i] = cellOf(gridCell(birds[i].position));
    cellStart[cellIndex[i] + 1]++;
  }
  for (uint32_t c = 0; c < kCells; c++) cellStart[c + 1] += cellStart[c];
  std::vector<uint32_t> cursor(cellStart.begin(), cellStart.end() - 1);
  for (size_t i = 0; i < birds.size(); i++)
    sorted[cursor[cellIndex[i]]++] = birds[i];

  next.resize(birds.size());
  const float radius2 = parameters.viewRadius * parameters.viewRadius;
  for (size_t i = 0; i < birds.size(); i++) {
    const Bird& bird = birds[i];
    glm::vec3 away{0.f}, heading{0.f}, center{0.f};
    uint32_t neighbors = 0;
    const glm::ivec3 cell = gridCell(bird.position);
    for (int n = 0; n < 27 && neighbors < kMaxNeighbors; n++) {
      // The own cell first
      const int m = (n + 13) % 27;
      const uint32_t c =
          cellOf(cell + glm::ivec3{m % 3 - 1, m / 3 % 3 - 1, m / 9 - 1});
      for (uint32_t k = cellStart[c];
           k < cellStart[c + 1] && neighbors < kMaxNeighbors; k++) {
        const Bird& other = sorted[k];
        const glm::vec3 d = bird.position - other.position;
        const float distance2 = glm::dot(d, d);
        if (distance2 > radius2 || distance2 < 1e-10f) continue;
        away += d / (distance2 + 0.05f);
        heading += other.velocity;
        center += other.position;
        neighbors++;
      }
    }

    glm::vec3 acceleration{0.f};
    if (neighbors > 0) {
      const float weight = 1.f / neighbors;
      acceleration += away * weight * parameters.separation;
      acceleration += (heading * weight - bird.velocity) * parameters.alignment;
      acceleration += (center * weight - bird.position) * parameters.cohesion;
    }
    // Back to the middle, and around it
    const float distance = glm::length(bird.position);
    acceleration -= bird.position *
                    (0.12f + std::max(0.f, distance - parameters.worldRadius));
    acceleration += glm::vec3{-bird.position.z, 0.f, bird.position.x} * 0.06f;

    Bird& result = next[i];
    result = bird;
    result.velocity += acceleration * dt;
    const float speed = glm::length(result.velocity);
    result.velocity *=
        glm::clamp(speed, parameters.minSpeed, parameters.maxSpeed) /
        std::max(speed, 1e-4f);
    result.position += result.velocity * dt;
    // World up is -y: the wings beat faster on the way up.
    result.phase += (14.f - glm::clamp(result.velocity.y, -6.f, 6.f)) * dt;
  }
}

}  // namespace vge
