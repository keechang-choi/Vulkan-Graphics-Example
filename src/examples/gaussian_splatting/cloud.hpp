#pragma once

// libs
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

// std
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace vge {

// Soft ellipsoids in space. Up is -y, as in the files that 3DGS writes.
struct GaussianCloud {
  struct Gaussian {
    glm::vec3 position{0.f};
    float opacity = 1.f;
    glm::vec3 scale{1.f};  // standard deviations along its own axes
    glm::quat rotation{1.f, 0.f, 0.f, 0.f};
    // Color for every direction of view, in spherical harmonics up to degree
    // 3. The first one is the average.
    std::array<glm::vec3, 16> harmonics{};
  };
  std::vector<Gaussian> gaussians;
  // Where to look from
  glm::vec3 eye{0.f}, target{0.f};
};

// Values of the 16 functions in a direction, as in project.comp
std::array<float, 16> sphericalHarmonics(glm::vec3 direction);

// A .ply file in the format of Kerbl et al. 2023
GaussianCloud loadCloud(const std::string& path);
void saveCloud(const std::string& path, const GaussianCloud& cloud);

// About count flat Gaussians on the surfaces of our models. name: models, or
// ball for the gold ball alone
GaussianCloud createCloud(const std::string& name, uint32_t count,
                          const std::string& assets);

}  // namespace vge
