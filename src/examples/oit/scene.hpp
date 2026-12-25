#pragma once

#include "vge_shapes.hpp"

// std
#include <string>
#include <vector>

namespace vge {

// Transparent things of several kinds, each with its own trouble:
// - glass: panes that cross each other, a fox whose legs are behind each other,
//   soap bubbles
// - smoke: hundreds of soft quads in two colors
// - hair: thousands of thin strands that are one object
class Scene {
public:
  static constexpr uint32_t kMaxObjects = 4096;

  // Neighbors in the list with the same mesh, drawn together
  struct Run {
    uint32_t mesh;
    uint32_t firstObject;
    uint32_t count;
  };

  Scene(const vk::raii::PhysicalDevice& physicalDevice,
        const vk::raii::Device& device, VmaAllocator allocator,
        const vk::raii::Queue& queue, const vk::raii::CommandPool& commandPool,
        const std::string& assets, const std::string& name, int puffs,
        bool rayTracing);

  // Where to look at
  glm::vec3 middle() const;
  // Moves everything, and sorts it by the distance from the eye.
  void update(float time, glm::vec3 eye, glm::vec3 forward);

  ShapeSet shapes;
  // Opaque ones, then transparent ones in the order in which they were added,
  // then the same from back to front
  std::vector<SceneObject> objects;
  std::vector<uint32_t> meshes;  // of each object
  std::vector<Run> opaque, transparent, sorted;
  // Only what rays can find: no smoke and no hair, which have no surface.
  std::vector<AccelerationStructure::Instance> instances;
  // Everything transparent is between these distances from the eye.
  float nearest = 0.1f, farthest = 100.f;
  float sortMilliseconds = 0.f;

private:
  void add(uint32_t mesh, const glm::mat4& model, glm::vec4 color,
           Pattern pattern, float radius,
           glm::vec4 material = {0.5f, 0.f, 0.f, 0.f});
  void addTransparent(float time);

  bool glass, smoke, hair;
  int puffs;
  uint32_t strands = 0;
  size_t opaqueCount = 0;
  std::vector<float> radii;
};

}  // namespace vge
