#pragma once

#include "vge_shapes.hpp"

// std
#include <string>
#include <vector>

namespace vge {

// Everything that is hard to draw with pixels: slanted edges, things thinner
// than a pixel, holes in a texture, patterns that get smaller with the
// distance, glints on bumpy metal, very bright things in front of dark ones.
class Scene {
public:
  static constexpr uint32_t kMaxObjects = 512;

  struct Run {
    uint32_t mesh;
    uint32_t firstObject;
    uint32_t count;
  };

  Scene(const vk::raii::PhysicalDevice& physicalDevice,
        const vk::raii::Device& device, VmaAllocator allocator,
        const vk::raii::Queue& queue, const vk::raii::CommandPool& commandPool,
        const std::string& assets);

  // Moves the wheel and the fox. Objects remember where they were before.
  void update(float time);

  ShapeSet shapes;
  std::vector<SceneObject> objects;
  std::vector<uint32_t> meshes;  // of each object
  std::vector<Run> runs;

private:
  size_t add(uint32_t mesh, const glm::mat4& model, glm::vec4 color,
             Pattern pattern = Pattern::kPlain,
             glm::vec4 material = {0.6f, 0.f, 0.f, 0.f});
  void addLine(glm::vec3 from, glm::vec3 to, float radius, glm::vec4 color);
  glm::mat4 wheelTurn(float time) const;
  glm::mat4 foxPlace(float time) const;

  size_t firstOfWheel = 0, endOfWheel = 0, fox = 0;
  std::vector<glm::mat4> wheelParts;
  bool moved = false;
};

}  // namespace vge
