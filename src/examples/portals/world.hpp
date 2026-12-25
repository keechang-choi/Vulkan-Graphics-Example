#pragma once

#include "vge_shapes.hpp"

// std
#include <string>
#include <vector>

namespace vge {

// These structures match shaders/portals/world.glsl.
struct WorldObject {
  glm::mat4 model{1.f};
  glm::vec4 color{1.f, 1.f, 1.f, 0.f};  // w: how much it glows
  glm::vec4 clip{0.f, 0.f, 0.f, 1.f};   // everything is in front of this one
  uint32_t firstIndex = 0;
  uint32_t firstVertex = 0;
  uint32_t pattern = 0;
  uint32_t pad = 0;
};

enum class SurfaceKind : int { kMirror, kPortal, kWindow, kFrosted };

struct Surface {
  glm::vec4 center;  // w: kind
  glm::vec4 right;   // w: half of the width
  glm::vec4 up;      // w: half of the height
  glm::vec4 normal;  // w: index of the surface where rays come out
  glm::vec4 color;   // when it shows nothing, w: 1 can be seen from behind
  // From in front of this surface to behind the other one: a reflection for
  // mirrors and panes, a turn and a shift for portals
  glm::mat4 transform{1.f};
  glm::mat4 inverseTransform{1.f};

  SurfaceKind kind() const { return static_cast<SurfaceKind>(int(center.w)); }
  uint32_t exit() const { return static_cast<uint32_t>(normal.w); }
};

// Which surfaces are there
struct WorldSettings {
  bool mirror = true;
  bool windows = true;
  bool portals = true;
  bool secondMirror = false;   // opposite of the first one
  bool facingPortals = false;  // opposite of each other in the same place
};

// Two places far from each other, with a portal in each of them. World up is
// -y.
class World {
public:
  static constexpr uint32_t kMaxObjects = 128;

  World(const vk::raii::PhysicalDevice& physicalDevice,
        const vk::raii::Device& device, VmaAllocator allocator,
        const vk::raii::Queue& queue, const vk::raii::CommandPool& commandPool,
        const std::string& assets, const WorldSettings& settings,
        bool rayTracing);

  // Moves the fox along its way. While it is halfway through a portal there
  // are two of it.
  void update(float time, bool foxWalks);

  std::vector<Surface> surfaces;
  std::vector<WorldObject> objects;
  std::vector<uint32_t> objectMeshes;  // in shapes
  std::vector<AccelerationStructure::Instance> instances;

  ShapeSet shapes;
  // Index of the first portal in surfaces, or -1
  int firstPortal = -1;

private:
  void addObject(uint32_t mesh, const glm::mat4& model, glm::vec3 color,
                 uint32_t pattern = 0, float glow = 0.f,
                 glm::vec4 clip = {0.f, 0.f, 0.f, 1.f});
  // Returns its index. The turn is around the vertical axis: 0 faces the
  // camera, which looks along +z.
  uint32_t addSurface(SurfaceKind kind, glm::vec3 center, float turn,
                      float halfWidth, float halfHeight, glm::vec3 color);
  void addFrame(const Surface& surface, glm::vec3 color, float glow,
                float width);
  void addSurfaces(const WorldSettings& settings);
  void addPlaces();

  size_t fixedObjects = 0;
};

}  // namespace vge
