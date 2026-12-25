#pragma once

#include "vge_acceleration_structure.hpp"
#include "vgeu_gltf.hpp"

// std
#include <array>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vge {

// Matches Vertex in the shaders, which fetch the vertices themselves.
struct ShapeVertex {
  glm::vec4 positionU;
  glm::vec4 normalV;
};

// Matches Object in shaders/common/scene.glsl.
struct SceneObject {
  glm::mat4 model{1.f};
  glm::mat4 previousModel{1.f};             // in the frame before
  glm::vec4 color{1.f};                     // w: alpha
  glm::vec4 material{0.5f, 0.f, 0.f, 0.f};  // roughness, metallic, pattern
  uint32_t pattern = 0;
  uint32_t seed = 0;
  std::array<uint32_t, 2> pad{};
};
enum class Pattern : uint32_t {
  kPlain,
  kChecker,
  kTextured,
  kSmoke,
  kHair,
  kBubble,
  kFence,
  kStar,
  kBumpy
};

// The simple meshes that scenes are built from, all in one vertex and one index
// buffer. World up is -y.
class ShapeSet {
public:
  struct Mesh {
    uint32_t firstVertex, vertexCount;
    uint32_t firstIndex, indexCount;
  };

  ShapeSet(const vk::raii::PhysicalDevice& physicalDevice,
           const vk::raii::Device& device, VmaAllocator allocator,
           const vk::raii::Queue& queue,
           const vk::raii::CommandPool& commandPool, const std::string& assets);

  // More meshes, before upload(). They return the index of the mesh.
  uint32_t addMesh(const std::vector<ShapeVertex>& meshVertices,
                   std::vector<uint32_t> meshIndices);
  // A surface given by a function of two numbers from 0 to 1
  uint32_t addGrid(uint32_t columns, uint32_t rows,
                   const std::function<glm::vec3(float, float)>& position);
  // Strands on a sphere of radius 1, hanging down a little. Every point of them
  // is there twice, for a ribbon that the vertex shader turns to the camera.
  // normalV is the direction of the strand and the way along it, positionU.w
  // the side: -1 or 1.
  uint32_t addHair(uint32_t strands, uint32_t segments, float length);

  // Makes the buffers, and what ray tracing needs of each mesh.
  void upload(bool rayTracing);

  const Mesh& operator[](uint32_t mesh) const { return meshes[mesh]; }
  vgeu::VgeuBuffer& vertices() const { return *vertexBuffer; }
  vgeu::VgeuBuffer& indices() const { return *indexBuffer; }
  const vk::DescriptorImageInfo& foxTexture() const { return texture; }
  bool hasStructures() const { return !bottomLevels.empty(); }
  const AccelerationStructure* structure(uint32_t mesh) const {
    return bottomLevels[mesh].get();
  }

  // Always there. box, sphere, quad: from -1 to 1. column: along y, without
  // ends. fox: one unit high, its feet at the origin, looking along +z
  uint32_t box = 0, sphere = 0, torus = 0, knot = 0, column = 0, fox = 0,
           quad = 0;

private:
  uint32_t addBox();
  void addFox(const std::string& path);

  const vk::raii::PhysicalDevice& physicalDevice;
  const vk::raii::Device& device;
  VmaAllocator allocator;
  const vk::raii::Queue& queue;
  const vk::raii::CommandPool& commandPool;

  std::vector<ShapeVertex> allVertices;
  std::vector<uint32_t> allIndices;
  std::vector<Mesh> meshes;
  std::unique_ptr<vgeu::VgeuBuffer> vertexBuffer, indexBuffer;
  std::vector<std::unique_ptr<AccelerationStructure>> bottomLevels;
  std::unique_ptr<vgeu::glTF::Model> foxModel;  // owns the texture
  vk::DescriptorImageInfo texture;
};

}  // namespace vge
