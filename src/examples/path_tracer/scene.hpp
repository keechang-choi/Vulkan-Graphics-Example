#pragma once

#include "vge_acceleration_structure.hpp"
#include "vgeu_gltf.hpp"

// std
#include <memory>
#include <string>
#include <vector>

namespace vge {

// These structures match shaders/path_tracer/scene.glsl.
struct SceneVertex {
  glm::vec4 positionU;
  glm::vec4 normalV;
};

struct SceneObject {
  uint32_t firstIndex;
  uint32_t firstVertex;
  uint32_t material;
  int32_t light;
};

struct SceneMaterial {
  glm::vec4 baseColor{0.8f, 0.8f, 0.8f, 0.f};  // w: 1 for glass
  glm::vec4 emission{0.f, 0.f, 0.f, 1.5f};     // w: index of refraction
  float metallic = 0.f;
  float roughness = 1.f;
  glm::vec2 pad{0.f};
  glm::ivec4 textures{-1};
};

struct SceneLight {
  glm::vec4 corner;  // w: area
  glm::vec4 edge1;
  glm::vec4 edge2;
  glm::vec4 emission;
  glm::vec4 normal;
};

struct SceneCamera {
  glm::vec3 position;
  glm::vec3 target;
  float fieldOfView;  // vertical, degrees
  float focusDistance;
};

// Meshes, objects made of them, materials and lights, and their acceleration
// structures. Coordinates here have +y up. upload() turns them around, because
// up is -y in this repository.
class Scene {
public:
  static const std::vector<std::string>& names();

  Scene(const vk::raii::PhysicalDevice& physicalDevice,
        const vk::raii::Device& device, VmaAllocator allocator,
        const vk::raii::Queue& queue, const vk::raii::CommandPool& commandPool,
        const std::string& assets, const std::string& name);

  SceneCamera camera{};
  bool hasSky = false;
  bool whiteSky = false;  // the same light from everywhere, to test materials

  std::vector<SceneLight> lights;
  std::vector<vk::DescriptorImageInfo> textures;
  std::unique_ptr<vgeu::VgeuBuffer> vertexBuffer;
  std::unique_ptr<vgeu::VgeuBuffer> indexBuffer;
  std::unique_ptr<vgeu::VgeuBuffer> objectBuffer;
  std::unique_ptr<vgeu::VgeuBuffer> materialBuffer;
  std::unique_ptr<vgeu::VgeuBuffer> lightBuffer;
  std::unique_ptr<AccelerationStructure> topLevel;
  uint32_t triangleCount = 0;

private:
  struct Mesh {
    uint32_t firstVertex, vertexCount;
    uint32_t firstIndex, indexCount;
  };

  void createCornellBox();
  void createRoom();
  void createSpheres();
  void createModels(bool onTable);
  void createLightTest();
  void createGlass();
  void createFurnace();

  uint32_t addMesh(const std::vector<SceneVertex>& meshVertices,
                   const std::vector<uint32_t>& meshIndices);
  uint32_t addQuad(glm::vec3 corner, glm::vec3 edge1, glm::vec3 edge2);
  uint32_t addSphere();  // radius 1
  uint32_t addBox();     // from -1 to 1
  void addObject(uint32_t mesh, const SceneMaterial& material,
                 const glm::mat4& transform = glm::mat4{1.f},
                 bool oneSided = false, int light = -1);
  // Shines to the side of cross(edge1, edge2).
  void addLight(glm::vec3 corner, glm::vec3 edge1, glm::vec3 edge2,
                glm::vec3 emission);
  void addModel(const std::string& file, float height, glm::vec3 position,
                float angle, SceneMaterial material,
                const glm::mat3& turn = glm::mat3{1.f});
  void upload();

  const vk::raii::PhysicalDevice& physicalDevice;
  const vk::raii::Device& device;
  VmaAllocator allocator;
  const vk::raii::Queue& queue;
  const vk::raii::CommandPool& commandPool;
  std::string assets;

  std::vector<SceneVertex> vertices;
  std::vector<uint32_t> indices;
  std::vector<Mesh> meshes;
  std::vector<SceneObject> objects;
  std::vector<SceneMaterial> materials;
  std::vector<AccelerationStructure::Instance> instances;
  std::vector<uint32_t> instanceMeshes;
  std::vector<std::unique_ptr<vgeu::glTF::Model>> models;  // own the textures
  std::vector<std::unique_ptr<AccelerationStructure>> bottomLevels;
};

}  // namespace vge
