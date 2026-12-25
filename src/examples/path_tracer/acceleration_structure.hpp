#pragma once

#include "vgeu_buffer.hpp"

// libs
#define GLM_FORCE_RADIANS
#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#include <Vulkan-Hpp/vulkan/vulkan.hpp>
#include <Vulkan-Hpp/vulkan/vulkan_raii.hpp>
#include <glm/glm.hpp>

// std
#include <memory>
#include <vector>

namespace vge {

vk::DeviceAddress getAddress(const vk::raii::Device& device,
                             const vgeu::VgeuBuffer& buffer);

// A tree of boxes over triangles or objects, which the GPU searches when it
// traces a ray. What is in it is up to the driver.
class AccelerationStructure {
public:
  // Bottom level: the triangles of one mesh, in its own coordinates. The
  // vertices start with their position.
  struct Mesh {
    vk::DeviceAddress vertices;
    vk::DeviceSize vertexStride;
    uint32_t vertexCount;
    vk::DeviceAddress indices;
    uint32_t triangleCount;
  };
  // Top level: where the meshes are in the world. Several instances can share
  // a mesh.
  struct Instance {
    glm::mat4 transform{1.f};
    const AccelerationStructure* mesh = nullptr;
    uint32_t index = 0;  // gl_InstanceCustomIndexEXT
    bool oneSided = false;
  };

  AccelerationStructure(const vk::raii::PhysicalDevice& physicalDevice,
                        const vk::raii::Device& device, VmaAllocator allocator,
                        const vk::raii::Queue& queue,
                        const vk::raii::CommandPool& commandPool,
                        const Mesh& mesh);
  AccelerationStructure(const vk::raii::PhysicalDevice& physicalDevice,
                        const vk::raii::Device& device, VmaAllocator allocator,
                        const vk::raii::Queue& queue,
                        const vk::raii::CommandPool& commandPool,
                        const std::vector<Instance>& instances);

  const vk::AccelerationStructureKHR& handle() const { return *structure; }
  vk::DeviceAddress address() const { return deviceAddress; }

private:
  void build(const vk::raii::PhysicalDevice& physicalDevice,
             const vk::raii::Device& device, VmaAllocator allocator,
             const vk::raii::Queue& queue,
             const vk::raii::CommandPool& commandPool,
             vk::AccelerationStructureTypeKHR type,
             const vk::AccelerationStructureGeometryKHR& geometry,
             uint32_t primitiveCount);

  // Before the structure, which is destroyed first.
  std::unique_ptr<vgeu::VgeuBuffer> buffer;
  vk::raii::AccelerationStructureKHR structure = nullptr;
  vk::DeviceAddress deviceAddress = 0;
};

}  // namespace vge
