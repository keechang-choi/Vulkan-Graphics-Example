#include "acceleration_structure.hpp"

#include "vgeu_build.hpp"
#include "vgeu_utils.hpp"

// std
#include <cstring>

namespace vge {

vk::DeviceAddress getAddress(const vk::raii::Device& device,
                             const vgeu::VgeuBuffer& buffer) {
  return device.getBufferAddress(
      vk::BufferDeviceAddressInfo(buffer.getBuffer()));
}

AccelerationStructure::AccelerationStructure(
    const vk::raii::PhysicalDevice& physicalDevice,
    const vk::raii::Device& device, VmaAllocator allocator,
    const vk::raii::Queue& queue, const vk::raii::CommandPool& commandPool,
    const Mesh& mesh) {
  const vk::AccelerationStructureGeometryTrianglesDataKHR triangles(
      vk::Format::eR32G32B32Sfloat,
      vk::DeviceOrHostAddressConstKHR(mesh.vertices), mesh.vertexStride,
      mesh.vertexCount - 1, vk::IndexType::eUint32,
      vk::DeviceOrHostAddressConstKHR(mesh.indices));
  // Opaque: no any hit shader has to decide whether a hit counts.
  const vk::AccelerationStructureGeometryKHR geometry(
      vk::GeometryTypeKHR::eTriangles,
      vk::AccelerationStructureGeometryDataKHR(triangles),
      vk::GeometryFlagBitsKHR::eOpaque);
  build(physicalDevice, device, allocator, queue, commandPool,
        vk::AccelerationStructureTypeKHR::eBottomLevel, geometry,
        mesh.triangleCount);
}

AccelerationStructure::AccelerationStructure(
    const vk::raii::PhysicalDevice& physicalDevice,
    const vk::raii::Device& device, VmaAllocator allocator,
    const vk::raii::Queue& queue, const vk::raii::CommandPool& commandPool,
    const std::vector<Instance>& instances) {
  std::vector<vk::AccelerationStructureInstanceKHR> records;
  for (const Instance& instance : instances) {
    // Three rows of four numbers, glm has columns.
    vk::TransformMatrixKHR transform;
    for (int row = 0; row < 3; row++)
      for (int column = 0; column < 4; column++)
        transform.matrix[row][column] = instance.transform[column][row];
    vk::AccelerationStructureInstanceKHR record;
    record.transform = transform;
    record.instanceCustomIndex = instance.index;
    record.mask = 0xff;
    record.flags = static_cast<VkGeometryInstanceFlagsKHR>(
        instance.oneSided
            ? vk::GeometryInstanceFlagsKHR{}
            : vk::GeometryInstanceFlagBitsKHR::eTriangleFacingCullDisable);
    record.accelerationStructureReference = instance.mesh->address();
    records.push_back(record);
  }
  const auto instanceBuffer = vgeu::createDeviceBuffer(
      device, allocator, queue, commandPool, records.data(),
      records.size() * sizeof(records[0]),
      vk::BufferUsageFlagBits::eShaderDeviceAddress |
          vk::BufferUsageFlagBits::eAccelerationStructureBuildInputReadOnlyKHR);

  const vk::AccelerationStructureGeometryInstancesDataKHR data(
      false,
      vk::DeviceOrHostAddressConstKHR(getAddress(device, *instanceBuffer)));
  const vk::AccelerationStructureGeometryKHR geometry(
      vk::GeometryTypeKHR::eInstances,
      vk::AccelerationStructureGeometryDataKHR(data));
  build(physicalDevice, device, allocator, queue, commandPool,
        vk::AccelerationStructureTypeKHR::eTopLevel, geometry,
        static_cast<uint32_t>(records.size()));
}

void AccelerationStructure::build(
    const vk::raii::PhysicalDevice& physicalDevice,
    const vk::raii::Device& device, VmaAllocator allocator,
    const vk::raii::Queue& queue, const vk::raii::CommandPool& commandPool,
    vk::AccelerationStructureTypeKHR type,
    const vk::AccelerationStructureGeometryKHR& geometry,
    uint32_t primitiveCount) {
  // 1. How much memory does it need?
  vk::AccelerationStructureBuildGeometryInfoKHR info(
      type, vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastTrace,
      vk::BuildAccelerationStructureModeKHR::eBuild);
  info.setGeometries(geometry);
  const vk::AccelerationStructureBuildSizesInfoKHR sizes =
      device.getAccelerationStructureBuildSizesKHR(
          vk::AccelerationStructureBuildTypeKHR::eDevice, info, primitiveCount);

  // 2. The structure lives in a buffer. Building it needs more memory, only
  // for the moment.
  buffer = vgeu::createDeviceBuffer(
      allocator, sizes.accelerationStructureSize,
      vk::BufferUsageFlagBits::eAccelerationStructureStorageKHR |
          vk::BufferUsageFlagBits::eShaderDeviceAddress);
  structure = vk::raii::AccelerationStructureKHR(
      device,
      vk::AccelerationStructureCreateInfoKHR(
          {}, buffer->getBuffer(), 0, sizes.accelerationStructureSize, type));
  const vk::DeviceSize alignment =
      physicalDevice
          .getProperties2<
              vk::PhysicalDeviceProperties2,
              vk::PhysicalDeviceAccelerationStructurePropertiesKHR>()
          .get<vk::PhysicalDeviceAccelerationStructurePropertiesKHR>()
          .minAccelerationStructureScratchOffsetAlignment;
  const auto scratch = vgeu::createDeviceBuffer(
      allocator, sizes.buildScratchSize + alignment,
      vk::BufferUsageFlagBits::eStorageBuffer |
          vk::BufferUsageFlagBits::eShaderDeviceAddress);
  const vk::DeviceAddress scratchAddress =
      (getAddress(device, *scratch) + alignment - 1) / alignment * alignment;

  // 3. The GPU builds it.
  info.dstAccelerationStructure = *structure;
  info.scratchData = vk::DeviceOrHostAddressKHR(scratchAddress);
  const vk::AccelerationStructureBuildRangeInfoKHR range(primitiveCount, 0, 0,
                                                         0);
  vgeu::oneTimeSubmit(device, commandPool, queue,
                      [&](const vk::raii::CommandBuffer& cmd) {
                        cmd.buildAccelerationStructuresKHR(info, &range);
                      });
  deviceAddress = device.getAccelerationStructureAddressKHR(
      vk::AccelerationStructureDeviceAddressInfoKHR(*structure));
}

}  // namespace vge
