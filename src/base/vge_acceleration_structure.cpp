#include "vge_acceleration_structure.hpp"

#include "vgeu_build.hpp"
#include "vgeu_utils.hpp"

// std
#include <cstring>
#include <stdexcept>

namespace vge {

vk::DeviceAddress getAddress(const vk::raii::Device& device,
                             const vgeu::VgeuBuffer& buffer) {
  return device.getBufferAddress(
      vk::BufferDeviceAddressInfo(buffer.getBuffer()));
}

namespace {

vk::AccelerationStructureInstanceKHR toRecord(
    const AccelerationStructure::Instance& instance) {
  // Three rows of four numbers, glm has columns.
  vk::TransformMatrixKHR transform;
  for (int row = 0; row < 3; row++)
    for (int column = 0; column < 4; column++)
      transform.matrix[row][column] = instance.transform[column][row];
  vk::GeometryInstanceFlagsKHR flags;
  if (!instance.oneSided)
    flags |= vk::GeometryInstanceFlagBitsKHR::eTriangleFacingCullDisable;
  if (!instance.opaque)
    flags |= vk::GeometryInstanceFlagBitsKHR::eForceNoOpaque;
  vk::AccelerationStructureInstanceKHR record;
  record.transform = transform;
  record.instanceCustomIndex = instance.index;
  record.mask = instance.mask;
  record.flags = static_cast<VkGeometryInstanceFlagsKHR>(flags);
  record.accelerationStructureReference = instance.mesh->address();
  return record;
}

vk::AccelerationStructureGeometryKHR instanceGeometry(
    vk::DeviceAddress address) {
  const vk::AccelerationStructureGeometryInstancesDataKHR data(
      false, vk::DeviceOrHostAddressConstKHR(address));
  return vk::AccelerationStructureGeometryKHR(
      vk::GeometryTypeKHR::eInstances,
      vk::AccelerationStructureGeometryDataKHR(data));
}

constexpr vk::BufferUsageFlags kInstanceUsage =
    vk::BufferUsageFlagBits::eShaderDeviceAddress |
    vk::BufferUsageFlagBits::eAccelerationStructureBuildInputReadOnlyKHR;

}  // namespace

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
  const auto type = vk::AccelerationStructureTypeKHR::eBottomLevel;
  allocate(physicalDevice, device, allocator, type, geometry,
           mesh.triangleCount);
  vgeu::oneTimeSubmit(device, commandPool, queue,
                      [&](const vk::raii::CommandBuffer& cmd) {
                        build(cmd, type, geometry, mesh.triangleCount);
                      });
  scratch.reset();
}

AccelerationStructure::AccelerationStructure(
    const vk::raii::PhysicalDevice& physicalDevice,
    const vk::raii::Device& device, VmaAllocator allocator,
    const vk::raii::Queue& queue, const vk::raii::CommandPool& commandPool,
    const std::vector<Instance>& instances) {
  std::vector<vk::AccelerationStructureInstanceKHR> records;
  for (const Instance& instance : instances)
    records.push_back(toRecord(instance));
  const auto source = vgeu::createDeviceBuffer(
      device, allocator, queue, commandPool, records.data(),
      records.size() * sizeof(records[0]), kInstanceUsage);
  const auto geometry = instanceGeometry(getAddress(device, *source));
  const auto type = vk::AccelerationStructureTypeKHR::eTopLevel;
  const auto count = static_cast<uint32_t>(records.size());
  allocate(physicalDevice, device, allocator, type, geometry, count);
  vgeu::oneTimeSubmit(device, commandPool, queue,
                      [&](const vk::raii::CommandBuffer& cmd) {
                        build(cmd, type, geometry, count);
                      });
  scratch.reset();
}

AccelerationStructure::AccelerationStructure(
    const vk::raii::PhysicalDevice& physicalDevice,
    const vk::raii::Device& device, VmaAllocator allocator,
    uint32_t maxInstances)
    : maxInstances(maxInstances) {
  // An address has to be a multiple of 16.
  instanceBuffer = vgeu::createMappedBuffer(
      allocator,
      maxInstances * sizeof(vk::AccelerationStructureInstanceKHR) + 16,
      kInstanceUsage);
  instanceAddress = (getAddress(device, *instanceBuffer) + 15) / 16 * 16;
  allocate(physicalDevice, device, allocator,
           vk::AccelerationStructureTypeKHR::eTopLevel,
           instanceGeometry(instanceAddress), maxInstances);
  instanceOffset = instanceAddress - getAddress(device, *instanceBuffer);
}

void AccelerationStructure::rebuild(const vk::raii::CommandBuffer& cmd,
                                    const std::vector<Instance>& instances) {
  if (instances.size() > maxInstances)
    throw std::runtime_error("too many instances in an acceleration structure");
  auto* records = reinterpret_cast<vk::AccelerationStructureInstanceKHR*>(
      static_cast<uint8_t*>(instanceBuffer->getMappedData()) + instanceOffset);
  for (size_t i = 0; i < instances.size(); i++)
    records[i] = toRecord(instances[i]);
  build(cmd, vk::AccelerationStructureTypeKHR::eTopLevel,
        instanceGeometry(instanceAddress),
        static_cast<uint32_t>(instances.size()));
}

void AccelerationStructure::allocate(
    const vk::raii::PhysicalDevice& physicalDevice,
    const vk::raii::Device& device, VmaAllocator allocator,
    vk::AccelerationStructureTypeKHR type,
    const vk::AccelerationStructureGeometryKHR& geometry,
    uint32_t primitiveCount) {
  // How much memory does it need?
  vk::AccelerationStructureBuildGeometryInfoKHR info(
      type, vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastTrace,
      vk::BuildAccelerationStructureModeKHR::eBuild);
  info.setGeometries(geometry);
  const vk::AccelerationStructureBuildSizesInfoKHR sizes =
      device.getAccelerationStructureBuildSizesKHR(
          vk::AccelerationStructureBuildTypeKHR::eDevice, info, primitiveCount);

  // The structure lives in a buffer. Building it needs more memory, only for
  // the moment.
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
  scratch = vgeu::createDeviceBuffer(
      allocator, sizes.buildScratchSize + alignment,
      vk::BufferUsageFlagBits::eStorageBuffer |
          vk::BufferUsageFlagBits::eShaderDeviceAddress);
  scratchAddress =
      (getAddress(device, *scratch) + alignment - 1) / alignment * alignment;
  deviceAddress = device.getAccelerationStructureAddressKHR(
      vk::AccelerationStructureDeviceAddressInfoKHR(*structure));
}

void AccelerationStructure::build(
    const vk::raii::CommandBuffer& cmd, vk::AccelerationStructureTypeKHR type,
    const vk::AccelerationStructureGeometryKHR& geometry,
    uint32_t primitiveCount) const {
  vk::AccelerationStructureBuildGeometryInfoKHR info(
      type, vk::BuildAccelerationStructureFlagBitsKHR::ePreferFastTrace,
      vk::BuildAccelerationStructureModeKHR::eBuild);
  info.setGeometries(geometry);
  info.dstAccelerationStructure = *structure;
  info.scratchData = vk::DeviceOrHostAddressKHR(scratchAddress);
  const vk::AccelerationStructureBuildRangeInfoKHR range(primitiveCount, 0, 0,
                                                         0);
  cmd.buildAccelerationStructuresKHR(info, &range);
}

}  // namespace vge
