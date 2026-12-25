#include "vgeu_build.hpp"

#include "vgeu_utils.hpp"

// std
#include <cstring>

namespace vgeu {

DescriptorTable::DescriptorTable(const vk::raii::Device& device,
                                 const std::vector<Binding>& bindings,
                                 uint32_t setCount)
    : device_(device), bindings_(bindings) {
  std::vector<vk::DescriptorSetLayoutBinding> layoutBindings;
  std::vector<vk::DescriptorPoolSize> poolSizes;
  for (uint32_t i = 0; i < bindings.size(); i++) {
    layoutBindings.emplace_back(i, bindings[i].type, bindings[i].count,
                                bindings[i].stages);
    poolSizes.emplace_back(bindings[i].type, bindings[i].count * setCount);
  }
  layout_ = vk::raii::DescriptorSetLayout(
      device, vk::DescriptorSetLayoutCreateInfo({}, layoutBindings));
  pool_ = vk::raii::DescriptorPool(
      device, vk::DescriptorPoolCreateInfo(
                  vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
                  setCount, poolSizes));
  const std::vector<vk::DescriptorSetLayout> layouts(setCount, *layout_);
  sets_ = vk::raii::DescriptorSets(
      device, vk::DescriptorSetAllocateInfo(*pool_, layouts));
}

void DescriptorTable::write(uint32_t set, uint32_t binding,
                            const vk::DescriptorBufferInfo& info) {
  device_.updateDescriptorSets(
      vk::WriteDescriptorSet(*sets_[set], binding, 0, bindings_[binding].type,
                             nullptr, info),
      nullptr);
}

void DescriptorTable::write(uint32_t set, uint32_t binding,
                            const vk::DescriptorImageInfo& info,
                            uint32_t arrayElement) {
  device_.updateDescriptorSets(
      vk::WriteDescriptorSet(*sets_[set], binding, arrayElement,
                             bindings_[binding].type, info),
      nullptr);
}

void DescriptorTable::write(
    uint32_t set, uint32_t binding,
    const vk::AccelerationStructureKHR& accelerationStructure) {
  vk::WriteDescriptorSetAccelerationStructureKHR info(accelerationStructure);
  vk::WriteDescriptorSet write(*sets_[set], binding, 0, 1,
                               bindings_[binding].type);
  write.pNext = &info;
  device_.updateDescriptorSets(write, nullptr);
}

void DescriptorTable::writeAll(uint32_t binding,
                               const vk::DescriptorBufferInfo& info) {
  for (uint32_t i = 0; i < sets_.size(); i++) write(i, binding, info);
}

void DescriptorTable::writeAll(uint32_t binding,
                               const vk::DescriptorImageInfo& info,
                               uint32_t arrayElement) {
  for (uint32_t i = 0; i < sets_.size(); i++)
    write(i, binding, info, arrayElement);
}

vk::raii::PipelineLayout createPipelineLayout(
    const vk::raii::Device& device,
    const std::vector<vk::DescriptorSetLayout>& setLayouts,
    const std::vector<vk::PushConstantRange>& pushConstants) {
  return vk::raii::PipelineLayout(
      device, vk::PipelineLayoutCreateInfo({}, setLayouts, pushConstants));
}

namespace {
constexpr vk::ColorComponentFlags kAllColors =
    vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
    vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA;
}  // namespace

vk::PipelineColorBlendAttachmentState GraphicsPipelineInfo::opaque() {
  vk::PipelineColorBlendAttachmentState state;
  state.colorWriteMask = kAllColors;
  return state;
}

vk::PipelineColorBlendAttachmentState GraphicsPipelineInfo::noColor() {
  return {};
}

vk::PipelineColorBlendAttachmentState GraphicsPipelineInfo::alphaBlend() {
  return {true,
          vk::BlendFactor::eSrcAlpha,
          vk::BlendFactor::eOneMinusSrcAlpha,
          vk::BlendOp::eAdd,
          vk::BlendFactor::eOne,
          vk::BlendFactor::eOneMinusSrcAlpha,
          vk::BlendOp::eAdd,
          kAllColors};
}

vk::PipelineColorBlendAttachmentState GraphicsPipelineInfo::additive() {
  return {true,
          vk::BlendFactor::eOne,
          vk::BlendFactor::eOne,
          vk::BlendOp::eAdd,
          vk::BlendFactor::eOne,
          vk::BlendFactor::eOne,
          vk::BlendOp::eAdd,
          kAllColors};
}

vk::raii::Pipeline createGraphicsPipeline(const vk::raii::Device& device,
                                          const vk::raii::PipelineCache& cache,
                                          const GraphicsPipelineInfo& info) {
  auto vertexCode = readFile(info.vertexShader);
  vk::raii::ShaderModule vertexModule = createShaderModule(device, vertexCode);
  vk::raii::ShaderModule fragmentModule = nullptr;
  std::vector<vk::PipelineShaderStageCreateInfo> stages{
      {{}, vk::ShaderStageFlagBits::eVertex, *vertexModule, "main"}};
  if (!info.fragmentShader.empty()) {
    auto fragmentCode = readFile(info.fragmentShader);
    fragmentModule = createShaderModule(device, fragmentCode);
    stages.emplace_back(vk::PipelineShaderStageCreateFlags(),
                        vk::ShaderStageFlagBits::eFragment, *fragmentModule,
                        "main");
  }

  const vk::PipelineVertexInputStateCreateInfo noVertexInput;
  const vk::PipelineInputAssemblyStateCreateInfo inputAssembly({},
                                                               info.topology);
  const vk::PipelineViewportStateCreateInfo viewport({}, 1, nullptr, 1,
                                                     nullptr);
  vk::PipelineRasterizationStateCreateInfo rasterization;
  rasterization.cullMode = info.cullMode;
  rasterization.frontFace = info.frontFace;
  rasterization.lineWidth = info.lineWidth;
  const vk::PipelineMultisampleStateCreateInfo multisample({}, info.samples);
  const vk::PipelineDepthStencilStateCreateInfo depthStencil(
      {}, info.depthTest, info.depthWrite, info.depthCompare, false,
      info.stencilTest, info.stencil, info.stencil);
  const std::vector<vk::PipelineColorBlendAttachmentState> blends(
      info.colorAttachments, info.blend);
  const vk::PipelineColorBlendStateCreateInfo colorBlend(
      {}, false, vk::LogicOp::eNoOp, blends);
  std::vector<vk::DynamicState> dynamicStates{vk::DynamicState::eViewport,
                                              vk::DynamicState::eScissor};
  dynamicStates.insert(dynamicStates.end(), info.dynamicStates.begin(),
                       info.dynamicStates.end());
  const vk::PipelineDynamicStateCreateInfo dynamic({}, dynamicStates);

  return vk::raii::Pipeline(
      device, cache,
      vk::GraphicsPipelineCreateInfo(
          {}, stages, info.vertexInput ? info.vertexInput : &noVertexInput,
          &inputAssembly, nullptr, &viewport, &rasterization, &multisample,
          &depthStencil, &colorBlend, &dynamic, info.layout, info.renderPass));
}

vk::raii::Pipeline createComputePipeline(const vk::raii::Device& device,
                                         const vk::raii::PipelineCache& cache,
                                         const std::string& shader,
                                         vk::PipelineLayout layout) {
  auto code = readFile(shader);
  vk::raii::ShaderModule module = createShaderModule(device, code);
  return vk::raii::Pipeline(
      device, cache,
      vk::ComputePipelineCreateInfo(
          {}, {{}, vk::ShaderStageFlagBits::eCompute, *module, "main"},
          layout));
}

void setFullViewport(const vk::raii::CommandBuffer& cmd, vk::Extent2D extent) {
  cmd.setViewport(0, vk::Viewport(0.f, 0.f, static_cast<float>(extent.width),
                                  static_cast<float>(extent.height), 0.f, 1.f));
  cmd.setScissor(0, vk::Rect2D({0, 0}, extent));
}

std::unique_ptr<VgeuBuffer> createMappedBuffer(VmaAllocator allocator,
                                               vk::DeviceSize size,
                                               vk::BufferUsageFlags usage) {
  return std::make_unique<VgeuBuffer>(
      allocator, size, 1, usage, VMA_MEMORY_USAGE_AUTO,
      VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
          VMA_ALLOCATION_CREATE_MAPPED_BIT);
}

std::unique_ptr<VgeuBuffer> createDeviceBuffer(VmaAllocator allocator,
                                               vk::DeviceSize size,
                                               vk::BufferUsageFlags usage) {
  return std::make_unique<VgeuBuffer>(allocator, size, 1, usage,
                                      VMA_MEMORY_USAGE_AUTO, 0);
}

std::unique_ptr<VgeuBuffer> createDeviceBuffer(
    const vk::raii::Device& device, VmaAllocator allocator,
    const vk::raii::Queue& queue, const vk::raii::CommandPool& commandPool,
    const void* data, vk::DeviceSize size, vk::BufferUsageFlags usage) {
  auto staging = createMappedBuffer(allocator, size,
                                    vk::BufferUsageFlagBits::eTransferSrc);
  std::memcpy(staging->getMappedData(), data, size);
  auto buffer = createDeviceBuffer(
      allocator, size, usage | vk::BufferUsageFlagBits::eTransferDst);
  oneTimeSubmit(device, commandPool, queue,
                [&](const vk::raii::CommandBuffer& cmd) {
                  cmd.copyBuffer(staging->getBuffer(), buffer->getBuffer(),
                                 vk::BufferCopy(0, 0, size));
                });
  return buffer;
}

void memoryBarrier(const vk::raii::CommandBuffer& cmd,
                   vk::PipelineStageFlags srcStage, vk::AccessFlags srcAccess,
                   vk::PipelineStageFlags dstStage, vk::AccessFlags dstAccess) {
  cmd.pipelineBarrier(srcStage, dstStage, {},
                      vk::MemoryBarrier(srcAccess, dstAccess), nullptr,
                      nullptr);
}

}  // namespace vgeu
