#include "vgeu_build.hpp"

#include "vgeu_utils.hpp"

// std
#include <array>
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
  vk::PipelineMultisampleStateCreateInfo multisample({}, info.samples);
  multisample.alphaToCoverageEnable = info.alphaToCoverage;
  multisample.sampleShadingEnable = info.sampleShading;
  multisample.minSampleShading = 1.f;
  const vk::PipelineDepthStencilStateCreateInfo depthStencil(
      {}, info.depthTest, info.depthWrite, info.depthCompare, false,
      info.stencilTest, info.stencil, info.stencil);
  std::vector<vk::PipelineColorBlendAttachmentState> blends = info.blends;
  if (blends.empty()) blends.assign(info.colorAttachments, info.blend);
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

namespace {
bool isDepth(vk::Format format) {
  return format == vk::Format::eD32Sfloat || format == vk::Format::eD16Unorm ||
         format == vk::Format::eD24UnormS8Uint ||
         format == vk::Format::eD32SfloatS8Uint;
}
}  // namespace

std::unique_ptr<VgeuImage> createTarget(const vk::raii::Device& device,
                                        VmaAllocator allocator,
                                        vk::Format format, vk::Extent2D extent,
                                        vk::ImageUsageFlags moreUsage,
                                        vk::SampleCountFlagBits samples) {
  const bool depth = isDepth(format);
  return std::make_unique<VgeuImage>(
      device, allocator, format, extent, vk::ImageTiling::eOptimal,
      vk::ImageUsageFlagBits::eSampled | moreUsage |
          (depth ? vk::ImageUsageFlagBits::eDepthStencilAttachment
                 : vk::ImageUsageFlagBits::eColorAttachment),
      vk::ImageLayout::eUndefined, VMA_MEMORY_USAGE_AUTO,
      VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT,
      depth ? vk::ImageAspectFlagBits::eDepth : vk::ImageAspectFlagBits::eColor,
      1, samples);
}

vk::raii::RenderPass createOffscreenPass(
    const vk::raii::Device& device, const std::vector<PassAttachment>& colors,
    const PassAttachment& depth, bool resolve) {
  const bool hasDepth = depth.format != vk::Format::eUndefined;
  const auto read = vk::ImageLayout::eShaderReadOnlyOptimal;
  std::vector<vk::AttachmentDescription> attachments;
  const auto add = [&](const PassAttachment& a, vk::ImageLayout between) {
    const bool goesOn = a.load == vk::AttachmentLoadOp::eLoad;
    attachments.emplace_back(
        vk::AttachmentDescriptionFlags(), a.format, a.samples, a.load,
        a.store ? vk::AttachmentStoreOp::eStore
                : vk::AttachmentStoreOp::eDontCare,
        vk::AttachmentLoadOp::eDontCare, vk::AttachmentStoreOp::eDontCare,
        goesOn ? between : vk::ImageLayout::eUndefined, between);
    return static_cast<uint32_t>(attachments.size() - 1);
  };
  std::vector<vk::AttachmentReference> colorReferences, resolveReferences;
  const auto drawing = vk::ImageLayout::eColorAttachmentOptimal;
  for (const PassAttachment& color : colors)
    colorReferences.emplace_back(add(color, read), drawing);
  if (resolve) {
    for (const PassAttachment& color : colors)
      resolveReferences.emplace_back(
          add({color.format, vk::AttachmentLoadOp::eDontCare}, read), drawing);
  }
  vk::AttachmentReference depthReference;
  if (hasDepth) {
    depthReference = vk::AttachmentReference(
        add(depth, kDepthReadLayout),
        vk::ImageLayout::eDepthStencilAttachmentOptimal);
  }
  const vk::SubpassDescription subpass({}, vk::PipelineBindPoint::eGraphics, {},
                                       colorReferences, resolveReferences,
                                       hasDepth ? &depthReference : nullptr);
  using Stage = vk::PipelineStageFlagBits;
  using Access = vk::AccessFlagBits;
  const auto output = Stage::eColorAttachmentOutput |
                      Stage::eEarlyFragmentTests | Stage::eLateFragmentTests;
  const auto readers = Stage::eFragmentShader | Stage::eComputeShader;
  const auto writes =
      Access::eColorAttachmentWrite | Access::eDepthStencilAttachmentWrite;
  const auto reads =
      Access::eColorAttachmentRead | Access::eDepthStencilAttachmentRead;
  const std::array<vk::SubpassDependency, 2> dependencies{
      vk::SubpassDependency(VK_SUBPASS_EXTERNAL, 0, output | readers,
                            output | readers, writes | Access::eShaderWrite,
                            writes | reads | Access::eShaderRead),
      vk::SubpassDependency(0, VK_SUBPASS_EXTERNAL, output, output | readers,
                            writes, writes | reads | Access::eShaderRead)};
  return vk::raii::RenderPass(
      device, vk::RenderPassCreateInfo({}, attachments, subpass, dependencies));
}

vk::raii::Framebuffer createFramebuffer(
    const vk::raii::Device& device, const vk::raii::RenderPass& pass,
    const std::vector<const VgeuImage*>& images, vk::Extent2D extent) {
  std::vector<vk::ImageView> views;
  for (const VgeuImage* image : images) views.push_back(*image->getImageView());
  return vk::raii::Framebuffer(
      device, vk::FramebufferCreateInfo({}, *pass, views, extent.width,
                                        extent.height, 1));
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
