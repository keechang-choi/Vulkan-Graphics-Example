#pragma once

// Short forms of the Vulkan objects that every pass of an example needs, so
// that the example shows what is special about it.

#include "vgeu_buffer.hpp"

// libs
#include <Vulkan-Hpp/vulkan/vulkan.hpp>
#include <Vulkan-Hpp/vulkan/vulkan_raii.hpp>

// std
#include <memory>
#include <string>
#include <vector>

namespace vgeu {

struct Binding {
  vk::DescriptorType type;
  vk::ShaderStageFlags stages;
  uint32_t count = 1;
};

// One descriptor set layout and setCount sets of it, usually one per frame in
// flight. The index of a binding in the list is its number in the shader.
class DescriptorTable {
public:
  DescriptorTable(const vk::raii::Device& device,
                  const std::vector<Binding>& bindings, uint32_t setCount);

  void write(uint32_t set, uint32_t binding,
             const vk::DescriptorBufferInfo& info);
  void write(uint32_t set, uint32_t binding,
             const vk::DescriptorImageInfo& info, uint32_t arrayElement = 0);
  // The same buffer or image in all sets
  void writeAll(uint32_t binding, const vk::DescriptorBufferInfo& info);
  void writeAll(uint32_t binding, const vk::DescriptorImageInfo& info,
                uint32_t arrayElement = 0);
  void write(uint32_t set, uint32_t binding,
             const vk::AccelerationStructureKHR& accelerationStructure);

  vk::DescriptorSetLayout layout() const { return *layout_; }
  vk::DescriptorSet operator[](uint32_t set) const { return *sets_[set]; }

private:
  const vk::raii::Device& device_;
  std::vector<Binding> bindings_;
  vk::raii::DescriptorSetLayout layout_ = nullptr;
  vk::raii::DescriptorPool pool_ = nullptr;
  std::vector<vk::raii::DescriptorSet> sets_;
};

vk::raii::PipelineLayout createPipelineLayout(
    const vk::raii::Device& device,
    const std::vector<vk::DescriptorSetLayout>& setLayouts,
    const std::vector<vk::PushConstantRange>& pushConstants = {});

struct GraphicsPipelineInfo {
  std::string vertexShader;    // path of the .spv file
  std::string fragmentShader;  // empty: only depth
  vk::PipelineLayout layout;
  vk::RenderPass renderPass;
  // nullptr: the vertex shader fetches or computes the vertices itself
  const vk::PipelineVertexInputStateCreateInfo* vertexInput = nullptr;
  vk::PrimitiveTopology topology = vk::PrimitiveTopology::eTriangleList;
  vk::CullModeFlags cullMode = vk::CullModeFlagBits::eNone;
  vk::SampleCountFlagBits samples = vk::SampleCountFlagBits::e1;
  bool depthTest = true;
  bool depthWrite = true;
  vk::CompareOp depthCompare = vk::CompareOp::eLessOrEqual;
  vk::FrontFace frontFace = vk::FrontFace::eCounterClockwise;
  bool stencilTest = false;
  vk::StencilOpState stencil;  // of both sides
  // More than viewport and scissor
  std::vector<vk::DynamicState> dynamicStates;
  float lineWidth = 1.f;  // others need the feature wideLines
  uint32_t colorAttachments = 1;
  // The same for all attachments
  vk::PipelineColorBlendAttachmentState blend = opaque();
  // Or one for each, which needs the feature independentBlend
  std::vector<vk::PipelineColorBlendAttachmentState> blends;
  // With several samples: alpha decides how many of them are covered.
  bool alphaToCoverage = false;
  // Runs the fragment shader for every sample. Needs sampleRateShading.
  bool sampleShading = false;

  static vk::PipelineColorBlendAttachmentState opaque();
  static vk::PipelineColorBlendAttachmentState noColor();
  static vk::PipelineColorBlendAttachmentState alphaBlend();
  static vk::PipelineColorBlendAttachmentState additive();
};

// Viewport and scissor are dynamic.
vk::raii::Pipeline createGraphicsPipeline(const vk::raii::Device& device,
                                          const vk::raii::PipelineCache& cache,
                                          const GraphicsPipelineInfo& info);

vk::raii::Pipeline createComputePipeline(const vk::raii::Device& device,
                                         const vk::raii::PipelineCache& cache,
                                         const std::string& shader,
                                         vk::PipelineLayout layout);

void setFullViewport(const vk::raii::CommandBuffer& cmd, vk::Extent2D extent);

// An image to draw into and to read afterwards
std::unique_ptr<VgeuImage> createTarget(
    const vk::raii::Device& device, VmaAllocator allocator, vk::Format format,
    vk::Extent2D extent, vk::ImageUsageFlags moreUsage = {},
    vk::SampleCountFlagBits samples = vk::SampleCountFlagBits::e1);

// Layout of the depth between the passes: can be tested and read
constexpr vk::ImageLayout kDepthReadLayout =
    vk::ImageLayout::eDepthStencilReadOnlyOptimal;

struct PassAttachment {
  vk::Format format;
  vk::AttachmentLoadOp load = vk::AttachmentLoadOp::eClear;
  vk::SampleCountFlagBits samples = vk::SampleCountFlagBits::e1;
  bool store = true;
};

// One subpass that draws into offscreen images. Shaders can read them when it
// ends. A load of eLoad goes on with what an earlier pass has left. The depth
// has the format eUndefined if there is none, and comes last in a framebuffer.
// With resolve, a picture with one sample per pixel for every color, they come
// after the colors.
vk::raii::RenderPass createOffscreenPass(
    const vk::raii::Device& device, const std::vector<PassAttachment>& colors,
    const PassAttachment& depth = {vk::Format::eUndefined},
    bool resolve = false);

vk::raii::Framebuffer createFramebuffer(
    const vk::raii::Device& device, const vk::raii::RenderPass& pass,
    const std::vector<const VgeuImage*>& images, vk::Extent2D extent);

// Written by the CPU, read by the GPU
std::unique_ptr<VgeuBuffer> createMappedBuffer(VmaAllocator allocator,
                                               vk::DeviceSize size,
                                               vk::BufferUsageFlags usage);
// Only for the GPU
std::unique_ptr<VgeuBuffer> createDeviceBuffer(VmaAllocator allocator,
                                               vk::DeviceSize size,
                                               vk::BufferUsageFlags usage);
// Only for the GPU, with a copy of the data in it
std::unique_ptr<VgeuBuffer> createDeviceBuffer(
    const vk::raii::Device& device, VmaAllocator allocator,
    const vk::raii::Queue& queue, const vk::raii::CommandPool& commandPool,
    const void* data, vk::DeviceSize size, vk::BufferUsageFlags usage);

void memoryBarrier(const vk::raii::CommandBuffer& cmd,
                   vk::PipelineStageFlags srcStage, vk::AccessFlags srcAccess,
                   vk::PipelineStageFlags dstStage, vk::AccessFlags dstAccess);

}  // namespace vgeu
