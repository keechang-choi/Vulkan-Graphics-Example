#include "realtime.hpp"

#include "vgeu_utils.hpp"

// std
#include <vector>

namespace vge {

Realtime::Realtime(const vk::raii::Device& device, VmaAllocator allocator,
                   const vk::raii::PipelineCache& cache,
                   const std::string& shaders,
                   vk::DescriptorSetLayout frameLayout)
    : device(device),
      allocator(allocator),
      descriptors(device,
                  std::vector<vgeu::Binding>(
                      kImages, {vk::DescriptorType::eStorageImage,
                                vk::ShaderStageFlagBits::eRaygenKHR |
                                    vk::ShaderStageFlagBits::eCompute}),
                  2) {
  pipelineLayout = vgeu::createPipelineLayout(
      device, {frameLayout, descriptors.layout()},
      {{vk::ShaderStageFlagBits::eCompute, 0, 2 * sizeof(uint32_t)}});
  const auto create = [&](const char* name) {
    return vgeu::createComputePipeline(device, cache, shaders + name,
                                       *pipelineLayout);
  };
  temporal = create("temporal.comp.spv");
  filter = create("filter.comp.spv");
  resolve = create("resolve.comp.spv");
}

void Realtime::resize(const vk::raii::Queue& queue,
                      const vk::raii::CommandPool& commandPool,
                      vk::Extent2D newExtent) {
  extent = newExtent;
  for (int i = 0; i < kImages; i++) {
    const vk::Format format = i == kGuide || i == kGuide2
                                  ? vk::Format::eR32G32B32A32Uint
                              : i == kShown ? vk::Format::eR32G32B32A32Sfloat
                                            : vk::Format::eR16G16B16A16Sfloat;
    images[i] = std::make_unique<vgeu::VgeuImage>(
        device, allocator, format, extent, vk::ImageTiling::eOptimal,
        vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eTransferSrc,
        vk::ImageLayout::eUndefined, VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT,
        vk::ImageAspectFlagBits::eColor, 1);
  }
  vgeu::oneTimeSubmit(
      device, commandPool, queue, [&](const vk::raii::CommandBuffer& cmd) {
        std::vector<vk::ImageMemoryBarrier> barriers;
        for (const auto& image : images) {
          barriers.emplace_back(
              vk::AccessFlags{}, vk::AccessFlagBits::eShaderWrite,
              vk::ImageLayout::eUndefined, vk::ImageLayout::eGeneral,
              VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
              image->getImage(),
              vk::ImageSubresourceRange{vk::ImageAspectFlagBits::eColor, 0, 1,
                                        0, 1});
        }
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTopOfPipe,
                            vk::PipelineStageFlagBits::eAllCommands, {},
                            nullptr, nullptr, barriers);
      });
  for (uint32_t set = 0; set < 2; set++) {
    for (int i = 0; i < kImages; i++) {
      int image = i;
      if (set == 1) {
        for (const int first : {kGuide, kHistory, kMoments, kSmooth}) {
          if (i == first) image = first + 1;
          if (i == first + 1) image = first;
        }
      }
      descriptors.write(
          set, i,
          vk::DescriptorImageInfo(nullptr, *images[image]->getImageView(),
                                  vk::ImageLayout::eGeneral));
    }
  }
}

void Realtime::record(const vk::raii::CommandBuffer& cmd,
                      vk::DescriptorSet frameSet, uint32_t iterations,
                      bool antialiasing, vk::QueryPool queries,
                      uint32_t firstQuery,
                      const std::function<void()>& afterFilter) const {
  using Stage = vk::PipelineStageFlagBits;
  using Access = vk::AccessFlagBits;
  const auto wait = [&](vk::PipelineStageFlags after) {
    vgeu::memoryBarrier(cmd, after, Access::eShaderWrite, Stage::eComputeShader,
                        Access::eShaderRead | Access::eShaderWrite);
  };
  const auto run = [&](const vk::raii::Pipeline& pipeline, uint32_t first,
                       uint32_t second) {
    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
    cmd.pushConstants<uint32_t>(
        *pipelineLayout, vk::ShaderStageFlagBits::eCompute, 0, {first, second});
    cmd.dispatch((extent.width + 7) / 8, (extent.height + 7) / 8, 1);
  };
  const auto bind = [&] {
    cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *pipelineLayout, 0,
                           {frameSet, set()}, nullptr);
  };
  bind();
  wait(Stage::eRayTracingShaderKHR | Stage::eComputeShader);
  run(temporal, 0, 0);
  cmd.writeTimestamp(Stage::eComputeShader, queries, firstQuery);
  for (uint32_t i = 0; i < iterations; i++) {
    wait(Stage::eComputeShader);
    run(filter, i, 0);
  }
  if (afterFilter) {
    afterFilter();
    bind();
  }
  cmd.writeTimestamp(Stage::eComputeShader, queries, firstQuery + 1);
  wait(Stage::eComputeShader);
  run(resolve, iterations, antialiasing ? 1 : 0);
  cmd.writeTimestamp(Stage::eComputeShader, queries, firstQuery + 2);
}

}  // namespace vge
