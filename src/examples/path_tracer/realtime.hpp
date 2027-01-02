#pragma once

#include "vgeu_build.hpp"

// std
#include <array>
#include <functional>
#include <memory>
#include <string>

namespace vge {

// Turns one path per pixel into a picture without noise: average over time,
// average over neighbors, and smooth edges. The shaders explain how.
class Realtime {
public:
  Realtime(const vk::raii::Device& device, VmaAllocator allocator,
           const vk::raii::PipelineCache& cache, const std::string& shaders,
           vk::DescriptorSetLayout frameLayout);

  void resize(const vk::raii::Queue& queue,
              const vk::raii::CommandPool& commandPool, vk::Extent2D extent);
  // Every frame, before the rays: what was new is now the frame before.
  void nextFrame() { parity = 1 - parity; }

  // Writes a timestamp after each of the three steps, from firstQuery on.
  // afterFilter: more to do with the results of its passes
  void record(const vk::raii::CommandBuffer& cmd, vk::DescriptorSet frameSet,
              uint32_t iterations, bool antialiasing, vk::QueryPool queries,
              uint32_t firstQuery,
              const std::function<void()>& afterFilter = nullptr) const;

  vk::DescriptorSetLayout layout() const { return descriptors.layout(); }
  vk::DescriptorSet set() const { return descriptors[parity]; }
  const vgeu::VgeuImage& result() const { return *images[kShown]; }

private:
  enum Image {
    kNoisy,
    kColor,
    kDirect,
    kGuide,
    kGuide2,
    kHistory,
    kHistory2,
    kMoments,
    kMoments2,
    kWorkA,
    kWorkB,
    kSmooth,
    kSmooth2,
    kShown,
    kImages
  };

  const vk::raii::Device& device;
  VmaAllocator allocator;
  vk::Extent2D extent;
  uint32_t parity = 0;
  std::array<std::unique_ptr<vgeu::VgeuImage>, kImages> images;
  // Two sets: the pictures of this frame and those of the one before change
  // places.
  vgeu::DescriptorTable descriptors;
  vk::raii::PipelineLayout pipelineLayout = nullptr;
  vk::raii::Pipeline temporal = nullptr;
  vk::raii::Pipeline filter = nullptr;
  vk::raii::Pipeline resolve = nullptr;
};

}  // namespace vge
