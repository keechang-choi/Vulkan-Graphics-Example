#pragma once

#include "vgeu_build.hpp"

// std
#include <memory>
#include <string>

namespace vge {

// Step 9: two small networks that learn while the picture is drawn. One knows
// how much light places get from other surfaces, so that paths can end early.
// The other chooses for each pixel how far to average. networks.slang explains
// how.
class Networks {
public:
  // What the rays write, see learned.glsl
  static constexpr uint32_t kCacheLessons = 8192;
  static constexpr uint32_t kFilterLessons = 4096;
  static constexpr uint32_t kLessons = kCacheLessons + kFilterLessons;
  static constexpr uint32_t kFilterPasses = 5;  // the network knows these

  struct Settings {
    bool cache = false;
    bool filter = false;
    bool moving = false;
    float limit = 0.f;  // largest brightness of a sample
  };

  // Without slangc there are no shaders, and some GPUs cannot add floats of
  // many threads.
  static bool hasShaders(const std::string& slangShaders);

  // shaders: of Slang. Without them only small buffers are made, as the other
  // shaders refer to them.
  Networks(const vk::raii::Device& device, VmaAllocator allocator,
           const vk::raii::Queue& queue,
           const vk::raii::CommandPool& commandPool,
           const vk::raii::PipelineCache& cache, const std::string& shaders,
           vk::DescriptorSetLayout pictures, bool available);

  // full: for every pixel, otherwise as small as possible
  void resize(vk::Extent2D extent, bool full,
              const vk::DescriptorImageInfo& accumulated);

  // After the rays of the lessons, also if only the filter learns
  void learnCache(const vk::raii::CommandBuffer& cmd, vk::DescriptorSet set,
                  const Settings& settings);
  // After the rays of the pixels: adds what the cache says
  void answer(const vk::raii::CommandBuffer& cmd, vk::DescriptorSet set,
              const Settings& settings);
  // After the passes of the filter
  void chooseFilter(const vk::raii::CommandBuffer& cmd, vk::DescriptorSet set,
                    const Settings& settings);

  // Compares the derivatives with differences, for the last lessons. Returns
  // how many of them are wrong.
  int checkGradients(vk::DescriptorSet set, const Settings& settings);

  vgeu::VgeuBuffer& asks() { return *askBuffer; }
  vgeu::VgeuBuffer& lessons() { return *lessonBuffer; }
  vgeu::VgeuBuffer& levels() { return *levelBuffer; }
  bool available() const { return available_; }
  int cacheSteps() const { return cacheStep; }

private:
  struct Constants;  // of networks.slang
  Constants constants(const Settings& settings) const;
  void dispatch(const vk::raii::CommandBuffer& cmd,
                const vk::raii::Pipeline& pipeline, const Constants& values,
                uint32_t x, uint32_t y = 1) const;
  void bind(const vk::raii::CommandBuffer& cmd, vk::DescriptorSet set) const;
  void adam(const vk::raii::CommandBuffer& cmd, Constants values, int first,
            int count, int step, float rate) const;
  int checkPart(vk::DescriptorSet set, const Constants& values, bool cache);

  const vk::raii::Device& device;
  VmaAllocator allocator;
  const vk::raii::Queue& queue;
  const vk::raii::CommandPool& commandPool;
  bool available_;
  vk::Extent2D extent;
  int cacheStep = 0;
  int filterStep = 0;

  std::unique_ptr<vgeu::VgeuBuffer> parameters, gradients, adamMoments;
  std::unique_ptr<vgeu::VgeuBuffer> askBuffer, lessonBuffer, levelBuffer;
  std::unique_ptr<vgeu::VgeuBuffer> errors, checked;
  vgeu::DescriptorTable descriptors;
  vk::raii::PipelineLayout pipelineLayout = nullptr;
  vk::raii::Pipeline finish = nullptr;
  vk::raii::Pipeline learnLight = nullptr;
  vk::raii::Pipeline learnFilter = nullptr;
  vk::raii::Pipeline optimize = nullptr;
  vk::raii::Pipeline giveAnswer = nullptr;
  vk::raii::Pipeline choose = nullptr;
  vk::raii::Pipeline checkCache = nullptr;
  vk::raii::Pipeline checkFilter = nullptr;
};

}  // namespace vge
