#pragma once

// Sorts numbers on the GPU, together with one value for each: a radix sort,
// see shaders/common/sort.glsl. Equal keys keep their order.

#include "vgeu_build.hpp"

// std
#include <memory>
#include <string>
#include <vector>

namespace vgeu {

class GpuSort {
public:
  // shaders: directory of the compiled GLSL shaders
  GpuSort(const vk::raii::Device& device, VmaAllocator allocator,
          const vk::raii::PipelineCache& cache, const std::string& shaders,
          uint32_t capacity);

  // Filled before record(), which overwrites them
  const VgeuBuffer& keys() const { return *keyBuffers[0]; }
  const VgeuBuffer& values() const { return *valueBuffers[0]; }
  // Smallest key first. Only the lowest bits of the keys may be other than 0.
  // The results can be read by the vertex shader and by compute shaders.
  void record(const vk::raii::CommandBuffer& cmd, uint32_t count,
              uint32_t bits) const;
  // Where the results are after a sort with so many bits
  const VgeuBuffer& sortedKeys(uint32_t bits) const {
    return *keyBuffers[passes(bits) % 2];
  }
  const VgeuBuffer& sortedValues(uint32_t bits) const {
    return *valueBuffers[passes(bits) % 2];
  }

private:
  static constexpr uint32_t kBlock = 256, kDigits = 16, kBits = 4;
  static uint32_t passes(uint32_t bits) { return (bits + kBits - 1) / kBits; }

  std::unique_ptr<VgeuBuffer> keyBuffers[2], valueBuffers[2], counters;
  std::unique_ptr<DescriptorTable> table;  // set 0 reads buffers 0, set 1 the
                                           // other ones
  vk::raii::PipelineLayout layout = nullptr;
  vk::raii::Pipeline count_ = nullptr, reduce = nullptr, scan = nullptr,
                     scatter = nullptr;
};

}  // namespace vgeu
