#include "vgeu_sort.hpp"

// std
#include <algorithm>
#include <utility>

namespace vgeu {

namespace {
struct Constants {
  uint32_t count, shift, level, parent;
};

uint32_t blocksOf(uint32_t count, uint32_t block) {
  return (count + block - 1) / block;
}
}  // namespace

GpuSort::GpuSort(const vk::raii::Device& device, VmaAllocator allocator,
                 const vk::raii::PipelineCache& cache,
                 const std::string& shaders, uint32_t capacity) {
  using Usage = vk::BufferUsageFlagBits;
  const vk::BufferUsageFlags usage =
      Usage::eStorageBuffer | Usage::eTransferSrc | Usage::eTransferDst;
  capacity = std::max(capacity, 1u);
  for (int i = 0; i < 2; i++) {
    keyBuffers[i] = createDeviceBuffer(allocator, capacity * 4ull, usage);
    valueBuffers[i] = createDeviceBuffer(allocator, capacity * 4ull, usage);
  }
  uint32_t size = 0;
  for (uint32_t n = kDigits * blocksOf(capacity, kBlock);;
       n = blocksOf(n, kBlock)) {
    size += n;
    if (n <= kBlock) break;
  }
  counters = createDeviceBuffer(allocator, size * 4ull, usage);

  table = std::make_unique<DescriptorTable>(
      device,
      std::vector<Binding>(5, {vk::DescriptorType::eStorageBuffer,
                               vk::ShaderStageFlagBits::eCompute}),
      2);
  for (uint32_t set = 0; set < 2; set++) {
    table->write(set, 0, keyBuffers[set]->descriptorInfo());
    table->write(set, 1, valueBuffers[set]->descriptorInfo());
    table->write(set, 2, keyBuffers[1 - set]->descriptorInfo());
    table->write(set, 3, valueBuffers[1 - set]->descriptorInfo());
    table->write(set, 4, counters->descriptorInfo());
  }
  layout = createPipelineLayout(
      device, {table->layout()},
      {{vk::ShaderStageFlagBits::eCompute, 0, sizeof(Constants)}});
  const auto pipeline = [&](const char* name) {
    return createComputePipeline(
        device, cache, shaders + "/common/" + name + ".comp.spv", *layout);
  };
  count_ = pipeline("sort_count");
  reduce = pipeline("sort_reduce");
  scan = pipeline("sort_scan");
  scatter = pipeline("sort_scatter");
}

void GpuSort::record(const vk::raii::CommandBuffer& cmd, uint32_t count,
                     uint32_t bits) const {
  if (count == 0) return;
  using Stage = vk::PipelineStageFlagBits;
  using Access = vk::AccessFlagBits;
  const auto dispatch = [&](const vk::raii::Pipeline& pipeline,
                            const Constants& constants) {
    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
    cmd.pushConstants<Constants>(*layout, vk::ShaderStageFlagBits::eCompute, 0,
                                 constants);
    cmd.dispatch(blocksOf(constants.count, kBlock), 1, 1);
    memoryBarrier(cmd, Stage::eComputeShader, Access::eShaderWrite,
                  Stage::eComputeShader | Stage::eVertexShader,
                  Access::eShaderRead | Access::eShaderWrite);
  };
  // Where the counters of every level start, and how many there are
  std::vector<std::pair<uint32_t, uint32_t>> levels;
  uint32_t at = 0;
  for (uint32_t n = kDigits * blocksOf(count, kBlock);;
       n = blocksOf(n, kBlock)) {
    levels.emplace_back(at, n);
    at += n;
    if (n <= kBlock) break;
  }

  for (uint32_t pass = 0; pass < passes(bits); pass++) {
    const uint32_t shift = pass * kBits;
    cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *layout, 0,
                           (*table)[pass % 2], nullptr);
    dispatch(count_, {count, shift, 0, 0});
    for (size_t i = 0; i + 1 < levels.size(); i++)
      dispatch(reduce,
               {levels[i].second, 0, levels[i].first, levels[i + 1].first});
    for (size_t i = levels.size(); i-- > 0;)
      dispatch(scan, {levels[i].second, 0, levels[i].first,
                      i + 1 < levels.size() ? levels[i + 1].first : 0});
    dispatch(scatter, {count, shift, 0, 0});
  }
}

}  // namespace vgeu
