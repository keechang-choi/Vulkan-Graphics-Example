#include "networks.hpp"

#include "vgeu_utils.hpp"

// std
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <vector>

namespace vge {
namespace {

// As in networks.slang
constexpr int kGridNumbers = 6 * (1 << 15) * 4;
struct Layer {
  int from, to;
  int count() const { return (from + 1) * to; }
};
constexpr Layer kCacheLayers[] = {{6 * 4 + 7, 32}, {32, 32}, {32, 3}};
constexpr Layer kFilterLayers[] = {{14, 16}, {16, 16}, {16, 6}};

int countOf(const Layer (&layers)[3]) {
  int sum = 0;
  for (const Layer& layer : layers) sum += layer.count();
  return sum;
}
const int kCacheNumbers = kGridNumbers + countOf(kCacheLayers);
const int kFilterNumbers = countOf(kFilterLayers);

constexpr int kChecked = 40;
constexpr vk::DeviceSize kAskSize = 48, kLessonSize = 64;

using Stage = vk::PipelineStageFlagBits;
using Access = vk::AccessFlagBits;

void waitForShaders(const vk::raii::CommandBuffer& cmd) {
  vgeu::memoryBarrier(cmd, Stage::eComputeShader | Stage::eRayTracingShaderKHR,
                      Access::eShaderWrite, Stage::eComputeShader,
                      Access::eShaderRead | Access::eShaderWrite);
}

}  // namespace

struct Networks::Constants {
  int first = 0;
  int count = 0;
  int step = 1;
  float rate = 0.f;
  int width = 0;
  int height = 0;
  float limit = 0.f;
  float epsilon = 0.f;
  int lessons = 1;
  int moving = 0;
};

bool Networks::hasShaders(const std::string& slangShaders) {
  return std::filesystem::exists(slangShaders + "learnCache.comp.spv");
}

Networks::Networks(const vk::raii::Device& device, VmaAllocator allocator,
                   const vk::raii::Queue& queue,
                   const vk::raii::CommandPool& commandPool,
                   const vk::raii::PipelineCache& cache,
                   const std::string& shaders, vk::DescriptorSetLayout pictures,
                   bool available)
    : device(device),
      allocator(allocator),
      queue(queue),
      commandPool(commandPool),
      available_(available),
      descriptors(
          device,
          [] {
            std::vector<vgeu::Binding> bindings(
                9, {vk::DescriptorType::eStorageBuffer,
                    vk::ShaderStageFlagBits::eCompute});
            bindings[8].type = vk::DescriptorType::eStorageImage;
            return bindings;
          }(),
          1) {
  if (!available) return;
  const int count = kCacheNumbers + kFilterNumbers;
  std::vector<float> start(count, 0.f);
  std::mt19937 random(1);
  std::uniform_real_distribution<float> uniform(-1.f, 1.f);
  for (int i = 0; i < kGridNumbers; i++) start[i] = 1e-2f * uniform(random);
  int at = kGridNumbers;
  const auto fill = [&](const Layer(&layers)[3]) {
    for (int l = 0; l < 3; l++) {
      // He et al. 2015. The last layer starts with hardly any effect.
      const float size = std::sqrt(6.f / static_cast<float>(layers[l].from)) *
                         (l == 2 ? 0.1f : 1.f);
      for (int row = 0; row < layers[l].to; row++) {
        for (int i = 0; i < layers[l].from; i++)
          start[at + i] = size * uniform(random);
        at += layers[l].from + 1;  // after them the constant part
      }
    }
  };
  fill(kCacheLayers);
  // At first a bit of light everywhere (exp(-2)), and the filter of step 8:
  // the last level has nearly all of it.
  for (int i = 0; i < 3; i++) start[at - 1 - i * 33] = -2.f;
  fill(kFilterLayers);
  start[at - 1] = 3.f;

  const auto storage = vk::BufferUsageFlagBits::eStorageBuffer |
                       vk::BufferUsageFlagBits::eTransferDst |
                       vk::BufferUsageFlagBits::eTransferSrc;
  parameters = vgeu::createDeviceBuffer(device, allocator, queue, commandPool,
                                        start.data(),
                                        start.size() * sizeof(float), storage);
  const std::vector<float> zeros(2 * count, 0.f);
  gradients =
      vgeu::createDeviceBuffer(device, allocator, queue, commandPool,
                               zeros.data(), count * sizeof(float), storage);
  adamMoments = vgeu::createDeviceBuffer(device, allocator, queue, commandPool,
                                         zeros.data(),
                                         2 * count * sizeof(float), storage);
  errors =
      vgeu::createDeviceBuffer(device, allocator, queue, commandPool,
                               zeros.data(), kChecked * sizeof(float), storage);
  checked = vgeu::createMappedBuffer(allocator, kChecked * sizeof(int),
                                     vk::BufferUsageFlagBits::eStorageBuffer);

  pipelineLayout = vgeu::createPipelineLayout(
      device, {descriptors.layout(), pictures},
      {{vk::ShaderStageFlagBits::eCompute, 0, sizeof(Constants)}});
  const auto create = [&](const char* name) {
    return vgeu::createComputePipeline(
        device, cache, shaders + name + ".comp.spv", *pipelineLayout);
  };
  finish = create("finishLessons");
  learnLight = create("learnCache");
  learnFilter = create("learnFilter");
  optimize = create("adam");
  giveAnswer = create("answer");
  choose = create("choose");
  checkCache = create("checkCache");
  checkFilter = create("checkFilter");
}

void Networks::resize(vk::Extent2D newExtent, bool full,
                      const vk::DescriptorImageInfo& accumulated) {
  extent = newExtent;
  const vk::DeviceSize pixels =
      full ? vk::DeviceSize{extent.width} * extent.height : 1;
  const auto storage = vk::BufferUsageFlagBits::eStorageBuffer;
  askBuffer = vgeu::createDeviceBuffer(
      allocator, (2 * pixels + (full ? kLessons : 0)) * kAskSize, storage);
  lessonBuffer = vgeu::createDeviceBuffer(
      allocator, (full ? kLessons : 1) * kLessonSize, storage);
  levelBuffer = vgeu::createDeviceBuffer(
      allocator, pixels * (kFilterPasses + 1) * 2 * sizeof(uint32_t), storage);
  if (!available_) return;
  descriptors.writeAll(0, parameters->descriptorInfo());
  descriptors.writeAll(1, gradients->descriptorInfo());
  descriptors.writeAll(2, adamMoments->descriptorInfo());
  descriptors.writeAll(3, askBuffer->descriptorInfo());
  descriptors.writeAll(4, lessonBuffer->descriptorInfo());
  descriptors.writeAll(5, levelBuffer->descriptorInfo());
  descriptors.writeAll(6, errors->descriptorInfo());
  descriptors.writeAll(7, checked->descriptorInfo());
  descriptors.writeAll(8, accumulated);
}

Networks::Constants Networks::constants(const Settings& settings) const {
  Constants c;
  c.width = static_cast<int>(extent.width);
  c.height = static_cast<int>(extent.height);
  c.limit = settings.limit;
  c.moving = settings.moving ? 1 : 0;
  return c;
}

void Networks::bind(const vk::raii::CommandBuffer& cmd,
                    vk::DescriptorSet set) const {
  cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *pipelineLayout, 0,
                         {descriptors[0], set}, nullptr);
}

void Networks::dispatch(const vk::raii::CommandBuffer& cmd,
                        const vk::raii::Pipeline& pipeline,
                        const Constants& values, uint32_t x, uint32_t y) const {
  waitForShaders(cmd);
  cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
  cmd.pushConstants<Constants>(*pipelineLayout,
                               vk::ShaderStageFlagBits::eCompute, 0, values);
  cmd.dispatch(x, y, 1);
}

void Networks::adam(const vk::raii::CommandBuffer& cmd, Constants values,
                    int first, int count, int step, float rate) const {
  values.first = first;
  values.count = count;
  values.step = step;
  values.rate = rate;
  dispatch(cmd, optimize, values, static_cast<uint32_t>(count + 63) / 64);
}

void Networks::learnCache(const vk::raii::CommandBuffer& cmd,
                          vk::DescriptorSet set, const Settings& settings) {
  bind(cmd, set);
  Constants values = constants(settings);
  values.count = kLessons;
  dispatch(cmd, finish, values, kLessons / 64);
  if (!settings.cache) return;
  values.lessons = kCacheLessons;
  dispatch(cmd, learnLight, values, kCacheLessons / 64);
  cacheStep++;
  // Fast at first, then calm: the answers should not flicker.
  const float rate =
      std::max(1e-3f, 1e-2f * std::pow(0.99f, static_cast<float>(cacheStep)));
  adam(cmd, values, 0, kCacheNumbers, cacheStep, rate);
}

void Networks::answer(const vk::raii::CommandBuffer& cmd, vk::DescriptorSet set,
                      const Settings& settings) {
  bind(cmd, set);
  dispatch(cmd, giveAnswer, constants(settings), (extent.width + 7) / 8,
           (extent.height + 7) / 8);
}

void Networks::chooseFilter(const vk::raii::CommandBuffer& cmd,
                            vk::DescriptorSet set, const Settings& settings) {
  bind(cmd, set);
  Constants values = constants(settings);
  values.first = kCacheLessons;
  values.lessons = kFilterLessons;
  dispatch(cmd, learnFilter, values, kFilterLessons / 64);
  filterStep++;
  adam(cmd, values, kCacheNumbers, kFilterNumbers, filterStep, 2e-3f);
  dispatch(cmd, choose, values, (extent.width + 7) / 8,
           (extent.height + 7) / 8);
}

// ---------------------------------------------------------------------------
// Check

int Networks::checkPart(vk::DescriptorSet set, const Constants& values,
                        bool cache) {
  const int first = cache ? 0 : kCacheNumbers;
  const int count = cache ? kCacheNumbers : kFilterNumbers;
  const auto read = [&](const vgeu::VgeuBuffer& from, vk::DeviceSize offset,
                        size_t numbers) {
    vgeu::VgeuBuffer copy(
        allocator, sizeof(float), static_cast<uint32_t>(numbers),
        vk::BufferUsageFlagBits::eTransferDst, VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT);
    vgeu::oneTimeSubmit(
        device, commandPool, queue, [&](const vk::raii::CommandBuffer& cmd) {
          cmd.copyBuffer(from.getBuffer(), copy.getBuffer(),
                         vk::BufferCopy(offset, 0, numbers * sizeof(float)));
        });
    copy.invalidate();
    std::vector<float> result(numbers);
    std::memcpy(result.data(), copy.getMappedData(), numbers * sizeof(float));
    return result;
  };
  const auto clear = [&](const vgeu::VgeuBuffer& buffer) {
    vgeu::oneTimeSubmit(
        device, commandPool, queue, [&](const vk::raii::CommandBuffer& cmd) {
          cmd.fillBuffer(buffer.getBuffer(), 0, VK_WHOLE_SIZE, 0);
        });
  };
  clear(*gradients);
  vgeu::oneTimeSubmit(device, commandPool, queue,
                      [&](const vk::raii::CommandBuffer& cmd) {
                        bind(cmd, set);
                        dispatch(cmd, cache ? learnLight : learnFilter, values,
                                 static_cast<uint32_t>(values.lessons) / 64);
                      });
  const std::vector<float> slopes =
      read(*gradients, first * sizeof(float), count);
  // One lesson that is not a number spoils all sums it is part of, and adam()
  // leaves those out without a word.
  const auto broken =
      std::count_if(slopes.begin(), slopes.end(),
                    [](float slope) { return !std::isfinite(slope); });
  if (broken > 0) {
    std::cout << (cache ? "cache: " : "filter: ") << broken
              << " derivatives are not numbers" << std::endl;
    clear(*gradients);
    return static_cast<int>(broken);
  }
  clear(*gradients);

  // Half of them from the grids, half from the layers. Numbers that matter:
  // others would only compare rounding errors.
  std::mt19937 random(7);
  std::vector<int> numbers;
  const int grids = cache ? kGridNumbers : 0;
  const auto pick = [&](int from, int to, int wanted) {
    float largest = 0.f;
    for (int i = from; i < to; i++)
      largest = std::max(largest, std::abs(slopes[i]));
    std::vector<int> good;
    for (int i = from; i < to; i++)
      if (std::abs(slopes[i]) > 0.05f * largest) good.push_back(i);
    std::shuffle(good.begin(), good.end(), random);
    good.resize(std::min<size_t>(good.size(), wanted));
    numbers.insert(numbers.end(), good.begin(), good.end());
  };
  if (grids > 0) pick(0, grids, kChecked / 2);
  pick(grids, count, kChecked - static_cast<int>(numbers.size()));
  auto* target = static_cast<int*>(checked->getMappedData());
  for (int i = 0; i < kChecked; i++)
    target[i] = first + numbers[i % numbers.size()];

  // The difference has an error that grows with the size of the change, and
  // one from rounding that shrinks. Take the best of some.
  std::vector<std::vector<float>> differences;
  for (const float epsilon : {1e-2f, 2e-3f, 5e-4f, 1e-4f}) {
    clear(*errors);
    Constants c = values;
    c.epsilon = epsilon;
    vgeu::oneTimeSubmit(
        device, commandPool, queue, [&](const vk::raii::CommandBuffer& cmd) {
          bind(cmd, set);
          dispatch(cmd, cache ? checkCache : checkFilter, c,
                   kChecked * static_cast<uint32_t>(c.lessons) / 64);
        });
    const std::vector<float> e = read(*errors, 0, kChecked);
    std::vector<float> d;
    for (int i = 0; i < kChecked; i++) d.push_back(e[i] / (2.f * epsilon));
    differences.push_back(d);
  }
  float largest = 0.f;
  for (const float slope : slopes) largest = std::max(largest, std::abs(slope));
  std::vector<float> wrong;
  int bad = 0;
  for (const int number : numbers) {
    const size_t i = wrong.size();
    const float slope = slopes[number];
    float error = 1e9f;
    for (const auto& d : differences)
      error = std::min(error, std::abs(d[i] - slope));
    wrong.push_back(error / std::abs(slope));
    // The sums are only exact to a part of the largest numbers in them.
    if (error < std::max(0.02f * std::abs(slope), 0.01f * largest)) continue;
    bad++;
    std::cout << "  number " << number << ": " << slope << ", differences";
    for (const auto& d : differences) std::cout << " " << d[i];
    std::cout << std::endl;
  }
  std::sort(wrong.begin(), wrong.end());
  std::cout << (cache ? "cache" : "filter") << ": " << wrong.size() - bad
            << " of " << wrong.size() << " derivatives are right, half within "
            << 100.f * wrong[wrong.size() / 2] << "%, worst "
            << 100.f * wrong.back() << "%" << std::endl;
  // A difference taken across the corner of a ReLU lies between two slopes.
  // With one bright lesson there, a number or two miss. With a smooth function
  // instead of the ReLU none does. A wrong formula misses nearly all of them.
  return bad <= 2 ? 0 : bad;
}

int Networks::checkGradients(vk::DescriptorSet set, const Settings& settings) {
  Constants values = constants(settings);
  values.lessons = kCacheLessons;
  int bad = 0;
  if (settings.cache) bad += checkPart(set, values, true);
  values.first = kCacheLessons;
  values.lessons = kFilterLessons;
  if (settings.filter) bad += checkPart(set, values, false);
  return bad;
}

}  // namespace vge
