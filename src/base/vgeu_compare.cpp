#include "vgeu_compare.hpp"

// libs
#include <imgui.h>

#include <glm/glm.hpp>

// std
#include <algorithm>
#include <cmath>
#include <numeric>

namespace vgeu {

GpuTimer::GpuTimer(const vk::raii::PhysicalDevice& physicalDevice,
                   const vk::raii::Device& device, uint32_t framesInFlight,
                   uint32_t sections)
    : pool(device, vk::QueryPoolCreateInfo({}, vk::QueryType::eTimestamp,
                                           (sections + 1) * framesInFlight)),
      period(physicalDevice.getProperties().limits.timestampPeriod * 1e-6f),
      queries(sections + 1),
      written(framesInFlight),
      times(sections),
      latest(sections) {}

void GpuTimer::read(uint32_t frame) {
  if (!written[frame]) return;
  const auto stamps =
      pool.getResults<uint64_t>(frame * queries, queries,
                                queries * sizeof(uint64_t), sizeof(uint64_t),
                                vk::QueryResultFlagBits::e64)
          .second;
  // The first frames are slower, and the average soon forgets them.
  const float weight = used < 10 ? 1.f : 0.05f;
  std::vector<float> now(times.size());
  for (size_t i = 0; i < times.size(); i++) {
    now[i] = static_cast<float>(stamps[i + 1] - stamps[i]) * period;
    times[i] += (now[i] - times[i]) * weight;
  }
  latest = now;
  constexpr size_t kRecent = 512;
  if (recent.size() < kRecent)
    recent.push_back(std::move(now));
  else
    recent[used % kRecent] = std::move(now);
  used++;
}

float GpuTimer::undisturbed(uint32_t section) const {
  if (recent.empty()) return 0.f;
  std::vector<float> sorted;
  for (const std::vector<float>& frame : recent)
    sorted.push_back(frame[section]);
  const auto place =
      sorted.begin() + static_cast<std::ptrdiff_t>(sorted.size() / 10);
  std::nth_element(sorted.begin(), place, sorted.end());
  return *place;
}

std::vector<float> GpuTimer::frames() const {
  std::vector<float> sums;
  for (const std::vector<float>& frame : recent)
    sums.push_back(std::accumulate(frame.begin(), frame.end(), 0.f));
  return sums;
}

float GpuTimer::meanFrame() const {
  const std::vector<float> sums = frames();
  if (sums.empty()) return 0.f;
  return std::accumulate(sums.begin(), sums.end(), 0.f) /
         static_cast<float>(sums.size());
}

float GpuTimer::slowFrame() const {
  std::vector<float> sums = frames();
  if (sums.empty()) return 0.f;
  const auto place =
      sums.begin() + static_cast<std::ptrdiff_t>(sums.size() * 19 / 20);
  std::nth_element(sums.begin(), place, sums.end());
  return *place;
}

void GpuTimer::begin(const vk::raii::CommandBuffer& cmd, uint32_t frame) {
  current = frame * queries;
  next = 0;
  cmd.resetQueryPool(*pool, current, queries);
  mark(cmd);
  written[frame] = true;
}

void GpuTimer::mark(const vk::raii::CommandBuffer& cmd) {
  cmd.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, *pool,
                     current + next++);
}

// ---------------------------------------------------------------------------

WorkCounter::WorkCounter(const vk::raii::Device& device,
                         uint32_t framesInFlight)
    : written(framesInFlight) {
  using Bit = vk::QueryPipelineStatisticFlagBits;
  pool = vk::raii::QueryPool(
      device, vk::QueryPoolCreateInfo({}, vk::QueryType::ePipelineStatistics,
                                      framesInFlight,
                                      Bit::eVertexShaderInvocations |
                                          Bit::eFragmentShaderInvocations |
                                          Bit::eComputeShaderInvocations));
}

void WorkCounter::read(uint32_t frame) {
  if (!written[frame]) return;
  const auto numbers = pool.getResults<uint64_t>(frame, 1, 3 * sizeof(uint64_t),
                                                 3 * sizeof(uint64_t),
                                                 vk::QueryResultFlagBits::e64)
                           .second;
  last = {numbers[0], numbers[1], numbers[2]};
}

void WorkCounter::begin(const vk::raii::CommandBuffer& cmd, uint32_t frame) {
  current = frame;
  cmd.resetQueryPool(*pool, frame, 1);
  cmd.beginQuery(*pool, frame, {});
  written[frame] = true;
}

void WorkCounter::end(const vk::raii::CommandBuffer& cmd) {
  cmd.endQuery(*pool, current);
}

std::ostream& operator<<(std::ostream& out, const WorkCounter::Work& work) {
  return out << ", runs of shaders: " << work.vertices << " vertex, "
             << work.fragments << " fragment, " << work.computes << " compute";
}

// ---------------------------------------------------------------------------

namespace {
constexpr uint32_t kGroup = 8;  // pixels, as in error.comp

struct DrawConstants {
  int show;
  float split;
  int toneMap;
  float zoom;  // 0: no lens
  glm::vec2 lensAt;
  glm::vec2 size;
};
}  // namespace

PictureCompare::PictureCompare(const vk::raii::Device& device,
                               VmaAllocator allocator,
                               const vk::raii::PipelineCache& cache,
                               const std::string& shaders,
                               const vk::raii::RenderPass& pass,
                               uint32_t framesInFlight, bool toneMap)
    : device(device),
      allocator(allocator),
      toneMap(toneMap),
      written(framesInFlight) {
  using Type = vk::DescriptorType;
  using Stage = vk::ShaderStageFlagBits;
  sampler = vk::raii::Sampler(device, vk::SamplerCreateInfo());
  sumBuffers.resize(framesInFlight);
  pictures = std::make_unique<DescriptorTable>(
      device,
      std::vector<Binding>{{Type::eCombinedImageSampler, Stage::eFragment},
                           {Type::eCombinedImageSampler, Stage::eFragment}},
      1);
  drawLayout =
      createPipelineLayout(device, {pictures->layout()},
                           {{Stage::eFragment, 0, sizeof(DrawConstants)}});
  GraphicsPipelineInfo info;
  info.vertexShader = shaders + "/common/fullscreen.vert.spv";
  info.fragmentShader = shaders + "/common/compare.frag.spv";
  info.layout = *drawLayout;
  info.renderPass = *pass;
  info.depthTest = info.depthWrite = false;
  drawPipeline = createGraphicsPipeline(device, cache, info);
#ifndef __EMSCRIPTEN__
  errors = std::make_unique<DescriptorTable>(
      device,
      std::vector<Binding>{{Type::eCombinedImageSampler, Stage::eCompute},
                           {Type::eCombinedImageSampler, Stage::eCompute},
                           {Type::eStorageBuffer, Stage::eCompute},
                           {Type::eStorageBuffer, Stage::eCompute}},
      framesInFlight);
  errorLayout = createPipelineLayout(device, {errors->layout()},
                                     {{Stage::eCompute, 0, sizeof(int)}});
  errorPipeline = createComputePipeline(
      device, cache, shaders + "/common/error.comp.spv", *errorLayout);
#endif
}

void PictureCompare::setPictures(const VgeuImage& first,
                                 const VgeuImage& second,
                                 vk::Extent2D newExtent) {
  const std::array<const VgeuImage*, 2> images{&first, &second};
  const auto infoOf = [&](const VgeuImage* image) {
    return vk::DescriptorImageInfo(*sampler, *image->getImageView(),
                                   vk::ImageLayout::eShaderReadOnlyOptimal);
  };
  for (uint32_t i = 0; i < 2; i++) pictures->writeAll(i, infoOf(images[i]));
#ifndef __EMSCRIPTEN__
  if (newExtent != extent) {
    const uint32_t pixels = newExtent.width * newExtent.height;
    groups = ((newExtent.width + kGroup - 1) / kGroup) *
             ((newExtent.height + kGroup - 1) / kGroup);
    historyBuffer = createDeviceBuffer(allocator, pixels * 8,
                                       vk::BufferUsageFlagBits::eStorageBuffer);
    errors->writeAll(2, historyBuffer->descriptorInfo());
    for (uint32_t i = 0; i < sumBuffers.size(); i++) {
      sumBuffers[i] = std::make_unique<VgeuBuffer>(
          allocator, groups * sizeof(glm::vec2), 1,
          vk::BufferUsageFlagBits::eStorageBuffer, VMA_MEMORY_USAGE_AUTO,
          VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
              VMA_ALLOCATION_CREATE_MAPPED_BIT);
      errors->write(i, 3, sumBuffers[i]->descriptorInfo());
    }
  }
  std::fill(written.begin(), written.end(), false);
  for (uint32_t i = 0; i < 2; i++) errors->writeAll(i, infoOf(images[i]));
#endif
  extent = newExtent;
}

void PictureCompare::measure(const vk::raii::CommandBuffer& cmd,
                             uint32_t frame) {
#ifndef __EMSCRIPTEN__
  using Stage = vk::PipelineStageFlagBits;
  using Access = vk::AccessFlagBits;
  memoryBarrier(cmd, Stage::eComputeShader, Access::eShaderWrite,
                Stage::eComputeShader,
                Access::eShaderRead | Access::eShaderWrite);
  cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *errorPipeline);
  cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *errorLayout, 0,
                         (*errors)[frame], nullptr);
  cmd.pushConstants<int>(*errorLayout, vk::ShaderStageFlagBits::eCompute, 0,
                         static_cast<int>(toneMap));
  cmd.dispatch((extent.width + kGroup - 1) / kGroup,
               (extent.height + kGroup - 1) / kGroup, 1);
  memoryBarrier(cmd, Stage::eComputeShader, Access::eShaderWrite, Stage::eHost,
                Access::eHostRead);
  written[frame] = true;
#endif
}

void PictureCompare::read(uint32_t frame) {
  if (!written[frame]) return;
  sumBuffers[frame]->invalidate();
  const auto* sums =
      static_cast<const glm::vec2*>(sumBuffers[frame]->getMappedData());
  glm::dvec2 sum{0.0};
  for (uint32_t i = 0; i < groups; i++) sum += glm::dvec2(sums[i]);
  sum /= 3.0 * extent.width * extent.height;
  lastError = {static_cast<float>(255.0 * std::sqrt(sum.x)),
               static_cast<float>(255.0 * std::sqrt(sum.y))};
}

void PictureCompare::draw(const vk::raii::CommandBuffer& cmd,
                          const Settings& s) const {
  setFullViewport(cmd, extent);
  cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *drawPipeline);
  cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *drawLayout, 0,
                         (*pictures)[0], nullptr);
  const DrawConstants constants{
      s.show,
      s.split,
      static_cast<int>(toneMap),
      s.lens ? static_cast<float>(s.zoom) : 0.f,
      {s.lensAt[0], s.lensAt[1]},
      {static_cast<float>(extent.width), static_cast<float>(extent.height)}};
  cmd.pushConstants<DrawConstants>(
      *drawLayout, vk::ShaderStageFlagBits::eFragment, 0, constants);
  cmd.draw(3, 1, 0, 0);
}

bool PictureCompare::drawUI(Settings& s, const char* second) {
  const std::array<const char*, 4> names{"this method", second, "half and half",
                                         "difference x4"};
  bool changed = ImGui::Combo("picture", &s.show, names.data(),
                              static_cast<int>(names.size()));
  if (s.show == kSplit)
    changed |= ImGui::SliderFloat("split", &s.split, 0.f, 1.f);
  changed |= ImGui::Checkbox("magnifying glass (follows the mouse)", &s.lens);
  if (s.lens) {
    changed |= ImGui::SliderInt("zoom", &s.zoom, 2, 24);
    const ImGuiIO& io = ImGui::GetIO();
    // Stays at the place of --lens until the mouse moves.
    const bool moved = io.MouseDelta.x != 0.f || io.MouseDelta.y != 0.f;
    if (moved && !io.WantCaptureMouse && ImGui::IsMousePosValid()) {
      s.lensAt = {std::clamp(io.MousePos.x / io.DisplaySize.x, 0.f, 1.f),
                  std::clamp(io.MousePos.y / io.DisplaySize.y, 0.f, 1.f)};
    }
  }
  return changed;
}

}  // namespace vgeu
