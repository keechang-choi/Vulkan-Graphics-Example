#pragma once

// For examples that do the same thing in several ways: how long does each one
// take, and how far is its picture from the right one?

#include "vgeu_build.hpp"

// std
#include <array>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

namespace vgeu {

// Times on the GPU between marks in a command buffer, smoothed over frames.
class GpuTimer {
public:
  GpuTimer(const vk::raii::PhysicalDevice& physicalDevice,
           const vk::raii::Device& device, uint32_t framesInFlight,
           uint32_t sections);

  // Reads the times of the last use of this frame, whose fence has signaled.
  void read(uint32_t frame);
  // The first command of the frame
  void begin(const vk::raii::CommandBuffer& cmd, uint32_t frame);
  // The next section ends here. Every frame needs all of them.
  void mark(const vk::raii::CommandBuffer& cmd);
  // Forgets the average, for example after a change of the method.
  void reset() {
    used = 0;
    recent.clear();
  }

  float milliseconds(uint32_t section) const { return times[section]; }
  // Of the frame that was read last alone
  float last(uint32_t section) const { return latest[section]; }
  // The time that one in ten of the last frames stayed below. Other programs
  // that use the GPU make single frames slower, but never faster.
  float undisturbed(uint32_t section) const;
  // Of whole frames: the mean, and what one in twenty is slower than. Work that
  // is not done in every frame shows only here.
  float meanFrame() const;
  float slowFrame() const;

private:
  std::vector<float> frames() const;
  vk::raii::QueryPool pool = nullptr;
  float period;
  uint32_t queries;
  uint32_t current = 0, next = 0;
  uint32_t used = 0;
  std::vector<bool> written;  // by frame
  std::vector<float> times, latest;
  std::vector<std::vector<float>> recent;  // by frame, then by section
};

// Counts how often the shaders ran between begin and end.
class WorkCounter {
public:
  struct Work {
    uint64_t vertices = 0, fragments = 0, computes = 0;
  };
  // Needs the feature pipelineStatisticsQuery.
  WorkCounter(const vk::raii::Device& device, uint32_t framesInFlight);
  void read(uint32_t frame);
  void begin(const vk::raii::CommandBuffer& cmd, uint32_t frame);
  void end(const vk::raii::CommandBuffer& cmd);
  const Work& work() const { return last; }

private:
  vk::raii::QueryPool pool = nullptr;
  std::vector<bool> written;  // by frame
  uint32_t current = 0;
  Work last;
};
std::ostream& operator<<(std::ostream& out, const WorkCounter::Work& work);

// Shows two pictures next to each other, with a magnifying glass, and measures
// the difference between them.
class PictureCompare {
public:
  enum Show : int { kFirst, kSecond, kSplit, kDifference };
  struct Settings {
    int show = kFirst;
    float split = 0.5f;
    bool lens = false;
    std::array<float, 2> lensAt{0.5f, 0.5f};  // 0 to 1 over the window
    int zoom = 8;
  };
  // Both over all pixels and colors as they are on the screen, 0 to 255
  struct Error {
    float mean = 0.f;     // root mean square
    float flicker = 0.f;  // the same of how the difference changes with time
  };

  // toneMap: the pictures have the brightness of the scene, not of the screen.
  PictureCompare(const vk::raii::Device& device, VmaAllocator allocator,
                 const vk::raii::PipelineCache& cache,
                 const std::string& shaders, const vk::raii::RenderPass& pass,
                 uint32_t framesInFlight, bool toneMap);

  // Also when their size changes
  void setPictures(const VgeuImage& first, const VgeuImage& second,
                   vk::Extent2D extent);

  // Not in the web version, which does not read back from the GPU.
  void measure(const vk::raii::CommandBuffer& cmd, uint32_t frame);
  // Of the last use of this frame, whose fence has signaled
  void read(uint32_t frame);
  const Error& error() const { return lastError; }

  // Fills the window, in a pass that is already running
  void draw(const vk::raii::CommandBuffer& cmd, const Settings& settings) const;
  // second: name of the other picture. True if something has changed.
  static bool drawUI(Settings& settings, const char* second);

private:
  const vk::raii::Device& device;
  VmaAllocator allocator;
  bool toneMap;
  vk::Extent2D extent;
  uint32_t groups = 0;
  vk::raii::Sampler sampler = nullptr;
  std::unique_ptr<VgeuBuffer> historyBuffer;
  std::vector<std::unique_ptr<VgeuBuffer>> sumBuffers;
  std::vector<bool> written;
  std::unique_ptr<DescriptorTable> pictures, errors;
  vk::raii::PipelineLayout drawLayout = nullptr, errorLayout = nullptr;
  vk::raii::Pipeline drawPipeline = nullptr, errorPipeline = nullptr;
  Error lastError;
};

}  // namespace vgeu
