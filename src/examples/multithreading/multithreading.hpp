#pragma once

#include "flock.hpp"
#include "thread_pool.hpp"
#include "timeline.hpp"
#include "vge_base.hpp"
#include "vgeu_build.hpp"

// std
#include <array>
#include <memory>
#include <optional>
#include <vector>

namespace vge {

// Each step adds one idea to the one before it.
enum class Step : int {
  kSingleThread = 1,   // one thread, one command buffer
  kSecondaryBuffers,   // one thread, secondary command buffers
  kParallelRecording,  // several threads record secondary command buffers
  kCount = kParallelRecording,
};

struct Options {
  int step = static_cast<int>(Step::kParallelRecording);
  int birdCount = 16384;
  int recordThreads = 4;
};

struct FrameUbo {
  glm::mat4 projection{1.f};
  glm::mat4 view{1.f};
  glm::vec4 lightDirection{0.f};
};

struct BirdConstants {
  glm::vec4 positionPhase;
  glm::vec4 velocityHue;
};

// Everything that drawing a frame needs. Nothing in it changes any more, so it
// does not matter which thread draws it.
struct FramePacket {
  FrameUbo ubo;
  std::shared_ptr<const std::vector<Bird>> birds;
  Step step;
};

// Average of the last values
class Average {
public:
  void add(float value) {
    average = count < 30 ? (average * count + value) / (count + 1)
                         : average * 0.95f + value * 0.05f;
    if (count < 30) count++;
  }
  float get() const { return average; }

private:
  float average = 0.f;
  int count = 0;
};

class VgeExample : public VgeBase {
public:
  VgeExample();
  ~VgeExample();
  void setupCommandLineParser(CLI::App& app) override;
  void setOptions(const std::optional<Options>& options);
  void initVulkan() override;
  void prepare() override;
  void render() override;
  void renderLoopEnding() override;
  void viewChanged() override;
  void onUpdateUIOverlay() override;

  Options opts{};

private:
  void createPipelines();
  void createCommandPools();
  void applyOptions();

  void simulateOnThisThread();
  FramePacket createPacket();

  void drawFrame(const FramePacket& packet);
  void recordCommands(const FramePacket& packet);
  // Birds [first, last) into a command buffer that is already begun
  void recordBirds(const vk::raii::CommandBuffer& cmd,
                   const FramePacket& packet, size_t first, size_t last);
  void drawTimeline();

  std::unique_ptr<vgeu::DescriptorTable> descriptors;
  std::vector<std::unique_ptr<vgeu::VgeuBuffer>> uniformBuffers;
  vk::raii::PipelineLayout pipelineLayout = nullptr;
  vk::raii::Pipeline skyPipeline = nullptr;
  vk::raii::Pipeline birdPipeline = nullptr;

  // A command pool may only be used by one thread at a time, and only be reset
  // when the GPU is done with all of its buffers: one per frame and thread.
  struct RecordingSlot {
    vk::raii::CommandPool pool = nullptr;
    vk::raii::CommandBuffers buffers = nullptr;
  };
  // [frame in flight][thread], the last one is for the sky and the UI
  std::vector<std::vector<RecordingSlot>> slots;
  std::unique_ptr<ThreadPool> threadPool;

  Flock flock;
  FlockParameters flockParameters;
  std::shared_ptr<const std::vector<Bird>> birds;

  Step step = Step::kSingleThread;  // the one that is set up
  Timeline timeline;
  Average recordTime;
  Average simulationTime;
};

}  // namespace vge
