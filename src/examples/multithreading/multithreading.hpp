#pragma once

#include "flock.hpp"
#include "thread_pool.hpp"
#include "timeline.hpp"
#include "vge_base.hpp"
#include "vgeu_build.hpp"

// std
#include <array>
#include <condition_variable>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace vge {

// Each step adds one idea to the one before it.
enum class Step : int {
  kSingleThread = 1,   // one thread, one command buffer
  kSecondaryBuffers,   // one thread, secondary command buffers
  kParallelRecording,  // several threads record secondary command buffers
  kSimulationThread,   // the simulation runs at its own rate
  kRenderThread,       // events and GUI do not wait for the rendering
  kCount = kRenderThread,
};

struct Options {
  int step = static_cast<int>(Step::kCount);
  int birdCount = 8192;
  int recordThreads = 4;
  int simulationRate = 60;  // Hz, from step 4
  bool interpolate = true;
  bool realtime = false;
  // Artificial work in ms, to see who has to wait for whom
  float mainLoad = 0.f;
  float simulationLoad = 0.f;
  float renderLoad = 0.f;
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

using Birds = std::shared_ptr<const std::vector<Bird>>;

// The last two states of the simulation. The vectors never change after they
// are published, so any thread may read them without a lock.
struct FlockSnapshot {
  Birds previous;
  Birds current;
  Clock::time_point time{};  // of the current state
  Clock::duration interval{};
};

// ImGui reuses its draw lists in the next frame, the renderer needs a copy.
// NOTE: only created and deleted on the main thread, ImGui counts allocations.
struct UiDrawData {
  explicit UiDrawData(const ImDrawData& source);
  ~UiDrawData();
  UiDrawData(const UiDrawData&) = delete;
  UiDrawData& operator=(const UiDrawData&) = delete;
  ImDrawData data;
};

// Everything that drawing a frame needs from the main thread. Nothing in it
// changes any more, so it does not matter which thread draws it.
struct FramePacket {
  FrameUbo ubo;
  Step step = Step::kSingleThread;
  // Empty: take the newest one just before drawing
  std::optional<FlockSnapshot> flock;
  std::shared_ptr<const UiDrawData> ui;  // null: draw ImGui's own data
  bool interpolate = true;
  float renderLoad = 0.f;
};

// Average of the last values. Any thread may use it.
class Average {
public:
  void add(float value) {
    std::lock_guard lock(mutex);
    average = count < 30 ? (average * count + value) / (count + 1)
                         : average * 0.95f + value * 0.05f;
    if (count < 30) count++;
  }
  float get() const {
    std::lock_guard lock(mutex);
    return average;
  }

private:
  mutable std::mutex mutex;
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
  void swapChainOutdated() override;
  void viewChanged() override;
  void onUpdateUIOverlay() override;

  Options opts{};

private:
  void createPipelines();
  void createCommandPools();
  void applyOptions();

  void startThreads();
  void stopThreads();
  // Lockstep: a fixed time step, every frame shows exactly one step more, on
  // any computer. Otherwise the threads run as fast as they like.
  bool lockstep() const { return fixedDt.has_value(); }

  void simulateOnThisThread();
  void simulationLoop();
  FlockSnapshot newestFlock();
  void waitForSimulation();

  void renderLoopOnThread();
  // Main thread: returns when condition() is true, and does the work that the
  // render thread cannot do itself meanwhile.
  template <typename Condition>
  void serveRenderThread(const Condition& condition);

  FramePacket createPacket();
  void drawFrame(const FramePacket& packet, uint32_t timelineRow);
  void recordCommands(const FramePacket& packet, const FlockSnapshot& flock,
                      float alpha);
  // Birds [first, last) into a command buffer that is already begun
  void recordBirds(const vk::raii::CommandBuffer& cmd,
                   const FlockSnapshot& flock, float alpha, size_t first,
                   size_t last);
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
  FlockSnapshot flockSnapshot;  // guarded by simulationMutex
  FlockSnapshot lockstepFlock;  // main thread

  const std::thread::id mainThread = std::this_thread::get_id();

  // Simulation thread
  std::thread simulationThread;
  std::mutex simulationMutex;
  std::condition_variable simulationWake;
  std::condition_variable simulationDone;
  bool simulationQuit = false;
  bool simulationPaused = false;
  int simulationRate = 60;
  float simulationLoad = 0.f;
  uint64_t stepsWanted = 0;  // only in lockstep
  uint64_t stepsDone = 0;

  // Render thread
  std::thread renderThread;
  std::mutex renderMutex;  // guards the members up to renderError
  std::condition_variable renderWake;
  std::condition_variable mainWake;
  std::optional<FramePacket> pendingPacket;
  bool renderQuit = false;
  bool renderEnded = false;
  bool resizeNeeded = false;
  std::exception_ptr renderError;
  std::vector<std::shared_ptr<const UiDrawData>> uiPool;  // main thread

  Options active{};  // the options that the threads were started with
  bool started = false;
  bool freezeOnce = false;
  Clock::time_point guiStart;
  Timeline timeline;
  Average recordTime;
  Average simulationTime;
  Average frameInterval;
  Clock::time_point lastFrame{};
  uint32_t drawnFrames = 0;
  float longestInterval = 0.f;
};

}  // namespace vge
