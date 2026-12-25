#include "multithreading.hpp"

#include "vgeu_platform.hpp"

// std
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstring>
#include <limits>

namespace vge {
namespace {
const char* kStepNames[] = {
    "1 one thread",        "2 secondary buffers", "3 parallel recording",
    "4 simulation thread", "5 render thread",
};
constexpr int kMaxRecordThreads = 16;

Clock::duration toDuration(float seconds) {
  return std::chrono::duration_cast<Clock::duration>(
      std::chrono::duration<float>(seconds));
}
// Work, not sleep: it keeps the thread busy like a real calculation.
void burn(float ms) {
  if (ms <= 0.f) return;
  const auto end = Clock::now() + toDuration(ms * 0.001f);
  while (Clock::now() < end) {
  }
}
}  // namespace

VgeExample::VgeExample() : VgeBase() { title = "Multithreading Example"; }

// Joinable threads would end the program, for example after an exception.
VgeExample::~VgeExample() { stopThreads(); }

UiDrawData::UiDrawData(const ImDrawData& source) : data(source) {
  for (ImDrawList*& list : data.CmdLists) list = list->CloneOutput();
}

UiDrawData::~UiDrawData() {
  for (ImDrawList* list : data.CmdLists) IM_DELETE(list);
}

void VgeExample::setupCommandLineParser(CLI::App& app) {
  VgeBase::setupCommandLineParser(app);
  app.add_option("--step", opts.step,
                 "Learning step, see docs/11_multithreading.md")
      ->check(CLI::Range(1, static_cast<int>(Step::kCount)))
      ->capture_default_str();
  app.add_option("--birds", opts.birdCount, "Number of birds and draw calls")
      ->check(CLI::Range(1, 1 << 17))
      ->capture_default_str();
  app.add_option("--threads", opts.recordThreads, "Threads that record")
      ->check(CLI::Range(1, kMaxRecordThreads))
      ->capture_default_str();
  app.add_option("--rate", opts.simulationRate, "Simulation steps per second")
      ->check(CLI::Range(5, 240))
      ->capture_default_str();
  app.add_flag("!--no-interpolation", opts.interpolate,
               "Show the last simulated state as it is");
  app.add_flag("--realtime", opts.realtime,
               "With --headless: measured time instead of a fixed time step");
  app.add_option("--main-load", opts.mainLoad, "Additional ms per GUI frame");
  app.add_option("--simulation-load", opts.simulationLoad,
                 "Additional ms per simulation step");
  app.add_option("--render-load", opts.renderLoad, "Additional ms per frame");
}

void VgeExample::setOptions(const std::optional<Options>& options) {
  if (options) opts = *options;
}

void VgeExample::initVulkan() {
  camera.setViewTarget(glm::vec3{0.f, 4.f, -46.f}, glm::vec3{0.f, -2.f, 0.f});
  camera.setPerspectiveProjection(
      glm::radians(55.f),
      static_cast<float>(width) / static_cast<float>(height), 0.1f, 256.f);
  VgeBase::initVulkan();
  if (opts.realtime) fixedDt.reset();
}

void VgeExample::prepare() {
  VgeBase::prepare();

  descriptors = std::make_unique<vgeu::DescriptorTable>(
      device,
      std::vector<vgeu::Binding>{{vk::DescriptorType::eUniformBuffer,
                                  vk::ShaderStageFlagBits::eVertex |
                                      vk::ShaderStageFlagBits::eFragment}},
      MAX_CONCURRENT_FRAMES);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    uniformBuffers.push_back(vgeu::createMappedBuffer(
        globalAllocator->getAllocator(), sizeof(FrameUbo),
        vk::BufferUsageFlagBits::eUniformBuffer));
    descriptors->write(i, 0, uniformBuffers[i]->descriptorInfo());
  }
  createPipelines();
  createCommandPools();
  applyOptions();
  prepared = true;
}

void VgeExample::createPipelines() {
  pipelineLayout = vgeu::createPipelineLayout(
      device, {descriptors->layout()},
      {{vk::ShaderStageFlagBits::eVertex, 0, sizeof(BirdConstants)}});
  const std::string shaders = getShadersPath() + "/multithreading/";
  vgeu::GraphicsPipelineInfo info;
  info.layout = *pipelineLayout;
  info.renderPass = *renderPass;
  info.vertexShader = shaders + "bird.vert.spv";
  info.fragmentShader = shaders + "bird.frag.spv";
  birdPipeline = vgeu::createGraphicsPipeline(device, pipelineCache, info);
  info.vertexShader = shaders + "sky.vert.spv";
  info.fragmentShader = shaders + "sky.frag.spv";
  info.depthWrite = false;
  skyPipeline = vgeu::createGraphicsPipeline(device, pipelineCache, info);
}

void VgeExample::createCommandPools() {
  slots.resize(MAX_CONCURRENT_FRAMES);
  for (auto& frameSlots : slots) {
    for (int i = 0; i < kMaxRecordThreads + 1; i++) {
      RecordingSlot slot;
      // Transient: the buffers live for one frame.
      slot.pool = vk::raii::CommandPool(
          device,
          vk::CommandPoolCreateInfo(vk::CommandPoolCreateFlagBits::eTransient,
                                    queueFamilyIndices.graphics));
      slot.buffers = vk::raii::CommandBuffers(
          device, vk::CommandBufferAllocateInfo(
                      *slot.pool, vk::CommandBufferLevel::eSecondary, 2));
      frameSlots.push_back(std::move(slot));
    }
  }
}

// Options may change in the UI at any time, but take effect between frames.
void VgeExample::applyOptions() {
  if (!started || active.step != opts.step ||
      active.birdCount != opts.birdCount ||
      active.recordThreads != opts.recordThreads) {
    // Nobody else is running after this, so no lock is needed below.
    stopThreads();
    if (!flockSnapshot.current ||
        static_cast<int>(flockSnapshot.current->size()) != opts.birdCount) {
      flockSnapshot.current = std::make_shared<const std::vector<Bird>>(
          Flock::createBirds(opts.birdCount));
    }
    flockSnapshot.previous = flockSnapshot.current;
    active = opts;
    startThreads();
  }
  std::lock_guard lock(simulationMutex);
  simulationPaused = paused;
  simulationRate = opts.simulationRate;
  simulationLoad = opts.simulationLoad;
}

void VgeExample::startThreads() {
  const Step step = static_cast<Step>(active.step);
  threadPool = step >= Step::kParallelRecording
                   ? std::make_unique<ThreadPool>(active.recordThreads)
                   : nullptr;
  if (step >= Step::kSimulationThread) {
    simulationQuit = false;
    stepsWanted = stepsDone = 0;
    simulationThread = std::thread([this] { simulationLoop(); });
  }
  if (step >= Step::kRenderThread) {
    renderQuit = renderEnded = false;
    renderThread = std::thread([this] { renderLoopOnThread(); });
  }
  started = true;
}

void VgeExample::stopThreads() {
  // The renderer first, it uses the results of the others.
  if (renderThread.joinable()) {
    {
      std::lock_guard lock(renderMutex);
      renderQuit = true;
    }
    renderWake.notify_all();
    // It may still need a new swapchain to finish its last frame.
    serveRenderThread([this] { return renderEnded; });
    renderThread.join();
    pendingPacket.reset();
  }
  if (simulationThread.joinable()) {
    {
      std::lock_guard lock(simulationMutex);
      simulationQuit = true;
    }
    simulationWake.notify_all();
    simulationThread.join();
  }
  threadPool.reset();
}

void VgeExample::viewChanged() {
  camera.setAspectRatio(static_cast<float>(width) / static_cast<float>(height));
}

void VgeExample::render() {
  if (!prepared) return;
  timeline.add({Timeline::kMain, Timeline::Work::kGui, guiStart, Clock::now()});
  if (opts.mainLoad > 0.f || freezeOnce) {
    Timeline::Scope scope(timeline, Timeline::kMain, Timeline::Work::kGui);
    burn(freezeOnce ? 500.f : opts.mainLoad);
    freezeOnce = false;
  }
  applyOptions();

  const Step step = static_cast<Step>(active.step);
  if (step < Step::kSimulationThread)
    simulateOnThisThread();
  else if (lockstep())
    waitForSimulation();

  if (step < Step::kRenderThread) {
    drawFrame(createPacket(), Timeline::kMain);
    return;
  }

  FramePacket packet = createPacket();
  // Not more than one packet ahead: what is drawn would be old.
  {
    Timeline::Scope scope(timeline, Timeline::kMain, Timeline::Work::kWait);
    serveRenderThread(
        [this] { return !pendingPacket.has_value() || renderEnded; });
  }
  {
    std::lock_guard lock(renderMutex);
    if (renderError) std::rethrow_exception(renderError);
    pendingPacket = std::move(packet);
  }
  renderWake.notify_all();
}

// ---------------------------------------------------------------------------
// Simulation

void VgeExample::simulateOnThisThread() {
  if (paused || frameTimer <= 0.f) return;
  Timeline::Scope scope(timeline, Timeline::kMain, Timeline::Work::kSimulate);
  const auto start = Clock::now();
  burn(opts.simulationLoad);
  auto next = std::make_shared<std::vector<Bird>>();
  flock.step(*flockSnapshot.current, *next, flockParameters,
             std::min(frameTimer, 1.f / 30.f));
  flockSnapshot.previous = flockSnapshot.current = next;
  simulationTime.add(milliseconds(Clock::now() - start));
}

void VgeExample::simulationLoop() {
  auto nextStep = Clock::now();
  while (true) {
    float dt, load;
    bool pause;
    Birds current;
    {
      std::unique_lock lock(simulationMutex);
      if (lockstep()) {
        simulationWake.wait(
            lock, [this] { return simulationQuit || stepsDone < stepsWanted; });
      }
      if (simulationQuit) return;
      dt = lockstep() ? std::min(*fixedDt, 1.f / 30.f) : 1.f / simulationRate;
      load = simulationLoad;
      pause = simulationPaused;
      current = flockSnapshot.current;
    }

    // The long part happens without the lock, nobody has to wait for it.
    auto next = std::make_shared<std::vector<Bird>>();
    if (pause && !lockstep()) {
      *next = *current;
    } else {
      Timeline::Scope scope(timeline, Timeline::kSimulation,
                            Timeline::Work::kSimulate);
      const auto start = Clock::now();
      burn(load);
      flock.step(*current, *next, flockParameters, dt);
      simulationTime.add(milliseconds(Clock::now() - start));
    }

    // A steady rate: the next step counts from when this one should have been,
    // not from when it was. If it cannot keep up, it does not try to catch up,
    // the birds get slower instead.
    if (!lockstep()) {
      const auto interval = toDuration(dt);
      nextStep = std::max(nextStep + interval, Clock::now());
      vgeu::sleepUntil(nextStep);
    }

    {
      std::lock_guard lock(simulationMutex);
      flockSnapshot = {current, next, nextStep, toDuration(dt)};
      stepsDone++;
    }
    simulationDone.notify_all();
  }
}

FlockSnapshot VgeExample::newestFlock() {
  std::lock_guard lock(simulationMutex);
  return flockSnapshot;  // copies two pointers, not the birds
}

// Lockstep: take step n, and let the simulation compute n + 1 while this frame
// is drawn.
void VgeExample::waitForSimulation() {
  {
    std::unique_lock lock(simulationMutex);
    simulationDone.wait(lock, [this] { return stepsDone == stepsWanted; });
    lockstepFlock = flockSnapshot;
    if (!paused) stepsWanted++;
  }
  simulationWake.notify_all();
}

// ---------------------------------------------------------------------------
// Rendering

FramePacket VgeExample::createPacket() {
  FramePacket packet;
  packet.step = static_cast<Step>(active.step);
  packet.interpolate = opts.interpolate;
  packet.renderLoad = opts.renderLoad;
  if (packet.step < Step::kSimulationThread)
    packet.flock = flockSnapshot;
  else if (lockstep())
    packet.flock = lockstepFlock;
  if (packet.step >= Step::kRenderThread && settings.overlay &&
      uiOverlay->isVisible()) {
    // Those that only the pool still knows are not used any more.
    const auto unused =
        std::remove_if(uiPool.begin(), uiPool.end(),
                       [](const auto& ui) { return ui.use_count() == 1; });
    std::atomic_thread_fence(std::memory_order_acquire);
    uiPool.erase(unused, uiPool.end());
    packet.ui = uiPool.emplace_back(
        std::make_shared<const UiDrawData>(*ImGui::GetDrawData()));
  }
  packet.ubo.projection = camera.getProjection();
  packet.ubo.view = camera.getView();
  packet.ubo.lightDirection =
      glm::vec4(glm::normalize(glm::vec3{0.55f, -0.22f, 1.f}), 0.f);
  return packet;
}

void VgeExample::renderLoopOnThread() {
  try {
    std::optional<FramePacket> packet;
    while (true) {
      {
        std::unique_lock lock(renderMutex);
        // Without a new packet the last one is drawn again, with newer birds:
        // the picture goes on moving while the main thread is busy.
        renderWake.wait(lock, [&] {
          return renderQuit || pendingPacket || (packet && !lockstep());
        });
        if (renderQuit) break;
        if (pendingPacket) {
          packet = std::move(pendingPacket);
          pendingPacket.reset();
        }
      }
      mainWake.notify_all();
      drawFrame(*packet, Timeline::kRender);
    }
  } catch (...) {
    std::lock_guard lock(renderMutex);
    renderError = std::current_exception();
  }
  {
    std::lock_guard lock(renderMutex);
    renderEnded = true;
  }
  mainWake.notify_all();
}

// GLFW can only be asked for the size of the window on the main thread, and
// everybody has to stop using the old swapchain: the render thread waits here
// until the main thread has replaced it.
void VgeExample::swapChainOutdated() {
  if (std::this_thread::get_id() == mainThread) {
    windowResize();
    return;
  }
  std::unique_lock lock(renderMutex);
  resizeNeeded = true;
  mainWake.notify_all();
  renderWake.wait(lock, [this] { return !resizeNeeded; });
}

template <typename Condition>
void VgeExample::serveRenderThread(const Condition& condition) {
  std::unique_lock lock(renderMutex);
  while (true) {
    mainWake.wait(lock, [&] { return resizeNeeded || condition(); });
    if (!resizeNeeded) return;
    lock.unlock();
    windowResize();
    lock.lock();
    resizeNeeded = false;
    renderWake.notify_all();
  }
}

void VgeExample::drawFrame(const FramePacket& packet, uint32_t row) {
  {
    Timeline::Scope scope(timeline, row, Timeline::Work::kWait);
    const vk::Result result =
        device.waitForFences(*waitFences[currentFrameIndex], VK_TRUE,
                             std::numeric_limits<uint64_t>::max());
    assert(result != vk::Result::eTimeout && "Timed out: waitFence");
    device.resetFences(*waitFences[currentFrameIndex]);
    prepareFrame();
  }
  {
    Timeline::Scope scope(timeline, row, Timeline::Work::kRecord);
    const auto start = Clock::now();
    std::memcpy(uniformBuffers[currentFrameIndex]->getMappedData(), &packet.ubo,
                sizeof(FrameUbo));
    burn(packet.renderLoad);
    // As late as possible, for the newest state
    const FlockSnapshot flock = packet.flock ? *packet.flock : newestFlock();
    float alpha = 1.f;
    if (!lockstep() && packet.interpolate && flock.interval.count() > 0) {
      // Between two known states, so the picture is one step behind. The time
      // since the last step says how far the next one has come.
      alpha = glm::clamp(std::chrono::duration<float>(start - flock.time) /
                             std::chrono::duration<float>(flock.interval),
                         0.f, 1.f);
    }
    recordCommands(packet, flock, alpha);
    recordTime.add(milliseconds(Clock::now() - start));
  }
  Timeline::Scope scope(timeline, row, Timeline::Work::kSubmit);
  const vk::PipelineStageFlags waitStage =
      vk::PipelineStageFlagBits::eColorAttachmentOutput;
  queue.submit(vk::SubmitInfo(*presentCompleteSemaphores[currentFrameIndex],
                              waitStage, *drawCmdBuffers[currentFrameIndex],
                              *renderCompleteSemaphores[currentFrameIndex]),
               *waitFences[currentFrameIndex]);
  submitFrame();

  const auto now = Clock::now();
  if (++drawnFrames > 30) {  // without the start
    const float interval = milliseconds(now - lastFrame);
    frameInterval.add(interval);
    longestInterval = std::max(longestInterval, interval);
  }
  lastFrame = now;
}

void VgeExample::recordBirds(const vk::raii::CommandBuffer& cmd,
                             const FlockSnapshot& flock, float alpha,
                             size_t first, size_t last) {
  // A secondary command buffer inherits nothing of this from the primary one.
  vgeu::setFullViewport(cmd, swapChainData->swapChainExtent);
  cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *birdPipeline);
  cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *pipelineLayout, 0,
                         (*descriptors)[currentFrameIndex], nullptr);
  for (size_t i = first; i < last; i++) {
    const Bird& from = (*flock.previous)[i];
    const Bird& to = (*flock.current)[i];
    const BirdConstants constants{
        glm::vec4(glm::mix(from.position, to.position, alpha),
                  glm::mix(from.phase, to.phase, alpha)),
        glm::vec4(glm::mix(from.velocity, to.velocity, alpha), to.hue)};
    cmd.pushConstants<BirdConstants>(
        *pipelineLayout, vk::ShaderStageFlagBits::eVertex, 0, constants);
    // NOTE: instancing would draw all of them with one call. Many calls are
    // the point here, they stand for a scene with many different objects.
    cmd.draw(18, 1, 0, 0);
  }
}

void VgeExample::recordCommands(const FramePacket& packet,
                                const FlockSnapshot& flock, float alpha) {
  const vk::raii::CommandBuffer& cmd = drawCmdBuffers[currentFrameIndex];
  const size_t birdCount = flock.current->size();

  std::array<vk::ClearValue, 2> clearValues;
  clearValues[0].color = vk::ClearColorValue(0.f, 0.f, 0.f, 1.f);
  clearValues[1].depthStencil = vk::ClearDepthStencilValue(1.f, 0);
  const vk::RenderPassBeginInfo renderPassBeginInfo(
      *renderPass, *frameBuffers[currentImageIndex],
      vk::Rect2D({0, 0}, swapChainData->swapChainExtent), clearValues);

  const auto recordSky = [&](const vk::raii::CommandBuffer& target) {
    vgeu::setFullViewport(target, swapChainData->swapChainExtent);
    target.bindPipeline(vk::PipelineBindPoint::eGraphics, *skyPipeline);
    target.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *pipelineLayout,
                              0, (*descriptors)[currentFrameIndex], nullptr);
    target.draw(3, 1, 0, 0);
  };

  if (packet.step == Step::kSingleThread) {
    cmd.begin({});
    cmd.beginRenderPass(renderPassBeginInfo, vk::SubpassContents::eInline);
    recordSky(cmd);
    recordBirds(cmd, flock, alpha, 0, birdCount);
    drawUI(cmd);
    cmd.endRenderPass();
    cmd.end();
    return;
  }

  // The secondary buffers continue a render pass that the primary one begins,
  // so they have to know which one.
  const vk::CommandBufferInheritanceInfo inheritance(
      *renderPass, 0, *frameBuffers[currentImageIndex]);
  const vk::CommandBufferBeginInfo secondaryBegin(
      vk::CommandBufferUsageFlagBits::eOneTimeSubmit |
          vk::CommandBufferUsageFlagBits::eRenderPassContinue,
      &inheritance);

  // The GPU has finished this frame (see the fence), all buffers can go.
  std::vector<RecordingSlot>& frameSlots = slots[currentFrameIndex];
  const uint32_t parts = threadPool ? threadPool->size() : 1;
  const auto recordPart = [&](uint32_t part) {
    RecordingSlot& slot = frameSlots[part];
    slot.pool.reset();
    const vk::raii::CommandBuffer& secondary = slot.buffers[0];
    secondary.begin(secondaryBegin);
    recordBirds(secondary, flock, alpha, birdCount * part / parts,
                birdCount * (part + 1) / parts);
    secondary.end();
  };

  if (threadPool) {
    threadPool->runOnAll([&](uint32_t thread) {
      Timeline::Scope scope(timeline, Timeline::kWorkers + thread,
                            Timeline::Work::kRecord);
      recordPart(thread);
    });
  } else {
    recordPart(0);
  }

  RecordingSlot& own = frameSlots[kMaxRecordThreads];
  own.pool.reset();
  own.buffers[0].begin(secondaryBegin);
  recordSky(own.buffers[0]);
  own.buffers[0].end();
  own.buffers[1].begin(secondaryBegin);
  if (packet.ui) {
    ImGui_ImplVulkan_RenderDrawData(
        const_cast<ImDrawData*>(&packet.ui->data),
        static_cast<VkCommandBuffer>(*own.buffers[1]));
  } else if (packet.step < Step::kRenderThread) {
    drawUI(own.buffers[1]);
  }
  own.buffers[1].end();

  // The primary buffer decides the order, whichever thread was faster.
  std::vector<vk::CommandBuffer> secondaries{*own.buffers[0]};
  for (uint32_t i = 0; i < parts; i++)
    secondaries.push_back(*frameSlots[i].buffers[0]);
  secondaries.push_back(*own.buffers[1]);
  cmd.begin({});
  cmd.beginRenderPass(renderPassBeginInfo,
                      vk::SubpassContents::eSecondaryCommandBuffers);
  cmd.executeCommands(secondaries);
  cmd.endRenderPass();
  cmd.end();
}

void VgeExample::renderLoopEnding() {
  stopThreads();
  if (maxFrames) {
    std::cout << "Recording: " << recordTime.get()
              << " ms, simulation: " << simulationTime.get() << " ms"
              << std::endl;
    std::cout << "Between frames: " << frameInterval.get()
              << " ms, longest: " << longestInterval << " ms" << std::endl;
  }
}

void VgeExample::onUpdateUIOverlay() {
  guiStart = Clock::now();
  ImGui::SetWindowSize(ImVec2(430.f, 600.f), ImGuiCond_FirstUseEver);
  int stepIndex = opts.step - 1;
  if (ImGui::Combo("step", &stepIndex, kStepNames,
                   static_cast<int>(Step::kCount)))
    opts.step = stepIndex + 1;
  ImGui::SliderInt("birds", &opts.birdCount, 256, 65536, "%d",
                   ImGuiSliderFlags_Logarithmic);
  if (opts.step >= static_cast<int>(Step::kParallelRecording))
    ImGui::SliderInt("recording threads", &opts.recordThreads, 1,
                     kMaxRecordThreads);
  if (opts.step >= static_cast<int>(Step::kSimulationThread)) {
    ImGui::SliderInt("simulation rate (Hz)", &opts.simulationRate, 5, 240);
    ImGui::Checkbox("interpolate", &opts.interpolate);
  }
  ImGui::Text("pictures   %.2f ms apart", frameInterval.get());
  ImGui::Text("recording  %.2f ms", recordTime.get());
  ImGui::Text("simulation %.2f ms", simulationTime.get());
  if (ImGui::CollapsingHeader("make a thread slow",
                              ImGuiTreeNodeFlags_DefaultOpen)) {
    ImGui::SliderFloat("main (GUI) ms", &opts.mainLoad, 0.f, 50.f, "%.0f");
    ImGui::SliderFloat("simulation ms", &opts.simulationLoad, 0.f, 50.f,
                       "%.0f");
    ImGui::SliderFloat("rendering ms", &opts.renderLoad, 0.f, 50.f, "%.0f");
    if (ImGui::Button("freeze the main thread for 0.5 s")) freezeOnce = true;
  }
  drawTimeline();
}

void VgeExample::drawTimeline() {
  if (!ImGui::CollapsingHeader("threads", ImGuiTreeNodeFlags_DefaultOpen))
    return;
  constexpr float kWindow = 50.f;  // ms
  static const std::array<ImU32, 5> colors{
      IM_COL32(120, 190, 120, 255), IM_COL32(235, 150, 70, 255),
      IM_COL32(90, 90, 100, 255), IM_COL32(90, 150, 235, 255),
      IM_COL32(200, 110, 200, 255)};
  static const std::array<const char*, 5> names{"GUI", "simulate", "wait",
                                                "record", "submit"};
  for (size_t i = 0; i < names.size(); i++) {
    if (i) ImGui::SameLine();
    ImGui::TextColored(ImColor(colors[i]), "%s", names[i]);
  }

  const auto now = Clock::now();
  const auto spans = timeline.since(
      now - std::chrono::milliseconds(static_cast<int>(kWindow)));
  const bool workers = opts.step >= static_cast<int>(Step::kParallelRecording);
  const uint32_t rows = Timeline::kWorkers + (workers ? opts.recordThreads : 0);
  const float rowHeight = ImGui::GetFontSize() + 2.f;
  const float labelWidth = ImGui::GetFontSize() * 5.5f;
  const ImVec2 origin = ImGui::GetCursorScreenPos();
  const float chartWidth =
      std::max(100.f, ImGui::GetContentRegionAvail().x - labelWidth);
  ImDrawList* list = ImGui::GetWindowDrawList();
  for (uint32_t row = 0; row < rows; row++) {
    const float y = origin.y + row * rowHeight;
    char label[24];
    if (row >= Timeline::kWorkers) {
      snprintf(label, sizeof(label), "worker %u", row - Timeline::kWorkers);
    } else {
      static const char* const fixed[] = {"main", "simulation", "render"};
      snprintf(label, sizeof(label), "%s", fixed[row]);
    }
    list->AddText(ImVec2(origin.x, y), IM_COL32(220, 220, 220, 255), label);
    list->AddRectFilled(
        ImVec2(origin.x + labelWidth, y),
        ImVec2(origin.x + labelWidth + chartWidth, y + rowHeight - 2.f),
        IM_COL32(35, 37, 42, 255));
  }
  for (const auto& span : spans) {
    if (span.row >= rows) continue;
    const auto x = [&](Clock::time_point time) {
      const float t = 1.f - milliseconds(now - time) / kWindow;
      return origin.x + labelWidth + chartWidth * glm::clamp(t, 0.f, 1.f);
    };
    const float y = origin.y + span.row * rowHeight;
    const float left = x(span.start);
    list->AddRectFilled(
        ImVec2(left, y),
        ImVec2(std::max(x(span.end), left + 1.f), y + rowHeight - 2.f),
        colors[static_cast<size_t>(span.work)]);
  }
  ImGui::Dummy(ImVec2(labelWidth + chartWidth, rows * rowHeight));
  ImGui::Text("the last %.0f ms", kWindow);
}

}  // namespace vge

VULKAN_EXAMPLE_MAIN()
