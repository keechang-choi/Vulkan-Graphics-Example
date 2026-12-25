#include "multithreading.hpp"

// std
#include <algorithm>
#include <cassert>
#include <cstring>
#include <limits>

namespace vge {
namespace {
const char* kStepNames[] = {
    "1 one thread",
    "2 secondary buffers",
    "3 parallel recording",
};
constexpr int kMaxRecordThreads = 16;
}  // namespace

VgeExample::VgeExample() : VgeBase() { title = "Multithreading Example"; }

VgeExample::~VgeExample() {}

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
}

void VgeExample::prepare() {
  VgeBase::prepare();
  birds = std::make_shared<const std::vector<Bird>>(
      Flock::createBirds(opts.birdCount));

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
  if (static_cast<int>(birds->size()) != opts.birdCount) {
    birds = std::make_shared<const std::vector<Bird>>(
        Flock::createBirds(opts.birdCount));
  }
  step = static_cast<Step>(opts.step);
  const uint32_t threads =
      step >= Step::kParallelRecording ? opts.recordThreads : 0;
  if ((threadPool ? threadPool->size() : 0) != threads)
    threadPool = threads ? std::make_unique<ThreadPool>(threads) : nullptr;
}

void VgeExample::viewChanged() {
  camera.setAspectRatio(static_cast<float>(width) / static_cast<float>(height));
}

void VgeExample::render() {
  if (!prepared) return;
  applyOptions();
  simulateOnThisThread();
  drawFrame(createPacket());
}

void VgeExample::simulateOnThisThread() {
  if (paused || frameTimer <= 0.f) return;
  Timeline::Scope scope(timeline, Timeline::kMain, Timeline::Work::kSimulate);
  const auto start = Clock::now();
  auto next = std::make_shared<std::vector<Bird>>();
  flock.step(*birds, *next, flockParameters, std::min(frameTimer, 1.f / 30.f));
  birds = next;
  simulationTime.add(milliseconds(Clock::now() - start));
}

FramePacket VgeExample::createPacket() {
  FramePacket packet;
  packet.step = step;
  packet.birds = birds;
  packet.ubo.projection = camera.getProjection();
  packet.ubo.view = camera.getView();
  packet.ubo.lightDirection =
      glm::vec4(glm::normalize(glm::vec3{0.55f, -0.22f, 1.f}), 0.f);
  return packet;
}

void VgeExample::drawFrame(const FramePacket& packet) {
  const uint32_t row = Timeline::kMain;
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
    recordCommands(packet);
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
}

void VgeExample::recordBirds(const vk::raii::CommandBuffer& cmd,
                             const FramePacket& packet, size_t first,
                             size_t last) {
  // A secondary command buffer inherits nothing of this from the primary one.
  vgeu::setFullViewport(cmd, swapChainData->swapChainExtent);
  cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *birdPipeline);
  cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *pipelineLayout, 0,
                         (*descriptors)[currentFrameIndex], nullptr);
  const std::vector<Bird>& flockBirds = *packet.birds;
  for (size_t i = first; i < last; i++) {
    const Bird& bird = flockBirds[i];
    const BirdConstants constants{glm::vec4(bird.position, bird.phase),
                                  glm::vec4(bird.velocity, bird.hue)};
    cmd.pushConstants<BirdConstants>(
        *pipelineLayout, vk::ShaderStageFlagBits::eVertex, 0, constants);
    // NOTE: instancing would draw all of them with one call. Many calls are
    // the point here, they stand for a scene with many different objects.
    cmd.draw(18, 1, 0, 0);
  }
}

void VgeExample::recordCommands(const FramePacket& packet) {
  const vk::raii::CommandBuffer& cmd = drawCmdBuffers[currentFrameIndex];
  const size_t birdCount = packet.birds->size();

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
    recordBirds(cmd, packet, 0, birdCount);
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
    recordBirds(secondary, packet, birdCount * part / parts,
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
  drawUI(own.buffers[1]);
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
  if (maxFrames) {
    std::cout << "Recording: " << recordTime.get()
              << " ms, simulation: " << simulationTime.get() << " ms"
              << std::endl;
  }
}

void VgeExample::onUpdateUIOverlay() {
  ImGui::SetWindowSize(ImVec2(430.f, 420.f), ImGuiCond_FirstUseEver);
  int stepIndex = opts.step - 1;
  if (ImGui::Combo("step", &stepIndex, kStepNames,
                   static_cast<int>(Step::kCount)))
    opts.step = stepIndex + 1;
  ImGui::SliderInt("birds", &opts.birdCount, 256, 65536, "%d",
                   ImGuiSliderFlags_Logarithmic);
  if (opts.step >= static_cast<int>(Step::kParallelRecording))
    ImGui::SliderInt("recording threads", &opts.recordThreads, 1,
                     kMaxRecordThreads);
  ImGui::Text("recording  %.2f ms", recordTime.get());
  ImGui::Text("simulation %.2f ms", simulationTime.get());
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
  const uint32_t rows =
      Timeline::kWorkers + (threadPool ? threadPool->size() : 0);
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
