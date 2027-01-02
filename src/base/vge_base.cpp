#include "vge_base.hpp"

#include "vgeu_platform.hpp"
#include "vgeu_utils.hpp"

// libs
#include <CLI11/CLI11.hpp>
#include <Vulkan-Hpp/vulkan/vulkan.hpp>
#include <Vulkan-Hpp/vulkan/vulkan_raii.hpp>

// std
#include <cassert>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <tuple>

namespace vge {
VgeBase::VgeBase() {
  std::cout << "=============== Created: Vulkan Example Base ==============="
            << std::endl;
  std::cout << "FileSystem::CurrentPath: " << std::filesystem::current_path()
            << std::endl;
}
VgeBase::~VgeBase() {
  // need to destroy non-RAII object created
  // NOTE: but order matters. members will be destroyed after this block.
}

void VgeBase::initVulkan() {
  // NOTE: shoud be created before instance for getting required extensions;
  if (headless || !screenshotPath.empty()) {
    if (!maxFrames) maxFrames = 60;
  }
  if (headless) {
    vgeu::disableErrorDialogs();
    if (!fixedDt) fixedDt = 1.f / 60.f;
  }
  vgeuWindow =
      std::make_unique<vgeu::VgeuWindow>(width, height, title, headless);
  if (winX.has_value() && winY.has_value()) {
    vgeuWindow->setPosition(*winX, *winY);
  }
  // NOTE: all vk::raii class have no copy assignment operator.
  // -> omit std::move
#if VULKAN_HPP_ENABLE_DYNAMIC_LOADER_TOOL
  context = std::make_unique<vk::raii::Context>();
#else
  context = std::make_unique<vk::raii::Context>(vkGetInstanceProcAddr);
#endif
  instance = vgeu::createInstance(*context, title, title, settings.validation,
                                  apiVersion);

  if (settings.validation) {
    debugUtilsMessenger = vgeu::setupDebugMessenger(instance);
  }

  // select gpu
  physicalDevice = vk::raii::PhysicalDevices(instance).front();
  {
    std::vector<vk::ExtensionProperties> extensions(
        physicalDevice.enumerateDeviceExtensionProperties(nullptr));
    for (auto ext : extensions) {
      supportedDeviceExtensions.push_back(ext.extensionName);
    }
  }
  getEnabledExtensions();
  getEnabledFeatures();
  std::vector<vk::QueueFamilyProperties> queueFamilyProperties =
      physicalDevice.getQueueFamilyProperties();

  queueFamilyIndices = vgeu::findQueueFamilyIndices(
      queueFamilyProperties,
      vk::QueueFlagBits::eGraphics | vk::QueueFlagBits::eCompute);

  device = vgeu::createLogicalDevice(
      physicalDevice, queueFamilyIndices, supportedDeviceExtensions,
      enabledDeviceExtensions, &enabledFeatures, deviceCreatepNextChain, true,
      vk::QueueFlagBits::eGraphics | vk::QueueFlagBits::eCompute);

  queue = vk::raii::Queue(device, queueFamilyIndices.graphics, 0);
  // TODO: check flag transient for performance.
  vk::CommandPoolCreateInfo cmdPoolCI(
      vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
      queueFamilyIndices.graphics);
  commandPool = vk::raii::CommandPool(device, cmdPoolCI);
  depthFormat = vgeu::pickDepthFormat(physicalDevice, requiresStencil);

  // surface
  if (!headless) {
    VkSurfaceKHR surface_;
    vgeuWindow->createWindowSurface(static_cast<VkInstance>(*instance),
                                    &surface_);
    surface = vk::raii::SurfaceKHR(instance, surface_);
  }

  globalAllocator = std::make_unique<vgeu::VgeuAllocator>(
      static_cast<VkDevice>(*device),
      static_cast<VkPhysicalDevice>(*physicalDevice),
      static_cast<VkInstance>(*instance), apiVersion, allocatorFlags);
}

void VgeBase::getEnabledExtensions() {};
void VgeBase::getEnabledFeatures() {};

void VgeBase::prepare() {
  std::cout << "Call: prepare" << std::endl;
  // NOTE: first graphicsQueue supports present?
  swapChainData = createSwapChain();
  std::cout << "SwapChain image count: " << swapChainData->images.size()
            << std::endl;

  depthStencil = std::make_unique<vgeu::VgeuImage>(
      device, globalAllocator->getAllocator(), depthFormat,
      swapChainData->swapChainExtent, vk::ImageTiling::eOptimal,
      vk::ImageUsageFlagBits::eDepthStencilAttachment,
      vk::ImageLayout::eUndefined, VmaMemoryUsage::VMA_MEMORY_USAGE_AUTO,
      VmaAllocationCreateFlagBits::VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT,
      vk::ImageAspectFlagBits::eDepth, 1);

  renderPass =
      vgeu::createRenderPass(device, swapChainData->colorFormat, depthFormat);

  pipelineCache =
      vk::raii::PipelineCache(device, vk::PipelineCacheCreateInfo());

  // CHECK: vector move assigment operator and validity
  frameBuffers = vgeu::createFramebuffers(
      device, renderPass, swapChainData->imageViews,
      &depthStencil->getImageView(), swapChainData->swapChainExtent);

  // create command pool
  vk::CommandPoolCreateInfo cmdPoolCI(
      vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
      queueFamilyIndices.graphics);
  cmdPool = vk::raii::CommandPool(device, cmdPoolCI);

  // NOTE: using frames in flight ,not the image count

  // create command buffer
  vk::CommandBufferAllocateInfo cmdBufferAI(
      *cmdPool, vk::CommandBufferLevel::ePrimary, MAX_CONCURRENT_FRAMES);
  drawCmdBuffers = vk::raii::CommandBuffers(device, cmdBufferAI);

  // synch primitives

  presentCompleteSemaphores.reserve(MAX_CONCURRENT_FRAMES);
  renderCompleteSemaphores.reserve(MAX_CONCURRENT_FRAMES);
  for (int i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    presentCompleteSemaphores.emplace_back(device, vk::SemaphoreCreateInfo());
    renderCompleteSemaphores.emplace_back(device, vk::SemaphoreCreateInfo());
  }

  vk::FenceCreateInfo fenceCI(vk::FenceCreateFlagBits::eSignaled);
  waitFences.reserve(MAX_CONCURRENT_FRAMES);
  for (int i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    waitFences.emplace_back(device, fenceCI);
  }

  // UI overlay
  if (settings.overlay) {
    uiOverlay = std::make_unique<vgeu::UIOverlay>(
        device, headless ? nullptr : vgeuWindow->getGLFWwindow(), instance,
        queue, physicalDevice, renderPass, pipelineCache, commandPool,
        std::max(2u, MAX_CONCURRENT_FRAMES), [this] { addFonts(); });
    uiOverlay->setVisible(showUi.value_or(!headless));
  }
}

void VgeBase::renderLoop() {
  beginRenderLoop();
  while (renderFrame()) {
  }
  endRenderLoop();
}

void VgeBase::beginRenderLoop() {
  std::cout << "Call: render loop" << std::endl;
  destWidth = width;
  destHeight = height;

  viewerTransform = {};
  viewerTransform.translation = camera.getPosition();
  viewerTransform.rotation = camera.getRotationYXZ();

  warmUpFrames = maxFrames ? std::min(*maxFrames / 4, 30u) : 0;
  measureStart = std::chrono::high_resolution_clock::now();
  measureEnd = measureStart;
  tPrevEnd = measureStart;
}

bool VgeBase::renderFrame() {
  if (vgeuWindow->shouldClose()) return false;
  glfwPollEvents();
#ifdef __EMSCRIPTEN__
  // Nothing in the frame waits for the display, the browser does it between
  // the frames. A hidden tab gets none for a long time.
  auto tStart = std::max(tPrevEnd, std::chrono::high_resolution_clock::now() -
                                       std::chrono::milliseconds(100));
#else
  auto tStart = std::chrono::high_resolution_clock::now();
#endif
  if (viewUpdated) {
    viewUpdated = false;
    viewChanged();
  }
  mouseData = vgeuWindow->getMouseInputs();

  // UI overlay update
  updateUIOverlay();
  if (restart) return false;

  // NOTE: submitting cmd should be called after ui render()
  render();
  frameCounter++;
  auto tEnd = std::chrono::high_resolution_clock::now();
  auto tDiff = std::chrono::duration<double, std::milli>(tEnd - tStart).count();
  frameTimer = fixedDt.value_or(tDiff / 1000.0f);
  if (resized) {
    frameTimer = 0.f;
    resized = false;
  }
  paused = vgeuWindow->isPaused();

  // camera update
  if (cameraController.moveInPlaneXZ(vgeuWindow->getGLFWwindow(), frameTimer,
                                     viewerTransform)) {
    viewUpdated = true;
  }

  camera.setViewYXZ(viewerTransform.translation, viewerTransform.rotation);

  // Convert to clamped timer value
  if (!paused) {
    timer += timerSpeed * frameTimer;
    if (timer > 1.0) {
      timer -= 1.0f;
    }
  }
  float fpsTimer =
      std::chrono::duration<double, std::milli>(tEnd - lastTimestamp).count();
  if (fpsTimer > 1000.0f) {
    lastFPS = (float)frameCounter * (1000.0f / fpsTimer);
    frameCounter = 0;
    lastTimestamp = tEnd;
  }
  tPrevEnd = tEnd;
  if (maxFrames && submittedFrames >= *maxFrames) return false;
  return true;
}

void VgeBase::endRenderLoop() {
  renderLoopEnding();
  device.waitIdle();
  if (maxFrames && submittedFrames > warmUpFrames + 1) {
    const std::chrono::duration<double, std::milli> elapsed =
        measureEnd - measureStart;
    const uint32_t measured =
        std::min(submittedFrames.load(), *maxFrames) - warmUpFrames - 1;
    std::cout << "Average frame time: " << elapsed.count() / measured
              << " ms over " << measured << " frames" << std::endl;
  }
}

std::unique_ptr<vgeu::SwapChainData> VgeBase::createSwapChain() {
  const vk::Extent2D extent(width, height);
  const vk::ImageUsageFlags usage = vk::ImageUsageFlagBits::eColorAttachment |
                                    vk::ImageUsageFlagBits::eTransferSrc;
  if (headless) {
    return std::make_unique<vgeu::SwapChainData>(
        physicalDevice, device, extent, usage, MAX_CONCURRENT_FRAMES + 1);
  }
  return std::make_unique<vgeu::SwapChainData>(
      physicalDevice, device, surface, extent, usage,
      swapChainData ? &swapChainData->swapChain : nullptr,
      queueFamilyIndices.graphics, queueFamilyIndices.graphics);
}

void VgeBase::windowResize() {
  vgeuWindow->waitMinimized();
  // TODO: handle dest size for other platforms.
  vk::Extent2D extent = vgeuWindow->getExtent();

  destWidth = extent.width;
  destHeight = extent.height;

  if (!prepared) {
    return;
  }
  prepared = false;
  resized = true;
  device.waitIdle();

  width = destWidth;
  height = destHeight;
  // recreate swpchain
  // NOTE: unique_ptr move assignment
  swapChainData = createSwapChain();

  // recreate framebuffers
  depthStencil = std::make_unique<vgeu::VgeuImage>(
      device, globalAllocator->getAllocator(), depthFormat,
      swapChainData->swapChainExtent, vk::ImageTiling::eOptimal,
      vk::ImageUsageFlagBits::eDepthStencilAttachment,
      vk::ImageLayout::eUndefined, VmaMemoryUsage::VMA_MEMORY_USAGE_AUTO,
      VmaAllocationCreateFlagBits::VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT,
      vk::ImageAspectFlagBits::eDepth, 1);

  frameBuffers = vgeu::createFramebuffers(
      device, renderPass, swapChainData->imageViews,
      &depthStencil->getImageView(), swapChainData->swapChainExtent);

  if (width > 0 && height > 0) {
    if (settings.overlay) {
      uiOverlay->resize(width, height);
    }
  }

  device.waitIdle();

  // camera aspect ratio update
  if (width > 0 && height > 0) {
    camera.setAspectRatio(static_cast<float>(width) /
                          static_cast<float>(height));
  }
  windowResized();
  viewChanged();
  prepared = true;
}
void VgeBase::windowResized() {}
void VgeBase::viewChanged() {}
void VgeBase::prepareFrame() {
  if (headless) {
    // Stands in for the acquire, which signals this semaphore.
    currentImageIndex = submittedFrames % swapChainData->images.size();
    queue.submit(vk::SubmitInfo(nullptr, nullptr, nullptr,
                                *presentCompleteSemaphores[currentFrameIndex]));
    return;
  }
  // NOTE: eErrorOutOfDateKHR raise exceptions in vulkan-hpp
  // https://github.com/KhronosGroup/Vulkan-Hpp/issues/599
  while (true) {
    try {
      // eSuboptimalKHR also returns an image; submitFrame() resizes then.
      currentImageIndex =
          swapChainData->swapChain
              .acquireNextImage(std::numeric_limits<uint64_t>::max(),
                                *presentCompleteSemaphores[currentFrameIndex])
              .second;
      return;
    } catch (const vk::OutOfDateKHRError&) {
      // No image was acquired: the frame needs one from the new swapchain.
      swapChainOutdated();
    }
  }
}

// submit presentation queue
void VgeBase::submitFrame() {
  submittedFrames++;
  if (maxFrames) {
    const auto now = std::chrono::high_resolution_clock::now();
    if (submittedFrames == warmUpFrames + 1) measureStart = now;
    measureEnd = now;  // an example may end earlier or later than planned
  }
  if (!screenshotPath.empty() && submittedFrames == maxFrames) {
    vgeu::savePresentImage(physicalDevice, device, commandPool, queue,
                           swapChainData->images[currentImageIndex],
                           swapChainData->colorFormat,
                           swapChainData->swapChainExtent, screenshotPath);
    std::cout << "Screenshot: " << screenshotPath << std::endl;
  }
  if (headless) {
    // Stands in for the present, which waits for this semaphore.
    const vk::PipelineStageFlags waitStage =
        vk::PipelineStageFlagBits::eAllCommands;
    queue.submit(vk::SubmitInfo(*renderCompleteSemaphores[currentFrameIndex],
                                waitStage));
    currentFrameIndex = (currentFrameIndex + 1) % MAX_CONCURRENT_FRAMES;
    return;
  }
  vk::PresentInfoKHR presentInfoKHR(
      *renderCompleteSemaphores[currentFrameIndex], *swapChainData->swapChain,
      currentImageIndex);
  // NOTE: eErrorOutOfDateKHR raise exceptions in vulkan-hpp
  // https://github.com/KhronosGroup/Vulkan-Hpp/issues/599
  vk::Result result;
  try {
    result = queue.presentKHR(presentInfoKHR);
  } catch (const vk::OutOfDateKHRError& e) {
    result = vk::Result::eErrorOutOfDateKHR;
  }

  currentFrameIndex = (currentFrameIndex + 1) % MAX_CONCURRENT_FRAMES;

  if ((result == vk::Result::eErrorOutOfDateKHR) ||
      (result == vk::Result::eSuboptimalKHR)) {
    swapChainOutdated();
    if (result == vk::Result::eErrorOutOfDateKHR) {
      return;
    }
  } else {
    assert((result == vk::Result::eSuccess) &&
           "failed to acquire swap chain image!");
  }
  // queue wait idle
  // queue.waitIdle();
}
void VgeBase::buildCommandBuffers() {}

void VgeBase::updateUIOverlay() {
  if (!settings.overlay) return;
  uiOverlay->newFrame(width, height, fixedDt.value_or(1.f / 60.f));
  ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0);
  ImGui::SetNextWindowPos(
      ImVec2(10 * uiOverlay->getScale(), 10 * uiOverlay->getScale()));
#ifdef __EMSCRIPTEN__
  // It would cover most of a phone, and the buttons of web/controls.js.
  ImGui::SetNextWindowCollapsed(width < 700 || height < 600,
                                ImGuiCond_FirstUseEver);
#endif
  ImGui::Begin("Vulkan Example", nullptr,
               0 /*ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoResize |
                   ImGuiWindowFlags_NoMove*/);
  ImGui::TextUnformatted(title.c_str());
  ImGui::TextUnformatted(physicalDevice.getProperties().deviceName);
  if (shaderLanguage == "slang") ImGui::TextUnformatted("Slang shaders");
  ImGui::Text("%.2f ms/frame (%.1d fps)", (1000.0f / lastFPS), lastFPS);

  // ImGui::PushItemWidth(110.0f * uiOverlay->getScale());
  ImGui::PushItemWidth(ImGui::GetFontSize() * -12);
  onUpdateUIOverlay();
  ImGui::PopItemWidth();

  ImGui::End();
  ImGui::PopStyleVar();

  ImGui::Render();
  uiOverlay->update();
}

void VgeBase::drawUI(const vk::raii::CommandBuffer& commandBuffer) {
  if (settings.overlay && uiOverlay->isVisible()) {
    uiOverlay->draw(commandBuffer);
  }
}

void VgeBase::onUpdateUIOverlay() {}

std::string VgeBase::getShadersPath() {
  std::string path = VGE_SHADERS_DIR;
  if (shaderLanguage == "slang") path += "/slang";
  return path;
}
std::string VgeBase::getAssetsPath() { return VGE_ASSETS_DIR; }

void VgeBase::setupCommandLineParser(CLI::App& app) {
  // dummy flag for empty arg "",
  // (some vscode launch inputs may produce empty string arg)
  CLI::retire_option(app, "--vs");

  app.add_option("-v, --validation", settings.validation,
                 "Enable/Disable Validation Layer")
      ->capture_default_str();
  app.add_option("--width", width, "Window Width")->capture_default_str();
  app.add_option("--height", height, "Window Height")->capture_default_str();
  app.add_option("--win-x", winX, "Window X position (visible top-left)");
  app.add_option("--win-y", winY, "Window Y position (visible top-left)");
  app.add_flag("--headless", headless,
               "Render offscreen without a window (fixed time step, UI hidden, "
               "60 frames unless set otherwise)");
  app.add_option("--frames", maxFrames, "Exit after this many frames");
  app.add_option("--screenshot", screenshotPath,
                 "Write the last frame to this PNG file");
  app.add_option("--fixed-dt", fixedDt, "Constant time step in seconds");
  app.add_flag("--ui,!--no-ui", showUi, "Show or hide the UI");
  app.add_option("--shaders", shaderLanguage,
                 "Source language of the shaders, slang only for some examples")
      ->check(CLI::IsMember({"glsl", "slang"}))
      ->capture_default_str();
  app.add_option("-f, --frame", MAX_CONCURRENT_FRAMES, "Max frames in-flight")
      ->capture_default_str();
}

}  // namespace vge