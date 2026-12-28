#pragma once

#include "vgeu_buffer.hpp"
#include "vgeu_camera.hpp"
#include "vgeu_keyboard_movement_controller.hpp"
#include "vgeu_ui_overlay.hpp"
#include "vgeu_utils.hpp"
#include "vgeu_window.hpp"

// libs
#include <CLI11/CLI11.hpp>
#include <Vulkan-Hpp/vulkan/vulkan.hpp>
#include <Vulkan-Hpp/vulkan/vulkan_raii.hpp>

// std
#include <atomic>
#include <chrono>
#include <memory>
#include <optional>
#include <stdexcept>

namespace vge {
class VgeBase {
public:
  // TODO: make it const, temporarily non-const to check FPS.
  uint32_t MAX_CONCURRENT_FRAMES = 2;

  VgeBase();
  ~VgeBase();

  virtual void setupCommandLineParser(CLI::App& app);
  // initVulkan vk instance
  // device, queue, sema
  virtual void initVulkan();
  virtual void getEnabledExtensions();
  virtual void getEnabledFeatures();

  // virtual prepare vk resources
  // swapchain, commandPool, commandBuffers, Synch Primitives
  // DepthStencil, RenderPass, PipelineCache, FrameBuffer
  // UI overlay
  virtual void prepare();
  // renderLoop
  // msg handle if necessary
  // resize and frameTime
  // view update
  // render, camera update, UI update,
  void renderLoop();
  // The parts of renderLoop(), for the browser, which calls every frame itself.
  void beginRenderLoop();
  // false: the example ends or restarts
  bool renderFrame();
  void endRenderLoop();

  virtual void windowResized();
  virtual void viewChanged();
  virtual void render() = 0;
  virtual void buildCommandBuffers();
  // Before the final wait for the GPU: examples with threads stop them here.
  virtual void renderLoopEnding() {}
  // The swapchain does not fit to the window any more. Runs on the thread that
  // calls prepareFrame() and submitFrame(), but only the main thread may call
  // windowResize().
  virtual void swapChainOutdated() { windowResize(); }
  std::string getShadersPath();
  std::string getAssetsPath();
  void prepareFrame();
  void submitFrame();
  void drawUI(const vk::raii::CommandBuffer& commandBuffer);
  virtual void onUpdateUIOverlay();
  // More fonts for the user interface. The first one is the default.
  virtual void addFonts() {}

  uint32_t width = 1280;
  uint32_t height = 1080;
  // Run without a window or display and render into offscreen images.
  bool headless = false;
  // Exit after this many frames.
  std::optional<uint32_t> maxFrames;
  // Write the last frame to this PNG file.
  std::string screenshotPath;
  // Constant time step in seconds instead of the measured frame time.
  std::optional<float> fixedDt;
  std::optional<bool> showUi;
  std::string shaderLanguage = "glsl";  // --shaders
  std::optional<int> winX;
  std::optional<int> winY;
  std::string title = "Vulkan Example KC";
  std::string name = "vulkanExample";
  uint32_t apiVersion = VK_API_VERSION_1_3;
  float frameTimer = 0.0f;
  bool prepared = false;
  bool resized = false;
  bool viewUpdated = false;
  float timer = 0.0f;
  float timerSpeed = 0.25f;
  bool paused = false;
  vgeu::VgeuCamera camera;
  vgeu::KeyBoardMovementController cameraController{};
  // Viewer pose the camera is rebuilt from every frame; set it together with
  // the camera to move the view after start-up.
  vgeu::TransformComponent viewerTransform{};
  bool restart = false;
  vgeu::MouseData mouseData;

  struct Settings {
// WebGPU always validates.
#if defined(NDEBUG) || defined(__EMSCRIPTEN__)
    bool validation = false;
#else
    bool validation = true;
#endif
    bool overlay = true;
  } settings;

protected:
  std::unique_ptr<vk::raii::Context> context;
  vk::raii::Instance instance = nullptr;
  vk::raii::DebugUtilsMessengerEXT debugUtilsMessenger = nullptr;
  vk::raii::PhysicalDevice physicalDevice = nullptr;
  vk::PhysicalDeviceFeatures enabledFeatures{};
  std::vector<const char*> enabledDeviceExtensions;
  std::vector<std::string> supportedDeviceExtensions;
  vk::raii::Device device = nullptr;
  // NOTE: not sure, but vma alloctor should be destructed before the device's.
  std::unique_ptr<vgeu::VgeuAllocator> globalAllocator;
  // Set in getEnabledFeatures(), as buffer addresses need one.
  VmaAllocatorCreateFlags allocatorFlags = 0;
  vgeu::QueueFamilyIndices queueFamilyIndices;
  void* deviceCreatepNextChain = nullptr;
  vk::raii::Queue queue = nullptr;
  vk::raii::CommandPool commandPool = nullptr;
  bool requiresStencil{false};
  vk::Format depthFormat;

  // synchronization objects

  std::vector<vk::raii::Semaphore> presentCompleteSemaphores;
  std::vector<vk::raii::Semaphore> renderCompleteSemaphores;
  std::vector<vk::raii::Fence> waitFences;

  vk::raii::SurfaceKHR surface = nullptr;
  std::unique_ptr<vgeu::VgeuWindow> vgeuWindow;

  // prepare
  std::unique_ptr<vgeu::SwapChainData> swapChainData;
  // NOTE: order matters cmd pool and cmd buffers
  vk::raii::CommandPool cmdPool = nullptr;
  // vector
  vk::raii::CommandBuffers drawCmdBuffers = nullptr;
  std::unique_ptr<vgeu::VgeuImage> depthStencil;
  vk::raii::RenderPass renderPass = nullptr;
  vk::raii::PipelineCache pipelineCache = nullptr;
  std::vector<vk::raii::Framebuffer> frameBuffers;
  vk::raii::DescriptorPool descriptorPool = nullptr;

  // NOTE: declaration order matters.
  std::unique_ptr<vgeu::UIOverlay> uiOverlay;

  uint32_t frameCounter = 0;
  uint32_t lastFPS = 0;
  std::chrono::time_point<std::chrono::high_resolution_clock> lastTimestamp,
      tPrevEnd;

  uint32_t currentFrameIndex = 0;
  uint32_t currentImageIndex;

  void windowResize();
  uint32_t getSubmittedFrames() const { return submittedFrames; }

private:
  std::unique_ptr<vgeu::SwapChainData> createSwapChain();
  void updateUIOverlay();
  // TODO: check it necessary
  uint32_t destWidth;
  uint32_t destHeight;
  // Atomic for examples that call submitFrame() on another thread.
  std::atomic<uint32_t> submittedFrames{0};
  // Reported average: without the slower first frames and without the last one,
  // which may write the screenshot.
  uint32_t warmUpFrames = 0;
  std::chrono::time_point<std::chrono::high_resolution_clock> measureStart,
      measureEnd;
};
}  // namespace vge

#include "vge_main.hpp"
