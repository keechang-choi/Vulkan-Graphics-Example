#pragma once

#include "scene.hpp"
#include "vge_base.hpp"
#include "vgeu_build.hpp"
#include "vgeu_compare.hpp"

// std
#include <array>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace vge {

// Every step is another answer to the same question: several transparent
// things cover a pixel, which color does it get?
enum class Method : int {
  kUnordered = 1,  // blended in the order in which they are drawn
  kSorted,         // objects sorted by the CPU
  kPeeling,        // one layer after the other, with the depth buffer
  kLists,          // all fragments of a pixel in a list
  kWeighted,       // a weighted average
  kMoments,        // the distances as a few numbers
  kStochastic,     // covered or not, at random
  kRays,           // a ray that goes through everything
  kCount = kRays,
};

struct Options {
  int step = static_cast<int>(Method::kLists);
  std::string scene = "glass";
  std::optional<int> second;  // the method to compare with
  vgeu::PictureCompare::Settings picture;
  std::vector<float> lensAt;  // only from the command line
  int layers = 8;             // of depth peeling
  int nodes = 12;             // room in the lists, per pixel on average
  int weight = 2;
  int samples = 4;
  bool accumulate = true;
  bool showCount = false;
  int puffs = 400;
  float softness = 1.5f;
  bool paused = false;
  bool statistics = false;
  float time = 0.f;
};

// Matches shaders/oit/frame.glsl.
struct FrameUbo {
  glm::mat4 viewProjection{1.f};
  glm::mat4 inverseView{1.f};
  glm::vec4 lens{0.f};
  glm::uvec4 size{0};
  glm::vec4 bounds{0.f};
};

class VgeExample : public VgeBase {
public:
  VgeExample();
  ~VgeExample();
  void setupCommandLineParser(CLI::App& app) override;
  void setOptions(const std::optional<Options>& options);
  void initVulkan() override;
  void getEnabledExtensions() override;
  void getEnabledFeatures() override;
  void prepare() override;
  void render() override;
  void viewChanged() override;
  void windowResized() override;
  void renderLoopEnding() override;
  void onUpdateUIOverlay() override;

  Options opts{};

private:
  using Image = std::unique_ptr<vgeu::VgeuImage>;
  using Table = std::unique_ptr<vgeu::DescriptorTable>;
  // The picture of a method, and the one to compare it with
  static constexpr uint32_t kSlots = 2;

  void createPasses();
  void createTargets();
  void createDescriptors();
  void createPipelines();
  void writeDescriptors();

  Method first() const { return static_cast<Method>(opts.step); }
  Method second() const;
  bool available(Method method) const {
    return method != Method::kRays || rayTracing;
  }
  bool comparing() const;
  float megabytes(Method method) const;

  void updateBuffers();
  void recordCommands();
  void beginPass(const vk::raii::RenderPass& pass,
                 const vk::raii::Framebuffer& framebuffer,
                 const std::vector<vk::ClearValue>& clearValues);
  void drawObjects(const std::vector<Scene::Run>& runs,
                   const vk::raii::Pipeline& pipeline,
                   vk::PipelineLayout layout, vk::DescriptorSet images = {},
                   glm::uvec2 constants = {});
  void drawFullscreen(const vk::raii::Pipeline& pipeline,
                      vk::PipelineLayout layout, vk::DescriptorSet images,
                      uint32_t constant = 0);
  void recordOpaque();
  // Puts the transparent layers into transparentImages[slot].
  void recordMethod(Method method, uint32_t slot);
  void recordPeeling(uint32_t slot);
  void recordLists(uint32_t slot);
  void recordWeighted(uint32_t slot);
  void recordMoments(uint32_t slot);
  void recordStochastic(uint32_t slot);
  void recordRays(uint32_t slot);

  std::unique_ptr<Scene> scene;
  std::vector<std::unique_ptr<AccelerationStructure>> topLevels;
  bool rayTracing = false;
  const vk::raii::CommandBuffer* cmd = nullptr;  // of this frame
  vk::Extent2D extent;

  vk::raii::Sampler sampler = nullptr;
  vk::Format momentFormat = vk::Format::eR32G32B32A32Sfloat;
  vk::Format totalFormat = vk::Format::eR32Sfloat;

  Image opaqueColor, opaqueDepth;
  std::array<Image, kSlots> transparentImages, results;
  Image peelColor;
  std::array<Image, 2> peelDepths;
  std::unique_ptr<vgeu::VgeuBuffer> headBuffer, nodeBuffer;
  std::vector<std::unique_ptr<vgeu::VgeuBuffer>> countBuffers;
  Image weightedSum, weightedVisible;
  Image momentTotal, moments, momentColor;
  Image sampleColor, sampleDepth, noisy;
  std::array<Image, 2> history;

  struct {
    vk::raii::RenderPass opaque = nullptr;    // color and depth
    vk::raii::RenderPass over = nullptr;      // color, with the opaque depth
    vk::raii::RenderPass weighted = nullptr;  // two colors, the same depth
    vk::raii::RenderPass moments = nullptr;
    vk::raii::RenderPass samples = nullptr;
    vk::raii::RenderPass accumulate = nullptr;
    vk::raii::RenderPass fill = nullptr;   // only color
    vk::raii::RenderPass under = nullptr;  // only color, goes on
  } passes;
  struct {
    vk::raii::Framebuffer opaque = nullptr;
    std::array<vk::raii::Framebuffer, kSlots> over{nullptr, nullptr};
    std::array<vk::raii::Framebuffer, kSlots> fill{nullptr, nullptr};
    std::array<vk::raii::Framebuffer, kSlots> result{nullptr, nullptr};
    std::array<vk::raii::Framebuffer, 2> peel{nullptr, nullptr};
    vk::raii::Framebuffer weighted = nullptr;
    vk::raii::Framebuffer moments = nullptr;
    vk::raii::Framebuffer momentColor = nullptr;
    vk::raii::Framebuffer samples = nullptr;
    std::array<std::array<vk::raii::Framebuffer, 2>, kSlots> accumulate{
        {{nullptr, nullptr}, {nullptr, nullptr}}};
  } framebuffers;

  std::vector<std::unique_ptr<vgeu::VgeuBuffer>> uniformBuffers, objectBuffers;
  std::vector<std::unique_ptr<vgeu::VgeuBuffer>> startBuffers;
  Table frameTable;
  // Set 1 of the passes that draw objects
  Table peelTable, listTable, momentTable, rayTable;
  // The only set of the fullscreen passes
  Table copyTable, weightedTable, momentResolveTable, prefillTable,
      accumulateTable, composeTable;

  struct {
    vk::raii::PipelineLayout frame = nullptr;
    vk::raii::PipelineLayout peel = nullptr, lists = nullptr, moments = nullptr,
                             rays = nullptr;
    vk::raii::PipelineLayout oneImage = nullptr, twoImages = nullptr;
  } layouts;
  struct {
    vk::raii::Pipeline opaque = nullptr, sky = nullptr;
    vk::raii::Pipeline blend = nullptr;
    vk::raii::Pipeline peel = nullptr, under = nullptr;
    vk::raii::Pipeline append = nullptr, resolveLists = nullptr;
    vk::raii::Pipeline weighted = nullptr, resolveWeighted = nullptr;
    vk::raii::Pipeline moments = nullptr, momentColor = nullptr,
                       resolveMoments = nullptr;
    vk::raii::Pipeline prefill = nullptr, stochastic = nullptr,
                       accumulate = nullptr;
    vk::raii::Pipeline rays = nullptr;
    vk::raii::Pipeline compose = nullptr;
  } pipelines;

  std::unique_ptr<vgeu::GpuTimer> timer;
  std::unique_ptr<vgeu::WorkCounter> counter;  // with --statistics
  std::unique_ptr<vgeu::PictureCompare> compare;
  float time = 0.f;
  uint32_t frames = 0;  // since something has changed
  uint32_t drawn = 0;   // in total
  uint32_t nodeCapacity = 0;
  uint32_t nodesUsed = 0;
  uint32_t drawCalls = 0;
  FrameUbo lastUbo;
  float lastTime = -1.f;

  vk::PhysicalDeviceVulkan12Features features12;
  vk::PhysicalDeviceAccelerationStructureFeaturesKHR structureFeatures;
  vk::PhysicalDeviceRayQueryFeaturesKHR queryFeatures;
};

}  // namespace vge
