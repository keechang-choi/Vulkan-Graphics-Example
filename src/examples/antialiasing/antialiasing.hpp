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

// A pixel is an area, but the GPU looks at a single point of it. Every method
// is another way to get the average over the area.
enum class Method : int {
  kNone = 1,
  kSupersampling,  // a larger picture
  kMultisampling,  // several points for the edges, one for the color
  kCoverage,       // the same, and alpha decides how many points are covered
  kFxaa,           // blurs along edges of the finished picture
  kMorphological,  // finds the lines that the edges were
  kTemporal,       // another point in every frame
  kPrefilter,      // 4, and patterns that never have too small details
  kReference,      // 64 pictures for every frame
  kCount = kReference,
};

struct Options {
  int step = static_cast<int>(Method::kNone);
  std::optional<int> second;  // the method to compare with
  vgeu::PictureCompare::Settings picture;
  std::vector<float> lensAt;  // only from the command line
  int grid = 2;               // supersampling: pixels per pixel, squared
  int samples = 4;            // multisampling
  bool sampleShading = false;
  bool randomMask = false;  // alpha to coverage without the hardware
  bool prefilter = false;   // for all methods
  bool hdrResolve = false;  // tone mapping after the average
  bool showEdges = false;
  bool useMotion = true;
  bool useClamp = true;
  bool jitter = true;
  float weight = 0.1f;  // of a new frame
  bool sway = false;    // the camera moves
  bool paused = false;
  bool statistics = false;
  float time = 0.f;
};

// These match shaders/antialiasing/frame.glsl.
struct FrameUbo {
  glm::mat4 viewProjection{1.f};
  glm::mat4 previousViewProjection{1.f};
  glm::mat4 inverseView{1.f};
  glm::vec4 lens{0.f};
  glm::vec4 size{0.f};
};
struct SceneConstants {
  glm::vec2 jitter{0.f};
  float height = 0.f;
  uint32_t flags = 0;
};

class VgeExample : public VgeBase {
public:
  VgeExample();
  ~VgeExample();
  void setupCommandLineParser(CLI::App& app) override;
  void setOptions(const std::optional<Options>& options);
  void initVulkan() override;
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
  void writeDescriptors();
  void createPipelines();

  Method first() const { return static_cast<Method>(opts.step); }
  Method second() const;
  bool comparing() const;
  float megabytes(Method method) const;

  void updateBuffers();
  void recordCommands();
  void beginPass(const vk::raii::RenderPass& pass,
                 const vk::raii::Framebuffer& framebuffer, vk::Extent2D size,
                 const std::vector<vk::ClearValue>& clearValues);
  struct ScenePipelines {
    vk::raii::Pipeline objects = nullptr, sky = nullptr;
  };
  void drawScene(const ScenePipelines& pipelines,
                 const SceneConstants& constants);
  void drawFullscreen(const vk::raii::Pipeline& pipeline,
                      vk::PipelineLayout layout, vk::DescriptorSet images,
                      glm::uvec4 constants = {});
  // Draws the scene once, with one sample per pixel, into plain.
  void recordPlain(glm::vec2 jitter, uint32_t flags);
  // Leaves the picture of a method in results[slot].
  void recordMethod(Method method, uint32_t slot);
  void recordMultisampling(uint32_t slot, const ScenePipelines& with,
                           uint32_t flags);
  void recordMorphological(uint32_t slot);
  void recordTemporal(uint32_t slot, uint32_t flags);
  void recordReference(uint32_t slot, uint32_t flags);
  // One pass over an image of the size of the window (or grid times as large)
  void recordAverage(uint32_t slot, uint32_t set, int grid, bool toneMap);

  std::unique_ptr<Scene> scene;
  const vk::raii::CommandBuffer* cmd = nullptr;  // of this frame
  vk::Extent2D extent, largeExtent;
  vk::raii::Sampler nearest = nullptr, linear = nullptr;
  vk::Format sumFormat = vk::Format::eR32G32B32A32Sfloat;

  std::array<Image, kSlots> results;
  Image plain, plainDepth, motion;
  Image large, largeDepth;
  Image sampleColor, sampleDepth;
  Image edges, weights;
  std::array<Image, 2> history;
  Image sum;

  struct {
    vk::raii::RenderPass scene = nullptr;
    vk::raii::RenderPass sceneMotion = nullptr;
    vk::raii::RenderPass samples = nullptr;
    vk::raii::RenderPass fill = nullptr;
    vk::raii::RenderPass edges = nullptr, weights = nullptr;
    vk::raii::RenderPass temporal = nullptr;
    vk::raii::RenderPass firstSum = nullptr, sum = nullptr;
  } passes;
  struct {
    vk::raii::Framebuffer plain = nullptr, motion = nullptr, large = nullptr;
    vk::raii::Framebuffer samples = nullptr;  // resolves into plain
    std::array<vk::raii::Framebuffer, kSlots> result{nullptr, nullptr};
    vk::raii::Framebuffer edges = nullptr, weights = nullptr, sum = nullptr;
    std::array<std::array<vk::raii::Framebuffer, 2>, kSlots> temporal{
        {{nullptr, nullptr}, {nullptr, nullptr}}};
  } framebuffers;

  std::vector<std::unique_ptr<vgeu::VgeuBuffer>> uniformBuffers, objectBuffers;
  Table frameTable;
  // Sets of oneImage: plain, large, sum, edges
  enum OneImage : uint32_t { kPlain, kLarge, kSum, kEdges, kOneImageSets };
  Table oneImage, blendTable, temporalTable;
  vk::raii::PipelineLayout sceneLayout = nullptr, oneImageLayout = nullptr,
                           blendLayout = nullptr, temporalLayout = nullptr;
  struct {
    ScenePipelines plain, motion, samples, perSample, coverage, randomCoverage;
    vk::raii::Pipeline average = nullptr, add = nullptr;
    vk::raii::Pipeline fxaa = nullptr;
    vk::raii::Pipeline edges = nullptr, weights = nullptr, blend = nullptr;
    vk::raii::Pipeline temporal = nullptr;
  } pipelines;

  std::unique_ptr<vgeu::GpuTimer> timer;
  std::unique_ptr<vgeu::WorkCounter> counter;  // with --statistics
  std::unique_ptr<vgeu::PictureCompare> compare;
  float time = 0.f;
  uint32_t drawn = 0;
  bool hasHistory = false;
  bool hasView = false;
  FrameUbo ubo;
};

}  // namespace vge
