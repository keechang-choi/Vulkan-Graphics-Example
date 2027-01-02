#pragma once

#include "cloud.hpp"
#include "vge_base.hpp"
#include "vgeu_build.hpp"
#include "vgeu_compare.hpp"
#include "vgeu_sort.hpp"

// std
#include <array>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace vge {

enum class Method : int {
  kPoints = 1,  // only the centers
  kSolid,       // the shapes, with a depth test
  kUnsorted,    // blended in the order of the file
  kCpuSort,     // the farthest one first
  kGpuSort,
  kStochastic,  // there or not there by chance, without any order
  kCount = kStochastic,
};

struct Options {
  int step = static_cast<int>(Method::kGpuSort);
  std::optional<int> second;  // the method to compare with
  vgeu::PictureCompare::Settings picture;
  std::vector<float> lensAt;  // only from the command line
  std::string scene = "models";
  std::string file, save;
  uint32_t count = 300000;
  std::vector<float> camera;  // position and target
  float fov = 0.f;            // vertical, in degrees. 0: chosen by the scene
  int degree = 3;
  float scale = 1.f;
  float blur = 0.3f;
  bool keepLight = false;
  int sortBits = 28;
  float background = 0.f;
  float orbit = 0.f;  // degrees for a second
  float time = 0.f;
  bool checkSort = false;
};

// Matches shaders/gaussian_splatting/splat.glsl.
struct FrameUbo {
  glm::mat4 view{1.f};
  glm::mat4 projection{1.f};
  glm::vec4 eye{0.f};
  glm::vec4 size{0.f};
  uint32_t count = 0;
  int degree = 3;
  float scale = 1.f;
  float blur = 0.f;
  int keepLight = 0;
  int points = 0;
  uint32_t keyShift = 0;
  uint32_t seed = 0;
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
  void windowResized() override;
  void viewChanged() override;
  void onUpdateUIOverlay() override;

  Options opts;

private:
  using Buffer = std::unique_ptr<vgeu::VgeuBuffer>;
  using Image = std::unique_ptr<vgeu::VgeuImage>;
  using Table = std::unique_ptr<vgeu::DescriptorTable>;
  static constexpr uint32_t kSlots = 2;  // methods in one frame

  Method first() const { return static_cast<Method>(opts.step); }
  Method second() const;
  bool comparing() const;

  void createBuffers();
  void createPasses();
  void createDescriptors();
  void createPipelines();
  void createTargets();
  void beginPass(const vk::raii::RenderPass& pass,
                 const vk::raii::Framebuffer& framebuffer,
                 const std::vector<vk::ClearValue>& clearValues);
  void drawFullscreen(const vk::raii::Pipeline& pipeline, uint32_t image,
                      float weight);
  void updateView();
  void sortOnCpu();
  void recordMethod(Method method, uint32_t slot);
  void recordCommands();
  // Against std::stable_sort, for several sizes. Throws if they are different.
  void checkSort();

  GaussianCloud cloud;
  uint32_t count = 0;
  Buffer gaussianBuffer, harmonicsBuffer, splatBuffer, drawBuffer, fileOrder;
  std::vector<Buffer> uniformBuffers;  // by frame and slot
  std::vector<Buffer> cpuOrders;       // by frame
  std::unique_ptr<vgeu::GpuSort> sort;
  float cpuMilliseconds = 0.f;

  vk::Extent2D extent;
  // What a method draws, its average over frames, and what is shown
  Image picture, depth, average;
  std::array<Image, kSlots> results;
  struct {
    vk::raii::RenderPass blend = nullptr, solid = nullptr, average = nullptr,
                         fill = nullptr;
  } passes;
  struct {
    vk::raii::Framebuffer blend = nullptr, solid = nullptr, average = nullptr;
    std::array<vk::raii::Framebuffer, kSlots> result{nullptr, nullptr};
  } framebuffers;
  vk::raii::Sampler nearest = nullptr;
  Table projectTable;  // by frame and slot
  Table drawTable;     // by frame, slot and order: file, CPU, GPU
  Table imageTable;    // picture, average
  vk::raii::PipelineLayout projectLayout = nullptr, drawLayout = nullptr,
                           imageLayout = nullptr;
  struct {
    vk::raii::Pipeline project = nullptr, blend = nullptr, solid = nullptr,
                       average = nullptr, finish = nullptr;
  } pipelines;

  std::unique_ptr<vgeu::GpuTimer> timer;  // projection, order, drawing, rest
  std::unique_ptr<vgeu::PictureCompare> compare;
  const vk::raii::CommandBuffer* cmd = nullptr;  // that is recorded now
  FrameUbo ubo;
  float time = 0.f;
  vk::Format averageFormat = vk::Format::eR32G32B32A32Sfloat;
  uint32_t averaged = 0;  // frames in the average
  uint32_t drawn = 0;
};

}  // namespace vge
