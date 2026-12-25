#pragma once

#include "vge_base.hpp"
#include "vgeu_build.hpp"
#include "world.hpp"

// std
#include <array>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace vge {

// Each step adds one idea to the one before it.
enum class Step : int {
  kStencil = 1,  // mark the shape of a surface
  kMirror,       // draw the world again, reflected
  kWindow,       // glass: reflection over what is behind, and a blurred copy
  kPortal,       // the same as a mirror, with another matrix
  kRecursion,    // mirrors in mirrors
  kWalk,         // things and the camera go through portals
  kRays,         // the same world with ray tracing, to compare
  kCount = kRays,
};

enum class Show : int { kRaster, kRays, kSplit, kDifference };

struct StepSettings {
  WorldSettings world;
  int depth = 1;  // surfaces behind each other
  bool foxWalks = false;
  int show = 0;
};

struct Options {
  int step = static_cast<int>(Step::kWalk);
  StepSettings settings;
  bool shadows = true;
  bool lightThrough = true;  // the sun in mirrors and portals
  bool paths = false;        // path tracing instead of Whitted
  bool showDepth = false;    // a color for each stencil value
  float roughness = 0.05f;   // of the frosted pane
  float split = 0.5f;
  int scale = 2;      // pixels of the picture per pixel of the screen, squared
  bool rays = true;   // false: as if the GPU could not trace rays
  bool walk = false;  // the camera walks on its own
  float walkFrom = -2.f;
  bool paused = false;

  // Only from the command line
  std::optional<int> depth, show;
  std::string facing;  // mirrors or portals
};

// These structures match shaders/portals/world.glsl.
struct FrameUbo {
  glm::vec4 lens{0.f};
  glm::uvec4 counts{0};
  glm::uvec4 flags{0};
  glm::vec4 frosted{0.f};
  std::array<Surface, 8> surfaces{};
};

struct ViewData {
  glm::mat4 viewProjection{1.f};
  glm::mat4 inverseView{1.f};
  glm::vec4 clip{0.f, 0.f, 0.f, 1.f};
  glm::vec4 pane{0.f};
  glm::vec4 tint{1.f};
};

struct SurfaceConstants {
  uint32_t view = 0;
  uint32_t surface = 0;
  float thickness = 0.f;
  uint32_t pad = 0;
  glm::vec4 color{0.f};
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
  // The world as it is seen through some surfaces, and what is seen through
  // the surfaces in it
  struct Node {
    ViewData data;
    int level = 0;          // stencil value of its pixels
    bool mirrored = false;  // an odd number of reflections
    vk::Rect2D scissor;
    struct Opening {
      uint32_t surface;
      float thickness;
      int child;  // -1: only its color
    };
    std::vector<Opening> openings;
  };

  void createTargets();
  void createDescriptors();
  void createPipelines();

  void moveCamera();
  int planView(const glm::mat4& inverseView, const glm::vec4& clip, int level,
               bool mirrored, const vk::Rect2D& scissor, int exit,
               const glm::vec4& tint, const glm::vec4& pane);
  void updateBuffers();

  void recordCommands();
  void recordNode(const vk::raii::CommandBuffer& cmd, int index);
  void recordObjects(const vk::raii::CommandBuffer& cmd, int index,
                     const vk::raii::Pipeline& pipeline);
  void recordSurface(const vk::raii::CommandBuffer& cmd, int index,
                     const Node::Opening& opening,
                     const vk::raii::Pipeline& pipeline, int stencil,
                     const glm::vec4& color = glm::vec4{0.f});
  void recordFrosted(const vk::raii::CommandBuffer& cmd);
  Show show() const { return static_cast<Show>(opts.settings.show); }
  bool drawsRaster() const { return !rayTracing || show() != Show::kRays; }
  bool drawsRays() const { return rayTracing && show() != Show::kRaster; }

  std::unique_ptr<World> world;
  std::vector<std::unique_ptr<AccelerationStructure>> topLevels;
  bool rayTracing = false;

  // Pictures of both methods
  vk::Extent2D extent;  // larger than the window by opts.scale
  std::unique_ptr<vgeu::VgeuImage> sceneColor, sceneDepth, sceneCopy, traced;
  uint32_t copyLevels = 1;
  vk::raii::RenderPass scenePass = nullptr;
  vk::raii::RenderPass panePass = nullptr;  // goes on with the same picture
  vk::raii::Framebuffer sceneFramebuffer = nullptr;
  vk::raii::Sampler sampler = nullptr;

  std::vector<std::unique_ptr<vgeu::VgeuBuffer>> uniformBuffers, viewBuffers,
      objectBuffers;
  std::unique_ptr<vgeu::DescriptorTable> descriptors, compositeDescriptors;

  vk::raii::PipelineLayout sceneLayout = nullptr;
  vk::raii::PipelineLayout compositeLayout = nullptr;
  struct {
    // Second one: for mirrored views, where front and back are swapped
    std::array<vk::raii::Pipeline, 2> objects{nullptr, nullptr};
    std::array<vk::raii::Pipeline, 2> objectDepth{nullptr, nullptr};
    std::array<vk::raii::Pipeline, 2> objectsOver{nullptr, nullptr};
    vk::raii::Pipeline sky = nullptr;
    vk::raii::Pipeline skyOver = nullptr;
    vk::raii::Pipeline mark = nullptr;        // stencil + 1
    vk::raii::Pipeline clearDepth = nullptr;  // where the stencil value is
    vk::raii::Pipeline close = nullptr;       // stencil - 1, depth of the shape
    vk::raii::Pipeline fill = nullptr;
    vk::raii::Pipeline tint = nullptr;  // color over all pixels of a value
    vk::raii::Pipeline frosted = nullptr;
    vk::raii::Pipeline trace = nullptr;
    vk::raii::Pipeline composite = nullptr;
  } pipelines;

  vk::raii::QueryPool queryPool = nullptr;
  std::array<float, 2> gpuTimes{};
  uint32_t drawnFrames = 0;
  uint32_t drawCalls = 0;

  std::vector<Node> nodes;  // the first one is the camera
  float time = 0.f;
  glm::vec3 lastPosition{0.f};
  uint32_t samples = 0;
  FrameUbo lastUbo;
  ViewData lastView;
  float lastTime = -1.f;

  vk::PhysicalDeviceVulkan12Features features12;
  vk::PhysicalDeviceAccelerationStructureFeaturesKHR structureFeatures;
  vk::PhysicalDeviceRayQueryFeaturesKHR queryFeatures;
};

}  // namespace vge
