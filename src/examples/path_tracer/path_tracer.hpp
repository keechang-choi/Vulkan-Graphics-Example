#pragma once

#include "environment.hpp"
#include "networks.hpp"
#include "realtime.hpp"
#include "scene.hpp"
#include "vge_base.hpp"
#include "vgeu_build.hpp"

// std
#include <array>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace vge {

// Each step adds one idea to the one before it.
enum class Step : int {
  kCastRays = 1,  // what is in this pixel?
  kDirectLight,   // shadow rays
  kWhitted,       // mirrors and glass
  kPathTracing,   // all light, but noisy
  kLessNoise,     // choose directions and lights well
  kMaterials,     // rough metal, textures, light from the sky
  kOffline,       // lens, many samples, files
  kRealtime,      // one path per pixel and frame, and its noise removed
  kNetworks,      // that learn light and how to filter while it runs
  kCount = kNetworks,
};

// What each step sets. The user interface can change all of it.
struct StepSettings {
  std::string scene;
  int integrator;           // k... in scene.glsl
  bool importance = false;  // choose directions by the material
  int strategy = 0;         // light: 0 by chance, 1 choose lights, 2 both
  bool roulette = false;
  bool antialiasing = false;
  float aperture = 0.f;
  int bounces = 8;
  int targetSamples = 0;      // 0: never stops
  bool energy = false;        // of rough metal, see bsdf.glsl
  bool clearShadows = false;  // glass has no shadow, and no bright patterns
  int maxBrightness = 0;      // of a sample, 0: no limit
  bool realtime = false;
  int history = 32;         // frames in the average over time, 0: off
  int movingHistory = 8;    // the same where the picture moves
  int iterations = 5;       // of the filter over neighbors
  bool smoothEdges = true;  // temporal antialiasing
  bool cache = false;       // paths end early, a network knows the rest
  bool learnedFilter = false;
};
StepSettings settingsOf(Step step);

struct Options {
  int step = static_cast<int>(Step::kRealtime);
  StepSettings settings;
  int view = 0;  // of step 1
  int samplesPerFrame = 1;
  int seed = 1;
  float skyIntensity = 0.6f;
  float skyRotation = 0.35f;
  float exposure = 1.f;
  bool tonemap = true;
  int show = 0;        // of real time: a picture from the middle of the way
  float split = 0.5f;  // left: real time, right: average of all samples
  float orbit = 0.f;   // degrees per second around the target
  float orbitFrom = 0.f;
  float focusDistance = 0.f;
  std::string output;     // written at the end, without the extension
  bool blackSky = false;  // still a light, but not visible itself
  std::string photos;     // directory for pictures from all around
  int photoCount = 72;

  // Only from the command line
  std::string scene;
  std::optional<int> strategy, bounces, targetSamples, maxBrightness, history,
      movingHistory, iterations;
  std::optional<bool> importance, roulette, energy, clearShadows, smoothEdges,
      cache, learnedFilter;
  bool checkGradients = false;
  std::optional<float> aperture;
  std::vector<int> showPaths;  // pixel
  std::vector<float> moveCamera;
};

// These structures match shaders/path_tracer/scene.glsl.
struct FrameUbo {
  glm::mat4 inverseView{1.f};
  glm::mat4 view{1.f};
  glm::mat4 projection{1.f};
  glm::vec4 lens{0.f};
  glm::vec4 environment{0.f};
  glm::uvec4 frame{0};
  glm::uvec4 mode{0};
  glm::uvec4 flags{0};
  glm::uvec4 environmentSize{1};
  glm::uvec4 repair{0};
  glm::mat4 previousViewProjection{1.f};
  glm::vec4 previousCamera{0.f};
  glm::vec4 jitter{0.f};
  glm::uvec4 realtime{0};
  glm::uvec4 learned{0};
};

struct RayConstants {
  glm::uvec2 pixel{0};
  uint32_t showPaths = 0;
  uint32_t linesPerPath = 0;
};

struct DisplayConstants {
  float exposure;
  uint32_t tonemap;
  float dim;
  float split;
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
  void createAccumulationImage();
  void createDescriptors();
  void createRayTracingPipeline();
  void createShaderBindingTable();
  void createDisplayPipelines();

  void createEnergyTable();
  void resizeNetworks();
  bool usesNetworks() const;
  Networks::Settings networkSettings() const;

  void updateMouse();
  void moveCamera();
  void readTimes();
  void updateUniforms();
  void recordCommands();
  void tracePathsOfPixel();
  void savePicture(const std::string& path, bool withLight = true);
  void placePhotoCamera();
  void nextPhoto();

  std::unique_ptr<Scene> scene;
  std::unique_ptr<Environment> environment;
  std::unique_ptr<Realtime> realtime;
  std::unique_ptr<Networks> networks;
  bool networksPossible = false;
  bool networksReady = false;  // their buffers have a place for every pixel
  std::unique_ptr<vgeu::VgeuBuffer> energyTable;

  // Sum of all samples of each pixel, w: their number
  std::unique_ptr<vgeu::VgeuImage> accumulated;
  std::vector<std::unique_ptr<vgeu::VgeuBuffer>> uniformBuffers;
  std::unique_ptr<vgeu::DescriptorTable> descriptors;
  std::unique_ptr<vgeu::DescriptorTable> displayDescriptors;

  vk::raii::PipelineLayout rayLayout = nullptr;
  vk::raii::Pipeline rayPipeline = nullptr;
  // Which shader runs when: a list of shader handles in a buffer
  std::unique_ptr<vgeu::VgeuBuffer> bindingTable;
  vk::StridedDeviceAddressRegionKHR raygenRegion, missRegion, hitRegion;

  vk::raii::PipelineLayout displayLayout = nullptr;
  vk::raii::Pipeline displayPipeline = nullptr;
  vk::raii::PipelineLayout pathsLayout = nullptr;
  vk::raii::Pipeline pathsPipeline = nullptr;

  // Paths of one pixel as lines
  static constexpr uint32_t kShownPaths = 32;
  static constexpr uint32_t kLinesPerPath = 32;
  std::unique_ptr<vgeu::VgeuBuffer> pathBuffer;
  bool pathsVisible = false;
  bool pathsWanted = false;
  bool focusWanted = false;
  glm::uvec2 chosenPixel{0};
  bool mouseWasPressed = false;
  int shownPathCount = kShownPaths;

  // The device features stay referenced until the device is created.
  vk::PhysicalDeviceVulkan12Features features12;
  vk::PhysicalDeviceAccelerationStructureFeaturesKHR structureFeatures;
  vk::PhysicalDeviceRayTracingPipelineFeaturesKHR pipelineFeatures;
  vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT atomicFloat;

  FrameUbo ubo;
  FrameUbo lastUbo;
  uint32_t samples = 0;  // in the picture
  int photo = 0;
  uint32_t samplesThisFrame = 0;  // 0: the picture is finished
  float renderSeconds = 0.f;
  float orbitAngle = 0.f;
  uint32_t frameNumber = 0;
  bool hasHistory = false;
  glm::mat4 previousViewProjection{1.f};
  glm::vec4 previousCamera{0.f};
  glm::vec4 lastCamera{0.f};  // the one before
  // Milliseconds: lessons, rays, answers of the cache, average over time, over
  // neighbors, smooth edges
  static constexpr uint32_t kTimestamps = 7;
  vk::raii::QueryPool queryPool = nullptr;
  std::array<float, kTimestamps - 1> gpuTimes{};
  uint32_t drawnFrames = 0;
  std::string message;
};

}  // namespace vge
