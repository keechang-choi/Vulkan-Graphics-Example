#include "vge_base.hpp"

//
#include "vgeu_gltf.hpp"

// std
#include <list>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
namespace vge {

struct GlobalUbo {
  glm::mat4 projection{1.f};
  glm::mat4 view{1.f};
  glm::mat4 inverseView{1.f};
  // NOTE: alignment
  // tailSize, tailIntensity, tailFadeOut
  glm::vec4 tailInfo{0.f};
  glm::vec2 screenDim;
  // point min size, max size
  glm::vec2 pointSize{1.f, 64.f};
  // slot of the newest position, slots per particle
  glm::uvec2 tailRing{0u, 1u};
};

// NOTE: for current animation implementation,
// each instance need its own uniformBuffers
struct ModelInstance {
  std::shared_ptr<vgeu::glTF::Model> model;
  std::string name;
  bool isBone = false;
  int animationIndex = -1;
  float animationTime = 0.f;
};

struct DynamicUboElt {
  glm::mat4 modelMatrix{1.f};
  glm::vec4 modelColor{0.f};
  uint32_t numVertices;
  uint32_t numIndices;
};

struct Particle {
  glm::vec4 pos;
  glm::vec4 vel;
  glm::vec4 pk[4];
  glm::vec4 vk[4];
  glm::vec4 attractionWeight;
};

// For the attraction to a model, which has only one integrator. A million of
// them fit in the 128 MB that WebGPU guarantees for a storage buffer.
struct ModelParticle {
  glm::vec4 pos;
  glm::vec4 vel;
  glm::vec4 pk;
  glm::vec4 vk;
  glm::vec4 initialPos;
  glm::vec4 attractionWeight;
};
// The plot and the vertex input read these from both.
static_assert(offsetof(Particle, pos) == offsetof(ModelParticle, pos) &&
              offsetof(Particle, vel) == offsetof(ModelParticle, vel));

struct SpecializationData {
  uint32_t sharedDataSize;
  uint32_t integrator;
  uint32_t integrateStep;
  uint32_t localSizeX;
};

struct Options {
  int32_t preset = 0;
  int32_t numParticles{1024 * 4 * 6};
  int32_t numAttractors{6};
  std::vector<std::vector<float>> colors = {
      {5.f / 255.f, 12.f / 255.f, 129.f / 255.f, 1.f},
      {202.f / 255.f, 42.f / 255.f, 1.f / 255.f, 1.f},
      {41.f / 255.f, 86.f / 255.f, 143.f / 255.f, 1.f},
      {161.f / 255.f, 40.f / 255.f, 48.f / 255.f, 1.f},
      {1.f / 255.f, 75.f / 255.f, 255.f / 255.f, 1.f},
      {246.f / 255.f, 7.f / 255.f, 9.f / 255.f, 1.f}};
  float coefficientDeltaTime = 0.05f;
  float rotationVelocity = 50.0f;
  float gravity = 0.02f;
  float power = 1.f;
  float soften = 0.001f;
  int32_t tailSize = 30;
  float tailSampleTime = 0.05f;
  int32_t integrator = 1;
  float moveSpeed = 10.f;
  float lineWidth = 1.0f;
  int32_t attractionType = 0;
  int32_t bindingModel = 4;
  float pointSize[2] = {1.f, 128.f};
  int32_t desiredSharedDataSize = 256u;
  float animationSpeed = 0.1;
  float tailIntensity = 1.0;
  float tailFadeOut = 2.0;
  glm::vec3 cameraPosition{0.f, -20.f, -20.f};
  glm::vec3 cameraTarget{0.f};
};

struct AnimatedVertex {
  glm::vec4 pos;
  glm::vec4 normal;
  glm::vec4 tangent;
};
class VgeExample : public VgeBase {
public:
  VgeExample();
  ~VgeExample();
  virtual void initVulkan();
  virtual void getEnabledFeatures();
  virtual void render();
  virtual void prepare();
  virtual void viewChanged();
  virtual void setupCommandLineParser(CLI::App& app);
  virtual void onUpdateUIOverlay();

  // to separate cmd line init and restart variable
  void setupCommandLineParser(CLI::App& app, Options& opts);
  // copy option values to member variables
  void initFromOptions();

  // Ready-made settings that belong together. They take effect on a restart.
  enum class Preset : int {
    Default = 0,
    Orbit,
    Rosette,
    EulerDrift,
    Burst,
    YinYang,
    Apple,
    Fox,
    FoxTrail,
    Ship
  };
  static constexpr const char* kPresetNames[] = {
      "default",  "orbit", "rosette", "euler-drift", "burst",
      "yin-yang", "apple", "fox",     "fox-trail",   "ship"};
  void applyPreset(Preset preset);

  void loadAssets();
  void createDescriptorPool();

  void createVertexSCI();
  void createStorageBuffers();
  void createUniformBuffers();

  // graphics resources
  void prepareGraphics();
  void createDescriptorSetLayout();
  void createDescriptorSets();
  void createPipelines();

  // compute resources
  void prepareCompute();

  void draw();
  void buildCommandBuffers();
  void buildComputeCommandBuffers();

  void setupDynamicUbo();
  // NOTE: moved to utils
  size_t padUniformBufferSize(size_t originalSize);
  void updateGraphicsUbo();
  void updateComputeUbo();
  void updateDynamicUbo();
  void updateTailData();

  void addModelInstance(const ModelInstance& newInstance);
  const std::vector<size_t>& findInstances(const std::string& name);

  void setOptions(const std::optional<Options>& opts);

  struct VertexInfos {
    vk::PipelineVertexInputStateCreateInfo vertexInputSCI;
    std::vector<vk::VertexInputBindingDescription> bindingDescriptions;
    std::vector<vk::VertexInputAttributeDescription> attributeDescriptions;
  } vertexInfos;
  struct {
    // NOTE: movable element;
    uint32_t queueFamilyIndex;
    std::vector<std::unique_ptr<vgeu::VgeuBuffer>> globalUniformBuffers;
    GlobalUbo globalUbo;
    std::vector<vk::raii::DescriptorSet> globalUboDescriptorSets;
    vk::raii::DescriptorSetLayout globalUboDescriptorSetLayout = nullptr;
    vk::raii::PipelineLayout pipelineLayout = nullptr;
    vk::raii::Pipeline pipeline = nullptr;
    std::vector<vk::raii::Semaphore> semaphores;
  } graphics;

  struct {
    uint32_t queueFamilyIndex;
    std::vector<std::unique_ptr<vgeu::VgeuBuffer>> storageBuffers;
    // host-visible copies of the first particles, for the plot
    std::vector<std::unique_ptr<vgeu::VgeuBuffer>> readbackBuffers;
    std::vector<std::unique_ptr<vgeu::VgeuBuffer>> uniformBuffers;
    vk::raii::Queue queue = nullptr;
    vk::raii::CommandPool cmdPool = nullptr;
    vk::raii::CommandBuffers cmdBuffers = nullptr;
    std::vector<vk::raii::Semaphore> semaphores;

    vk::raii::DescriptorSetLayout descriptorSetLayout = nullptr;
    std::vector<vk::raii::DescriptorSet> descriptorSets;
    vk::raii::PipelineLayout pipelineLayout = nullptr;
    std::vector<vk::raii::Pipeline> pipelineCalculate;
    vk::raii::Pipeline pipelineIntegrate = nullptr;

    vk::raii::DescriptorSetLayout skinDescriptorSetLayout = nullptr;
    // each frames in flight, each model
    std::vector<std::vector<vk::raii::DescriptorSet>> skinDescriptorSets;

    // each model, each skins
    std::vector<std::vector<vgeu::glTF::MeshMatricesData>> skinMatricesData;
    // each frames in flight, each model
    std::vector<std::vector<std::unique_ptr<vgeu::VgeuBuffer>>>
        skinMatricesBuffers;

    // each frames in flight, each model
    std::vector<std::vector<std::unique_ptr<vgeu::VgeuBuffer>>>
        animatedVertexBuffers;

    // for compute animation
    vk::raii::Pipeline pipelineModelAnimate = nullptr;

    vk::raii::Pipeline pipelineModelCalculate = nullptr;
    vk::raii::Pipeline pipelineModelIntegrate = nullptr;
    // TOOD: check alignment for std140
    struct computeUbo {
      glm::vec4 clickData;
      float dt;
      uint32_t particleCount;
      float gravity;
      float power;
      float soften;
      // -1: do not record the positions in this frame
      int32_t tailWriteSlot;
      uint32_t numTailSlots;
    } ubo;

  } compute;

  std::vector<ModelInstance> modelInstances;
  std::unordered_map<std::string, std::vector<size_t>> instanceMap;

  std::vector<DynamicUboElt> dynamicUbo;
  size_t alignedSizeDynamicUboElt = 0;
  std::vector<std::unique_ptr<vgeu::VgeuBuffer>> dynamicUniformBuffers;
  std::vector<vk::raii::DescriptorSet> dynamicUboDescriptorSets;
  vk::raii::DescriptorSetLayout dynamicUboDescriptorSetLayout = nullptr;

  float animationTime = 0.f;
  float animationLastTime = 0.f;
  uint32_t numParticles = 1024u * 4u * 6u;
  const uint32_t kMaxNumParticles = 1024u * 1024u * 4u;
  uint32_t numAttractors = 6u;
  uint32_t integrator = 1u;
  float rotationVelocity = 50.f;
  float gravity = 0.02f;
  float power = 1.0f;
  float soften = 0.001;

  struct TailElt {
    // xyz,w=packedColor
    glm::vec4 pos{0.f};
  };
  // Ring buffer of past positions for each particle, shared by all frames. The
  // additional slots keep the slot being written out of the tails that earlier
  // frames in flight still draw.
  std::unique_ptr<vgeu::VgeuBuffer> tailBuffer;
  uint32_t numTailSlots() const {
    return static_cast<uint32_t>(tailSize + MAX_CONCURRENT_FRAMES);
  }
  uint32_t tailHead = 0;
  bool sampleTail = false;
  std::vector<uint32_t> tailIndices;
  std::unique_ptr<vgeu::VgeuBuffer> tailIndexBuffer;

  vk::raii::Pipeline tailPipeline = nullptr;
  float tailTimer = -1.f;
  size_t tailSize = 30;
  float tailSampleTime = 0.05f;

  Options opts{};
  int values_offset = 0;
  float dist = 0.f;
  std::vector<float> values = std::vector<float>(1000, dist);
  float max_dist = -std::numeric_limits<float>::max();
  float min_dist = std::numeric_limits<float>::max();
  float energy = -27e7f;
  float max_energy = -std::numeric_limits<float>::max();
  float min_energy = std::numeric_limits<float>::max();
  std::vector<float> energyValues = std::vector<float>(1000, energy);

  static constexpr uint32_t kNumPlottedParticles = 2;
  uint32_t particleStride() const {
    return attractionType == 1 ? sizeof(ModelParticle) : sizeof(Particle);
  }
  uint32_t attractionType = 0u;
  uint32_t desiredSharedDataSize = 256u;
  uint32_t sharedDataSize;
  // The local size of all compute shaders is sharedDataSize.
  uint32_t workGroupCount(uint32_t count) const {
    return (count + sharedDataSize - 1) / sharedDataSize;
  }
};
}  // namespace vge
