#pragma once

#include "vge_base.hpp"
#include "vgeu_build.hpp"
#include "vgeu_gltf.hpp"
#include "vgeu_ibl.hpp"

// std
#include <array>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace vge {

// Each step adds one idea to the one before it.
enum class Step : int {
  kShells = 1,    // layers of dots
  kShadedShells,  // light, self shadowing, bent by gravity and wind
  kStrands,       // real curves instead, not moving
  kSimulation,    // strands move, and the mouse grooms them
  kHairLight,     // light models for hair, shadows
  kStyle,         // clumps, curls, frizz, antialiasing
  kMaterial,      // wires, glass, glowing fibers on any model
  kLife,          // grow, fall out, grow again
  kCount = kLife,
};

// How the fur looks and moves. The defaults are a soft coat.
struct FurStyle {
  float length = 0.22f;
  float radius = 0.0016f;
  float taper = 0.85f;  // 1: the tip is a point
  float randomLength = 0.45f;
  float curlRadius = 0.004f;
  float curlTurns = 1.f;
  float flatCurls = 0.f;    // 0: helix, 1: waves in a plane
  float zigzag = 0.f;       // sharp bends instead of round ones
  float randomCurls = 0.f;  // differences in size and number
  float locks = 0.f;        // 1: all strands of a clump curl the same way
  float frizz = 0.05f;      // every point of every strand on its own
  float noise = 0.f;        // smooth: neighbors bend alike
  float noiseSize = 0.3f;
  float patchy = 0.f;     // short in some places, same size as the noise
  float undercoat = 0.f;  // part of the strands that is short and woolly
  float clump = 0.35f;
  float lay = 0.9f;  // how flat it lies along the body
  float gravity = 6.f;
  float stiffness = 0.12f;
  float damping = 0.06f;
  float inertia = 0.35f;
  int strandCount = 100000;
};

// What the strands are made of.
struct StrandMaterial {
  bool hair = true;  // the light models for hair instead of the values below
  bool own = false;  // that of the model where the strand grows
  float metallic = 0.f;
  float transmission = 0.f;  // 1: clear like glass
  float refraction = 1.5f;
  float glow = 0.f;
  float thinFilm = 0.f;  // colors of oil on water
};

// Plants instead of fur
struct Plant {
  float heads = 0.f;  // part of the strands with a flower or an ear
  float headLength = 0.1f;
  float headThickness = 5.f;  // compared to the strand
  glm::vec3 headColor{1.f};
  bool manyColors = false;
  float translucency = 0.f;  // light that shines through the leaves
  float patches = 0.f;       // places with another color
};

struct Options {
  int step = static_cast<int>(Step::kMaterial);
  // Empty: from the preset, or the default
  std::string preset;
  std::string model;
  std::string modelFile;  // any glTF file instead of the model
  std::string look;
  std::string material;
  std::string pattern;
  std::string grass;           // empty or none: fur
  std::string brush = "none";  // moves by itself, for running without a window
  // Of the fox, -1: none. kFromPreset, or empty: from the preset
  static constexpr int kFromPreset = -2;
  int animation = kFromPreset;
  std::string path;  // stand or circle
  float animationSpeed = 1.f;
  FurStyle style;
  StrandMaterial strandMaterial;
  Plant plant;
  float vary = 1.f;  // differences between the materials of a model
  float dye = -1.f;  // texture of the model on other materials, -1: default
  float patternSize = 0.3f;
  float skyIntensity = 1.5f;
  bool showSky = true;
  int strandCount = 0;           // 0: from the look
  float length = 0.f;            // 0: from the look
  int randomFur = 0;             // seed, 0: from the look
  std::vector<std::string> set;  // name=value

  glm::vec3 rootColor{0.20f, 0.10f, 0.05f};
  glm::vec3 tipColor{0.62f, 0.40f, 0.22f};
  float textureAmount = 1.f;
  float randomColor = 0.5f;

  int lightModel = 2;  // 1: Kajiya-Kay, 2: Marschner
  float roughness = 0.45f;
  float shadow = 1.f;
  float lightAngle = 35.f;
  float lightIntensity = 1.7f;
  bool fadeThin = true;

  float growSeconds = 4.f;
  float fallRate = 0.03f;  // part of all strands per second
  bool growAgain = true;
  bool startBare = true;

  int shellCount = 32;
  float shellDensity = 34.f;  // cells per unit
  float shellThickness = 0.36f;

  glm::vec3 wind{2.f, 0.f, 0.f};
  float gusts = 1.f;

  int leftButton = 1;  // see kBrush... in fur.glsl
  float brushRadius = 0.35f;
  float brushStrength = 1.f;
  float trimLength = 0.35f;
};

// These structures match shaders/fur/fur.glsl.
struct FurUbo {
  glm::mat4 projection{1.f};
  glm::mat4 view{1.f};
  glm::mat4 lightViewProjection{1.f};
  glm::vec4 cameraPosition{0.f};
  glm::vec4 lightDirection{0.f};
  glm::vec4 rootColor{0.f};
  glm::vec4 tipColor{0.f};
  glm::vec4 strand{0.f};
  glm::vec4 style{0.f};
  glm::vec4 physics{0.f};
  glm::vec4 wind{0.f};
  glm::vec4 brush{0.f};
  glm::vec4 shading{0.f};
  glm::vec4 shell{0.f};
  glm::vec4 mouseOrigin{0.f};
  glm::vec4 mouseDirection{0.f};
  glm::vec4 step{0.f};
  glm::uvec4 counts{0};
  glm::vec4 lay{0.f};
  glm::vec4 material{0.f};
  glm::vec4 surface{0.f};
  glm::vec4 plant{0.f};
  glm::vec4 plantColor{0.f};
  glm::vec4 plantMore{0.f};
  glm::vec4 life{0.f};
  glm::vec4 place{0.f};
  glm::vec4 curls{0.f};
  glm::vec4 noise{0.f};
  glm::vec4 detail{1.f};
};

struct RestVertex {
  glm::vec4 position;  // w: index of the skin, or -1
  glm::vec4 normal;    // w: fur length factor
  glm::vec4 flow;
  glm::vec4 joints;
  glm::vec4 weights;
  glm::vec4 uv;
};

struct Root {
  uint32_t triangle;
  float u, v;
  float random;
  glm::vec2 comb;
  float cut;
  uint32_t clump;
};

// Of the model, not of the strands
struct SkinMaterial {
  glm::vec4 color{1.f};
  float metallic = 0.f;
  float roughness = 1.f;
  float cutoff = 0.f;
  float pad = 0.f;
};

struct SkinData {
  glm::mat4 place{1.f};
  glm::mat4 model{1.f};
  vgeu::glTF::MeshMatricesData mesh;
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
  void applyLook();
  void applyMaterial();
  void applyGrass();
  void applyPreset();
  bool usesMaterial() const;

  void loadModel();
  void growRoots();
  void createBuffers();
  void createShadowMap();
  void createSceneTarget();
  void createDescriptors();
  void createPipelines();

  void updateMouse();
  void updateUniforms();
  void updateFox(float dt);
  glm::vec3 walkingDirection() const;
  void recordCommands();
  void recordSimulation(const vk::raii::CommandBuffer& cmd);
  void recordShadow(const vk::raii::CommandBuffer& cmd);
  void recordScene(const vk::raii::CommandBuffer& cmd);
  uint32_t strandDetail() const;
  bool drawsStrands() const { return opts.step >= int(Step::kStrands); }

  // The sky as a light, in the forms that PBR needs
  std::unique_ptr<vgeu::IBLBaker> sky;

  // Model
  std::unique_ptr<vgeu::glTF::Model> model;
  glm::mat4 modelMatrix{1.f};
  std::vector<RestVertex> restVertices;
  std::vector<uint32_t> indices;
  std::vector<Root> roots;
  // The fox: a new clip starts from the pose of the one before
  float animationTime = 0.f;
  int shownAnimation = Options::kFromPreset;
  float fade = 0.f;  // 1: the old pose, 0: the new clip
  vgeu::glTF::MeshMatricesData pose, oldPose;
  glm::vec3 place{0.f};
  float heading = 0.f;
  float walkingSpeed = 0.f;
  bool hasTexture = false;
  std::vector<SkinMaterial> skinMaterials;
  std::vector<const vgeu::Texture*> skinTextures;  // 3 of each material
#ifdef __EMSCRIPTEN__
  // WebGPU cannot choose from many textures in a shader, only from the layers
  // of one.
  void createSkinLayers();
  vk::raii::Image skinLayers = nullptr;
  vk::raii::ImageView skinLayersView = nullptr;
#endif
  std::vector<glm::vec4> vertexColors;
  // Color and material of the model at the root of each strand
  std::unique_ptr<vgeu::VgeuBuffer> skinMaterialBuffer;
  std::unique_ptr<vgeu::VgeuBuffer> vertexColorBuffer;
  std::unique_ptr<vgeu::VgeuBuffer> dyeBuffer;
  bool dyed = false;
  std::unique_ptr<vgeu::VgeuBuffer> lifeBuffer;
  int lifeStart = 1;         // 1: all start bare, 2: all are grown
  float fallAllUntil = 0.f;  // time
  vk::PhysicalDeviceVulkan12Features features12;

  // Buffers
  std::unique_ptr<vgeu::VgeuBuffer> restVertexBuffer;
  std::unique_ptr<vgeu::VgeuBuffer> vertexBuffer;  // result of skin.comp
  std::unique_ptr<vgeu::VgeuBuffer> indexBuffer;
  std::unique_ptr<vgeu::VgeuBuffer> rootBuffer;
  std::unique_ptr<vgeu::VgeuBuffer> positionBuffer;
  std::unique_ptr<vgeu::VgeuBuffer> previousBuffer;
  std::unique_ptr<vgeu::VgeuBuffer> brushBuffer;
  std::vector<std::unique_ptr<vgeu::VgeuBuffer>> uniformBuffers;
  std::vector<std::unique_ptr<vgeu::VgeuBuffer>> skinBuffers;

  // Shadow map: depth seen from the light
  std::unique_ptr<vgeu::VgeuImage> shadowMap;
  vk::raii::RenderPass shadowPass = nullptr;
  vk::raii::Framebuffer shadowFramebuffer = nullptr;
  vk::raii::Sampler shadowSampler = nullptr;

  // The scene with 4 samples per pixel, resolved to a texture
  std::unique_ptr<vgeu::VgeuImage> sceneColor;
  std::unique_ptr<vgeu::VgeuImage> sceneDepth;
  std::unique_ptr<vgeu::VgeuImage> sceneResolved;
  vk::raii::RenderPass scenePass = nullptr;
  vk::raii::Framebuffer sceneFramebuffer = nullptr;
  vk::raii::Sampler sceneSampler = nullptr;

  std::unique_ptr<vgeu::DescriptorTable> descriptors;
  std::unique_ptr<vgeu::DescriptorTable> compositeDescriptors;
  vk::raii::PipelineLayout pipelineLayout = nullptr;
  vk::raii::PipelineLayout compositeLayout = nullptr;
  struct {
    vk::raii::Pipeline skin = nullptr;
    vk::raii::Pipeline dye = nullptr;
    vk::raii::Pipeline pick = nullptr;
    vk::raii::Pipeline simulate = nullptr;
    vk::raii::Pipeline body = nullptr;
    vk::raii::Pipeline ground = nullptr;
    vk::raii::Pipeline sky = nullptr;
    vk::raii::Pipeline shell = nullptr;
    vk::raii::Pipeline strand = nullptr;
    vk::raii::Pipeline bodyShadow = nullptr;
    vk::raii::Pipeline strandShadow = nullptr;
    vk::raii::Pipeline composite = nullptr;
  } pipelines;

  // GPU time of the passes
  static constexpr uint32_t kTimestamps = 4;
  vk::raii::QueryPool queryPool = nullptr;
  std::array<float, kTimestamps - 1> gpuTimes{};  // ms, smoothed
  uint32_t drawnFrames = 0;

  FurUbo ubo;
  uint32_t substeps = 0;  // of this frame
  float stepRest = 0.f;   // time that is not simulated yet
  float time = 0.f;
  bool resetStrands = true;
  bool resetRoots = false;
  bool brushPressed = false;
  bool brushBegins = false;  // until a simulation step has seen it
  glm::vec2 brushPosition{0.f};
  int brushMode = 0;
};

}  // namespace vge
