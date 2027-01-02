#pragma once

#include "names.hpp"
#include "optics.hpp"
#include "vge_base.hpp"
#include "vgeu_build.hpp"
#include "vgeu_compare.hpp"
#include "weather.hpp"

// std
#include <array>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace vge {

struct Options {
  std::string preset = "fair";
  bool wander = true;       // from one state of the sky to the next
  float hold = 45.f;        // seconds between two changes
  float transition = 30.f;  // seconds until most of a change is done
  float hour = 15.f;
  float sunSpeed = 1.5f;     // minutes per second
  float cloudSpeed = 10.f;   // times the real speed
  float cloudTime = 5000.f;  // seconds, where the clouds start
  float latitude = 37.57f;   // Seoul
  float day = 110.f;         // of the year
  float droplet = 9.f;       // micrometers
  float exposure = 1.f;
  bool dome = false;
  std::optional<bool> follow;
  std::optional<float> yaw, pitch;  // degrees, yaw 0: west
  float fov = 70.f;
  float turn = 0.f;  // degrees per second
  // 0: what fits to the GPU, see chooseQuality()
  int scale = 0;  // pixels per pixel of the clouds
  int steps = 0;
  int map = 0;
  std::optional<bool> autoQuality;  // coarser clouds if the GPU is too slow
  // Millions, at --scale 4: larger pictures of the clouds are stretched
  float pixels = 1.2f;
  int rough = 0;  // 1 and 2: fewer steps along the rays, 3: half the pixels
  bool lightGrid = true;  // light from a grid, not from steps of every pixel
  bool paused = false;
  bool checkOptics = false;
  std::vector<float> blow;        // a stroke of wind
  std::vector<float> pick;        // asks for the name of a place
  std::vector<std::string> show;  // rare guests that are there at once
};

// Matches shaders/sky/frame.glsl, where the parts are explained.
struct FrameUbo {
  glm::mat4 view{1.f};
  glm::mat4 previousView{1.f};
  glm::vec4 lens{0.f};
  glm::vec4 previousLens{0.f};
  glm::vec4 size{0.f};
  glm::vec4 sun{0.f};
  glm::vec4 moon{0.f};
  glm::vec4 light{0.f};
  glm::vec4 air{0.f};
  glm::vec4 low{0.f};
  glm::vec4 lowShape{0.f};
  glm::vec4 mid{0.f};
  glm::vec4 high{0.f};
  glm::vec4 highShape{0.f};
  glm::vec4 lowMoved{0.f};
  glm::vec4 midMoved{0.f};
  glm::vec4 highMoved{0.f};
  glm::vec4 shear{0.f};
  glm::vec4 lateLow{0.f};
  glm::vec4 lateHigh{0.f};
  glm::vec4 mainLayer{0.f};
  glm::vec4 steps{0.f};
  std::array<glm::vec4, 6> gusts{};
  glm::vec4 gustCount{0.f};
  glm::vec4 waves{0.f};
  glm::vec4 rare{0.f};
  glm::vec4 hole{0.f};
  glm::vec4 plane{0.f};
  glm::vec4 trail{0.f};
  glm::vec4 flash{0.f};
  glm::vec4 pick{0.f};
  glm::vec4 since{0.f};
  glm::vec4 rough{0.f};
  glm::vec4 window{0.f};
  glm::vec4 tops{0.f};
};

class VgeExample : public VgeBase {
public:
  VgeExample();
  ~VgeExample();
  void setupCommandLineParser(CLI::App& app) override;
  void setOptions(const std::optional<Options>& options);
  void prepare() override;
  void render() override;
  void windowResized() override;
  void renderLoopEnding() override;
  void onUpdateUIOverlay() override;
  void addFonts() override;

  Options opts{};

private:
  using Image = std::unique_ptr<vgeu::VgeuImage>;
  using Table = std::unique_ptr<vgeu::DescriptorTable>;
  // A picture that a full-screen pass draws
  struct Target {
    Image image, second;
    vk::Extent2D extent;
    vk::raii::Framebuffer framebuffer = nullptr;
  };

  void createNoise();
  void createPasses();
  void createTargets();
  void writeDescriptors();
  void createPipelines();
  void updateOptics();
  void checkOptics();

  void updateView();
  void chooseQuality();
  void updateQuality();
  int quality() const;
  void setQuality(int level);
  bool due(uint32_t turn) const;
  void fillGrid();
  glm::vec2 lightDirection() const;
  glm::vec3 directionUnder(glm::vec2 mouse) const;
  glm::vec2 placeUnder(glm::vec2 mouse) const;
  void ask();
  void readAnswer();
  void drawNames() const;
  void updateGusts(float dt);
  void drawTrail() const;
  void drawHelp();
  void updateSky(float dt);
  void updateGuests(float dt, float airDt);
  void updateFrame();
  uint32_t landFrom() const;
  void recordCommands();
  void drawFullscreen(const vk::raii::Pipeline& pipeline,
                      const vk::raii::PipelineLayout& layout,
                      const Table& images, uint32_t set = 0);
  void drawInto(const Target& target, const vk::raii::RenderPass& pass,
                const vk::raii::Pipeline& pipeline,
                const vk::raii::PipelineLayout& layout, const Table& images,
                uint32_t set = 0);

  const vk::raii::CommandBuffer* cmd = nullptr;  // of this frame
  vk::Extent2D extent;  // of the window
  vk::Extent2D canvas;  // of the clouds, before they are put on the window
  vk::raii::Sampler linear = nullptr, repeating = nullptr;
  Image shapeNoise, detailNoise;
  Image lightGrid;  // depth of the clouds towards the light

  vk::raii::RenderPass onePass = nullptr, twoPass = nullptr;
  Target transmittance, many, skyView, ambient, weatherMap, clouds;
  std::array<Target, 2> history;

  std::vector<std::unique_ptr<vgeu::VgeuBuffer>> uniformBuffers, phaseBuffers;
  std::array<optics::Table, 3> phases;
  uint32_t phaseUploads = 0;  // frames in flight that still have old tables
  Table frameTable, noImages, oneImage, skyImages, ambientImages, cloudImages,
      gridImages, temporalImages, composeImages;
  struct Layouts {
    vk::raii::PipelineLayout none = nullptr, one = nullptr, two = nullptr,
                             clouds = nullptr, temporal = nullptr,
                             compose = nullptr, pick = nullptr,
                             grid = nullptr;
  } layouts;
  struct Pipelines {
    vk::raii::Pipeline transmittance = nullptr, many = nullptr,
                       skyView = nullptr, ambient = nullptr, weather = nullptr,
                       clouds = nullptr, rareClouds = nullptr, temporal = nullptr, compose = nullptr,
                       composeSky = nullptr, pick = nullptr, grid = nullptr;
  } pipelines;

  Weather weather, target;
  Weather late;  // follows the weather, for the places where it changes later
  Clouds state{};
  int preset = 0;
  float sinceChange = 0.f;
  float sunElevation = 0.f;
  FrameUbo ubo;
  glm::vec2 lowWay{0.f}, midWay{0.f}, highWay{0.f};  // km
  // The same when the weather map was drawn
  glm::vec2 lowMapped{0.f}, midMapped{0.f}, highMapped{0.f};
  glm::vec2 lastMouse{0.f};
  bool dragging = false, wasDragging = false;
  glm::vec2 glide{0.f};  // radians per second
  // Wind of the mouse, in units of the height of a layer over the viewer
  struct Gust {
    glm::vec2 at, way, wanted;
  };
  std::vector<Gust> gusts;
  glm::vec2 stroke{0.f}, lastPlace{0.f};
  bool blowing = false, wasBlowing = false;
  float blown = 0.f;  // of the stroke of --blow
  struct TrailPoint {
    glm::vec2 at;  // pixels
    float light;
    bool goesOn;
  };
  std::vector<TrailPoint> trail;

  // The right button asks what there is in a direction.
  std::vector<std::unique_ptr<vgeu::VgeuBuffer>> answerBuffers;
  Table answerTable;
  struct Question {
    glm::vec2 at{-1.f};  // pixels
    glm::vec3 direction{0.f, 1.f, 0.f};
    int number = 0, sent = 0, answered = 0;
  } question;
  Answer answer;
  std::vector<Name> names;
  float sinceAnswer = 1e3f;  // seconds
  bool asking = false;

  // An airplane, a hole in the clouds, lightning: now and then
  std::mt19937 random{7};
  struct Guests {
    float nextPlane = 20.f, nextHole = 15.f, nextFlash = 4.f;
    float plane = -1.f, hole = -1.f, flash = -1.f;  // seconds, below 0: none
    glm::vec2 planeAt{0.f}, planeWay{1.f, 0.f}, holeAt{0.f};
    float flashAt = 0.f, flashUp = 0.13f, flashSeed = 0.f;
  } guests;
  float wantedFov = 70.f;
  bool follow = true;
  float meanFrame = 0.f, slowFor = 0.f, fastFor = 0.f;  // seconds
  float patience = 3.f;  // how long it has to be fast to get better
  bool wentUp = false;
  bool comingBack = false;               // follow has just been chosen again
  float dragged = 0.f;                   // pixels since the button went down
  // Pitch and yaw: per second, to the light, and of the view as it was left
  glm::vec2 followSpeed{0.f}, lastLight{0.f}, lastView{0.f};
  bool showHelp = false;
  float hurry = 1.f;  // how much faster time runs
  bool hasHistory = false;
  bool scaleChanged = false;
  uint32_t drawn = 0;
  std::unique_ptr<vgeu::GpuTimer> gpuTimer;
};

}  // namespace vge
