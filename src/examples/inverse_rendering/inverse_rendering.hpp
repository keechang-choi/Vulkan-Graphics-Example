#pragma once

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

struct Options {
  int step = 2;        // 1: edges, 2: material and light, 3: shape too
  int steps = 0;       // where the training ends, 0: chosen by the step
  int iterations = 0;  // steps for every frame, 0: chosen by the step
  int rays = 8192;     // for each training step
  float rate = 1.f;
  int photos = 24;               // for the training
  int size = 256;                // of a photo
  std::string object = "apple";  // that the photos show
  bool knownLight = false;
  float noise = 0.f;
  float soft = 1.f;  // pixels, width of the edge in step 1
  float eikonal = 0.1f, smooth = 0.01f, mask = 1.f;
  bool allAtOnce = false;  // step 3 does not start with the coarse shape
  float materialSmooth = 0.02f;
  int seed = 1;
  bool paused = false;
  float exposure = 1.f;
  bool compare = false;    // everything next to the right answer
  float lightAngle = 0.f;  // of the light that no photo had, degrees
  float lightSpeed = 0.f;  // degrees for a second
  bool checkGradients = false;
};

// These match the shaders.
struct EdgeConstants {
  int size, way, step;
  float rate, soft;
  int samples, changed;
  float epsilon;
  int fine;
};
struct InverseConstants {
  int count, step, batch, seed;
  int shape, knownLight, trainCount, photoCount;
  int size, width, height, changed;
  float epsilon, rate, eikonal, smooth;
  float maskWeight, sharpness, materialSmooth, noise;
  float levels;
  int onlyOutline;
  float flattest;
  int compare;
  float newTurn;
  int object;
};
struct ShowConstants {
  glm::ivec2 size;
  int step, edgeSize;
  float exposure;
};
struct ViewCamera {
  std::array<glm::vec4, 3> rows;  // camera to world, w: position
  glm::vec4 lens;                 // tan of half the angle of view
};

class VgeExample : public VgeBase {
public:
  VgeExample();
  ~VgeExample();
  void setupCommandLineParser(CLI::App& app) override;
  void setOptions(const std::optional<Options>& options);
  void getEnabledExtensions() override;
  void getEnabledFeatures() override;
  void initVulkan() override;
  void prepare() override;
  void render() override;
  void windowResized() override;
  void renderLoopEnding() override;
  void onUpdateUIOverlay() override;

  Options opts;

private:
  using Buffer = std::unique_ptr<vgeu::VgeuBuffer>;
  // What was found, compared with what was hidden
  struct Found {
    float psnr = 0.f;        // of the photos for testing
    float colorError = 0.f;  // mean difference of the color of the surface
    glm::vec3 scale{1.f};    // by which the found color has to be multiplied
    float colorErrorScaled = 0.f;
    float roughness = 0.f, metalness = 0.f;      // mean differences
    float newLight = 0.f, newLightScaled = 0.f;  // PSNR
    float distance = 0.f;  // from the found surface to the right one
    float angle = 0.f;     // between the normals, in degrees
    float outline = 0.f;   // part of the pixels that hit in one only
  };

  Buffer createBuffer(const std::vector<float>& data) const;
  void createEdges();
  void createInverse();
  void createCameras();
  std::vector<float> initialNumbers(std::vector<float>& rates) const;
  void startEdges();

  EdgeConstants edgeConstants(int way) const;
  InverseConstants inverseConstants() const;
  template <typename Constants>
  void dispatch(const vk::raii::CommandBuffer& cmd,
                const vk::raii::Pipeline& pipeline,
                const vgeu::DescriptorTable& table,
                const vk::raii::PipelineLayout& layout, const Constants& values,
                int groupsX, int groupsY = 1) const;
  void recordEdges(const vk::raii::CommandBuffer& cmd);
  void recordShape(const vk::raii::CommandBuffer& cmd,
                   const InverseConstants& values) const;
  void recordInverse(const vk::raii::CommandBuffer& cmd);
  void recordCommands();
  void updateCamera();

  template <typename Function>
  void submit(const Function& record) const {
    vgeu::oneTimeSubmit(device, commandPool, queue, record);
  }
  std::vector<float> readBack(const vgeu::VgeuBuffer& buffer,
                              size_t count) const;
  std::array<double, 3> edgeErrors();
  Found measure();
  void printFound(const Found& found) const;
  bool checkEdges();
  bool checkInverse();
  bool compareDerivatives(const char* name, int first, int count,
                          const std::vector<float>& derived);

  int step = 0;  // done so far
  // Step 1
  Buffer edgeNumbers, edgeGradients, edgeMoments, edgePictures, edgeSquares;
  std::unique_ptr<vgeu::DescriptorTable> edgeTable;
  vk::raii::PipelineLayout edgeLayout = nullptr;
  struct {
    vk::raii::Pipeline target = nullptr, draw = nullptr, backward = nullptr,
                       outline = nullptr, adam = nullptr;
  } edge;
  // Steps 2 and 3
  int count = 0;  // of the numbers that are learned
  Buffer parameters, gradients, moments, rates, field, fieldGradients;
  Buffer photoPixels, results, image, hidden;
  std::vector<Buffer> cameras;  // by frame, the viewer is the last one
  std::vector<ViewCamera> photoCameras;
  std::unique_ptr<vgeu::DescriptorTable> table;
  vk::raii::PipelineLayout layout = nullptr;
  struct {
    vk::raii::Pipeline train = nullptr, loss = nullptr, bake = nullptr,
                       expect = nullptr, spread = nullptr, adam = nullptr,
                       photos = nullptr, measure = nullptr, view = nullptr;
  } inverse;
  Found found;

  std::unique_ptr<vgeu::DescriptorTable> showTable;
  vk::raii::PipelineLayout showLayout = nullptr;
  vk::raii::Pipeline showPipeline = nullptr;
  std::unique_ptr<vgeu::GpuTimer> timer;  // training, picture
  double trainingMs = 0.0;
  std::vector<bool> trained;  // by frame in flight
  std::vector<bool> drawn;
  float pictureMs = 0.f;
};

}  // namespace vge
