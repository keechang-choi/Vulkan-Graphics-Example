#pragma once

#include "vge_base.hpp"
#include "vgeu_build.hpp"
#include "vgeu_compare.hpp"

// std
#include <array>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace vge {

// What holds the picture, see shaders/neural_image/train.slang
enum Method : int {
  kMlp,        // network of the coordinates
  kEncoded,    // network of waves of the coordinates
  kGrid,       // learned numbers on grids and a small network
  kGaussians,  // sum of soft ellipses
  kMethods,
};

struct Options {
  int step = 0;  // 0: all methods, or only one of them
  std::string image;
  int size = 512;
  int steps = 10000;   // where the training ends
  int iterations = 4;  // steps for every frame
  int batch = 8192;
  float rate = 0.006f;
  int bands = 8;
  int gaussians = 1116;
  int seed = 1;
  float shrink = 1.f;
  bool showError = false;
  float zoom = 1.f;
  std::vector<float> middle{0.5f, 0.5f};
  bool paused = false;
  bool checkGradients = false;
  std::string log;
};

// These match the shaders.
struct TrainConstants {
  int size, count, step, batch;
  float rate;
  int bands;
  float shrink, epsilon;
};
struct ViewConstants {
  glm::vec2 window, middle;
  float zoom;
  int size, only, showError;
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
  void renderLoopEnding() override;
  void onUpdateUIOverlay() override;

  Options opts;

private:
  using Buffer = std::unique_ptr<vgeu::VgeuBuffer>;
  struct Model {
    int count = 0;  // of numbers
    std::vector<float> start, rates;
    Buffer parameters, gradients, moments, rateBuffer, result, numeric;
    std::vector<Buffer> errors;  // by frame in flight
    std::unique_ptr<vgeu::DescriptorTable> table;
    vk::raii::Pipeline train = nullptr, evaluate = nullptr, check = nullptr;
    float psnr = 0.f;
    std::vector<float> history;  // of the PSNR
  };

  void loadTarget();
  void createModels();
  // Numbers to start with
  void initialize(Method method);
  // Copies them to the GPU, which also starts the training again.
  void upload();
  void createPipelines();

  bool active(int method) const {
    return opts.step == 0 || opts.step == method + 1;
  }
  TrainConstants constants(const Model& model) const;
  // The next command sees what the shaders wrote.
  void barrier(const vk::raii::CommandBuffer& cmd);
  void bind(const vk::raii::CommandBuffer& cmd, const Model& model,
            const vk::raii::Pipeline& pipeline, const TrainConstants& values);
  void recordStep(const vk::raii::CommandBuffer& cmd, const Model& model,
                  const TrainConstants& values);
  void readErrors();
  void recordCommands();

  // Compares the derivatives with those from small changes. Throws if they are
  // different.
  void checkGradients();
  std::vector<float> readBack(const vgeu::VgeuBuffer& buffer, size_t count);

  std::vector<glm::vec4> target;
  Buffer targetBuffer;
  std::array<Model, kMethods> models;
  int step = 0;                  // done so far
  std::vector<int> stepOfFrame;  // by frame in flight, -1: nothing to read
  std::unique_ptr<vgeu::GpuTimer>
      timer;  // training and picture of every method
  vk::raii::PipelineLayout trainLayout = nullptr;
  vk::raii::Pipeline adam = nullptr;
  std::unique_ptr<vgeu::DescriptorTable> viewTable;
  vk::raii::PipelineLayout viewLayout = nullptr;
  vk::raii::Pipeline viewPipeline = nullptr;
  std::ofstream logFile;
  bool uiPlaced = false;
};

}  // namespace vge
