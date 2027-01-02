#pragma once

#include "field.hpp"
#include "photos.hpp"
#include "vge_base.hpp"
#include "vgeu_build.hpp"
#include "vgeu_compare.hpp"

// std
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace vge {

struct Options {
  int step = 2;  // 1: network, 2: hash grid, 3: 3D Gaussians
  std::string photos;
  int steps = 0;        // where the training ends, 0: chosen by the method
  int until = 0;        // pauses the training after this step
  int iterations = 10;  // steps for every frame
  int rays = 1024;
  int gaussians = 60000;
  float fogCost = 0.003f;
  float structure = 0.f;
  bool emptyBlack = false;  // black pixels of the photos show nothing
  float rate = 0.f;
  bool onlyFullSize = false;
  int seed = 1;
  bool paused = false;
  int view = 0;  // photo for testing whose camera is used at the start
  int show = 0;
  float split = 0.5f;
  float budget = 8.f;  // ms of a frame for the picture
  int samples = 16;    // for each pixel, until a resting picture is done
  std::string saveState, loadState, savePly, log;
  bool checkGradients = false;
};

// Matches View in view.slang.
struct ViewConstants {
  glm::ivec2 size;
  int photo, photoSize, show;
  float split;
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
  // What this frame has asked the GPU to do, to understand its answers later
  struct Work {
    int steps = 0;  // of the training, after the last of them:
    int step = 0;
    bool tested = false;
    Field::Test test;
    int viewRays = 0;
    bool picture = false;
  };
  // The picture appears coarse first: a ray for 8 x 8 pixels, 4, 2, 1. Then
  // all pixels again and again for the average.
  struct Progress {
    int stride = 8;
    int next = 0;     // ray of this stride
    int samples = 0;  // complete pictures
    float milliseconds = 0.f;
  };

  void createField();
  void readResults();
  void printTest();
  void recordTraining(const vk::raii::CommandBuffer& cmd, Work& work);
  void recordTest(const vk::raii::CommandBuffer& cmd, Work& work);
  void recordPicture(const vk::raii::CommandBuffer& cmd, Work& work);
  void recordCommands();
  void updateCamera();
  int raysOf(int stride) const;
  // ms from a change of the camera to all pixels of this stride
  float timeUntil(int stride) const;
  bool training() const;
  // Nothing is left to do.
  bool complete() const;
  void useTestCamera(int index);

  Photos photos;
  std::unique_ptr<vgeu::VgeuBuffer> photoBuffer, image;
  std::unique_ptr<Field> field;
  std::unique_ptr<vgeu::DescriptorTable> viewTable;
  vk::raii::PipelineLayout viewLayout = nullptr;
  vk::raii::Pipeline viewPipeline = nullptr;
  std::unique_ptr<vgeu::GpuTimer> timer;

  std::vector<Work> works;  // by frame in flight
  PhotoCamera viewer{};
  int viewerPhoto = -1;  // the test photo that was taken from here
  bool restartPicture = true;
  Progress progress;
  float raysPerMs = 2000.f;
  int seedOfPicture = 0;

  double trainingMs = 0.0;
  std::vector<float> pictureMs;
  float psnr = 0.f;  // of some rays of the test photos
  std::vector<float> history;
  int lastTest = -1;
  int nextPart = 0, partsRead = 0;  // of the test with all pixels
  std::vector<double> squares;      // by test photo
  float finalPsnr = 0.f;            // of all, the mean over the photos
  std::ofstream logFile;
};

}  // namespace vge
