#include "radiance_fields.hpp"

#include "splats.hpp"
#include "vgeu_utils.hpp"
#include "volume.hpp"

// libs
#include <glm/gtc/matrix_transform.hpp>

// std
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace vge {

namespace {

constexpr std::array<const char*, 3> kNames{"1 network", "2 hash grid",
                                            "3 Gaussians"};
constexpr int kTestEvery = 100;  // steps

enum Section : uint32_t { kTrain, kTest, kPicture, kSections };

using Stage = vk::PipelineStageFlagBits;
using Access = vk::AccessFlagBits;

float psnrOf(double squares, double rays) {
  return static_cast<float>(
      -10.0 * std::log10(std::max(squares / (3.0 * rays), 1e-10)));
}

}  // namespace

VgeExample::VgeExample() : VgeBase() {
  title = "Radiance Fields";
  shaderLanguage = "slang";
}
VgeExample::~VgeExample() {}

void VgeExample::setupCommandLineParser(CLI::App& app) {
  VgeBase::setupCommandLineParser(app);
  app.add_option("--photos", opts.photos,
                 "Directory that path_tracer --photos has written")
      ->required();
  app.add_option("--step", opts.step, "Method, see docs/19_radiance_fields.md")
      ->check(CLI::Range(1, 3))
      ->capture_default_str();
  app.add_option("--steps", opts.steps, "Where the training ends")
      ->check(CLI::Range(1, 10000000));
  app.add_option("--until", opts.until,
                 "Pauses the training after this step. With --save-state it "
                 "goes on another time");
  app.add_option("--iterations", opts.iterations, "Training steps for a frame")
      ->check(CLI::Range(1, 200))
      ->capture_default_str();
  app.add_option("--rays", opts.rays, "For each training step")
      ->check(CLI::Range(64, 16384))
      ->capture_default_str();
  app.add_option("--fog-cost", opts.fogCost,
                 "Of density that takes away a little light, for steps 1 and 2")
      ->check(CLI::Range(0.f, 1.f))
      ->capture_default_str();
  app.add_option("--empty-black", opts.emptyBlack,
                 "Step 3: black pixels of the photos show nothing")
      ->capture_default_str();
  app.add_option("--structure", opts.structure,
                 "Step 3: part of the loss that compares windows (SSIM) "
                 "instead of pixels, 0.2 in the paper")
      ->check(CLI::Range(0.f, 1.f))
      ->capture_default_str();
  app.add_option("--gaussians", opts.gaussians, "How many, for step 3")
      ->check(CLI::Range(1000, 400000))
      ->capture_default_str();
  app.add_option("--rate", opts.rate, "How far a training step goes");
  app.add_flag("--only-full-size", opts.onlyFullSize,
               "Does not start with smaller photos");
  app.add_option("--seed", opts.seed, "Of the random numbers");
  app.add_flag("--paused", opts.paused, "Starts without training");
  app.add_option("--view", opts.view, "Test photo whose camera is used");
  app.add_option("--show", opts.show,
                 "0: learned, 1: photo, 2: half and half, 3: difference x4")
      ->check(CLI::Range(0, 3));
  app.add_option("--split", opts.split, "Where the halves meet, 0 to 1")
      ->check(CLI::Range(0.f, 1.f));
  app.add_option("--budget", opts.budget, "ms of a frame for the picture")
      ->check(CLI::Range(0.5f, 200.f))
      ->capture_default_str();
  app.add_option("--samples", opts.samples,
                 "For each pixel, when the camera rests")
      ->check(CLI::Range(1, 4096))
      ->capture_default_str();
  app.add_option("--save-state", opts.saveState,
                 "Writes what was learned to this file at the end");
  app.add_option("--load-state", opts.loadState, "Goes on from such a file");
  app.add_option("--save-ply", opts.savePly,
                 "Writes the Gaussians of step 3, for gaussian_splatting");
  app.add_option("--log", opts.log, "Error over time, a .csv file");
  app.add_flag("--check-gradients", opts.checkGradients,
               "Compares the derivatives with small changes");
}

void VgeExample::setOptions(const std::optional<Options>& options) {
  if (options) opts = *options;
  if (opts.steps == 0) opts.steps = opts.step == 3 ? 10000 : 20000;
  // Until everything is done, see render()
  if (headless && !maxFrames) maxFrames = std::numeric_limits<uint32_t>::max();
}

void VgeExample::getEnabledExtensions() {
  VgeBase::getEnabledExtensions();
  enabledDeviceExtensions.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
}

void VgeExample::getEnabledFeatures() {
  static vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT atomicFloat;
  atomicFloat.shaderBufferFloat32AtomicAdd = true;
  atomicFloat.pNext = nullptr;
  deviceCreatepNextChain = &atomicFloat;
}

void VgeExample::initVulkan() {
  if (shaderLanguage != "slang")
    throw std::runtime_error("The shaders of this example are only in Slang.");
  photos = loadPhotos(opts.photos);
  std::cout << photos.trainCount << " photos for training, " << photos.testCount
            << " for testing, " << photos.size << " x " << photos.size
            << std::endl;
  useTestCamera(std::clamp(opts.view, 0, photos.testCount - 1));
  VgeBase::initVulkan();
}

void VgeExample::useTestCamera(int index) {
  const PhotoCamera& photo = photos.cameras[photos.trainCount + index];
  glm::mat4 toWorld{1.f};
  for (int row = 0; row < 3; row++)
    for (int column = 0; column < 4; column++)
      toWorld[column][row] = photo.rows[row][column];
  camera.setViewMatrix(glm::inverse(toWorld));
  camera.setPerspectiveProjection(
      2.f * std::atan(photo.lens.y),
      static_cast<float>(width) / static_cast<float>(height), 0.05f, 100.f);
  viewerTransform.translation = camera.getPosition();
  viewerTransform.rotation = camera.getRotationYXZ();
}

void VgeExample::prepare() {
  VgeBase::prepare();
  timer = std::make_unique<vgeu::GpuTimer>(physicalDevice, device,
                                           MAX_CONCURRENT_FRAMES, kSections);
  photoBuffer = vgeu::createDeviceBuffer(
      device, globalAllocator->getAllocator(), queue, commandPool,
      photos.pixels.data(), photos.pixels.size() * sizeof(uint32_t),
      vk::BufferUsageFlagBits::eStorageBuffer);
  createField();
  if (opts.checkGradients) {
    std::cout << kNames[opts.step - 1] << ", derivatives:" << std::endl;
    if (!field->checkGradients())
      throw std::runtime_error("The derivatives are wrong.");
    maxFrames = 1;
  }
  if (!opts.log.empty()) {
    logFile.open(opts.log);
    logFile << "step,seconds,psnr\n";
  }

  using ShaderStage = vk::ShaderStageFlagBits;
  viewTable = std::make_unique<vgeu::DescriptorTable>(
      device,
      std::vector<vgeu::Binding>(
          2, {vk::DescriptorType::eStorageBuffer, ShaderStage::eFragment}),
      1);
  viewTable->write(0, 1, photoBuffer->descriptorInfo());
  windowResized();
  viewLayout = vgeu::createPipelineLayout(
      device, {viewTable->layout()},
      {{ShaderStage::eFragment, 0, sizeof(ViewConstants)}});
  vgeu::GraphicsPipelineInfo info;
  info.vertexShader = getShadersPath() + "/radiance_fields/view.vert.spv";
  info.fragmentShader = getShadersPath() + "/radiance_fields/view.frag.spv";
  info.layout = *viewLayout;
  info.renderPass = *renderPass;
  info.depthTest = info.depthWrite = false;
  viewPipeline = vgeu::createGraphicsPipeline(device, pipelineCache, info);
  prepared = true;
}

void VgeExample::createField() {
  FieldSettings settings;
  settings.method = opts.step - 1;
  settings.steps = opts.steps;
  settings.rate = opts.rate;
  settings.coarse = !opts.onlyFullSize;
  settings.rays = opts.rays;
  settings.fogCost = opts.fogCost;
  settings.emptyBlack = opts.emptyBlack;
  settings.structure = opts.structure;
  settings.gaussians = opts.gaussians;
  settings.seed = opts.seed;
  const FieldContext context{device,
                             globalAllocator->getAllocator(),
                             queue,
                             commandPool,
                             pipelineCache,
                             getShadersPath() + "/radiance_fields/",
                             getShadersPath() + "/..",
                             photos,
                             *photoBuffer,
                             MAX_CONCURRENT_FRAMES};
  if (opts.step == 3)
    field = std::make_unique<SplatField>(context, settings);
  else
    field = std::make_unique<VolumeField>(context, settings);
  if (!opts.loadState.empty()) field->load(opts.loadState);
  std::cout << kNames[opts.step - 1] << ": " << field->count() << " numbers, "
            << static_cast<double>(field->count()) * sizeof(float) / 1048576.0
            << " MB" << std::endl;
  works.assign(MAX_CONCURRENT_FRAMES, {});
  squares.assign(static_cast<size_t>(photos.testCount), 0.0);
}

void VgeExample::windowResized() {
  if (!viewTable) return;  // called by the base before prepare() is done
  const vk::Extent2D extent = swapChainData->swapChainExtent;
  image = vgeu::createDeviceBuffer(
      globalAllocator->getAllocator(),
      sizeof(glm::vec4) * static_cast<vk::DeviceSize>(extent.width) *
          extent.height,
      vk::BufferUsageFlagBits::eStorageBuffer |
          vk::BufferUsageFlagBits::eTransferDst);
  viewTable->write(0, 0, image->descriptorInfo());
  field->setImage(*image);
  restartPicture = true;
}

// ---------------------------------------------------------------------------
// What to do in a frame

bool VgeExample::training() const {
  return !opts.paused && !paused && !field->finished() &&
         (opts.until == 0 || field->step() < opts.until);
}

bool VgeExample::complete() const {
  return !training() && partsRead >= field->testParts() &&
         progress.samples >= opts.samples;
}

int VgeExample::raysOf(int stride) const {
  const auto w = static_cast<int>(swapChainData->swapChainExtent.width);
  const auto h = static_cast<int>(swapChainData->swapChainExtent.height);
  if (stride == 0) return w * h;
  if (stride == 8) return ((w + 7) / 8) * ((h + 7) / 8);
  const int block = 2 * stride;
  return 3 * ((w + block - 1) / block) * ((h + block - 1) / block);
}

float VgeExample::timeUntil(int stride) const {
  int rays = 0;
  for (int s = 8; s >= stride; s /= 2) rays += raysOf(s);
  return static_cast<float>(rays) / raysPerMs;
}

void VgeExample::updateCamera() {
  const glm::mat4 toWorld = camera.getInverseView();
  const glm::mat4 projection = camera.getProjection();
  const vk::Extent2D extent = swapChainData->swapChainExtent;
  const float tangent = 1.f / std::abs(projection[1][1]);
  PhotoCamera now{};
  for (int row = 0; row < 3; row++)
    for (int column = 0; column < 4; column++)
      now.rows[row][column] = toWorld[column][row];
  now.lens = {tangent * static_cast<float>(extent.width) /
                  static_cast<float>(extent.height),
              tangent, 0.f, 0.f};
  float moved = 0.f;
  for (int row = 0; row < 3; row++)
    moved += glm::length(now.rows[row] - viewer.rows[row]);
  if (moved > 1e-5f || now.lens != viewer.lens) {
    restartPicture = true;
    viewer = now;
    viewerPhoto = -1;
    for (int i = 0; i < photos.testCount; i++) {
      float distance = 0.f;
      for (int row = 0; row < 3; row++)
        distance += glm::length(
            now.rows[row] - photos.cameras[photos.trainCount + i].rows[row]);
      if (distance < 1e-3f) viewerPhoto = photos.trainCount + i;
    }
  }
  field->setCamera(currentFrameIndex, viewer);
}

void VgeExample::readResults() {
  Work& work = works[currentFrameIndex];
  if (work.steps > 0) trainingMs += timer->last(kTrain);
  if (work.picture) pictureMs.push_back(timer->last(kPicture));
  if (work.viewRays > 0) {
    const float ms = timer->last(kPicture);
    if (work.viewRays > 1000 && ms > 0.f) {
      const float now = static_cast<float>(work.viewRays) / ms;
      raysPerMs += 0.2f * (now - raysPerMs);
    }
  }
  if (work.tested) {
    const double sum = field->sumOfErrors(currentFrameIndex, work.test);
    if (work.test.photo < 0) {
      psnr = psnrOf(sum, work.test.pixels);
      history.push_back(psnr);
      if (logFile)
        logFile << work.step << ',' << trainingMs / 1000.0 << ',' << psnr
                << std::endl;
    } else {
      squares[static_cast<size_t>(work.test.photo)] += sum;
      if (++partsRead == field->testParts()) printTest();
    }
  }
  work = {};
}

void VgeExample::printTest() {
  const double pixels = photos.size * photos.size;
  finalPsnr = 0.f;
  for (const double sum : squares)
    finalPsnr += psnrOf(sum, pixels) / static_cast<float>(photos.testCount);
  std::cout << kNames[opts.step - 1] << ": step " << field->step() << ", "
            << trainingMs / 1000.0 << " s of training, PSNR " << finalPsnr
            << " dB on the test photos (";
  for (size_t i = 0; i < squares.size(); i++)
    std::cout << (i ? ", " : "") << psnrOf(squares[i], pixels);
  std::cout << ")" << std::endl;
}

// ---------------------------------------------------------------------------
// Frame

void VgeExample::recordTraining(const vk::raii::CommandBuffer& cmd,
                                Work& work) {
  if (!training()) return;
  while (work.steps < opts.iterations && training()) {
    field->recordStep(cmd, currentFrameIndex);
    work.steps++;
  }
  work.step = field->step();
  // What was learned has changed: once more, when it is done.
  nextPart = partsRead = 0;
  finalPsnr = 0.f;
  std::fill(squares.begin(), squares.end(), 0.0);
  if (!training()) restartPicture = true;
}

void VgeExample::recordTest(const vk::raii::CommandBuffer& cmd, Work& work) {
  if (work.steps > 0) {
    if (field->step() / kTestEvery == lastTest) return;
    lastTest = field->step() / kTestEvery;
    work.tested = true;
    work.test = field->recordQuickTest(cmd, currentFrameIndex);
    return;
  }
  if (nextPart >= field->testParts()) return;
  work.tested = true;
  work.test = field->recordTest(cmd, currentFrameIndex, nextPart++);
}

void VgeExample::recordPicture(const vk::raii::CommandBuffer& cmd, Work& work) {
  if (restartPicture) {
    restartPicture = false;
    progress = {};
    cmd.fillBuffer(image->getBuffer(), 0, VK_WHOLE_SIZE, 0);
    vgeu::memoryBarrier(cmd, Stage::eTransfer, Access::eTransferWrite,
                        Stage::eComputeShader | Stage::eFragmentShader,
                        Access::eShaderRead | Access::eShaderWrite);
  }
  const bool changing = work.steps > 0;
  // Nobody sees it.
  if (headless && changing) return;
  if (!changing && progress.samples >= opts.samples) return;
  if (field->immediate()) {
    Field::Picture picture{};
    picture.width = static_cast<int>(swapChainData->swapChainExtent.width);
    picture.height = static_cast<int>(swapChainData->swapChainExtent.height);
    field->recordPicture(cmd, currentFrameIndex, picture);
    work.picture = true;
    // More samples would be the same picture. Headless they are for the time.
    progress.samples = headless ? progress.samples + 1 : opts.samples;
    progress.stride = 0;
    return;
  }
  int left = std::max(static_cast<int>(opts.budget * raysPerMs), 256);
  while (left > 0 && (changing || progress.samples < opts.samples)) {
    const int all = raysOf(progress.stride);
    Field::Picture picture{};
    picture.width = static_cast<int>(swapChainData->swapChainExtent.width);
    picture.height = static_cast<int>(swapChainData->swapChainExtent.height);
    picture.first = progress.next;
    picture.count = std::min(all - progress.next, left);
    picture.stride = progress.stride;
    // While it learns, new pixels replace old ones. Otherwise they are
    // averaged.
    picture.keep = progress.stride == 0 && !changing;
    picture.seed = ++seedOfPicture;
    field->recordPicture(cmd, currentFrameIndex, picture);
    left -= picture.count;
    work.viewRays += picture.count;
    progress.next += picture.count;
    if (progress.next < all) break;
    progress.next = 0;
    if (progress.stride <= 1) progress.samples++;
    progress.stride = progress.stride > 1 ? progress.stride / 2 : 0;
    if (changing) break;  // once for each frame is enough
  }
  progress.milliseconds += static_cast<float>(work.viewRays) / raysPerMs;
}

void VgeExample::recordCommands() {
  const vk::raii::CommandBuffer& cmd = drawCmdBuffers[currentFrameIndex];
  Work& work = works[currentFrameIndex];
  cmd.begin({});
  timer->begin(cmd, currentFrameIndex);
  // The frame before may still draw or learn.
  vgeu::memoryBarrier(
      cmd, Stage::eFragmentShader | Stage::eComputeShader, Access::eShaderWrite,
      Stage::eComputeShader | Stage::eTransfer,
      Access::eShaderRead | Access::eShaderWrite | Access::eTransferWrite);
  recordTraining(cmd, work);
  timer->mark(cmd);
  recordTest(cmd, work);
  timer->mark(cmd);
  recordPicture(cmd, work);
  timer->mark(cmd);

  const vk::Extent2D extent = swapChainData->swapChainExtent;
  const std::array<vk::ClearValue, 2> clear{vk::ClearColorValue(),
                                            vk::ClearDepthStencilValue(1.f, 0)};
  cmd.beginRenderPass(
      vk::RenderPassBeginInfo(*renderPass, *frameBuffers[currentImageIndex],
                              vk::Rect2D({0, 0}, extent), clear),
      vk::SubpassContents::eInline);
  vgeu::setFullViewport(cmd, extent);
  cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *viewPipeline);
  cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *viewLayout, 0,
                         (*viewTable)[0], nullptr);
  const ViewConstants view{
      {static_cast<int>(extent.width), static_cast<int>(extent.height)},
      viewerPhoto,
      photos.size,
      opts.show,
      opts.split};
  cmd.pushConstants<ViewConstants>(*viewLayout,
                                   vk::ShaderStageFlagBits::eFragment, 0, view);
  cmd.draw(3, 1, 0, 0);
  drawUI(cmd);
  cmd.endRenderPass();
  cmd.end();
}

void VgeExample::render() {
  if (!prepared) return;
  const vk::Result result =
      device.waitForFences(*waitFences[currentFrameIndex], VK_TRUE,
                           std::numeric_limits<uint64_t>::max());
  assert(result != vk::Result::eTimeout && "Timed out: waitFence");
  device.resetFences(*waitFences[currentFrameIndex]);
  prepareFrame();
  timer->read(currentFrameIndex);
  readResults();
  field->beginFrame(currentFrameIndex);
  updateCamera();
  recordCommands();

  const vk::PipelineStageFlags waitStage =
      vk::PipelineStageFlagBits::eColorAttachmentOutput;
  queue.submit(vk::SubmitInfo(*presentCompleteSemaphores[currentFrameIndex],
                              waitStage, *drawCmdBuffers[currentFrameIndex],
                              *renderCompleteSemaphores[currentFrameIndex]),
               *waitFences[currentFrameIndex]);
  // Without a window and a number of frames: this one is the last.
  if (headless && maxFrames == std::numeric_limits<uint32_t>::max() &&
      complete())
    maxFrames = getSubmittedFrames() + 1;
  submitFrame();
}

// ---------------------------------------------------------------------------
// Output

void VgeExample::renderLoopEnding() {
  if (!opts.saveState.empty()) field->save(opts.saveState);
  if (!opts.savePly.empty())
    if (const auto* splats = dynamic_cast<const SplatField*>(field.get()))
      splats->savePly(opts.savePly);
  if (!maxFrames || opts.checkGradients) return;
  if (field->immediate()) {
    std::sort(pictureMs.begin(), pictureMs.end());
    if (!pictureMs.empty())  // other programs only make it slower
      std::cout << kNames[opts.step - 1] << ": "
                << pictureMs[pictureMs.size() / 10] << " ms for a picture"
                << std::endl;
    return;
  }
  std::cout << kNames[opts.step - 1] << ": " << raysPerMs
            << " rays in a ms. Picture: " << timeUntil(8)
            << " ms until the first, " << timeUntil(1)
            << " ms until all pixels, " << progress.samples << " samples in "
            << progress.milliseconds << " ms" << std::endl;
}

void VgeExample::onUpdateUIOverlay() {
  int method = opts.step - 1;
  if (ImGui::Combo("step", &method,
                   "1 network (NeRF)\0"
                   "2 hash grid\0"
                   "3 Gaussians\0")) {
    opts.step = method + 1;
    opts.steps = 0;
    opts.loadState.clear();
    restart = true;
  }
  ImGui::Text("training step %d of %d%s", field->step(), opts.steps,
              field->finished() ? ", done" : "");
  ImGui::Text("%.1f s on the GPU, PSNR %.2f dB", trainingMs / 1000.0,
              finalPsnr > 0.f ? finalPsnr : psnr);
  if (!history.empty())
    ImGui::PlotLines("PSNR", history.data(), static_cast<int>(history.size()),
                     0, nullptr, 5.f, 35.f, ImVec2(0.f, 60.f));
  ImGui::Checkbox("pause", &opts.paused);
  ImGui::SliderInt("steps a frame", &opts.iterations, 1, 50);
  ImGui::Separator();
  ImGui::Text("picture: %d samples, stride %d", progress.samples,
              std::max(progress.stride, 1));
  ImGui::Text("first %.1f ms, all pixels %.1f ms", timeUntil(8), timeUntil(1));
  ImGui::SliderFloat("budget", &opts.budget, 1.f, 50.f, "%.0f ms");
  ImGui::SliderInt("samples", &opts.samples, 1, 256);
  ImGui::Combo("show", &opts.show,
               "learned\0photo\0half and half\0difference x4\0");
  ImGui::SliderFloat("split", &opts.split, 0.f, 1.f);
  if (ImGui::SliderInt("test photo", &opts.view, 0, photos.testCount - 1))
    useTestCamera(opts.view);
  if (viewerPhoto < 0) ImGui::Text("(no photo was taken from here)");
}

}  // namespace vge

VULKAN_EXAMPLE_MAIN()
