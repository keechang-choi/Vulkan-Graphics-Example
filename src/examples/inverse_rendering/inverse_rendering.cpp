#include "inverse_rendering.hpp"

#include "hidden.hpp"
#include "vgeu_random.hpp"
#include "vgeu_utils.hpp"

// libs
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

// std
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace vge {

namespace {

// As in edges.slang
constexpr int kBlob = 13, kWays = 3, kEdgeSize = 128;
constexpr std::array<const char*, kWays> kWayNames{
    "hard edge, without its motion", "soft edge", "hard edge and its motion"};
constexpr int kFine = 4;        // rays of a pixel in x and in y
constexpr int kOutline = 2048;  // samples

// As in inverse.slang
constexpr int kLights = 16, kLightNumbers = 8;
constexpr int kMaterialAt = kLights * kLightNumbers;
constexpr int kMaterialSide = 64, kChannels = 5;
constexpr int kShapeAt =
    kMaterialAt + kMaterialSide * kMaterialSide * kMaterialSide * kChannels;
constexpr std::array<int, 4> kCells{8, 16, 32, 64};
constexpr int kField = 65 * 65 * 65;
constexpr int kGroup = 64, kMostGroups = 65535;
constexpr int kTestPhotos = 4;
constexpr int kResult = 32;  // floats for each pixel that is measured

enum Section : uint32_t { kTrain, kPicture, kSections };

using Stage = vk::PipelineStageFlagBits;
using Access = vk::AccessFlagBits;
using Usage = vk::BufferUsageFlagBits;

int groupsFor(int threads) { return (threads + kGroup - 1) / kGroup; }

float psnrOf(double squares, double values) {
  return static_cast<float>(
      -10.0 * std::log10(std::max(squares / std::max(values, 1.0), 1e-10)));
}
// As it is shown: bright light does not count more than it is seen.
double shown(double light) {
  return std::pow(light / (1.0 + 0.5 * light), 1.0 / 2.2);
}

}  // namespace

VgeExample::VgeExample() : VgeBase() {
  title = "Inverse Rendering";
  shaderLanguage = "slang";
  width = 1536;
  height = 1024;
}
VgeExample::~VgeExample() {}

void VgeExample::setupCommandLineParser(CLI::App& app) {
  VgeBase::setupCommandLineParser(app);
  app.add_option("--step", opts.step,
                 "1: edges, 2: material and light, 3: shape too, see "
                 "docs/20_inverse_rendering.md")
      ->check(CLI::Range(1, 3))
      ->capture_default_str();
  app.add_option("--object", opts.object,
                 "What the photos of steps 2 and 3 show. ring: a ball with a "
                 "ring, which is a formula")
      ->check(CLI::IsMember({"helmet", "fox", "apple", "ring"}))
      ->capture_default_str();
  app.add_option("--steps", opts.steps, "Where the training ends")
      ->check(CLI::Range(1, 1000000));
  app.add_option("--iterations", opts.iterations, "Training steps for a frame")
      ->check(CLI::Range(1, 200));
  app.add_option("--rays", opts.rays, "For each training step")
      ->check(CLI::Range(64, 65536))
      ->capture_default_str();
  app.add_option("--rate", opts.rate, "How far a training step goes")
      ->capture_default_str();
  app.add_option("--photos", opts.photos, "How many, for the training")
      ->check(CLI::Range(1, 64))
      ->capture_default_str();
  app.add_option("--size", opts.size, "Of a photo in pixels")
      ->check(CLI::IsMember({64, 128, 256, 512}))
      ->capture_default_str();
  app.add_flag("--known-light", opts.knownLight, "Only the surface is learned");
  app.add_option("--noise", opts.noise,
                 "Of the photos, as a part of the brightness")
      ->check(CLI::Range(0.f, 1.f));
  app.add_option("--soft", opts.soft,
                 "Width of the soft edge of step 1, pixels")
      ->check(CLI::Range(0.05f, 20.f))
      ->capture_default_str();
  app.add_option("--eikonal", opts.eikonal,
                 "How much the shape has to be a distance, for step 3")
      ->capture_default_str();
  app.add_option("--smooth", opts.smooth,
                 "How smooth the shape has to be, for step 3")
      ->capture_default_str();
  app.add_option("--mask", opts.mask, "Weight of the outline, for step 3")
      ->capture_default_str();
  app.add_flag("--all-at-once", opts.allAtOnce,
               "Step 3 learns the fine shape from the start, and from colors");
  app.add_option("--material-smooth", opts.materialSmooth,
                 "How much neighbours have the same material")
      ->capture_default_str();
  app.add_option("--seed", opts.seed, "Of the random numbers");
  app.add_flag("--paused", opts.paused, "Starts without training");
  app.add_option("--exposure", opts.exposure, "Of what is shown");
  app.add_flag("--compare", opts.compare,
               "Shows everything next to the right answer");
  app.add_option("--light-angle", opts.lightAngle,
                 "Turns the light that no photo had, degrees");
  app.add_option("--light-speed", opts.lightSpeed,
                 "The same all the time, degrees for a second");
  app.add_flag("--check-gradients", opts.checkGradients,
               "Compares the derivatives with small changes");
}

void VgeExample::setOptions(const std::optional<Options>& options) {
  if (options) opts = *options;
  if (opts.steps == 0)
    opts.steps = opts.step == 1 ? 400 : opts.step == 2 ? 3000 : 6000;
  if (opts.iterations == 0) opts.iterations = opts.step == 1 ? 2 : 5;
  // Until the training ends
  if (headless && !maxFrames && !opts.paused)
    maxFrames = static_cast<uint32_t>(opts.steps / opts.iterations + 3);
}

void VgeExample::initVulkan() {
  if (shaderLanguage != "slang")
    throw std::runtime_error("The shaders of this example are only in Slang.");
  camera.setViewTarget(glm::vec3(1.3f, -1.1f, -2.5f), glm::vec3(0.f));
  viewerTransform.translation = camera.getPosition();
  viewerTransform.rotation = camera.getRotationYXZ();
  VgeBase::initVulkan();
}

void VgeExample::getEnabledExtensions() {
  using AtomicFloat = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT;
  if (!physicalDevice.getFeatures2<vk::PhysicalDeviceFeatures2, AtomicFloat>()
           .get<AtomicFloat>()
           .shaderBufferFloat32AtomicAdd)
    throw std::runtime_error(
        "This GPU cannot add floats of many threads (VK_EXT_shader_atomic_float"
        "), which the training needs.");
  enabledDeviceExtensions.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
}

void VgeExample::getEnabledFeatures() {
  static vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT atomicFloat;
  atomicFloat.shaderBufferFloat32AtomicAdd = true;
  atomicFloat.pNext = nullptr;
  deviceCreatepNextChain = &atomicFloat;
}

void VgeExample::prepare() {
  VgeBase::prepare();
  timer = std::make_unique<vgeu::GpuTimer>(physicalDevice, device,
                                           MAX_CONCURRENT_FRAMES, kSections);
  trained.assign(MAX_CONCURRENT_FRAMES, false);
  drawn.assign(MAX_CONCURRENT_FRAMES, false);
  createEdges();
  if (opts.step > 1) createInverse();

  using ShaderStage = vk::ShaderStageFlagBits;
  showTable = std::make_unique<vgeu::DescriptorTable>(
      device,
      std::vector<vgeu::Binding>(
          2, {vk::DescriptorType::eStorageBuffer, ShaderStage::eFragment}),
      1);
  showTable->write(0, 1, edgePictures->descriptorInfo());
  windowResized();
  showLayout = vgeu::createPipelineLayout(
      device, {showTable->layout()},
      {{ShaderStage::eFragment, 0, sizeof(ShowConstants)}});
  vgeu::GraphicsPipelineInfo info;
  const std::string path = getShadersPath() + "/inverse_rendering/";
  info.vertexShader = path + "inverse_show.vert.spv";
  info.fragmentShader = path + "inverse_show.frag.spv";
  info.layout = *showLayout;
  info.renderPass = *renderPass;
  info.depthTest = info.depthWrite = false;
  showPipeline = vgeu::createGraphicsPipeline(device, pipelineCache, info);

  if (opts.checkGradients) {
    std::cout << "Derivatives against small changes:" << std::endl;
    if (!(opts.step == 1 ? checkEdges() : checkInverse()))
      throw std::runtime_error("The derivatives are wrong.");
    opts.paused = true;
    maxFrames = 1;
  }
  prepared = true;
}

// ---------------------------------------------------------------------------
// Resources

VgeExample::Buffer VgeExample::createBuffer(
    const std::vector<float>& data) const {
  return vgeu::createDeviceBuffer(
      device, globalAllocator->getAllocator(), queue, commandPool, data.data(),
      data.size() * sizeof(float),
      Usage::eStorageBuffer | Usage::eTransferSrc | Usage::eTransferDst);
}

void VgeExample::startEdges() {
  // A disc that lies partly over the blob that is to be found
  std::vector<float> start(kWays * kBlob);
  for (int way = 0; way < kWays; way++) {
    float* blob = &start[static_cast<size_t>(way * kBlob)];
    blob[0] = -0.25f;
    blob[1] = 0.25f;
    blob[2] = 0.3f;
  }
  edgeNumbers = createBuffer(start);
  edgeGradients = createBuffer(std::vector<float>(start.size()));
  edgeMoments = createBuffer(std::vector<float>(2 * start.size()));
  edgeTable->write(0, 0, edgeNumbers->descriptorInfo());
  edgeTable->write(0, 1, edgeGradients->descriptorInfo());
  edgeTable->write(0, 2, edgeMoments->descriptorInfo());
}

void VgeExample::createEdges() {
  const size_t pixels = kEdgeSize * kEdgeSize;
  edgePictures = createBuffer(std::vector<float>((kWays + 1) * pixels));
  edgeSquares = createBuffer(std::vector<float>(kWays * pixels));
  edgeTable = std::make_unique<vgeu::DescriptorTable>(
      device,
      std::vector<vgeu::Binding>(5, {vk::DescriptorType::eStorageBuffer,
                                     vk::ShaderStageFlagBits::eCompute}),
      1);
  edgeTable->write(0, 3, edgePictures->descriptorInfo());
  edgeTable->write(0, 4, edgeSquares->descriptorInfo());
  startEdges();
  edgeLayout = vgeu::createPipelineLayout(
      device, {edgeTable->layout()},
      {{vk::ShaderStageFlagBits::eCompute, 0, sizeof(EdgeConstants)}});
  const auto compute = [&](const char* name) {
    return vgeu::createComputePipeline(
        device, pipelineCache,
        getShadersPath() + "/inverse_rendering/edge_" + name + ".comp.spv",
        *edgeLayout);
  };
  edge.target = compute("target");
  edge.draw = compute("draw");
  edge.backward = compute("backward");
  edge.outline = compute("outline");
  edge.adam = compute("adam");
  submit([&](const vk::raii::CommandBuffer& cmd) {
    EdgeConstants values = edgeConstants(0);
    values.fine = 16;  // almost the real areas
    dispatch(cmd, edge.target, *edgeTable, edgeLayout, values, kEdgeSize / 8,
             kEdgeSize / 8);
  });
}

// Evenly around the object, a few of them only for testing
void VgeExample::createCameras() {
  const int all = opts.photos + kTestPhotos;
  const float tangent = std::tan(0.5f * glm::radians(42.f));
  std::vector<ViewCamera> testing;
  for (int i = 0; i < all; i++) {
    const float height =
        0.9f - 1.6f * (static_cast<float>(i) + 0.5f) / static_cast<float>(all);
    const float angle = static_cast<float>(i) * 2.399963f;  // golden angle
    const float side = std::sqrt(1.f - height * height);
    const glm::vec3 eye = 3.2f * glm::vec3(side * std::cos(angle), -height,
                                           side * std::sin(angle));
    const glm::vec3 forward = glm::normalize(-eye);
    const glm::vec3 right =
        glm::normalize(glm::cross(glm::vec3(0.f, 1.f, 0.f), forward));
    const glm::vec3 down = glm::cross(forward, right);
    ViewCamera view{};
    for (int row = 0; row < 3; row++)
      view.rows[static_cast<size_t>(row)] =
          glm::vec4(right[row], down[row], forward[row], eye[row]);
    view.lens = glm::vec4(tangent, tangent, 0.f, 0.f);
    const bool test = i % (all / kTestPhotos) == all / kTestPhotos / 2 &&
                      static_cast<int>(testing.size()) < kTestPhotos;
    (test ? testing : photoCameras).push_back(view);
  }
  photoCameras.insert(photoCameras.end(), testing.begin(), testing.end());
}

std::vector<float> VgeExample::initialNumbers(std::vector<float>& rate) const {
  std::vector<float> start;
  const auto add = [&](float value, float speed) {
    start.push_back(value);
    rate.push_back(speed);
  };
  // Dim white lights from everywhere
  for (int i = 0; i < kLights; i++) {
    const float y = 1.f - 2.f * (static_cast<float>(i) + 0.5f) / kLights;
    const float angle = static_cast<float>(i) * 2.399963f;
    const float side = std::sqrt(1.f - y * y);
    add(side * std::cos(angle), 0.01f);
    add(y, 0.01f);
    add(side * std::sin(angle), 0.01f);
    add(std::log(8.f), 0.02f);
    for (int c = 0; c < 3; c++) add(std::log(0.8f), 0.02f);
    add(0.f, 0.f);
  }
  for (int i = 0; i < kMaterialSide * kMaterialSide * kMaterialSide; i++) {
    for (int c = 0; c < 4; c++) add(0.f, 0.03f);  // gray, half rough
    add(-1.f, 0.03f);                             // hardly a metal
  }
  float speed = 0.001f;
  for (const int cells : kCells) {
    for (int i = 0; i < (cells + 1) * (cells + 1) * (cells + 1); i++)
      add(0.f, speed);
    speed *= 0.4f;
  }
  return start;
}

void VgeExample::createInverse() {
  createCameras();
  std::vector<float> rate;
  const std::vector<float> start = initialNumbers(rate);
  count = static_cast<int>(start.size());
  const auto photoCount = static_cast<size_t>(photoCameras.size());
  const size_t pixels = static_cast<size_t>(opts.size) * opts.size;
  parameters = createBuffer(start);
  rates = createBuffer(rate);
  gradients = createBuffer(std::vector<float>(start.size()));
  moments = createBuffer(std::vector<float>(2 * start.size()));
  field = createBuffer(std::vector<float>(kField));
  fieldGradients = createBuffer(std::vector<float>(kField));
  const auto create = [&](size_t floats) {
    return vgeu::createDeviceBuffer(
        globalAllocator->getAllocator(), floats * sizeof(float),
        Usage::eStorageBuffer | Usage::eTransferSrc);
  };
  photoPixels = create(4 * pixels * photoCount);
  results = create(
      std::max(kResult * pixels * kTestPhotos, 4 * static_cast<size_t>(65536)));

  table = std::make_unique<vgeu::DescriptorTable>(
      device,
      std::vector<vgeu::Binding>(11, {vk::DescriptorType::eStorageBuffer,
                                      vk::ShaderStageFlagBits::eCompute}),
      MAX_CONCURRENT_FRAMES);
  const std::array<vgeu::VgeuBuffer*, 8> buffers{
      parameters.get(), gradients.get(),      moments.get(),     rates.get(),
      field.get(),      fieldGradients.get(), photoPixels.get(), results.get()};
  for (uint32_t i = 0; i < buffers.size(); i++)
    table->writeAll(i, buffers[i]->descriptorInfo());
  const std::vector<uint32_t> grid =
      opts.object == "ring" ? std::vector<uint32_t>(3)
                            : createHiddenObject(opts.object, getAssetsPath());
  hidden = vgeu::createDeviceBuffer(
      device, globalAllocator->getAllocator(), queue, commandPool, grid.data(),
      grid.size() * sizeof(uint32_t),
      Usage::eStorageBuffer | Usage::eTransferDst);
  table->writeAll(10, hidden->descriptorInfo());
  // Until the window has its own size, see windowResized()
  table->writeAll(8, results->descriptorInfo());
  for (uint32_t frame = 0; frame < MAX_CONCURRENT_FRAMES; frame++) {
    cameras.push_back(vgeu::createMappedBuffer(
        globalAllocator->getAllocator(), (photoCount + 1) * sizeof(ViewCamera),
        Usage::eStorageBuffer));
    std::memcpy(cameras[frame]->getMappedData(), photoCameras.data(),
                photoCount * sizeof(ViewCamera));
    table->write(frame, 9, cameras[frame]->descriptorInfo());
  }
  layout = vgeu::createPipelineLayout(
      device, {table->layout()},
      {{vk::ShaderStageFlagBits::eCompute, 0, sizeof(InverseConstants)}});
  const auto compute = [&](const char* name) {
    return vgeu::createComputePipeline(
        device, pipelineCache,
        getShadersPath() + "/inverse_rendering/inverse_" + name + ".comp.spv",
        *layout);
  };
  inverse.train = compute("train");
  inverse.bake = compute("bake");
  inverse.expect = compute("expect");
  inverse.spread = compute("spread");
  inverse.adam = compute("adam");
  inverse.photos = compute("photos");
  inverse.measure = compute("measure");
  inverse.view = compute("view");
  if (opts.checkGradients) inverse.loss = compute("loss");
  submit([&](const vk::raii::CommandBuffer& cmd) {
    const InverseConstants values = inverseConstants();
    dispatch(cmd, inverse.photos, *table, layout, values, opts.size / 8,
             opts.size / 8 * static_cast<int>(photoCount));
    dispatch(cmd, inverse.bake, *table, layout, values, groupsFor(kField));
  });
}

void VgeExample::windowResized() {
  if (!showTable) return;  // called by the base before prepare() is done
  const vk::Extent2D extent = swapChainData->swapChainExtent;
  image = vgeu::createDeviceBuffer(
      globalAllocator->getAllocator(),
      sizeof(glm::vec4) * static_cast<vk::DeviceSize>(extent.width) *
          extent.height,
      Usage::eStorageBuffer);
  showTable->write(0, 0, image->descriptorInfo());
  if (table) table->writeAll(8, image->descriptorInfo());
}

// ---------------------------------------------------------------------------
// Training

EdgeConstants VgeExample::edgeConstants(int way) const {
  const float progress =
      static_cast<float>(step) / static_cast<float>(opts.steps);
  return {kEdgeSize, way,
          step + 1,  0.01f * opts.rate * std::pow(0.1f, progress),
          opts.soft, kOutline,
          -1,        0.f,
          kFine};
}

InverseConstants VgeExample::inverseConstants() const {
  const vk::Extent2D extent = swapChainData->swapChainExtent;
  const float progress =
      std::min(static_cast<float>(step) / static_cast<float>(opts.steps), 1.f);
  InverseConstants values{};
  values.count = count;
  values.step = step + 1;
  values.batch = opts.rays / kGroup * kGroup;
  values.seed = opts.seed;
  values.shape = opts.step == 3 ? 1 : 0;
  values.knownLight = opts.knownLight ? 1 : 0;
  values.photoCount = static_cast<int>(photoCameras.size());
  values.trainCount = values.photoCount - kTestPhotos;
  values.size = opts.size;
  values.width = static_cast<int>(extent.width);
  values.height = static_cast<int>(extent.height);
  values.changed = -1;
  values.object = opts.object == "ring" ? 0 : 1;
  // Large steps first, a tenth of them at the end
  values.rate = opts.rate * std::pow(0.1f, progress);
  values.eikonal = opts.eikonal;
  values.smooth = opts.smooth;
  values.maskWeight = opts.mask;
  // The outline gets sharper: first it has to be found at all.
  values.sharpness = 30.f * std::pow(16.f, progress);
  values.materialSmooth = opts.materialSmooth;
  values.noise = opts.noise;
  // The coarse shape first, and at the very start only from the outline: a
  // color says nothing as long as the surface is somewhere else.
  values.levels = static_cast<float>(kCells.size());
  if (!opts.allAtOnce) {
    if (progress < 0.3f) values.levels = 3.f;
    if (progress < 0.1f) values.levels = 2.f;
    values.onlyOutline = progress < 0.05f ? 1 : 0;
  }
  values.flattest = 0.1f;
  return values;
}

template <typename Constants>
void VgeExample::dispatch(const vk::raii::CommandBuffer& cmd,
                          const vk::raii::Pipeline& pipeline,
                          const vgeu::DescriptorTable& sets,
                          const vk::raii::PipelineLayout& pipelineLayout,
                          const Constants& values, int groupsX,
                          int groupsY) const {
  const uint32_t set = &sets == edgeTable.get() ? 0u : currentFrameIndex;
  cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
  cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *pipelineLayout, 0,
                         sets[set], nullptr);
  cmd.pushConstants<Constants>(*pipelineLayout,
                               vk::ShaderStageFlagBits::eCompute, 0, values);
  cmd.dispatch(static_cast<uint32_t>(groupsX), static_cast<uint32_t>(groupsY),
               1);
  vgeu::memoryBarrier(
      cmd, Stage::eComputeShader, Access::eShaderWrite,
      Stage::eComputeShader | Stage::eFragmentShader | Stage::eTransfer,
      Access::eShaderRead | Access::eShaderWrite | Access::eTransferRead);
}

void VgeExample::recordEdges(const vk::raii::CommandBuffer& cmd) {
  const int side = kEdgeSize / 8;
  for (int way = 0; way < kWays; way++) {
    const EdgeConstants values = edgeConstants(way);
    dispatch(cmd, edge.draw, *edgeTable, edgeLayout, values, side, side);
    if (way < 2)
      dispatch(cmd, edge.backward, *edgeTable, edgeLayout, values, side, side);
    else
      dispatch(cmd, edge.outline, *edgeTable, edgeLayout, values,
               groupsFor(kOutline));
    dispatch(cmd, edge.adam, *edgeTable, edgeLayout, values, 1);
  }
}

// From the derivatives of the field to those of the four grids
void VgeExample::recordShape(const vk::raii::CommandBuffer& cmd,
                             const InverseConstants& values) const {
  dispatch(cmd, inverse.expect, *table, layout, values, groupsFor(kField));
  dispatch(cmd, inverse.spread, *table, layout, values, groupsFor(kField));
}

void VgeExample::recordInverse(const vk::raii::CommandBuffer& cmd) {
  const InverseConstants values = inverseConstants();
  dispatch(cmd, inverse.train, *table, layout, values, groupsFor(values.batch));
  if (values.shape == 1) recordShape(cmd, values);
  const int groups = groupsFor(count);
  dispatch(cmd, inverse.adam, *table, layout, values,
           std::min(groups, kMostGroups),
           (groups + kMostGroups - 1) / kMostGroups);
  if (values.shape == 1)
    dispatch(cmd, inverse.bake, *table, layout, values, groupsFor(kField));
}

void VgeExample::updateCamera() {
  if (!table) return;
  const glm::mat4 toWorld = camera.getInverseView();
  const float tangent = std::tan(0.5f * glm::radians(42.f));
  const float aspect =
      static_cast<float>(width) / 3.f / (static_cast<float>(height) / 2.f);
  ViewCamera now{};
  for (int row = 0; row < 3; row++)
    for (int column = 0; column < 4; column++)
      now.rows[static_cast<size_t>(row)][column] = toWorld[column][row];
  now.lens = {tangent * aspect, tangent, 0.f, 0.f};
  std::memcpy(
      static_cast<ViewCamera*>(cameras[currentFrameIndex]->getMappedData()) +
          photoCameras.size(),
      &now, sizeof(now));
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
  if (trained[currentFrameIndex]) trainingMs += timer->last(kTrain);
  if (drawn[currentFrameIndex]) pictureMs = timer->last(kPicture);
  updateCamera();
  recordCommands();

  const vk::PipelineStageFlags waitStage =
      vk::PipelineStageFlagBits::eColorAttachmentOutput;
  queue.submit(vk::SubmitInfo(*presentCompleteSemaphores[currentFrameIndex],
                              waitStage, *drawCmdBuffers[currentFrameIndex],
                              *renderCompleteSemaphores[currentFrameIndex]),
               *waitFences[currentFrameIndex]);
  submitFrame();
}

void VgeExample::recordCommands() {
  const vk::raii::CommandBuffer& cmd = drawCmdBuffers[currentFrameIndex];
  cmd.begin({});
  timer->begin(cmd, currentFrameIndex);
  // The frame before may still learn or draw.
  vgeu::memoryBarrier(cmd, Stage::eFragmentShader | Stage::eComputeShader,
                      Access::eShaderWrite, Stage::eComputeShader,
                      Access::eShaderRead | Access::eShaderWrite);
  const bool learning = !paused && !opts.paused && step < opts.steps;
  for (int i = 0; learning && i < opts.iterations && step < opts.steps; i++) {
    if (opts.step == 1)
      recordEdges(cmd);
    else
      recordInverse(cmd);
    step++;
  }
  trained[currentFrameIndex] = learning;
  opts.lightAngle =
      std::remainder(opts.lightAngle + opts.lightSpeed * frameTimer, 360.f);
  timer->mark(cmd);
  const vk::Extent2D extent = swapChainData->swapChainExtent;
  drawn[currentFrameIndex] =
      opts.step == 1 || !headless || !learning || step == opts.steps ||
      (maxFrames && getSubmittedFrames() + 1 >= *maxFrames);
  if (opts.step == 1) {
    for (int way = 0; way < kWays; way++)
      dispatch(cmd, edge.draw, *edgeTable, edgeLayout, edgeConstants(way),
               kEdgeSize / 8, kEdgeSize / 8);
  } else if (drawn[currentFrameIndex]) {
    InverseConstants values = inverseConstants();
    values.compare = opts.compare ? 1 : 0;
    values.newTurn = glm::radians(opts.lightAngle);
    dispatch(cmd, inverse.view, *table, layout, values,
             static_cast<int>(extent.width + 7) / 8,
             static_cast<int>(extent.height + 7) / 8);
  }
  timer->mark(cmd);

  const std::array<vk::ClearValue, 2> clear{vk::ClearColorValue(),
                                            vk::ClearDepthStencilValue(1.f, 0)};
  cmd.beginRenderPass(
      vk::RenderPassBeginInfo(*renderPass, *frameBuffers[currentImageIndex],
                              vk::Rect2D({0, 0}, extent), clear),
      vk::SubpassContents::eInline);
  vgeu::setFullViewport(cmd, extent);
  cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *showPipeline);
  cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *showLayout, 0,
                         (*showTable)[0], nullptr);
  const ShowConstants show{
      {static_cast<int>(extent.width), static_cast<int>(extent.height)},
      opts.step,
      kEdgeSize,
      opts.exposure};
  cmd.pushConstants<ShowConstants>(*showLayout,
                                   vk::ShaderStageFlagBits::eFragment, 0, show);
  cmd.draw(3, 1, 0, 0);
  drawUI(cmd);
  cmd.endRenderPass();
  cmd.end();
}

// ---------------------------------------------------------------------------
// What was found

std::vector<float> VgeExample::readBack(const vgeu::VgeuBuffer& buffer,
                                        size_t values) const {
  vgeu::VgeuBuffer copy(globalAllocator->getAllocator(), sizeof(float),
                        static_cast<uint32_t>(values), Usage::eTransferDst,
                        VMA_MEMORY_USAGE_AUTO,
                        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                            VMA_ALLOCATION_CREATE_MAPPED_BIT);
  submit([&](const vk::raii::CommandBuffer& cmd) {
    cmd.copyBuffer(buffer.getBuffer(), copy.getBuffer(),
                   vk::BufferCopy(0, 0, values * sizeof(float)));
  });
  copy.invalidate();
  std::vector<float> result(values);
  std::memcpy(result.data(), copy.getMappedData(), values * sizeof(float));
  return result;
}

// Mean squares for each way
std::array<double, 3> VgeExample::edgeErrors() {
  device.waitIdle();
  submit([&](const vk::raii::CommandBuffer& cmd) {
    for (int way = 0; way < kWays; way++) {
      // All of them as what they stand for: a shape with a hard edge
      EdgeConstants values = edgeConstants(way);
      values.fine = 16;
      values.soft = 1e-3f;
      dispatch(cmd, edge.draw, *edgeTable, edgeLayout, values, kEdgeSize / 8,
               kEdgeSize / 8);
    }
  });
  const size_t pixels = kEdgeSize * kEdgeSize;
  const std::vector<float> squares = readBack(*edgeSquares, kWays * pixels);
  std::array<double, 3> sums{};
  for (size_t i = 0; i < squares.size(); i++)
    sums[i / pixels] += squares[i] / static_cast<double>(pixels);
  return sums;
}

VgeExample::Found VgeExample::measure() {
  device.waitIdle();
  submit([&](const vk::raii::CommandBuffer& cmd) {
    dispatch(cmd, inverse.measure, *table, layout, inverseConstants(),
             opts.size / 8, opts.size / 8 * kTestPhotos);
  });
  const size_t pixels =
      static_cast<size_t>(opts.size) * opts.size * kTestPhotos;
  const std::vector<float> all = readBack(*results, kResult * pixels);
  // Light and color can be exchanged: the best factor for each color, and for
  // the light that is reflected under the new light
  glm::dvec3 colorTop{0.0}, colorBottom{1e-12}, lightTop{0.0},
      lightBottom{1e-12};
  double both = 0.0, one = 0.0;
  const auto at = [&](size_t pixel, int vector, int k) {
    return static_cast<double>(
        all[pixel * kResult + static_cast<size_t>(4 * vector + k)]);
  };
  for (size_t i = 0; i < pixels; i++) {
    const bool right = at(i, 0, 3) > 0.5, mine = at(i, 1, 3) > 0.5;
    one += right != mine ? 1.0 : 0.0;
    if (!right || !mine) continue;
    both++;
    for (int k = 0; k < 3; k++) {
      colorTop[k] += at(i, 2, k) * at(i, 3, k);
      colorBottom[k] += at(i, 3, k) * at(i, 3, k);
      lightTop[k] += at(i, 4, k) * at(i, 5, k);
      lightBottom[k] += at(i, 5, k) * at(i, 5, k);
    }
  }
  const glm::dvec3 colorScale = colorTop / colorBottom;
  const glm::dvec3 lightScale = lightTop / lightBottom;
  double photo = 0.0, relit = 0.0, relitScaled = 0.0, color = 0.0,
         colorScaled = 0.0, rough = 0.0, metal = 0.0, distance = 0.0,
         angle = 0.0;
  for (size_t i = 0; i < pixels; i++) {
    const bool right = at(i, 0, 3) > 0.5, mine = at(i, 1, 3) > 0.5;
    for (int k = 0; k < 3; k++) {
      const auto square = [](double d) { return d * d; };
      photo += square(shown(at(i, 0, k)) - shown(at(i, 1, k)));
      relit += square(shown(at(i, 4, k)) - shown(at(i, 5, k)));
      relitScaled +=
          square(shown(at(i, 4, k)) - shown(lightScale[k] * at(i, 5, k)));
      if (!right || !mine) continue;
      color += std::abs(at(i, 2, k) - at(i, 3, k)) / 3.0;
      colorScaled += std::abs(at(i, 2, k) - colorScale[k] * at(i, 3, k)) / 3.0;
    }
    if (!right || !mine) continue;
    rough += std::abs(at(i, 2, 3) - at(i, 3, 3));
    metal += std::abs(at(i, 4, 3) - at(i, 5, 3));
    distance += std::abs(at(i, 6, 1));
    angle += glm::degrees(std::acos(std::clamp(at(i, 6, 0), -1.0, 1.0)));
  }
  // Only where the object is: the background is right for free.
  const double values = 3.0 * (both + one);
  both = std::max(both, 1.0);
  Found f;
  f.psnr = psnrOf(photo, values);
  f.newLight = psnrOf(relit, values);
  f.newLightScaled = psnrOf(relitScaled, values);
  f.colorError = static_cast<float>(color / both);
  f.colorErrorScaled = static_cast<float>(colorScaled / both);
  f.scale = glm::vec3(colorScale);
  f.roughness = static_cast<float>(rough / both);
  f.metalness = static_cast<float>(metal / both);
  f.distance = static_cast<float>(distance / both);
  f.angle = static_cast<float>(angle / both);
  f.outline = static_cast<float>(one / (both + one));
  return f;
}

void VgeExample::printFound(const Found& f) const {
  std::cout << "  pictures from new places: " << f.psnr << " dB\n"
            << "  with a new light: " << f.newLight << " dB, "
            << f.newLightScaled << " dB if its brightness is fitted\n"
            << "  color of the surface: wrong by " << f.colorError << ", by "
            << f.colorErrorScaled << " after a factor of (" << f.scale.x << ", "
            << f.scale.y << ", " << f.scale.z << ")\n"
            << "  roughness: wrong by " << f.roughness << ", metalness by "
            << f.metalness << "\n";
  if (opts.step == 3)
    std::cout << "  surface: " << 100.f * f.distance
              << "% of the radius 1 away, normals " << f.angle
              << " degrees, outline wrong for " << 100.f * f.outline
              << "% of the pixels\n";
  std::cout << std::flush;
}

// ---------------------------------------------------------------------------
// Checks

bool VgeExample::checkEdges() {
  // While much is still wrong: later a pixel changes from too bright to too
  // dark within the small change.
  submit([&](const vk::raii::CommandBuffer& cmd) {
    for (; step < 20; step++) recordEdges(cmd);
  });
  bool good = true;
  for (int way = 0; way < kWays; way++) {
    EdgeConstants values = edgeConstants(way);
    values.samples = 65536;
    values.fine = 64;  // small changes of the area need many rays to be seen
    submit([&](const vk::raii::CommandBuffer& cmd) {
      cmd.fillBuffer(edgeGradients->getBuffer(), 0, VK_WHOLE_SIZE, 0);
      vgeu::memoryBarrier(cmd, Stage::eTransfer, Access::eTransferWrite,
                          Stage::eComputeShader,
                          Access::eShaderRead | Access::eShaderWrite);
      dispatch(cmd, edge.draw, *edgeTable, edgeLayout, values, kEdgeSize / 8,
               kEdgeSize / 8);
      if (way < 2)
        dispatch(cmd, edge.backward, *edgeTable, edgeLayout, values,
                 kEdgeSize / 8, kEdgeSize / 8);
      else
        dispatch(cmd, edge.outline, *edgeTable, edgeLayout, values,
                 groupsFor(values.samples));
    });
    const std::vector<float> derived = readBack(*edgeGradients, kWays * kBlob);
    double difference = 0.0, length = 0.0, own = 0.0;
    for (int k = 0; k < kBlob; k++) {
      std::array<double, 2> loss{};
      const float epsilon = 5e-4f;
      for (size_t side = 0; side < 2; side++) {
        values.changed = way * kBlob + k;
        values.epsilon = side == 0 ? epsilon : -epsilon;
        submit([&](const vk::raii::CommandBuffer& cmd) {
          dispatch(cmd, edge.draw, *edgeTable, edgeLayout, values,
                   kEdgeSize / 8, kEdgeSize / 8);
        });
        const size_t pixels = kEdgeSize * kEdgeSize;
        const std::vector<float> squares =
            readBack(*edgeSquares, kWays * pixels);
        for (size_t i = 0; i < pixels; i++)
          loss[side] += squares[static_cast<size_t>(way) * pixels + i] /
                        static_cast<double>(pixels);
      }
      const double numeric = (loss[0] - loss[1]) / (2.0 * epsilon);
      const double mine = derived[static_cast<size_t>(way * kBlob + k)];
      difference += (numeric - mine) * (numeric - mine);
      length += numeric * numeric;
      own += mine * mine;
    }
    const double relative = std::sqrt(difference / std::max(length, 1e-30));
    // The first way finds nothing: that is what it is there to show.
    const bool passed = way == 0 ? own == 0.0 : relative < 0.05;
    good = good && passed;
    std::cout << (passed ? "  ok      " : "  FAILED  ") << kWayNames[way]
              << ": length " << std::sqrt(own) << ", differs by "
              << 100.0 * relative << "%" << std::endl;
  }
  startEdges();
  return good;
}

// Chooses numbers of a range and compares, as in radiance_fields: every number
// is judged alone with the best of several changes.
bool VgeExample::compareDerivatives(const char* name, int first, int range,
                                    const std::vector<float>& derived) {
  constexpr int kChosen = 40;
  vgeu::Random random(static_cast<uint32_t>(opts.seed) + 7u);
  std::vector<double> sums(static_cast<size_t>(range));
  double sum = 0.0;
  for (int i = 0; i < range; i++) {
    const float value = derived[static_cast<size_t>(first + i)];
    if (std::isfinite(value)) sum += std::abs(value);
    sums[static_cast<size_t>(i)] = sum;
  }
  if (sum == 0.0) {
    std::cout << "  FAILED  " << name << ": all are zero" << std::endl;
    return false;
  }
  InverseConstants values = inverseConstants();
  values.materialSmooth = 0.f;
  values.onlyOutline = 0;
  values.flattest = 1e-3f;
  const auto losses = [&](int changed, float epsilon) {
    values.changed = changed;
    values.epsilon = epsilon;
    submit([&](const vk::raii::CommandBuffer& cmd) {
      if (values.shape == 1)
        dispatch(cmd, inverse.bake, *table, layout, values, groupsFor(kField));
      dispatch(cmd, inverse.loss, *table, layout, values,
               groupsFor(values.batch));
    });
    return readBack(*results, 4 * static_cast<size_t>(values.batch));
  };
  int right = 0;
  std::vector<double> differences;
  for (int k = 0; k < kChosen; k++) {
    const auto i =
        static_cast<int>(std::upper_bound(sums.begin(), sums.end(),
                                          0.999 * random.uniform() * sum) -
                         sums.begin());
    const double mine = derived[static_cast<size_t>(first + i)];
    double best = 1e30;
    // The small ones are for rays that only touch the surface: a larger
    // change lets them miss it.
    for (const float epsilon : {1e-2f, 1e-3f, 1e-4f, 1e-5f}) {
      const std::vector<float> high = losses(first + i, epsilon);
      const std::vector<float> low = losses(first + i, -epsilon);
      double numeric = 0.0;
      for (size_t r = 0; r < high.size(); r += 4)
        // A ray that hits in one case only, or another part of the surface,
        // jumps from one loss to another.
        if (high[r + 1] == low[r + 1] &&
            std::abs(high[r + 2] - low[r + 2]) < 0.02f)
          numeric += static_cast<double>(high[r]) - low[r];
      numeric /= 2.0 * epsilon * values.batch;
      best = std::min(
          best, std::abs(numeric - mine) / std::max(std::abs(numeric), 1e-30));
    }
    differences.push_back(best);
    if (best < 0.05) right++;
  }
  std::sort(differences.begin(), differences.end());
  const bool passed = right >= kChosen * 9 / 10;
  std::cout << (passed ? "  ok      " : "  FAILED  ") << name << ": " << right
            << " of " << kChosen << " within 5%, half of them within "
            << 100.0 * differences[kChosen / 2] << "%" << std::endl;
  return passed;
}

bool VgeExample::checkInverse() {
  // In the middle of a training
  for (int i = 0; i < 20; i++)
    submit([&](const vk::raii::CommandBuffer& cmd) {
      for (int k = 0; k < 10; k++, step++) recordInverse(cmd);
    });
  InverseConstants values = inverseConstants();
  values.levels = static_cast<float>(kCells.size());
  values.onlyOutline = 0;
  // Left out is what the training does not differentiate on purpose: the
  // material learns to be smooth but does not move the shape, and the
  // derivative of rays that only touch the surface is limited.
  values.materialSmooth = 0.f;
  values.flattest = 1e-3f;
  submit([&](const vk::raii::CommandBuffer& cmd) {
    dispatch(cmd, inverse.train, *table, layout, values,
             groupsFor(values.batch));
    if (values.shape == 1)
      dispatch(cmd, inverse.spread, *table, layout, values, groupsFor(kField));
  });
  const std::vector<float> derived =
      readBack(*gradients, static_cast<size_t>(count));
  bool good = true;
  if (!opts.knownLight)
    good = compareDerivatives("light", 0, kMaterialAt, derived) && good;
  good = compareDerivatives("material", kMaterialAt, kShapeAt - kMaterialAt,
                            derived) &&
         good;
  if (opts.step == 3)
    good = compareDerivatives("shape", kShapeAt, count - kShapeAt, derived) &&
           good;
  return good;
}

// ---------------------------------------------------------------------------
// Output

void VgeExample::renderLoopEnding() {
  if (!maxFrames || opts.checkGradients) return;
  std::cout << "step " << step << ", " << trainingMs / 1000.0
            << " s of training on the GPU, picture " << pictureMs << " ms"
            << std::endl;
  if (opts.step == 1) {
    const std::array<double, 3> errors = edgeErrors();
    for (size_t way = 0; way < errors.size(); way++)
      std::cout << "  " << kWayNames[way] << ": " << 100.0 * errors[way]
                << "% of the picture is wrong" << std::endl;
    return;
  }
  printFound(measure());
}

void VgeExample::onUpdateUIOverlay() {
  const ImGuiIO& io = ImGui::GetIO();
  const ImVec2 cell(io.DisplaySize.x / 3.f, io.DisplaySize.y / 2.f);
  // At the bottom of each picture: the panel hides the top of the first one.
  const auto label = [&](int place, const char* text) {
    const ImVec2 at(cell.x * static_cast<float>(place % 3) + 10.f,
                    cell.y * static_cast<float>(place / 3 + 1) -
                        ImGui::GetTextLineHeight() - 8.f);
    ImDrawList* list = ImGui::GetBackgroundDrawList();
    list->AddText(ImVec2(at.x + 1.f, at.y + 1.f), IM_COL32(0, 0, 0, 255), text);
    list->AddText(at, IM_COL32(255, 255, 255, 255), text);
  };
  if (opts.step == 1) {
    label(0, "target");
    for (int way = 0; way < kWays; way++) label(way + 1, kWayNames[way]);
  } else if (!opts.compare) {
    label(0, "given: photos");
    label(1, "found: seen from a new place");
    label(2, "use: under another light");
    label(3, "found: color of the surface");
    label(4, opts.step == 3 ? "found: shape" : "found: roughness, metalness");
    label(5, "found: light, all directions");
  } else {
    label(0, "right");
    label(1, "found");
    label(2, "color: right | found");
    label(3, opts.step == 3 ? "normal: right | found"
                            : "roughness, metalness: right | found");
    label(4, "light: right above, found below");
    label(5, "new light: right | found");
  }
  ImGui::Text("training step %d of %d, %.1f s", step, opts.steps,
              trainingMs / 1000.0);
  ImGui::Checkbox("pause", &opts.paused);
  ImGui::SliderInt("steps a frame", &opts.iterations, 1, 50);
  ImGui::SliderFloat("exposure", &opts.exposure, 0.1f, 4.f, "%.2f",
                     ImGuiSliderFlags_Logarithmic);
  if (opts.step == 1) {
    ImGui::SliderFloat("width of the soft edge", &opts.soft, 0.1f, 10.f);
    return;
  }
  ImGui::Checkbox("next to the right answer", &opts.compare);
  ImGui::SliderFloat("turn the new light", &opts.lightAngle, -180.f, 180.f,
                     "%.0f degrees");
  ImGui::SliderFloat("by itself", &opts.lightSpeed, 0.f, 120.f,
                     "%.0f degrees/s");
  if (ImGui::Button("measure")) found = measure();
  if (found.psnr > 0.f) {
    ImGui::Text("new places %.1f dB, new light %.1f dB", found.psnr,
                found.newLightScaled);
    ImGui::Text("color %.3f, roughness %.3f, metalness %.3f",
                found.colorErrorScaled, found.roughness, found.metalness);
    if (opts.step == 3)
      ImGui::Text("surface %.2f%% away, normals %.1f degrees",
                  100.f * found.distance, found.angle);
  }
}

}  // namespace vge

VULKAN_EXAMPLE_MAIN()
