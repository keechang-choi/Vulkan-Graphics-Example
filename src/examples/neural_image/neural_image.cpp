#include "neural_image.hpp"

#include "vgeu_utils.hpp"

// libs
#include <stb_image.h>

#include <glm/gtc/constants.hpp>

// std
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

namespace vge {

namespace {

constexpr std::array<const char*, kMethods> kNames{
    "1 MLP", "2 MLP with waves", "3 grid and MLP", "4 Gaussians"};

// As in train.slang
constexpr int kWidth = 64, kEncodedWidth = 58, kBands = 8, kGridWidth = 32;
constexpr int kFine = 40, kCoarse = 16, kChannels = 4;
constexpr int kGaussian = 8;
constexpr int kSmall = 8, kSmallCount = kSmall * (kSmall + 1);

constexpr int kGroup = 64;
constexpr int kCheckBatch = 32;

float psnrOf(double squares, int size) {
  const double mean = squares / (3.0 * size * size);
  return static_cast<float>(-10.0 * std::log10(std::max(mean, 1e-10)));
}

// The same numbers with every compiler, unlike std::uniform_real_distribution
class Random {
public:
  explicit Random(int seed) : generator(static_cast<uint32_t>(seed)) {}
  float operator()(float low, float high) {
    return low + (high - low) * static_cast<float>(generator() * 0x1p-32);
  }

private:
  std::mt19937 generator;
};

}  // namespace

VgeExample::VgeExample() : VgeBase() {
  title = "Neural Image";
  shaderLanguage = "slang";  // for its automatic differentiation
  width = 1560;
  height = 1040;
}
VgeExample::~VgeExample() {}

void VgeExample::setupCommandLineParser(CLI::App& app) {
  VgeBase::setupCommandLineParser(app);
  app.add_option("--step", opts.step,
                 "0: all methods, 1 to 4: one, see docs/17_neural_image.md")
      ->check(CLI::Range(0, static_cast<int>(kMethods)));
  app.add_option("--image", opts.image, "Another picture to learn");
  app.add_option("--size", opts.size, "Of the picture, in pixels")
      ->check(CLI::IsMember({64, 128, 256, 512, 1024}))
      ->capture_default_str();
  app.add_option("--steps", opts.steps, "Where the training ends")
      ->check(CLI::Range(1, 1000000))
      ->capture_default_str();
  app.add_option("--iterations", opts.iterations, "Steps for every frame")
      ->check(CLI::Range(1, 100))
      ->capture_default_str();
  app.add_option("--batch", opts.batch, "Pixels for every step")
      ->check(CLI::Range(64, 65536))
      ->capture_default_str();
  app.add_option("--rate", opts.rate, "Learning rate")->capture_default_str();
  app.add_option("--bands", opts.bands, "Method 2: how many waves are used")
      ->check(CLI::Range(0, kBands));
  app.add_option("--gaussians", opts.gaussians,
                 "Method 4: how many. 1116 are as large as the networks")
      ->check(CLI::Range(16, 20000));
  app.add_option("--shrink", opts.shrink,
                 "Method 4: draws them this many times smaller");
  app.add_flag("--show-error", opts.showError, "Difference to the target x4");
  app.add_option("--zoom", opts.zoom)->check(CLI::Range(1.f, 64.f));
  app.add_option("--middle", opts.middle, "Of what is seen, 0 to 1 for x and y")
      ->expected(2);
  app.add_option("--seed", opts.seed, "Of the numbers at the start");
  app.add_flag("--paused", opts.paused, "Without training");
  app.add_flag("--check-gradients", opts.checkGradients,
               "Compares the derivatives with those from small changes");
  app.add_option("--log", opts.log, "Writes the quality after every frame");
}

void VgeExample::setOptions(const std::optional<Options>& options) {
  if (options) opts = *options;
  // Until the training ends
  if (headless && !maxFrames && !opts.paused)
    maxFrames = static_cast<uint32_t>(opts.steps / opts.iterations + 3);
}

void VgeExample::initVulkan() {
  if (shaderLanguage != "slang")
    throw std::runtime_error("The shaders of this example are only in Slang.");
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
                                           MAX_CONCURRENT_FRAMES, 2 * kMethods);
  if (!opts.log.empty()) {
    logFile.open(opts.log);
    logFile << "step,mlp,encoded,grid,gaussians\n";
  }
  loadTarget();
  createModels();
  upload();
  createPipelines();
  if (opts.checkGradients) {
    checkGradients();
    maxFrames = 1;
  }
  prepared = true;
}

// ---------------------------------------------------------------------------
// Resources

void VgeExample::loadTarget() {
  const std::string path =
      opts.image.empty() ? getAssetsPath() + "/textures/neural_image_target.png"
                         : opts.image;
  int w = 0, h = 0, channels = 0;
  stbi_uc* pixels = stbi_load(path.c_str(), &w, &h, &channels, STBI_rgb);
  if (!pixels) throw std::runtime_error("Cannot read the picture " + path);
  // The square in the middle, every pixel the average of what it covers
  const int side = std::min(w, h);
  const int left = (w - side) / 2, top = (h - side) / 2;
  target.resize(static_cast<size_t>(opts.size) * opts.size);
  for (int y = 0; y < opts.size; y++) {
    for (int x = 0; x < opts.size; x++) {
      const int x0 = x * side / opts.size, y0 = y * side / opts.size;
      const int x1 = std::max(x0 + 1, (x + 1) * side / opts.size);
      const int y1 = std::max(y0 + 1, (y + 1) * side / opts.size);
      glm::vec3 sum{0.f};
      for (int v = y0; v < y1; v++)
        for (int u = x0; u < x1; u++) {
          const stbi_uc* c = pixels + 3 * ((top + v) * w + left + u);
          sum += glm::vec3(c[0], c[1], c[2]);
        }
      target[y * opts.size + x] = glm::vec4(
          sum / (255.f * static_cast<float>((x1 - x0) * (y1 - y0))), 1.f);
    }
  }
  stbi_image_free(pixels);
  targetBuffer = vgeu::createDeviceBuffer(
      device, globalAllocator->getAllocator(), queue, commandPool,
      target.data(), target.size() * sizeof(glm::vec4),
      vk::BufferUsageFlagBits::eStorageBuffer);
}

void VgeExample::createModels() {
  using Type = vk::DescriptorType;
  using Stage = vk::ShaderStageFlagBits;
  for (Model& model : models) {
    model.table = std::make_unique<vgeu::DescriptorTable>(
        device,
        std::vector<vgeu::Binding>(8, {Type::eStorageBuffer, Stage::eCompute}),
        MAX_CONCURRENT_FRAMES);
    model.errors.resize(MAX_CONCURRENT_FRAMES);
    for (Buffer& buffer : model.errors)  // a float for each 8 x 8 pixels
      buffer = std::make_unique<vgeu::VgeuBuffer>(
          globalAllocator->getAllocator(), sizeof(float),
          static_cast<uint32_t>(opts.size * opts.size / 64),
          vk::BufferUsageFlagBits::eStorageBuffer, VMA_MEMORY_USAGE_AUTO,
          VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
              VMA_ALLOCATION_CREATE_MAPPED_BIT);
  }
  viewTable = std::make_unique<vgeu::DescriptorTable>(
      device,
      std::vector<vgeu::Binding>(kMethods + 1,
                                 {Type::eStorageBuffer, Stage::eFragment}),
      1);
}

void VgeExample::initialize(Method method) {
  Model& model = models[method];
  Random random(opts.seed);
  model.start.clear();
  model.rates.clear();
  const auto add = [&](float value, float rate) {
    model.start.push_back(value);
    model.rates.push_back(rate);
  };
  // He et al. 2015: what goes through a layer with ReLU keeps its size.
  const auto addLayer = [&](int inputs, int outputs) {
    const float w = std::sqrt(6.f / static_cast<float>(inputs));
    const float b = 1.f / std::sqrt(static_cast<float>(inputs));
    for (int row = 0; row < outputs; row++) {
      for (int i = 0; i < inputs; i++) add(random(-w, w), 1.f);
      add(random(-b, b), 1.f);
    }
  };
  switch (method) {
    case kMlp:
      addLayer(2, kWidth);
      addLayer(kWidth, kWidth);
      addLayer(kWidth, kWidth);
      addLayer(kWidth, 3);
      break;
    case kEncoded:
      addLayer(4 * kBands, kEncodedWidth);
      addLayer(kEncodedWidth, kEncodedWidth);
      addLayer(kEncodedWidth, kEncodedWidth);
      addLayer(kEncodedWidth, 3);
      break;
    case kGrid:
      // Each is only used by a few pixels, so they take larger steps.
      for (int i = 0; i < (kFine * kFine + kCoarse * kCoarse) * kChannels; i++)
        add(random(-0.1f, 0.1f), 5.f);
      addLayer(2 * kChannels, kGridWidth);
      addLayer(kGridWidth, kGridWidth);
      addLayer(kGridWidth, 3);
      break;
    default: {
      // Evenly over the picture, with its colors
      const auto count = static_cast<float>(opts.gaussians);
      const float distance = 2.f / std::sqrt(count);
      const float radius = 0.5f * distance;
      const float overlap =
          count / 4.f * 2.f * glm::pi<float>() * radius * radius;
      const int rows = static_cast<int>(std::ceil(std::sqrt(count)));
      for (int i = 0; i < opts.gaussians; i++) {
        const glm::vec2 at =
            glm::vec2(static_cast<float>(i % rows) + random(0.f, 1.f),
                      static_cast<float>(i / rows) + random(0.f, 1.f)) /
            static_cast<float>(rows);
        const glm::ivec2 pixel =
            glm::min(glm::ivec2(at * static_cast<float>(opts.size)),
                     glm::ivec2(opts.size - 1));
        const glm::vec4 color = target[pixel.y * opts.size + pixel.x];
        add(2.f * at.x - 1.f, 1.f);
        add(2.f * at.y - 1.f, 1.f);
        add(std::log(radius), 5.f);
        add(std::log(radius), 5.f);
        add(random(0.f, glm::pi<float>()), 5.f);
        for (int c = 0; c < 3; c++) add(color[c] / overlap, 2.5f);
      }
    }
  }
  model.count = static_cast<int>(model.start.size());
}

void VgeExample::upload() {
  device.waitIdle();
  const VmaAllocator allocator = globalAllocator->getAllocator();
  const auto usage = vk::BufferUsageFlagBits::eStorageBuffer |
                     vk::BufferUsageFlagBits::eTransferSrc;
  const auto create = [&](const std::vector<float>& data) {
    return vgeu::createDeviceBuffer(device, allocator, queue, commandPool,
                                    data.data(), data.size() * sizeof(float),
                                    usage);
  };
  viewTable->write(0, 0, targetBuffer->descriptorInfo());
  for (int i = 0; i < kMethods; i++) {
    Model& model = models[i];
    initialize(static_cast<Method>(i));
    const auto count = static_cast<size_t>(model.count);
    model.parameters = create(model.start);
    model.rateBuffer = create(model.rates);
    model.gradients = create(std::vector<float>(count));
    model.moments = create(std::vector<float>(2 * count));
    model.numeric = create(std::vector<float>(count));
    if (!model.result)
      model.result = create(std::vector<float>(
          4 * static_cast<size_t>(opts.size) * static_cast<size_t>(opts.size)));
    const std::array<vgeu::VgeuBuffer*, 6> buffers{
        targetBuffer.get(),  model.parameters.get(), model.gradients.get(),
        model.moments.get(), model.rateBuffer.get(), model.result.get()};
    for (uint32_t k = 0; k < buffers.size(); k++)
      model.table->writeAll(k, buffers[k]->descriptorInfo());
    for (uint32_t frame = 0; frame < MAX_CONCURRENT_FRAMES; frame++)
      model.table->write(frame, 6, model.errors[frame]->descriptorInfo());
    model.table->writeAll(7, model.numeric->descriptorInfo());
    viewTable->write(0, static_cast<uint32_t>(i + 1),
                     model.result->descriptorInfo());
    model.history.clear();
  }
  stepOfFrame.assign(MAX_CONCURRENT_FRAMES, -1);
  step = 0;
}

void VgeExample::createPipelines() {
  const std::string path = getShadersPath() + "/neural_image/";
  using Stage = vk::ShaderStageFlagBits;
  trainLayout = vgeu::createPipelineLayout(
      device, {models[0].table->layout()},
      {{Stage::eCompute, 0, sizeof(TrainConstants)}});
  const auto compute = [&](const std::string& name) {
    return vgeu::createComputePipeline(device, pipelineCache,
                                       path + name + ".comp.spv", *trainLayout);
  };
  adam = compute("adam");
  for (int i = 0; i < kMethods; i++) {
    const std::string number = std::to_string(i + 1);
    models[i].train = compute("train" + number);
    models[i].evaluate = compute("evaluate" + number);
    if (opts.checkGradients) models[i].check = compute("check" + number);
  }
  viewLayout = vgeu::createPipelineLayout(
      device, {viewTable->layout()},
      {{Stage::eFragment, 0, sizeof(ViewConstants)}});
  vgeu::GraphicsPipelineInfo info;
  info.vertexShader = path + "view.vert.spv";
  info.fragmentShader = path + "view.frag.spv";
  info.layout = *viewLayout;
  info.renderPass = *renderPass;
  info.depthTest = info.depthWrite = false;
  viewPipeline = vgeu::createGraphicsPipeline(device, pipelineCache, info);
}

// ---------------------------------------------------------------------------
// Training

TrainConstants VgeExample::constants(const Model& model) const {
  // Large steps first, a tenth of them at the end
  const float progress =
      static_cast<float>(step) / static_cast<float>(opts.steps);
  return {opts.size,
          model.count,
          step + 1,
          opts.batch / kGroup * kGroup,
          opts.rate * std::pow(0.1f, progress),
          opts.bands,
          1.f,
          0.f};
}

void VgeExample::barrier(const vk::raii::CommandBuffer& cmd) {
  using Stage = vk::PipelineStageFlagBits;
  using Access = vk::AccessFlagBits;
  vgeu::memoryBarrier(cmd, Stage::eComputeShader, Access::eShaderWrite,
                      Stage::eComputeShader | Stage::eFragmentShader,
                      Access::eShaderRead | Access::eShaderWrite);
}

void VgeExample::bind(const vk::raii::CommandBuffer& cmd, const Model& model,
                      const vk::raii::Pipeline& pipeline,
                      const TrainConstants& values) {
  cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
  cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *trainLayout, 0,
                         (*model.table)[currentFrameIndex], nullptr);
  cmd.pushConstants<TrainConstants>(
      *trainLayout, vk::ShaderStageFlagBits::eCompute, 0, values);
}

void VgeExample::recordStep(const vk::raii::CommandBuffer& cmd,
                            const Model& model, const TrainConstants& values) {
  bind(cmd, model, model.train, values);
  cmd.dispatch(static_cast<uint32_t>(values.batch / kGroup), 1, 1);
  barrier(cmd);
  bind(cmd, model, adam, values);
  cmd.dispatch(static_cast<uint32_t>((model.count + kGroup - 1) / kGroup), 1,
               1);
  barrier(cmd);
}

void VgeExample::readErrors() {
  const int done = stepOfFrame[currentFrameIndex];
  stepOfFrame[currentFrameIndex] = -1;
  if (done < 0) return;
  for (int i = 0; i < kMethods; i++) {
    if (!active(i)) continue;
    const auto& buffer = models[i].errors[currentFrameIndex];
    buffer->invalidate();
    const auto* values = static_cast<const float*>(buffer->getMappedData());
    double sum = 0.0;
    for (uint32_t k = 0; k < buffer->getInstanceCount(); k++) sum += values[k];
    models[i].psnr = psnrOf(sum, opts.size);
    models[i].history.push_back(models[i].psnr);
  }
  if (logFile) {
    logFile << done;
    for (const Model& model : models) logFile << ',' << model.psnr;
    logFile << '\n';
  }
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
  readErrors();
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
  // The frame before may still draw its pictures.
  using Stage = vk::PipelineStageFlagBits;
  using Access = vk::AccessFlagBits;
  vgeu::memoryBarrier(cmd, Stage::eFragmentShader | Stage::eComputeShader,
                      Access::eShaderWrite, Stage::eComputeShader,
                      Access::eShaderRead | Access::eShaderWrite);
  const int before = step;
  const int steps =
      paused || opts.paused ? 0 : std::min(opts.iterations, opts.steps - step);
  for (int i = 0; i < kMethods; i++) {
    const Model& model = models[i];
    step = before;
    for (int k = 0; active(i) && k < steps; k++, step++)
      recordStep(cmd, model, constants(model));
    timer->mark(cmd);
    if (active(i)) {
      TrainConstants values = constants(model);
      values.shrink = opts.shrink;
      bind(cmd, model, model.evaluate, values);
      const auto groups = static_cast<uint32_t>(opts.size / 8);
      cmd.dispatch(groups, groups, 1);
      barrier(cmd);
    }
    timer->mark(cmd);
  }
  step = before + steps;
  if (steps > 0 && opts.shrink == 1.f) stepOfFrame[currentFrameIndex] = step;
  vgeu::memoryBarrier(cmd, Stage::eComputeShader, Access::eShaderWrite,
                      Stage::eHost, Access::eHostRead);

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
      {static_cast<float>(extent.width), static_cast<float>(extent.height)},
      {opts.middle[0], opts.middle[1]},
      opts.zoom,
      opts.size,
      opts.step,
      static_cast<int>(opts.showError)};
  cmd.pushConstants<ViewConstants>(*viewLayout,
                                   vk::ShaderStageFlagBits::eFragment, 0, view);
  cmd.draw(3, 1, 0, 0);
  drawUI(cmd);
  cmd.endRenderPass();
  cmd.end();
}

// ---------------------------------------------------------------------------
// Check of the derivatives

std::vector<float> VgeExample::readBack(const vgeu::VgeuBuffer& buffer,
                                        size_t count) {
  vgeu::VgeuBuffer copy(globalAllocator->getAllocator(), sizeof(float),
                        static_cast<uint32_t>(count),
                        vk::BufferUsageFlagBits::eTransferDst,
                        VMA_MEMORY_USAGE_AUTO,
                        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                            VMA_ALLOCATION_CREATE_MAPPED_BIT);
  vgeu::oneTimeSubmit(
      device, commandPool, queue, [&](const vk::raii::CommandBuffer& cmd) {
        cmd.copyBuffer(buffer.getBuffer(), copy.getBuffer(),
                       vk::BufferCopy(0, 0, count * sizeof(float)));
      });
  copy.invalidate();
  std::vector<float> values(count);
  std::memcpy(values.data(), copy.getMappedData(), count * sizeof(float));
  return values;
}

void VgeExample::checkGradients() {
  bool good = true;
  // How far a is from b, as a part of the length of b
  const auto compare = [&](const std::string& what, const float* a,
                           const float* b, size_t count, double limit) {
    double difference = 0.0, length = 0.0;
    for (size_t i = 0; i < count; i++) {
      difference += (static_cast<double>(a[i]) - b[i]) *
                    (static_cast<double>(a[i]) - b[i]);
      length += static_cast<double>(b[i]) * b[i];
    }
    const double relative = std::sqrt(difference / std::max(length, 1e-30));
    // Not "<" alone: also fails for NaN and for derivatives that are all zero
    const bool passed = length > 0.0 && relative < limit;
    good = good && (passed || limit == 0.0);
    std::cout << (limit == 0.0 ? "          "
                  : passed     ? "  ok      "
                               : "  FAILED  ")
              << what << ": differs by " << 100.0 * relative << "%"
              << std::endl;
  };
  std::cout << "Derivatives against small changes:" << std::endl;
  for (int i = 0; i < kMethods; i++) {
    const Model& model = models[i];
    step = 0;
    // In the middle of a training, not only for the numbers of the start
    vgeu::oneTimeSubmit(device, commandPool, queue,
                        [&](const vk::raii::CommandBuffer& cmd) {
                          for (; step < 200; step++)
                            recordStep(cmd, model, constants(model));
                        });
    TrainConstants values = constants(model);
    values.batch = kGroup;
    const auto count = static_cast<size_t>(model.count);
    vgeu::oneTimeSubmit(device, commandPool, queue,
                        [&](const vk::raii::CommandBuffer& cmd) {
                          bind(cmd, model, model.train, values);
                          cmd.dispatch(1, 1, 1);
                        });
    const std::vector<float> generated = readBack(*model.gradients, count);
    // The small change crosses points where ReLU bends, which spoils the
    // comparison. The smaller it is, the fewer they are, so a difference that
    // gets smaller too is not one of the derivatives. Only the last one counts.
    constexpr float kLast = 2.5e-4f;
    for (const float epsilon : {4e-3f, 1e-3f, kLast}) {
      values.epsilon = epsilon;
      vgeu::oneTimeSubmit(
          device, commandPool, queue, [&](const vk::raii::CommandBuffer& cmd) {
            bind(cmd, model, model.check, values);
            cmd.dispatch(
                static_cast<uint32_t>((model.count + kGroup - 1) / kGroup), 1,
                1);
          });
      const std::vector<float> numeric = readBack(*model.numeric, count);
      compare(kNames[i] + std::string(", change ") + std::to_string(epsilon),
              generated.data(), numeric.data(), count,
              epsilon == kLast ? 0.02 : 0.0);
    }
  }

  std::cout << "Derivative of a layer by hand against the generated one:"
            << std::endl;
  const Model& model = models[kMlp];
  const vk::raii::Pipeline checkLayer = vgeu::createComputePipeline(
      device, pipelineCache,
      getShadersPath() + "/neural_image/check_layer.comp.spv", *trainLayout);
  vgeu::oneTimeSubmit(device, commandPool, queue,
                      [&](const vk::raii::CommandBuffer& cmd) {
                        bind(cmd, model, checkLayer, constants(model));
                        cmd.dispatch(1, 1, 1);
                      });
  const std::vector<float> weights =
      readBack(*model.gradients, 2 * kSmallCount);
  const std::vector<float> inputs = readBack(*model.numeric, 2 * kSmall);
  compare("weights", weights.data(), weights.data() + kSmallCount, kSmallCount,
          1e-5);
  compare("inputs", inputs.data(), inputs.data() + kSmall, kSmall, 1e-5);
  if (!good) throw std::runtime_error("The derivatives are wrong.");
  upload();
}

// ---------------------------------------------------------------------------
// Output

void VgeExample::renderLoopEnding() {
  if (!maxFrames || opts.checkGradients) return;
  for (int i = 0; i < kMethods; i++) {
    if (!active(i)) continue;
    std::cout << kNames[i] << ": " << models[i].count * sizeof(float) / 1024.0
              << " KB, step " << step << ", PSNR " << models[i].psnr << " dB, "
              << timer->undisturbed(2 * i) / static_cast<float>(opts.iterations)
              << " ms for a step, " << timer->undisturbed(2 * i + 1)
              << " ms for the picture" << std::endl;
  }
}

void VgeExample::onUpdateUIOverlay() {
  const ImGuiIO& io = ImGui::GetIO();
  const ImVec2 cell(io.DisplaySize.x / (opts.step == 0 ? 3.f : 2.f),
                    io.DisplaySize.y / (opts.step == 0 ? 2.f : 1.f));
  const auto label = [&](int place, const std::string& text) {
    const int columns = opts.step == 0 ? 3 : 2;
    const ImVec2 at(cell.x * static_cast<float>(place % columns) + 10.f,
                    cell.y * static_cast<float>(place / columns) + 8.f);
    ImDrawList* list = ImGui::GetBackgroundDrawList();
    list->AddText(ImVec2(at.x + 1.f, at.y + 1.f), IM_COL32(0, 0, 0, 255),
                  text.c_str());
    list->AddText(at, IM_COL32(255, 255, 255, 255), text.c_str());
  };
  label(0, "target");
  for (int i = 0, place = 1; i < kMethods; i++) {
    if (!active(i)) continue;
    char text[64];
    std::snprintf(text, sizeof(text), "%s  %.2f dB", kNames[i], models[i].psnr);
    label(place++, text);
  }

  if (!uiPlaced) {  // on the empty place
    ImGui::SetWindowPos(ImVec2(io.DisplaySize.x * 2.f / 3.f + 10.f,
                               io.DisplaySize.y / 2.f + 10.f));
    ImGui::SetWindowSize(
        ImVec2(io.DisplaySize.x / 3.f - 20.f, io.DisplaySize.y / 2.f - 20.f));
    uiPlaced = true;
  }
  ImGui::Combo("step", &opts.step,
               "0 all\0"
               "1 MLP\0"
               "2 MLP with waves\0"
               "3 grid and MLP\0"
               "4 Gaussians\0");
  ImGui::Text("training step %d of %d", step, opts.steps);
  for (int i = 0; i < kMethods; i++) {
    if (!active(i)) continue;
    const Model& model = models[i];
    ImGui::Text("%s: %.1f KB, %.3f ms a step", kNames[i],
                static_cast<float>(model.count) * 4.f / 1024.f,
                timer->undisturbed(2 * static_cast<uint32_t>(i)) /
                    static_cast<float>(opts.iterations));
    if (!model.history.empty()) {
      ImGui::PushID(i);
      ImGui::PlotLines("dB", model.history.data(),
                       static_cast<int>(model.history.size()), 0, nullptr, 15.f,
                       35.f, ImVec2(0.f, 32.f));
      ImGui::PopID();
    }
  }
  ImGui::Checkbox("stop the training", &opts.paused);
  ImGui::SameLine();
  if (ImGui::Button("start again")) upload();
  ImGui::SliderInt("steps for a frame", &opts.iterations, 1, 32);
  ImGui::SliderFloat("learning rate", &opts.rate, 1e-4f, 3e-2f, "%.4f",
                     ImGuiSliderFlags_Logarithmic);
  if (active(kEncoded)) ImGui::SliderInt("waves", &opts.bands, 0, kBands);
  if (active(kGaussians))
    ImGui::SliderFloat("shrink Gaussians", &opts.shrink, 1.f, 8.f);
  ImGui::Checkbox("difference to the target x4", &opts.showError);
  ImGui::SliderFloat("zoom (drag the picture)", &opts.zoom, 1.f, 32.f, "%.1f",
                     ImGuiSliderFlags_Logarithmic);
  if (!io.WantCaptureMouse && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
    const float side = std::min(cell.x, cell.y) * opts.zoom;
    opts.middle[0] =
        std::clamp(opts.middle[0] - io.MouseDelta.x / side, 0.f, 1.f);
    opts.middle[1] =
        std::clamp(opts.middle[1] - io.MouseDelta.y / side, 0.f, 1.f);
  }
}

}  // namespace vge

VULKAN_EXAMPLE_MAIN()
