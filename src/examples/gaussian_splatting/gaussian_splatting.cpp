#include "gaussian_splatting.hpp"

#include "vgeu_random.hpp"
#include "vgeu_utils.hpp"

// libs
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/packing.hpp>

// std
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace vge {

namespace {

constexpr std::array<const char*, static_cast<int>(Method::kCount)> kNames{
    "1 centers",       "2 solid ellipses", "3 not sorted",
    "4 sorted by CPU", "5 sorted by GPU",  "6 stochastic"};

constexpr vk::Format kColorFormat = vk::Format::eR16G16B16A16Sfloat;
constexpr vk::Format kDepthFormat = vk::Format::eD32Sfloat;
constexpr float kNear = 0.05f, kFar = 1000.f;

// Sets of drawTable for every frame and slot
enum Order : uint32_t { kFile, kCpu, kGpu, kOrders };
// Sets of imageTable
enum : uint32_t { kPicture, kAverage, kImages };
// As in splat.frag
enum Mode : int { kSoft, kSolidMode, kStochasticMode };

const vk::ClearValue kNothing{vk::ClearColorValue()};
const vk::ClearValue kFarAway{vk::ClearDepthStencilValue(1.f, 0)};

// As in splat.glsl
struct GpuGaussian {
  glm::vec4 position, scale, rotation;
};
constexpr vk::DeviceSize kSplatSize = 3 * sizeof(glm::vec4);
constexpr uint32_t kHarmonicsWords = 24;

}  // namespace

VgeExample::VgeExample() : VgeBase() { title = "Gaussian Splatting"; }
VgeExample::~VgeExample() {}

void VgeExample::setupCommandLineParser(CLI::App& app) {
  VgeBase::setupCommandLineParser(app);
  app.add_option("--step", opts.step,
                 "Method, see docs/18_gaussian_splatting.md")
      ->check(CLI::Range(1, static_cast<int>(Method::kCount)))
      ->capture_default_str();
  app.add_option("--compare", opts.second,
                 "Method to compare with, usually 4, which is exact")
      ->check(CLI::Range(1, static_cast<int>(Method::kCount)));
  app.add_option("--show", opts.picture.show,
                 "0: this method, 1: the other one, 2: half and half, 3: "
                 "difference x4")
      ->check(CLI::Range(0, 3));
  app.add_option("--split", opts.picture.split, "Where the halves meet, 0 to 1")
      ->check(CLI::Range(0.f, 1.f));
  app.add_option("--lens", opts.lensAt,
                 "Magnifying glass at this place, 0 to 1 for x and y")
      ->expected(2);
  app.add_option("--zoom", opts.picture.zoom, "Of the magnifying glass")
      ->check(CLI::Range(2, 24));
  app.add_option("--scene", opts.scene, "Made from our models")
      ->check(CLI::IsMember({"models", "ball"}));
  app.add_option("--file", opts.file, "Trained Gaussians, a .ply file of 3DGS");
  app.add_option("--save", opts.save, "Writes the scene to such a file");
  app.add_option("--count", opts.count, "Of the Gaussians of --scene, about")
      ->check(CLI::Range(1000, 8000000));
  app.add_option("--camera", opts.camera, "Position and target, 6 numbers")
      ->expected(6);
  app.add_option("--fov", opts.fov, "Vertical angle of view in degrees")
      ->check(CLI::Range(5.f, 120.f));
  app.add_option(
         "--degree", opts.degree,
         "Of the spherical harmonics. 0: the same color from everywhere")
      ->check(CLI::Range(0, 3));
  app.add_option("--scale", opts.scale, "Of all Gaussians")
      ->check(CLI::Range(0.05f, 4.f));
  app.add_option("--blur", opts.blur, "Variance in pixels that is added");
  app.add_flag("--keep-light", opts.keepLight,
               "The added blur does not make small Gaussians brighter");
  app.add_option("--sort-bits", opts.sortBits, "Of the depth, for step 5")
      ->check(CLI::Range(4, 28));
  app.add_option("--background", opts.background, "0: black, 1: white")
      ->check(CLI::Range(0.f, 1.f));
  app.add_option("--orbit", opts.orbit, "Turns the camera, degrees a second");
  app.add_option("--time", opts.time, "Where the time starts, in seconds");
  app.add_flag("--check-sort", opts.checkSort,
               "Compares the sort of the GPU with that of the CPU");
}

void VgeExample::setOptions(const std::optional<Options>& options) {
  if (options) {
    opts = *options;
  } else if (opts.lensAt.size() == 2) {
    opts.picture.lens = true;
    opts.picture.lensAt = {opts.lensAt[0], opts.lensAt[1]};
  }
  time = opts.time;
}

Method VgeExample::second() const {
  if (opts.second && *opts.second != opts.step)
    return static_cast<Method>(*opts.second);
  return first() == Method::kCpuSort ? Method::kGpuSort : Method::kCpuSort;
}

bool VgeExample::comparing() const {
  return opts.second || opts.picture.show != vgeu::PictureCompare::kFirst;
}

void VgeExample::initVulkan() {
  cloud = opts.file.empty()
              ? createCloud(opts.scene, opts.count, getAssetsPath())
              : vgeu::loadCloud(opts.file);
  count = static_cast<uint32_t>(cloud.gaussians.size());
  if (count == 0) throw std::runtime_error("There are no Gaussians.");
  std::cout << count << " Gaussians" << std::endl;
  if (!opts.save.empty()) vgeu::saveCloud(opts.save, cloud);
  if (opts.camera.size() == 6) {
    cloud.eye = {opts.camera[0], opts.camera[1], opts.camera[2]};
    cloud.target = {opts.camera[3], opts.camera[4], opts.camera[5]};
  }
  camera.setViewTarget(cloud.eye, cloud.target);
  camera.setPerspectiveProjection(
      glm::radians(opts.fov > 0.f      ? opts.fov
                   : opts.file.empty() ? 32.f
                                       : 50.f),
      static_cast<float>(width) / static_cast<float>(height), kNear, kFar);
  VgeBase::initVulkan();
}

void VgeExample::prepare() {
  VgeBase::prepare();
  const VmaAllocator allocator = globalAllocator->getAllocator();
  if (count > physicalDevice.getProperties().limits.maxStorageBufferRange /
                  (kHarmonicsWords * 4))
    throw std::runtime_error("Too many Gaussians for a buffer of this GPU");
  if (opts.checkSort) {
    checkSort();
    maxFrames = 1;
  }
  // Many phones cannot blend 32 bits. With 16 the average stops getting better
  // after some hundred frames.
  if (!(physicalDevice.getFormatProperties(averageFormat)
            .optimalTilingFeatures &
        vk::FormatFeatureFlagBits::eColorAttachmentBlend))
    averageFormat = kColorFormat;
  createBuffers();
  nearest = vk::raii::Sampler(device, vk::SamplerCreateInfo());
  timer = std::make_unique<vgeu::GpuTimer>(physicalDevice, device,
                                           MAX_CONCURRENT_FRAMES, 4);
  compare = std::make_unique<vgeu::PictureCompare>(
      device, allocator, pipelineCache, getShadersPath(), renderPass,
      MAX_CONCURRENT_FRAMES, false);
  createPasses();
  createDescriptors();
  windowResized();
  createPipelines();
  prepared = true;
}

// ---------------------------------------------------------------------------
// Resources

void VgeExample::createBuffers() {
  using Usage = vk::BufferUsageFlagBits;
  const VmaAllocator allocator = globalAllocator->getAllocator();
  const auto upload = [&](const auto& data) {
    return vgeu::createDeviceBuffer(device, allocator, queue, commandPool,
                                    data.data(), data.size() * sizeof(data[0]),
                                    Usage::eStorageBuffer);
  };
  std::vector<GpuGaussian> gaussians;
  std::vector<uint32_t> harmonics;
  gaussians.reserve(count);
  harmonics.reserve(static_cast<size_t>(count) * kHarmonicsWords);
  for (const auto& g : cloud.gaussians) {
    gaussians.push_back(
        {glm::vec4(g.position, g.opacity),
         glm::vec4(g.scale, 0.f),
         {g.rotation.x, g.rotation.y, g.rotation.z, g.rotation.w}});
    const float* values = &g.harmonics[0].x;
    for (uint32_t i = 0; i < kHarmonicsWords; i++)
      harmonics.push_back(
          glm::packHalf2x16({values[2 * i], values[2 * i + 1]}));
  }
  gaussianBuffer = upload(gaussians);
  harmonicsBuffer = upload(harmonics);
  std::vector<uint32_t> order(count);
  std::iota(order.begin(), order.end(), 0u);
  fileOrder = upload(order);
  splatBuffer = vgeu::createDeviceBuffer(allocator, count * kSplatSize,
                                         Usage::eStorageBuffer);
  drawBuffer = vgeu::createDeviceBuffer(
      allocator, sizeof(vk::DrawIndirectCommand),
      Usage::eStorageBuffer | Usage::eIndirectBuffer | Usage::eTransferDst);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    for (uint32_t slot = 0; slot < kSlots; slot++)
      uniformBuffers.push_back(vgeu::createMappedBuffer(
          allocator, sizeof(FrameUbo), Usage::eUniformBuffer));
    cpuOrders.push_back(vgeu::createMappedBuffer(allocator, count * 4ull,
                                                 Usage::eStorageBuffer));
    std::memcpy(cpuOrders.back()->getMappedData(), order.data(), count * 4ull);
  }
  sort = std::make_unique<vgeu::GpuSort>(device, allocator, pipelineCache,
                                         getShadersPath(), count);
}

void VgeExample::createPasses() {
  using Load = vk::AttachmentLoadOp;
  const vgeu::PassAttachment color{kColorFormat};
  passes.blend = vgeu::createOffscreenPass(device, {color});
  passes.solid = vgeu::createOffscreenPass(device, {color}, {kDepthFormat});
  passes.average =
      vgeu::createOffscreenPass(device, {{averageFormat, Load::eLoad}});
  passes.fill = vgeu::createOffscreenPass(device, {color});
}

void VgeExample::createTargets() {
  extent = swapChainData->swapChainExtent;
  const auto create = [&](vk::Format format) {
    return vgeu::createTarget(device, globalAllocator->getAllocator(), format,
                              extent);
  };
  picture = create(kColorFormat);
  depth = create(kDepthFormat);
  average = create(averageFormat);
  for (Image& image : results) image = create(kColorFormat);
  const auto framebuffer =
      [&](const vk::raii::RenderPass& pass,
          const std::vector<const vgeu::VgeuImage*>& images) {
        return vgeu::createFramebuffer(device, pass, images, extent);
      };
  framebuffers.blend = framebuffer(passes.blend, {picture.get()});
  framebuffers.solid = framebuffer(passes.solid, {picture.get(), depth.get()});
  framebuffers.average = framebuffer(passes.average, {average.get()});
  for (uint32_t i = 0; i < kSlots; i++)
    framebuffers.result[i] = framebuffer(passes.fill, {results[i].get()});
}

void VgeExample::createDescriptors() {
  using Type = vk::DescriptorType;
  using Stage = vk::ShaderStageFlagBits;
  const uint32_t frames = MAX_CONCURRENT_FRAMES * kSlots;
  std::vector<vgeu::Binding> bindings(7,
                                      {Type::eStorageBuffer, Stage::eCompute});
  bindings[0].type = Type::eUniformBuffer;
  projectTable =
      std::make_unique<vgeu::DescriptorTable>(device, bindings, frames);
  drawTable = std::make_unique<vgeu::DescriptorTable>(
      device,
      std::vector<vgeu::Binding>{
          {Type::eUniformBuffer, Stage::eVertex | Stage::eFragment},
          {Type::eStorageBuffer, Stage::eVertex},
          {Type::eStorageBuffer, Stage::eVertex}},
      frames * kOrders);
  imageTable = std::make_unique<vgeu::DescriptorTable>(
      device,
      std::vector<vgeu::Binding>{
          {Type::eCombinedImageSampler, Stage::eFragment}},
      kImages);

  projectTable->writeAll(1, gaussianBuffer->descriptorInfo());
  projectTable->writeAll(2, harmonicsBuffer->descriptorInfo());
  projectTable->writeAll(3, splatBuffer->descriptorInfo());
  const auto info = [](const vgeu::VgeuBuffer& buffer) {
    return vk::DescriptorBufferInfo(buffer.getBuffer(), 0, VK_WHOLE_SIZE);
  };
  projectTable->writeAll(4, info(sort->keys()));
  projectTable->writeAll(5, info(sort->values()));
  projectTable->writeAll(6, drawBuffer->descriptorInfo());
  drawTable->writeAll(1, splatBuffer->descriptorInfo());
  for (uint32_t i = 0; i < frames; i++) {
    projectTable->write(i, 0, uniformBuffers[i]->descriptorInfo());
    for (uint32_t k = 0; k < kOrders; k++)
      drawTable->write(i * kOrders + k, 0, uniformBuffers[i]->descriptorInfo());
    drawTable->write(i * kOrders + kFile, 2, fileOrder->descriptorInfo());
    drawTable->write(i * kOrders + kCpu, 2,
                     cpuOrders[i / kSlots]->descriptorInfo());
    drawTable->write(
        i * kOrders + kGpu, 2,
        info(sort->sortedValues(static_cast<uint32_t>(opts.sortBits))));
  }

  projectLayout = vgeu::createPipelineLayout(device, {projectTable->layout()});
  drawLayout = vgeu::createPipelineLayout(device, {drawTable->layout()},
                                          {{Stage::eFragment, 0, sizeof(int)}});
  imageLayout =
      vgeu::createPipelineLayout(device, {imageTable->layout()},
                                 {{Stage::eFragment, 0, sizeof(glm::vec4)}});
}

void VgeExample::windowResized() {
  createTargets();
  const auto write = [&](uint32_t set, const Image& image) {
    imageTable->write(set, 0,
                      image->descriptorImageInfo(
                          *nearest, vk::ImageLayout::eShaderReadOnlyOptimal));
  };
  write(kPicture, picture);
  write(kAverage, average);
  compare->setPictures(*results[0], *results[1], extent);
  averaged = 0;
  // The shaders read these before anything was drawn into them.
  vgeu::oneTimeSubmit(
      device, commandPool, queue, [&](const vk::raii::CommandBuffer& once) {
        cmd = &once;
        for (const auto& framebuffer : framebuffers.result) {
          beginPass(passes.fill, framebuffer, {kNothing});
          cmd->endRenderPass();
        }
        vgeu::setImageLayout(once, average->getImage(), averageFormat, 0, 1,
                             vk::ImageLayout::eUndefined,
                             vk::ImageLayout::eShaderReadOnlyOptimal);
      });
}

void VgeExample::viewChanged() {
  camera.setAspectRatio(static_cast<float>(width) / static_cast<float>(height));
}

void VgeExample::createPipelines() {
  using Info = vgeu::GraphicsPipelineInfo;
  const std::string shaders = getShadersPath() + "/gaussian_splatting/";
  pipelines.project = vgeu::createComputePipeline(
      device, pipelineCache, shaders + "project.comp.spv", *projectLayout);
  Info info;
  info.vertexShader = shaders + "splat.vert.spv";
  info.fragmentShader = shaders + "splat.frag.spv";
  info.layout = *drawLayout;
  info.renderPass = *passes.solid;
  pipelines.solid = vgeu::createGraphicsPipeline(device, pipelineCache, info);
  info.renderPass = *passes.blend;
  info.depthTest = info.depthWrite = false;
  // In front of what is there. The colors are multiplied by the opacity.
  info.blend = Info::alphaBlend();
  info.blend.srcColorBlendFactor = vk::BlendFactor::eOne;
  info.blend.dstColorBlendFactor = vk::BlendFactor::eOneMinusSrcAlpha;
  info.blend.srcAlphaBlendFactor = vk::BlendFactor::eOne;
  info.blend.dstAlphaBlendFactor = vk::BlendFactor::eOneMinusSrcAlpha;
  pipelines.blend = vgeu::createGraphicsPipeline(device, pipelineCache, info);

  Info full;
  full.vertexShader = getShadersPath() + "/common/fullscreen.vert.spv";
  full.layout = *imageLayout;
  full.depthTest = full.depthWrite = false;
  full.fragmentShader = shaders + "finish.frag.spv";
  full.renderPass = *passes.fill;
  pipelines.finish = vgeu::createGraphicsPipeline(device, pipelineCache, full);
  full.fragmentShader = shaders + "average.frag.spv";
  full.renderPass = *passes.average;
  full.blend = Info::alphaBlend();
  full.blend.srcColorBlendFactor = vk::BlendFactor::eSrcAlpha;
  full.blend.dstColorBlendFactor = vk::BlendFactor::eOneMinusSrcAlpha;
  full.blend.srcAlphaBlendFactor = vk::BlendFactor::eOne;  // stays 1
  full.blend.dstAlphaBlendFactor = vk::BlendFactor::eOneMinusSrcAlpha;
  pipelines.average = vgeu::createGraphicsPipeline(device, pipelineCache, full);
}

// ---------------------------------------------------------------------------
// The methods

void VgeExample::beginPass(const vk::raii::RenderPass& pass,
                           const vk::raii::Framebuffer& framebuffer,
                           const std::vector<vk::ClearValue>& clearValues) {
  cmd->beginRenderPass(
      vk::RenderPassBeginInfo(*pass, *framebuffer, vk::Rect2D({0, 0}, extent),
                              clearValues),
      vk::SubpassContents::eInline);
  vgeu::setFullViewport(*cmd, extent);
}

void VgeExample::drawFullscreen(const vk::raii::Pipeline& pipeline,
                                uint32_t image, float weight) {
  const auto graphics = vk::PipelineBindPoint::eGraphics;
  cmd->bindPipeline(graphics, *pipeline);
  cmd->bindDescriptorSets(graphics, *imageLayout, 0, (*imageTable)[image],
                          nullptr);
  cmd->pushConstants<glm::vec4>(*imageLayout,
                                vk::ShaderStageFlagBits::eFragment, 0,
                                glm::vec4(glm::vec3(opts.background), weight));
  cmd->draw(3, 1, 0, 0);
}

void VgeExample::sortOnCpu() {
  const auto start = std::chrono::high_resolution_clock::now();
  const glm::vec4 forward{ubo.view[0][2], ubo.view[1][2], ubo.view[2][2],
                          ubo.view[3][2]};
  std::vector<std::pair<float, uint32_t>> depths(count);
  for (uint32_t i = 0; i < count; i++)
    depths[i] = {glm::dot(forward, glm::vec4(cloud.gaussians[i].position, 1.f)),
                 i};
  std::sort(depths.begin(), depths.end(), [](const auto& a, const auto& b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  });
  auto* order =
      static_cast<uint32_t*>(cpuOrders[currentFrameIndex]->getMappedData());
  for (uint32_t i = 0; i < count; i++) order[i] = depths[i].second;
  cpuMilliseconds = std::chrono::duration<float, std::milli>(
                        std::chrono::high_resolution_clock::now() - start)
                        .count();
}

void VgeExample::recordMethod(Method method, uint32_t slot) {
  using Stage = vk::PipelineStageFlagBits;
  using Access = vk::AccessFlagBits;
  const auto bits = static_cast<uint32_t>(opts.sortBits);
  const uint32_t set = currentFrameIndex * kSlots + slot;
  const auto mark = [&] {
    if (slot == 0) timer->mark(*cmd);
  };

  FrameUbo values = ubo;
  values.points = method == Method::kPoints;
  values.keyShift = 28 - bits;
  std::memcpy(uniformBuffers[set]->getMappedData(), &values, sizeof(values));

  // 1. From space to the screen
  vgeu::memoryBarrier(
      *cmd, Stage::eComputeShader | Stage::eVertexShader | Stage::eDrawIndirect,
      Access::eShaderWrite, Stage::eTransfer | Stage::eComputeShader,
      Access::eTransferWrite | Access::eShaderRead | Access::eShaderWrite);
  cmd->updateBuffer<vk::DrawIndirectCommand>(
      drawBuffer->getBuffer(), 0, vk::DrawIndirectCommand(6, 0, 0, 0));
  vgeu::memoryBarrier(*cmd, Stage::eTransfer, Access::eTransferWrite,
                      Stage::eComputeShader,
                      Access::eShaderRead | Access::eShaderWrite);
  cmd->bindPipeline(vk::PipelineBindPoint::eCompute, *pipelines.project);
  cmd->bindDescriptorSets(vk::PipelineBindPoint::eCompute, *projectLayout, 0,
                          (*projectTable)[set], nullptr);
  cmd->dispatch((count + 63) / 64, 1, 1);
  vgeu::memoryBarrier(
      *cmd, Stage::eComputeShader, Access::eShaderWrite,
      Stage::eComputeShader | Stage::eVertexShader | Stage::eDrawIndirect,
      Access::eShaderRead | Access::eShaderWrite |
          Access::eIndirectCommandRead);
  mark();

  // 2. The order
  Order order = kFile;
  if (method == Method::kGpuSort) {
    sort->record(*cmd, count, bits);
    order = kGpu;
  } else if (method == Method::kCpuSort) {
    sortOnCpu();
    order = kCpu;
  }
  mark();

  // 3. A quad for each
  const bool solid = method == Method::kPoints || method == Method::kSolid ||
                     method == Method::kStochastic;
  const Mode mode = method == Method::kStochastic ? kStochasticMode
                    : solid                       ? kSolidMode
                                                  : kSoft;
  if (solid)
    beginPass(passes.solid, framebuffers.solid, {kNothing, kFarAway});
  else
    beginPass(passes.blend, framebuffers.blend, {kNothing});
  cmd->bindPipeline(vk::PipelineBindPoint::eGraphics,
                    solid ? *pipelines.solid : *pipelines.blend);
  cmd->bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *drawLayout, 0,
                          (*drawTable)[set * kOrders + order], nullptr);
  cmd->pushConstants<int>(*drawLayout, vk::ShaderStageFlagBits::eFragment, 0,
                          static_cast<int>(mode));
  // Only the sort of the GPU has moved those that are not visible to the end.
  if (order == kGpu)
    cmd->drawIndirect(drawBuffer->getBuffer(), 0, 1, 0);
  else
    cmd->draw(6, count, 0, 0);
  cmd->endRenderPass();

  uint32_t image = kPicture;
  if (method == Method::kStochastic) {
    averaged++;
    beginPass(passes.average, framebuffers.average, {kNothing});
    drawFullscreen(pipelines.average, kPicture,
                   1.f / static_cast<float>(averaged));
    cmd->endRenderPass();
    image = kAverage;
  }
  beginPass(passes.fill, framebuffers.result[slot], {kNothing});
  drawFullscreen(pipelines.finish, image, 0.f);
  cmd->endRenderPass();
  mark();
}

// ---------------------------------------------------------------------------
// Frame

void VgeExample::updateView() {
  // Around the axis up through the target
  const glm::mat4 turn =
      glm::translate(glm::mat4{1.f}, cloud.target) *
      glm::rotate(glm::mat4{1.f}, glm::radians(opts.orbit * time),
                  glm::vec3{0.f, 1.f, 0.f}) *
      glm::translate(glm::mat4{1.f}, -cloud.target);
  const glm::mat4 inverseView = turn * camera.getInverseView();
  const glm::mat4 before = ubo.view;
  ubo.view = glm::inverse(inverseView);
  if (ubo.view != before) averaged = 0;
  ubo.projection = camera.getProjection();
  ubo.eye = inverseView[3];
  const glm::vec2 size{extent.width, extent.height};
  ubo.size = glm::vec4(size, 1.f / size);
  ubo.count = count;
  ubo.degree = opts.degree;
  ubo.scale = opts.scale;
  ubo.blur = opts.blur;
  ubo.keepLight = opts.keepLight;
  ubo.seed = drawn;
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
  compare->read(currentFrameIndex);

  if (!paused) time += std::min(frameTimer, 0.1f);
  updateView();
  recordCommands();

  const vk::PipelineStageFlags waitStage =
      vk::PipelineStageFlagBits::eColorAttachmentOutput;
  queue.submit(
      vk::SubmitInfo(*presentCompleteSemaphores[currentFrameIndex], waitStage,
                     **cmd, *renderCompleteSemaphores[currentFrameIndex]),
      *waitFences[currentFrameIndex]);
  submitFrame();
  drawn++;
}

void VgeExample::recordCommands() {
  cmd = &drawCmdBuffers[currentFrameIndex];
  cmd->begin({});
  timer->begin(*cmd, currentFrameIndex);
  recordMethod(first(), 0);
  if (comparing()) {
    recordMethod(second(), 1);
    compare->measure(*cmd, currentFrameIndex);
  }
  timer->mark(*cmd);
  beginPass(renderPass, frameBuffers[currentImageIndex], {kNothing, kFarAway});
  compare->draw(*cmd, opts.picture);
  drawUI(*cmd);
  cmd->endRenderPass();
  cmd->end();
}

void VgeExample::renderLoopEnding() {
  if (!maxFrames || opts.checkSort) return;
  std::cout << kNames[opts.step - 1] << ": projection " << timer->undisturbed(0)
            << " ms, order " << timer->undisturbed(1) << " ms, drawing "
            << timer->undisturbed(2) << " ms";
  if (first() == Method::kCpuSort)
    std::cout << ", sorting on the CPU " << cpuMilliseconds << " ms";
  if (comparing())
    std::cout << ", error " << compare->error().mean << " against "
              << kNames[static_cast<int>(second()) - 1];
  std::cout << std::endl;
}

void VgeExample::onUpdateUIOverlay() {
  ImGui::SetWindowSize(ImVec2(420.f, 440.f), ImGuiCond_FirstUseEver);
  const int names = static_cast<int>(kNames.size());
  int stepIndex = opts.step - 1;
  bool changed = false;
  if (ImGui::Combo("step", &stepIndex, kNames.data(), names)) {
    opts.step = stepIndex + 1;
    timer->reset();
    changed = true;
  }
  ImGui::Text("%u Gaussians", count);
  ImGui::Text("GPU: projection %.3f, order %.3f, drawing %.3f ms",
              timer->undisturbed(0), timer->undisturbed(1),
              timer->undisturbed(2));
  if (first() == Method::kCpuSort)
    ImGui::Text("sorting on the CPU: %.1f ms", cpuMilliseconds);
  if (first() == Method::kStochastic) ImGui::Text("average of %u", averaged);
  ImGui::Separator();
  changed |= ImGui::SliderInt("degree of the colors", &opts.degree, 0, 3);
  changed |= ImGui::SliderFloat("size", &opts.scale, 0.05f, 2.f);
  changed |= ImGui::SliderFloat("added blur", &opts.blur, 0.f, 2.f);
  changed |= ImGui::Checkbox("which does not add light", &opts.keepLight);
  if (first() == Method::kGpuSort &&
      ImGui::SliderInt("bits of the depth", &opts.sortBits, 4, 28))
    restart = true;  // the result may be in the other buffer
  changed |= ImGui::SliderFloat("background", &opts.background, 0.f, 1.f);
  ImGui::SliderFloat("turn", &opts.orbit, -90.f, 90.f, "%.0f degrees/s");
  if (changed) averaged = 0;
  if (restart) opts.time = time;
  ImGui::Separator();
  vgeu::PictureCompare::drawUI(opts.picture,
                               kNames[static_cast<int>(second()) - 1]);
  if (comparing()) {
    int other = static_cast<int>(second()) - 1;
    if (ImGui::Combo("other method", &other, kNames.data(), names))
      opts.second = other + 1;
    ImGui::Text("difference %.2f of 255", compare->error().mean);
  }
}

// ---------------------------------------------------------------------------
// Check

void VgeExample::checkSort() {
  // Around the borders of blocks, and enough for a third level of sums
  const std::vector<uint32_t> sizes{1,    2,    255,   256,    257,
                                    4096, 4097, 65537, 300001, 1300001};
  const VmaAllocator allocator = globalAllocator->getAllocator();
  const vgeu::GpuSort tested(device, allocator, pipelineCache, getShadersPath(),
                             sizes.back());
  using Usage = vk::BufferUsageFlagBits;
  const auto host = [&](vk::BufferUsageFlags usage) {
    return std::make_unique<vgeu::VgeuBuffer>(
        allocator, 8, sizes.back(), usage, VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT);
  };
  const Buffer in = host(Usage::eTransferSrc), out = host(Usage::eTransferDst);
  vgeu::Random random(5);
  bool good = true;
  for (const uint32_t bits : {28u, 16u}) {
    for (const uint32_t size : sizes) {
      auto* data = static_cast<uint32_t*>(in->getMappedData());
      std::vector<std::pair<uint32_t, uint32_t>> expected(size);
      // Many equal keys show if their order is kept.
      const uint32_t mask = size % 2 ? (1u << bits) - 1 : 0xffu;
      for (uint32_t i = 0; i < size; i++) {
        const auto key =
            static_cast<uint32_t>(random.uniform() * 268435456.f) & mask;
        expected[i] = {key, i};
        data[i] = key;
        data[size + i] = i;
      }
      std::stable_sort(
          expected.begin(), expected.end(),
          [](const auto& a, const auto& b) { return a.first < b.first; });
      const vk::DeviceSize bytes = size * 4ull;
      using Stage = vk::PipelineStageFlagBits;
      using Access = vk::AccessFlagBits;
      vgeu::oneTimeSubmit(
          device, commandPool, queue, [&](const vk::raii::CommandBuffer& c) {
            c.copyBuffer(in->getBuffer(), tested.keys().getBuffer(),
                         vk::BufferCopy(0, 0, bytes));
            c.copyBuffer(in->getBuffer(), tested.values().getBuffer(),
                         vk::BufferCopy(bytes, 0, bytes));
            vgeu::memoryBarrier(c, Stage::eTransfer, Access::eTransferWrite,
                                Stage::eComputeShader,
                                Access::eShaderRead | Access::eShaderWrite);
            tested.record(c, size, bits);
            vgeu::memoryBarrier(c, Stage::eComputeShader, Access::eShaderWrite,
                                Stage::eTransfer, Access::eTransferRead);
            c.copyBuffer(tested.sortedKeys(bits).getBuffer(), out->getBuffer(),
                         vk::BufferCopy(0, 0, bytes));
            c.copyBuffer(tested.sortedValues(bits).getBuffer(),
                         out->getBuffer(), vk::BufferCopy(0, bytes, bytes));
          });
      out->invalidate();
      const auto* sorted = static_cast<const uint32_t*>(out->getMappedData());
      uint32_t wrong = 0;
      for (uint32_t i = 0; i < size; i++)
        wrong += sorted[i] != expected[i].first ||
                 sorted[size + i] != expected[i].second;
      good = good && wrong == 0;
      std::cout << (wrong ? "  FAILED  " : "  ok      ") << size << " keys of "
                << bits << " bits: " << wrong << " at the wrong place"
                << std::endl;
    }
  }
  if (!good) throw std::runtime_error("The sort of the GPU is wrong.");
}

}  // namespace vge

VULKAN_EXAMPLE_MAIN()
