#include "oit.hpp"

// libs
#include <glm/gtc/matrix_transform.hpp>

// std
#include <algorithm>
#include <cassert>
#include <cstring>
#include <iostream>
#include <limits>

namespace vge {
namespace {

const std::array<const char*, 8> kNames{
    "1 not sorted",       "2 objects sorted",
    "3 depth peeling",    "4 linked lists",
    "5 weighted average", "6 moments",
    "7 stochastic",       "8 rays"};
const std::array<const char*, 4> kScenes{"glass", "smoke", "hair", "all"};
constexpr vk::Format kColorFormat = vk::Format::eR16G16B16A16Sfloat;
constexpr vk::Format kVisibleFormat = vk::Format::eR16Sfloat;
constexpr vk::Format kHistoryFormat = vk::Format::eR32G32B32A32Sfloat;
constexpr vk::Format kDepthFormat = vk::Format::eD32Sfloat;
constexpr uint32_t kNodeSize = 16;  // bytes, see lists.glsl
constexpr float kNear = 0.05f, kFar = 100.f;
const vk::ClearValue kNothing{vk::ClearColorValue()};
const vk::ClearValue kOnes{vk::ClearColorValue(1.f, 1.f, 1.f, 1.f)};
const vk::ClearValue kFarAway{vk::ClearDepthStencilValue(1.f, 0)};

using BlendState = vk::PipelineColorBlendAttachmentState;
BlendState blendOf(vk::BlendFactor source, vk::BlendFactor destination) {
  BlendState state = vgeu::GraphicsPipelineInfo::additive();
  state.srcColorBlendFactor = state.srcAlphaBlendFactor = source;
  state.dstColorBlendFactor = state.dstAlphaBlendFactor = destination;
  return state;
}

}  // namespace

VgeExample::VgeExample() : VgeBase() {
  title = "Order-independent transparency";
}
VgeExample::~VgeExample() {}

void VgeExample::setupCommandLineParser(CLI::App& app) {
  VgeBase::setupCommandLineParser(app);
  app.add_option("--step", opts.step, "Method, see docs/15_oit.md")
      ->check(CLI::Range(1, static_cast<int>(Method::kCount)))
      ->capture_default_str();
  app.add_option("--scene", opts.scene, "What is transparent")
      ->check(CLI::IsMember({"glass", "smoke", "hair", "all"}))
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
  app.add_option("--layers", opts.layers, "Step 3: passes")
      ->check(CLI::Range(1, 64));
  app.add_option("--nodes", opts.nodes,
                 "Step 4: room for fragments, per pixel on average")
      ->check(CLI::Range(1, 64));
  app.add_option("--weight", opts.weight,
                 "Step 5: 0: none, 1: of the paper, 2: made for this scene")
      ->check(CLI::Range(0, 2));
  app.add_option("--samples", opts.samples, "Step 7: per pixel")
      ->check(CLI::IsMember({1, 2, 4, 8}));
  app.add_option("--accumulate", opts.accumulate,
                 "Step 7: average over frames while nothing moves");
  app.add_flag("--count", opts.showCount, "Step 4: color for how many layers");
  app.add_option("--puffs", opts.puffs, "Of smoke")->check(CLI::Range(1, 1500));
  app.add_option("--time", opts.time, "Where the time starts, in seconds");
  app.add_flag("--statistics", opts.statistics,
               "At the end, print how often the shaders of the method ran");
  app.add_flag("--paused", opts.paused, "Nothing moves");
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

// The lists are exact, as long as there is room. They themselves are compared
// with depth peeling.
Method VgeExample::second() const {
  if (opts.second && *opts.second != opts.step) {
    const auto method = static_cast<Method>(*opts.second);
    if (available(method)) return method;
  }
  return first() == Method::kLists ? Method::kPeeling : Method::kLists;
}

// Without a window the numbers at the end need the other picture as well.
bool VgeExample::comparing() const {
  return opts.second || opts.picture.show != vgeu::PictureCompare::kFirst;
}

void VgeExample::initVulkan() {
  const glm::vec3 place{opts.scene == "all"     ? glm::vec3{-0.5f, -1.f, 1.2f}
                        : opts.scene == "glass" ? glm::vec3{-0.9f, -0.95f, 1.f}
                        : opts.scene == "smoke"
                            ? glm::vec3{3.6f, -1.1f, 1.6f}
                            : glm::vec3{-4.6f, -0.8f, 1.2f}};
  const float away = opts.scene == "all" ? 6.6f : 3.9f;
  camera.setViewTarget(place + glm::vec3{0.4f, -0.45f, -away}, place);
  camera.setPerspectiveProjection(
      glm::radians(48.f),
      static_cast<float>(width) / static_cast<float>(height), kNear, kFar);
  VgeBase::initVulkan();
}

void VgeExample::getEnabledExtensions() {
  const std::array<const char*, 3> names{
      VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
      VK_KHR_RAY_QUERY_EXTENSION_NAME,
      VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME};
  rayTracing =
      std::all_of(names.begin(), names.end(), [&](const char* extension) {
        return vgeu::isDeviceExtensionSupported(supportedDeviceExtensions,
                                                extension);
      });
  if (rayTracing) {
    enabledDeviceExtensions.insert(enabledDeviceExtensions.end(), names.begin(),
                                   names.end());
  } else if (first() == Method::kRays) {
    opts.step = static_cast<int>(Method::kLists);
  }
}

void VgeExample::getEnabledFeatures() {
  enabledFeatures.samplerAnisotropy =
      physicalDevice.getFeatures().samplerAnisotropy;
  opts.statistics =
      opts.statistics && physicalDevice.getFeatures().pipelineStatisticsQuery;
  enabledFeatures.pipelineStatisticsQuery = opts.statistics;
  enabledFeatures.independentBlend = true;          // steps 5 and 6
  enabledFeatures.fragmentStoresAndAtomics = true;  // step 4
  if (!rayTracing) return;
  features12.bufferDeviceAddress = true;
  allocatorFlags |= VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
  structureFeatures.accelerationStructure = true;
  queryFeatures.rayQuery = true;
  features12.pNext = &structureFeatures;
  structureFeatures.pNext = &queryFeatures;
  deviceCreatepNextChain = &features12;
}

void VgeExample::prepare() {
  VgeBase::prepare();
  const VmaAllocator allocator = globalAllocator->getAllocator();
  scene = std::make_unique<Scene>(physicalDevice, device, allocator, queue,
                                  commandPool, getAssetsPath(), opts.scene,
                                  opts.puffs, rayTracing);
  const auto storage = vk::BufferUsageFlagBits::eStorageBuffer;
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    uniformBuffers.push_back(vgeu::createMappedBuffer(
        allocator, sizeof(FrameUbo), vk::BufferUsageFlagBits::eUniformBuffer));
    objectBuffers.push_back(vgeu::createMappedBuffer(
        allocator, Scene::kMaxObjects * sizeof(SceneObject), storage));
    startBuffers.push_back(vgeu::createMappedBuffer(
        allocator, Scene::kMaxObjects * sizeof(glm::uvec2), storage));
#ifndef __EMSCRIPTEN__
    countBuffers.push_back(std::make_unique<vgeu::VgeuBuffer>(
        allocator, sizeof(uint32_t), 1, vk::BufferUsageFlagBits::eTransferDst,
        VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT));
#endif
    if (rayTracing) {
      topLevels.push_back(std::make_unique<AccelerationStructure>(
          physicalDevice, device, allocator, 64));
    }
  }
  // Moments want many digits. Where 32 bits cannot be blended, 16 must do.
  const auto blendable = [&](vk::Format format) {
    return static_cast<bool>(
        physicalDevice.getFormatProperties(format).optimalTilingFeatures &
        vk::FormatFeatureFlagBits::eColorAttachmentBlend);
  };
  if (!blendable(momentFormat) || !blendable(totalFormat)) {
    momentFormat = kColorFormat;
    totalFormat = vk::Format::eR16Sfloat;
  }
  sampler = vk::raii::Sampler(device, vk::SamplerCreateInfo());
  timer = std::make_unique<vgeu::GpuTimer>(physicalDevice, device,
                                           MAX_CONCURRENT_FRAMES, 3);
  if (opts.statistics)
    counter =
        std::make_unique<vgeu::WorkCounter>(device, MAX_CONCURRENT_FRAMES);
  compare = std::make_unique<vgeu::PictureCompare>(
      device, allocator, pipelineCache, getShadersPath(), renderPass,
      MAX_CONCURRENT_FRAMES, true);
  createPasses();
  createDescriptors();
  windowResized();
  createPipelines();
  prepared = true;
}

// ---------------------------------------------------------------------------
// Resources

void VgeExample::createPasses() {
  using Load = vk::AttachmentLoadOp;
  const vgeu::PassAttachment color{kColorFormat};
  const vgeu::PassAttachment oldDepth{kDepthFormat, Load::eLoad};
  passes.opaque = vgeu::createOffscreenPass(device, {color}, {kDepthFormat});
  passes.over = vgeu::createOffscreenPass(device, {color}, oldDepth);
  passes.weighted =
      vgeu::createOffscreenPass(device, {color, {kVisibleFormat}}, oldDepth);
  passes.moments = vgeu::createOffscreenPass(
      device, {{totalFormat}, {momentFormat}}, oldDepth);
  passes.fill = vgeu::createOffscreenPass(device, {color});
  passes.under =
      vgeu::createOffscreenPass(device, {{kColorFormat, Load::eLoad}});
  passes.accumulate =
      vgeu::createOffscreenPass(device, {color, {kHistoryFormat}});
  const auto samples = static_cast<vk::SampleCountFlagBits>(opts.samples);
  const bool resolve = opts.samples > 1;
  passes.samples = vgeu::createOffscreenPass(
      device, {{kColorFormat, Load::eClear, samples, !resolve}},
      {kDepthFormat, Load::eClear, samples, false}, resolve);
}

void VgeExample::createTargets() {
  extent = swapChainData->swapChainExtent;
  const VmaAllocator allocator = globalAllocator->getAllocator();
  const auto create = [&](vk::Format format, vk::ImageUsageFlags usage = {},
                          int samples = 1) {
    return vgeu::createTarget(device, allocator, format, extent, usage,
                              static_cast<vk::SampleCountFlagBits>(samples));
  };
  opaqueColor = create(kColorFormat);
  opaqueDepth = create(kDepthFormat);
  peelColor = create(kColorFormat);
  weightedSum = create(kColorFormat);
  weightedVisible = create(kVisibleFormat);
  momentTotal = create(totalFormat);
  moments = create(momentFormat);
  momentColor = create(kColorFormat);
  noisy = create(kColorFormat);
  if (opts.samples > 1) sampleColor = create(kColorFormat, {}, opts.samples);
  sampleDepth = create(kDepthFormat, {}, opts.samples);
  for (uint32_t i = 0; i < 2; i++) {
    transparentImages[i] =
        create(kColorFormat, rayTracing ? vk::ImageUsageFlagBits::eStorage
                                        : vk::ImageUsageFlags{});
    results[i] = create(kColorFormat);
    peelDepths[i] = create(kDepthFormat);
    history[i] = create(kHistoryFormat);
  }

  const uint32_t pixels = extent.width * extent.height;
  nodeCapacity = pixels * static_cast<uint32_t>(opts.nodes);
#ifdef __EMSCRIPTEN__
  // What every browser allows for one buffer
  nodeCapacity = std::min(nodeCapacity, (128u << 20) / kNodeSize);
#endif
  const auto storage = vk::BufferUsageFlagBits::eStorageBuffer;
  headBuffer =
      vgeu::createDeviceBuffer(allocator, (pixels + 4) * sizeof(uint32_t),
                               storage | vk::BufferUsageFlagBits::eTransferDst |
                                   vk::BufferUsageFlagBits::eTransferSrc);
  nodeBuffer = vgeu::createDeviceBuffer(
      allocator, vk::DeviceSize{nodeCapacity} * kNodeSize, storage);

  const auto framebuffer = [&](const vk::raii::RenderPass& pass,
                               const std::vector<const vgeu::VgeuImage*>& of) {
    return vgeu::createFramebuffer(device, pass, of, extent);
  };
  const vgeu::VgeuImage* depth = opaqueDepth.get();
  framebuffers.opaque = framebuffer(passes.opaque, {opaqueColor.get(), depth});
  framebuffers.weighted = framebuffer(
      passes.weighted, {weightedSum.get(), weightedVisible.get(), depth});
  framebuffers.moments =
      framebuffer(passes.moments, {momentTotal.get(), moments.get(), depth});
  framebuffers.momentColor =
      framebuffer(passes.over, {momentColor.get(), depth});
  framebuffers.samples =
      opts.samples > 1
          ? framebuffer(passes.samples,
                        {sampleColor.get(), noisy.get(), sampleDepth.get()})
          : framebuffer(passes.samples, {noisy.get(), sampleDepth.get()});
  for (uint32_t i = 0; i < 2; i++) {
    const vgeu::VgeuImage* image = transparentImages[i].get();
    framebuffers.over[i] = framebuffer(passes.over, {image, depth});
    framebuffers.fill[i] = framebuffer(passes.fill, {image});
    framebuffers.result[i] = framebuffer(passes.fill, {results[i].get()});
    framebuffers.peel[i] =
        framebuffer(passes.opaque, {peelColor.get(), peelDepths[i].get()});
    for (uint32_t k = 0; k < 2; k++)
      framebuffers.accumulate[i][k] =
          framebuffer(passes.accumulate, {image, history[k].get()});
  }
}

void VgeExample::createDescriptors() {
  using Type = vk::DescriptorType;
  using Stage = vk::ShaderStageFlagBits;
  const auto all = Stage::eVertex | Stage::eFragment | Stage::eCompute;
  const auto drawing = Stage::eVertex | Stage::eFragment;
  std::vector<vgeu::Binding> bindings{
      {Type::eUniformBuffer, all},         // 0 frame
      {Type::eStorageBuffer, all},         // 1 objects
      {Type::eStorageBuffer, all},         // 2 vertices
      {Type::eCombinedImageSampler, all},  // 3 texture of the fox
      {Type::eStorageBuffer, all},         // 4 indices
  };
  if (rayTracing) bindings.push_back({Type::eAccelerationStructureKHR, all});
  frameTable = std::make_unique<vgeu::DescriptorTable>(device, bindings,
                                                       MAX_CONCURRENT_FRAMES);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    frameTable->write(i, 0, uniformBuffers[i]->descriptorInfo());
    frameTable->write(i, 1, objectBuffers[i]->descriptorInfo());
    if (rayTracing) frameTable->write(i, 5, topLevels[i]->handle());
  }
  frameTable->writeAll(2, scene->shapes.vertices().descriptorInfo());
  frameTable->writeAll(3, scene->shapes.foxTexture());
  frameTable->writeAll(4, scene->shapes.indices().descriptorInfo());

  const auto images = [&](uint32_t count, uint32_t sets) {
    return std::make_unique<vgeu::DescriptorTable>(
        device,
        std::vector<vgeu::Binding>(
            count, {Type::eCombinedImageSampler, Stage::eFragment}),
        sets);
  };
  peelTable = images(2, 2);
  momentTable = images(2, 1);
  copyTable = images(1, 1);
  prefillTable = images(1, 1);
  weightedTable = images(2, 1);
  momentResolveTable = images(2, 1);
  accumulateTable = images(2, 2);
  composeTable = images(2, kSlots);
  listTable = std::make_unique<vgeu::DescriptorTable>(
      device,
      std::vector<vgeu::Binding>{
          {Type::eStorageBuffer, Stage::eFragment},
          {Type::eStorageBuffer, Stage::eFragment},
          {Type::eCombinedImageSampler, Stage::eFragment}},
      1);

  const auto layout = [&](vk::DescriptorSetLayout second,
                          vk::ShaderStageFlags stages) {
    std::vector<vk::DescriptorSetLayout> sets{frameTable->layout()};
    if (second) sets.push_back(second);
    return vgeu::createPipelineLayout(device, sets,
                                      {{stages, 0, sizeof(glm::uvec2)}});
  };
  const auto fragment = Stage::eFragment;
  layouts.frame = layout({}, fragment);
  layouts.peel = layout(peelTable->layout(), fragment);
  layouts.lists = layout(listTable->layout(), fragment);
  layouts.moments = layout(momentTable->layout(), fragment);
  layouts.oneImage = vgeu::createPipelineLayout(
      device, {copyTable->layout()}, {{fragment, 0, sizeof(uint32_t)}});
  layouts.twoImages = vgeu::createPipelineLayout(
      device, {composeTable->layout()}, {{fragment, 0, sizeof(uint32_t)}});
  if (rayTracing) {
    rayTable = std::make_unique<vgeu::DescriptorTable>(
        device,
        std::vector<vgeu::Binding>{
            {Type::eCombinedImageSampler, Stage::eCompute},
            {Type::eStorageImage, Stage::eCompute},
            {Type::eStorageBuffer, Stage::eCompute}},
        kSlots * MAX_CONCURRENT_FRAMES);
    layouts.rays = layout(rayTable->layout(), Stage::eCompute);
  }
}

void VgeExample::writeDescriptors() {
  const auto color = [&](const Image& image) {
    return image->descriptorImageInfo(*sampler,
                                      vk::ImageLayout::eShaderReadOnlyOptimal);
  };
  const auto depth = [&](const Image& image) {
    return image->descriptorImageInfo(*sampler, vgeu::kDepthReadLayout);
  };
  for (uint32_t i = 0; i < 2; i++) {
    peelTable->write(i, 0, depth(opaqueDepth));
    peelTable->write(i, 1, depth(peelDepths[1 - i]));
    accumulateTable->write(i, 0, color(noisy));
    accumulateTable->write(i, 1, color(history[1 - i]));
    composeTable->write(i, 0, color(opaqueColor));
    composeTable->write(i, 1, color(transparentImages[i]));
  }
  copyTable->write(0, 0, color(peelColor));
  prefillTable->write(0, 0, depth(opaqueDepth));
  listTable->write(0, 0, headBuffer->descriptorInfo());
  listTable->write(0, 1, nodeBuffer->descriptorInfo());
  listTable->write(0, 2, depth(opaqueDepth));
  weightedTable->write(0, 0, color(weightedSum));
  weightedTable->write(0, 1, color(weightedVisible));
  momentTable->write(0, 0, color(momentTotal));
  momentTable->write(0, 1, color(moments));
  momentResolveTable->write(0, 0, color(momentTotal));
  momentResolveTable->write(0, 1, color(momentColor));
  if (rayTracing) {
    for (uint32_t i = 0; i < kSlots * MAX_CONCURRENT_FRAMES; i++) {
      rayTable->write(i, 0, depth(opaqueDepth));
      rayTable->write(
          i, 1,
          vk::DescriptorImageInfo(
              nullptr, *transparentImages[i % kSlots]->getImageView(),
              vk::ImageLayout::eGeneral));
      rayTable->write(i, 2, startBuffers[i / kSlots]->descriptorInfo());
    }
  }
}

void VgeExample::windowResized() {
  createTargets();
  writeDescriptors();
  compare->setPictures(*results[0], *results[1], extent);
  frames = 0;
}

void VgeExample::viewChanged() {
  camera.setAspectRatio(static_cast<float>(width) / static_cast<float>(height));
}

void VgeExample::createPipelines() {
  using Info = vgeu::GraphicsPipelineInfo;
  using Factor = vk::BlendFactor;
  const std::string shaders = getShadersPath() + "/oit/";
  const auto create = [&](Info& info, const char* frag) {
    info.fragmentShader = shaders + frag;
    return vgeu::createGraphicsPipeline(device, pipelineCache, info);
  };
  const BlendState add = blendOf(Factor::eOne, Factor::eOne);

  // Objects. What is transparent only tests the depth and does not write it:
  // it must not hide what is behind it.
  Info info;
  info.vertexShader = shaders + "object.vert.spv";
  info.layout = *layouts.frame;
  info.renderPass = *passes.opaque;
  pipelines.opaque = create(info, "opaque.frag.spv");
  info.depthWrite = false;
  info.renderPass = *passes.over;
  info.blend = blendOf(Factor::eOne, Factor::eOneMinusSrcAlpha);
  pipelines.blend = create(info, "blend.frag.spv");

  info.layout = *layouts.lists;
  info.blend = Info::noColor();
  pipelines.append = create(info, "append.frag.spv");
  info.layout = *layouts.moments;
  info.blend = add;
  pipelines.momentColor = create(info, "moments_color.frag.spv");

  info.layout = *layouts.frame;
  info.renderPass = *passes.moments;
  info.blends = {add, add};
  pipelines.moments = create(info, "moments.frag.spv");
  info.renderPass = *passes.weighted;
  info.blends = {add, blendOf(Factor::eZero, Factor::eOneMinusSrcColor)};
  pipelines.weighted = create(info, "weighted.frag.spv");

  // These two do write the depth.
  info.blends.clear();
  info.blend = Info::opaque();
  info.depthWrite = true;
  info.depthCompare = vk::CompareOp::eLess;
  info.layout = *layouts.peel;
  info.renderPass = *passes.opaque;
  pipelines.peel = create(info, "peel.frag.spv");
  info.layout = *layouts.frame;
  info.renderPass = *passes.samples;
  info.samples = static_cast<vk::SampleCountFlagBits>(opts.samples);
  pipelines.stochastic = create(info, "stochastic.frag.spv");

  // Fullscreen
  Info full;
  full.vertexShader = getShadersPath() + "/common/fullscreen.vert.spv";
  full.layout = *layouts.frame;
  full.renderPass = *passes.opaque;
  full.depthWrite = false;
  pipelines.sky = create(full, "sky.frag.spv");
  full.layout = *layouts.oneImage;
  full.renderPass = *passes.samples;
  full.samples = info.samples;
  full.blend = Info::noColor();
  full.depthWrite = true;
  full.depthCompare = vk::CompareOp::eAlways;
  pipelines.prefill = create(full, "prefill.frag.spv");

  full.samples = vk::SampleCountFlagBits::e1;
  full.depthTest = full.depthWrite = false;
  full.renderPass = *passes.under;
  full.blend = blendOf(Factor::eOneMinusDstAlpha, Factor::eOne);
  pipelines.under = create(full, "copy.frag.spv");
  full.blend = Info::opaque();
  full.renderPass = *passes.fill;
  full.layout = *layouts.lists;
  pipelines.resolveLists = create(full, "resolve_lists.frag.spv");
  full.layout = *layouts.twoImages;
  pipelines.resolveWeighted = create(full, "resolve_weighted.frag.spv");
  pipelines.resolveMoments = create(full, "resolve_moments.frag.spv");
  pipelines.compose = create(full, "compose.frag.spv");
  full.renderPass = *passes.accumulate;
  full.colorAttachments = 2;
  pipelines.accumulate = create(full, "accumulate.frag.spv");

  if (rayTracing) {
    pipelines.rays = vgeu::createComputePipeline(
        device, pipelineCache, shaders + "trace_rt.comp.spv", *layouts.rays);
  }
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

void VgeExample::drawObjects(const std::vector<Scene::Run>& runs,
                             const vk::raii::Pipeline& pipeline,
                             vk::PipelineLayout layout,
                             vk::DescriptorSet images, glm::uvec2 constants) {
  const auto graphics = vk::PipelineBindPoint::eGraphics;
  cmd->bindPipeline(graphics, *pipeline);
  cmd->bindDescriptorSets(graphics, layout, 0, (*frameTable)[currentFrameIndex],
                          nullptr);
  if (images) cmd->bindDescriptorSets(graphics, layout, 1, images, nullptr);
  cmd->pushConstants<glm::uvec2>(layout, vk::ShaderStageFlagBits::eFragment, 0,
                                 constants);
  cmd->bindIndexBuffer(scene->shapes.indices().getBuffer(), 0,
                       vk::IndexType::eUint32);
  for (const Scene::Run& run : runs) {
    const ShapeSet::Mesh& mesh = scene->shapes[run.mesh];
    // The number of the instance tells the shader which object it is.
    cmd->drawIndexed(mesh.indexCount, run.count, mesh.firstIndex,
                     static_cast<int32_t>(mesh.firstVertex), run.firstObject);
    drawCalls++;
  }
}

void VgeExample::drawFullscreen(const vk::raii::Pipeline& pipeline,
                                vk::PipelineLayout layout,
                                vk::DescriptorSet images, uint32_t constant) {
  const auto graphics = vk::PipelineBindPoint::eGraphics;
  cmd->bindPipeline(graphics, *pipeline);
  cmd->bindDescriptorSets(graphics, layout, 0, images, nullptr);
  cmd->pushConstants<uint32_t>(layout, vk::ShaderStageFlagBits::eFragment, 0,
                               constant);
  cmd->draw(3, 1, 0, 0);
}

void VgeExample::recordOpaque() {
  beginPass(passes.opaque, framebuffers.opaque, {kNothing, kFarAway});
  drawObjects(scene->opaque, pipelines.opaque, *layouts.frame);
  cmd->bindPipeline(vk::PipelineBindPoint::eGraphics, *pipelines.sky);
  cmd->draw(3, 1, 0, 0);
  cmd->endRenderPass();
}

void VgeExample::recordMethod(Method method, uint32_t slot) {
  switch (method) {
    case Method::kUnordered:
    case Method::kSorted:
      beginPass(passes.over, framebuffers.over[slot], {kNothing, {}});
      drawObjects(
          method == Method::kSorted ? scene->sorted : scene->transparent,
          pipelines.blend, *layouts.frame);
      cmd->endRenderPass();
      break;
    case Method::kPeeling:
      recordPeeling(slot);
      break;
    case Method::kLists:
      recordLists(slot);
      break;
    case Method::kWeighted:
      recordWeighted(slot);
      break;
    case Method::kMoments:
      recordMoments(slot);
      break;
    case Method::kStochastic:
      recordStochastic(slot);
      break;
    case Method::kRays:
      recordRays(slot);
      break;
  }
  beginPass(passes.fill, framebuffers.result[slot], {kNothing});
  drawFullscreen(pipelines.compose, *layouts.twoImages, (*composeTable)[slot]);
  cmd->endRenderPass();
}

void VgeExample::recordPeeling(uint32_t slot) {
  // As the reference it has to find all layers.
  const int layers = slot == 0 ? opts.layers : std::max(opts.layers, 48);
  for (int i = 0; i < layers; i++) {
    const uint32_t turn = i % 2;
    if (i == 0) {
      // The shader does not look at the other depth yet, but it needs the right
      // layout.
      beginPass(passes.opaque, framebuffers.peel[1], {kNothing, kFarAway});
      cmd->endRenderPass();
    }
    beginPass(passes.opaque, framebuffers.peel[turn], {kNothing, kFarAway});
    drawObjects(scene->transparent, pipelines.peel, *layouts.peel,
                (*peelTable)[turn], {i == 0, 0});
    cmd->endRenderPass();
    beginPass(i == 0 ? passes.fill : passes.under, framebuffers.fill[slot],
              {kNothing});
    drawFullscreen(pipelines.under, *layouts.oneImage, (*copyTable)[0]);
    cmd->endRenderPass();
  }
}

void VgeExample::recordLists(uint32_t slot) {
  using Stage = vk::PipelineStageFlagBits;
  using Access = vk::AccessFlagBits;
  // The frame before may still read them.
  vgeu::memoryBarrier(*cmd, Stage::eFragmentShader | Stage::eTransfer,
                      Access::eShaderWrite, Stage::eTransfer,
                      Access::eTransferWrite);
  cmd->fillBuffer(headBuffer->getBuffer(), 0, VK_WHOLE_SIZE, 0);
  vgeu::memoryBarrier(*cmd, Stage::eTransfer, Access::eTransferWrite,
                      Stage::eFragmentShader,
                      Access::eShaderRead | Access::eShaderWrite);
  beginPass(passes.over, framebuffers.over[slot], {kNothing, {}});
  drawObjects(scene->transparent, pipelines.append, *layouts.lists,
              (*listTable)[0]);
  cmd->endRenderPass();
  vgeu::memoryBarrier(*cmd, Stage::eFragmentShader, Access::eShaderWrite,
                      Stage::eFragmentShader | Stage::eTransfer,
                      Access::eShaderRead | Access::eTransferRead);
  beginPass(passes.fill, framebuffers.fill[slot], {kNothing});
  const auto graphics = vk::PipelineBindPoint::eGraphics;
  cmd->bindPipeline(graphics, *pipelines.resolveLists);
  cmd->bindDescriptorSets(graphics, *layouts.lists, 0,
                          {(*frameTable)[currentFrameIndex], (*listTable)[0]},
                          nullptr);
  cmd->pushConstants<glm::uvec2>(*layouts.lists,
                                 vk::ShaderStageFlagBits::eFragment, 0,
                                 glm::uvec2{opts.showCount && slot == 0, 0});
  cmd->draw(3, 1, 0, 0);
  cmd->endRenderPass();
#ifndef __EMSCRIPTEN__
  cmd->copyBuffer(headBuffer->getBuffer(),
                  countBuffers[currentFrameIndex]->getBuffer(),
                  vk::BufferCopy(0, 0, sizeof(uint32_t)));
  vgeu::memoryBarrier(*cmd, Stage::eTransfer, Access::eTransferWrite,
                      Stage::eHost, Access::eHostRead);
#endif
}

void VgeExample::recordWeighted(uint32_t slot) {
  beginPass(passes.weighted, framebuffers.weighted, {kNothing, kOnes, {}});
  drawObjects(scene->transparent, pipelines.weighted, *layouts.frame, {},
              {opts.weight, 0});
  cmd->endRenderPass();
  beginPass(passes.fill, framebuffers.fill[slot], {kNothing});
  drawFullscreen(pipelines.resolveWeighted, *layouts.twoImages,
                 (*weightedTable)[0]);
  cmd->endRenderPass();
}

void VgeExample::recordMoments(uint32_t slot) {
  beginPass(passes.moments, framebuffers.moments, {kNothing, kNothing, {}});
  drawObjects(scene->transparent, pipelines.moments, *layouts.frame);
  cmd->endRenderPass();
  beginPass(passes.over, framebuffers.momentColor, {kNothing, {}});
  drawObjects(scene->transparent, pipelines.momentColor, *layouts.moments,
              (*momentTable)[0]);
  cmd->endRenderPass();
  beginPass(passes.fill, framebuffers.fill[slot], {kNothing});
  drawFullscreen(pipelines.resolveMoments, *layouts.twoImages,
                 (*momentResolveTable)[0]);
  cmd->endRenderPass();
}

void VgeExample::recordStochastic(uint32_t slot) {
  std::vector<vk::ClearValue> clearValues{kNothing, kFarAway};
  if (opts.samples > 1) clearValues = {kNothing, {}, kFarAway};
  beginPass(passes.samples, framebuffers.samples, clearValues);
  drawFullscreen(pipelines.prefill, *layouts.oneImage, (*prefillTable)[0]);
  drawObjects(scene->transparent, pipelines.stochastic, *layouts.frame, {},
              {opts.samples, drawn});
  cmd->endRenderPass();
  const uint32_t average = opts.accumulate ? frames : 0;
  const uint32_t turn = drawn % 2;
  if (drawn == 0) {
    // As with peeling: the other one needs the right layout.
    beginPass(passes.accumulate, framebuffers.accumulate[slot][1 - turn],
              {kNothing, kNothing});
    cmd->endRenderPass();
  }
  beginPass(passes.accumulate, framebuffers.accumulate[slot][turn],
            {kNothing, kNothing});
  drawFullscreen(pipelines.accumulate, *layouts.twoImages,
                 (*accumulateTable)[turn], average);
  cmd->endRenderPass();
}

void VgeExample::recordRays(uint32_t slot) {
  using Stage = vk::PipelineStageFlagBits;
  using Access = vk::AccessFlagBits;
  using Layout = vk::ImageLayout;
  topLevels[currentFrameIndex]->rebuild(*cmd, scene->instances);
  vgeu::memoryBarrier(*cmd, Stage::eAccelerationStructureBuildKHR,
                      Access::eAccelerationStructureWriteKHR,
                      Stage::eComputeShader,
                      Access::eAccelerationStructureReadKHR);
  const auto change = [&](Layout from, Layout to, vk::AccessFlags srcAccess,
                          vk::AccessFlags dstAccess, Stage src, Stage dst) {
    cmd->pipelineBarrier(
        src, dst, {}, nullptr, nullptr,
        vk::ImageMemoryBarrier(srcAccess, dstAccess, from, to,
                               VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                               transparentImages[slot]->getImage(),
                               {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}));
  };
  change(Layout::eUndefined, Layout::eGeneral, {}, Access::eShaderWrite,
         Stage::eFragmentShader, Stage::eComputeShader);
  const auto compute = vk::PipelineBindPoint::eCompute;
  cmd->bindPipeline(compute, *pipelines.rays);
  cmd->bindDescriptorSets(compute, *layouts.rays, 0,
                          {(*frameTable)[currentFrameIndex],
                           (*rayTable)[currentFrameIndex * kSlots + slot]},
                          nullptr);
  cmd->dispatch((extent.width + 7) / 8, (extent.height + 7) / 8, 1);
  change(Layout::eGeneral, Layout::eShaderReadOnlyOptimal, Access::eShaderWrite,
         Access::eShaderRead, Stage::eComputeShader, Stage::eFragmentShader);
}

// Memory that only this method needs
float VgeExample::megabytes(Method method) const {
  const float pixels = static_cast<float>(extent.width * extent.height);
  float bytes = 0.f;  // per pixel
  switch (method) {
    case Method::kPeeling:
      bytes = 8.f + 2.f * 4.f;
      break;
    case Method::kLists:
      bytes = 4.f + static_cast<float>(nodeCapacity) * kNodeSize / pixels;
      break;
    case Method::kWeighted:
      bytes = 8.f + 2.f;
      break;
    case Method::kMoments:
      bytes = momentFormat == kColorFormat ? 2.f + 8.f + 8.f : 4.f + 16.f + 8.f;
      break;
    case Method::kStochastic: {
      const auto samples = static_cast<float>(opts.samples);
      bytes = samples * (samples > 1.f ? 12.f : 4.f) + 8.f + 2.f * 16.f;
      break;
    }
    default:
      break;
  }
  return bytes * pixels / (1024.f * 1024.f);
}

// ---------------------------------------------------------------------------
// Frame

void VgeExample::updateBuffers() {
  const glm::mat4& inverseView = camera.getInverseView();
  scene->update(time, camera.getPosition(), glm::vec3(inverseView[2]));
  const glm::mat4& projection = camera.getProjection();
  FrameUbo ubo;
  ubo.viewProjection = projection * camera.getView();
  ubo.inverseView = inverseView;
  ubo.lens =
      glm::vec4(1.f / projection[0][0], 1.f / projection[1][1], kNear, kFar);
  ubo.size = glm::uvec4(extent.width, extent.height, nodeCapacity, 0);
  ubo.bounds = glm::vec4(scene->nearest, scene->farthest, opts.softness,
                         momentFormat == kColorFormat ? 5e-4f : 5e-7f);
  if (std::memcmp(&ubo, &lastUbo, sizeof(ubo)) != 0 || time != lastTime)
    frames = 0;
  lastUbo = ubo;
  lastTime = time;
  std::memcpy(uniformBuffers[currentFrameIndex]->getMappedData(), &ubo,
              sizeof(ubo));
  assert(scene->objects.size() <= Scene::kMaxObjects);
  std::memcpy(objectBuffers[currentFrameIndex]->getMappedData(),
              scene->objects.data(),
              scene->objects.size() * sizeof(SceneObject));
  if (rayTracing) {
    auto* starts = static_cast<glm::uvec2*>(
        startBuffers[currentFrameIndex]->getMappedData());
    for (size_t i = 0; i < scene->meshes.size(); i++) {
      const ShapeSet::Mesh& mesh = scene->shapes[scene->meshes[i]];
      starts[i] = {mesh.firstIndex, mesh.firstVertex};
    }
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
  if (counter) counter->read(currentFrameIndex);
  compare->read(currentFrameIndex);
#ifndef __EMSCRIPTEN__
  if (drawn >= MAX_CONCURRENT_FRAMES &&
      (first() == Method::kLists ||
       (comparing() && second() == Method::kLists))) {
    countBuffers[currentFrameIndex]->invalidate();
    nodesUsed = *static_cast<const uint32_t*>(
        countBuffers[currentFrameIndex]->getMappedData());
  }
#endif

  if (!paused && !opts.paused) time += std::min(frameTimer, 0.1f);
  updateBuffers();
  recordCommands();

  const vk::PipelineStageFlags waitStage =
      vk::PipelineStageFlagBits::eColorAttachmentOutput;
  queue.submit(
      vk::SubmitInfo(*presentCompleteSemaphores[currentFrameIndex], waitStage,
                     **cmd, *renderCompleteSemaphores[currentFrameIndex]),
      *waitFences[currentFrameIndex]);
  submitFrame();
  frames++;
  drawn++;
}

void VgeExample::recordCommands() {
  cmd = &drawCmdBuffers[currentFrameIndex];
  cmd->begin({});
  drawCalls = 0;
  timer->begin(*cmd, currentFrameIndex);
  recordOpaque();
  timer->mark(*cmd);
  drawCalls = 0;
  if (counter) counter->begin(*cmd, currentFrameIndex);
  recordMethod(first(), 0);
  if (counter) counter->end(*cmd);
  timer->mark(*cmd);
  const uint32_t calls = drawCalls;
  if (comparing()) {
    recordMethod(second(), 1);
  } else if (drawn == 0) {
    // compare.frag may read it.
    beginPass(passes.fill, framebuffers.result[1], {kNothing});
    cmd->endRenderPass();
  }
  drawCalls = calls;
  timer->mark(*cmd);
  if (comparing()) compare->measure(*cmd, currentFrameIndex);

  const std::vector<vk::ClearValue> clearValues{kNothing, kFarAway};
  beginPass(renderPass, frameBuffers[currentImageIndex], clearValues);
  compare->draw(*cmd, opts.picture);
  drawUI(*cmd);
  cmd->endRenderPass();
  cmd->end();
}

void VgeExample::renderLoopEnding() {
  if (!maxFrames) return;
  std::cout << "GPU: opaque " << timer->undisturbed(0) << " ms, "
            << kNames[opts.step - 1] << " " << timer->undisturbed(1) << " ms, "
            << megabytes(first()) << " MB, " << drawCalls
            << " draw calls, sorting " << scene->sortMilliseconds << " ms";
  if (comparing()) {
    std::cout << ", error " << compare->error().mean << ", flicker "
              << compare->error().flicker << " against "
              << kNames[static_cast<int>(second()) - 1];
  }
  if (nodesUsed) {
    std::cout << ", " << nodesUsed << " of " << nodeCapacity << " nodes";
    if (nodesUsed > nodeCapacity) std::cout << " (too few)";
  }
  if (counter) std::cout << counter->work();
  std::cout << std::endl;
}

void VgeExample::onUpdateUIOverlay() {
  ImGui::SetWindowSize(ImVec2(400.f, 520.f), ImGuiCond_FirstUseEver);
  int stepIndex = opts.step - 1;
  if (ImGui::Combo("step", &stepIndex, kNames.data(),
                   static_cast<int>(kNames.size()) - (rayTracing ? 0 : 1))) {
    opts.step = stepIndex + 1;
    frames = 0;
    timer->reset();
  }
  int sceneIndex = 0;
  while (opts.scene != kScenes[sceneIndex]) sceneIndex++;
  if (ImGui::Combo("scene", &sceneIndex, kScenes.data(),
                   static_cast<int>(kScenes.size()))) {
    opts.scene = kScenes[sceneIndex];
    opts.time = time;
    restart = true;
  }
  if (timer->milliseconds(0) > 0.f)  // the web version has no timers
    ImGui::Text("GPU: %.3f ms, and %.3f ms for what is opaque",
                timer->milliseconds(1), timer->milliseconds(0));
  ImGui::Text("%.1f MB, %u draw calls", megabytes(first()), drawCalls);
  ImGui::Separator();

  switch (first()) {
    case Method::kUnordered:
      break;
    case Method::kSorted:
      ImGui::Text("sorting on the CPU: %.3f ms", scene->sortMilliseconds);
      break;
    case Method::kPeeling:
      ImGui::SliderInt("layers", &opts.layers, 1, 64);
      break;
    case Method::kLists:
      ImGui::Checkbox("show the number of layers", &opts.showCount);
      if (nodesUsed)
        ImGui::Text("%.1f of %.1f million nodes%s", nodesUsed * 1e-6f,
                    nodeCapacity * 1e-6f,
                    nodesUsed > nodeCapacity ? ": too few" : "");
      ImGui::SliderInt("nodes per pixel", &opts.nodes, 1, 32);
      if (ImGui::IsItemDeactivatedAfterEdit()) restart = true;
      break;
    case Method::kWeighted:
      ImGui::Combo("weight", &opts.weight,
                   "none\0of the paper\0for this scene\0");
      break;
    case Method::kMoments:
      ImGui::Text("%s bits per number",
                  momentFormat == kColorFormat ? "16" : "32");
      ImGui::Text("transparent from %.2f to %.2f", scene->nearest,
                  scene->farthest);
      break;
    case Method::kStochastic: {
      int bits = 0;
      while ((1 << bits) < opts.samples) bits++;
#ifdef __EMSCRIPTEN__
      int four = opts.samples == 4;
      if (ImGui::Combo("samples", &four,
                       "1\0"
                       "4\0")) {
        opts.samples = four ? 4 : 1;
#else
      if (ImGui::Combo("samples", &bits,
                       "1\0"
                       "2\0"
                       "4\0"
                       "8\0")) {
        opts.samples = 1 << bits;
#endif
        restart = true;
      }
      ImGui::Checkbox("average over frames", &opts.accumulate);
      ImGui::Text("%u frames", opts.accumulate ? frames : 1u);
      break;
    }
    case Method::kRays:
      ImGui::TextUnformatted("smoke and hair have no surface for rays");
      break;
  }
  if (opts.scene == "smoke" || opts.scene == "all") {
    ImGui::SliderInt("puffs", &opts.puffs, 1, 1500);
    if (ImGui::IsItemDeactivatedAfterEdit()) restart = true;
    ImGui::SliderFloat("soft edge", &opts.softness, 0.1f, 4.f);
  }
  if (restart) opts.time = time;
  ImGui::Checkbox("stop the time", &opts.paused);
  ImGui::Separator();

  vgeu::PictureCompare::drawUI(opts.picture,
                               kNames[static_cast<int>(second()) - 1]);
  if (comparing()) {
    int other = static_cast<int>(second()) - 1;
    if (ImGui::Combo("other method", &other, kNames.data(),
                     static_cast<int>(kNames.size()) - (rayTracing ? 0 : 1)))
      opts.second = other + 1;
#ifndef __EMSCRIPTEN__
    ImGui::Text("difference %.2f of 255, flicker %.2f", compare->error().mean,
                compare->error().flicker);
#endif
  }
}

}  // namespace vge

VULKAN_EXAMPLE_MAIN()
