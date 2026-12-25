#include "antialiasing.hpp"

// libs
#include <glm/gtc/matrix_transform.hpp>

// std
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>

namespace vge {
namespace {

const std::array<const char*, 9> kNames{"1 none",
                                        "2 supersampling (SSAA)",
                                        "3 multisampling (MSAA)",
                                        "4 MSAA, alpha to coverage",
                                        "5 FXAA",
                                        "6 morphological (SMAA)",
                                        "7 temporal (TAA)",
                                        "8 filtered in the shader",
                                        "9 reference, 64 samples"};
constexpr vk::Format kColorFormat = vk::Format::eR16G16B16A16Sfloat;
constexpr vk::Format kDepthFormat = vk::Format::eD32Sfloat;
constexpr vk::Format kMotionFormat = vk::Format::eR16G16Sfloat;
constexpr vk::Format kEdgeFormat = vk::Format::eR8G8Unorm;
constexpr vk::Format kWeightFormat = vk::Format::eR8G8B8A8Unorm;
constexpr float kNear = 0.05f, kFar = 100.f;
constexpr int kReferenceGrid = 8;
constexpr int kJitters = 16;

// As in frame.glsl
constexpr uint32_t kFlagCoverage = 1, kFlagPrefilter = 2, kFlagHdr = 4,
                   kFlagShowPartial = 8;

const vk::ClearValue kNothing{vk::ClearColorValue()};
const vk::ClearValue kFarAway{vk::ClearDepthStencilValue(1.f, 0)};

// Points that fill a square evenly, however many of them there are
float halton(int index, int base) {
  float result = 0.f, f = 1.f;
  for (; index > 0; index /= base) {
    f /= static_cast<float>(base);
    result += f * static_cast<float>(index % base);
  }
  return result;
}

}  // namespace

VgeExample::VgeExample() : VgeBase() { title = "Antialiasing"; }
VgeExample::~VgeExample() {}

void VgeExample::setupCommandLineParser(CLI::App& app) {
  VgeBase::setupCommandLineParser(app);
  app.add_option("--step", opts.step, "Method, see docs/16_antialiasing.md")
      ->check(CLI::Range(1, static_cast<int>(Method::kCount)))
      ->capture_default_str();
  app.add_option("--compare", opts.second,
                 "Method to compare with, usually 9, which is almost exact")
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
  app.add_option("--grid", opts.grid,
                 "Step 2: 2 to 4 pixels per pixel, squared")
      ->check(CLI::Range(2, 4));
  app.add_option("--samples", opts.samples, "Steps 3, 4 and 8: per pixel")
      ->check(CLI::IsMember({2, 4, 8}));
  app.add_flag("--sample-shading", opts.sampleShading,
               "Step 3: the fragment shader runs for every sample");
  app.add_flag(
      "--random-mask", opts.randomMask,
      "Step 4: every triangle covers other samples (always in step 8)");
  app.add_flag("--prefilter", opts.prefilter,
               "Patterns without too small details, for all steps");
  app.add_flag("--hdr-resolve", opts.hdrResolve,
               "Steps 2 to 4, 8 and 9: average first, then tone mapping");
  app.add_flag("--show-edges", opts.showEdges,
               "Steps 3 to 6: where the method does something");
  app.add_option("--motion", opts.useMotion,
                 "Step 7: looks where everything was in the frame before");
  app.add_option("--clamp", opts.useClamp,
                 "Step 7: throws away colors that do not fit any more");
  app.add_option("--jitter", opts.jitter,
                 "Step 7: another place in the pixel for every frame");
  app.add_option("--weight", opts.weight, "Step 7: of a new frame")
      ->check(CLI::Range(0.01f, 1.f));
  app.add_flag("--sway", opts.sway, "The camera moves from side to side");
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

Method VgeExample::second() const {
  if (opts.second && *opts.second != opts.step)
    return static_cast<Method>(*opts.second);
  return first() == Method::kReference ? Method::kNone : Method::kReference;
}

bool VgeExample::comparing() const {
  return opts.second || opts.picture.show != vgeu::PictureCompare::kFirst;
}

void VgeExample::initVulkan() {
  camera.setViewTarget(glm::vec3{0.2f, -1.55f, -4.6f},
                       glm::vec3{0.2f, -1.25f, 2.f});
  camera.setPerspectiveProjection(
      glm::radians(50.f),
      static_cast<float>(width) / static_cast<float>(height), kNear, kFar);
  VgeBase::initVulkan();
}

void VgeExample::getEnabledFeatures() {
  enabledFeatures.samplerAnisotropy =
      physicalDevice.getFeatures().samplerAnisotropy;
  opts.statistics =
      opts.statistics && physicalDevice.getFeatures().pipelineStatisticsQuery;
  enabledFeatures.pipelineStatisticsQuery = opts.statistics;
  enabledFeatures.sampleRateShading = true;  // object_sample.frag
}

void VgeExample::prepare() {
  VgeBase::prepare();
  const VmaAllocator allocator = globalAllocator->getAllocator();
  scene = std::make_unique<Scene>(physicalDevice, device, allocator, queue,
                                  commandPool, getAssetsPath());
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    uniformBuffers.push_back(vgeu::createMappedBuffer(
        allocator, sizeof(FrameUbo), vk::BufferUsageFlagBits::eUniformBuffer));
    objectBuffers.push_back(vgeu::createMappedBuffer(
        allocator, Scene::kMaxObjects * sizeof(SceneObject),
        vk::BufferUsageFlagBits::eStorageBuffer));
  }
  // 64 small numbers lose digits with 16 bits. Not all browsers blend 32.
  if (!(physicalDevice.getFormatProperties(sumFormat).optimalTilingFeatures &
        vk::FormatFeatureFlagBits::eColorAttachmentBlend))
    sumFormat = kColorFormat;

  vk::SamplerCreateInfo samplerCI;
  samplerCI.addressModeU = samplerCI.addressModeV =
      vk::SamplerAddressMode::eClampToEdge;
  nearest = vk::raii::Sampler(device, samplerCI);
  samplerCI.magFilter = samplerCI.minFilter = vk::Filter::eLinear;
  linear = vk::raii::Sampler(device, samplerCI);
  timer = std::make_unique<vgeu::GpuTimer>(physicalDevice, device,
                                           MAX_CONCURRENT_FRAMES, 2);
  if (opts.statistics)
    counter =
        std::make_unique<vgeu::WorkCounter>(device, MAX_CONCURRENT_FRAMES);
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

void VgeExample::createPasses() {
  using Load = vk::AttachmentLoadOp;
  const vgeu::PassAttachment color{kColorFormat}, depth{kDepthFormat};
  passes.scene = vgeu::createOffscreenPass(device, {color}, depth);
  passes.sceneMotion =
      vgeu::createOffscreenPass(device, {color, {kMotionFormat}}, depth);
  // Only the average of the samples is needed later. Tiled GPUs then never
  // write them to the memory.
  const auto samples = static_cast<vk::SampleCountFlagBits>(opts.samples);
  passes.samples = vgeu::createOffscreenPass(
      device, {{kColorFormat, Load::eClear, samples, false}},
      {kDepthFormat, Load::eClear, samples, false}, true);
  passes.fill = vgeu::createOffscreenPass(device, {color});
  passes.edges = vgeu::createOffscreenPass(device, {{kEdgeFormat}});
  passes.weights = vgeu::createOffscreenPass(device, {{kWeightFormat}});
  passes.temporal = vgeu::createOffscreenPass(device, {color, color});
  passes.firstSum = vgeu::createOffscreenPass(device, {{sumFormat}});
  passes.sum = vgeu::createOffscreenPass(device, {{sumFormat, Load::eLoad}});
}

void VgeExample::createTargets() {
  extent = swapChainData->swapChainExtent;
  const auto grid = static_cast<uint32_t>(opts.grid);
  largeExtent = vk::Extent2D(extent.width * grid, extent.height * grid);
  const auto create = [&](vk::Format format, vk::Extent2D size,
                          int samples = 1) {
    return vgeu::createTarget(device, globalAllocator->getAllocator(), format,
                              size, {},
                              static_cast<vk::SampleCountFlagBits>(samples));
  };
  plain = create(kColorFormat, extent);
  plainDepth = create(kDepthFormat, extent);
  motion = create(kMotionFormat, extent);
  large = create(kColorFormat, largeExtent);
  largeDepth = create(kDepthFormat, largeExtent);
  sampleColor = create(kColorFormat, extent, opts.samples);
  sampleDepth = create(kDepthFormat, extent, opts.samples);
  edges = create(kEdgeFormat, extent);
  weights = create(kWeightFormat, extent);
  sum = create(sumFormat, extent);
  for (Image& image : results) image = create(kColorFormat, extent);
  for (Image& image : history) image = create(kColorFormat, extent);

  const auto framebuffer = [&](const vk::raii::RenderPass& pass,
                               const std::vector<const vgeu::VgeuImage*>& of,
                               vk::Extent2D size) {
    return vgeu::createFramebuffer(device, pass, of, size);
  };
  framebuffers.plain =
      framebuffer(passes.scene, {plain.get(), plainDepth.get()}, extent);
  framebuffers.motion =
      framebuffer(passes.sceneMotion,
                  {plain.get(), motion.get(), plainDepth.get()}, extent);
  framebuffers.large =
      framebuffer(passes.scene, {large.get(), largeDepth.get()}, largeExtent);
  framebuffers.samples =
      framebuffer(passes.samples,
                  {sampleColor.get(), plain.get(), sampleDepth.get()}, extent);
  framebuffers.edges = framebuffer(passes.edges, {edges.get()}, extent);
  framebuffers.weights = framebuffer(passes.weights, {weights.get()}, extent);
  framebuffers.sum = framebuffer(passes.sum, {sum.get()}, extent);
  for (uint32_t i = 0; i < kSlots; i++) {
    framebuffers.result[i] =
        framebuffer(passes.fill, {results[i].get()}, extent);
    for (uint32_t k = 0; k < 2; k++)
      framebuffers.temporal[i][k] = framebuffer(
          passes.temporal, {results[i].get(), history[k].get()}, extent);
  }
}

void VgeExample::createDescriptors() {
  using Type = vk::DescriptorType;
  using Stage = vk::ShaderStageFlagBits;
  const auto drawing = Stage::eVertex | Stage::eFragment;
  frameTable = std::make_unique<vgeu::DescriptorTable>(
      device,
      std::vector<vgeu::Binding>{{Type::eUniformBuffer, drawing},
                                 {Type::eStorageBuffer, drawing},
                                 {Type::eStorageBuffer, drawing},
                                 {Type::eCombinedImageSampler, drawing}},
      MAX_CONCURRENT_FRAMES);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    frameTable->write(i, 0, uniformBuffers[i]->descriptorInfo());
    frameTable->write(i, 1, objectBuffers[i]->descriptorInfo());
  }
  frameTable->writeAll(2, scene->shapes.vertices().descriptorInfo());
  frameTable->writeAll(3, scene->shapes.foxTexture());
  const auto images = [&](uint32_t count, uint32_t sets) {
    return std::make_unique<vgeu::DescriptorTable>(
        device,
        std::vector<vgeu::Binding>(
            count, {Type::eCombinedImageSampler, Stage::eFragment}),
        sets);
  };
  oneImage = images(1, kOneImageSets);
  blendTable = images(2, 1);
  temporalTable = images(4, 2);

  const auto layout = [&](const Table& table, vk::ShaderStageFlags stages) {
    return vgeu::createPipelineLayout(device, {table->layout()},
                                      {{stages, 0, sizeof(glm::uvec4)}});
  };
  sceneLayout = layout(frameTable, drawing);
  oneImageLayout = layout(oneImage, Stage::eFragment);
  blendLayout = layout(blendTable, Stage::eFragment);
  temporalLayout = layout(temporalTable, Stage::eFragment);
}

void VgeExample::writeDescriptors() {
  const auto info = [&](const Image& image, const vk::raii::Sampler& sampler) {
    return image->descriptorImageInfo(*sampler,
                                      vk::ImageLayout::eShaderReadOnlyOptimal);
  };
  oneImage->write(kPlain, 0, info(plain, linear));  // FXAA reads between pixels
  oneImage->write(kLarge, 0, info(large, nearest));
  oneImage->write(kSum, 0, info(sum, nearest));
  oneImage->write(kEdges, 0, info(edges, nearest));
  blendTable->write(0, 0, info(plain, nearest));
  blendTable->write(0, 1, info(weights, nearest));
  for (uint32_t i = 0; i < 2; i++) {
    temporalTable->write(i, 0, info(plain, nearest));
    temporalTable->write(i, 1, info(history[1 - i], linear));
    temporalTable->write(i, 2, info(motion, nearest));
    temporalTable->write(
        i, 3,
        plainDepth->descriptorImageInfo(*nearest, vgeu::kDepthReadLayout));
  }
}

void VgeExample::windowResized() {
  createTargets();
  writeDescriptors();
  compare->setPictures(*results[0], *results[1], extent);
  hasHistory = false;
  // The shaders read these before anything was drawn into them.
  vgeu::oneTimeSubmit(
      device, commandPool, queue, [&](const vk::raii::CommandBuffer& once) {
        cmd = &once;
        for (uint32_t i = 0; i < 2; i++) {
          beginPass(passes.temporal, framebuffers.temporal[i][i], extent,
                    {kNothing, kNothing});
          cmd->endRenderPass();
        }
      });
}

void VgeExample::viewChanged() {
  camera.setAspectRatio(static_cast<float>(width) / static_cast<float>(height));
}

void VgeExample::createPipelines() {
  using Info = vgeu::GraphicsPipelineInfo;
  const std::string shaders = getShadersPath() + "/antialiasing/";
  const std::string fullscreen =
      getShadersPath() + "/common/fullscreen.vert.spv";
  Info info;
  info.layout = *sceneLayout;
  const auto createScene = [&](const char* objects, const char* sky,
                               const char* vertices = "object.vert.spv") {
    ScenePipelines result;
    info.vertexShader = shaders + vertices;
    info.fragmentShader = shaders + objects;
    info.depthWrite = true;
    result.objects = vgeu::createGraphicsPipeline(device, pipelineCache, info);
    info.vertexShader = fullscreen;
    info.fragmentShader = shaders + sky;
    info.depthWrite = false;
    result.sky = vgeu::createGraphicsPipeline(device, pipelineCache, info);
    return result;
  };
  info.renderPass = *passes.scene;
  pipelines.plain = createScene("object.frag.spv", "sky.frag.spv");
  info.renderPass = *passes.sceneMotion;
  info.colorAttachments = 2;
  pipelines.motion =
      createScene("object_motion.frag.spv", "sky_motion.frag.spv");
  info.renderPass = *passes.samples;
  info.colorAttachments = 1;
  info.samples = static_cast<vk::SampleCountFlagBits>(opts.samples);
  pipelines.samples = createScene("object.frag.spv", "sky.frag.spv");
  pipelines.perSample = createScene("object_sample.frag.spv", "sky.frag.spv",
                                    "object_sample.vert.spv");
  pipelines.randomCoverage =
      createScene("object_random.frag.spv", "sky.frag.spv");
  info.alphaToCoverage = true;
  pipelines.coverage = createScene("object.frag.spv", "sky.frag.spv");

  Info full;
  full.vertexShader = fullscreen;
  full.depthTest = full.depthWrite = false;
  const auto create = [&](const vk::raii::RenderPass& pass,
                          const vk::raii::PipelineLayout& layout,
                          const char* frag) {
    full.renderPass = *pass;
    full.layout = *layout;
    full.fragmentShader = shaders + frag;
    return vgeu::createGraphicsPipeline(device, pipelineCache, full);
  };
  pipelines.average =
      create(passes.fill, oneImageLayout, "downsample.frag.spv");
  pipelines.fxaa = create(passes.fill, oneImageLayout, "fxaa.frag.spv");
  pipelines.edges = create(passes.edges, oneImageLayout, "smaa_edges.frag.spv");
  pipelines.weights =
      create(passes.weights, oneImageLayout, "smaa_weights.frag.spv");
  pipelines.blend = create(passes.fill, blendLayout, "smaa_blend.frag.spv");
  full.blend = Info::additive();
  pipelines.add = create(passes.sum, oneImageLayout, "add.frag.spv");
  full.blend = Info::opaque();
  full.colorAttachments = 2;
  pipelines.temporal =
      create(passes.temporal, temporalLayout, "temporal.frag.spv");
}

// ---------------------------------------------------------------------------
// The methods

void VgeExample::beginPass(const vk::raii::RenderPass& pass,
                           const vk::raii::Framebuffer& framebuffer,
                           vk::Extent2D size,
                           const std::vector<vk::ClearValue>& clearValues) {
  cmd->beginRenderPass(
      vk::RenderPassBeginInfo(*pass, *framebuffer, vk::Rect2D({0, 0}, size),
                              clearValues),
      vk::SubpassContents::eInline);
  vgeu::setFullViewport(*cmd, size);
}

void VgeExample::drawScene(const ScenePipelines& with,
                           const SceneConstants& constants) {
  const auto graphics = vk::PipelineBindPoint::eGraphics;
  cmd->bindPipeline(graphics, *with.objects);
  cmd->bindDescriptorSets(graphics, *sceneLayout, 0,
                          (*frameTable)[currentFrameIndex], nullptr);
  cmd->pushConstants<SceneConstants>(
      *sceneLayout,
      vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment, 0,
      constants);
  cmd->bindIndexBuffer(scene->shapes.indices().getBuffer(), 0,
                       vk::IndexType::eUint32);
  for (const Scene::Run& run : scene->runs) {
    const ShapeSet::Mesh& mesh = scene->shapes[run.mesh];
    cmd->drawIndexed(mesh.indexCount, run.count, mesh.firstIndex,
                     static_cast<int32_t>(mesh.firstVertex), run.firstObject);
  }
  cmd->bindPipeline(graphics, *with.sky);
  cmd->draw(3, 1, 0, 0);
}

void VgeExample::drawFullscreen(const vk::raii::Pipeline& pipeline,
                                vk::PipelineLayout layout,
                                vk::DescriptorSet images,
                                glm::uvec4 constants) {
  const auto graphics = vk::PipelineBindPoint::eGraphics;
  cmd->bindPipeline(graphics, *pipeline);
  cmd->bindDescriptorSets(graphics, layout, 0, images, nullptr);
  cmd->pushConstants<glm::uvec4>(layout, vk::ShaderStageFlagBits::eFragment, 0,
                                 constants);
  cmd->draw(3, 1, 0, 0);
}

void VgeExample::recordPlain(glm::vec2 jitter, uint32_t flags) {
  beginPass(passes.scene, framebuffers.plain, extent, {kNothing, kFarAway});
  drawScene(pipelines.plain,
            {jitter, static_cast<float>(extent.height), flags});
  cmd->endRenderPass();
}

void VgeExample::recordAverage(uint32_t slot, uint32_t set, int grid,
                               bool toneMap) {
  beginPass(passes.fill, framebuffers.result[slot], extent, {kNothing});
  drawFullscreen(pipelines.average, *oneImageLayout, (*oneImage)[set],
                 {grid, toneMap, 0, 0});
  cmd->endRenderPass();
}

void VgeExample::recordMethod(Method method, uint32_t slot) {
  const uint32_t filter = opts.prefilter ? kFlagPrefilter : 0;
  const uint32_t hdr = opts.hdrResolve ? kFlagHdr : 0;
  const bool showEdges = opts.showEdges && slot == 0;
  switch (method) {
    case Method::kNone:
      recordPlain({}, filter);
      recordAverage(slot, kPlain, 1, false);
      break;
    case Method::kSupersampling:
      beginPass(passes.scene, framebuffers.large, largeExtent,
                {kNothing, kFarAway});
      drawScene(pipelines.plain,
                {{}, static_cast<float>(largeExtent.height), filter | hdr});
      cmd->endRenderPass();
      recordAverage(slot, kLarge, opts.grid, opts.hdrResolve);
      break;
    case Method::kMultisampling:
      recordMultisampling(
          slot, opts.sampleShading ? pipelines.perSample : pipelines.samples,
          filter | hdr);
      break;
    case Method::kCoverage:
      recordMultisampling(
          slot, opts.randomMask ? pipelines.randomCoverage : pipelines.coverage,
          filter | hdr | kFlagCoverage);
      break;
    case Method::kPrefilter:
      recordMultisampling(slot, pipelines.randomCoverage,
                          kFlagPrefilter | hdr | kFlagCoverage);
      break;
    case Method::kFxaa:
      recordPlain({}, filter);
      beginPass(passes.fill, framebuffers.result[slot], extent, {kNothing});
      drawFullscreen(pipelines.fxaa, *oneImageLayout, (*oneImage)[kPlain],
                     {showEdges, 0, 0, 0});
      cmd->endRenderPass();
      break;
    case Method::kMorphological:
      recordPlain({}, filter);
      recordMorphological(slot);
      break;
    case Method::kTemporal:
      recordTemporal(slot, filter);
      break;
    case Method::kReference:
      recordReference(slot, hdr);
      break;
  }
}

void VgeExample::recordMultisampling(uint32_t slot, const ScenePipelines& with,
                                     uint32_t flags) {
  flags |= static_cast<uint32_t>(opts.samples) << 8;
  if (opts.showEdges && slot == 0) flags |= kFlagShowPartial;
  // The hardware averages the samples at the end of the pass.
  beginPass(passes.samples, framebuffers.samples, extent,
            {kNothing, kNothing, kFarAway});
  drawScene(with, {{}, static_cast<float>(extent.height), flags});
  cmd->endRenderPass();
  recordAverage(slot, kPlain, 1, (flags & kFlagHdr) != 0);
}

void VgeExample::recordMorphological(uint32_t slot) {
  beginPass(passes.edges, framebuffers.edges, extent, {kNothing});
  drawFullscreen(pipelines.edges, *oneImageLayout, (*oneImage)[kPlain]);
  cmd->endRenderPass();
  beginPass(passes.weights, framebuffers.weights, extent, {kNothing});
  drawFullscreen(pipelines.weights, *oneImageLayout, (*oneImage)[kEdges]);
  cmd->endRenderPass();
  beginPass(passes.fill, framebuffers.result[slot], extent, {kNothing});
  drawFullscreen(pipelines.blend, *blendLayout, (*blendTable)[0],
                 {opts.showEdges && slot == 0, 0, 0, 0});
  cmd->endRenderPass();
}

void VgeExample::recordTemporal(uint32_t slot, uint32_t flags) {
  const int i = static_cast<int>(drawn) % kJitters + 1;
  // Clip space is two units wide.
  const glm::vec2 jitter =
      opts.jitter ? 2.f * (glm::vec2{halton(i, 2), halton(i, 3)} - 0.5f) /
                        glm::vec2{ubo.size}
                  : glm::vec2{0.f};
  beginPass(passes.sceneMotion, framebuffers.motion, extent,
            {kNothing, kNothing, kFarAway});
  drawScene(pipelines.motion,
            {jitter, static_cast<float>(extent.height), flags});
  cmd->endRenderPass();
  const uint32_t turn = drawn % 2;
  beginPass(passes.temporal, framebuffers.temporal[slot][turn], extent,
            {kNothing, kNothing});
  drawFullscreen(pipelines.temporal, *temporalLayout, (*temporalTable)[turn],
                 {!hasHistory, opts.useMotion, opts.useClamp,
                  glm::floatBitsToUint(opts.weight)});
  cmd->endRenderPass();
}

void VgeExample::recordReference(uint32_t slot, uint32_t flags) {
  constexpr int count = kReferenceGrid * kReferenceGrid;
  for (int i = 0; i < count; i++) {
    const glm::vec2 inPixel{
        (i % kReferenceGrid + 0.5f) / kReferenceGrid - 0.5f,
        (i / kReferenceGrid + 0.5f) / kReferenceGrid - 0.5f};
    recordPlain(2.f * inPixel / glm::vec2{ubo.size}, flags);
    beginPass(i == 0 ? passes.firstSum : passes.sum, framebuffers.sum, extent,
              {kNothing});
    drawFullscreen(pipelines.add, *oneImageLayout, (*oneImage)[kPlain],
                   {count, 0, 0, 0});
    cmd->endRenderPass();
  }
  recordAverage(slot, kSum, 1, (flags & kFlagHdr) != 0);
}

// Memory apart from one picture and its depth
float VgeExample::megabytes(Method method) const {
  const float pixels = static_cast<float>(extent.width * extent.height);
  float bytes = 0.f;  // per pixel
  switch (method) {
    case Method::kSupersampling:
      bytes = 12.f * static_cast<float>(opts.grid * opts.grid);
      break;
    case Method::kMultisampling:
    case Method::kCoverage:
    case Method::kPrefilter:
      bytes = 12.f * static_cast<float>(opts.samples);
      break;
    case Method::kFxaa:
      bytes = 8.f;
      break;
    case Method::kMorphological:
      bytes = 8.f + 2.f + 4.f;
      break;
    case Method::kTemporal:
      bytes = 8.f + 4.f + 2.f * 8.f;
      break;
    case Method::kReference:
      bytes = 8.f + (sumFormat == kColorFormat ? 8.f : 16.f);
      break;
    default:
      break;
  }
  return bytes * pixels / (1024.f * 1024.f);
}

// ---------------------------------------------------------------------------
// Frame

void VgeExample::updateBuffers() {
  scene->update(time);
  glm::mat4 inverseView = camera.getInverseView();
  if (opts.sway) {
    inverseView =
        glm::translate(glm::mat4{1.f},
                       glm::vec3{0.35f * std::sin(0.9f * time), 0.f, 0.f}) *
        inverseView *
        glm::rotate(glm::mat4{1.f}, 0.05f * std::sin(0.7f * time),
                    glm::vec3{0.f, 1.f, 0.f});
  }
  const glm::mat4& projection = camera.getProjection();
  const glm::mat4 before = ubo.viewProjection;
  ubo.viewProjection = projection * glm::inverse(inverseView);
  ubo.previousViewProjection = hasView ? before : ubo.viewProjection;
  hasView = true;
  ubo.inverseView = inverseView;
  ubo.lens =
      glm::vec4(1.f / projection[0][0], 1.f / projection[1][1], kNear, kFar);
  ubo.size = glm::vec4(static_cast<float>(extent.width),
                       static_cast<float>(extent.height), 0.f, 0.f);
  std::memcpy(uniformBuffers[currentFrameIndex]->getMappedData(), &ubo,
              sizeof(ubo));
  assert(scene->objects.size() <= Scene::kMaxObjects);
  std::memcpy(objectBuffers[currentFrameIndex]->getMappedData(),
              scene->objects.data(),
              scene->objects.size() * sizeof(SceneObject));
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
  hasHistory = first() == Method::kTemporal ||
               (comparing() && second() == Method::kTemporal);
  drawn++;
}

void VgeExample::recordCommands() {
  cmd = &drawCmdBuffers[currentFrameIndex];
  cmd->begin({});
  timer->begin(*cmd, currentFrameIndex);
  if (counter) counter->begin(*cmd, currentFrameIndex);
  recordMethod(first(), 0);
  if (counter) counter->end(*cmd);
  timer->mark(*cmd);
  if (comparing()) recordMethod(second(), 1);
  timer->mark(*cmd);
  if (comparing()) compare->measure(*cmd, currentFrameIndex);

  beginPass(renderPass, frameBuffers[currentImageIndex], extent,
            {kNothing, kFarAway});
  compare->draw(*cmd, opts.picture);
  drawUI(*cmd);
  cmd->endRenderPass();
  cmd->end();
}

void VgeExample::renderLoopEnding() {
  if (!maxFrames) return;
  std::cout << "GPU: " << kNames[opts.step - 1] << " " << timer->undisturbed(0)
            << " ms, " << megabytes(first()) << " MB";
  if (comparing()) {
    std::cout << ", error " << compare->error().mean << ", flicker "
              << compare->error().flicker << " against "
              << kNames[static_cast<int>(second()) - 1];
  }
  if (counter) std::cout << counter->work();
  std::cout << std::endl;
}

void VgeExample::onUpdateUIOverlay() {
  ImGui::SetWindowSize(ImVec2(420.f, 480.f), ImGuiCond_FirstUseEver);
  const int count = static_cast<int>(kNames.size());
  int stepIndex = opts.step - 1;
  if (ImGui::Combo("step", &stepIndex, kNames.data(), count)) {
    opts.step = stepIndex + 1;
    timer->reset();
  }
  if (timer->milliseconds(0) > 0.f)  // the web version has no timers
    ImGui::Text("GPU: %.3f ms with the scene", timer->milliseconds(0));
  ImGui::Text("%.1f MB more than without", megabytes(first()));
  ImGui::Separator();

  const auto chooseSamples = [&] {
#ifndef __EMSCRIPTEN__  // where there are only 4
    int index = opts.samples == 2 ? 0 : opts.samples == 4 ? 1 : 2;
    if (ImGui::Combo("samples", &index,
                     "2\0"
                     "4\0"
                     "8\0")) {
      opts.samples = 2 << index;
      restart = true;
    }
#endif
    ImGui::Checkbox("tone mapping after the average", &opts.hdrResolve);
    ImGui::Checkbox("show triangles that cover a part of a pixel",
                    &opts.showEdges);
  };
  switch (first()) {
    case Method::kSupersampling: {
      int index = opts.grid - 2;
      if (ImGui::Combo("samples", &index,
                       "2 x 2\0"
                       "3 x 3\0"
                       "4 x 4\0")) {
        opts.grid = index + 2;
        restart = true;
      }
      ImGui::Checkbox("tone mapping after the average", &opts.hdrResolve);
      break;
    }
    case Method::kMultisampling:
      chooseSamples();
      ImGui::Checkbox("shader for every sample", &opts.sampleShading);
      break;
    case Method::kCoverage:
      chooseSamples();
      ImGui::Checkbox("other samples for every triangle", &opts.randomMask);
      break;
    case Method::kPrefilter:
      chooseSamples();
      break;
    case Method::kFxaa:
    case Method::kMorphological:
      ImGui::Checkbox("show edges", &opts.showEdges);
      break;
    case Method::kTemporal:
      ImGui::Checkbox("another place for every frame", &opts.jitter);
      ImGui::Checkbox("follow what moves", &opts.useMotion);
      ImGui::Checkbox("throw away old colors that do not fit", &opts.useClamp);
      ImGui::SliderFloat("weight of a new frame", &opts.weight, 0.02f, 1.f);
      break;
    default:
      break;
  }
  if (first() != Method::kPrefilter && first() != Method::kReference)
    ImGui::Checkbox("filter patterns in the shader", &opts.prefilter);
  ImGui::Checkbox("move the camera", &opts.sway);
  ImGui::Checkbox("stop the time", &opts.paused);
  if (restart) opts.time = time;
  ImGui::Separator();

  vgeu::PictureCompare::drawUI(opts.picture,
                               kNames[static_cast<int>(second()) - 1]);
  if (comparing()) {
    int other = static_cast<int>(second()) - 1;
    if (ImGui::Combo("other method", &other, kNames.data(), count))
      opts.second = other + 1;
#ifndef __EMSCRIPTEN__
    ImGui::Text("difference %.2f of 255, flicker %.2f", compare->error().mean,
                compare->error().flicker);
#endif
  }
}

}  // namespace vge

VULKAN_EXAMPLE_MAIN()
