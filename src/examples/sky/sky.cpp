#include "sky.hpp"

#include "korean_font.hpp"

// std
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <functional>
#include <future>
#include <iostream>
#include <limits>

namespace vge {
namespace {

constexpr vk::Format kFormat = vk::Format::eR16G16B16A16Sfloat;
constexpr uint32_t kShapeSize = 128, kDetailSize = 32;
// As in light.glsl
constexpr vk::Extent3D kGridSize{128, 128, 48};
constexpr uint32_t kGridTurns = 16;
constexpr vk::Extent2D kTransmittanceSize{256, 64}, kManySize{32, 32},
    kSkyViewSize{256, 192}, kAmbientSize{2, 1};
constexpr float kDegree = glm::radians(1.f);
constexpr float kHurry = 8.f;
// Clouds are calm at the normal speed, so they gain this much more.
constexpr float kCloudHurry = 4.f;
// As in frame.glsl: distance from the middle of the picture for an angle
constexpr float kBend = 0.9f;
float distanceOf(float angle) { return std::tan(kBend * angle) / kBend; }
float angleOf(float distance) { return std::atan(kBend * distance) / kBend; }

glm::vec2 windTowards(float from) {
  // x: north, y: west. Wind from the west goes to the east.
  return -glm::vec2(std::cos(from * kDegree), -std::sin(from * kDegree));
}

const char* compass(float yaw) {
  static const std::array<const char*, 8> names{"W", "NW", "N", "NE",
                                                "E", "SE", "S", "SW"};
  const int i = static_cast<int>(std::lround(yaw / 45.f)) % 8;
  return names[(i + 8) % 8];
}

}  // namespace

VgeExample::VgeExample() : VgeBase() { title = "Sky"; }
VgeExample::~VgeExample() {}

void VgeExample::setupCommandLineParser(CLI::App& app) {
  VgeBase::setupCommandLineParser(app);
  std::vector<std::string> names;
  for (const Preset& p : presets()) names.push_back(p.name);
  app.add_option("--preset", opts.preset, "State of the sky at the start")
      ->check(CLI::IsMember(names))
      ->capture_default_str();
  app.add_option("--wander", opts.wander,
                 "The weather goes on to the next state by itself")
      ->capture_default_str();
  app.add_option("--hold", opts.hold, "Seconds between two changes")
      ->check(CLI::Range(5.f, 3600.f));
  app.add_option("--transition", opts.transition,
                 "Seconds until most of a change is done")
      ->check(CLI::Range(0.5f, 600.f));
  app.add_option("--time", opts.hour, "Time of the day at the start, 0 to 24")
      ->check(CLI::Range(0.f, 24.f));
  app.add_option("--sun-speed", opts.sunSpeed,
                 "Minutes of the day in one second")
      ->check(CLI::Range(0.f, 120.f));
  app.add_option("--cloud-speed", opts.cloudSpeed,
                 "How much faster than real the clouds change")
      ->check(CLI::Range(0.f, 400.f));
  app.add_option("--cloud-time", opts.cloudTime,
                 "Another number is another arrangement of the clouds");
  app.add_option("--latitude", opts.latitude, "Degrees, north is positive")
      ->check(CLI::Range(-89.f, 89.f));
  app.add_option("--day", opts.day, "Of the year")
      ->check(CLI::Range(1.f, 365.f));
  app.add_option("--droplet", opts.droplet,
                 "Diameter of the droplets in micrometers")
      ->check(CLI::Range(3.f, 40.f));
  app.add_option("--exposure", opts.exposure, "Brightness of the picture")
      ->check(CLI::Range(0.05f, 20.f));
  app.add_option("--blow", opts.blow,
                 "A stroke of wind at the start: from x y to x y, 0 to 1")
      ->expected(4);
  app.add_option("--pick", opts.pick,
                 "Print the names of what is at a place: x y, 0 to 1")
      ->expected(2);
  app.add_option("--show", opts.show,
                 "Rare guests that are in the sky at the start")
      ->check(CLI::IsMember({"plane", "hole", "lightning"}));
  app.add_flag("--dome", opts.dome, "The whole sky in a circle, north on top");
  app.add_option("--follow", opts.follow,
                 "The view follows the sun, and the moon at night. Default "
                 "unless --yaw or --pitch is given");
  app.add_option("--yaw", opts.yaw,
                 "Direction of the view: 0 west, 90 north, 180 east");
  app.add_option("--pitch", opts.pitch, "Degrees above the horizon")
      ->check(CLI::Range(-85.f, 85.f));
  app.add_option("--fov", opts.fov, "Vertical angle of view in degrees")
      ->check(CLI::Range(10.f, 130.f));
  app.add_option("--turn", opts.turn, "The view turns, degrees per second");
  app.add_option("--scale", opts.scale,
                 "The clouds of a frame have 1/1, 1/2 or 1/4 of the width. "
                 "Default: 1, or 4 if the GPU is a part of the CPU")
      ->check(CLI::IsMember({1, 2, 4}));
  app.add_option("--rough", opts.rough,
                 "1 and 2: fewer and larger steps along the rays. 3: half the "
                 "pixels, too")
      ->check(CLI::Range(0, 3));
  app.add_option("--light-grid", opts.lightGrid,
                 "0: every step of a ray walks to the sun itself. Slow, to "
                 "compare with")
      ->capture_default_str();
  app.add_option("--pixels", opts.pixels,
                 "Millions of pixels of the clouds at --scale 4, a larger "
                 "window stretches them")
      ->check(CLI::Range(0.1f, 100.f));
  app.add_option(
         "--auto-quality", opts.autoQuality,
         "Goes to --scale 4, then --rough 1 to 3, when the frames take "
         "too long. Default without --scale");
  app.add_option("--steps", opts.steps, "At most for each pixel")
      ->check(CLI::Range(16, 512));
  app.add_option("--map", opts.map, "Pixels of the map of the weather")
      ->check(CLI::Range(128, 2048));
  app.add_flag("--paused", opts.paused, "Nothing changes");
  app.add_flag("--check-optics", opts.checkOptics,
               "Print properties of the phase functions");
}

void VgeExample::setOptions(const std::optional<Options>& options) {
  if (options) opts = *options;
  preset = std::max(presetOf(opts.preset), 0);
  late = weather = target = presets()[preset].weather;
}

void VgeExample::prepare() {
  VgeBase::prepare();
  chooseQuality();
  const VmaAllocator allocator = globalAllocator->getAllocator();
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    uniformBuffers.push_back(vgeu::createMappedBuffer(
        allocator, sizeof(FrameUbo), vk::BufferUsageFlagBits::eUniformBuffer));
    phaseBuffers.push_back(vgeu::createMappedBuffer(
        allocator, 3 * optics::kAngles * sizeof(glm::vec4),
        vk::BufferUsageFlagBits::eStorageBuffer));
    answerBuffers.push_back(vgeu::createMappedBuffer(
        allocator, sizeof(Answer), vk::BufferUsageFlagBits::eStorageBuffer));
    const Answer none;
    std::memcpy(answerBuffers.back()->getMappedData(), &none, sizeof(none));
  }
#ifdef __EMSCRIPTEN__
  phases[1] = optics::crystals();
  phases[2] = optics::rain();
  updateOptics();
#else
  auto crystals = std::async(std::launch::async, optics::crystals);
  auto rain = std::async(std::launch::async, optics::rain);
  phases[0] = optics::droplets(opts.droplet);
  phases[1] = crystals.get();
  phases[2] = rain.get();
  checkOptics();
#endif

  vk::SamplerCreateInfo samplerCI;
  samplerCI.magFilter = samplerCI.minFilter = vk::Filter::eLinear;
  samplerCI.addressModeU = samplerCI.addressModeV = samplerCI.addressModeW =
      vk::SamplerAddressMode::eClampToEdge;
  linear = vk::raii::Sampler(device, samplerCI);
  samplerCI.addressModeU = samplerCI.addressModeV = samplerCI.addressModeW =
      vk::SamplerAddressMode::eRepeat;
  repeating = vk::raii::Sampler(device, samplerCI);
  gpuTimer = std::make_unique<vgeu::GpuTimer>(physicalDevice, device,
                                              MAX_CONCURRENT_FRAMES, 3);
  createNoise();
  createPasses();
  windowResized();
  createPipelines();
  prepared = true;
}

void VgeExample::updateOptics() {
  phases[0] = optics::droplets(opts.droplet);
  checkOptics();
}

// The tables are new.
void VgeExample::checkOptics() {
  phaseUploads = MAX_CONCURRENT_FRAMES;
  if (!opts.checkOptics) return;
  static const std::array<const char*, 3> names{"droplets", "crystals", "rain"};
  for (size_t i = 0; i < phases.size(); i++) {
    const glm::vec3 sum = optics::integral(phases[i]);
    const glm::vec3 g = optics::asymmetry(phases[i]);
    // Brightest angle within a range, by color
    const auto peak = [&](float from, float to) {
      glm::vec3 best{0.f}, at{0.f};
      for (int k = 0; k < optics::kAngles; k++) {
        const float angle = optics::angleOf(k) / kDegree;
        if (angle < from || angle > to) continue;
        for (int c = 0; c < 3; c++)
          if (phases[i][k][c] > best[c]) {
            best[c] = phases[i][k][c];
            at[c] = angle;
          }
      }
      return at;
    };
    const auto print = [](const char* what, const glm::vec3& v) {
      std::cout << ", " << what << " " << v.x << " " << v.y << " " << v.z;
    };
    std::cout << names[i];
    print("integral", sum);
    print("mean cosine", g);
    if (i == 0) print("fogbow", peak(120.f, 165.f));
    if (i == 1) print("halo", peak(18.f, 30.f));
    if (i == 2) {
      print("rainbow", peak(134.f, 145.f));
      print("second", peak(118.f, 131.f));
    }
    std::cout << std::endl;
  }
}

// ---------------------------------------------------------------------------
// Resources

void VgeExample::createNoise() {
  const auto usage =
      vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eStorage;
  const auto create = [&](uint32_t size) {
    return std::make_unique<vgeu::VgeuImage>(
        device, globalAllocator->getAllocator(), vk::Format::eR8G8B8A8Unorm,
        vk::Extent3D(size, size, size), usage);
  };
  shapeNoise = create(kShapeSize);
  detailNoise = create(kDetailSize);

  lightGrid = std::make_unique<vgeu::VgeuImage>(
      device, globalAllocator->getAllocator(), kFormat, kGridSize, usage);

  vgeu::DescriptorTable table(
      device,
      {{vk::DescriptorType::eStorageImage, vk::ShaderStageFlagBits::eCompute}},
      2);
  const vk::raii::PipelineLayout layout =
      vgeu::createPipelineLayout(device, {table.layout()});
  const std::string shaders = getShadersPath() + "/sky/";
  const std::array<vk::raii::Pipeline, 2> computes{
      vgeu::createComputePipeline(device, pipelineCache,
                                  shaders + "shape_noise.comp.spv", *layout),
      vgeu::createComputePipeline(device, pipelineCache,
                                  shaders + "detail_noise.comp.spv", *layout)};
  const std::array<vgeu::VgeuImage*, 2> images{shapeNoise.get(),
                                               detailNoise.get()};
  const std::array<uint32_t, 2> sizes{kShapeSize, kDetailSize};
  for (uint32_t i = 0; i < 2; i++)
    table.write(
        i, 0,
        images[i]->descriptorImageInfo(nullptr, vk::ImageLayout::eGeneral));
  vgeu::oneTimeSubmit(
      device, commandPool, queue, [&](const vk::raii::CommandBuffer& once) {
        const auto change =
            [&](uint32_t i, vk::ImageLayout from, vk::ImageLayout to,
                vk::PipelineStageFlags srcStage, vk::AccessFlags srcAccess,
                vk::PipelineStageFlags dstStage, vk::AccessFlags dstAccess) {
              once.pipelineBarrier(
                  srcStage, dstStage, {}, nullptr, nullptr,
                  vk::ImageMemoryBarrier(
                      srcAccess, dstAccess, from, to, VK_QUEUE_FAMILY_IGNORED,
                      VK_QUEUE_FAMILY_IGNORED, images[i]->getImage(),
                      {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}));
            };
        // It is written again and again, so it stays in this layout.
        once.pipelineBarrier(
            vk::PipelineStageFlagBits::eTopOfPipe,
            vk::PipelineStageFlagBits::eComputeShader, {}, nullptr, nullptr,
            vk::ImageMemoryBarrier(
                {}, vk::AccessFlagBits::eShaderWrite,
                vk::ImageLayout::eUndefined, vk::ImageLayout::eGeneral,
                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                lightGrid->getImage(),
                {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}));
        const auto compute = vk::PipelineBindPoint::eCompute;
        for (uint32_t i = 0; i < 2; i++) {
          change(i, vk::ImageLayout::eUndefined, vk::ImageLayout::eGeneral,
                 vk::PipelineStageFlagBits::eTopOfPipe, {},
                 vk::PipelineStageFlagBits::eComputeShader,
                 vk::AccessFlagBits::eShaderWrite);
          once.bindPipeline(compute, *computes[i]);
          once.bindDescriptorSets(compute, *layout, 0, table[i], nullptr);
          once.dispatch(sizes[i] / 4, sizes[i] / 4, sizes[i] / 4);
          change(i, vk::ImageLayout::eGeneral,
                 vk::ImageLayout::eShaderReadOnlyOptimal,
                 vk::PipelineStageFlagBits::eComputeShader,
                 vk::AccessFlagBits::eShaderWrite,
                 vk::PipelineStageFlagBits::eFragmentShader |
                     vk::PipelineStageFlagBits::eComputeShader,
                 vk::AccessFlagBits::eShaderRead);
        }
      });
}

void VgeExample::createPasses() {
  using Type = vk::DescriptorType;
  const auto fragment = vk::ShaderStageFlagBits::eFragment;
  const auto compute = vk::ShaderStageFlagBits::eCompute;
  onePass = vgeu::createOffscreenPass(device, {{kFormat}});
  twoPass = vgeu::createOffscreenPass(device, {{kFormat}, {kFormat}});

  frameTable = std::make_unique<vgeu::DescriptorTable>(
      device,
      std::vector<vgeu::Binding>{{Type::eUniformBuffer, fragment | compute},
                                 {Type::eStorageBuffer, fragment | compute}},
      MAX_CONCURRENT_FRAMES);
  answerTable = std::make_unique<vgeu::DescriptorTable>(
      device, std::vector<vgeu::Binding>{{Type::eStorageBuffer, compute}},
      MAX_CONCURRENT_FRAMES);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    frameTable->write(i, 0, uniformBuffers[i]->descriptorInfo());
    frameTable->write(i, 1, phaseBuffers[i]->descriptorInfo());
    answerTable->write(i, 0, answerBuffers[i]->descriptorInfo());
  }
  const auto images = [&](uint32_t count, uint32_t sets = 1,
                          vk::ShaderStageFlags stages =
                              vk::ShaderStageFlagBits::eFragment) {
    return std::make_unique<vgeu::DescriptorTable>(
        device,
        std::vector<vgeu::Binding>(count,
                                   {Type::eCombinedImageSampler, stages}),
        sets);
  };
  oneImage = images(1);
  skyImages = images(2);
  ambientImages = images(2);
  cloudImages = images(8, 1, fragment | compute);
  std::vector<vgeu::Binding> forGrid(7, {Type::eCombinedImageSampler, compute});
  forGrid.push_back({Type::eStorageImage, compute});
  gridImages = std::make_unique<vgeu::DescriptorTable>(device, forGrid, 1);
  temporalImages = images(3, 2);
  composeImages = images(9, 2);
  layouts.none = vgeu::createPipelineLayout(device, {frameTable->layout()});
  const auto layout = [&](const Table& table) {
    return vgeu::createPipelineLayout(device,
                                      {frameTable->layout(), table->layout()});
  };
  layouts.one = layout(oneImage);
  layouts.two = layout(skyImages);
  layouts.clouds = layout(cloudImages);
  layouts.grid = layout(gridImages);
  layouts.temporal = layout(temporalImages);
  layouts.compose = layout(composeImages);
  layouts.pick = vgeu::createPipelineLayout(
      device,
      {frameTable->layout(), cloudImages->layout(), answerTable->layout()});
}

void VgeExample::createTargets() {
  extent = swapChainData->swapChainExtent;
  const auto create = [&](vk::Extent2D size, bool two = false) {
    Target target;
    const VmaAllocator allocator = globalAllocator->getAllocator();
    target.extent = size;
    target.image = vgeu::createTarget(device, allocator, kFormat, size);
    std::vector<const vgeu::VgeuImage*> images{target.image.get()};
    if (two) {
      target.second = vgeu::createTarget(device, allocator, kFormat, size);
      images.push_back(target.second.get());
    }
    target.framebuffer =
        vgeu::createFramebuffer(device, two ? twoPass : onePass, images, size);
    return target;
  };
  if (!transmittance.image) {
    transmittance = create(kTransmittanceSize);
    many = create(kManySize);
    skyView = create(kSkyViewSize);
    ambient = create(kAmbientSize);
    const auto size = static_cast<uint32_t>(opts.map);
    weatherMap = create({size, size}, true);
  }
  const auto scale = static_cast<uint32_t>(opts.scale);
  // Clouds are soft. The sky behind them and the hills keep all pixels.
  const float area = 1e-6f * static_cast<float>(extent.width * extent.height);
  const float pixels = opts.rough == 3 ? 0.5f * opts.pixels : opts.pixels;
  const float smaller =
      scale == 4 ? std::min(1.f, std::sqrt(pixels / area)) : 1.f;
  const auto reduced = [&](uint32_t pixels) {
    return std::max(
        static_cast<uint32_t>(static_cast<float>(pixels) * smaller), 1u);
  };
  canvas = vk::Extent2D(reduced(extent.width), reduced(extent.height));
  clouds = create(
      {(canvas.width + scale - 1) / scale, (canvas.height + scale - 1) / scale},
      true);
  for (Target& target : history) target = create(canvas);
}

void VgeExample::writeDescriptors() {
  const auto info = [&](const Image& image, const vk::raii::Sampler& sampler) {
    return image->descriptorImageInfo(*sampler,
                                      vk::ImageLayout::eShaderReadOnlyOptimal);
  };
  oneImage->write(0, 0, info(transmittance.image, linear));
  skyImages->write(0, 0, info(transmittance.image, linear));
  skyImages->write(0, 1, info(many.image, linear));
  ambientImages->write(0, 0, info(transmittance.image, linear));
  ambientImages->write(0, 1, info(skyView.image, linear));
  // Bindings 0 to 6 as in clouds.glsl
  for (vgeu::DescriptorTable* table :
       {cloudImages.get(), composeImages.get(), gridImages.get()}) {
    table->writeAll(0, info(transmittance.image, linear));
    table->writeAll(1, info(many.image, linear));
    table->writeAll(2, info(ambient.image, linear));
    table->writeAll(3, info(weatherMap.image, linear));
    table->writeAll(4, info(weatherMap.second, linear));
    table->writeAll(5, info(shapeNoise, repeating));
    table->writeAll(6, info(detailNoise, repeating));
  }
  const vk::ImageLayout general = vk::ImageLayout::eGeneral;
  cloudImages->write(0, 7, lightGrid->descriptorImageInfo(*linear, general));
  gridImages->write(0, 7, lightGrid->descriptorImageInfo(nullptr, general));
  composeImages->writeAll(7, info(skyView.image, linear));
  for (uint32_t i = 0; i < 2; i++) {
    composeImages->write(i, 8, info(history[i].image, linear));
    temporalImages->write(i, 0, info(clouds.image, linear));
    temporalImages->write(i, 1, info(clouds.second, linear));
    temporalImages->write(i, 2, info(history[1 - i].image, linear));
  }
}

void VgeExample::windowResized() {
  createTargets();
  writeDescriptors();
  hasHistory = false;
  // The first frame binds the other history before anything was drawn into it.
  vgeu::oneTimeSubmit(
      device, commandPool, queue, [&](const vk::raii::CommandBuffer& once) {
        const vk::ClearValue nothing{vk::ClearColorValue()};
        for (const Target& target : history) {
          once.beginRenderPass(vk::RenderPassBeginInfo(
                                   *onePass, *target.framebuffer,
                                   vk::Rect2D({0, 0}, target.extent), nothing),
                               vk::SubpassContents::eInline);
          once.endRenderPass();
        }
      });
}

void VgeExample::createPipelines() {
  // The first time the driver needs many seconds for the clouds. All pipelines
  // at once take only as long as the slowest one.
  std::vector<std::function<void()>> jobs;
  const auto create = [&](vk::raii::Pipeline& pipeline, const char* fragment,
                          const vk::raii::PipelineLayout& layout,
                          const vk::raii::RenderPass& pass,
                          uint32_t attachments = 1) {
    vgeu::GraphicsPipelineInfo info;
    info.vertexShader = getShadersPath() + "/common/fullscreen.vert.spv";
    info.depthTest = info.depthWrite = false;
    info.fragmentShader = getShadersPath() + "/sky/" + fragment;
    info.layout = *layout;
    info.renderPass = *pass;
    info.colorAttachments = attachments;
    jobs.push_back([this, &pipeline, info] {
      pipeline = vgeu::createGraphicsPipeline(device, pipelineCache, info);
    });
  };
  const auto compute = [&](vk::raii::Pipeline& pipeline, const char* shader,
                           const vk::raii::PipelineLayout& layout) {
    jobs.push_back([this, &pipeline, shader, &layout] {
      pipeline = vgeu::createComputePipeline(
          device, pipelineCache, getShadersPath() + "/sky/" + shader, *layout);
    });
  };
  create(pipelines.transmittance, "transmittance.frag.spv", layouts.none,
         onePass);
  create(pipelines.many, "many.frag.spv", layouts.one, onePass);
  create(pipelines.skyView, "sky_view.frag.spv", layouts.two, onePass);
  create(pipelines.ambient, "ambient.frag.spv", layouts.two, onePass);
  create(pipelines.weather, "weather.frag.spv", layouts.none, twoPass, 2);
  if (opts.lightGrid) {
    create(pipelines.clouds, "clouds.frag.spv", layouts.clouds, twoPass, 2);
    create(pipelines.rareClouds, "clouds_rare.frag.spv", layouts.clouds,
           twoPass, 2);
  } else {
    create(pipelines.rareClouds, "clouds_marched.frag.spv", layouts.clouds,
           twoPass, 2);
  }
  create(pipelines.temporal, "temporal.frag.spv", layouts.temporal, onePass);
  create(pipelines.compose, "compose.frag.spv", layouts.compose, renderPass);
  create(pipelines.composeSky, "compose_sky.frag.spv", layouts.compose,
         renderPass);
  compute(pipelines.pick, "pick.comp.spv", layouts.pick);
  if (opts.lightGrid) compute(pipelines.grid, "light.comp.spv", layouts.grid);
#ifdef __EMSCRIPTEN__
  for (const auto& job : jobs) job();
#else
  std::vector<std::future<void>> running;
  for (const auto& job : jobs)
    running.push_back(std::async(std::launch::async, job));
  for (std::future<void>& one : running) one.get();
#endif
}

// ---------------------------------------------------------------------------
// What changes with the time

// Without --scale: a GPU that shares its memory with the CPU starts where the
// frames are fast, all others with the best quality. A browser does not tell
// which one it has. Pictures without a window are the same on all of them.
void VgeExample::chooseQuality() {
#ifdef __EMSCRIPTEN__
  const int scale = 2;
#else
  const bool small = !headless && physicalDevice.getProperties().deviceType !=
                                      vk::PhysicalDeviceType::eDiscreteGpu;
  const int scale = small ? 4 : 1;
#endif
  if (!opts.autoQuality) opts.autoQuality = opts.scale == 0 && !headless;
  if (opts.scale == 0) opts.scale = scale;
  if (opts.steps == 0) opts.steps = scale == 1 ? 300 : 160;
  if (opts.map == 0) opts.map = scale == 1 ? 1024 : 512;
}

int VgeExample::quality() const {
  return opts.scale == 1 ? 0 : opts.scale == 2 ? 1 : 2 + opts.rough;
}

void VgeExample::setQuality(int level) {
  const int scale = 1 << std::min(level, 2), rough = std::max(level - 2, 0);
  scaleChanged |= scale != opts.scale || (rough == 3) != (opts.rough == 3);
  opts.scale = scale;
  opts.rough = rough;
  meanFrame = slowFor = fastFor = 0.f;
  gpuTimer->reset();
}

// Small GPUs should show 60 frames per second in every weather.
void VgeExample::updateQuality() {
  // A pause is not a slow frame: the page was hidden, or something was loaded.
  if (!*opts.autoQuality || frameTimer > 0.5f) return;
  meanFrame = meanFrame == 0.f ? frameTimer
                               : glm::mix(meanFrame, frameTimer, 0.1f);
  const float clouds = 1e-3f * gpuTimer->milliseconds(1);
  const float gpu = clouds + 1e-3f * (gpuTimer->milliseconds(0) +
                                      gpuTimer->milliseconds(2));
  // The time of the GPU, or in a browser that of the whole frame: with a
  // display of 60 Hz it is never shorter than 1/60 s, so there is no telling how
  // much faster it could be. There it has to be tried, now and then.
  const bool timed = gpu > 0.f;
  const float time = timed ? gpu : meanFrame;
  const int level = quality();
  slowFor = time > (timed ? 0.0155f : 0.0195f) ? slowFor + frameTimer : 0.f;
  // Back only to more steps and pixels, not to another --scale: that would be
  // seen. 1.4: what the clouds of the next level cost more at most
  const bool fast =
      level > 2 && (timed ? gpu + 0.4f * clouds < 0.0135f : time < 0.0182f);
  fastFor = fast ? fastFor + frameTimer : 0.f;
  int next = level;
  if (slowFor > 0.8f && level < 5) {
    next = level + 1;
    // Far too slow: the next levels would come anyway.
    if (level < 2 && time > 1.f / 35.f) next = time > 1.f / 15.f ? 3 : 2;
    // It was not fast enough for that after all: wait longer next time.
    if (wentUp) patience = std::min(2.f * patience, 120.f);
    wentUp = false;
  } else if (fastFor > (timed ? patience : 5.f * patience)) {
    next = level - 1;
    wentUp = true;
  }
  if (next == level) return;
  setQuality(next);
  std::cout << "Now --scale " << opts.scale << " --rough " << opts.rough
            << std::endl;
}

// The light of the clear sky and the map of the weather hardly change from one
// frame to the next. Below the best quality each has its turn in four frames.
bool VgeExample::due(uint32_t turn) const {
  return opts.scale == 1 || drawn == 0 || drawn % 4 == turn;
}

void VgeExample::updateView() {
  glm::vec3& rotation = viewerTransform.rotation;
  // Here, because the render loop starts with the pose of the camera.
  if (drawn == 0) {
    follow = opts.follow.value_or(!opts.yaw && !opts.pitch);
    lastLight = lightDirection();
    rotation = follow ? glm::vec3(lastLight, 0.f)
                      : glm::vec3(34.f * kDegree, 0.f, 0.f);
    if (opts.pitch) rotation.x = *opts.pitch * kDegree;
    if (opts.yaw) rotation.y = *opts.yaw * kDegree;
    wantedFov = opts.fov;
    lastView = glm::vec2(rotation);
  }
  // The arrow keys have turned the view since the last frame.
  // They also keep the yaw between 0 and 360 degrees: that is no turn.
  const float yawed =
      std::remainder(rotation.y - lastView.y, glm::two_pi<float>());
  if (std::abs(rotation.x - lastView.x) + std::abs(yawed) > 1e-5f)
    follow = false;
  const float zoom = opts.fov / static_cast<float>(extent.height) * kDegree;
  blowing = opts.blow.size() == 4 && blown < 1.f && drawn > 0;
  if (opts.blow.size() == 4 && blown < 1.f) {
    const glm::vec2 from{opts.blow[0], opts.blow[1]};
    const glm::vec2 to{opts.blow[2], opts.blow[3]};
    stroke = glm::mix(from, to, blown) * glm::vec2(width, height);
    blown += frameTimer;  // one second long
  }
  const bool overUI = settings.overlay && ImGui::GetIO().WantCaptureMouse;
  const bool pressed = mouseData.left || mouseData.right || mouseData.middle;
  const float dt = std::min(frameTimer, 0.1f);
  dragging = pressed && (dragging || !overUI);
  const glm::vec2 way =
      dragging && wasDragging ? mouseData.mousePos - lastMouse : glm::vec2{0.f};
  wasDragging = dragging;
  lastMouse = mouseData.mousePos;
  if (dragging && mouseData.left) {
    // What is under the mouse stays there; let go, and the view glides on.
    const glm::vec2 turned{way.y * zoom, -way.x * zoom};
    rotation += glm::vec3(turned, 0.f);
    if (dt > 0.f) glide = glm::mix(glide, turned / dt, 0.3f);
    // Whoever turns the view wants to look there. A click alone does not turn.
    dragged += glm::length(way);
    if (dragged > 3.f) follow = false;
  } else {
    dragged = 0.f;
    rotation += glm::vec3(glide * dt, 0.f);
    glide *= std::exp(-4.f * dt);
  }
  // Wheel: angle of view
  const float closer = settings.overlay && ImGui::GetIO().WantCaptureMouse
                           ? 0.f
                           : mouseData.wheel * 0.1f;
  wantedFov = std::clamp(wantedFov * std::exp(-closer), 10.f, 130.f);
  opts.fov += (wantedFov - opts.fov) * (1.f - std::exp(-10.f * dt));
  updateGusts(dt);
  ask();
  const bool faster = dragging && mouseData.middle;
  hurry = glm::mix(hurry, faster ? kHurry : 1.f, 1.f - std::exp(-2.f * dt));
  // The view goes along with the sun, from wherever it is now.
  if (follow) {
    const glm::vec2 light = lightDirection();
    const auto way = [](glm::vec2 from, glm::vec2 to) {
      return glm::vec2(to.x - from.x,
                       std::remainder(to.y - from.y, glm::two_pi<float>()));
    };
    const glm::vec2 left = way(glm::vec2(rotation), light);
    // The light itself moves, but from the sun to the moon it is a jump.
    glm::vec2 drift = way(lastLight, light);
    drift = dt > 0.f && glm::length(drift) < 5.f * kDegree ? drift / dt
                                                           : glm::vec2{0.f};
    lastLight = light;
    // Starts and ends softly: with a gain of a quarter of the rate, the view
    // comes to rest without swinging past the light.
    if (glm::length(left) < 0.5f * kDegree) comingBack = false;
    const float rate = comingBack ? 2.f : 0.8f;
    glm::vec2 wanted = left * (0.25f * rate);
    const float fastest =
        (comingBack ? 40.f : 12.f) * kDegree * std::sqrt(hurry);
    const float l = glm::length(wanted);
    if (l > 0.f) wanted *= fastest * std::tanh(l / fastest) / l;
    followSpeed =
        glm::mix(followSpeed, wanted + drift, 1.f - std::exp(-rate * dt));
    rotation += glm::vec3(followSpeed * dt, 0.f);
  } else {
    lastLight = lightDirection();
    followSpeed = glm::vec2{0.f};
    comingBack = true;
  }
  rotation.x = std::clamp(rotation.x, -1.5f, 1.5f);
  rotation.y += opts.turn * kDegree * frameTimer;
  lastView = glm::vec2(rotation);
}

// Pitch and yaw that show the sun, or the moon after dusk, over a little land
glm::vec2 VgeExample::lightDirection() const {
  const SunPosition sun = sunAt(opts.hour, opts.latitude, opts.day);
  // The last glow is over, and the full moon is up on the other side.
  const bool night = sun.elevation < -5.f * kDegree;
  const float yaw = night ? std::atan2(-sun.north, -sun.west)
                          : std::atan2(sun.north, sun.west);
  const float up = std::max(night ? -sun.elevation : sun.elevation, 0.f);
  // The land takes about an eighth of the picture while the sun is low.
  const float low =
      angleOf(0.76f * distanceOf(0.5f * std::min(opts.fov, 90.f) * kDegree));
  // A narrow view has to look higher, or it would lose the light.
  return {std::max(low + 0.12f * up, up - 0.36f * opts.fov * kDegree), yaw};
}

glm::vec3 VgeExample::directionUnder(glm::vec2 mouse) const {
  const glm::vec2 ndc = mouse / glm::vec2(width, height) * 2.f - 1.f;
  glm::vec3 d;
  if (opts.dome) {
    const glm::vec2 p = ndc * glm::vec2(ubo.lens);
    const float r = std::min(glm::length(p), 1.f);
    const glm::vec2 to = r > 1e-4f ? glm::normalize(p) : glm::vec2{0.f};
    const float angle = r * glm::half_pi<float>();
    d = {-to.y * std::sin(angle), std::cos(angle), to.x * std::sin(angle)};
  } else {
    const glm::vec2 p = ndc * glm::vec2(ubo.lens);
    const float r = glm::length(p), angle = angleOf(r);
    const glm::vec2 side = r > 1e-6f ? p / r * std::sin(angle) : glm::vec2{0.f};
    d = glm::mat3(ubo.view) * glm::vec3(side, std::cos(angle));
  }
  return glm::normalize(d);
}

// The place in the sky under the mouse, on a layer with the height 1 over the
// viewer. Near the horizon it would be very far away.
glm::vec2 VgeExample::placeUnder(glm::vec2 mouse) const {
  const glm::vec3 d = directionUnder(mouse);
  return glm::vec2(d.x, d.z) / std::max(d.y, 0.1f);
}

void VgeExample::ask() {
  sinceAnswer += std::min(frameTimer, 0.1f);
  glm::vec2 at{0.f};
  const bool overUI = settings.overlay && ImGui::GetIO().WantCaptureMouse;
  if ((dragging && mouseData.right) || (mouseData.rightClicked && !overUI)) {
    at = mouseData.mousePos;
  } else if (opts.pick.size() == 2 && drawn > 0) {
    at = glm::vec2(opts.pick[0], opts.pick[1]) * glm::vec2(width, height);
  } else {
    asking = false;
    return;
  }
  // While the button is held, the next question waits for the last answer.
  const bool again =
      !asking || (question.answered == question.number && at != question.at);
  const bool always = opts.pick.size() == 2 && drawn % 4 == 0;
  asking = true;
  if (!again && !always) return;
  question.at = at;
  question.direction = directionUnder(at);
  question.number++;
}

void VgeExample::readAnswer() {
  // Of the frame that has just ended; on the web it takes a few frames more.
  Answer read;
  std::memcpy(&read, answerBuffers[currentFrameIndex]->getMappedData(),
              sizeof(read));
  const int number = static_cast<int>(read.more.w);
  if (number <= question.answered) return;
  question.answered = number;
  answer = read;
  names = identify(question.direction, ubo, state, answer);
  sinceAnswer = 0.f;
}

void VgeExample::updateGusts(float dt) {
  const auto sizeAt = [](glm::vec2 at) {  // as in pushed() of frame.glsl
    return 0.3f * std::pow(1.f + glm::dot(at, at), 0.75f);
  };
  if (blowing) {
    const glm::vec2 now = placeUnder(stroke);
    if (!wasBlowing) lastPlace = now;
    const glm::vec2 way = now - lastPlace;
    if (glm::length(way) > 1e-5f) {
      // A long stroke is a row of gusts.
      if (!wasBlowing || gusts.empty() ||
          glm::length(now - gusts.back().at - gusts.back().way) >
              0.7f * sizeAt(gusts.back().at)) {
        if (gusts.size() == ubo.gusts.size()) gusts.erase(gusts.begin());
        gusts.push_back({now, glm::vec2{0.f}, glm::vec2{0.f}});
      }
      Gust& gust = gusts.back();
      // It goes on a little by itself. Further would fold the clouds.
      gust.wanted += way * 1.3f;
      const float most = 0.75f * sizeAt(gust.at), l = glm::length(gust.wanted);
      if (l > most) gust.wanted *= most / l;
      if (trail.size() < 200) trail.push_back({stroke, 1.f, true});
    }
    lastPlace = now;
  } else if (wasBlowing && !trail.empty()) {
    trail.back().goesOn = false;
  }
  wasBlowing = blowing;

  // Gusts drift with the layer that stands out, and calm down.
  const bool low =
      ubo.mainLayer.x >= std::max(ubo.mainLayer.y, ubo.mainLayer.z);
  const bool mid = !low && ubo.mainLayer.y >= ubo.mainLayer.z;
  const glm::vec4& moved = low   ? ubo.lowMoved
                           : mid ? ubo.midMoved
                                 : ubo.highMoved;
  const float layer = low   ? ubo.low.x + 0.6f
                      : mid ? ubo.mid.x + 0.9f
                            : ubo.high.x + 1.5f;
  for (Gust& gust : gusts) {
    gust.at -= glm::vec2(moved.z, moved.w) / std::max(layer, 1.f);
    gust.wanted *= std::exp(-0.05f * dt);
    gust.way = glm::mix(gust.way, gust.wanted, 1.f - std::exp(-3.f * dt));
  }
  const auto calmed = [&](const Gust& gust) {
    return glm::length(gust.wanted) < 0.01f * sizeAt(gust.at) &&
           glm::length(gust.way) < 0.01f * sizeAt(gust.at);
  };
  gusts.erase(std::remove_if(gusts.begin(), gusts.end(), calmed), gusts.end());
  for (TrailPoint& point : trail) point.light -= 1.1f * dt;
  const auto faded = [](const TrailPoint& p) { return p.light <= 0.f; };
  trail.erase(std::remove_if(trail.begin(), trail.end(), faded), trail.end());
}

void VgeExample::updateSky(float dt) {
  dt *= hurry;
  if (opts.wander) {
    sinceChange += dt;
    if (sinceChange > opts.hold) {
      sinceChange = 0.f;
      preset = (preset + 1) % static_cast<int>(presets().size());
      target = presets()[preset].weather;
    }
  }
  weather = mix(weather, target, 1.f - std::exp(-2.5f * dt / opts.transition));
  late = mix(late, weather, 1.f - std::exp(-2.5f * dt / opts.transition));
  state = cloudsOf(weather);

  // Nights are short.
  const float night = glm::smoothstep(-8.f, -14.f, sunElevation / kDegree);
  opts.hour += dt * opts.sunSpeed / 60.f * (1.f + 4.f * night);
  if (opts.hour >= 24.f) {
    opts.hour -= 24.f;
    opts.day = opts.day >= 365.f ? 1.f : opts.day + 1.f;
  }

  const float more = glm::mix(1.f, kCloudHurry, (hurry - 1.f) / (kHurry - 1.f));
  const float cloudDt = dt * more * opts.cloudSpeed;
  opts.cloudTime += cloudDt;
  // Higher up the wind is stronger and comes from further right (Ekman).
  const float kilometers = weather.wind * cloudDt / 1000.f;
  const auto move = [&](glm::vec2& way, glm::vec4& moved, float speed,
                        float turned) {
    const glm::vec2 step =
        -windTowards(weather.windFrom + turned) * kilometers * speed;
    way += step;
    moved = glm::vec4(way, step);
  };
  move(lowWay, ubo.lowMoved, 1.f, 0.f);
  move(midWay, ubo.midMoved, 1.f + 0.9f * weather.shear, 15.f);
  move(highWay, ubo.highMoved, 1.f + 2.6f * weather.shear, 30.f);
  updateGuests(dt, dt * more);
}

// Things that come now and then, at a place that the viewer looks at
void VgeExample::updateGuests(float dt, float airDt) {
  const auto between = [&](float from, float to) {
    return std::uniform_real_distribution<float>(from, to)(random);
  };
  const auto asked = [&](const char* name) {
    return drawn == 0 && std::find(opts.show.begin(), opts.show.end(), name) !=
                             opts.show.end();
  };
  const float yaw = viewerTransform.rotation.y;
  const auto placeAt = [&](float height, float turned, float up) {
    const float far = height / std::tan(up * kDegree);
    const float a = yaw + turned * kDegree;
    return glm::vec2(std::sin(a), std::cos(a)) * far;
  };
  constexpr float kPlaneHeight = 10.2f, kPlaneSpeed = 0.9f;  // km, km/s

  Guests& g = guests;
  if (g.plane < 0.f) g.nextPlane -= dt;
  if (asked("plane") || (g.plane < 0.f && g.nextPlane < 0.f)) {
    // The line passes in front of the viewer, more or less from side to side.
    const glm::vec2 nearest =
        placeAt(kPlaneHeight, between(-22.f, 22.f), between(28.f, 46.f));
    const float turn = yaw +
                       (between(0.f, 1.f) < 0.5f ? 90.f : -90.f) * kDegree +
                       between(-38.f, 38.f) * kDegree;
    g.planeWay = {std::sin(turn), std::cos(turn)};
    const float before = asked("plane") ? -1.f : 48.f;
    g.planeAt = nearest - g.planeWay * before;
    g.plane = 0.f;
    g.nextPlane = between(60.f, 170.f);
  }
  if (g.plane >= 0.f) {
    g.plane += airDt;
    // The trail stays in the air, and that moves.
    g.planeAt += g.planeWay * kPlaneSpeed * airDt -
                 glm::vec2(ubo.highMoved.z, ubo.highMoved.w);
    if (g.plane > 230.f) g.plane = -1.f;
  }
  const float shown =
      g.plane < 0.f ? 0.f : 1.f - glm::smoothstep(170.f, 230.f, g.plane);
  // Dry air: a short trail. Damp air: it stays.
  const float damp = glm::smoothstep(0.25f, 0.7f, weather.humidityHigh);
  ubo.plane = glm::vec4(g.planeAt, g.planeWay);
  ubo.trail = {kPlaneHeight, shown, glm::mix(5.f, 60.f, damp), g.plane};

  const float lifetime = 100.f;
  const bool heaps = state.mid > 0.35f && state.midHeaps > 0.5f;
  if (g.hole < 0.f && heaps) g.nextHole -= dt;
  if (asked("hole") || (g.hole < 0.f && g.nextHole < 0.f)) {
    g.holeAt = placeAt(state.midBase + 1.2f, between(-20.f, 20.f),
                       between(34.f, 48.f)) +
               midWay;
    g.hole = asked("hole") ? 0.5f * lifetime : 0.f;
    g.nextHole = between(80.f, 200.f);
  }
  ubo.hole = glm::vec4(0.f);
  if (g.hole >= 0.f) {
    const float part = g.hole / lifetime;
    ubo.hole = glm::vec4(g.holeAt, 1.0f + 1.6f * part,
                         glm::smoothstep(0.f, 0.3f, part) *
                             (1.f - glm::smoothstep(0.7f, 1.f, part)));
    g.hole += dt;
    if (g.hole > lifetime) g.hole = -1.f;
  }

  // Rare and soft: nothing that flickers
  if (g.flash < 0.f && state.towers > 0.25f) g.nextFlash -= dt / hurry;
  if (asked("lightning") || (g.flash < 0.f && g.nextFlash < 0.f)) {
    g.flashAt = yaw + between(-32.f, 32.f) * kDegree;
    g.flashUp = between(0.09f, 0.16f);
    g.flashSeed = std::floor(between(1.f, 500.f));
    g.flash = 0.f;
    g.nextFlash = between(8.f, 22.f);
  }
  ubo.flash = glm::vec4(0.f);
  if (g.flash >= 0.f) {
    const auto pulse = [&](float start, float calm) {
      const float t = g.flash - start;
      return t < 0.f ? 0.f
                     : glm::smoothstep(0.f, 0.05f, t) * std::exp(-calm * t);
    };
    const bool held = std::find(opts.show.begin(), opts.show.end(),
                                "lightning") != opts.show.end();
    const float light =
        held ? 0.8f : pulse(0.f, 7.f) + 0.6f * pulse(0.25f, 5.f);
    ubo.flash = {g.flashAt, g.flashUp, light, g.flashSeed};
    g.flash += dt / hurry;
    if (g.flash > 1.5f && !held) g.flash = -1.f;
  }
}

void VgeExample::updateFrame() {
  ubo.previousView = ubo.view;
  const glm::vec4 before = ubo.lens;
  const glm::vec2 turned{viewerTransform.rotation};
  // The camera of the example looks along z, y is down.
  const glm::vec3 forward{std::sin(turned.y) * std::cos(turned.x),
                          std::sin(turned.x),
                          std::cos(turned.y) * std::cos(turned.x)};
  const glm::vec3 right{std::cos(turned.y), 0.f, -std::sin(turned.y)};
  const glm::vec3 down = glm::cross(right, forward);
  ubo.view = glm::mat4(glm::vec4(right, 0.f), glm::vec4(down, 0.f),
                       glm::vec4(forward, 0.f), glm::vec4(0, 0, 0, 1));
  const float aspect =
      static_cast<float>(extent.width) / static_cast<float>(extent.height);
  if (opts.dome) {
    const float larger = 1.02f;
    ubo.lens = glm::vec4(larger * std::max(aspect, 1.f),
                         larger * std::max(1.f / aspect, 1.f), 1.f, 0.f);
  } else {
    const float high = distanceOf(0.5f * opts.fov * kDegree);
    ubo.lens = glm::vec4(high * aspect, high, 0.f, 0.f);
  }
  ubo.previousLens = glm::vec4(glm::vec3(before), opts.map);
  if (before.z != ubo.lens.z) hasHistory = false;
  ubo.window = glm::vec4(extent.width, extent.height, 0.f, 1.f);
  ubo.size = glm::vec4(canvas.width, canvas.height, clouds.extent.width,
                       clouds.extent.height);

  // Sun and moon. The moon is always full and opposite of the sun.
  const SunPosition sun = sunAt(opts.hour, opts.latitude, opts.day);
  sunElevation = sun.elevation;
  const auto seen = [&](glm::vec3 real) {
    const float up = std::asin(std::clamp(real.y, -1.f, 1.f));
    const float raised =
        up + refractionAt(up, weather.pressure, weather.temperature);
    const glm::vec2 flat =
        glm::normalize(glm::vec2(real.x, real.z) + glm::vec2(1e-6f));
    return glm::vec3(flat.x * std::cos(raised), std::sin(raised),
                     flat.y * std::cos(raised));
  };
  const glm::vec3 real{sun.north, sun.up, sun.west};
  const float degrees = sun.elevation / kDegree;
  const float moonlight = 0.0012f * glm::smoothstep(-6.f, -10.f, degrees);
  ubo.sun = glm::vec4(seen(real), sun.elevation);
  ubo.moon = glm::vec4(seen(-real), moonlight);
  ubo.light = degrees > -6.f ? glm::vec4(glm::vec3(ubo.sun),
                                         glm::smoothstep(-6.f, -5.f, degrees))
                             : ubo.moon;

  ubo.air = glm::vec4(
      weather.pressure / 1013.f, weather.haze, 1.f,
      weather.pressure / 1010.f * 283.f / (273.f + weather.temperature));
  const Clouds past = cloudsOf(late);
  ubo.low = {state.lowBase, std::max(state.lowTop, past.lowTop), state.heaps,
             state.sheet};
  ubo.lowShape = {state.heapHeight, state.sheetThickness, state.towers,
                  std::max(state.rain, past.rain)};
  ubo.mid = {state.midBase, state.midThickness, state.mid, state.midHeaps};
  ubo.high = {state.highBase, state.highThickness, state.fibers, state.veil};
  ubo.highShape = {state.ripples, state.flatCrystals, weather.crystals,
                   opts.exposure};
  // The axis stays: turning it would sweep the patterns across the sky.
  ubo.shear = glm::vec4(windTowards(275.f), weather.shear, opts.cloudTime);
  ubo.lateLow = {past.heaps, past.sheet, past.towers, past.rain};
  ubo.lateHigh = {past.mid, past.midHeaps, past.fibers, past.heapHeight};
  ubo.mainLayer = {state.mainLow, state.mainMid, state.mainHigh, 0.f};
  ubo.steps =
      glm::vec4(opts.steps, drawn % 4096, opts.scale, hasHistory ? 0.f : 1.f);
  if (!hasHistory) {
    ubo.previousView = ubo.view;
    ubo.previousLens = glm::vec4(glm::vec3(ubo.lens), opts.map);
  }
  for (size_t i = 0; i < gusts.size(); i++)
    ubo.gusts[i] = glm::vec4(gusts[i].at, gusts[i].way);
  ubo.gustCount.x = static_cast<float>(gusts.size());
  ubo.waves = {state.streets, state.waves, state.asperitas, 0.f};
  const float morning = opts.hour < 12.f
                            ? glm::smoothstep(-14.f, -5.f, degrees) *
                                  (1.f - glm::smoothstep(8.f, 22.f, degrees))
                            : 0.f;
  ubo.rare = {state.virga, state.lenses, state.nets, state.calm * morning};
  if (due(0)) {
    lowMapped = lowWay;
    midMapped = midWay;
    highMapped = highWay;
  }
  ubo.since = glm::vec4(lowWay - lowMapped, midWay - midMapped);
  ubo.rough = glm::vec4(highWay - highMapped, std::min(opts.rough, 2), 0.f);
  // Layers that this weather does not have, and that are not about to go
  constexpr float kMidSpread = 3.f, kHighSpread = 4.4f;  // as in frame.glsl
  const auto topOf = [](float base, float top, float amount) {
    return amount > 1e-3f ? top : base;
  };
  const float lows = std::max(std::max(state.heaps, past.heaps),
                              std::max(state.sheet, past.sheet));
  const float lowTop =
      topOf(ubo.low.x, ubo.low.y,
            std::max(lows, std::max(state.towers, past.towers)));
  const float midTop =
      topOf(ubo.mid.x, ubo.mid.x + ubo.mid.y + kMidSpread,
            std::max(state.lenses, std::max(state.mid, past.mid)));
  const float highTop =
      topOf(ubo.high.x, ubo.high.x + ubo.high.y + kHighSpread,
            std::max(std::max(state.fibers, past.fibers),
                     std::max(state.veil, state.ripples)));
  ubo.tops =
      glm::vec4(lowTop, midTop, highTop, std::max(lowTop, std::max(midTop, highTop)));
  const bool low = lowTop > ubo.low.x, mid = midTop > ubo.mid.x;
  ubo.window.z = low || !mid ? ubo.low.x : ubo.mid.x;
  ubo.window.w = std::max(low ? lowTop : ubo.window.z, mid ? midTop : 0.f);
  ubo.pick = glm::vec4(question.direction, question.number);
  std::memcpy(uniformBuffers[currentFrameIndex]->getMappedData(), &ubo,
              sizeof(ubo));
  if (phaseUploads > 0) {
    phaseUploads--;
    auto* to = static_cast<glm::vec4*>(
        phaseBuffers[currentFrameIndex]->getMappedData());
    for (const optics::Table& table : phases)
      to = std::copy(table.begin(), table.end(), to);
  }
}

// ---------------------------------------------------------------------------
// Frame

void VgeExample::render() {
  if (!prepared) return;
  const vk::Result result =
      device.waitForFences(*waitFences[currentFrameIndex], VK_TRUE,
                           std::numeric_limits<uint64_t>::max());
  assert(result != vk::Result::eTimeout && "Timed out: waitFence");
  device.resetFences(*waitFences[currentFrameIndex]);
  prepareFrame();
  gpuTimer->read(currentFrameIndex);
  readAnswer();
  updateQuality();
  if (scaleChanged) {
    scaleChanged = false;
    device.waitIdle();
    windowResized();
  }

  updateView();
  updateSky(paused || opts.paused ? 0.f : std::min(frameTimer, 0.1f));
  updateFrame();
  recordCommands();

  const vk::PipelineStageFlags waitStage =
      vk::PipelineStageFlagBits::eColorAttachmentOutput;
  queue.submit(
      vk::SubmitInfo(*presentCompleteSemaphores[currentFrameIndex], waitStage,
                     **cmd, *renderCompleteSemaphores[currentFrameIndex]),
      *waitFences[currentFrameIndex]);
  submitFrame();
  hasHistory = true;
  drawn++;
}

void VgeExample::drawFullscreen(const vk::raii::Pipeline& pipeline,
                                const vk::raii::PipelineLayout& layout,
                                const Table& images, uint32_t set) {
  const auto graphics = vk::PipelineBindPoint::eGraphics;
  cmd->bindPipeline(graphics, *pipeline);
  std::vector<vk::DescriptorSet> sets{(*frameTable)[currentFrameIndex]};
  if (images) sets.push_back((*images)[set]);
  cmd->bindDescriptorSets(graphics, *layout, 0, sets, nullptr);
  cmd->draw(3, 1, 0, 0);
}

void VgeExample::drawInto(const Target& target,
                          const vk::raii::RenderPass& pass,
                          const vk::raii::Pipeline& pipeline,
                          const vk::raii::PipelineLayout& layout,
                          const Table& images, uint32_t set) {
  const std::vector<vk::ClearValue> nothing(
      target.second ? 2 : 1, vk::ClearValue{vk::ClearColorValue()});
  cmd->beginRenderPass(
      vk::RenderPassBeginInfo(*pass, *target.framebuffer,
                              vk::Rect2D({0, 0}, target.extent), nothing),
      vk::SubpassContents::eInline);
  vgeu::setFullViewport(*cmd, target.extent);
  drawFullscreen(pipeline, layout, images, set);
  cmd->endRenderPass();
}

// The first row of pixels where hills can be: as high as they are (0.06 in
// compose.frag) or lower. The projection bends the horizon, so every column has
// its own row.
uint32_t VgeExample::landFrom() const {
  if (opts.dome) return 0;
  const auto hasLand = [&](float y) {
    for (int i = 0; i <= 16; i++) {
      const float x = static_cast<float>(i) / 16.f;
      if (directionUnder(glm::vec2(x * width, y)).y < 0.065f) return true;
    }
    return false;
  };
  // Rows from the top, in steps that are smaller than what is added to 0.06
  const float step = std::max(static_cast<float>(extent.height) / 256.f, 1.f);
  float y = 0.f;
  while (y < height && !hasLand(y)) y += step;
  return static_cast<uint32_t>(std::clamp(y - 2.f * step, 0.f, 1.f * height));
}

void VgeExample::recordCommands() {
  const uint32_t turn = drawn % 2;
  cmd = &drawCmdBuffers[currentFrameIndex];
  cmd->begin({});
  gpuTimer->begin(*cmd, currentFrameIndex);
  if (due(1)) {
    drawInto(transmittance, onePass, pipelines.transmittance, layouts.none,
             noImages);
    drawInto(many, onePass, pipelines.many, layouts.one, oneImage);
  }
  if (due(2))
    drawInto(skyView, onePass, pipelines.skyView, layouts.two, skyImages);
  if (due(3))
    drawInto(ambient, onePass, pipelines.ambient, layouts.two, ambientImages);
  if (due(0))
    drawInto(weatherMap, twoPass, pipelines.weather, layouts.none, noImages);
  if (opts.lightGrid) fillGrid();
  if (question.sent != question.number) {
    question.sent = question.number;
    const auto compute = vk::PipelineBindPoint::eCompute;
    const auto computing = vk::PipelineStageFlagBits::eComputeShader;
    cmd->pipelineBarrier(
        vk::PipelineStageFlagBits::eColorAttachmentOutput, computing, {},
        vk::MemoryBarrier(vk::AccessFlagBits::eColorAttachmentWrite,
                          vk::AccessFlagBits::eShaderRead),
        nullptr, nullptr);
    cmd->bindPipeline(compute, *pipelines.pick);
    cmd->bindDescriptorSets(
        compute, *layouts.pick, 0,
        {(*frameTable)[currentFrameIndex], (*cloudImages)[0],
         (*answerTable)[currentFrameIndex]},
        nullptr);
    cmd->dispatch(1, 1, 1);
    cmd->pipelineBarrier(computing, vk::PipelineStageFlagBits::eHost, {},
                         vk::MemoryBarrier(vk::AccessFlagBits::eShaderWrite,
                                           vk::AccessFlagBits::eHostRead),
                         nullptr, nullptr);
  }
  gpuTimer->mark(*cmd);
  const bool rare =
      !opts.lightGrid || ubo.rare.y > 0.f || ubo.hole.w > 0.f || !gusts.empty();
  drawInto(clouds, twoPass, rare ? pipelines.rareClouds : pipelines.clouds,
           layouts.clouds, cloudImages);
  gpuTimer->mark(*cmd);
  drawInto(history[turn], onePass, pipelines.temporal, layouts.temporal,
           temporalImages, turn);

  const std::array<vk::ClearValue, 2> nothing{
      vk::ClearValue{vk::ClearColorValue()},
      vk::ClearValue{vk::ClearDepthStencilValue(1.f, 0)}};
  cmd->beginRenderPass(
      vk::RenderPassBeginInfo(*renderPass, *frameBuffers[currentImageIndex],
                              vk::Rect2D({0, 0}, extent), nothing),
      vk::SubpassContents::eInline);
  vgeu::setFullViewport(*cmd, extent);
  // The hills need most of the shader, and only the lowest part of the picture.
  const uint32_t land = landFrom();
  if (land > 0) {
    cmd->setScissor(0, vk::Rect2D({0, 0}, {extent.width, land}));
    drawFullscreen(pipelines.composeSky, layouts.compose, composeImages, turn);
  }
  if (land < extent.height) {
    cmd->setScissor(0, vk::Rect2D({0, static_cast<int32_t>(land)},
                                  {extent.width, extent.height - land}));
    drawFullscreen(pipelines.compose, layouts.compose, composeImages, turn);
  }
  cmd->setScissor(0, vk::Rect2D({0, 0}, extent));
  drawUI(*cmd);
  cmd->endRenderPass();
  gpuTimer->mark(*cmd);
  cmd->end();
}

// Light and clouds move slowly: every frame only draws some slices of the grid.
void VgeExample::fillGrid() {
  const auto compute = vk::PipelineBindPoint::eCompute;
  const auto computing = vk::PipelineStageFlagBits::eComputeShader;
  // After the map of the weather, and after the last frame has read the grid
  cmd->pipelineBarrier(
      vk::PipelineStageFlagBits::eColorAttachmentOutput |
          vk::PipelineStageFlagBits::eFragmentShader,
      computing, {},
      vk::MemoryBarrier(vk::AccessFlagBits::eColorAttachmentWrite,
                        vk::AccessFlagBits::eShaderRead),
      nullptr, nullptr);
  cmd->bindPipeline(compute, *pipelines.grid);
  cmd->bindDescriptorSets(compute, *layouts.grid, 0,
                          {(*frameTable)[currentFrameIndex], (*gridImages)[0]},
                          nullptr);
  cmd->dispatch(kGridSize.width / 8, kGridSize.height / 8,
                hasHistory ? kGridSize.depth / kGridTurns : kGridSize.depth);
  cmd->pipelineBarrier(computing, vk::PipelineStageFlagBits::eFragmentShader,
                       {},
                       vk::MemoryBarrier(vk::AccessFlagBits::eShaderWrite,
                                         vk::AccessFlagBits::eShaderRead),
                       nullptr, nullptr);
}

void VgeExample::renderLoopEnding() {
  if (!maxFrames) return;
  std::cout << "GPU: air and weather " << gpuTimer->undisturbed(0)
            << " ms, clouds " << gpuTimer->undisturbed(1) << " ms, rest "
            << gpuTimer->undisturbed(2) << " ms, whole frames mean "
            << gpuTimer->meanFrame() << " ms, 5% over "
            << gpuTimer->slowFrame() << " ms\nIn the sky:";
  for (const Name& name : generaOf(state))
    std::cout << " " << name.english << ";";
  std::cout << " sun at " << sunElevation / kDegree << " degrees, view to "
            << viewerTransform.rotation.y / kDegree << ", "
            << viewerTransform.rotation.x / kDegree << std::endl;
  if (opts.pick.size() != 2) return;
  std::cout << "There:";
  for (const Name& name : names)
    std::cout << " " << name.english << " / " << name.korean << ";";
  std::cout << " " << answer.more.x << " km away" << std::endl;
}

void VgeExample::addFonts() {
  ImFontAtlas* fonts = ImGui::GetIO().Fonts;
  fonts->AddFontDefault();
  ImFontConfig config;
  config.MergeMode = true;
  config.FontDataOwnedByAtlas = false;
  config.GlyphOffset.y = 1.f;
  fonts->AddFontFromMemoryTTF(const_cast<unsigned int*>(kKoreanFont),
                              static_cast<int>(kKoreanFontSize), 15.f, &config,
                              fonts->GetGlyphRangesKorean());
}

void VgeExample::onUpdateUIOverlay() {
  ImGui::SetWindowSize(ImVec2(400.f, 620.f), ImGuiCond_FirstUseEver);
  if (ImGui::Button("help")) showHelp = !showHelp;
  if (gpuTimer->milliseconds(1) > 0.f)  // the web version has no timers
    ImGui::Text("GPU: clouds %.1f ms, rest %.1f ms", gpuTimer->milliseconds(1),
                gpuTimer->milliseconds(0) + gpuTimer->milliseconds(2));
  ImGui::Separator();
  const auto line = [](const Name& name) {
    ImGui::BulletText("%s", name.english.c_str());
    ImGui::SameLine();
    ImGui::TextDisabled("%s", name.korean.c_str());
  };
  for (const Name& name : generaOf(state)) line(name);
  ImGui::Separator();
  if (names.empty()) {
    ImGui::TextDisabled("right click: what is there?");
  } else {
    ImGui::TextUnformatted("There");
    for (const Name& name : names) line(name);
    if (answer.high.w < 0.9f)
      ImGui::Text("%.1f km away, %.1f km high", answer.more.x, answer.more.y);
  }
  ImGui::Separator();

  if (ImGui::BeginCombo("sky", presets()[preset].name)) {
    for (int i = 0; i < static_cast<int>(presets().size()); i++)
      if (ImGui::Selectable(presets()[i].name, i == preset)) {
        preset = i;
        target = presets()[i].weather;
        sinceChange = 0.f;
      }
    ImGui::EndCombo();
  }
  ImGui::Checkbox("goes on by itself", &opts.wander);
  ImGui::SliderFloat("change takes, s", &opts.transition, 2.f, 120.f);

  if (ImGui::CollapsingHeader("Sun", ImGuiTreeNodeFlags_DefaultOpen)) {
    ImGui::SliderFloat("time", &opts.hour, 0.f, 23.99f, "%.2f h");
    ImGui::SliderFloat("minutes per second", &opts.sunSpeed, 0.f, 30.f);
    ImGui::SliderFloat("day of the year", &opts.day, 1.f, 365.f, "%.0f");
    ImGui::SliderFloat("latitude", &opts.latitude, -80.f, 80.f, "%.1f");
    ImGui::Text("%.1f degrees high", sunElevation / kDegree);
  }
  // The sliders set where the weather goes to.
  if (ImGui::CollapsingHeader("Weather", ImGuiTreeNodeFlags_DefaultOpen)) {
    bool changed = false;
    const auto slider = [&](const char* name, float& value, float from,
                            float to, const char* format = "%.2f") {
      changed |= ImGui::SliderFloat(name, &value, from, to, format);
    };
    slider("humidity, low", target.humidityLow, 0.f, 1.f);
    slider("humidity, middle", target.humidityMid, 0.f, 1.f);
    slider("humidity, high", target.humidityHigh, 0.f, 1.f);
    slider("instability", target.instability, 0.f, 1.f);
    slider("pressure, hPa", target.pressure, 980.f, 1040.f, "%.0f");
    slider("temperature, C", target.temperature, -10.f, 35.f, "%.0f");
    slider("wind, m/s", target.wind, 0.f, 25.f, "%.1f");
    slider("wind from", target.windFrom, 0.f, 360.f, "%.0f");
    slider("wind shear", target.shear, 0.f, 1.f);
    slider("haze", target.haze, 0.f, 8.f, "%.1f");
    slider("regular crystals", target.crystals, 0.f, 1.f);
    if (changed) opts.wander = false;
    if (ImGui::SliderFloat("droplets, um", &opts.droplet, 4.f, 30.f))
      updateOptics();
    ImGui::SliderFloat("speed of clouds", &opts.cloudSpeed, 0.f, 200.f,
                       "%.0f x");
  }
  if (ImGui::CollapsingHeader("View", ImGuiTreeNodeFlags_DefaultOpen)) {
    if (ImGui::Checkbox("follow the sun and the moon", &follow))
      glide = glm::vec2{0.f};
    ImGui::Text("To %s", compass(viewerTransform.rotation.y / kDegree));
    ImGui::SliderFloat("angle", &wantedFov, 10.f, 130.f, "%.0f");
    ImGui::Checkbox("whole sky in a circle", &opts.dome);
    ImGui::SliderFloat("turn", &opts.turn, -10.f, 10.f);
    ImGui::SliderFloat("exposure", &opts.exposure, 0.1f, 5.f, "%.2f",
                       ImGuiSliderFlags_Logarithmic);
    int level = quality();
    if (ImGui::Combo("quality", &level,
                     "best\0"
                     "good\0"
                     "fast\0"
                     "faster\0"
                     "fastest\0"
                     "smallest\0")) {
      setQuality(level);
      opts.autoQuality = false;  // whoever has chosen decides
    }
    ImGui::SameLine();
    ImGui::Checkbox("by itself", &*opts.autoQuality);
    ImGui::SliderInt("most steps", &opts.steps, 32, 400);
    ImGui::Checkbox("stop everything", &opts.paused);
  }
  drawTrail();
  drawNames();
  drawHelp();
}

// Next to the place, too: the panel may be closed, as on a phone.
void VgeExample::drawNames() const {
  const float light = std::clamp(5.f - sinceAnswer, 0.f, 1.f);
  if (names.empty() || light <= 0.f) return;
  ImDrawList* list = ImGui::GetBackgroundDrawList();
  const auto color = [&](float white, float alpha) {
    return ImGui::GetColorU32(ImVec4(white, white, white, alpha * light));
  };
  // It stays at its place in the sky while the view turns.
  glm::vec2 at = question.at;
  if (!opts.dome) {
    const glm::vec3 c =
        glm::transpose(glm::mat3(ubo.view)) * question.direction;
    const float angle = std::acos(std::clamp(c.z, -1.f, 1.f));
    if (angle > 1.9f) return;
    const float l = std::max(glm::length(glm::vec2(c)), 1e-6f);
    const glm::vec2 p = glm::vec2(c) / l * distanceOf(angle);
    at = (p / glm::vec2(ubo.lens) * 0.5f + 0.5f) * glm::vec2(width, height);
  }
  list->AddCircle(ImVec2(at.x + 1, at.y + 1), 9.f, color(0.f, 0.5f), 24, 1.5f);
  list->AddCircle(ImVec2(at.x, at.y), 9.f, color(1.f, 0.9f), 24, 1.5f);
  const float step = ImGui::GetTextLineHeightWithSpacing();
  const size_t count = std::min<size_t>(names.size(), 3);
  std::array<std::string, 3> lines;
  float wide = 0.f;
  for (size_t i = 0; i < count; i++) {
    lines[i] = names[i].english + "  " + names[i].korean;
    wide = std::max(wide, ImGui::CalcTextSize(lines[i].c_str()).x);
  }
  // On the right, or below where there is no room
  const bool right = at.x + 18.f + wide < width;
  const float x = right ? at.x + 18.f : std::max(width - wide - 6.f, 4.f);
  const float y =
      std::clamp(at.y + (right ? -7.f : 14.f), 4.f, height - step * count);
  for (size_t i = 0; i < count; i++) {
    const float down = y + step * static_cast<float>(i);
    list->AddText(ImVec2(x + 1, down + 1), color(0.f, 0.7f), lines[i].c_str());
    list->AddText(ImVec2(x, down), color(1.f, 1.f), lines[i].c_str());
  }
}

// Streaks where the mouse has blown, for a moment
void VgeExample::drawTrail() const {
  ImDrawList* list = ImGui::GetBackgroundDrawList();
  for (size_t i = 1; i < trail.size(); i++) {
    const TrailPoint &a = trail[i - 1], &b = trail[i];
    if (!a.goesOn) continue;
    const glm::vec2 way = b.at - a.at;
    const float l = glm::length(way);
    if (l < 0.5f) continue;
    const glm::vec2 side = glm::vec2(-way.y, way.x) / l;
    for (int k = -2; k <= 2; k++) {
      // Spreads while it fades
      const auto at = [&](const TrailPoint& p) {
        const glm::vec2 q = p.at + side * (static_cast<float>(k) *
                                           (5.f + 14.f * (1.f - p.light)));
        return ImVec2(q.x, q.y);
      };
      const float alpha = 0.22f * b.light * (1.f - 0.3f * std::abs(k));
      list->AddLine(at(a), at(b), ImGui::GetColorU32(ImVec4(1, 1, 1, alpha)),
                    1.5f);
    }
  }
}

void VgeExample::drawHelp() {
  if (!showHelp) return;
  ImGui::SetNextWindowPos(ImVec2(0.5f * width, 0.5f * height),
                          ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
  if (ImGui::Begin(
          "Help", &showHelp,
          ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoCollapse) &&
      ImGui::BeginTable("keys", 2)) {
    const std::array<std::array<const char*, 2>, 5> rows{{
        {"left drag", "look around, no longer follow the sun"},
        {"right button", "names what is there: cloud, halo, rainbow..."},
        {"wheel", "angle of view"},
        {"middle button, held", "time runs faster"},
        {"arrow keys", "look around"},
    }};
    for (const auto& row : rows) {
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(row[0]);
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(row[1]);
    }
    ImGui::EndTable();
  }
  ImGui::End();
}

}  // namespace vge

VULKAN_EXAMPLE_MAIN()
