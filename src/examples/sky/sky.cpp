#include "sky.hpp"

// std
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>

namespace vge {
namespace {

constexpr vk::Format kFormat = vk::Format::eR16G16B16A16Sfloat;
constexpr uint32_t kShapeSize = 128, kDetailSize = 32;
constexpr vk::Extent2D kTransmittanceSize{256, 64}, kManySize{32, 32},
    kSkyViewSize{256, 192}, kAmbientSize{2, 1};
constexpr float kDegree = glm::radians(1.f);
constexpr float kHurry = 8.f;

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
  app.add_flag("--dome", opts.dome, "The whole sky in a circle, north on top");
  app.add_option("--yaw", opts.yaw,
                 "Direction of the view: 0 west, 90 north, 180 east");
  app.add_option("--pitch", opts.pitch,
                 "Degrees above the horizon, at least so many that there is "
                 "mostly sky")
      ->check(CLI::Range(0.f, 85.f));
  app.add_option("--fov", opts.fov, "Vertical angle of view in degrees")
      ->check(CLI::Range(10.f, 130.f));
  app.add_option("--turn", opts.turn, "The view turns, degrees per second");
  app.add_option("--scale", opts.scale,
                 "The clouds of a frame have 1/1, 1/2 or 1/4 of the width")
      ->check(CLI::IsMember({1, 2, 4}));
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
  const VmaAllocator allocator = globalAllocator->getAllocator();
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    uniformBuffers.push_back(vgeu::createMappedBuffer(
        allocator, sizeof(FrameUbo), vk::BufferUsageFlagBits::eUniformBuffer));
    phaseBuffers.push_back(vgeu::createMappedBuffer(
        allocator, 3 * optics::kAngles * sizeof(glm::vec4),
        vk::BufferUsageFlagBits::eStorageBuffer));
  }
  phases[1] = optics::crystals();
  phases[2] = optics::rain();
  updateOptics();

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
                 vk::PipelineStageFlagBits::eFragmentShader,
                 vk::AccessFlagBits::eShaderRead);
        }
      });
}

void VgeExample::createPasses() {
  using Type = vk::DescriptorType;
  const auto fragment = vk::ShaderStageFlagBits::eFragment;
  onePass = vgeu::createOffscreenPass(device, {{kFormat}});
  twoPass = vgeu::createOffscreenPass(device, {{kFormat}, {kFormat}});

  frameTable = std::make_unique<vgeu::DescriptorTable>(
      device,
      std::vector<vgeu::Binding>{{Type::eUniformBuffer, fragment},
                                 {Type::eStorageBuffer, fragment}},
      MAX_CONCURRENT_FRAMES);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    frameTable->write(i, 0, uniformBuffers[i]->descriptorInfo());
    frameTable->write(i, 1, phaseBuffers[i]->descriptorInfo());
  }
  const auto images = [&](uint32_t count, uint32_t sets = 1) {
    return std::make_unique<vgeu::DescriptorTable>(
        device,
        std::vector<vgeu::Binding>(count,
                                   {Type::eCombinedImageSampler, fragment}),
        sets);
  };
  oneImage = images(1);
  skyImages = images(2);
  ambientImages = images(2);
  cloudImages = images(7);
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
  layouts.temporal = layout(temporalImages);
  layouts.compose = layout(composeImages);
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
  clouds = create(
      {(extent.width + scale - 1) / scale, (extent.height + scale - 1) / scale},
      true);
  for (Target& target : history) target = create(extent);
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
       {cloudImages.get(), composeImages.get()}) {
    table->writeAll(0, info(transmittance.image, linear));
    table->writeAll(1, info(many.image, linear));
    table->writeAll(2, info(ambient.image, linear));
    table->writeAll(3, info(weatherMap.image, linear));
    table->writeAll(4, info(weatherMap.second, linear));
    table->writeAll(5, info(shapeNoise, repeating));
    table->writeAll(6, info(detailNoise, repeating));
  }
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
  vgeu::GraphicsPipelineInfo info;
  info.vertexShader = getShadersPath() + "/common/fullscreen.vert.spv";
  info.depthTest = info.depthWrite = false;
  const auto create =
      [&](const char* fragment, const vk::raii::PipelineLayout& layout,
          const vk::raii::RenderPass& pass, uint32_t attachments = 1) {
        info.fragmentShader = getShadersPath() + "/sky/" + fragment;
        info.layout = *layout;
        info.renderPass = *pass;
        info.colorAttachments = attachments;
        return vgeu::createGraphicsPipeline(device, pipelineCache, info);
      };
  pipelines.transmittance =
      create("transmittance.frag.spv", layouts.none, onePass);
  pipelines.many = create("many.frag.spv", layouts.one, onePass);
  pipelines.skyView = create("sky_view.frag.spv", layouts.two, onePass);
  pipelines.ambient = create("ambient.frag.spv", layouts.two, onePass);
  pipelines.weather = create("weather.frag.spv", layouts.none, twoPass, 2);
  pipelines.clouds = create("clouds.frag.spv", layouts.clouds, twoPass, 2);
  pipelines.temporal = create("temporal.frag.spv", layouts.temporal, onePass);
  pipelines.compose = create("compose.frag.spv", layouts.compose, renderPass);
}

// ---------------------------------------------------------------------------
// What changes with the time

void VgeExample::updateView() {
  glm::vec3& rotation = viewerTransform.rotation;
  // Here, because the render loop starts with the pose of the camera.
  if (drawn == 0) {
    rotation = glm::vec3(opts.pitch * kDegree, opts.yaw * kDegree, 0.f);
    wantedFov = opts.fov;
  }
  const float zoom = opts.fov / static_cast<float>(extent.height) * kDegree;
  if (opts.blow.size() == 4 && blown < 1.f) {
    const glm::vec2 from{opts.blow[0], opts.blow[1]};
    const glm::vec2 to{opts.blow[2], opts.blow[3]};
    mouseData.right = drawn > 0;
    mouseData.mousePos = glm::mix(from, to, blown) * glm::vec2(width, height);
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
  } else {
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
  const bool faster = dragging && mouseData.middle;
  hurry = glm::mix(hurry, faster ? kHurry : 1.f, 1.f - std::exp(-2.f * dt));
  // The land takes at most about an eighth of the picture.
  const float lowest = std::atan(0.76f * std::tan(0.5f * opts.fov * kDegree));
  rotation.x = std::clamp(rotation.x, lowest, 1.5f);
  rotation.y += opts.turn * kDegree * frameTimer;
}

// The place in the sky under the mouse, on a layer with the height 1 over the
// viewer. Near the horizon it would be very far away.
glm::vec2 VgeExample::placeUnder(glm::vec2 mouse) const {
  const glm::vec2 ndc = mouse / glm::vec2(width, height) * 2.f - 1.f;
  glm::vec3 d;
  if (opts.dome) {
    const glm::vec2 p = ndc * glm::vec2(ubo.lens);
    const float r = std::min(glm::length(p), 1.f);
    const glm::vec2 to = r > 1e-4f ? glm::normalize(p) : glm::vec2{0.f};
    const float angle = r * glm::half_pi<float>();
    d = {-to.y * std::sin(angle), std::cos(angle), to.x * std::sin(angle)};
  } else {
    d = glm::mat3(ubo.view) * glm::vec3(ndc * glm::vec2(ubo.lens), 1.f);
  }
  d = glm::normalize(d);
  return glm::vec2(d.x, d.z) / std::max(d.y, 0.1f);
}

void VgeExample::updateGusts(float dt) {
  const auto sizeAt = [](glm::vec2 at) {  // as in pushed() of frame.glsl
    return 0.3f * std::pow(1.f + glm::dot(at, at), 0.75f);
  };
  const bool blowing = dragging && mouseData.right;
  if (blowing) {
    const glm::vec2 now = placeUnder(mouseData.mousePos);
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
      if (trail.size() < 200) trail.push_back({mouseData.mousePos, 1.f, true});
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

  const float cloudDt = dt * opts.cloudSpeed;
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
    const float tangent = std::tan(0.5f * opts.fov * kDegree);
    ubo.lens = glm::vec4(tangent * aspect, tangent, 0.f, 0.f);
  }
  ubo.previousLens = glm::vec4(glm::vec3(before), opts.map);
  if (before.z != ubo.lens.z) hasHistory = false;
  ubo.size = glm::vec4(extent.width, extent.height, clouds.extent.width,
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
  const glm::vec2 from = -windTowards(weather.windFrom);
  ubo.mainLayer = {state.mainLow, state.mainMid, state.mainHigh,
                   std::atan2(from.y, from.x)};
  ubo.steps =
      glm::vec4(opts.steps, drawn % 4096, opts.scale, hasHistory ? 0.f : 1.f);
  if (!hasHistory) {
    ubo.previousView = ubo.view;
    ubo.previousLens = glm::vec4(glm::vec3(ubo.lens), opts.map);
  }
  for (size_t i = 0; i < gusts.size(); i++)
    ubo.gusts[i] = glm::vec4(gusts[i].at, gusts[i].way);
  ubo.gustCount.x = static_cast<float>(gusts.size());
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

void VgeExample::recordCommands() {
  const uint32_t turn = drawn % 2;
  cmd = &drawCmdBuffers[currentFrameIndex];
  cmd->begin({});
  gpuTimer->begin(*cmd, currentFrameIndex);
  drawInto(transmittance, onePass, pipelines.transmittance, layouts.none,
           noImages);
  drawInto(many, onePass, pipelines.many, layouts.one, oneImage);
  drawInto(skyView, onePass, pipelines.skyView, layouts.two, skyImages);
  drawInto(ambient, onePass, pipelines.ambient, layouts.two, ambientImages);
  drawInto(weatherMap, twoPass, pipelines.weather, layouts.none, noImages);
  gpuTimer->mark(*cmd);
  drawInto(clouds, twoPass, pipelines.clouds, layouts.clouds, cloudImages);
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
  drawFullscreen(pipelines.compose, layouts.compose, composeImages, turn);
  drawUI(*cmd);
  cmd->endRenderPass();
  gpuTimer->mark(*cmd);
  cmd->end();
}

void VgeExample::renderLoopEnding() {
  if (!maxFrames) return;
  std::cout << "GPU: air and weather " << gpuTimer->undisturbed(0)
            << " ms, clouds " << gpuTimer->undisturbed(1) << " ms, rest "
            << gpuTimer->undisturbed(2) << " ms\nIn the sky:";
  for (const std::string& name : generaOf(state))
    std::cout << " " << name << ";";
  std::cout << " sun at " << sunElevation / kDegree << " degrees" << std::endl;
}

void VgeExample::onUpdateUIOverlay() {
  ImGui::SetWindowSize(ImVec2(400.f, 620.f), ImGuiCond_FirstUseEver);
  if (ImGui::Button("help")) showHelp = !showHelp;
  if (gpuTimer->milliseconds(1) > 0.f)  // the web version has no timers
    ImGui::Text("GPU: clouds %.1f ms, rest %.1f ms", gpuTimer->milliseconds(1),
                gpuTimer->milliseconds(0) + gpuTimer->milliseconds(2));
  ImGui::Separator();
  for (const std::string& name : generaOf(state))
    ImGui::BulletText("%s", name.c_str());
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
    ImGui::SliderFloat("latitude", &opts.latitude, -80.f, 80.f, "%.0f");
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
    ImGui::Text("To %s", compass(viewerTransform.rotation.y / kDegree));
    ImGui::SliderFloat("angle", &wantedFov, 10.f, 130.f, "%.0f");
    ImGui::Checkbox("whole sky in a circle", &opts.dome);
    ImGui::SliderFloat("turn", &opts.turn, -10.f, 10.f);
    ImGui::SliderFloat("exposure", &opts.exposure, 0.1f, 5.f, "%.2f",
                       ImGuiSliderFlags_Logarithmic);
    int quality = opts.scale == 1 ? 0 : opts.scale == 2 ? 1 : 2;
    if (ImGui::Combo("quality", &quality,
                     "best\0"
                     "good\0"
                     "fast\0")) {
      opts.scale = 1 << quality;
      scaleChanged = true;
    }
    ImGui::SliderInt("most steps", &opts.steps, 32, 400);
    ImGui::Checkbox("stop everything", &opts.paused);
  }
  drawTrail();
  drawHelp();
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
        {"left drag", "look around"},
        {"right drag", "wind: pushes the clouds under the mouse"},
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
