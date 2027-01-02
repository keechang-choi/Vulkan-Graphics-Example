#include "path_tracer.hpp"

// libs
#include <stb_image_write.h>

// std
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace vge {
namespace {

const char* const kStepNames[] = {
    "1 ray casting",      "2 light and shadow", "3 mirrors and glass",
    "4 path tracing",     "5 less noise",       "6 materials and sky",
    "7 offline renderer", "8 real time",        "9 networks"};
// The average of the cache starts when it has learned for this many frames.
constexpr int kFirstLessons = 200;
constexpr uint32_t kTextures = 16;  // as in closest.rchit
constexpr int kEnergySize = 32;     // as in bsdf.glsl

// Evenly spread numbers between 0 and 1
float halton(uint32_t i, uint32_t base) {
  float result = 0.f, f = 1.f;
  for (; i > 0; i /= base) {
    f /= static_cast<float>(base);
    result += f * static_cast<float>(i % base);
  }
  return result;
}

}  // namespace

StepSettings settingsOf(Step step) {
  StepSettings s;
  s.scene = "cornell";
  s.integrator = std::min(static_cast<int>(step), 4) - 1;
  if (step >= Step::kPathTracing) s.antialiasing = true;
  if (step >= Step::kLessNoise) {
    s.importance = true;
    s.strategy = 2;
    s.roulette = true;
  }
  if (step == Step::kMaterials) s.scene = "spheres";
  if (step == Step::kOffline) {
    s.scene = "models";
    s.aperture = 0.035f;
    s.targetSamples = 1024;
  }
  if (step >= Step::kRealtime) {
    s.scene = "models";
    s.realtime = s.energy = s.clearShadows = true;
    s.bounces = 4;
    s.maxBrightness = 20;
  }
  if (step == Step::kNetworks) {
    s.cache = s.learnedFilter = true;
    // Only glass and mirrors need so many, the others ask the cache.
    s.bounces = 12;
  }
  return s;
}

VgeExample::VgeExample() : VgeBase() { title = "Path Tracer Example"; }
VgeExample::~VgeExample() {}

void VgeExample::setupCommandLineParser(CLI::App& app) {
  VgeBase::setupCommandLineParser(app);
  app.add_option("--step", opts.step,
                 "Learning step, see docs/13_path_tracer.md")
      ->check(CLI::Range(1, static_cast<int>(Step::kCount)))
      ->capture_default_str();
  app.add_option("--scene", opts.scene, "Instead of the one of the step")
      ->check(CLI::IsMember(Scene::names()));
  app.add_option("--view", opts.view,
                 "Step 1: 0 color, 1 normal, 2 distance, 3 object, 4 place on "
                 "the triangle")
      ->check(CLI::Range(0, 4));
  app.add_option("--samples", opts.targetSamples,
                 "Stop after this many samples per pixel, 0: never")
      ->check(CLI::NonNegativeNumber);
  app.add_option("--samples-per-frame", opts.samplesPerFrame)
      ->check(CLI::Range(1, 64));
  app.add_option("--bounces", opts.bounces)->check(CLI::Range(0, 64));
  app.add_option("--strategy", opts.strategy,
                 "Find light 0: by chance, 1: by choosing lights, 2: both")
      ->check(CLI::Range(0, 2));
  app.add_option("--importance", opts.importance,
                 "Choose directions by the material");
  app.add_option("--roulette", opts.roulette, "Russian roulette");
  app.add_option("--energy", opts.energy,
                 "Give back what the model of rough metal loses");
  app.add_option("--clear-shadows", opts.clearShadows,
                 "Shadow rays go through glass");
  app.add_option("--limit", opts.maxBrightness,
                 "Largest brightness of a sample, 0: no limit");
  app.add_option("--history", opts.history,
                 "Step 8: frames in the average over time, 0: off")
      ->check(CLI::Range(0, 256));
  app.add_option("--moving-history", opts.movingHistory,
                 "Step 8: the same where the picture moves")
      ->check(CLI::Range(1, 256));
  app.add_option("--iterations", opts.iterations,
                 "Step 8: passes of the filter over neighbors")
      ->check(CLI::Range(0, 6));
  app.add_option("--smooth-edges", opts.smoothEdges,
                 "Step 8: temporal antialiasing");
  app.add_option("--show", opts.show,
                 "Step 8: 0 result, 1 input, 2 after time, 3 after neighbors, "
                 "4 length of history, 5 variance, 6 normal, 7 color, 8 light, "
                 "step 9: 9 chosen width of the filter, 10 only the cache")
      ->check(CLI::Range(0, 10));
  app.add_option("--cache", opts.cache,
                 "Step 9: paths end early, a network knows the rest");
  app.add_option("--learned-filter", opts.learnedFilter,
                 "Step 9: a network chooses how far to average");
  app.add_flag("--check-gradients", opts.checkGradients,
               "Step 9: compare derivatives with differences at the end");
  app.add_option("--split", opts.split,
                 "Step 8: left part of the window is real time, the rest is "
                 "the average of all samples")
      ->check(CLI::Range(0.f, 1.f));
  app.add_option("--orbit", opts.orbit,
                 "Camera moves around its target, degrees per second");
  app.add_option("--orbit-from", opts.orbitFrom, "Angle at the start");
  app.add_option("--aperture", opts.aperture, "Radius of the lens");
  app.add_option("--focus", opts.focusDistance, "Distance that is sharp");
  app.add_option("--exposure", opts.exposure);
  app.add_option("--sky", opts.skyIntensity, "Brightness of the sky");
  app.add_option("--seed", opts.seed, "Other random numbers");
  app.add_option("--output", opts.output,
                 "At the end, write <name>.png and <name>.hdr");
  app.add_flag("--black-sky", opts.blackSky,
               "The sky gives light, but is black in the picture");
  app.add_option("--photos", opts.photos,
                 "Writes pictures from all around and their cameras to this "
                 "directory, for radiance_fields. Together with --headless");
  app.add_option("--photo-count", opts.photoCount,
                 "Every ninth one is for testing")
      ->check(CLI::Range(1, 1000));
  app.add_option("--show-paths", opts.showPaths,
                 "Show the paths of a pixel: x y")
      ->expected(2);
  app.add_option("--move-camera", opts.moveCamera,
                 "After --show-paths: position and target, up is -y")
      ->expected(6);
}

void VgeExample::setOptions(const std::optional<Options>& options) {
  if (options) {
    opts = *options;
    return;
  }
  if (!opts.photos.empty()) opts.step = static_cast<int>(Step::kOffline);
  opts.settings = settingsOf(static_cast<Step>(opts.step));
  StepSettings& s = opts.settings;
  if (!opts.photos.empty()) {
    s.scene = "table";
    s.aperture = 0.f;
    s.targetSamples = 512;
    s.clearShadows = s.energy = true;
    s.maxBrightness = 20;
    opts.blackSky = true;
    opts.samplesPerFrame = std::max(opts.samplesPerFrame, 16);
  }
  if (!opts.scene.empty()) s.scene = opts.scene;
  s.strategy = opts.strategy.value_or(s.strategy);
  s.bounces = opts.bounces.value_or(s.bounces);
  s.targetSamples = opts.targetSamples.value_or(s.targetSamples);
  s.importance = opts.importance.value_or(s.importance);
  s.roulette = opts.roulette.value_or(s.roulette);
  s.aperture = opts.aperture.value_or(s.aperture);
  s.energy = opts.energy.value_or(s.energy);
  s.clearShadows = opts.clearShadows.value_or(s.clearShadows);
  s.maxBrightness = opts.maxBrightness.value_or(s.maxBrightness);
  s.history = opts.history.value_or(s.history);
  s.movingHistory = opts.movingHistory.value_or(s.movingHistory);
  s.iterations = opts.iterations.value_or(s.iterations);
  s.smoothEdges = opts.smoothEdges.value_or(s.smoothEdges);
  s.cache = opts.cache.value_or(s.cache);
  s.learnedFilter = opts.learnedFilter.value_or(s.learnedFilter);
  // Without a window, run until the picture is finished.
  if (headless && opts.targetSamples && *opts.targetSamples > 0 && !maxFrames)
    maxFrames = (*opts.targetSamples - 1) / opts.samplesPerFrame + 1;
  if (!opts.photos.empty()) {
    s.targetSamples = std::max(s.targetSamples, 1);
    maxFrames = std::numeric_limits<uint32_t>::max();  // see nextPhoto()
  }
}

void VgeExample::initVulkan() { VgeBase::initVulkan(); }

void VgeExample::getEnabledExtensions() {
  for (const char* name : {VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
                           VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME,
                           VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME}) {
    if (!vgeu::isDeviceExtensionSupported(supportedDeviceExtensions, name)) {
      throw std::runtime_error(
          std::string("this example needs a GPU with ray tracing, missing: ") +
          name);
    }
    enabledDeviceExtensions.push_back(name);
  }
}

void VgeExample::getEnabledFeatures() {
  enabledFeatures.samplerAnisotropy =
      physicalDevice.getFeatures().samplerAnisotropy;
  enabledFeatures.wideLines = physicalDevice.getFeatures().wideLines;
  // Acceleration structures and binding tables are passed by their address.
  features12.bufferDeviceAddress = true;
  allocatorFlags |= VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
  // Neighboring rays hit different materials with different textures.
  features12.descriptorIndexing = false;
  features12.shaderSampledImageArrayNonUniformIndexing = true;
  structureFeatures.accelerationStructure = true;
  pipelineFeatures.rayTracingPipeline = true;
  features12.pNext = &structureFeatures;
  structureFeatures.pNext = &pipelineFeatures;
  // Step 9 adds up derivatives in many threads.
  networksPossible =
      Networks::hasShaders(getShadersPath() + "/slang/path_tracer/") &&
      vgeu::isDeviceExtensionSupported(
          supportedDeviceExtensions,
          VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME) &&
      physicalDevice
          .getFeatures2<vk::PhysicalDeviceFeatures2,
                        vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT>()
          .get<vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT>()
          .shaderBufferFloat32AtomicAdd;
  if (networksPossible) {
    enabledDeviceExtensions.push_back(
        VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    atomicFloat.shaderBufferFloat32AtomicAdd = true;
    pipelineFeatures.pNext = &atomicFloat;
  } else if (opts.settings.cache || opts.settings.learnedFilter) {
    std::cout << "No networks: they need slangc at build time and a GPU with "
                 "VK_EXT_shader_atomic_float"
              << std::endl;
    opts.settings.cache = opts.settings.learnedFilter = false;
  }
  deviceCreatepNextChain = &features12;
}

void VgeExample::prepare() {
  VgeBase::prepare();
  scene = std::make_unique<Scene>(
      physicalDevice, device, globalAllocator->getAllocator(), queue,
      commandPool, getAssetsPath(), opts.settings.scene);
  environment = std::make_unique<Environment>(
      device, globalAllocator->getAllocator(), queue, commandPool,
      scene->hasSky && !scene->whiteSky
          ? getAssetsPath() + "/textures/hdr/tree_lined_driveway_4k.hdr"
          : "",
      scene->whiteSky ? 1.f : 0.f);
  std::cout << "Scene: " << scene->triangleCount << " triangles" << std::endl;
  camera.setViewTarget(scene->camera.position, scene->camera.target);
  camera.setPerspectiveProjection(
      glm::radians(scene->camera.fieldOfView),
      static_cast<float>(width) / static_cast<float>(height), 0.01f, 256.f);
  if (opts.focusDistance <= 0.f)
    opts.focusDistance = scene->camera.focusDistance;

  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    uniformBuffers.push_back(vgeu::createMappedBuffer(
        globalAllocator->getAllocator(), sizeof(FrameUbo),
        vk::BufferUsageFlagBits::eUniformBuffer));
  }
  // The CPU reads the first line to find out what the lens should focus on.
  pathBuffer = std::make_unique<vgeu::VgeuBuffer>(
      globalAllocator->getAllocator(), 2 * sizeof(glm::vec4),
      2 * kShownPaths * kLinesPerPath, vk::BufferUsageFlagBits::eStorageBuffer,
      VMA_MEMORY_USAGE_AUTO,
      VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
          VMA_ALLOCATION_CREATE_MAPPED_BIT);
  createEnergyTable();
  queryPool = vk::raii::QueryPool(
      device, vk::QueryPoolCreateInfo({}, vk::QueryType::eTimestamp,
                                      kTimestamps * MAX_CONCURRENT_FRAMES));
  orbitAngle = opts.orbitFrom;
  if (opts.orbitFrom != 0.f) moveCamera();
  if (!opts.photos.empty()) placePhotoCamera();
  createDescriptors();
  createRayTracingPipeline();
  createShaderBindingTable();
  createDisplayPipelines();
  if (opts.showPaths.size() == 2) {
    chosenPixel = glm::uvec2(opts.showPaths[0], opts.showPaths[1]);
    pathsWanted = true;
  }
  prepared = true;
}

// ---------------------------------------------------------------------------
// Resources

// Which part of the light a rough white surface reflects with a single bounce,
// see bsdf.glsl. The average of the weights of many random directions.
void VgeExample::createEnergyTable() {
  constexpr int kDirections = 512;
  std::vector<float> table(kEnergySize * kEnergySize);
  const auto lambda = [](float cosine, float alpha) {
    const float c2 = cosine * cosine;
    return 0.5f * (std::sqrt(1.f + alpha * alpha * (1.f - c2) / c2) - 1.f);
  };
  for (int y = 0; y < kEnergySize; y++) {
    const float roughness = (y + 0.5f) / kEnergySize;
    const float alpha = std::max(roughness * roughness, 1e-3f);
    for (int x = 0; x < kEnergySize; x++) {
      const float cosV = (x + 0.5f) / kEnergySize;
      const glm::vec3 V{std::sqrt(1.f - cosV * cosV), 0.f, cosV};
      // As sampleVisibleNormal() in the shader
      const glm::vec3 Vh = glm::normalize(glm::vec3{alpha * V.x, 0.f, V.z});
      const glm::vec3 T1{0.f, 1.f, 0.f};
      const glm::vec3 T2 = glm::cross(Vh, T1);
      float sum = 0.f;
      for (int i = 0; i < kDirections; i++) {
        const float r = std::sqrt((i + 0.5f) / kDirections);
        const float phi = 6.2831853f * halton(i + 1, 2);
        const float t1 = r * std::cos(phi);
        const float s = 0.5f * (1.f + Vh.z);
        const float t2 =
            (1.f - s) * std::sqrt(1.f - t1 * t1) + s * r * std::sin(phi);
        const glm::vec3 Nh =
            t1 * T1 + t2 * T2 +
            std::sqrt(std::max(0.f, 1.f - t1 * t1 - t2 * t2)) * Vh;
        const glm::vec3 H = glm::normalize(
            glm::vec3{alpha * Nh.x, alpha * Nh.y, std::max(0.f, Nh.z)});
        const float cosL = (2.f * glm::dot(V, H) * H - V).z;
        if (cosL <= 1e-4f) continue;
        const float a = 1.f + lambda(cosV, alpha);
        sum += a / (a + lambda(cosL, alpha));
      }
      table[y * kEnergySize + x] = sum / kDirections;
    }
  }
  energyTable = vgeu::createDeviceBuffer(
      device, globalAllocator->getAllocator(), queue, commandPool, table.data(),
      table.size() * sizeof(float), vk::BufferUsageFlagBits::eStorageBuffer);
}

void VgeExample::createAccumulationImage() {
  accumulated = std::make_unique<vgeu::VgeuImage>(
      device, globalAllocator->getAllocator(), vk::Format::eR32G32B32A32Sfloat,
      swapChainData->swapChainExtent, vk::ImageTiling::eOptimal,
      vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eTransferSrc,
      vk::ImageLayout::eUndefined, VMA_MEMORY_USAGE_AUTO,
      VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT,
      vk::ImageAspectFlagBits::eColor, 1);
  vgeu::oneTimeSubmit(
      device, commandPool, queue, [&](const vk::raii::CommandBuffer& cmd) {
        const vk::ImageMemoryBarrier barrier(
            {}, vk::AccessFlagBits::eShaderWrite, vk::ImageLayout::eUndefined,
            vk::ImageLayout::eGeneral, VK_QUEUE_FAMILY_IGNORED,
            VK_QUEUE_FAMILY_IGNORED, accumulated->getImage(),
            {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1});
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTopOfPipe,
                            vk::PipelineStageFlagBits::eRayTracingShaderKHR, {},
                            nullptr, nullptr, barrier);
      });
}

void VgeExample::createDescriptors() {
  using Type = vk::DescriptorType;
  using Stage = vk::ShaderStageFlagBits;
  const auto rays = Stage::eRaygenKHR | Stage::eClosestHitKHR;
  // The numbers of the bindings in the shaders
  descriptors = std::make_unique<vgeu::DescriptorTable>(
      device,
      std::vector<vgeu::Binding>{
          {Type::eAccelerationStructureKHR, rays},
          {Type::eStorageImage, rays},
          {Type::eUniformBuffer, rays | Stage::eVertex | Stage::eCompute},
          {Type::eCombinedImageSampler, rays, kTextures},
          {Type::eStorageBuffer, rays},                   // vertices
          {Type::eStorageBuffer, rays},                   // indices
          {Type::eStorageBuffer, rays},                   // objects
          {Type::eStorageBuffer, rays},                   // materials
          {Type::eCombinedImageSampler, rays},            // sky
          {Type::eStorageBuffer, rays},                   // table of the sky
          {Type::eStorageBuffer, rays},                   // lights
          {Type::eStorageBuffer, rays | Stage::eVertex},  // paths
          {Type::eStorageBuffer, rays},                   // energy
          {Type::eStorageBuffer, rays},                   // asks
          {Type::eStorageBuffer, rays},                   // lessons
          {Type::eStorageBuffer, Stage::eCompute}},       // levels
      MAX_CONCURRENT_FRAMES);
  const vk::DescriptorImageInfo sky = environment->image->descriptorImageInfo(
      *environment->sampler, vk::ImageLayout::eShaderReadOnlyOptimal);
  if (scene->textures.size() > kTextures)
    throw std::runtime_error("too many textures in the scene");
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    descriptors->write(i, 0, scene->topLevel->handle());
    descriptors->write(i, 2, uniformBuffers[i]->descriptorInfo());
  }
  for (uint32_t i = 0; i < kTextures; i++) {
    // No element of the array may stay empty.
    descriptors->writeAll(
        3, i < scene->textures.size() ? scene->textures[i] : sky, i);
  }
  descriptors->writeAll(4, scene->vertexBuffer->descriptorInfo());
  descriptors->writeAll(5, scene->indexBuffer->descriptorInfo());
  descriptors->writeAll(6, scene->objectBuffer->descriptorInfo());
  descriptors->writeAll(7, scene->materialBuffer->descriptorInfo());
  descriptors->writeAll(8, sky);
  descriptors->writeAll(9, environment->table->descriptorInfo());
  descriptors->writeAll(10, scene->lightBuffer->descriptorInfo());
  descriptors->writeAll(11, pathBuffer->descriptorInfo());
  descriptors->writeAll(12, energyTable->descriptorInfo());
  displayDescriptors = std::make_unique<vgeu::DescriptorTable>(
      device,
      std::vector<vgeu::Binding>{{Type::eStorageImage, Stage::eFragment},
                                 {Type::eStorageImage, Stage::eFragment}},
      1);
  realtime = std::make_unique<Realtime>(
      device, globalAllocator->getAllocator(), pipelineCache,
      getShadersPath() + "/path_tracer/", descriptors->layout());
  networks = std::make_unique<Networks>(
      device, globalAllocator->getAllocator(), queue, commandPool,
      pipelineCache, getShadersPath() + "/slang/path_tracer/",
      realtime->layout(), networksPossible);
  windowResized();
}

bool VgeExample::usesNetworks() const {
  const StepSettings& s = opts.settings;
  return s.realtime && (s.cache || s.learnedFilter);
}

Networks::Settings VgeExample::networkSettings() const {
  Networks::Settings n;
  n.cache = opts.settings.cache;
  n.filter = opts.settings.learnedFilter;
  n.moving = glm::vec3(previousCamera) != glm::vec3(lastCamera);
  n.limit = static_cast<float>(opts.settings.maxBrightness);
  return n;
}

// Their buffers are large, so they only exist while something uses them.
void VgeExample::resizeNetworks() {
  networksReady = usesNetworks();
  networks->resize(
      swapChainData->swapChainExtent, networksReady,
      vk::DescriptorImageInfo(nullptr, *accumulated->getImageView(),
                              vk::ImageLayout::eGeneral));
  descriptors->writeAll(13, networks->asks().descriptorInfo());
  descriptors->writeAll(14, networks->lessons().descriptorInfo());
  descriptors->writeAll(15, networks->levels().descriptorInfo());
}

void VgeExample::createRayTracingPipeline() {
  rayLayout = vgeu::createPipelineLayout(
      device, {descriptors->layout(), realtime->layout()},
      {{vk::ShaderStageFlagBits::eRaygenKHR, 0, sizeof(RayConstants)}});

  const std::string shaders = getShadersPath() + "/path_tracer/";
  const auto load = [&](const char* name) {
    auto code = vgeu::readFile(shaders + name);
    return vgeu::createShaderModule(device, code);
  };
  const vk::raii::ShaderModule raygen = load("raygen.rgen.spv");
  const vk::raii::ShaderModule nothing = load("nothing.rmiss.spv");
  const vk::raii::ShaderModule shadow = load("shadow.rmiss.spv");
  const vk::raii::ShaderModule closest = load("closest.rchit.spv");
  using Stage = vk::ShaderStageFlagBits;
  const std::array<vk::PipelineShaderStageCreateInfo, 4> stages{
      vk::PipelineShaderStageCreateInfo({}, Stage::eRaygenKHR, *raygen, "main"),
      vk::PipelineShaderStageCreateInfo({}, Stage::eMissKHR, *nothing, "main"),
      vk::PipelineShaderStageCreateInfo({}, Stage::eMissKHR, *shadow, "main"),
      vk::PipelineShaderStageCreateInfo({}, Stage::eClosestHitKHR, *closest,
                                        "main")};
  // The binding table refers to groups. Those of ray generation and miss
  // shaders have one shader, a hit group could have three: closest hit, any
  // hit and intersection.
  const uint32_t none = VK_SHADER_UNUSED_KHR;
  const auto general = vk::RayTracingShaderGroupTypeKHR::eGeneral;
  const std::array<vk::RayTracingShaderGroupCreateInfoKHR, 4> groups{
      vk::RayTracingShaderGroupCreateInfoKHR(general, 0, none, none, none),
      vk::RayTracingShaderGroupCreateInfoKHR(general, 1, none, none, none),
      vk::RayTracingShaderGroupCreateInfoKHR(general, 2, none, none, none),
      vk::RayTracingShaderGroupCreateInfoKHR(
          vk::RayTracingShaderGroupTypeKHR::eTrianglesHitGroup, none, 3, none,
          none)};
  vk::RayTracingPipelineCreateInfoKHR pipelineCI({}, stages, groups);
  // Only the ray generation shader sends rays, hit shaders never do.
  pipelineCI.maxPipelineRayRecursionDepth = 1;
  pipelineCI.layout = *rayLayout;
  rayPipeline = vk::raii::Pipeline(device, nullptr, pipelineCache, pipelineCI);
}

void VgeExample::createShaderBindingTable() {
  const auto properties =
      physicalDevice
          .getProperties2<vk::PhysicalDeviceProperties2,
                          vk::PhysicalDeviceRayTracingPipelinePropertiesKHR>()
          .get<vk::PhysicalDeviceRayTracingPipelinePropertiesKHR>();
  const auto align = [](vk::DeviceSize value, vk::DeviceSize alignment) {
    return (value + alignment - 1) / alignment * alignment;
  };
  // Three regions, | raygen | nothing, shadow | closest |, and each has to
  // start at a multiple of the base alignment.
  const vk::DeviceSize handleSize = properties.shaderGroupHandleSize;
  const vk::DeviceSize base = properties.shaderGroupBaseAlignment;
  const vk::DeviceSize stride =
      align(handleSize, properties.shaderGroupHandleAlignment);
  const vk::DeviceSize raygenSize = align(stride, base);
  const vk::DeviceSize missSize = align(2 * stride, base);
  const vk::DeviceSize hitSize = align(stride, base);

  bindingTable = vgeu::createMappedBuffer(
      globalAllocator->getAllocator(), raygenSize + missSize + hitSize + base,
      vk::BufferUsageFlagBits::eShaderBindingTableKHR |
          vk::BufferUsageFlagBits::eShaderDeviceAddress);
  const vk::DeviceAddress address = getAddress(device, *bindingTable);
  const vk::DeviceAddress start = align(address, base);
  const std::vector<uint8_t> handles =
      rayPipeline.getRayTracingShaderGroupHandlesKHR<uint8_t>(0, 4,
                                                              4 * handleSize);
  auto* mapped =
      static_cast<uint8_t*>(bindingTable->getMappedData()) + (start - address);
  const std::array<vk::DeviceSize, 4> offsets{
      0, raygenSize, raygenSize + stride, raygenSize + missSize};
  for (size_t i = 0; i < offsets.size(); i++)
    std::memcpy(mapped + offsets[i], &handles[i * handleSize], handleSize);

  // The one of the ray generation shader has to be as long as its stride.
  raygenRegion =
      vk::StridedDeviceAddressRegionKHR(start, raygenSize, raygenSize);
  missRegion =
      vk::StridedDeviceAddressRegionKHR(start + raygenSize, stride, missSize);
  hitRegion = vk::StridedDeviceAddressRegionKHR(start + raygenSize + missSize,
                                                stride, hitSize);
}

void VgeExample::createDisplayPipelines() {
  const std::string shaders = getShadersPath() + "/path_tracer/";
  displayLayout = vgeu::createPipelineLayout(
      device, {displayDescriptors->layout()},
      {{vk::ShaderStageFlagBits::eFragment, 0, sizeof(DisplayConstants)}});
  vgeu::GraphicsPipelineInfo info;
  info.vertexShader = shaders + "display.vert.spv";
  info.fragmentShader = shaders + "display.frag.spv";
  info.layout = *displayLayout;
  info.renderPass = *renderPass;
  info.depthTest = info.depthWrite = false;
  displayPipeline = vgeu::createGraphicsPipeline(device, pipelineCache, info);

  pathsLayout = vgeu::createPipelineLayout(device, {descriptors->layout()});
  info.vertexShader = shaders + "paths.vert.spv";
  info.fragmentShader = shaders + "paths.frag.spv";
  info.layout = *pathsLayout;
  info.topology = vk::PrimitiveTopology::eLineList;
  info.lineWidth = enabledFeatures.wideLines ? 2.f : 1.f;
  info.blend = vgeu::GraphicsPipelineInfo::alphaBlend();
  pathsPipeline = vgeu::createGraphicsPipeline(device, pipelineCache, info);
}

void VgeExample::viewChanged() {
  camera.setAspectRatio(static_cast<float>(width) / static_cast<float>(height));
}

void VgeExample::windowResized() {
  createAccumulationImage();
  const vk::DescriptorImageInfo info(nullptr, *accumulated->getImageView(),
                                     vk::ImageLayout::eGeneral);
  descriptors->writeAll(1, info);
  displayDescriptors->writeAll(0, info);
  realtime->resize(queue, commandPool, swapChainData->swapChainExtent);
  displayDescriptors->writeAll(
      1, vk::DescriptorImageInfo(nullptr, *realtime->result().getImageView(),
                                 vk::ImageLayout::eGeneral));
  resizeNetworks();
  hasHistory = false;
  samples = 0;
}

// ---------------------------------------------------------------------------
// Frame

void VgeExample::updateMouse() {
  const bool pressed = mouseData.left || mouseData.right;
  if (pressed && !mouseWasPressed && !ImGui::GetIO().WantCaptureMouse) {
    chosenPixel =
        glm::uvec2(glm::clamp(mouseData.mousePos, glm::vec2(0.f),
                              glm::vec2(static_cast<float>(width - 1),
                                        static_cast<float>(height - 1))));
    pathsWanted = mouseData.left;
    focusWanted = mouseData.right;
  }
  mouseWasPressed = pressed;
}

void VgeExample::moveCamera() {
  const glm::vec3 target = scene->camera.target;
  const glm::vec3 start = scene->camera.position - target;
  const float a = glm::radians(orbitAngle);
  camera.setViewTarget(
      target + glm::vec3{std::cos(a) * start.x + std::sin(a) * start.z, start.y,
                         std::cos(a) * start.z - std::sin(a) * start.x},
      target);
  viewerTransform.translation = camera.getPosition();
  viewerTransform.rotation = camera.getRotationYXZ();
}

// Evenly over the part of a sphere that is above the table: Fibonacci's spiral
void VgeExample::placePhotoCamera() {
  constexpr float kDistance = 6.6f, kLow = 0.12f, kHigh = 0.96f;
  const float height = kLow + (kHigh - kLow) *
                                  (static_cast<float>(photo) + 0.5f) /
                                  static_cast<float>(opts.photoCount);
  const float angle = 2.3999632f * static_cast<float>(photo);
  const float r = std::sqrt(1.f - height * height);
  const glm::vec3 target{0.f, -0.55f, 0.f};  // up is -y
  camera.setViewTarget(
      target + kDistance *
                   glm::vec3{r * std::cos(angle), -height, r * std::sin(angle)},
      target);
  viewerTransform.translation = camera.getPosition();
  viewerTransform.rotation = camera.getRotationYXZ();
}

void VgeExample::nextPhoto() {
  const std::string name = std::to_string(1000 + photo).substr(1);
  savePicture(opts.photos + "/" + name, false);
  std::ofstream file(opts.photos + "/cameras.txt",
                     photo == 0 ? std::ios::trunc : std::ios::app);
  if (photo == 0) {
    file << "# name use tan(half the angle of view), x and y; then the camera "
            "to the world, 3 x 4 by rows.\n# A pixel at -1 to 1, y down, looks "
            "along (x tan, y tan, 1).\n";
  }
  const glm::mat4 view = camera.getInverseView();
  file << name << ".png " << (photo % 9 == 4 ? "test" : "train") << " "
       << ubo.lens.x << " " << ubo.lens.y;
  for (int row = 0; row < 3; row++)
    for (int column = 0; column < 4; column++) file << " " << view[column][row];
  file << "\n";
  photo++;
  if (photo < opts.photoCount)
    placePhotoCamera();
  else
    maxFrames = getSubmittedFrames();
}

void VgeExample::updateUniforms() {
  const StepSettings& s = opts.settings;
  ubo.inverseView = camera.getInverseView();
  ubo.view = camera.getView();
  ubo.projection = camera.getProjection();
  ubo.lens =
      glm::vec4(1.f / ubo.projection[0][0], 1.f / ubo.projection[1][1],
                s.integrator == 3 ? s.aperture : 0.f, opts.focusDistance);
  ubo.environment = glm::vec4(scene->hasSky ? opts.skyIntensity : 0.f,
                              opts.skyRotation, 0.f, 0.f);
  ubo.repair = glm::uvec4(s.energy, s.clearShadows, s.history, opts.blackSky);
  if (!scene->hasSky) ubo.environment.x = 0.f;
  if (scene->whiteSky) ubo.environment.x = 1.f;
  if (s.realtime) {
    ubo.lens.z = 0.f;  // everything is sharp
    ubo.learned = glm::uvec4(s.cache, s.learnedFilter,
                             s.cache ? Networks::kCacheLessons : 0,
                             Networks::kFilterLessons);
  } else {
    ubo.learned = glm::uvec4(0);
  }
  ubo.frame = glm::uvec4(0, 0, opts.seed, scene->lights.size());
  ubo.mode = glm::uvec4(s.integrator, opts.view, s.strategy, s.bounces);
  ubo.flags =
      glm::uvec4(s.importance, s.roulette, s.antialiasing, s.maxBrightness);
  ubo.environmentSize =
      glm::uvec4(environment->tableWidth, environment->tableHeight, 0, 0);
  // Anything else than before: the samples so far belong to another picture.
  if (std::memcmp(&ubo, &lastUbo, sizeof(ubo)) != 0) {
    lastUbo = ubo;
    samples = 0;
  }
  if (s.realtime && s.cache && networks->cacheSteps() < kFirstLessons)
    samples = 0;
  if (samples == 0) renderSeconds = 0.f;

  samplesThisFrame = opts.samplesPerFrame;
  if (s.targetSamples > 0) {
    samplesThisFrame = std::min(
        samplesThisFrame, static_cast<uint32_t>(std::max(
                              s.targetSamples - static_cast<int>(samples), 0)));
  }
  // Without randomness one sample says it all.
  if (!s.antialiasing && s.integrator != 3)
    samplesThisFrame = samples == 0 ? 1 : 0;
  FrameUbo current = ubo;
  if (s.realtime) {
    // Never finished: the camera may move at any time.
    samplesThisFrame = 1;
    current.realtime =
        glm::uvec4(1, frameNumber, opts.show, hasHistory ? 1 : 0);
    const uint32_t i = 1 + frameNumber % 64;
    current.jitter = glm::vec4(halton(i, 2) - 0.5f, halton(i, 3) - 0.5f,
                               static_cast<float>(s.movingHistory), 0.f);
    current.previousViewProjection = previousViewProjection;
    current.previousCamera = previousCamera;
    previousViewProjection = ubo.projection * ubo.view;
    lastCamera = previousCamera;
    previousCamera = glm::vec4(camera.getPosition(), 1.f);
    realtime->nextFrame();
  }
  hasHistory = s.realtime;
  frameNumber++;
  current.frame.x = samples;
  current.frame.y = samplesThisFrame;
  std::memcpy(uniformBuffers[currentFrameIndex]->getMappedData(), &current,
              sizeof(current));
  if (samplesThisFrame > 0 && samples > 0) renderSeconds += frameTimer;
}

void VgeExample::render() {
  if (!prepared) return;
  updateMouse();
  const vk::Result result =
      device.waitForFences(*waitFences[currentFrameIndex], VK_TRUE,
                           std::numeric_limits<uint64_t>::max());
  assert(result != vk::Result::eTimeout && "Timed out: waitFence");
  device.resetFences(*waitFences[currentFrameIndex]);
  prepareFrame();
  readTimes();
  if (usesNetworks() != networksReady) {
    device.waitIdle();
    resizeNetworks();
  }
  if (opts.orbit != 0.f && !paused && drawnFrames > 1) {
    orbitAngle += opts.orbit * std::min(frameTimer, 0.1f);
    moveCamera();
  }
  updateUniforms();
  if (pathsWanted || focusWanted) {
    tracePathsOfPixel();
    if (opts.moveCamera.size() == 6) {
      const auto& m = opts.moveCamera;
      camera.setViewTarget(glm::vec3{m[0], m[1], m[2]},
                           glm::vec3{m[3], m[4], m[5]});
      viewerTransform.translation = camera.getPosition();
      viewerTransform.rotation = camera.getRotationYXZ();
      opts.moveCamera.clear();
      updateUniforms();
    }
  }
  recordCommands();

  const vk::PipelineStageFlags waitStage =
      vk::PipelineStageFlagBits::eColorAttachmentOutput;
  queue.submit(vk::SubmitInfo(*presentCompleteSemaphores[currentFrameIndex],
                              waitStage, *drawCmdBuffers[currentFrameIndex],
                              *renderCompleteSemaphores[currentFrameIndex]),
               *waitFences[currentFrameIndex]);
  submitFrame();
  samples += samplesThisFrame;
  if (!opts.photos.empty() && photo < opts.photoCount &&
      samples >= static_cast<uint32_t>(opts.settings.targetSamples))
    nextPhoto();
}

void VgeExample::readTimes() {
  if (drawnFrames++ < MAX_CONCURRENT_FRAMES) return;
  const auto stamps =
      queryPool
          .getResults<uint64_t>(currentFrameIndex * kTimestamps, kTimestamps,
                                kTimestamps * sizeof(uint64_t),
                                sizeof(uint64_t), vk::QueryResultFlagBits::e64)
          .second;
  const float period =
      physicalDevice.getProperties().limits.timestampPeriod * 1e-6f;
  for (size_t i = 0; i < gpuTimes.size(); i++) {
    const float ms = static_cast<float>(stamps[i + 1] - stamps[i]) * period;
    gpuTimes[i] += (ms - gpuTimes[i]) * (drawnFrames < 10 ? 1.f : 0.05f);
  }
}

// The same shaders as for the picture, but every invocation follows another
// path of one pixel and writes down where it goes.
void VgeExample::tracePathsOfPixel() {
  device.waitIdle();
  vgeu::oneTimeSubmit(
      device, commandPool, queue, [&](const vk::raii::CommandBuffer& cmd) {
        cmd.bindPipeline(vk::PipelineBindPoint::eRayTracingKHR, *rayPipeline);
        cmd.bindDescriptorSets(
            vk::PipelineBindPoint::eRayTracingKHR, *rayLayout, 0,
            {(*descriptors)[currentFrameIndex], realtime->set()}, nullptr);
        cmd.pushConstants<RayConstants>(
            *rayLayout, vk::ShaderStageFlagBits::eRaygenKHR, 0,
            RayConstants{chosenPixel, 1, kLinesPerPath});
        cmd.traceRaysKHR(raygenRegion, missRegion, hitRegion, {}, kShownPaths,
                         1, 1);
        vgeu::memoryBarrier(
            cmd, vk::PipelineStageFlagBits::eRayTracingShaderKHR,
            vk::AccessFlagBits::eShaderWrite,
            vk::PipelineStageFlagBits::eHost |
                vk::PipelineStageFlagBits::eVertexShader,
            vk::AccessFlagBits::eHostRead | vk::AccessFlagBits::eShaderRead);
      });
  if (focusWanted) {
    pathBuffer->invalidate();
    // Position and color of the start, position of the end of the first line
    const glm::vec4 end =
        static_cast<const glm::vec4*>(pathBuffer->getMappedData())[2];
    const float distance =
        (camera.getView() * glm::vec4(glm::vec3(end), 1.f)).z;
    if (distance > 0.f) opts.focusDistance = distance;
  }
  if (pathsWanted) pathsVisible = true;
  pathsWanted = focusWanted = false;
}

void VgeExample::recordCommands() {
  const vk::raii::CommandBuffer& cmd = drawCmdBuffers[currentFrameIndex];
  const vk::Extent2D extent = swapChainData->swapChainExtent;
  cmd.begin({});
  const uint32_t firstQuery = currentFrameIndex * kTimestamps;
  cmd.resetQueryPool(*queryPool, firstQuery, kTimestamps);
  const StepSettings& s = opts.settings;

  // The frame before may still show or add to the picture.
  vgeu::memoryBarrier(
      cmd,
      vk::PipelineStageFlagBits::eRayTracingShaderKHR |
          vk::PipelineStageFlagBits::eComputeShader |
          vk::PipelineStageFlagBits::eFragmentShader,
      vk::AccessFlagBits::eShaderWrite,
      vk::PipelineStageFlagBits::eRayTracingShaderKHR,
      vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);
  const auto stamp = [&](uint32_t i) {
    cmd.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, *queryPool,
                       firstQuery + i);
  };
  const auto traceRays = [&](uint32_t mode, uint32_t x, uint32_t y) {
    cmd.bindPipeline(vk::PipelineBindPoint::eRayTracingKHR, *rayPipeline);
    cmd.bindDescriptorSets(vk::PipelineBindPoint::eRayTracingKHR, *rayLayout, 0,
                           {(*descriptors)[currentFrameIndex], realtime->set()},
                           nullptr);
    cmd.pushConstants<RayConstants>(*rayLayout,
                                    vk::ShaderStageFlagBits::eRaygenKHR, 0,
                                    RayConstants{glm::uvec2(0), mode, 0});
    // Like a dispatch: the ray generation shader runs once per pixel.
    cmd.traceRaysKHR(raygenRegion, missRegion, hitRegion, {}, x, y, 1);
  };
  const Networks::Settings network = networkSettings();
  stamp(0);
  if (usesNetworks()) {
    traceRays(2, ubo.learned.z + ubo.learned.w, 1);
    networks->learnCache(cmd, realtime->set(), network);
  }
  stamp(1);
  if (samplesThisFrame > 0) traceRays(0, extent.width, extent.height);
  stamp(2);
  if (s.realtime && s.cache) networks->answer(cmd, realtime->set(), network);
  stamp(3);
  if (s.realtime) {
    // Two of the pictures to look at come from the middle of the way.
    const bool chooses = s.learnedFilter && opts.show != 2;
    const int iterations = opts.show == 2 ? 0
                           : chooses      ? Networks::kFilterPasses
                                          : s.iterations;
    realtime->record(
        cmd, (*descriptors)[currentFrameIndex], iterations,
        s.smoothEdges && opts.show != 2 && opts.show != 3, *queryPool,
        firstQuery + 4,
        chooses ? [&] { networks->chooseFilter(cmd, realtime->set(), network); }
                : std::function<void()>());
    vgeu::memoryBarrier(cmd, vk::PipelineStageFlagBits::eComputeShader,
                        vk::AccessFlagBits::eShaderWrite,
                        vk::PipelineStageFlagBits::eFragmentShader,
                        vk::AccessFlagBits::eShaderRead);
  } else {
    for (uint32_t i = 4; i < kTimestamps; i++) stamp(i);
  }
  vgeu::memoryBarrier(cmd, vk::PipelineStageFlagBits::eRayTracingShaderKHR,
                      vk::AccessFlagBits::eShaderWrite,
                      vk::PipelineStageFlagBits::eFragmentShader,
                      vk::AccessFlagBits::eShaderRead);

  std::array<vk::ClearValue, 2> clearValues;
  clearValues[1].depthStencil = vk::ClearDepthStencilValue(1.f, 0);
  cmd.beginRenderPass(
      vk::RenderPassBeginInfo(*renderPass, *frameBuffers[currentImageIndex],
                              vk::Rect2D({0, 0}, extent), clearValues),
      vk::SubpassContents::eInline);
  vgeu::setFullViewport(cmd, extent);
  cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *displayPipeline);
  cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *displayLayout, 0,
                         (*displayDescriptors)[0], nullptr);
  cmd.pushConstants<DisplayConstants>(
      *displayLayout, vk::ShaderStageFlagBits::eFragment, 0,
      DisplayConstants{opts.exposure, opts.tonemap ? 1u : 0u,
                       pathsVisible ? 0.55f : 1.f,
                       s.realtime ? opts.split * extent.width : 0.f});
  cmd.draw(3, 1, 0, 0);
  if (pathsVisible) {
    cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *pathsPipeline);
    cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *pathsLayout, 0,
                           (*descriptors)[currentFrameIndex], nullptr);
    cmd.draw(2 * kLinesPerPath * shownPathCount, 1, 0, 0);
  }
  drawUI(cmd);
  cmd.endRenderPass();
  cmd.end();
}

// Reads the picture back: as it is on the screen, and with the real
// brightness values.
void VgeExample::savePicture(const std::string& path, bool withLight) {
  device.waitIdle();
  const vk::Extent2D extent = swapChainData->swapChainExtent;
  const size_t count = size_t{extent.width} * extent.height;
  vgeu::VgeuBuffer buffer(
      globalAllocator->getAllocator(), count * sizeof(glm::vec4), 1,
      vk::BufferUsageFlagBits::eTransferDst, VMA_MEMORY_USAGE_AUTO,
      VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
          VMA_ALLOCATION_CREATE_MAPPED_BIT);
  vgeu::oneTimeSubmit(
      device, commandPool, queue, [&](const vk::raii::CommandBuffer& cmd) {
        vgeu::memoryBarrier(cmd,
                            vk::PipelineStageFlagBits::eRayTracingShaderKHR |
                                vk::PipelineStageFlagBits::eComputeShader,
                            vk::AccessFlagBits::eShaderWrite,
                            vk::PipelineStageFlagBits::eTransfer,
                            vk::AccessFlagBits::eTransferRead);
        cmd.copyImageToBuffer(
            // What the larger part of the window shows
            opts.settings.realtime && opts.split >= 0.5f
                ? realtime->result().getImage()
                : accumulated->getImage(),
            vk::ImageLayout::eGeneral, buffer.getBuffer(),
            vk::BufferImageCopy(0, 0, 0,
                                {vk::ImageAspectFlagBits::eColor, 0, 0, 1}, {},
                                vk::Extent3D(extent, 1)));
        vgeu::memoryBarrier(cmd, vk::PipelineStageFlagBits::eTransfer,
                            vk::AccessFlagBits::eTransferWrite,
                            vk::PipelineStageFlagBits::eHost,
                            vk::AccessFlagBits::eHostRead);
      });
  buffer.invalidate();
  const auto* sums = static_cast<const glm::vec4*>(buffer.getMappedData());
  std::vector<glm::vec3> light(count);
  std::vector<uint8_t> screen(3 * count);
  for (size_t i = 0; i < count; i++) {
    light[i] = glm::vec3(sums[i]) / std::max(sums[i].w, 1.f);
    // The same as in display.frag
    glm::vec3 c = light[i] * opts.exposure;
    if (opts.tonemap)
      c = c * (2.51f * c + 0.03f) / (c * (2.43f * c + 0.59f) + 0.14f);
    c = glm::pow(glm::clamp(c, 0.f, 1.f), glm::vec3{1.f / 2.2f});
    for (int k = 0; k < 3; k++)
      screen[3 * i + k] = static_cast<uint8_t>(c[k] * 255.f + 0.5f);
  }
  const std::filesystem::path parent =
      std::filesystem::path(path).parent_path();
  if (!parent.empty()) std::filesystem::create_directories(parent);
  const int w = static_cast<int>(extent.width);
  const int h = static_cast<int>(extent.height);
  if (!stbi_write_png((path + ".png").c_str(), w, h, 3, screen.data(), 3 * w) ||
      (withLight &&
       !stbi_write_hdr((path + ".hdr").c_str(), w, h, 3, &light[0].x)))
    throw std::runtime_error("failed to write " + path);
  message = "saved " + path + (withLight ? ".png and .hdr" : ".png");
  std::cout << message << ", " << samples << " samples per pixel" << std::endl;
}

void VgeExample::renderLoopEnding() {
  if (!opts.output.empty() && !restart) savePicture(opts.output);
  if (maxFrames) {
    std::cout << "GPU: lessons " << gpuTimes[0] << " ms, rays " << gpuTimes[1]
              << " ms, answers " << gpuTimes[2] << " ms, time " << gpuTimes[3]
              << " ms, neighbors " << gpuTimes[4] << " ms, edges "
              << gpuTimes[5] << " ms, camera at " << orbitAngle << " degrees"
              << std::endl;
  }
  if (opts.checkGradients && usesNetworks()) {
    device.waitIdle();
    if (networks->checkGradients(realtime->set(), networkSettings()) > 0)
      throw std::runtime_error("some derivatives are wrong");
  }
}

void VgeExample::onUpdateUIOverlay() {
  ImGui::SetWindowSize(ImVec2(400.f, 640.f), ImGuiCond_FirstUseEver);
  StepSettings& s = opts.settings;
  int stepIndex = opts.step - 1;
  if (ImGui::Combo("step", &stepIndex, kStepNames,
                   static_cast<int>(Step::kCount))) {
    opts.step = stepIndex + 1;
    const std::string before = s.scene;
    s = settingsOf(static_cast<Step>(opts.step));
    pathsVisible = false;
    if (s.scene != before) {
      opts.focusDistance = 0.f;
      restart = true;
    }
  }
  if (ImGui::BeginCombo("scene", s.scene.c_str())) {
    for (const std::string& name : Scene::names()) {
      if (ImGui::Selectable(name.c_str(), name == s.scene) && name != s.scene) {
        s.scene = name;
        opts.focusDistance = 0.f;
        restart = true;
      }
    }
    ImGui::EndCombo();
  }
  ImGui::Text("%u samples per pixel, %.1f s", samples, renderSeconds);
  if (s.targetSamples > 0) {
    ImGui::ProgressBar(static_cast<float>(samples) /
                       static_cast<float>(s.targetSamples));
  }

  if (ImGui::CollapsingHeader("mouse", ImGuiTreeNodeFlags_DefaultOpen)) {
    ImGui::TextUnformatted("left: show the paths of a pixel");
    ImGui::TextUnformatted("right: focus on what is there");
    if (pathsVisible) {
      ImGui::SliderInt("paths", &shownPathCount, 1, kShownPaths);
      ImGui::TextUnformatted("Move the camera to see them from the side.");
      ImGui::TextUnformatted("green: sees a light, red: in the shadow");
      if (ImGui::Button("hide paths")) pathsVisible = false;
    }
  }

  if (ImGui::CollapsingHeader("method", ImGuiTreeNodeFlags_DefaultOpen)) {
    ImGui::Combo("answer", &s.integrator,
                 "cast rays\0direct light\0Whitted\0path tracing\0");
    if (s.integrator == 0) {
      ImGui::Combo("view", &opts.view,
                   "color\0normal\0distance\0object\0place on triangle\0");
    }
    if (s.integrator >= 2) ImGui::SliderInt("bounces", &s.bounces, 0, 32);
    if (s.integrator == 3) {
      ImGui::Combo("find light", &s.strategy,
                   "by chance\0choose lights\0both (MIS)\0");
      ImGui::Checkbox("directions by material", &s.importance);
      ImGui::Checkbox("Russian roulette", &s.roulette);
      ImGui::SliderInt("limit brightness", &s.maxBrightness, 0, 50);
      ImGui::Checkbox("energy of rough metal", &s.energy);
      ImGui::Checkbox("clear shadows of glass", &s.clearShadows);
      ImGui::Checkbox("real time", &s.realtime);
      if (!s.realtime) {
        ImGui::SliderInt("samples per frame", &opts.samplesPerFrame, 1, 16);
        ImGui::InputInt("stop after samples", &s.targetSamples, 64, 1024);
      }
      s.targetSamples = std::max(s.targetSamples, 0);
    }
    ImGui::Checkbox("antialiasing", &s.antialiasing);
  }
  if (s.realtime &&
      ImGui::CollapsingHeader("real time", ImGuiTreeNodeFlags_DefaultOpen)) {
    ImGui::Text("rays %.2f, time %.2f, neighbors %.2f, edges %.2f ms",
                gpuTimes[1], gpuTimes[3], gpuTimes[4], gpuTimes[5]);
    if (networksPossible) {
      if (usesNetworks()) {
        ImGui::Text("lessons %.2f, answers of the cache %.2f ms", gpuTimes[0],
                    gpuTimes[2]);
      }
      ImGui::Checkbox("cache of light", &s.cache);
      ImGui::SameLine();
      ImGui::Checkbox("learned filter", &s.learnedFilter);
    }
    ImGui::SliderFloat("split", &opts.split, 0.f, 1.f);
    ImGui::TextUnformatted("right: average, starts again when you move");
    ImGui::Combo("picture", &opts.show,
                 "result\0input: one path per pixel\0after time\0after "
                 "neighbors\0length of history\0variance\0normal\0color\0"
                 "light\0width of the filter\0only the cache\0");
    ImGui::SliderInt("frames in average", &s.history, 0, 128);
    ImGui::SliderInt("frames in motion", &s.movingHistory, 1, 128);
    ImGui::SliderInt("passes over neighbors", &s.iterations, 0, 6);
    ImGui::Checkbox("smooth edges", &s.smoothEdges);
    ImGui::SliderFloat("orbit", &opts.orbit, -90.f, 90.f);
  }
  if (ImGui::CollapsingHeader("camera and light",
                              ImGuiTreeNodeFlags_DefaultOpen)) {
    if (s.integrator == 3) {
      ImGui::SliderFloat("aperture", &s.aperture, 0.f, 0.3f);
      ImGui::SliderFloat("focus distance", &opts.focusDistance, 0.5f, 20.f);
    }
    ImGui::SliderFloat("exposure", &opts.exposure, 0.05f, 10.f, "%.2f",
                       ImGuiSliderFlags_Logarithmic);
    ImGui::Checkbox("tone mapping", &opts.tonemap);
    if (scene->hasSky) {
      ImGui::SliderFloat("sky", &opts.skyIntensity, 0.f, 4.f);
      ImGui::SliderFloat("turn sky", &opts.skyRotation, 0.f, 1.f);
    }
  }
  if (ImGui::Button("save picture"))
    savePicture("path_tracer_" + s.scene + "_" + std::to_string(samples));
  if (!message.empty()) ImGui::TextWrapped("%s", message.c_str());
}

}  // namespace vge

VULKAN_EXAMPLE_MAIN()
