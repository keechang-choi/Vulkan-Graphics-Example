#include "portals.hpp"

// libs
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

// std
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>

namespace vge {
namespace {

const char* const kStepNames[] = {"1 stencil",
                                  "2 mirror",
                                  "3 window",
                                  "4 portal",
                                  "5 mirrors in mirrors",
                                  "6 walk through",
                                  "7 with rays"};
constexpr vk::Format kColorFormat = vk::Format::eR16G16B16A16Sfloat;
constexpr vk::Format kTraceFormat = vk::Format::eR32G32B32A32Sfloat;
constexpr size_t kMaxViews = 96;
constexpr uint32_t kTimestamps = 3;
constexpr float kNear = 0.02f;
// Closer than this, the near plane could cut a hole into a surface.
constexpr float kClose = 0.12f;
const glm::vec4 kNoPlane{0.f, 0.f, 0.f, 1.f};

const std::array<glm::vec3, 4> kKindColors{
    glm::vec3{0.95f, 0.75f, 0.1f}, glm::vec3{0.1f, 0.45f, 1.f},
    glm::vec3{0.1f, 0.8f, 0.45f}, glm::vec3{0.8f, 0.3f, 0.85f}};

glm::vec4 planeThrough(glm::vec3 normal, glm::vec3 point) {
  return glm::vec4(normal, -glm::dot(normal, point));
}

}  // namespace

StepSettings settingsOf(Step step) {
  StepSettings s;
  s.world.windows = step != Step::kMirror && step != Step::kRecursion;
  s.world.portals = step == Step::kStencil || step >= Step::kPortal;
  if (step == Step::kRecursion) {
    s.world.secondMirror = true;
    s.world.portals = false;
    s.depth = 10;
  }
  if (step >= Step::kWalk) {
    s.depth = 4;
    s.foxWalks = true;
  }
  if (step == Step::kRays) s.show = static_cast<int>(Show::kSplit);
  return s;
}

VgeExample::VgeExample() : VgeBase() { title = "Portals Example"; }
VgeExample::~VgeExample() {}

void VgeExample::setupCommandLineParser(CLI::App& app) {
  VgeBase::setupCommandLineParser(app);
  app.add_option("--step", opts.step, "Learning step, see docs/14_portals.md")
      ->check(CLI::Range(1, static_cast<int>(Step::kCount)))
      ->capture_default_str();
  app.add_option("--depth", opts.depth, "Surfaces behind each other")
      ->check(CLI::Range(0, 16));
  app.add_option("--facing", opts.facing,
                 "Step 5 and later: two mirrors or portals facing each other")
      ->check(CLI::IsMember({"mirrors", "portals"}));
  app.add_option("--show", opts.show,
                 "0: rasterized, 1: with rays, 2: half and half, 3: difference")
      ->check(CLI::Range(0, 3));
  app.add_option("--shadows", opts.shadows, "Shadows by rays");
  app.add_option("--light-through", opts.lightThrough,
                 "Sunlight goes through portals and off mirrors");
  app.add_option("--paths", opts.paths, "Path tracing for the rays");
  app.add_option("--show-depth", opts.showDepth,
                 "Color for each stencil value");
  app.add_option("--roughness", opts.roughness, "Of the frosted pane")
      ->check(CLI::Range(0.f, 0.4f));
  app.add_option("--scale", opts.scale,
                 "Pixels per pixel of the screen, squared")
      ->check(CLI::Range(1, 3));
  app.add_option("--rays", opts.rays, "0: do not use ray tracing hardware");
  app.add_flag("--walk", opts.walk, "The camera walks through the portal");
  app.add_option("--walk-from", opts.walkFrom, "Where the walk starts (z)");
  app.add_flag("--paused", opts.paused, "The fox stands still");
}

void VgeExample::setOptions(const std::optional<Options>& options) {
  if (options) {
    opts = *options;
    return;
  }
  StepSettings& s = opts.settings;
  s = settingsOf(static_cast<Step>(opts.step));
  if (!opts.facing.empty()) {
    s.world.secondMirror = opts.facing == "mirrors";
    s.world.facingPortals = opts.facing == "portals";
    s.world.portals |= s.world.facingPortals;
    s.world.mirror = s.world.secondMirror;
    s.world.windows = false;
    s.foxWalks = false;
  }
  s.depth = opts.depth.value_or(s.depth);
  s.show = opts.show.value_or(s.show);
}

void VgeExample::initVulkan() {
  requiresStencil = true;
  const WorldSettings& w = opts.settings.world;
  if (w.secondMirror) {
    camera.setViewTarget(glm::vec3{-0.35f, -1.75f, 0.35f},
                         glm::vec3{-3.3f, -1.35f, 2.6f});
  } else if (w.facingPortals) {
    camera.setViewTarget(glm::vec3{0.45f, -1.8f, -1.2f},
                         glm::vec3{0.f, -1.2f, 3.2f});
  } else if (opts.walk) {
    camera.setViewTarget(glm::vec3{0.f, -1.5f, opts.walkFrom},
                         glm::vec3{0.f, -1.45f, 3.2f});
  } else {
    camera.setViewTarget(glm::vec3{0.75f, -1.9f, -4.4f},
                         glm::vec3{0.3f, -1.25f, 3.f});
  }
  camera.setPerspectiveProjection(
      glm::radians(55.f),
      static_cast<float>(width) / static_cast<float>(height), kNear, 200.f);
  VgeBase::initVulkan();
}

void VgeExample::getEnabledExtensions() {
  // Without these the example still works, but it has no shadows and only the
  // rasterized picture.
  const std::array<const char*, 3> names{
      VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
      VK_KHR_RAY_QUERY_EXTENSION_NAME,
      VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME};
  rayTracing = opts.rays &&
               std::all_of(names.begin(), names.end(), [&](const char* name) {
                 return vgeu::isDeviceExtensionSupported(
                     supportedDeviceExtensions, name);
               });
  if (rayTracing) {
    enabledDeviceExtensions.insert(enabledDeviceExtensions.end(), names.begin(),
                                   names.end());
  }
}

void VgeExample::getEnabledFeatures() {
  enabledFeatures.samplerAnisotropy =
      physicalDevice.getFeatures().samplerAnisotropy;
  enabledFeatures.shaderClipDistance = true;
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
  world = std::make_unique<World>(physicalDevice, device, allocator, queue,
                                  commandPool, getAssetsPath(),
                                  opts.settings.world, rayTracing);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    const auto storage = vk::BufferUsageFlagBits::eStorageBuffer;
    uniformBuffers.push_back(vgeu::createMappedBuffer(
        allocator, sizeof(FrameUbo), vk::BufferUsageFlagBits::eUniformBuffer));
    viewBuffers.push_back(vgeu::createMappedBuffer(
        allocator, kMaxViews * sizeof(ViewData), storage));
    objectBuffers.push_back(vgeu::createMappedBuffer(
        allocator, World::kMaxObjects * sizeof(WorldObject), storage));
    if (rayTracing) {
      topLevels.push_back(std::make_unique<AccelerationStructure>(
          physicalDevice, device, allocator, World::kMaxObjects));
    }
  }
  vk::SamplerCreateInfo samplerCI({}, vk::Filter::eLinear, vk::Filter::eLinear,
                                  vk::SamplerMipmapMode::eLinear);
  samplerCI.addressModeU = vk::SamplerAddressMode::eClampToEdge;
  samplerCI.addressModeV = vk::SamplerAddressMode::eClampToEdge;
  samplerCI.maxLod = VK_LOD_CLAMP_NONE;
  sampler = vk::raii::Sampler(device, samplerCI);
  createDescriptors();
  createPipelines();
  queryPool = vk::raii::QueryPool(
      device, vk::QueryPoolCreateInfo({}, vk::QueryType::eTimestamp,
                                      kTimestamps * MAX_CONCURRENT_FRAMES));
  lastPosition = camera.getPosition();
  prepared = true;
}

// ---------------------------------------------------------------------------
// Resources

void VgeExample::createTargets() {
  const vk::Extent2D window = swapChainData->swapChainExtent;
  const uint32_t scale = static_cast<uint32_t>(opts.scale);
  extent = vk::Extent2D(window.width * scale, window.height * scale);
  copyLevels = 1 + static_cast<uint32_t>(
                       std::log2(std::max(extent.width, extent.height)));
  copyLevels = std::min(copyLevels, 8u);
  const auto create = [&](vk::Format format, vk::ImageUsageFlags usage,
                          vk::ImageAspectFlags aspect, uint32_t levels = 1,
                          vk::Extent2D size = {}) {
    if (size.width == 0) size = extent;
    return std::make_unique<vgeu::VgeuImage>(
        device, globalAllocator->getAllocator(), format, size,
        vk::ImageTiling::eOptimal, usage, vk::ImageLayout::eUndefined,
        VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT,
        aspect, levels);
  };
  using Usage = vk::ImageUsageFlagBits;
  const auto color = vk::ImageAspectFlagBits::eColor;
  sceneColor = create(
      kColorFormat,
      Usage::eColorAttachment | Usage::eSampled | Usage::eTransferSrc, color);
  sceneDepth = create(
      depthFormat, Usage::eDepthStencilAttachment,
      vk::ImageAspectFlagBits::eDepth | vk::ImageAspectFlagBits::eStencil);
  sceneCopy = create(
      kColorFormat, Usage::eTransferDst | Usage::eTransferSrc | Usage::eSampled,
      color, copyLevels);
  // Without rays only the binding needs an image. Many phones cannot filter one
  // with 32 bits.
  traced = create(rayTracing ? kTraceFormat : kColorFormat,
                  Usage::eStorage | Usage::eSampled, color, 1,
                  rayTracing ? extent : vk::Extent2D{1, 1});
  // These two stay in one layout between the frames.
  vgeu::oneTimeSubmit(
      device, commandPool, queue, [&](const vk::raii::CommandBuffer& cmd) {
        const auto toLayout = [&](const vgeu::VgeuImage& image,
                                  vk::ImageLayout layout, uint32_t levels) {
          return vk::ImageMemoryBarrier(
              {}, {}, vk::ImageLayout::eUndefined, layout,
              VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
              image.getImage(), {color, 0, levels, 0, 1});
        };
        const std::array<vk::ImageMemoryBarrier, 3> barriers{
            toLayout(*sceneCopy, vk::ImageLayout::eShaderReadOnlyOptimal,
                     copyLevels),
            toLayout(*sceneColor, vk::ImageLayout::eShaderReadOnlyOptimal, 1),
            toLayout(*traced, vk::ImageLayout::eGeneral, 1)};
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTopOfPipe,
                            vk::PipelineStageFlagBits::eBottomOfPipe, {},
                            nullptr, nullptr, barriers);
      });

  if (!*scenePass) {
    const auto createPass = [&](bool first) {
      const auto load =
          first ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad;
      const auto depthLayout = vk::ImageLayout::eDepthStencilAttachmentOptimal;
      const auto read = vk::ImageLayout::eShaderReadOnlyOptimal;
      const std::array<vk::AttachmentDescription, 2> attachments{
          vk::AttachmentDescription(
              {}, kColorFormat, vk::SampleCountFlagBits::e1, load,
              vk::AttachmentStoreOp::eStore, vk::AttachmentLoadOp::eDontCare,
              vk::AttachmentStoreOp::eDontCare,
              first ? vk::ImageLayout::eUndefined : read, read),
          vk::AttachmentDescription(
              {}, depthFormat, vk::SampleCountFlagBits::e1, load,
              vk::AttachmentStoreOp::eStore, load,
              vk::AttachmentStoreOp::eStore,
              first ? vk::ImageLayout::eUndefined : depthLayout, depthLayout)};
      const vk::AttachmentReference colorReference(
          0, vk::ImageLayout::eColorAttachmentOptimal);
      const vk::AttachmentReference depthReference(1, depthLayout);
      const vk::SubpassDescription subpass({}, vk::PipelineBindPoint::eGraphics,
                                           {}, colorReference, {},
                                           &depthReference);
      const auto output = vk::PipelineStageFlagBits::eColorAttachmentOutput |
                          vk::PipelineStageFlagBits::eEarlyFragmentTests |
                          vk::PipelineStageFlagBits::eLateFragmentTests;
      const auto writes = vk::AccessFlagBits::eColorAttachmentWrite |
                          vk::AccessFlagBits::eDepthStencilAttachmentWrite;
      const auto readers = vk::PipelineStageFlagBits::eFragmentShader |
                           vk::PipelineStageFlagBits::eTransfer;
      const std::array<vk::SubpassDependency, 2> dependencies{
          vk::SubpassDependency(
              VK_SUBPASS_EXTERNAL, 0, output | readers, output, writes,
              writes | vk::AccessFlagBits::eColorAttachmentRead |
                  vk::AccessFlagBits::eDepthStencilAttachmentRead),
          vk::SubpassDependency(0, VK_SUBPASS_EXTERNAL, output,
                                readers | output, writes,
                                vk::AccessFlagBits::eShaderRead |
                                    vk::AccessFlagBits::eTransferRead)};
      return vk::raii::RenderPass(
          device,
          vk::RenderPassCreateInfo({}, attachments, subpass, dependencies));
    };
    scenePass = createPass(true);
    panePass = createPass(false);
  }
  const std::array<vk::ImageView, 2> views{*sceneColor->getImageView(),
                                           *sceneDepth->getImageView()};
  sceneFramebuffer = vk::raii::Framebuffer(
      device, vk::FramebufferCreateInfo({}, *scenePass, views, extent.width,
                                        extent.height, 1));
}

void VgeExample::createDescriptors() {
  using Type = vk::DescriptorType;
  using Stage = vk::ShaderStageFlagBits;
  const auto all = Stage::eVertex | Stage::eFragment | Stage::eCompute;
  std::vector<vgeu::Binding> bindings{
      {Type::eUniformBuffer, all},             // 0 frame
      {Type::eStorageBuffer, all},             // 1 views
      {Type::eStorageBuffer, all},             // 2 objects
      {Type::eStorageBuffer, all},             // 3 vertices
      {Type::eStorageBuffer, all},             // 4 indices
      {Type::eCombinedImageSampler, all},      // 5 texture of the fox
      {Type::eCombinedImageSampler, all},      // 6 copy of the picture
      {Type::eStorageImage, Stage::eCompute},  // 7 result of the rays
      {Type::eUniformBuffer, all},             // 8 unused
  };
  if (rayTracing) bindings.push_back({Type::eAccelerationStructureKHR, all});
  descriptors = std::make_unique<vgeu::DescriptorTable>(device, bindings,
                                                        MAX_CONCURRENT_FRAMES);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    descriptors->write(i, 0, uniformBuffers[i]->descriptorInfo());
    descriptors->write(i, 1, viewBuffers[i]->descriptorInfo());
    descriptors->write(i, 2, objectBuffers[i]->descriptorInfo());
    descriptors->write(i, 8, uniformBuffers[i]->descriptorInfo());
    if (rayTracing) descriptors->write(i, 9, topLevels[i]->handle());
  }
  descriptors->writeAll(3, world->shapes.vertices().descriptorInfo());
  descriptors->writeAll(4, world->shapes.indices().descriptorInfo());
  descriptors->writeAll(5, world->shapes.foxTexture());
  compositeDescriptors = std::make_unique<vgeu::DescriptorTable>(
      device,
      std::vector<vgeu::Binding>{
          {Type::eCombinedImageSampler, Stage::eFragment},
          {Type::eCombinedImageSampler, Stage::eFragment}},
      1);
  windowResized();
}

void VgeExample::windowResized() {
  createTargets();
  const auto read = vk::ImageLayout::eShaderReadOnlyOptimal;
  descriptors->writeAll(6, sceneCopy->descriptorImageInfo(*sampler, read));
  descriptors->writeAll(
      7, vk::DescriptorImageInfo(nullptr, *traced->getImageView(),
                                 vk::ImageLayout::eGeneral));
  compositeDescriptors->writeAll(
      0, sceneColor->descriptorImageInfo(*sampler, read));
  compositeDescriptors->writeAll(
      1, traced->descriptorImageInfo(*sampler, vk::ImageLayout::eGeneral));
  samples = 0;
}

void VgeExample::viewChanged() {
  camera.setAspectRatio(static_cast<float>(width) / static_cast<float>(height));
}

void VgeExample::createPipelines() {
  const std::string shaders = getShadersPath() + "/portals/";
  const auto drawing =
      vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment;
  sceneLayout =
      vgeu::createPipelineLayout(device, {descriptors->layout()},
                                 {{drawing, 0, sizeof(SurfaceConstants)}});

  using Info = vgeu::GraphicsPipelineInfo;
  using Op = vk::StencilOp;
  // Only where the stencil buffer has the value that is set while drawing
  const auto where = [](Op pass) {
    return vk::StencilOpState(Op::eKeep, pass, Op::eKeep, vk::CompareOp::eEqual,
                              0xff, 0xff, 0);
  };
  Info info;
  info.layout = *sceneLayout;
  info.renderPass = *scenePass;
  info.stencilTest = true;
  info.stencil = where(Op::eKeep);
  info.dynamicStates = {vk::DynamicState::eStencilReference};
  const auto create = [&](const char* vert, const char* frag) {
    info.vertexShader = shaders + vert;
    info.fragmentShader = shaders + frag;
    return vgeu::createGraphicsPipeline(device, pipelineCache, info);
  };

  const char* objectShader =
      rayTracing ? "object_rt.frag.spv" : "object.frag.spv";
  info.cullMode = vk::CullModeFlagBits::eBack;
  for (int mirrored = 0; mirrored < 2; mirrored++) {
    // A mirror swaps clockwise and counterclockwise.
    info.frontFace =
        mirrored ? vk::FrontFace::eClockwise : vk::FrontFace::eCounterClockwise;
    info.blend = Info::opaque();
    info.depthWrite = true;
    pipelines.objects[mirrored] = create("object.vert.spv", objectShader);
    info.blend = Info::noColor();
    pipelines.objectDepth[mirrored] =
        create("object.vert.spv", "surface.frag.spv");
    info.blend = Info::alphaBlend();
    info.depthWrite = false;
    pipelines.objectsOver[mirrored] = create("object.vert.spv", objectShader);
  }
  info.cullMode = vk::CullModeFlagBits::eNone;
  pipelines.skyOver = create("fullscreen.vert.spv", "sky.frag.spv");
  info.blend = Info::opaque();
  pipelines.sky = create("fullscreen.vert.spv", "sky.frag.spv");
  info.blend = Info::alphaBlend();
  info.depthTest = false;
  pipelines.tint = create("fullscreen.vert.spv", "color.frag.spv");

  info.depthTest = info.depthWrite = true;
  pipelines.fill = create("surface.vert.spv", "surface.frag.spv");
  info.blend = Info::noColor();
  info.stencil = where(Op::eIncrementAndClamp);
  info.depthWrite = false;
  pipelines.mark = create("surface.vert.spv", "surface.frag.spv");
  info.depthWrite = true;
  info.depthCompare = vk::CompareOp::eAlways;
  info.stencil = where(Op::eDecrementAndClamp);
  pipelines.close = create("surface.vert.spv", "surface.frag.spv");
  info.stencil = where(Op::eKeep);
  pipelines.clearDepth = create("fullscreen.vert.spv", "color.frag.spv");

  info.renderPass = *panePass;
  info.blend = Info::opaque();
  info.depthCompare = vk::CompareOp::eLessOrEqual;
  pipelines.frosted = create("surface.vert.spv", "frosted.frag.spv");

  if (rayTracing) {
    pipelines.trace = vgeu::createComputePipeline(
        device, pipelineCache, shaders + "trace_rt.comp.spv", *sceneLayout);
  }

  compositeLayout = vgeu::createPipelineLayout(
      device, {compositeDescriptors->layout()},
      {{vk::ShaderStageFlagBits::eFragment, 0, sizeof(glm::vec4)}});
  Info composite;
  composite.vertexShader = shaders + "fullscreen.vert.spv";
  composite.fragmentShader = shaders + "composite.frag.spv";
  composite.layout = *compositeLayout;
  composite.renderPass = *renderPass;
  composite.depthTest = composite.depthWrite = false;
  pipelines.composite =
      vgeu::createGraphicsPipeline(device, pipelineCache, composite);
}

// ---------------------------------------------------------------------------
// What the camera sees

// Did the last step of the camera cross a portal? Then it goes on from the
// other one.
void VgeExample::moveCamera() {
  if (opts.walk) {
    viewerTransform.translation +=
        1.2f * frameTimer *
        glm::vec3{std::sin(viewerTransform.rotation.y), 0.f,
                  std::cos(viewerTransform.rotation.y)};
    camera.setViewYXZ(viewerTransform.translation, viewerTransform.rotation);
  }
  const glm::vec3 from = lastPosition, to = camera.getPosition();
  for (const Surface& s : world->surfaces) {
    if (s.kind() != SurfaceKind::kPortal) continue;
    const glm::vec4 plane =
        planeThrough(glm::vec3(s.normal), glm::vec3(s.center));
    const float a = glm::dot(plane, glm::vec4(from, 1.f));
    const float b = glm::dot(plane, glm::vec4(to, 1.f));
    if ((a > 0.f) == (b > 0.f)) continue;
    const glm::vec3 p = glm::mix(from, to, a / (a - b)) - glm::vec3(s.center);
    if (std::abs(glm::dot(p, glm::vec3(s.right))) > s.right.w ||
        std::abs(glm::dot(p, glm::vec3(s.up))) > s.up.w)
      continue;
    // Portals only turn around the vertical axis.
    const float yaw = viewerTransform.rotation.y;
    const glm::vec3 forward =
        glm::mat3(s.transform) * glm::vec3{std::sin(yaw), 0.f, std::cos(yaw)};
    // A bit beyond the other portal. Exactly on it, the next step would seem
    // to go through it again.
    const glm::vec3 beyond =
        to - glm::vec3(s.normal) * (a > 0.f ? 1e-3f : -1e-3f);
    viewerTransform.translation =
        glm::vec3(s.transform * glm::vec4(beyond, 1.f));
    viewerTransform.rotation.y = std::atan2(forward.x, forward.z);
    camera.setViewYXZ(viewerTransform.translation, viewerTransform.rotation);
    break;
  }
  lastPosition = camera.getPosition();
}

// Finds out which surfaces are visible in a view, and plans the views through
// them. Returns the index in nodes, or -1 if there are too many.
int VgeExample::planView(const glm::mat4& inverseView, const glm::vec4& clip,
                         int level, bool mirrored, const vk::Rect2D& scissor,
                         int exit, const glm::vec4& tint,
                         const glm::vec4& pane) {
  if (nodes.size() >= kMaxViews) return -1;
  const int index = static_cast<int>(nodes.size());
  nodes.emplace_back();
  {
    Node& node = nodes.back();
    node.data.inverseView = inverseView;
    node.data.viewProjection =
        camera.getProjection() * glm::inverse(inverseView);
    node.data.clip = clip;
    node.data.pane = pane;
    node.data.tint = tint;
    node.level = level;
    node.mirrored = mirrored;
    node.scissor = scissor;
  }
  if (pane.w > 0.f) return index;  // reflections in panes stay simple

  const glm::vec3 eye = glm::vec3(inverseView[3]);
  const glm::mat4 toScreen = nodes[index].data.viewProjection;
  // Panes last, because they show what is behind them. The far ones first.
  std::vector<uint32_t> order(world->surfaces.size());
  for (uint32_t i = 0; i < order.size(); i++) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
    const Surface &sa = world->surfaces[a], &sb = world->surfaces[b];
    const bool paneA = sa.kind() >= SurfaceKind::kWindow;
    const bool paneB = sb.kind() >= SurfaceKind::kWindow;
    if (paneA != paneB) return paneB;
    return glm::distance(glm::vec3(sa.center), eye) >
           glm::distance(glm::vec3(sb.center), eye);
  });
  for (const uint32_t i : order) {
    if (static_cast<int>(i) == exit) continue;  // the view starts there
    const Surface& s = world->surfaces[i];
    const glm::vec3 normal = glm::vec3(s.normal), center = glm::vec3(s.center);
    const float distance = glm::dot(normal, eye - center);
    if (distance <= 0.f && s.color.w == 0.f) continue;  // back of a mirror
    const float side = distance >= 0.f ? 1.f : -1.f;

    // The visible part: cut off by the plane of the view and by the screen
    std::vector<glm::vec3> corners;
    for (const auto& [x, y] : {std::pair{-1.f, -1.f}, std::pair{1.f, -1.f},
                               std::pair{1.f, 1.f}, std::pair{-1.f, 1.f}}) {
      corners.push_back(center + glm::vec3(s.right) * (x * s.right.w) +
                        glm::vec3(s.up) * (y * s.up.w));
    }
    const auto cut = [&](const auto& inside) {
      std::vector<glm::vec3> kept;
      for (size_t k = 0; k < corners.size(); k++) {
        const glm::vec3 a = corners[k], b = corners[(k + 1) % corners.size()];
        const float da = inside(a), db = inside(b);
        if (da >= 0.f) kept.push_back(a);
        if ((da >= 0.f) != (db >= 0.f))
          kept.push_back(glm::mix(a, b, da / (da - db)));
      }
      corners = kept;
    };
    cut([&](glm::vec3 p) { return glm::dot(clip, glm::vec4(p, 1.f)) - 1e-4f; });
    const glm::vec3 q = eye - center;
    const bool close =
        std::abs(distance) < kClose &&
        std::abs(glm::dot(q, glm::vec3(s.right))) < s.right.w + kClose &&
        std::abs(glm::dot(q, glm::vec3(s.up))) < s.up.w + kClose;
    vk::Rect2D area = scissor;
    if (!close) {
      cut([&](glm::vec3 p) {
        return (toScreen * glm::vec4(p, 1.f)).w - kNear;
      });
      if (corners.size() < 3) continue;
      glm::vec2 low{1.f}, high{-1.f};
      for (const glm::vec3& corner : corners) {
        const glm::vec4 p = toScreen * glm::vec4(corner, 1.f);
        low = glm::min(low, glm::vec2(p) / p.w);
        high = glm::max(high, glm::vec2(p) / p.w);
      }
      const glm::vec2 size{static_cast<float>(extent.width),
                           static_cast<float>(extent.height)};
      low = (glm::clamp(low, -1.f, 1.f) * 0.5f + 0.5f) * size;
      high = (glm::clamp(high, -1.f, 1.f) * 0.5f + 0.5f) * size;
      const int x0 = std::max(static_cast<int>(low.x), scissor.offset.x);
      const int y0 = std::max(static_cast<int>(low.y), scissor.offset.y);
      const int x1 =
          std::min(static_cast<int>(std::ceil(high.x)),
                   scissor.offset.x + static_cast<int>(scissor.extent.width));
      const int y1 =
          std::min(static_cast<int>(std::ceil(high.y)),
                   scissor.offset.y + static_cast<int>(scissor.extent.height));
      if (x1 <= x0 || y1 <= y0) continue;
      area = vk::Rect2D({x0, y0}, {static_cast<uint32_t>(x1 - x0),
                                   static_cast<uint32_t>(y1 - y0)});
    }

    int child = -1;
    const SurfaceKind kind = s.kind();
    if (level < opts.settings.depth && kind != SurfaceKind::kFrosted &&
        opts.step != static_cast<int>(Step::kStencil)) {
      // The only line about mirrors and portals: the camera stands on the
      // other side.
      const glm::mat4 through = s.transform * inverseView;
      // From there, only what is behind the opening counts.
      const glm::vec3 away = glm::mat3(s.transform) * (-side * normal);
      const Surface& other = world->surfaces[s.exit()];
      const bool reflects = kind != SurfaceKind::kPortal;
      child = planView(
          through, planeThrough(away, glm::vec3(other.center)), level + 1,
          mirrored != reflects, area, static_cast<int>(s.exit()),
          kind == SurfaceKind::kMirror ? tint * glm::vec4(glm::vec3{0.92f}, 1.f)
                                       : tint,
          kind == SurfaceKind::kWindow ? glm::vec4(normal, 1.f)
                                       : glm::vec4(0.f));
    }
    nodes[index].openings.push_back({i, close ? side * kClose : 0.f, child});
  }
  return index;
}

void VgeExample::updateBuffers() {
  world->update(time, opts.settings.foxWalks);
  nodes.clear();
  planView(camera.getInverseView(), kNoPlane, 0, false,
           vk::Rect2D({0, 0}, extent), -1, glm::vec4{1.f}, glm::vec4{0.f});

  FrameUbo ubo;
  const glm::mat4& projection = camera.getProjection();
  ubo.lens = glm::vec4(1.f / projection[0][0], 1.f / projection[1][1],
                       static_cast<float>(extent.width),
                       static_cast<float>(extent.height));
  ubo.counts = glm::uvec4(world->surfaces.size(), world->objects.size(),
                          opts.settings.depth, 0);
  ubo.flags = glm::uvec4(opts.shadows, opts.lightThrough, opts.paths, 1);
  // The blur of the copy fits to about 1.5 units behind the pane.
  const float pixels = opts.roughness * 0.45f * extent.height;
  ubo.frosted = glm::vec4(
      opts.roughness,
      std::clamp(std::log2(std::max(pixels, 1.f)) - 1.f, 0.f, copyLevels - 1.f),
      0.f, 0.f);
  std::copy(world->surfaces.begin(), world->surfaces.end(),
            ubo.surfaces.begin());

  // Rays average over all frames in which nothing has changed.
  if (std::memcmp(&ubo, &lastUbo, sizeof(ubo)) != 0 ||
      std::memcmp(&nodes[0].data, &lastView, sizeof(lastView)) != 0 ||
      time != lastTime)
    samples = 0;
  lastUbo = ubo;
  lastView = nodes[0].data;
  lastTime = time;
  ubo.counts.w = samples;

  std::memcpy(uniformBuffers[currentFrameIndex]->getMappedData(), &ubo,
              sizeof(ubo));
  auto* views =
      static_cast<ViewData*>(viewBuffers[currentFrameIndex]->getMappedData());
  for (size_t i = 0; i < nodes.size(); i++) views[i] = nodes[i].data;
  std::memcpy(objectBuffers[currentFrameIndex]->getMappedData(),
              world->objects.data(),
              world->objects.size() * sizeof(WorldObject));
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

  if (drawnFrames >= MAX_CONCURRENT_FRAMES) {
    const auto stamps = queryPool
                            .getResults<uint64_t>(
                                currentFrameIndex * kTimestamps, kTimestamps,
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
  drawnFrames++;

  if (!paused && !opts.paused) time += std::min(frameTimer, 0.1f);
  moveCamera();
  updateBuffers();
  recordCommands();

  const vk::PipelineStageFlags waitStage =
      vk::PipelineStageFlagBits::eColorAttachmentOutput;
  queue.submit(vk::SubmitInfo(*presentCompleteSemaphores[currentFrameIndex],
                              waitStage, *drawCmdBuffers[currentFrameIndex],
                              *renderCompleteSemaphores[currentFrameIndex]),
               *waitFences[currentFrameIndex]);
  submitFrame();
  if (drawsRays()) samples++;
}

void VgeExample::recordCommands() {
  const vk::raii::CommandBuffer& cmd = drawCmdBuffers[currentFrameIndex];
  cmd.begin({});
  const uint32_t firstQuery = currentFrameIndex * kTimestamps;
  cmd.resetQueryPool(*queryPool, firstQuery, kTimestamps);
  using Stage = vk::PipelineStageFlagBits;
  using Access = vk::AccessFlagBits;

  if (rayTracing) {
    // The fox has moved, so the tree above all objects is built again.
    topLevels[currentFrameIndex]->rebuild(cmd, world->instances);
    vgeu::memoryBarrier(cmd, Stage::eAccelerationStructureBuildKHR,
                        Access::eAccelerationStructureWriteKHR,
                        Stage::eFragmentShader | Stage::eComputeShader,
                        Access::eAccelerationStructureReadKHR);
  }
  cmd.writeTimestamp(Stage::eBottomOfPipe, *queryPool, firstQuery);

  if (drawsRaster()) {
    drawCalls = 0;
    std::array<vk::ClearValue, 2> clearValues;
    clearValues[1].depthStencil = vk::ClearDepthStencilValue(1.f, 0);
    cmd.beginRenderPass(
        vk::RenderPassBeginInfo(*scenePass, *sceneFramebuffer,
                                vk::Rect2D({0, 0}, extent), clearValues),
        vk::SubpassContents::eInline);
    vgeu::setFullViewport(cmd, extent);
    cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *sceneLayout, 0,
                           (*descriptors)[currentFrameIndex], nullptr);
    cmd.bindIndexBuffer(world->shapes.indices().getBuffer(), 0,
                        vk::IndexType::eUint32);
    recordNode(cmd, 0);
    cmd.endRenderPass();
    recordFrosted(cmd);
  }
  cmd.writeTimestamp(Stage::eBottomOfPipe, *queryPool, firstQuery + 1);

  if (drawsRays()) {
    vgeu::memoryBarrier(cmd, Stage::eComputeShader | Stage::eFragmentShader,
                        Access::eShaderWrite, Stage::eComputeShader,
                        Access::eShaderRead | Access::eShaderWrite);
    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipelines.trace);
    cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *sceneLayout, 0,
                           (*descriptors)[currentFrameIndex], nullptr);
    cmd.dispatch((extent.width + 7) / 8, (extent.height + 7) / 8, 1);
    vgeu::memoryBarrier(cmd, Stage::eComputeShader, Access::eShaderWrite,
                        Stage::eFragmentShader, Access::eShaderRead);
  }
  cmd.writeTimestamp(Stage::eBottomOfPipe, *queryPool, firstQuery + 2);

  std::array<vk::ClearValue, 2> clearValues;
  clearValues[1].depthStencil = vk::ClearDepthStencilValue(1.f, 0);
  cmd.beginRenderPass(
      vk::RenderPassBeginInfo(
          *renderPass, *frameBuffers[currentImageIndex],
          vk::Rect2D({0, 0}, swapChainData->swapChainExtent), clearValues),
      vk::SubpassContents::eInline);
  vgeu::setFullViewport(cmd, swapChainData->swapChainExtent);
  cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *pipelines.composite);
  cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *compositeLayout, 0,
                         (*compositeDescriptors)[0], nullptr);
  struct {
    int show;
    float split, scale, pad;
  } constants{rayTracing ? opts.settings.show : 0, opts.split,
              static_cast<float>(opts.scale), 0.f};
  cmd.pushConstants<decltype(constants)>(
      *compositeLayout, vk::ShaderStageFlagBits::eFragment, 0, constants);
  cmd.draw(3, 1, 0, 0);
  drawUI(cmd);
  cmd.endRenderPass();
  cmd.end();
}

void VgeExample::recordObjects(const vk::raii::CommandBuffer& cmd, int index,
                               const vk::raii::Pipeline& pipeline) {
  cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *pipeline);
  SurfaceConstants constants;
  constants.view = static_cast<uint32_t>(index);
  cmd.pushConstants<SurfaceConstants>(
      *sceneLayout,
      vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment, 0,
      constants);
  for (uint32_t i = 0; i < world->objects.size(); i++) {
    const WorldObject& object = world->objects[i];
    // The number of the instance tells the shader which object it is.
    cmd.drawIndexed(world->shapes[world->objectMeshes[i]].indexCount, 1,
                    object.firstIndex, static_cast<int32_t>(object.firstVertex),
                    i);
    drawCalls++;
  }
}

void VgeExample::recordSurface(const vk::raii::CommandBuffer& cmd, int index,
                               const Node::Opening& opening,
                               const vk::raii::Pipeline& pipeline, int stencil,
                               const glm::vec4& color) {
  cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *pipeline);
  cmd.setStencilReference(vk::StencilFaceFlagBits::eFrontAndBack,
                          static_cast<uint32_t>(stencil));
  SurfaceConstants constants;
  constants.view = static_cast<uint32_t>(index);
  constants.surface = opening.surface;
  constants.thickness = opening.thickness;
  constants.color = color;
  cmd.pushConstants<SurfaceConstants>(
      *sceneLayout,
      vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment, 0,
      constants);
  cmd.draw(opening.thickness == 0.f ? 6 : 36, 1, 0, 0);
  drawCalls++;
}

// Draws one view into the pixels that have its stencil value, then the views
// through its surfaces.
void VgeExample::recordNode(const vk::raii::CommandBuffer& cmd, int index) {
  const Node& node = nodes[index];
  const auto both = vk::StencilFaceFlagBits::eFrontAndBack;
  const auto level = static_cast<uint32_t>(node.level);
  const auto fullscreen = [&](const vk::raii::Pipeline& pipeline,
                              uint32_t stencil,
                              const glm::vec4& color = glm::vec4{0.f}) {
    cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *pipeline);
    cmd.setStencilReference(both, stencil);
    SurfaceConstants constants;
    constants.view = static_cast<uint32_t>(index);
    constants.color = color;
    cmd.pushConstants<SurfaceConstants>(
        *sceneLayout,
        vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment,
        0, constants);
    cmd.draw(3, 1, 0, 0);
    drawCalls++;
  };

  cmd.setScissor(0, node.scissor);
  cmd.setStencilReference(both, level);
  if (node.data.pane.w > 0.f) {
    // A reflection over what is already there. Every pixel may only be added
    // once, so the nearest objects are found first.
    recordObjects(cmd, index, pipelines.objectDepth[node.mirrored]);
    recordObjects(cmd, index, pipelines.objectsOver[node.mirrored]);
    fullscreen(pipelines.skyOver, level);
    return;
  }
  recordObjects(cmd, index, pipelines.objects[node.mirrored]);
  fullscreen(pipelines.sky, level);
  if (opts.showDepth && node.level > 0) {
    const float hue = 0.9f * static_cast<float>(node.level);
    fullscreen(pipelines.tint, level,
               glm::vec4(0.5f + 0.5f * std::cos(hue),
                         0.5f + 0.5f * std::cos(hue + 2.1f),
                         0.5f + 0.5f * std::cos(hue + 4.2f), 0.45f));
  }

  for (const Node::Opening& opening : node.openings) {
    const Surface& s = world->surfaces[opening.surface];
    const bool pane = s.kind() >= SurfaceKind::kWindow;
    if (opts.step == static_cast<int>(Step::kStencil)) {
      // Mark, and color what is marked
      recordSurface(cmd, index, opening, pipelines.mark, node.level);
      fullscreen(pipelines.tint, level + 1,
                 glm::vec4(kKindColors[static_cast<int>(s.kind())], 0.75f));
      recordSurface(cmd, index, opening, pipelines.close, node.level + 1);
      continue;
    }
    if (opening.child < 0) {
      // The last one. Frosted panes of the camera are drawn at the end.
      if (!pane) {
        recordSurface(cmd, index, opening, pipelines.fill, node.level,
                      glm::vec4(glm::vec3(s.color * node.data.tint), 1.f));
      }
      continue;
    }
    // 1. Mark the visible pixels of the surface: stencil + 1
    recordSurface(cmd, index, opening, pipelines.mark, node.level);
    // 2. Forget the depth there, it belongs to things on this side
    fullscreen(pipelines.clearDepth, level + 1);
    // 3. Draw the world as it is seen through the surface
    recordNode(cmd, opening.child);
    cmd.setScissor(0, node.scissor);
    // 4. Stencil - 1, and the depth of the surface itself
    recordSurface(cmd, index, opening, pipelines.close, node.level + 1);
  }
}

// Rough glass shows a blurred copy of the picture so far.
void VgeExample::recordFrosted(const vk::raii::CommandBuffer& cmd) {
  std::vector<Node::Opening> panes;
  for (const Node::Opening& opening : nodes[0].openings) {
    if (world->surfaces[opening.surface].kind() == SurfaceKind::kFrosted)
      panes.push_back(opening);
  }
  if (panes.empty() || opts.step == static_cast<int>(Step::kStencil)) return;

  using Layout = vk::ImageLayout;
  using Access = vk::AccessFlagBits;
  using Stage = vk::PipelineStageFlagBits;
  const auto change = [&](vk::Image image, uint32_t level, uint32_t count,
                          Layout from, Layout to, vk::AccessFlags srcAccess,
                          vk::AccessFlags dstAccess, Stage src, Stage dst) {
    cmd.pipelineBarrier(
        src, dst, {}, nullptr, nullptr,
        vk::ImageMemoryBarrier(
            srcAccess, dstAccess, from, to, VK_QUEUE_FAMILY_IGNORED,
            VK_QUEUE_FAMILY_IGNORED, image,
            {vk::ImageAspectFlagBits::eColor, level, count, 0, 1}));
  };
  const vk::Image color = sceneColor->getImage(), copy = sceneCopy->getImage();
  change(color, 0, 1, Layout::eShaderReadOnlyOptimal,
         Layout::eTransferSrcOptimal, Access::eColorAttachmentWrite,
         Access::eTransferRead, Stage::eColorAttachmentOutput,
         Stage::eTransfer);
  change(copy, 0, copyLevels, Layout::eUndefined, Layout::eTransferDstOptimal,
         {}, Access::eTransferWrite, Stage::eFragmentShader, Stage::eTransfer);
  // Each level is half as large as the one before it, and so more blurred.
  const auto sizeOf = [&](uint32_t level) {
    return vk::Offset3D(static_cast<int>(std::max(extent.width >> level, 1u)),
                        static_cast<int>(std::max(extent.height >> level, 1u)),
                        1);
  };
  for (uint32_t level = 0; level < copyLevels; level++) {
    const bool first = level == 0;
    const uint32_t from = first ? 0 : level - 1;
    const vk::ImageBlit blit({vk::ImageAspectFlagBits::eColor, from, 0, 1},
                             {vk::Offset3D(0, 0, 0), sizeOf(from)},
                             {vk::ImageAspectFlagBits::eColor, level, 0, 1},
                             {vk::Offset3D(0, 0, 0), sizeOf(level)});
    cmd.blitImage(first ? color : copy, Layout::eTransferSrcOptimal, copy,
                  Layout::eTransferDstOptimal, blit, vk::Filter::eLinear);
    change(copy, level, 1, Layout::eTransferDstOptimal,
           Layout::eTransferSrcOptimal, Access::eTransferWrite,
           Access::eTransferRead, Stage::eTransfer, Stage::eTransfer);
  }
  change(copy, 0, copyLevels, Layout::eTransferSrcOptimal,
         Layout::eShaderReadOnlyOptimal, Access::eTransferWrite,
         Access::eShaderRead, Stage::eTransfer, Stage::eFragmentShader);
  change(color, 0, 1, Layout::eTransferSrcOptimal,
         Layout::eShaderReadOnlyOptimal, Access::eTransferRead,
         Access::eColorAttachmentWrite, Stage::eTransfer,
         Stage::eColorAttachmentOutput);

  cmd.beginRenderPass(vk::RenderPassBeginInfo(*panePass, *sceneFramebuffer,
                                              vk::Rect2D({0, 0}, extent)),
                      vk::SubpassContents::eInline);
  vgeu::setFullViewport(cmd, extent);
  for (const Node::Opening& opening : panes)
    recordSurface(cmd, 0, opening, pipelines.frosted, 0);
  cmd.endRenderPass();
}

void VgeExample::renderLoopEnding() {
  if (maxFrames) {
    std::cout << "GPU: rasterized " << gpuTimes[0] << " ms, rays "
              << gpuTimes[1] << " ms, " << nodes.size() << " views, "
              << drawCalls << " draw calls, " << samples << " samples, camera "
              << camera.getPosition().x << " " << camera.getPosition().z
              << std::endl;
  }
}

void VgeExample::onUpdateUIOverlay() {
  ImGui::SetWindowSize(ImVec2(380.f, 560.f), ImGuiCond_FirstUseEver);
  StepSettings& s = opts.settings;
  int stepIndex = opts.step - 1;
  // The last one needs rays.
  if (ImGui::Combo("step", &stepIndex, kStepNames,
                   static_cast<int>(Step::kCount) - (rayTracing ? 0 : 1))) {
    opts.step = stepIndex + 1;
    s = settingsOf(static_cast<Step>(opts.step));
    restart = true;
  }
  if (gpuTimes[0] > 0.f)  // the web version has no timers
    ImGui::Text("GPU: rasterized %.2f ms, rays %.2f ms", gpuTimes[0],
                gpuTimes[1]);
  ImGui::Text("%zu views, %u draw calls", nodes.size(), drawCalls);
  ImGui::SliderInt("depth", &s.depth, 0, 16);
  ImGui::Checkbox("color for each stencil value", &opts.showDepth);
  if (opts.step >= static_cast<int>(Step::kRecursion)) {
    if (ImGui::Button("facing mirrors")) {
      s.world = WorldSettings{true, false, false, true, false};
      s.depth = 10;
      restart = true;
    }
    ImGui::SameLine();
    if (ImGui::Button("facing portals")) {
      s.world = WorldSettings{false, false, true, false, true};
      s.depth = 10;
      s.foxWalks = false;
      restart = true;
    }
  }
  if (s.world.portals && !s.world.facingPortals)
    ImGui::Checkbox("fox walks", &s.foxWalks);
  ImGui::Checkbox("stop the time", &opts.paused);
  if (s.world.windows)
    ImGui::SliderFloat("frosted", &opts.roughness, 0.f, 0.4f);
  if (!rayTracing) {
    ImGui::TextUnformatted("no ray tracing: no shadows");
    return;
  }
  ImGui::Checkbox("shadows (rays)", &opts.shadows);
  ImGui::Checkbox("sunlight through surfaces", &opts.lightThrough);
  if (opts.step >= static_cast<int>(Step::kRays)) {
    ImGui::Combo("picture", &s.show,
                 "rasterized\0with rays\0half and half\0difference x8\0");
    if (show() == Show::kSplit)
      ImGui::SliderFloat("split", &opts.split, 0.f, 1.f);
    ImGui::Checkbox("path tracing", &opts.paths);
    ImGui::Text("%u samples", samples);
  }
}

}  // namespace vge

VULKAN_EXAMPLE_MAIN()
