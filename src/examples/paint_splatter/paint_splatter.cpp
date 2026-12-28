#include "paint_splatter.hpp"

// libs
#define GLM_FORCE_RADIANS
#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
// stb_image_write: the implementation is compiled once in vgeu_gltf.cpp
// (STB_IMAGE_WRITE_IMPLEMENTATION there); here we only need the declarations.
#include "stb_image_write.h"

// std
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace vge {

// Distinct default paint colours so multiple spoids are visually separable.
static glm::vec3 spoidPalette(int i) {
  static const glm::vec3 kColors[] = {
      {0.90f, 0.25f, 0.25f},  // red
      {0.25f, 0.55f, 0.90f},  // blue
      {0.30f, 0.75f, 0.35f},  // green
      {0.95f, 0.80f, 0.20f},  // yellow
      {0.85f, 0.35f, 0.80f},  // magenta
      {0.20f, 0.80f, 0.80f},  // cyan
      {0.95f, 0.55f, 0.20f},  // orange
      {0.60f, 0.40f, 0.85f},  // purple
  };
  constexpr int n = sizeof(kColors) / sizeof(kColors[0]);
  return kColors[((i % n) + n) % n];
}

VgeExample::VgeExample() : VgeBase() { title = "Paint Splatter Example"; }
VgeExample::~VgeExample() {}

void VgeExample::setupCommandLineParser(CLI::App& app) {
  VgeBase::setupCommandLineParser(app);
  // Only START-TIME-ONLY settings get CLI flags (everything else is a live
  // ImGui slider). These two are allocated/computed once in prepare() with no
  // runtime path, so they can only be chosen at launch.
  app.add_option("--canvas-res", kCanvasTexRes,
                 "canvas accumulation texture resolution (px, default 2048)");
  app.add_option("--spacing", kParticleSpacing,
                 "PBF rest particle spacing (default 0.02); sets rho0 + "
                 "emit density");
  app.add_option_function<std::string>(
         "--preset",
         [this](const std::string& name) {
           for (int i = 0; i < static_cast<int>(std::size(kPresetNames)); i++)
             if (name == kPresetNames[i]) pendingPreset = i;
         },
         "scene: default, ribbon, rosette, lissajous, filled-box, "
         "overflow, crown")
      ->check(CLI::IsMember(std::vector<std::string>(std::begin(kPresetNames),
                                                     std::end(kPresetNames))));
  // Overrides on top of the preset, for comparing runs.
  app.add_option("--viscosity", viscosityOverride, "XSPH viscosity (0..1)");
  app.add_option("--surface-tension", tensionOverride, "surface tension");
  app.add_option("--floor-friction", frictionOverride,
                 "drag along the canvas (per second)");
  app.add_option("--dry-rate", dryRateOverride, "drying speed (per second)");
  app.add_option("--film-depth", filmDepthOverride,
                 "depth of the wet film the scene starts with (world units)");
  app.add_option("--drop-speed", dropSpeedOverride,
                 "speed at which paint leaves the spoid");
  app.add_option_function<std::string>(
         "--paint",
         [this](const std::string& name) {
           for (int i = 0; i < static_cast<int>(std::size(kPaintKinds)); i++)
             if (name == kPaintKinds[i].name) paintKind = i;
         },
         "kind of paint: plain, watercolor, gouache, acrylic, oil, ink")
      ->check(CLI::IsMember(std::vector<std::string>{
          "plain", "watercolor", "gouache", "acrylic", "oil", "ink"}));
  app.add_option("--transparency", transparencyOverride,
                 "0 = opaque paint, 1 = barely tints what is below it")
      ->check(CLI::Range(0.f, 1.f));
  app.add_option("--concentration", concentrationOverride,
                 "pigment in the paint, 0..1, one value per spoid")
      ->check(CLI::Range(0.f, 1.f));
  app.add_option("--pause-at", pauseAt, "pause at this simulated time (s)");
  app.add_flag("--hide-ui", hideUi, "start without the UI panel");
  app.add_option_function<std::string>(
         "--view",
         [this](const std::string& name) {
           if (name == "particles" || name == "density")
             renderMode = RenderMode::Sprite;
           if (name == "depth") renderMode = RenderMode::FluidDepthDebug;
           colorByDensity = name == "density";
           fluidDebugNormals = name == "normals";
           fluidWaterMode = name == "water";
         },
         "how the liquid is shown: one stage of the drawing, or as water")
      ->check(CLI::IsMember(
          {"paint", "water", "particles", "density", "depth", "normals"}));
  app.add_option("--smoothing", fluidBlurWorldRadius,
                 "smoothing radius of the liquid surface (world units)");
  app.add_option_function<std::string>(
         "--mix",
         [this](const std::string& name) {
           mixMode = name == "additive" ? 0 : name == "subtractive" ? 1 : 2;
         },
         "how colours mix on the canvas")
      ->check(CLI::IsMember({"additive", "subtractive", "kubelka-munk"}));
  app.add_option_function<float>(
         "--mix-strength",
         [this](const float& v) { mixStrength = mixStrengthUi = v; },
         "kubelka-munk: 1 = realistic, dull mixtures, lower = more colourful")
      ->check(CLI::Range(0.2f, 1.f));
  app.add_option_function<std::string>(
         "--control",
         [this](const std::string& name) {
           controlOverride = name == "keyboard" ? SpoidControlMode::Keyboard
                                                : SpoidControlMode::Pendulum;
         },
         "what moves the spoids")
      ->check(CLI::IsMember({"keyboard", "pendulum"}));
  app.add_option("--time-scale", timeScale, "simulation speed multiplier")
      ->check(CLI::Range(0.05f, 8.f));
  app.add_option_function<std::string>(
         "--timestep",
         [this](const std::string& name) {
           timestepMode =
               name == "fixed" ? TimestepMode::Fixed : TimestepMode::RealTime;
         },
         "realtime: follow the clock; fixed: the same steps every frame, so a "
         "run repeats exactly on the same GPU")
      ->check(CLI::IsMember({"realtime", "fixed"}));
}

void VgeExample::getEnabledFeatures() {
  // shaderClipDistance for gl_PointSize in vertex shader
  enabledFeatures.shaderClipDistance =
      physicalDevice.getFeatures().shaderClipDistance;
  // largePoints may be needed for point sizes > 1
  enabledFeatures.largePoints = physicalDevice.getFeatures().largePoints;
  maxPointSize = enabledFeatures.largePoints
                     ? physicalDevice.getProperties().limits.pointSizeRange[1]
                     : 1.f;
  // wideLines: chain/spoid line thickness > 1 (clamped to 1 if unsupported).
  wideLinesEnabled = physicalDevice.getFeatures().wideLines;
  enabledFeatures.wideLines = wideLinesEnabled;
}

void VgeExample::initVulkan() {
  // World convention (consistent with engine): screen-up = world -Y, so the
  // canvas floor (X-Z plane at y=0) is viewed from the -Y side (above) and -Z
  // (behind). Gravity will pull +Y; spoids/fluid live at y<0 (above the floor).
  // Pull the camera back proportionally to the world scale so the (larger)
  // canvas is framed the same regardless of worldScale.
  camera.setViewTarget(glm::vec3{0.f, -4.f * worldScale, -4.f * worldScale},
                       glm::vec3{0.f, 0.f, 0.f});
  camera.setPerspectiveProjection(
      glm::radians(60.f),
      static_cast<float>(width) / static_cast<float>(height), 0.1f, 256.f);
  VgeBase::initVulkan();
}

void VgeExample::prepare() {
  VgeBase::prepare();

  // Set queue family indices (mirrors particle.cpp:92-93)
  graphics.queueFamilyIndex = queueFamilyIndices.graphics;
  compute.queueFamilyIndex = queueFamilyIndices.compute;

  // Phase 2: bake the world scale into kCanvasWorld/kDomainHalf/kDomainHeight
  // BEFORE anything that reads them (canvas quad, spoid circle, pendulum). Was
  // only done in prepareCompute(), so a non-1 startup worldScale built a
  // mismatched (unscaled) canvas quad. prepareCompute() recomputes
  // (idempotent).
  computeScaledDims();

  // Two spoids above the canvas centre by default. Phase 2: the default control
  // mode is pendulum (see spoidControlMode default), so build the controller.
  for (int i = 0; i < 2; i++) {
    Spoid s{};
    s.color = spoidPalette(i);
    spoids.push_back(s);
  }
  arrangeSpoidsCircle();  // also seeds per-spoid offsetAngle0
  setSpoidControlMode(controlOverride.value_or(spoidControlMode));

  createVertexBuffer();
  createIndexBuffer();
  createParticleBuffers();
  createMarkerBuffers();
  createChainBuffers();
  createUniformBuffers();
  createCanvasImage();
  prepareFluidFramebuffer();
  prepareFluidThicknessFramebuffer();
  createDescriptorSetLayout();
  createDescriptorPool();
  createDescriptorSets();
  createPipelines();
  createParticlePipeline();
  createFluidDepthPipeline();
  createFluidThicknessPipeline();
  createFluidComposite();
  createFluidBlur();
  createLinePipeline();
  prepareCompute();

  prepared = true;
}

// ---------------------------------------------------------------------------
// Geometry: X-Z plane quad at y=0, side length kCanvasWorld, UV [0..1]
// ---------------------------------------------------------------------------
void VgeExample::createVertexBuffer() {
  const float h = kCanvasWorld * 0.5f;
  // positions in X-Z plane, y=0; UVs cover [0,1]x[0,1]
  std::vector<CanvasVertex> vertices{
      {{-h, 0.f, -h}, {0.f, 0.f}},
      {{h, 0.f, -h}, {1.f, 0.f}},
      {{h, 0.f, h}, {1.f, 1.f}},
      {{-h, 0.f, h}, {0.f, 1.f}},
  };

  vgeu::VgeuBuffer stagingBuffer(
      globalAllocator->getAllocator(), sizeof(CanvasVertex),
      static_cast<uint32_t>(vertices.size()),
      vk::BufferUsageFlagBits::eTransferSrc, VMA_MEMORY_USAGE_AUTO,
      VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
          VMA_ALLOCATION_CREATE_MAPPED_BIT);
  std::memcpy(stagingBuffer.getMappedData(), vertices.data(),
              stagingBuffer.getBufferSize());

  // Device-local destination: filled once via the staging copy below, never
  // CPU-mapped, so request DEVICE_PREFER with no host-access flags.
  vertexBuffer = std::make_unique<vgeu::VgeuBuffer>(
      globalAllocator->getAllocator(), sizeof(CanvasVertex),
      static_cast<uint32_t>(vertices.size()),
      vk::BufferUsageFlagBits::eVertexBuffer |
          vk::BufferUsageFlagBits::eTransferDst,
      VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0);

  vgeu::oneTimeSubmit(
      device, commandPool, queue,
      [&](const vk::raii::CommandBuffer& cmdBuffer) {
        cmdBuffer.copyBuffer(
            stagingBuffer.getBuffer(), vertexBuffer->getBuffer(),
            vk::BufferCopy(0, 0, stagingBuffer.getBufferSize()));
      });
}

void VgeExample::createIndexBuffer() {
  // Two triangles: 0-1-2, 0-2-3
  std::vector<uint32_t> indices{0, 1, 2, 0, 2, 3};

  vgeu::VgeuBuffer stagingBuffer(
      globalAllocator->getAllocator(), sizeof(uint32_t),
      static_cast<uint32_t>(indices.size()),
      vk::BufferUsageFlagBits::eTransferSrc, VMA_MEMORY_USAGE_AUTO,
      VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
          VMA_ALLOCATION_CREATE_MAPPED_BIT);
  std::memcpy(stagingBuffer.getMappedData(), indices.data(),
              stagingBuffer.getBufferSize());

  // Device-local destination (see createVertexBuffer): staging-filled only.
  indexBuffer = std::make_unique<vgeu::VgeuBuffer>(
      globalAllocator->getAllocator(), sizeof(uint32_t),
      static_cast<uint32_t>(indices.size()),
      vk::BufferUsageFlagBits::eIndexBuffer |
          vk::BufferUsageFlagBits::eTransferDst,
      VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0);

  vgeu::oneTimeSubmit(
      device, commandPool, queue,
      [&](const vk::raii::CommandBuffer& cmdBuffer) {
        cmdBuffer.copyBuffer(
            stagingBuffer.getBuffer(), indexBuffer->getBuffer(),
            vk::BufferCopy(0, 0, stagingBuffer.getBufferSize()));
      });
}

// ---------------------------------------------------------------------------
// Particle SSBO: device-local, one per frame in flight
// Seed: 16x16x16 lattice above the canvas floor (y < 0)
// ---------------------------------------------------------------------------
void VgeExample::createParticleBuffers() {
  // Per-frame device-local SSBOs (filled by seedParticles()).
  particleBuffers.reserve(MAX_CONCURRENT_FRAMES);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    particleBuffers.push_back(std::make_unique<vgeu::VgeuBuffer>(
        globalAllocator->getAllocator(), sizeof(Particle), kMaxParticles,
        vk::BufferUsageFlagBits::eStorageBuffer |
            vk::BufferUsageFlagBits::eVertexBuffer |
            vk::BufferUsageFlagBits::eTransferDst |
            vk::BufferUsageFlagBits::eTransferSrc,  // debug readback copy
                                                    // source
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0));
  }

  // Pause snapshot: a graphics-only copy of the live particle buffer used while
  // the sim is frozen, so every paused frame renders the SAME data (the two
  // ping-pong buffers otherwise hold states one step apart -> alternation
  // flicker). Never enters the compute<->graphics ownership chain.
  frozenParticleBuffer = std::make_unique<vgeu::VgeuBuffer>(
      globalAllocator->getAllocator(), sizeof(Particle), kMaxParticles,
      vk::BufferUsageFlagBits::eVertexBuffer |
          vk::BufferUsageFlagBits::eTransferDst,
      VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0);

  // Per-frame host-visible readback targets (debug y min/max).
  readbackBuffers.reserve(MAX_CONCURRENT_FRAMES);
  readbackPending.assign(MAX_CONCURRENT_FRAMES, 0);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    readbackBuffers.push_back(std::make_unique<vgeu::VgeuBuffer>(
        globalAllocator->getAllocator(), sizeof(Particle), kMaxParticles,
        vk::BufferUsageFlagBits::eTransferDst, VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT));
  }

  // Single pending-burst FIFO (one ping-pong chain).
  pendingEmits.clear();

  // M5: start empty — droplets are spawned by the emit pass, not a seed block.
  numParticles = 0;
  prevParticleCount = 0;
}

// Restart: stop the GPU, drop all paint, and reset the queue-ownership
// bootstrap (computeFirstUse) so the next compute dispatch skips its acquire
// barrier exactly like a fresh start (keeps validation clean).
void VgeExample::applyPreset(Preset preset) {
  const Spoid baseSpoid{};
  PendulumChain chain{};
  int count = 2;
  Spoid spoid = baseSpoid;
  worldScale = 1.5f;
  confineToCanvas = false;
  confineWallHeight = 0.5f;
  dryRate = 0.7f;
  depositRadius = 0.05f;
  coverageK = 4.f;
  streamRate = 1200.f;
  massDrainRate = 0.f;
  stopWhenFull = true;
  surfaceTension = 0.2f;
  cohesionFloor = 0.f;
  floorFriction = 100.f;
  xsphC = 0.05f;
  streamMode = true;
  autoEmitInterval = 0.6f;
  cycleBurstColor = false;
  filmDepth = 0.f;
  SpoidControlMode control = SpoidControlMode::Pendulum;
  float viewDistance = 4.f;
  glm::vec3 soloColor = spoidPalette(0);

  switch (preset) {
    case Preset::Default:
      break;
    case Preset::Ribbon:  // three sheer, overlapping bands on a conical swing
      count = 3;
      spoid.offsetR = 0.16f;
      spoid.offsetOmega = 2.f;
      spoid.holeRadius = 0.07f;
      xsphC = 0.3f;  // thick paint: lands without a splash
      chain.initTheta = 0.9f;
      chain.initSpeedTangential = 1.3f;
      surfaceTension = 0.f;  // a flat sheet, not beads
      floorFriction = 200.f;
      streamRate = 2500.f;
      dryRate = 2.f;
      depositRadius = 0.07f;
      coverageK = 0.15f;
      break;
    case Preset::Rosette:  // one fine line, precessing and slowly dying down
      count = 1;
      spoid.offsetR = 0.f;
      spoid.holeRadius = 0.015f;
      spoid.emissionVelocity = 4.f;
      // Any cohesion beads a thread this thin into drops.
      surfaceTension = 0.f;
      floorFriction = 400.f;  // absorbent canvas: the line stays where it lands
      chain.initTheta = 1.1f;
      chain.initSpeedTangential = 0.7f;
      chain.airDamping = 0.02f;
      dryRate = 4.f;
      depositRadius = 0.035f;
      break;
    case Preset::Lissajous:  // Blackburn pendulum, one fine dark line
      count = 1;
      soloColor = glm::vec3(0.22f, 0.20f, 0.42f);
      spoid.offsetR = 0.f;
      spoid.holeRadius = 0.015f;
      spoid.emissionVelocity = 4.f;
      surfaceTension = 0.f;
      floorFriction = 400.f;
      chain.blackburn = true;
      chain.initSpeedRadial = 2.f;
      chain.initSpeedTangential = 3.f;
      chain.airDamping = 0.015f;
      dryRate = 4.f;
      depositRadius = 0.035f;
      break;
    case Preset::Crown:  // big drops into a thin wet film: a crown splash
      count = 1;
      worldScale = 0.4f;
      confineToCanvas = true;  // a tray: keeps the film on the canvas
      confineWallHeight = 0.12f;
      filmDepth = 0.06f;
      control = SpoidControlMode::Keyboard;
      streamMode = false;
      autoEmitInterval = 1.2f;
      cycleBurstColor = true;
      spoid.pos = glm::vec3(0.f, -0.95f, 0.f);
      spoid.holeRadius = 0.12f;
      spoid.amount = 800;
      spoid.emissionVelocity = 3.f;
      xsphC = 0.25f;  // less: a spray of drops; more: a smooth ring, no drops
      floorFriction = 3.f;  // the sheet must be able to run outwards
      dryRate = 0.15f;
      viewDistance = 2.2f;
      break;
    case Preset::Overflow:  // the same tub, but the tap stays open
      stopWhenFull = false;
      [[fallthrough]];
    case Preset::FilledBox:  // small tub that fills up and never dries
      worldScale = 0.35f;
      confineToCanvas = true;
      // A pool, not strokes: hold together and slide freely along the floor.
      surfaceTension = 0.8f;
      cohesionFloor = 0.05f;
      floorFriction = 40.f;
      dryRate = 0.f;
      streamRate = 3000.f;
      spoid.holeRadius = 0.07f;
      spoid.offsetR = 0.12f;
      // Keep the whole pendulum under the (low) domain ceiling.
      chain.pivot = glm::vec3(0.f, -1.0f, 0.f);
      chain.totalLength = 0.4f;
      chain.initTheta = 0.6f;
      chain.initSpeedTangential = 0.6f;
      break;
  }

  pendulumChains.assign(1, chain);
  spoids.assign(count, spoid);
  selectedSpoidUi = 0;
  if (tensionOverride) surfaceTension = *tensionOverride;
  if (frictionOverride) floorFriction = *frictionOverride;
  if (filmDepthOverride) filmDepth = *filmDepthOverride;
  if (dropSpeedOverride)
    for (Spoid& s : spoids) s.emissionVelocity = *dropSpeedOverride;
  sceneViscosity = xsphC;
  sceneDryRate = dryRate;
  applyPaintKind();
  const SpoidControlMode presetControl = control;
  control = controlOverride.value_or(control);
  if (spoidControlMode != control) setSpoidControlMode(control);
  restartSimulation();
  if (presetControl == SpoidControlMode::Keyboard) spoids[0].pos = spoid.pos;
  if (count == 1) spoids[0].color = soloColor;
  camera.setViewTarget(
      glm::vec3{0.f, -viewDistance * worldScale, -viewDistance * worldScale},
      glm::vec3{0.f, 0.f, 0.f});
  // The base class rebuilds the view from this transform on every move.
  viewerTransform.translation = camera.getPosition();
  viewerTransform.rotation = camera.getRotationYXZ();
}

// Paint that is already on the canvas keeps its concentration, but the
// transparency is one value for the whole picture.
void VgeExample::applyPaintKind() {
  const PaintKind& kind = kPaintKinds[paintKind];
  transparency = transparencyOverride.value_or(kind.transparency);
  xsphC = viscosityOverride.value_or(kind.viscosity < 0.f ? sceneViscosity
                                                          : kind.viscosity);
  dryRate = dryRateOverride.value_or(sceneDryRate * kind.drying);
  wetGloss = kind.gloss;
  relief = kind.relief;
  rim = kind.rim;
  for (size_t i = 0; i < spoids.size(); i++)
    spoids[i].concentration = concentrationOverride.empty()
                                  ? kind.concentration
                                  : concentrationOverride[std::min(
                                        i, concentrationOverride.size() - 1)];
}

void VgeExample::restartSimulation() {
  device.waitIdle();
  // Phase 2: apply a pending world-scale change. Grid buffers are pre-sized to
  // kMaxCells, so we only recompute the extents + grid dims and rebuild the
  // canvas quad (device-local, safe after waitIdle). canvasMin/Max are
  // rederived from kDomainHalf/kDomainHeight each frame in updateComputeUbo();
  // gridDim is set once here and carried by the per-frame whole-struct copy.
  if (worldScale != appliedWorldScale) {
    computeScaledDims();
    createVertexBuffer();  // rebuild the canvas quad at the new kCanvasWorld
    compute.ubo.gridDim = glm::ivec4(gridDim, static_cast<int>(numCells));
    for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
      std::memcpy(compute.uniformBuffers[i]->getMappedData(), &compute.ubo,
                  sizeof(ComputeUbo));
    }
    std::cout << "[paint_splatter] worldScale=" << appliedWorldScale
              << " gridDim=(" << gridDim.x << "," << gridDim.y << ","
              << gridDim.z << ") numCells=" << numCells << std::endl;
  }
  // M5: clear the canvas of live fluid (emit will repopulate). The SSBO slots
  // are simply abandoned by setting the live count to 0; no reseed needed.
  numParticles = 0;
  prevParticleCount = 0;
  pendingEmits.clear();
  poolFull = false;
  // M6-C-2: reset the compaction live-count state and zero the GPU counters so
  // the next frame's prev-slot read sees an empty buffer (not stale survivors).
  cumEmitted = 0;
  emittedThisFrame = 0;
  // Same start -> same run: no emission state survives a restart.
  emitSeedCounter = 0;
  simFrame = 0;
  simTime = 0.f;
  burstIndex = 0;
  autoEmitTimer = 0.f;
  simTimeDebt = 0.f;
  for (Spoid& s : spoids) s.emitAccum = 0.f;
  liveCountDisplay = 0;
  liveUpperFromReadback = kMaxParticles;
  liveReadbackValid.assign(MAX_CONCURRENT_FRAMES, 0);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    vgeu::oneTimeSubmit(
        device, commandPool, queue, [&](const vk::raii::CommandBuffer& cmd) {
          cmd.fillBuffer(liveCountBuffers[i]->getBuffer(), 0,
                         liveCountBuffers[i]->getBufferSize(), 0u);
        });
  }
  // Reset the painting to blank white paper (also zeroes the K/S accumulators).
  clearCanvas();
  // Do NOT reset computeFirstUse here: unlike startup, the buffers are already
  // mid-ping-pong with a pending graphics->compute release. Skipping the next
  // compute acquire would leave that release unconsumed and the following
  // graphics release would duplicate it (VkBufferMemoryBarrier-buffer-00003).
  readbackPending.assign(MAX_CONCURRENT_FRAMES, 0);
  readbackTimer = 0.f;
  readbackRequest = false;
  // User-approved: restart also resets each spoid's colour (palette by index)
  // and position (re-spread on the X-Z circle + reset y). Other params (amount,
  // holeRadius, concentration, ...) and the spoid count are preserved.
  for (int i = 0; i < static_cast<int>(spoids.size()); i++) {
    spoids[i].color = spoidPalette(i);
  }
  arrangeSpoidsCircle();
  // Phase 2: also return the pendulum to its initial state (rebuild the chain
  // from config + reset each spoid's rotary offset phase) so Restart gives a
  // fresh swing, mirroring the keyboard-mode spoid reposition above.
  if (spoidControlMode == SpoidControlMode::Pendulum) {
    resetPendulum();
    for (Spoid& s : spoids) s.offsetPhase = s.offsetAngle0;
  }
  enqueueFilm();
}

// Per-frame host-visible marker buffers (one Particle slot per spoid) drawn as
// points with the particle pipeline. Host-written each frame; not part of the
// compute<->graphics ping-pong.
void VgeExample::createMarkerBuffers() {
  markerBuffers.reserve(MAX_CONCURRENT_FRAMES);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    markerBuffers.push_back(std::make_unique<vgeu::VgeuBuffer>(
        globalAllocator->getAllocator(), sizeof(Particle), kMaxSpoids,
        vk::BufferUsageFlagBits::eVertexBuffer, VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT));
  }
}

// Per-frame host-visible buffers for chain visualization. jointMarkerBuffers:
// one Particle slot per node (drawn as marker points). lineBuffers: two slots
// per link (drawn as an eLineList).
void VgeExample::createChainBuffers() {
  jointMarkerBuffers.reserve(MAX_CONCURRENT_FRAMES);
  lineBuffers.reserve(MAX_CONCURRENT_FRAMES);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    jointMarkerBuffers.push_back(std::make_unique<vgeu::VgeuBuffer>(
        globalAllocator->getAllocator(), sizeof(Particle), kMaxChainNodes,
        vk::BufferUsageFlagBits::eVertexBuffer, VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT));
    // Chain links and spoid arms, then the tub outline.
    lineBuffers.push_back(std::make_unique<vgeu::VgeuBuffer>(
        globalAllocator->getAllocator(), sizeof(Particle),
        kChainLineVerts + kTubLineVerts, vk::BufferUsageFlagBits::eVertexBuffer,
        VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT));
  }
}

// Canvas accumulation texture (M6): a single RGBA8 image, the permanent
// painting. Created in GENERAL layout (valid for both the compute imageStore in
// M6-B and the fragment sample) and cleared to opaque white (blank paper).
void VgeExample::createCanvasImage() {
  const uint32_t tilesPerRow = (kCanvasTexRes + kTileSize - 1u) / kTileSize;
  tileBuffer = std::make_unique<vgeu::VgeuBuffer>(
      globalAllocator->getAllocator(), sizeof(uint32_t),
      tilesPerRow * tilesPerRow,
      vk::BufferUsageFlagBits::eStorageBuffer |
          vk::BufferUsageFlagBits::eTransferDst,
      VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0);
  vgeu::oneTimeSubmit(device, commandPool, queue,
                      [&](const vk::raii::CommandBuffer& cmd) {
                        cmd.fillBuffer(tileBuffer->getBuffer(), 0,
                                       tileBuffer->getBufferSize(), 0u);
                      });

  vk::Extent2D extent(kCanvasTexRes, kCanvasTexRes);
  canvasImage = std::make_unique<vgeu::VgeuImage>(
      device, globalAllocator->getAllocator(), vk::Format::eR8G8B8A8Unorm,
      extent, vk::ImageTiling::eOptimal,
      vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled |
          vk::ImageUsageFlagBits::eTransferDst |
          vk::ImageUsageFlagBits::eTransferSrc,
      vk::ImageLayout::eUndefined, VMA_MEMORY_USAGE_AUTO,
      VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT,
      vk::ImageAspectFlagBits::eColor, 1);

  canvasSampler = vk::raii::Sampler(
      device,
      vk::SamplerCreateInfo({}, vk::Filter::eLinear, vk::Filter::eLinear,
                            vk::SamplerMipmapMode::eNearest,
                            vk::SamplerAddressMode::eClampToEdge,
                            vk::SamplerAddressMode::eClampToEdge,
                            vk::SamplerAddressMode::eClampToEdge, 0.f, false,
                            1.f, false, vk::CompareOp::eAlways, 0.f, 0.f,
                            vk::BorderColor::eFloatOpaqueWhite, false));

  // Undefined -> General, then clear to opaque white (blank canvas).
  vk::ImageSubresourceRange range(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1);
  vgeu::oneTimeSubmit(
      device, commandPool, queue, [&](const vk::raii::CommandBuffer& cmd) {
        vk::ImageMemoryBarrier toGeneral(
            vk::AccessFlags{}, vk::AccessFlagBits::eTransferWrite,
            vk::ImageLayout::eUndefined, vk::ImageLayout::eGeneral,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            canvasImage->getImage(), range);
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTopOfPipe,
                            vk::PipelineStageFlagBits::eTransfer,
                            vk::DependencyFlags{}, nullptr, nullptr, toGeneral);
        vk::ClearColorValue white(std::array<float, 4>{1.f, 1.f, 1.f, 1.f});
        cmd.clearColorImage(canvasImage->getImage(), vk::ImageLayout::eGeneral,
                            white, range);
      });

  // K/S accumulator images (R32_UINT). [0..2] = per-RGB-channel K/S*weight
  // sums; [3] = weight (coverage) sum. Created in GENERAL and cleared to 0
  // (= no paint = white paper after resolve). Mirror canvasImage's lifetime.
  vk::ImageSubresourceRange dRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1);
  for (int k = 0; k < 4; k++) {
    densityImages[k] = std::make_unique<vgeu::VgeuImage>(
        device, globalAllocator->getAllocator(), vk::Format::eR32Uint, extent,
        vk::ImageTiling::eOptimal,
        vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eTransferDst,
        vk::ImageLayout::eUndefined, VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT,
        vk::ImageAspectFlagBits::eColor, 1);
    vgeu::oneTimeSubmit(
        device, commandPool, queue, [&](const vk::raii::CommandBuffer& cmd) {
          vk::ImageMemoryBarrier toGeneral(
              vk::AccessFlags{}, vk::AccessFlagBits::eTransferWrite,
              vk::ImageLayout::eUndefined, vk::ImageLayout::eGeneral,
              VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
              densityImages[k]->getImage(), dRange);
          cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTopOfPipe,
                              vk::PipelineStageFlagBits::eTransfer,
                              vk::DependencyFlags{}, nullptr, nullptr,
                              toGeneral);
          vk::ClearColorValue zero(std::array<uint32_t, 4>{0u, 0u, 0u, 0u});
          cmd.clearColorImage(densityImages[k]->getImage(),
                              vk::ImageLayout::eGeneral, zero, dRange);
        });
  }

  // Dry layer (RGBA8): settled paint that wet strokes cover. GENERAL, cleared
  // to white. Storage (resolve reads+writes) + TransferDst (clear).
  dryCanvasImage = std::make_unique<vgeu::VgeuImage>(
      device, globalAllocator->getAllocator(), vk::Format::eR8G8B8A8Unorm,
      extent, vk::ImageTiling::eOptimal,
      vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eTransferDst,
      vk::ImageLayout::eUndefined, VMA_MEMORY_USAGE_AUTO,
      VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT,
      vk::ImageAspectFlagBits::eColor, 1);
  vgeu::oneTimeSubmit(
      device, commandPool, queue, [&](const vk::raii::CommandBuffer& cmd) {
        vk::ImageMemoryBarrier toGeneral(
            vk::AccessFlags{}, vk::AccessFlagBits::eTransferWrite,
            vk::ImageLayout::eUndefined, vk::ImageLayout::eGeneral,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            dryCanvasImage->getImage(), dRange);
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTopOfPipe,
                            vk::PipelineStageFlagBits::eTransfer,
                            vk::DependencyFlags{}, nullptr, nullptr, toGeneral);
        vk::ClearColorValue white(std::array<float, 4>{1.f, 1.f, 1.f, 1.f});
        cmd.clearColorImage(dryCanvasImage->getImage(),
                            vk::ImageLayout::eGeneral, white, dRange);
      });
}

// ---------------------------------------------------------------------------
// Screen-space fluid rendering: offscreen depth-pass framebuffer
// ---------------------------------------------------------------------------
// Allocates a sampled+attachment image of the given format/usage at the
// requested extent. Mirrors deferred.cpp's createAttachment, but takes
// explicit width/height (the fluid targets are sized to the swapchain extent,
// not a fixed offscreen resolution).
std::unique_ptr<vgeu::VgeuImage> VgeExample::createAttachment(
    vk::Format format, vk::ImageUsageFlags usage, uint32_t w, uint32_t h) {
  vk::ImageAspectFlags aspect =
      (usage & vk::ImageUsageFlagBits::eDepthStencilAttachment)
          ? vk::ImageAspectFlagBits::eDepth
          : vk::ImageAspectFlagBits::eColor;
  return std::make_unique<vgeu::VgeuImage>(
      device, globalAllocator->getAllocator(), format, vk::Extent2D{w, h},
      vk::ImageTiling::eOptimal, usage | vk::ImageUsageFlagBits::eSampled,
      vk::ImageLayout::eUndefined, VMA_MEMORY_USAGE_AUTO,
      VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT, aspect, 1);
}

// Allocates the per-frame MRT targets (linear eye depth, color, scene depth)
// and the render pass + framebuffers used by the fluid depth pass. Sized to
// the current swapchain extent. Nothing is recorded into these yet (later
// tasks); this only prepares the resources so the app's runtime behavior is
// unchanged this task.
void VgeExample::prepareFluidFramebuffer() {
  fluidFB.width = swapChainData->swapChainExtent.width;
  fluidFB.height = swapChainData->swapChainExtent.height;
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    // eStorage: the slice-2 bilateral blur (Task 2.3) reads this image
    // directly as a storage image (binding 0 of blur set "X"), which
    // requires GENERAL layout -- see ad[0]'s finalLayout below.
    fluidFB.linearDepth.push_back(
        createAttachment(vk::Format::eR32Sfloat,
                         vk::ImageUsageFlagBits::eColorAttachment |
                             vk::ImageUsageFlagBits::eStorage,
                         fluidFB.width, fluidFB.height));
    fluidFB.color.push_back(createAttachment(
        vk::Format::eR8G8B8A8Unorm, vk::ImageUsageFlagBits::eColorAttachment,
        fluidFB.width, fluidFB.height));
    fluidFB.depth.push_back(createAttachment(
        depthFormat, vk::ImageUsageFlagBits::eDepthStencilAttachment,
        fluidFB.width, fluidFB.height));
  }
  // Render pass: 2 color + 1 depth, cleared on load, stored. linearDepth
  // (ad[0]) ends in GENERAL -- slice 2's bilateral blur (Task 2.3) reads it
  // as a storage image, and a combined-image-sampler read from a
  // GENERAL-layout image is valid, so the composite can still sample it
  // (its binding-0 descriptor `imageLayout` is GENERAL to match -- see
  // createFluidComposite). color (ad[1]) ends in ShaderReadOnlyOptimal,
  // sampled only by the composite.
  std::vector<vk::AttachmentDescription> ad(3);
  ad[0] = vk::AttachmentDescription(
      {}, vk::Format::eR32Sfloat, vk::SampleCountFlagBits::e1,
      vk::AttachmentLoadOp::eClear, vk::AttachmentStoreOp::eStore,
      vk::AttachmentLoadOp::eDontCare, vk::AttachmentStoreOp::eDontCare,
      vk::ImageLayout::eUndefined, vk::ImageLayout::eGeneral);
  ad[1] = ad[0];
  ad[1].format = vk::Format::eR8G8B8A8Unorm;
  ad[1].finalLayout = vk::ImageLayout::eShaderReadOnlyOptimal;
  ad[2] = vk::AttachmentDescription(
      {}, depthFormat, vk::SampleCountFlagBits::e1,
      vk::AttachmentLoadOp::eClear, vk::AttachmentStoreOp::eDontCare,
      vk::AttachmentLoadOp::eDontCare, vk::AttachmentStoreOp::eDontCare,
      vk::ImageLayout::eUndefined,
      vk::ImageLayout::eDepthStencilAttachmentOptimal);
  std::array<vk::AttachmentReference, 2> colorRefs{
      vk::AttachmentReference(0, vk::ImageLayout::eColorAttachmentOptimal),
      vk::AttachmentReference(1, vk::ImageLayout::eColorAttachmentOptimal)};
  vk::AttachmentReference depthRef(
      2, vk::ImageLayout::eDepthStencilAttachmentOptimal);
  vk::SubpassDescription subpass({}, vk::PipelineBindPoint::eGraphics, {},
                                 colorRefs, {}, &depthRef);
  std::array<vk::SubpassDependency, 2> deps;
  deps[0] = vk::SubpassDependency(
      VK_SUBPASS_EXTERNAL, 0, vk::PipelineStageFlagBits::eFragmentShader,
      vk::PipelineStageFlagBits::eColorAttachmentOutput,
      vk::AccessFlagBits::eShaderRead,
      vk::AccessFlagBits::eColorAttachmentWrite,
      vk::DependencyFlagBits::eByRegion);
  deps[1] = vk::SubpassDependency(
      0, VK_SUBPASS_EXTERNAL, vk::PipelineStageFlagBits::eColorAttachmentOutput,
      vk::PipelineStageFlagBits::eFragmentShader,
      vk::AccessFlagBits::eColorAttachmentWrite,
      vk::AccessFlagBits::eShaderRead, vk::DependencyFlagBits::eByRegion);
  vk::RenderPassCreateInfo rpci({}, ad, subpass, deps);
  fluidFB.renderPass = vk::raii::RenderPass(device, rpci);

  fluidFB.frameBuffers.reserve(MAX_CONCURRENT_FRAMES);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    std::array<vk::ImageView, 3> views{*fluidFB.linearDepth[i]->getImageView(),
                                       *fluidFB.color[i]->getImageView(),
                                       *fluidFB.depth[i]->getImageView()};
    vk::FramebufferCreateInfo fbci({}, *fluidFB.renderPass, views,
                                   fluidFB.width, fluidFB.height, 1);
    fluidFB.frameBuffers.push_back(vk::raii::Framebuffer(device, fbci));
  }

  // Smoothed-depth ping-pong storage images for the slice-2 bilateral blur
  // (Task 2.3 dispatches into these; this task only allocates + transitions
  // them to GENERAL, mirroring how createCanvasImage puts canvasImage into
  // GENERAL via a one-time-submit Undefined->General barrier). depthSmooth
  // is also sampled by the composite in a later task, hence eSampled.
  vk::ImageUsageFlags depthSmoothUsage =
      vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eSampled;
  vk::ImageSubresourceRange fdRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0,
                                    1);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    fluidDepthSmooth.push_back(std::make_unique<vgeu::VgeuImage>(
        device, globalAllocator->getAllocator(), vk::Format::eR32Sfloat,
        vk::Extent2D{fluidFB.width, fluidFB.height}, vk::ImageTiling::eOptimal,
        depthSmoothUsage, vk::ImageLayout::eUndefined, VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT,
        vk::ImageAspectFlagBits::eColor, 1));
    fluidDepthTmp.push_back(std::make_unique<vgeu::VgeuImage>(
        device, globalAllocator->getAllocator(), vk::Format::eR32Sfloat,
        vk::Extent2D{fluidFB.width, fluidFB.height}, vk::ImageTiling::eOptimal,
        depthSmoothUsage, vk::ImageLayout::eUndefined, VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT,
        vk::ImageAspectFlagBits::eColor, 1));

    vgeu::oneTimeSubmit(
        device, commandPool, queue, [&](const vk::raii::CommandBuffer& cmd) {
          std::array<vk::ImageMemoryBarrier, 2> toGeneral{
              vk::ImageMemoryBarrier(
                  vk::AccessFlags{}, vk::AccessFlagBits::eShaderWrite,
                  vk::ImageLayout::eUndefined, vk::ImageLayout::eGeneral,
                  VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                  fluidDepthSmooth[i]->getImage(), fdRange),
              vk::ImageMemoryBarrier(
                  vk::AccessFlags{}, vk::AccessFlagBits::eShaderWrite,
                  vk::ImageLayout::eUndefined, vk::ImageLayout::eGeneral,
                  VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                  fluidDepthTmp[i]->getImage(), fdRange),
          };
          cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTopOfPipe,
                              vk::PipelineStageFlagBits::eComputeShader,
                              vk::DependencyFlags{}, nullptr, nullptr,
                              toGeneral);
        });
  }
}

// Allocates the per-frame single-attachment thickness target (RGBA16F, no
// depth) and its render pass + framebuffers (slice 3, Task 3.1). Mirrors
// prepareFluidFramebuffer but with a single color attachment, additive
// accumulation in mind (loadOp eClear, storeOp eStore, ending in
// ShaderReadOnlyOptimal for the Task-3.2 composite to sample). Sized to
// fluidFB.width/height (must run after prepareFluidFramebuffer).
void VgeExample::prepareFluidThicknessFramebuffer() {
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    fluidThicknessFB.thickness.push_back(
        createAttachment(vk::Format::eR16G16B16A16Sfloat,
                         vk::ImageUsageFlagBits::eColorAttachment,
                         fluidFB.width, fluidFB.height));
  }

  vk::AttachmentDescription ad(
      {}, vk::Format::eR16G16B16A16Sfloat, vk::SampleCountFlagBits::e1,
      vk::AttachmentLoadOp::eClear, vk::AttachmentStoreOp::eStore,
      vk::AttachmentLoadOp::eDontCare, vk::AttachmentStoreOp::eDontCare,
      vk::ImageLayout::eUndefined, vk::ImageLayout::eShaderReadOnlyOptimal);
  vk::AttachmentReference colorRef(0, vk::ImageLayout::eColorAttachmentOptimal);
  vk::SubpassDescription subpass({}, vk::PipelineBindPoint::eGraphics, {},
                                 colorRef, {}, nullptr);
  std::array<vk::SubpassDependency, 2> deps;
  deps[0] = vk::SubpassDependency(
      VK_SUBPASS_EXTERNAL, 0, vk::PipelineStageFlagBits::eFragmentShader,
      vk::PipelineStageFlagBits::eColorAttachmentOutput,
      vk::AccessFlagBits::eShaderRead,
      vk::AccessFlagBits::eColorAttachmentWrite,
      vk::DependencyFlagBits::eByRegion);
  deps[1] = vk::SubpassDependency(
      0, VK_SUBPASS_EXTERNAL, vk::PipelineStageFlagBits::eColorAttachmentOutput,
      vk::PipelineStageFlagBits::eFragmentShader,
      vk::AccessFlagBits::eColorAttachmentWrite,
      vk::AccessFlagBits::eShaderRead, vk::DependencyFlagBits::eByRegion);
  vk::RenderPassCreateInfo rpci({}, ad, subpass, deps);
  fluidThicknessFB.renderPass = vk::raii::RenderPass(device, rpci);

  fluidThicknessFB.frameBuffers.reserve(MAX_CONCURRENT_FRAMES);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    vk::ImageView view = *fluidThicknessFB.thickness[i]->getImageView();
    vk::FramebufferCreateInfo fbci({}, *fluidThicknessFB.renderPass, view,
                                   fluidFB.width, fluidFB.height, 1);
    fluidThicknessFB.frameBuffers.push_back(
        vk::raii::Framebuffer(device, fbci));
  }
}

// Reset the painting: clear the RGBA8 canvas white and zero the 4 K/S
// accumulator images. waitIdle + oneTimeSubmit (rare action: restart, or a
// color-mixing-mode change since the accumulators hold mode-specific units).
void VgeExample::clearCanvas() {
  device.waitIdle();
  // Keep at least ~12 accumulator texels across the radius of a stamp.
  const float stampTexels = std::min(
      depositRadius * static_cast<float>(kCanvasTexRes) / kCanvasWorld, 48.f);
  accScale = 1;
  while (accScale < 4 && stampTexels / static_cast<float>(accScale * 2) >= 12.f)
    accScale *= 2;
  vk::ImageSubresourceRange range(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1);
  vgeu::oneTimeSubmit(
      device, commandPool, queue, [&](const vk::raii::CommandBuffer& cmd) {
        vk::ClearColorValue white(std::array<float, 4>{1.f, 1.f, 1.f, 1.f});
        cmd.clearColorImage(canvasImage->getImage(), vk::ImageLayout::eGeneral,
                            white, range);
        cmd.clearColorImage(dryCanvasImage->getImage(),
                            vk::ImageLayout::eGeneral, white, range);
        vk::ClearColorValue zero(std::array<uint32_t, 4>{0u, 0u, 0u, 0u});
        for (int k = 0; k < 4; k++) {
          cmd.clearColorImage(densityImages[k]->getImage(),
                              vk::ImageLayout::eGeneral, zero, range);
        }
        cmd.fillBuffer(tileBuffer->getBuffer(), 0, tileBuffer->getBufferSize(),
                       0u);
      });
}

// M7 Task 14: export the accumulation canvas to a PNG. device.waitIdle (the
// simplest correct sync), copy the GENERAL-layout RGBA8 image into a
// host-visible buffer (copyImageToBuffer; GENERAL is a valid transfer-src
// layout), then write it with stbi_write_png. Filename is
// build/paint_<timestamp>.png (the app runs from build/). On failure the
// status string reports it and the sim continues.
void VgeExample::saveCanvasPng() {
  const uint32_t w = kCanvasTexRes;
  const uint32_t h = kCanvasTexRes;

  // Stop the GPU so the canvas is settled and safe to read (no in-flight
  // deposit/sample). Heavy but correct, and Save is a rare manual action.
  device.waitIdle();

  pngCopy = std::make_unique<vgeu::VgeuBuffer>(
      globalAllocator->getAllocator(), 4u, w * h,
      vk::BufferUsageFlagBits::eTransferDst, VMA_MEMORY_USAGE_AUTO,
      VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
          VMA_ALLOCATION_CREATE_MAPPED_BIT);
  pngFence = vk::raii::Fence(device, vk::FenceCreateInfo());

  vgeu::oneTimeSubmit(
      device, commandPool, queue, *pngFence,
      [&](const vk::raii::CommandBuffer& cmd) {
        vk::ImageSubresourceRange range(vk::ImageAspectFlagBits::eColor, 0, 1,
                                        0, 1);
        // Transition GENERAL -> TRANSFER_SRC_OPTIMAL for the copy (also makes
        // prior deposit/sample writes visible), then restore GENERAL so the
        // descriptor / deposit / sample keep working. Validation flags GENERAL
        // as non-optimal for vkCmdCopyImageToBuffer.
        vk::ImageMemoryBarrier toTransfer(
            vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eShaderRead,
            vk::AccessFlagBits::eTransferRead, vk::ImageLayout::eGeneral,
            vk::ImageLayout::eTransferSrcOptimal, VK_QUEUE_FAMILY_IGNORED,
            VK_QUEUE_FAMILY_IGNORED, canvasImage->getImage(), range);
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader |
                                vk::PipelineStageFlagBits::eFragmentShader,
                            vk::PipelineStageFlagBits::eTransfer,
                            vk::DependencyFlags{}, nullptr, nullptr,
                            toTransfer);
        vk::BufferImageCopy region(
            0, 0, 0,
            vk::ImageSubresourceLayers(vk::ImageAspectFlagBits::eColor, 0, 0,
                                       1),
            vk::Offset3D(0, 0, 0), vk::Extent3D(w, h, 1));
        cmd.copyImageToBuffer(canvasImage->getImage(),
                              vk::ImageLayout::eTransferSrcOptimal,
                              pngCopy->getBuffer(), region);
        vk::ImageMemoryBarrier backToGeneral(
            vk::AccessFlagBits::eTransferRead,
            vk::AccessFlagBits::eShaderWrite | vk::AccessFlagBits::eShaderRead,
            vk::ImageLayout::eTransferSrcOptimal, vk::ImageLayout::eGeneral,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            canvasImage->getImage(), range);
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
                            vk::PipelineStageFlagBits::eComputeShader |
                                vk::PipelineStageFlagBits::eFragmentShader,
                            vk::DependencyFlags{}, nullptr, nullptr,
                            backToGeneral);
      });

  finishCanvasPng();
}

// The copy has arrived when saveCanvasPng() calls this, except in the web
// version: there render() calls it until it has.
void VgeExample::finishCanvasPng() {
  if (!pngCopy || pngFence.getStatus() != vk::Result::eSuccess) return;
  const uint32_t w = kCanvasTexRes;
  const uint32_t h = kCanvasTexRes;

  // Timestamped filename (relative to cwd = build/).
  std::time_t t = std::time(nullptr);
  std::tm tm{};
#if defined(_WIN32)
  localtime_s(&tm, &t);
#else
  localtime_r(&t, &tm);
#endif
  char name[64];
  std::strftime(name, sizeof(name), "paint_%Y%m%d_%H%M%S.png", &tm);

  int ok = stbi_write_png(name, static_cast<int>(w), static_cast<int>(h), 4,
                          pngCopy->getMappedData(), static_cast<int>(w * 4u));
  pngCopy.reset();
  if (ok) {
    vgeu::offerDownload(name);
    saveStatus = std::string("saved ") + name;
    std::cout << "[paint_splatter] " << saveStatus << std::endl;
  } else {
    saveStatus = std::string("SAVE FAILED: ") + name;
    std::cerr << "[paint_splatter] " << saveStatus << std::endl;
  }
}

void VgeExample::createUniformBuffers() {
  uniformBuffers.reserve(MAX_CONCURRENT_FRAMES);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    uniformBuffers.push_back(std::make_unique<vgeu::VgeuBuffer>(
        globalAllocator->getAllocator(), sizeof(GlobalUbo), 1,
        vk::BufferUsageFlagBits::eUniformBuffer, VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT |
            VMA_ALLOCATION_CREATE_HOST_ACCESS_ALLOW_TRANSFER_INSTEAD_BIT));
    std::memcpy(uniformBuffers[i]->getMappedData(), &globalUbo,
                sizeof(GlobalUbo));
  }
}

void VgeExample::createDescriptorSetLayout() {
  // set=0, binding=0: GlobalUbo (vertex stage)
  // set=0, binding=1: canvas accumulation texture (fragment stage, sampled by
  // canvas.frag). The particle/marker pipelines share this layout but don't
  // read binding 1 (a bound-but-unused sampler is valid).
  std::array<vk::DescriptorSetLayoutBinding, 2> bindings{
      vk::DescriptorSetLayoutBinding(0, vk::DescriptorType::eUniformBuffer, 1,
                                     vk::ShaderStageFlagBits::eVertex |
                                         vk::ShaderStageFlagBits::eFragment),
      vk::DescriptorSetLayoutBinding(1,
                                     vk::DescriptorType::eCombinedImageSampler,
                                     1, vk::ShaderStageFlagBits::eFragment),
  };
  vk::DescriptorSetLayoutCreateInfo layoutCI({}, bindings);
  descriptorSetLayout = vk::raii::DescriptorSetLayout(device, layoutCI);

  vk::PipelineLayoutCreateInfo pipelineLayoutCI({}, *descriptorSetLayout);
  pipelineLayout = vk::raii::PipelineLayout(device, pipelineLayoutCI);
}

void VgeExample::createDescriptorPool() {
  // Canvas UBO: MAX_CONCURRENT_FRAMES
  // Compute UBO: MAX_CONCURRENT_FRAMES
  // Compute SSBO: MAX_CONCURRENT_FRAMES
  std::vector<vk::DescriptorPoolSize> poolSizes;
  // Canvas/Global UBO (MAX_CONCURRENT_FRAMES) + SsfUbo composite UBO
  // (MAX_CONCURRENT_FRAMES) + composite binding 4's GlobalUbo re-bind
  // (MAX_CONCURRENT_FRAMES, slice 2 Task 2.4).
  poolSizes.emplace_back(vk::DescriptorType::eUniformBuffer,
                         MAX_CONCURRENT_FRAMES * 4u);
  // Compute set: 10 storage buffers per frame (particles, cellCount, cellStart,
  // canvas tiles, sortedIds, deltaP, particlesPrev for the ping-pong predict,
  // plus liveCount + prevLiveCount for M6-C-2 compaction).
  poolSizes.emplace_back(vk::DescriptorType::eStorageBuffer,
                         MAX_CONCURRENT_FRAMES * 10u);
  // Canvas texture sampler (one per graphics descriptor set) + composite
  // fluidLinearDepth/fluidColor/fluidDepthSmooth/fluidThickness/canvas (5
  // per frame -- slice 2 Task 2.4 added smoothed-depth, slice 3 Task 3.2
  // added thickness).
  poolSizes.emplace_back(vk::DescriptorType::eCombinedImageSampler,
                         MAX_CONCURRENT_FRAMES * 8u);  // + frontDepthSets
  // Storage images per compute set: 1 canvas (binding 8) + 4 K/S accumulators
  // (11-14) + 1 dry layer (15) = 6, plus the slice-2 bilateral blur's 2
  // descriptor sets per frame (X: linearDepth->tmp, Y: tmp->smooth, X2:
  // smooth->tmp) x 2 storage-image bindings each = 6.
  poolSizes.emplace_back(
      vk::DescriptorType::eStorageImage,
      MAX_CONCURRENT_FRAMES * 6u + MAX_CONCURRENT_FRAMES * 6u);
  vk::DescriptorPoolCreateInfo descriptorPoolCI(
      vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
      MAX_CONCURRENT_FRAMES * 3u + MAX_CONCURRENT_FRAMES * 4u, poolSizes);
  descriptorPool = vk::raii::DescriptorPool(device, descriptorPoolCI);
}

void VgeExample::createDescriptorSets() {
  vk::DescriptorSetAllocateInfo allocInfo(*descriptorPool,
                                          *descriptorSetLayout);
  descriptorSets.reserve(MAX_CONCURRENT_FRAMES);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    descriptorSets.push_back(
        std::move(vk::raii::DescriptorSets(device, allocInfo).front()));
  }

  std::vector<vk::DescriptorBufferInfo> bufferInfos;
  bufferInfos.reserve(uniformBuffers.size());
  // The canvas image is sampled in GENERAL layout (it's also a compute storage
  // image in M6-B); descriptorImageInfo is stable so build it once per set.
  std::vector<vk::DescriptorImageInfo> imageInfos;
  imageInfos.reserve(uniformBuffers.size());
  std::vector<vk::WriteDescriptorSet> writeDescriptorSets;
  writeDescriptorSets.reserve(uniformBuffers.size() * 2u);

  for (uint32_t i = 0; i < static_cast<uint32_t>(uniformBuffers.size()); i++) {
    bufferInfos.push_back(uniformBuffers[i]->descriptorInfo());
    writeDescriptorSets.emplace_back(*descriptorSets[i], 0, 0,
                                     vk::DescriptorType::eUniformBuffer,
                                     nullptr, bufferInfos.back());
    imageInfos.push_back(canvasImage->descriptorImageInfo(
        *canvasSampler, vk::ImageLayout::eGeneral));
    writeDescriptorSets.emplace_back(*descriptorSets[i], 1, 0,
                                     vk::DescriptorType::eCombinedImageSampler,
                                     imageInfos.back());
  }
  device.updateDescriptorSets(writeDescriptorSets, nullptr);
}

void VgeExample::createPipelines() {
  auto vertCode =
      vgeu::readFile(getShadersPath() + "/paint_splatter/canvas.vert.spv");
  auto fragCode =
      vgeu::readFile(getShadersPath() + "/paint_splatter/canvas.frag.spv");

  vk::raii::ShaderModule vertShaderModule =
      vgeu::createShaderModule(device, vertCode);
  vk::raii::ShaderModule fragShaderModule =
      vgeu::createShaderModule(device, fragCode);

  std::array<vk::PipelineShaderStageCreateInfo, 2> shaderStageCIs{
      vk::PipelineShaderStageCreateInfo(vk::PipelineShaderStageCreateFlags(),
                                        vk::ShaderStageFlagBits::eVertex,
                                        *vertShaderModule, "main", nullptr),
      vk::PipelineShaderStageCreateInfo(vk::PipelineShaderStageCreateFlags(),
                                        vk::ShaderStageFlagBits::eFragment,
                                        *fragShaderModule, "main", nullptr),
  };

  // Vertex input: binding 0 = CanvasVertex (position vec3 + uv vec2)
  vk::VertexInputBindingDescription vertexInputBindingDescription(
      0, sizeof(CanvasVertex));

  std::vector<vk::VertexInputAttributeDescription>
      vertexInputAttributeDescriptions;
  vertexInputAttributeDescriptions.emplace_back(
      0, 0, vk::Format::eR32G32B32Sfloat, offsetof(CanvasVertex, position));
  vertexInputAttributeDescriptions.emplace_back(1, 0, vk::Format::eR32G32Sfloat,
                                                offsetof(CanvasVertex, uv));

  vk::PipelineVertexInputStateCreateInfo vertexInputSCI(
      vk::PipelineVertexInputStateCreateFlags(), vertexInputBindingDescription,
      vertexInputAttributeDescriptions);

  vk::PipelineInputAssemblyStateCreateInfo inputAssemblySCI(
      vk::PipelineInputAssemblyStateCreateFlags(),
      vk::PrimitiveTopology::eTriangleList);

  vk::PipelineViewportStateCreateInfo viewportSCI(
      vk::PipelineViewportStateCreateFlags(), 1, nullptr, 1, nullptr);

  // Back-face cull OFF so quad is visible from both sides
  vk::PipelineRasterizationStateCreateInfo rasterizationSCI(
      vk::PipelineRasterizationStateCreateFlags(), false, false,
      vk::PolygonMode::eFill, vk::CullModeFlagBits::eNone,
      vk::FrontFace::eCounterClockwise, false, 0.0f, 0.0f, 0.0f, 1.0f);

  vk::PipelineMultisampleStateCreateInfo multisampleSCI(
      vk::PipelineMultisampleStateCreateFlags(), vk::SampleCountFlagBits::e1);

  vk::StencilOpState stencilOpState(vk::StencilOp::eKeep, vk::StencilOp::eKeep,
                                    vk::StencilOp::eKeep,
                                    vk::CompareOp::eAlways);
  // Depth test on
  vk::PipelineDepthStencilStateCreateInfo depthStencilSCI(
      vk::PipelineDepthStencilStateCreateFlags(), true, true,
      vk::CompareOp::eLessOrEqual, false, false, stencilOpState,
      stencilOpState);

  vk::PipelineColorBlendAttachmentState colorBlendAttachmentState(
      false, vk::BlendFactor::eZero, vk::BlendFactor::eZero, vk::BlendOp::eAdd,
      vk::BlendFactor::eZero, vk::BlendFactor::eZero, vk::BlendOp::eAdd,
      vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
          vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA);

  vk::PipelineColorBlendStateCreateInfo colorBlendSCI(
      vk::PipelineColorBlendStateCreateFlags(), false, vk::LogicOp::eNoOp,
      colorBlendAttachmentState, {{1.0f, 1.0f, 1.0f, 1.0f}});

  std::array<vk::DynamicState, 2> dynamicStates = {vk::DynamicState::eViewport,
                                                   vk::DynamicState::eScissor};
  vk::PipelineDynamicStateCreateInfo dynamicSCI(
      vk::PipelineDynamicStateCreateFlags(), dynamicStates);

  vk::GraphicsPipelineCreateInfo graphicsPipelineCI(
      vk::PipelineCreateFlags(), shaderStageCIs, &vertexInputSCI,
      &inputAssemblySCI, nullptr, &viewportSCI, &rasterizationSCI,
      &multisampleSCI, &depthStencilSCI, &colorBlendSCI, &dynamicSCI,
      *pipelineLayout, *renderPass);

  pipeline = vk::raii::Pipeline(device, pipelineCache, graphicsPipelineCI);
}

// ---------------------------------------------------------------------------
// Particle debug renderer: point list, same set=0 GlobalUbo layout
// Stride = sizeof(Particle) = 64; attr 0 = pos, attr 1 = vel (skip), attr 2 =
// predict (skip), attr 3 = color (location 1 in shader maps to inColor).
// ---------------------------------------------------------------------------
void VgeExample::createParticlePipeline() {
  auto vertCode =
      vgeu::readFile(getShadersPath() + "/paint_splatter/particle.vert.spv");
  auto fragCode =
      vgeu::readFile(getShadersPath() + "/paint_splatter/particle.frag.spv");

  vk::raii::ShaderModule vertShaderModule =
      vgeu::createShaderModule(device, vertCode);
  vk::raii::ShaderModule fragShaderModule =
      vgeu::createShaderModule(device, fragCode);

  std::array<vk::PipelineShaderStageCreateInfo, 2> shaderStageCIs{
      vk::PipelineShaderStageCreateInfo(vk::PipelineShaderStageCreateFlags(),
                                        vk::ShaderStageFlagBits::eVertex,
                                        *vertShaderModule, "main", nullptr),
      vk::PipelineShaderStageCreateInfo(vk::PipelineShaderStageCreateFlags(),
                                        vk::ShaderStageFlagBits::eFragment,
                                        *fragShaderModule, "main", nullptr),
  };

  // Binding 0: Particle SSBO used as vertex buffer, stride = sizeof(Particle)
  vk::VertexInputBindingDescription bindingDesc(0, sizeof(Particle));

  // location=0  inPos   = Particle::pos   at offset 0
  // location=1  inVel   = Particle::vel   at offset 16  (needed in vert for
  //                                                       attribute layout)
  // location=2  inPred  = Particle::predict at offset 32
  // location=3  inColor = Particle::color at offset 48
  // The shader only uses location=0 (inPos) and location=3 (inColor).
  // We declare all 4 so the binding stride is correct.
  std::vector<vk::VertexInputAttributeDescription> attrDescs;
  attrDescs.emplace_back(0, 0, vk::Format::eR32G32B32A32Sfloat,
                         static_cast<uint32_t>(offsetof(Particle, pos)));
  attrDescs.emplace_back(1, 0, vk::Format::eR32G32B32A32Sfloat,
                         static_cast<uint32_t>(offsetof(Particle, vel)));
  attrDescs.emplace_back(2, 0, vk::Format::eR32G32B32A32Sfloat,
                         static_cast<uint32_t>(offsetof(Particle, predict)));
  attrDescs.emplace_back(3, 0, vk::Format::eR32G32B32A32Sfloat,
                         static_cast<uint32_t>(offsetof(Particle, color)));

  vk::PipelineVertexInputStateCreateInfo vertexInputSCI(
      vk::PipelineVertexInputStateCreateFlags(), bindingDesc, attrDescs);

  // Point list topology
  vk::PipelineInputAssemblyStateCreateInfo inputAssemblySCI(
      vk::PipelineInputAssemblyStateCreateFlags(),
      vk::PrimitiveTopology::ePointList);

  vk::PipelineViewportStateCreateInfo viewportSCI(
      vk::PipelineViewportStateCreateFlags(), 1, nullptr, 1, nullptr);

  vk::PipelineRasterizationStateCreateInfo rasterizationSCI(
      vk::PipelineRasterizationStateCreateFlags(), false, false,
      vk::PolygonMode::eFill, vk::CullModeFlagBits::eNone,
      vk::FrontFace::eCounterClockwise, false, 0.0f, 0.0f, 0.0f, 1.0f);

  vk::PipelineMultisampleStateCreateInfo multisampleSCI(
      vk::PipelineMultisampleStateCreateFlags(), vk::SampleCountFlagBits::e1);

  vk::StencilOpState stencilOpState(vk::StencilOp::eKeep, vk::StencilOp::eKeep,
                                    vk::StencilOp::eKeep,
                                    vk::CompareOp::eAlways);
  vk::PipelineDepthStencilStateCreateInfo depthStencilSCI(
      vk::PipelineDepthStencilStateCreateFlags(), true, true,
      vk::CompareOp::eLessOrEqual, false, false, stencilOpState,
      stencilOpState);

  vk::PipelineColorBlendAttachmentState colorBlendAttachmentState(
      false, vk::BlendFactor::eZero, vk::BlendFactor::eZero, vk::BlendOp::eAdd,
      vk::BlendFactor::eZero, vk::BlendFactor::eZero, vk::BlendOp::eAdd,
      vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
          vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA);

  vk::PipelineColorBlendStateCreateInfo colorBlendSCI(
      vk::PipelineColorBlendStateCreateFlags(), false, vk::LogicOp::eNoOp,
      colorBlendAttachmentState, {{1.0f, 1.0f, 1.0f, 1.0f}});

  std::array<vk::DynamicState, 2> dynamicStates = {vk::DynamicState::eViewport,
                                                   vk::DynamicState::eScissor};
  vk::PipelineDynamicStateCreateInfo dynamicSCI(
      vk::PipelineDynamicStateCreateFlags(), dynamicStates);

  // Reuse the same pipelineLayout (set=0 = GlobalUbo)
  vk::GraphicsPipelineCreateInfo graphicsPipelineCI(
      vk::PipelineCreateFlags(), shaderStageCIs, &vertexInputSCI,
      &inputAssemblySCI, nullptr, &viewportSCI, &rasterizationSCI,
      &multisampleSCI, &depthStencilSCI, &colorBlendSCI, &dynamicSCI,
      *pipelineLayout, *renderPass);

  particlePipeline =
      vk::raii::Pipeline(device, pipelineCache, graphicsPipelineCI);

  // Spoid marker pipeline: identical state (same layout + Particle vertex
  // input), but larger, bordered-disc shaders so the eyedroppers stand out.
  auto mVertCode =
      vgeu::readFile(getShadersPath() + "/paint_splatter/marker.vert.spv");
  auto mFragCode =
      vgeu::readFile(getShadersPath() + "/paint_splatter/marker.frag.spv");
  vk::raii::ShaderModule mVertModule =
      vgeu::createShaderModule(device, mVertCode);
  vk::raii::ShaderModule mFragModule =
      vgeu::createShaderModule(device, mFragCode);
  std::array<vk::PipelineShaderStageCreateInfo, 2> markerStageCIs{
      vk::PipelineShaderStageCreateInfo(vk::PipelineShaderStageCreateFlags(),
                                        vk::ShaderStageFlagBits::eVertex,
                                        *mVertModule, "main", nullptr),
      vk::PipelineShaderStageCreateInfo(vk::PipelineShaderStageCreateFlags(),
                                        vk::ShaderStageFlagBits::eFragment,
                                        *mFragModule, "main", nullptr),
  };
  vk::GraphicsPipelineCreateInfo markerPipelineCI(
      vk::PipelineCreateFlags(), markerStageCIs, &vertexInputSCI,
      &inputAssemblySCI, nullptr, &viewportSCI, &rasterizationSCI,
      &multisampleSCI, &depthStencilSCI, &colorBlendSCI, &dynamicSCI,
      *pipelineLayout, *renderPass);
  markerPipeline = vk::raii::Pipeline(device, pipelineCache, markerPipelineCI);
}

void VgeExample::createFluidDepthPipeline() {
  auto vertCode =
      vgeu::readFile(getShadersPath() + "/paint_splatter/fluid_depth.vert.spv");
  auto fragCode =
      vgeu::readFile(getShadersPath() + "/paint_splatter/fluid_depth.frag.spv");

  vk::raii::ShaderModule vertShaderModule =
      vgeu::createShaderModule(device, vertCode);
  vk::raii::ShaderModule fragShaderModule =
      vgeu::createShaderModule(device, fragCode);

  std::array<vk::PipelineShaderStageCreateInfo, 2> shaderStageCIs{
      vk::PipelineShaderStageCreateInfo(vk::PipelineShaderStageCreateFlags(),
                                        vk::ShaderStageFlagBits::eVertex,
                                        *vertShaderModule, "main", nullptr),
      vk::PipelineShaderStageCreateInfo(vk::PipelineShaderStageCreateFlags(),
                                        vk::ShaderStageFlagBits::eFragment,
                                        *fragShaderModule, "main", nullptr),
  };

  // Binding 0: Particle SSBO used as vertex buffer, stride = sizeof(Particle)
  vk::VertexInputBindingDescription bindingDesc(0, sizeof(Particle));

  // Only what the splat needs: centre (predict), colour and shape.
  std::vector<vk::VertexInputAttributeDescription> attrDescs;
  attrDescs.emplace_back(2, 0, vk::Format::eR32G32B32A32Sfloat,
                         static_cast<uint32_t>(offsetof(Particle, predict)));
  attrDescs.emplace_back(3, 0, vk::Format::eR32G32B32A32Sfloat,
                         static_cast<uint32_t>(offsetof(Particle, color)));
  // Render ellipsoid written by surface.comp.
  attrDescs.emplace_back(4, 0, vk::Format::eR32G32B32A32Sfloat,
                         static_cast<uint32_t>(offsetof(Particle, shapeA)));
  attrDescs.emplace_back(5, 0, vk::Format::eR32G32Sfloat,
                         static_cast<uint32_t>(offsetof(Particle, shapeB)));

  vk::PipelineVertexInputStateCreateInfo vertexInputSCI(
      vk::PipelineVertexInputStateCreateFlags(), bindingDesc, attrDescs);

  // Point list topology
  vk::PipelineInputAssemblyStateCreateInfo inputAssemblySCI(
      vk::PipelineInputAssemblyStateCreateFlags(),
      vk::PrimitiveTopology::ePointList);

  vk::PipelineViewportStateCreateInfo viewportSCI(
      vk::PipelineViewportStateCreateFlags(), 1, nullptr, 1, nullptr);

  vk::PipelineRasterizationStateCreateInfo rasterizationSCI(
      vk::PipelineRasterizationStateCreateFlags(), false, false,
      vk::PolygonMode::eFill, vk::CullModeFlagBits::eNone,
      vk::FrontFace::eCounterClockwise, false, 0.0f, 0.0f, 0.0f, 1.0f);

  vk::PipelineMultisampleStateCreateInfo multisampleSCI(
      vk::PipelineMultisampleStateCreateFlags(), vk::SampleCountFlagBits::e1);

  vk::StencilOpState stencilOpState(vk::StencilOp::eKeep, vk::StencilOp::eKeep,
                                    vk::StencilOp::eKeep,
                                    vk::CompareOp::eAlways);
  vk::PipelineDepthStencilStateCreateInfo depthStencilSCI(
      vk::PipelineDepthStencilStateCreateFlags(), true, true,
      vk::CompareOp::eLessOrEqual, false, false, stencilOpState,
      stencilOpState);

  // Two color attachments (linearDepth + color) on the offscreen fluid render
  // pass. Both blendEnable=false: nearest-wins-by-depth, no blending needed.
  std::array<vk::PipelineColorBlendAttachmentState, 2> cba;
  cba[0] = vk::PipelineColorBlendAttachmentState(
      false, vk::BlendFactor::eOne, vk::BlendFactor::eZero, vk::BlendOp::eAdd,
      vk::BlendFactor::eOne, vk::BlendFactor::eZero, vk::BlendOp::eAdd,
      vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
          vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA);
  cba[1] = cba[0];
  vk::PipelineColorBlendStateCreateInfo colorBlendSCI(
      {}, false, vk::LogicOp::eNoOp, cba, {{0.f, 0.f, 0.f, 0.f}});

  std::array<vk::DynamicState, 2> dynamicStates = {vk::DynamicState::eViewport,
                                                   vk::DynamicState::eScissor};
  vk::PipelineDynamicStateCreateInfo dynamicSCI(
      vk::PipelineDynamicStateCreateFlags(), dynamicStates);

  // Reuse the same pipelineLayout (set=0 = GlobalUbo); the imposter shaders
  // only use binding 0. Render into the offscreen fluid framebuffer's pass.
  vk::GraphicsPipelineCreateInfo graphicsPipelineCI(
      vk::PipelineCreateFlags(), shaderStageCIs, &vertexInputSCI,
      &inputAssemblySCI, nullptr, &viewportSCI, &rasterizationSCI,
      &multisampleSCI, &depthStencilSCI, &colorBlendSCI, &dynamicSCI,
      *pipelineLayout, *fluidFB.renderPass);

  fluidDepthPipeline =
      vk::raii::Pipeline(device, pipelineCache, graphicsPipelineCI);
}

// Builds the additive thickness pipeline (slice 3, Task 3.1): same imposter
// vertex stage as the depth pipeline (fluid_depth.vert), a dedicated fragment
// shader (fluid_thickness.frag) that outputs per-fragment chord length, depth
// test/write OFF (accumulate over all overlapping spheres regardless of order),
// and additive blending into the single R16F thickness attachment. Reuses
// pipelineLayout (set 0 = GlobalUbo) and renders into fluidThicknessFB's pass.
void VgeExample::createFluidThicknessPipeline() {
  // Depth and concentration of the front surface.
  std::array<vk::DescriptorSetLayoutBinding, 2> binding{
      vk::DescriptorSetLayoutBinding(0,
                                     vk::DescriptorType::eCombinedImageSampler,
                                     1, vk::ShaderStageFlagBits::eFragment),
      vk::DescriptorSetLayoutBinding(1,
                                     vk::DescriptorType::eCombinedImageSampler,
                                     1, vk::ShaderStageFlagBits::eFragment)};
  frontDepthSetLayout = vk::raii::DescriptorSetLayout(
      device, vk::DescriptorSetLayoutCreateInfo({}, binding));
  std::array<vk::DescriptorSetLayout, 2> setLayouts{*descriptorSetLayout,
                                                    *frontDepthSetLayout};
  fluidThicknessPipelineLayout = vk::raii::PipelineLayout(
      device, vk::PipelineLayoutCreateInfo({}, setLayouts));
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    // Written in writeFluidDescriptors().
    frontDepthSets.push_back(
        std::move(vk::raii::DescriptorSets(
                      device, vk::DescriptorSetAllocateInfo(
                                  *descriptorPool, *frontDepthSetLayout))
                      .front()));
  }

  auto vertCode =
      vgeu::readFile(getShadersPath() + "/paint_splatter/fluid_depth.vert.spv");
  auto fragCode = vgeu::readFile(getShadersPath() +
                                 "/paint_splatter/fluid_thickness.frag.spv");

  vk::raii::ShaderModule vertShaderModule =
      vgeu::createShaderModule(device, vertCode);
  vk::raii::ShaderModule fragShaderModule =
      vgeu::createShaderModule(device, fragCode);

  std::array<vk::PipelineShaderStageCreateInfo, 2> shaderStageCIs{
      vk::PipelineShaderStageCreateInfo(vk::PipelineShaderStageCreateFlags(),
                                        vk::ShaderStageFlagBits::eVertex,
                                        *vertShaderModule, "main", nullptr),
      vk::PipelineShaderStageCreateInfo(vk::PipelineShaderStageCreateFlags(),
                                        vk::ShaderStageFlagBits::eFragment,
                                        *fragShaderModule, "main", nullptr),
  };

  // Binding 0: Particle SSBO used as vertex buffer, stride = sizeof(Particle)
  vk::VertexInputBindingDescription bindingDesc(0, sizeof(Particle));

  // Only what the splat needs: centre (predict), colour and shape.
  std::vector<vk::VertexInputAttributeDescription> attrDescs;
  attrDescs.emplace_back(2, 0, vk::Format::eR32G32B32A32Sfloat,
                         static_cast<uint32_t>(offsetof(Particle, predict)));
  attrDescs.emplace_back(3, 0, vk::Format::eR32G32B32A32Sfloat,
                         static_cast<uint32_t>(offsetof(Particle, color)));
  // Render ellipsoid written by surface.comp.
  attrDescs.emplace_back(4, 0, vk::Format::eR32G32B32A32Sfloat,
                         static_cast<uint32_t>(offsetof(Particle, shapeA)));
  attrDescs.emplace_back(5, 0, vk::Format::eR32G32Sfloat,
                         static_cast<uint32_t>(offsetof(Particle, shapeB)));

  vk::PipelineVertexInputStateCreateInfo vertexInputSCI(
      vk::PipelineVertexInputStateCreateFlags(), bindingDesc, attrDescs);

  // Point list topology
  vk::PipelineInputAssemblyStateCreateInfo inputAssemblySCI(
      vk::PipelineInputAssemblyStateCreateFlags(),
      vk::PrimitiveTopology::ePointList);

  vk::PipelineViewportStateCreateInfo viewportSCI(
      vk::PipelineViewportStateCreateFlags(), 1, nullptr, 1, nullptr);

  vk::PipelineRasterizationStateCreateInfo rasterizationSCI(
      vk::PipelineRasterizationStateCreateFlags(), false, false,
      vk::PolygonMode::eFill, vk::CullModeFlagBits::eNone,
      vk::FrontFace::eCounterClockwise, false, 0.0f, 0.0f, 0.0f, 1.0f);

  vk::PipelineMultisampleStateCreateInfo multisampleSCI(
      vk::PipelineMultisampleStateCreateFlags(), vk::SampleCountFlagBits::e1);

  // Depth test/write OFF: thickness accumulates over ALL overlapping spheres
  // along the view ray regardless of front-to-back order.
  vk::StencilOpState stencilOpState(vk::StencilOp::eKeep, vk::StencilOp::eKeep,
                                    vk::StencilOp::eKeep,
                                    vk::CompareOp::eAlways);
  vk::PipelineDepthStencilStateCreateInfo depthStencilSCI(
      vk::PipelineDepthStencilStateCreateFlags(), false, false,
      vk::CompareOp::eAlways, false, false, stencilOpState, stencilOpState);

  // Single RGBA16F color attachment, additive blending: dst = dst + src.
  vk::PipelineColorBlendAttachmentState cba(
      true, vk::BlendFactor::eOne, vk::BlendFactor::eOne, vk::BlendOp::eAdd,
      vk::BlendFactor::eOne, vk::BlendFactor::eOne, vk::BlendOp::eAdd,
      vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
          vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA);
  vk::PipelineColorBlendStateCreateInfo colorBlendSCI(
      {}, false, vk::LogicOp::eNoOp, cba, {{0.f, 0.f, 0.f, 0.f}});

  std::array<vk::DynamicState, 2> dynamicStates = {vk::DynamicState::eViewport,
                                                   vk::DynamicState::eScissor};
  vk::PipelineDynamicStateCreateInfo dynamicSCI(
      vk::PipelineDynamicStateCreateFlags(), dynamicStates);

  // Render into the
  // thickness framebuffer's single-attachment pass.
  vk::GraphicsPipelineCreateInfo graphicsPipelineCI(
      vk::PipelineCreateFlags(), shaderStageCIs, &vertexInputSCI,
      &inputAssemblySCI, nullptr, &viewportSCI, &rasterizationSCI,
      &multisampleSCI, &depthStencilSCI, &colorBlendSCI, &dynamicSCI,
      *fluidThicknessPipelineLayout, *fluidThicknessFB.renderPass);

  fluidThicknessPipeline =
      vk::raii::Pipeline(device, pipelineCache, graphicsPipelineCI);
}

// ---------------------------------------------------------------------------
// Screen-space fluid rendering: fullscreen composite (Task 1.6)
// ---------------------------------------------------------------------------
// Builds the composite descriptor set layout (set=0: binding 0 =
// fluidLinearDepth, binding 1 = fluidColor, binding 2 = SsfUbo, all fragment
// stage), the nearest-filter clamp-to-edge sampler, per-frame SsfUbo buffers
// (host-visible mapped, mirroring uniformBuffers), per-frame descriptor sets
// allocated from the existing pool, and the fullscreen-triangle composite
// pipeline (no vertex input; depth test/write off; alpha-over blend) drawn
// into the MAIN render pass. Requires fluidFB (Task 1.3) and the descriptor
// pool to already exist.
void VgeExample::createFluidComposite() {
  // --- descriptor set layout + pipeline layout ---
  std::array<vk::DescriptorSetLayoutBinding, 7> bindings{
      vk::DescriptorSetLayoutBinding(0,
                                     vk::DescriptorType::eCombinedImageSampler,
                                     1, vk::ShaderStageFlagBits::eFragment),
      vk::DescriptorSetLayoutBinding(1,
                                     vk::DescriptorType::eCombinedImageSampler,
                                     1, vk::ShaderStageFlagBits::eFragment),
      vk::DescriptorSetLayoutBinding(2, vk::DescriptorType::eUniformBuffer, 1,
                                     vk::ShaderStageFlagBits::eFragment),
      // 3: blurred linear depth (smoothed), sampled in GENERAL layout (it's
      // also a compute storage image -- the blur's output target).
      vk::DescriptorSetLayoutBinding(3,
                                     vk::DescriptorType::eCombinedImageSampler,
                                     1, vk::ShaderStageFlagBits::eFragment),
      // 4: GlobalUbo (for the projection matrix, to derive gl_FragDepth from
      // the reconstructed eye-space depth).
      vk::DescriptorSetLayoutBinding(4, vk::DescriptorType::eUniformBuffer, 1,
                                     vk::ShaderStageFlagBits::eFragment),
      // 5: per-frame accumulated paint colour/thickness (RGBA16F, slice 3
      // Task 3.1), ends in ShaderReadOnlyOptimal -- sampled here for
      // Beer-Lambert thickness-based shading (Task 3.2).
      vk::DescriptorSetLayoutBinding(5,
                                     vk::DescriptorType::eCombinedImageSampler,
                                     1, vk::ShaderStageFlagBits::eFragment),
      // 6: the canvas painting, seen refracted through the liquid.
      vk::DescriptorSetLayoutBinding(6,
                                     vk::DescriptorType::eCombinedImageSampler,
                                     1, vk::ShaderStageFlagBits::eFragment),
  };
  vk::DescriptorSetLayoutCreateInfo layoutCI({}, bindings);
  ssfDescriptorSetLayout = vk::raii::DescriptorSetLayout(device, layoutCI);

  vk::PipelineLayoutCreateInfo pipelineLayoutCI({}, *ssfDescriptorSetLayout);
  fluidCompositePipelineLayout =
      vk::raii::PipelineLayout(device, pipelineLayoutCI);

  // --- sampler: nearest filter (debug grayscale needs no filtering),
  // clamp-to-edge (mirrors canvasSampler's address modes). ---
  fluidSampler = vk::raii::Sampler(
      device,
      vk::SamplerCreateInfo({}, vk::Filter::eNearest, vk::Filter::eNearest,
                            vk::SamplerMipmapMode::eNearest,
                            vk::SamplerAddressMode::eClampToEdge,
                            vk::SamplerAddressMode::eClampToEdge,
                            vk::SamplerAddressMode::eClampToEdge, 0.f, false,
                            1.f, false, vk::CompareOp::eAlways, 0.f, 0.f,
                            vk::BorderColor::eFloatOpaqueWhite, false));

  // --- per-frame SsfUbo buffers (host-visible mapped; mirrors
  // createUniformBuffers) ---
  ssfUboBuffers.reserve(MAX_CONCURRENT_FRAMES);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    ssfUboBuffers.push_back(std::make_unique<vgeu::VgeuBuffer>(
        globalAllocator->getAllocator(), sizeof(SsfUbo), 1,
        vk::BufferUsageFlagBits::eUniformBuffer, VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT));
  }

  // --- per-frame descriptor sets, allocated from the existing pool ---
  vk::DescriptorSetAllocateInfo allocInfo(*descriptorPool,
                                          *ssfDescriptorSetLayout);
  ssfDescriptorSets.reserve(MAX_CONCURRENT_FRAMES);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    ssfDescriptorSets.push_back(
        std::move(vk::raii::DescriptorSets(device, allocInfo).front()));
  }

  // --- fullscreen-triangle composite pipeline (drawn into the MAIN pass) ---
  auto vertCode = vgeu::readFile(getShadersPath() +
                                 "/paint_splatter/fluid_composite.vert.spv");
  auto fragCode = vgeu::readFile(getShadersPath() +
                                 "/paint_splatter/fluid_composite.frag.spv");

  vk::raii::ShaderModule vertShaderModule =
      vgeu::createShaderModule(device, vertCode);
  vk::raii::ShaderModule fragShaderModule =
      vgeu::createShaderModule(device, fragCode);

  std::array<vk::PipelineShaderStageCreateInfo, 2> shaderStageCIs{
      vk::PipelineShaderStageCreateInfo(vk::PipelineShaderStageCreateFlags(),
                                        vk::ShaderStageFlagBits::eVertex,
                                        *vertShaderModule, "main", nullptr),
      vk::PipelineShaderStageCreateInfo(vk::PipelineShaderStageCreateFlags(),
                                        vk::ShaderStageFlagBits::eFragment,
                                        *fragShaderModule, "main", nullptr),
  };

  // No vertex input: the fullscreen triangle is generated from gl_VertexIndex.
  vk::PipelineVertexInputStateCreateInfo vertexInputSCI;

  vk::PipelineInputAssemblyStateCreateInfo inputAssemblySCI(
      vk::PipelineInputAssemblyStateCreateFlags(),
      vk::PrimitiveTopology::eTriangleList);

  vk::PipelineViewportStateCreateInfo viewportSCI(
      vk::PipelineViewportStateCreateFlags(), 1, nullptr, 1, nullptr);

  vk::PipelineRasterizationStateCreateInfo rasterizationSCI(
      vk::PipelineRasterizationStateCreateFlags(), false, false,
      vk::PolygonMode::eFill, vk::CullModeFlagBits::eNone,
      vk::FrontFace::eCounterClockwise, false, 0.0f, 0.0f, 0.0f, 1.0f);

  vk::PipelineMultisampleStateCreateInfo multisampleSCI(
      vk::PipelineMultisampleStateCreateFlags(), vk::SampleCountFlagBits::e1);

  vk::StencilOpState stencilOpState(vk::StencilOp::eKeep, vk::StencilOp::eKeep,
                                    vk::StencilOp::eKeep,
                                    vk::CompareOp::eAlways);
  // Lit fluid surface: depth test/write ON so it occludes the canvas and
  // depth-sorts with the 3D markers (gl_FragDepth is written from the
  // reconstructed eye-space depth in the fragment shader).
  vk::PipelineDepthStencilStateCreateInfo depthStencilSCI(
      vk::PipelineDepthStencilStateCreateFlags(), true, true,
      vk::CompareOp::eLessOrEqual, false, false, stencilOpState,
      stencilOpState);

  // Alpha-over blend: src=SrcAlpha dst=OneMinusSrcAlpha.
  vk::PipelineColorBlendAttachmentState colorBlendAttachmentState(
      true, vk::BlendFactor::eSrcAlpha, vk::BlendFactor::eOneMinusSrcAlpha,
      vk::BlendOp::eAdd, vk::BlendFactor::eSrcAlpha,
      vk::BlendFactor::eOneMinusSrcAlpha, vk::BlendOp::eAdd,
      vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
          vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA);

  vk::PipelineColorBlendStateCreateInfo colorBlendSCI(
      vk::PipelineColorBlendStateCreateFlags(), false, vk::LogicOp::eNoOp,
      colorBlendAttachmentState, {{1.0f, 1.0f, 1.0f, 1.0f}});

  std::array<vk::DynamicState, 2> dynamicStates = {vk::DynamicState::eViewport,
                                                   vk::DynamicState::eScissor};
  vk::PipelineDynamicStateCreateInfo dynamicSCI(
      vk::PipelineDynamicStateCreateFlags(), dynamicStates);

  vk::GraphicsPipelineCreateInfo graphicsPipelineCI(
      vk::PipelineCreateFlags(), shaderStageCIs, &vertexInputSCI,
      &inputAssemblySCI, nullptr, &viewportSCI, &rasterizationSCI,
      &multisampleSCI, &depthStencilSCI, &colorBlendSCI, &dynamicSCI,
      *fluidCompositePipelineLayout, *renderPass);

  fluidCompositePipeline =
      vk::raii::Pipeline(device, pipelineCache, graphicsPipelineCI);
}

// Opacity is 1 - exp(-this * pigment depth in world units). Opaque paint has a
// value of its own that makes one layer of particles hide well. The more
// transparent or watery the paint, the more its density shows, and then the
// liquid must be as dense as the mark it leaves: the canvas sums
// depositStrength over the particles of a layer, each spread by the stamp of
// deposit.comp, whose integral is 0.3 pi radius^2. The liquid is drawn thicker
// than it is, as the ellipsoids overlap (radius in fluid_depth.vert).
float VgeExample::pigmentSumPerDepth() const {
  const float particlesPerVolume = 1.f / (0.03f * 0.03f * 0.03f);
  const float texel = kCanvasWorld / static_cast<float>(kCanvasTexRes);
  const float radius = glm::clamp(depositRadius, texel, 48.f * texel);
  return particlesPerVolume * 0.3f * glm::pi<float>() * radius * radius;
}

glm::vec4 VgeExample::liquidOpacity() const {
  const float drawnRadius = 0.05f * pointScale / 0.03f;  // in particle spacings
  const float drawnVolume =
      4.f / 3.f * glm::pi<float>() * drawnRadius * drawnRadius * drawnRadius;
  const float dried =
      coverageK * depositStrength * pigmentSumPerDepth() / drawnVolume;
  const float opaque = 9.f * fluidThicknessScale;
  // Falls quickly, so that slightly transparent paint already keeps its
  // strength when it dries.
  const float opaqueness = std::pow(1.f - transparency, 3.f);
  return {opaque * hidingScale(), dried * hidingScale(), opaqueness, wetGloss};
}

// The outline of a dry mark is a contour of the summed pigment. One value for
// the whole canvas, so the most watery paint decides: the edge of a strong one
// next to it gets a little wider, instead of the watery one breaking up.
float VgeExample::outlineConcentration() const {
  float lowest = 1.f;
  for (const Spoid& s : spoids) lowest = std::min(lowest, s.concentration);
  return std::max(lowest, 0.02f);
}

// Fills and uploads this frame's SsfUbo: inverse projection (for view-space
// reconstruction in later slices), the light direction transformed into view
// space (mirrors how updateGlobalUbo derives view-space quantities from
// camera.getView()), the slider-driven param vectors, and the fluid targets'
// texel size.
void VgeExample::updateSsfUbo() {
  SsfUbo u{};
  u.invProjection = glm::inverse(camera.getProjection());
  glm::vec3 ld = (glm::length(fluidLightDir) < 1e-4f)
                     ? glm::vec3(0.f, -1.f, 0.f)
                     : glm::normalize(fluidLightDir);
  // lightDir.w carries the wrapped-diffuse amount (Green p.37); params1.y the
  // thickness-blur radius in texels (Green p.45).
  u.lightDir = glm::vec4(glm::mat3(camera.getView()) * ld,
                         fluidDiffuseWrap);  // xyz view space, w = diffuse wrap
  u.params0 = glm::vec4(fluidSpecPower, fluidSpecStrength, fluidThicknessScale,
                        static_cast<float>(fluidWaterMode ? 1 : 0));
  u.params1 = glm::vec4(
      fluidAmbient, fluidThicknessBlur * kParticleSpacing / 0.03f, 0.f, 0.f);
  u.params2 = liquidOpacity();
  u.texel = glm::vec4(1.f / fluidFB.width, 1.f / fluidFB.height,
                      (renderMode == RenderMode::FluidDepthDebug) ? 1.f : 0.f,
                      fluidDebugNormals ? 1.f : 0.f);
  std::memcpy(ssfUboBuffers[currentFrameIndex]->getMappedData(), &u, sizeof(u));
}

// ---------------------------------------------------------------------------
// Screen-space fluid bilateral blur: descriptor layout + per-frame sets
// (slice 2, Task 2.1). YAGNI: the compute pipeline + dispatch land in Task
// 2.3 -- this only builds the layout (with the BlurPush range so the layout
// is ready for that pipeline) and allocates/writes the ping-pong sets.
// ---------------------------------------------------------------------------
void VgeExample::createFluidBlur() {
  // Two storage-image bindings: 0 = input (read), 1 = output (write), both
  // compute-stage only.
  std::array<vk::DescriptorSetLayoutBinding, 2> bindings{
      vk::DescriptorSetLayoutBinding(0, vk::DescriptorType::eStorageImage, 1,
                                     vk::ShaderStageFlagBits::eCompute),
      vk::DescriptorSetLayoutBinding(1, vk::DescriptorType::eStorageImage, 1,
                                     vk::ShaderStageFlagBits::eCompute),
  };
  vk::DescriptorSetLayoutCreateInfo layoutCI({}, bindings);
  fluidBlurSetLayout = vk::raii::DescriptorSetLayout(device, layoutCI);

  // BlurPush range for Task 2.3's dispatch (direction + kernel params).
  vk::PushConstantRange pushRange(vk::ShaderStageFlagBits::eCompute, 0,
                                  sizeof(BlurPush));
  vk::PipelineLayoutCreateInfo pipelineLayoutCI({}, *fluidBlurSetLayout,
                                                pushRange);
  fluidBlurPipelineLayout = vk::raii::PipelineLayout(device, pipelineLayoutCI);

  // Two sets per frame, allocated from the existing pool:
  //   X: input = fluidFB.linearDepth[i] (storage, GENERAL), output = tmp[i]
  //   Y: input = tmp[i],                                    output = smooth[i]
  vk::DescriptorSetAllocateInfo allocInfoX(*descriptorPool,
                                           *fluidBlurSetLayout);
  vk::DescriptorSetAllocateInfo allocInfoY(*descriptorPool,
                                           *fluidBlurSetLayout);
  fluidBlurSetsX.reserve(MAX_CONCURRENT_FRAMES);
  fluidBlurSetsY.reserve(MAX_CONCURRENT_FRAMES);
  fluidBlurSetsX2.reserve(MAX_CONCURRENT_FRAMES);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    fluidBlurSetsX.push_back(
        std::move(vk::raii::DescriptorSets(device, allocInfoX).front()));
    fluidBlurSetsY.push_back(
        std::move(vk::raii::DescriptorSets(device, allocInfoY).front()));
    fluidBlurSetsX2.push_back(
        std::move(vk::raii::DescriptorSets(device, allocInfoX).front()));
  }

  writeFluidDescriptors();

  // Compute pipeline (Task 2.3): separable bilateral blur, dispatched twice
  // per frame (X then Y) on the graphics queue using fluidBlurPipelineLayout.
  // Mirrors the compute.deposit/resolve creation in createComputePipeline().
  {
    auto code = vgeu::readFile(getShadersPath() +
                               "/paint_splatter/fluid_blur.comp.spv");
    vk::raii::ShaderModule module = vgeu::createShaderModule(device, code);
    vk::PipelineShaderStageCreateInfo stageCI(
        vk::PipelineShaderStageCreateFlags(), vk::ShaderStageFlagBits::eCompute,
        *module, "main", nullptr);
    vk::ComputePipelineCreateInfo pipelineCI(vk::PipelineCreateFlags(), stageCI,
                                             *fluidBlurPipelineLayout);
    fluidBlurPipeline = vk::raii::Pipeline(device, pipelineCache, pipelineCI);
  }
}

// Swapchain-sized fluid targets -> composite + blur descriptor sets.
void VgeExample::writeFluidDescriptors() {
  std::vector<vk::DescriptorImageInfo> imageInfos;
  imageInfos.reserve(MAX_CONCURRENT_FRAMES * 12u);
  std::vector<vk::DescriptorBufferInfo> bufferInfos;
  bufferInfos.reserve(MAX_CONCURRENT_FRAMES * 2u);
  std::vector<vk::WriteDescriptorSet> writeDescriptorSets;
  writeDescriptorSets.reserve(MAX_CONCURRENT_FRAMES * 14u);

  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    // linearDepth's render-pass finalLayout is GENERAL (slice 2: it's also
    // read as a storage image by the bilateral blur -- see
    // prepareFluidFramebuffer / createFluidBlur). A combined-image-sampler
    // read from a GENERAL-layout image is valid, so the imageLayout here
    // must match the attachment's actual layout.
    imageInfos.push_back(fluidFB.linearDepth[i]->descriptorImageInfo(
        *fluidSampler, vk::ImageLayout::eGeneral));
    writeDescriptorSets.emplace_back(*ssfDescriptorSets[i], 0, 0,
                                     vk::DescriptorType::eCombinedImageSampler,
                                     imageInfos.back());
    writeDescriptorSets.emplace_back(*frontDepthSets[i], 0, 0,
                                     vk::DescriptorType::eCombinedImageSampler,
                                     imageInfos.back());
    imageInfos.push_back(fluidFB.color[i]->descriptorImageInfo(
        *fluidSampler, vk::ImageLayout::eShaderReadOnlyOptimal));
    writeDescriptorSets.emplace_back(*ssfDescriptorSets[i], 1, 0,
                                     vk::DescriptorType::eCombinedImageSampler,
                                     imageInfos.back());
    writeDescriptorSets.emplace_back(*frontDepthSets[i], 1, 0,
                                     vk::DescriptorType::eCombinedImageSampler,
                                     imageInfos.back());
    bufferInfos.push_back(ssfUboBuffers[i]->descriptorInfo());
    writeDescriptorSets.emplace_back(*ssfDescriptorSets[i], 2, 0,
                                     vk::DescriptorType::eUniformBuffer,
                                     nullptr, bufferInfos.back());
    // 3: blurred depth -- also a compute storage image, GENERAL layout (same
    // reasoning as binding 0 above).
    imageInfos.push_back(fluidDepthSmooth[i]->descriptorImageInfo(
        *fluidSampler, vk::ImageLayout::eGeneral));
    writeDescriptorSets.emplace_back(*ssfDescriptorSets[i], 3, 0,
                                     vk::DescriptorType::eCombinedImageSampler,
                                     imageInfos.back());
    // 4: GlobalUbo -- same per-frame buffer bound at set 0 binding 0
    // elsewhere (mirrors createDescriptorSets's binding-0 write).
    bufferInfos.push_back(uniformBuffers[i]->descriptorInfo());
    writeDescriptorSets.emplace_back(*ssfDescriptorSets[i], 4, 0,
                                     vk::DescriptorType::eUniformBuffer,
                                     nullptr, bufferInfos.back());
    // 5: accumulated paint thickness (slice 3 Task 3.1 output), ends in
    // ShaderReadOnlyOptimal -- sampled directly (no GENERAL aliasing like
    // bindings 0/3).
    imageInfos.push_back(fluidThicknessFB.thickness[i]->descriptorImageInfo(
        *fluidSampler, vk::ImageLayout::eShaderReadOnlyOptimal));
    writeDescriptorSets.emplace_back(*ssfDescriptorSets[i], 5, 0,
                                     vk::DescriptorType::eCombinedImageSampler,
                                     imageInfos.back());
    // 6: canvas painting (GENERAL: also a compute storage image).
    imageInfos.push_back(canvasImage->descriptorImageInfo(
        *canvasSampler, vk::ImageLayout::eGeneral));
    writeDescriptorSets.emplace_back(*ssfDescriptorSets[i], 6, 0,
                                     vk::DescriptorType::eCombinedImageSampler,
                                     imageInfos.back());

    // Set X: linearDepth -> tmp
    imageInfos.emplace_back(nullptr, *fluidFB.linearDepth[i]->getImageView(),
                            vk::ImageLayout::eGeneral);
    writeDescriptorSets.emplace_back(*fluidBlurSetsX[i], 0, 0,
                                     vk::DescriptorType::eStorageImage,
                                     imageInfos.back());
    imageInfos.emplace_back(nullptr, *fluidDepthTmp[i]->getImageView(),
                            vk::ImageLayout::eGeneral);
    writeDescriptorSets.emplace_back(*fluidBlurSetsX[i], 1, 0,
                                     vk::DescriptorType::eStorageImage,
                                     imageInfos.back());

    // Set Y: tmp -> smooth
    imageInfos.emplace_back(nullptr, *fluidDepthTmp[i]->getImageView(),
                            vk::ImageLayout::eGeneral);
    writeDescriptorSets.emplace_back(*fluidBlurSetsY[i], 0, 0,
                                     vk::DescriptorType::eStorageImage,
                                     imageInfos.back());
    imageInfos.emplace_back(nullptr, *fluidDepthSmooth[i]->getImageView(),
                            vk::ImageLayout::eGeneral);
    writeDescriptorSets.emplace_back(*fluidBlurSetsY[i], 1, 0,
                                     vk::DescriptorType::eStorageImage,
                                     imageInfos.back());

    // Set X2: smooth -> tmp (iterations after the first)
    imageInfos.emplace_back(nullptr, *fluidDepthSmooth[i]->getImageView(),
                            vk::ImageLayout::eGeneral);
    writeDescriptorSets.emplace_back(*fluidBlurSetsX2[i], 0, 0,
                                     vk::DescriptorType::eStorageImage,
                                     imageInfos.back());
    imageInfos.emplace_back(nullptr, *fluidDepthTmp[i]->getImageView(),
                            vk::ImageLayout::eGeneral);
    writeDescriptorSets.emplace_back(*fluidBlurSetsX2[i], 1, 0,
                                     vk::DescriptorType::eStorageImage,
                                     imageInfos.back());
  }
  device.updateDescriptorSets(writeDescriptorSets, nullptr);
}

void VgeExample::windowResized() {
  // The base class has already waited for idle and rebuilt the swapchain. The
  // render passes are recreated with identical formats, so the pipelines built
  // against the old ones stay compatible.
  fluidThicknessFB = {};
  fluidFB = {};
  fluidDepthSmooth.clear();
  fluidDepthTmp.clear();
  prepareFluidFramebuffer();
  prepareFluidThicknessFramebuffer();
  writeFluidDescriptors();
}

// Compute write -> compute/fragment read, GENERAL->GENERAL. Used to make a
// blur pass's storage-image output visible to the next stage that reads it
// (the following blur pass on the compute queue, or -- for the final smooth
// target -- the composite's fragment-stage sample in a later task).
void VgeExample::imageBarrierGeneral(vk::raii::CommandBuffer& cb,
                                     vk::Image img) {
  vk::ImageMemoryBarrier b(
      vk::AccessFlagBits::eShaderWrite,
      vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite,
      vk::ImageLayout::eGeneral, vk::ImageLayout::eGeneral,
      VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img,
      vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1));
  cb.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                     vk::PipelineStageFlagBits::eComputeShader |
                         vk::PipelineStageFlagBits::eFragmentShader,
                     {}, nullptr, nullptr, b);
}

void VgeExample::createLinePipeline() {
  // Vertex input: same Particle layout as the particle/marker pipelines.
  vk::VertexInputBindingDescription bindingDesc(0, sizeof(Particle),
                                                vk::VertexInputRate::eVertex);
  std::vector<vk::VertexInputAttributeDescription> attrDescs;
  attrDescs.emplace_back(0, 0, vk::Format::eR32G32B32A32Sfloat,
                         static_cast<uint32_t>(offsetof(Particle, pos)));
  attrDescs.emplace_back(1, 0, vk::Format::eR32G32B32A32Sfloat,
                         static_cast<uint32_t>(offsetof(Particle, vel)));
  attrDescs.emplace_back(2, 0, vk::Format::eR32G32B32A32Sfloat,
                         static_cast<uint32_t>(offsetof(Particle, predict)));
  attrDescs.emplace_back(3, 0, vk::Format::eR32G32B32A32Sfloat,
                         static_cast<uint32_t>(offsetof(Particle, color)));
  vk::PipelineVertexInputStateCreateInfo vertexInputSCI(
      vk::PipelineVertexInputStateCreateFlags(), bindingDesc, attrDescs);

  vk::PipelineInputAssemblyStateCreateInfo inputAssemblySCI(
      vk::PipelineInputAssemblyStateCreateFlags(),
      vk::PrimitiveTopology::eLineList);
  vk::PipelineViewportStateCreateInfo viewportSCI(
      vk::PipelineViewportStateCreateFlags(), 1, nullptr, 1, nullptr);
  vk::PipelineRasterizationStateCreateInfo rasterizationSCI(
      vk::PipelineRasterizationStateCreateFlags(), false, false,
      vk::PolygonMode::eFill, vk::CullModeFlagBits::eNone,
      vk::FrontFace::eCounterClockwise, false, 0.0f, 0.0f, 0.0f, 1.0f);
  vk::PipelineMultisampleStateCreateInfo multisampleSCI(
      vk::PipelineMultisampleStateCreateFlags(), vk::SampleCountFlagBits::e1);
  vk::StencilOpState stencilOpState(vk::StencilOp::eKeep, vk::StencilOp::eKeep,
                                    vk::StencilOp::eKeep,
                                    vk::CompareOp::eAlways);
  vk::PipelineDepthStencilStateCreateInfo depthStencilSCI(
      vk::PipelineDepthStencilStateCreateFlags(), true, true,
      vk::CompareOp::eLessOrEqual, false, false, stencilOpState,
      stencilOpState);
  vk::PipelineColorBlendAttachmentState colorBlendAttachmentState(
      false, vk::BlendFactor::eZero, vk::BlendFactor::eZero, vk::BlendOp::eAdd,
      vk::BlendFactor::eZero, vk::BlendFactor::eZero, vk::BlendOp::eAdd,
      vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
          vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA);
  vk::PipelineColorBlendStateCreateInfo colorBlendSCI(
      vk::PipelineColorBlendStateCreateFlags(), false, vk::LogicOp::eNoOp,
      colorBlendAttachmentState, {{1.0f, 1.0f, 1.0f, 1.0f}});
  // eLineWidth so the chain/spoid line thickness is adjustable at draw time.
  std::array<vk::DynamicState, 3> dynamicStates = {
      vk::DynamicState::eViewport, vk::DynamicState::eScissor,
      vk::DynamicState::eLineWidth};
  vk::PipelineDynamicStateCreateInfo dynamicSCI(
      vk::PipelineDynamicStateCreateFlags(), dynamicStates);

  auto vCode =
      vgeu::readFile(getShadersPath() + "/paint_splatter/chain_line.vert.spv");
  auto fCode =
      vgeu::readFile(getShadersPath() + "/paint_splatter/chain_line.frag.spv");
  vk::raii::ShaderModule vModule = vgeu::createShaderModule(device, vCode);
  vk::raii::ShaderModule fModule = vgeu::createShaderModule(device, fCode);
  std::array<vk::PipelineShaderStageCreateInfo, 2> stageCIs{
      vk::PipelineShaderStageCreateInfo(vk::PipelineShaderStageCreateFlags(),
                                        vk::ShaderStageFlagBits::eVertex,
                                        *vModule, "main", nullptr),
      vk::PipelineShaderStageCreateInfo(vk::PipelineShaderStageCreateFlags(),
                                        vk::ShaderStageFlagBits::eFragment,
                                        *fModule, "main", nullptr),
  };
  vk::GraphicsPipelineCreateInfo lineCI(
      vk::PipelineCreateFlags(), stageCIs, &vertexInputSCI, &inputAssemblySCI,
      nullptr, &viewportSCI, &rasterizationSCI, &multisampleSCI,
      &depthStencilSCI, &colorBlendSCI, &dynamicSCI, *pipelineLayout,
      *renderPass);
  linePipeline = vk::raii::Pipeline(device, pipelineCache, lineCI);
}

// ---------------------------------------------------------------------------
// Compute setup: mirrors particle.cpp prepareGraphics / prepareCompute
// ---------------------------------------------------------------------------
// Per-frame neighbor-grid buffers (device-local). Rebuilt every substep.
void VgeExample::createGridBuffers() {
  auto makeBuf = [&](uint32_t count, bool transferDst) {
    vk::BufferUsageFlags usage = vk::BufferUsageFlagBits::eStorageBuffer;
    if (transferDst) usage |= vk::BufferUsageFlagBits::eTransferDst;
    return std::make_unique<vgeu::VgeuBuffer>(
        globalAllocator->getAllocator(), sizeof(uint32_t), count, usage,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0);
  };
  cellCountBuffers.reserve(MAX_CONCURRENT_FRAMES);
  cellStartBuffers.reserve(MAX_CONCURRENT_FRAMES);
  sortedIdBuffers.reserve(MAX_CONCURRENT_FRAMES);
  deltaPBuffers.reserve(MAX_CONCURRENT_FRAMES);
  // Phase 2: size the per-cell buffers to kMaxCells (capacity at the largest
  // worldScale) so changing the scale on Restart only updates gridDim/numCells,
  // never reallocates these buffers or rewrites their descriptors.
  const uint32_t cellCap = kMaxCells;
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    cellCountBuffers.push_back(makeBuf(cellCap, true));  // zeroed once, below
    cellStartBuffers.push_back(makeBuf(cellCap + 1u, false));
    sortedIdBuffers.push_back(makeBuf(kMaxParticles, false));
    sortedXBuffers.push_back(std::make_unique<vgeu::VgeuBuffer>(
        globalAllocator->getAllocator(), sizeof(glm::vec4), kMaxParticles,
        vk::BufferUsageFlagBits::eStorageBuffer,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0));
    // deltaP: one vec4 per particle
    deltaPBuffers.push_back(std::make_unique<vgeu::VgeuBuffer>(
        globalAllocator->getAllocator(), sizeof(glm::vec4), kMaxParticles,
        vk::BufferUsageFlagBits::eStorageBuffer |
            vk::BufferUsageFlagBits::eTransferDst,  // clears the block sums
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0));
  }
  vgeu::oneTimeSubmit(
      device, commandPool, queue, [&](const vk::raii::CommandBuffer& cmd) {
        for (const auto& counts : cellCountBuffers)
          cmd.fillBuffer(counts->getBuffer(), 0, counts->getBufferSize(), 0u);
      });
}

// M6-C-2: per-slot GPU live-count buffers (uint[1]) + host-visible readback
// copies. The device-local counter is reset to 0 each frame (binding 9) and
// atomic-incremented by pbf_predict (compaction) and emit; binding 10 reads the
// prev slot's counter. Initialized to 0 so the very first prev-slot read is
// valid (not garbage).
void VgeExample::createLiveCountBuffers() {
  liveCountBuffers.clear();
  liveCountReadbackBuffers.clear();
  liveCountBuffers.reserve(MAX_CONCURRENT_FRAMES);
  liveCountReadbackBuffers.reserve(MAX_CONCURRENT_FRAMES);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    liveCountBuffers.push_back(std::make_unique<vgeu::VgeuBuffer>(
        globalAllocator->getAllocator(), sizeof(uint32_t), 1,
        vk::BufferUsageFlagBits::eStorageBuffer |
            vk::BufferUsageFlagBits::eTransferDst |  // fillBuffer(0)
            vk::BufferUsageFlagBits::eTransferSrc,   // copy -> readback
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0));
    liveCountReadbackBuffers.push_back(std::make_unique<vgeu::VgeuBuffer>(
        globalAllocator->getAllocator(), sizeof(uint32_t), 2,
        vk::BufferUsageFlagBits::eTransferDst, VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT));
  }
  liveReadbackValid.assign(MAX_CONCURRENT_FRAMES, 0);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    vgeu::oneTimeSubmit(
        device, commandPool, queue, [&](const vk::raii::CommandBuffer& cmd) {
          cmd.fillBuffer(liveCountBuffers[i]->getBuffer(), 0,
                         liveCountBuffers[i]->getBufferSize(), 0u);
        });
  }
}

// Kernel normalization constants (3D), precomputed on host (avoid per-thread
// pow). poly6: 315/(64 pi h^9); spiky gradient magnitude: 45/(pi h^6).
static float kPoly6Const(float h) {
  return 315.f / (64.f * glm::pi<float>() * std::pow(h, 9.f));
}
static float kSpikyConst(float h) {
  return 45.f / (glm::pi<float>() * std::pow(h, 6.f));
}

// Phase 2 world scale: recompute the canvas + simulation domain + neighbor grid
// from base extents * worldScale. The smoothing radius h (and thus the particle
// size) is NOT scaled, so a bigger world simply holds more, smaller-looking
// particles and the M8 fluid tuning (h / rho0 / spacing) is preserved. Pure
// CPU: sets kCanvasWorld/kDomainHalf/kDomainHeight, gridDim/numCells (current
// scale), and kMaxCells (capacity at kMaxWorldScale, used to pre-size grid
// buffers so no realloc/descriptor rewrite is needed when the scale changes on
// Restart).
void VgeExample::computeScaledDims() {
  // Base (unscaled) extents -- the original compile-time literals.
  constexpr float kBaseCanvasWorld = 4.0f;
  constexpr float kBaseDomainHalf = 2.0f;  // == kBaseCanvasWorld * 0.5
  constexpr float kBaseDomainHeight = 3.0f;
  const float s = glm::clamp(worldScale, 0.01f, kMaxWorldScale);
  worldScale = s;
  appliedWorldScale = s;
  kCanvasWorld = kBaseCanvasWorld * s;
  kDomainHalf = kBaseDomainHalf * s;
  kDomainHeight = kBaseDomainHeight * s;
  kSmoothingRadius = kSupportRatio * kParticleSpacing;
  // Cells must be at least h wide. Their number grows with (domain / h)^3, so
  // for a large domain they get wider instead: more candidates per particle,
  // but memory and scan time stay bounded.
  const glm::vec3 extent(2.f * kDomainHalf, kDomainHeight, 2.f * kDomainHalf);
  const float cell = std::max(
      kSmoothingRadius, std::cbrt(extent.x * extent.y * extent.z / kMaxCells));
  gridDim = glm::max(glm::ivec3(glm::floor(extent / cell)), glm::ivec3(1));
  numCells = static_cast<uint32_t>(gridDim.x) * gridDim.y * gridDim.z;
  // Finer cells in x fit the neighbour ranges tighter around the kernel (fewer
  // particles read in vain) but cost scan time, so only while the grid is
  // small.
  for (int i = 0; i < 2 && numCells * 2u <= kMaxRefinedCells; i++) {
    gridDim.x *= 2;
    numCells *= 2u;
  }
}

void VgeExample::prepareCompute() {
  computeFirstUse.assign(MAX_CONCURRENT_FRAMES, 1);

  // GPU timers: one query range per frame slot and queue.
  gpuTimers = vk::raii::QueryPool(
      device, vk::QueryPoolCreateInfo({}, vk::QueryType::eTimestamp,
                                      MAX_CONCURRENT_FRAMES * kGpuStamps));
  gpuStampsValid.assign(MAX_CONCURRENT_FRAMES, 0);
  gpuTimedSubsteps.assign(MAX_CONCURRENT_FRAMES, 0);

  // --- Grid dimensions from the fluid domain + smoothing radius ---
  // M5: the domain spans the full canvas in x,z (droplets land anywhere).
  computeScaledDims();             // sets kDomainHalf/Height/kCanvasWorld +
                                   // gridDim/numCells
  const float half = kDomainHalf;  // domain half-extent in x,z
  const float h = kSmoothingRadius;
  std::cout << "[paint_splatter] gridDim=(" << gridDim.x << "," << gridDim.y
            << "," << gridDim.z << ")  numCells=" << numCells << std::endl;

  // --- Rest density from the seed lattice (mass = 1, so rho0 = sum poly6) ---
  {
    const float s = kParticleSpacing;
    const float kp = kPoly6Const(h);
    float restRho = 0.f;
    int reach = static_cast<int>(std::ceil(h / s)) + 1;
    for (int dx = -reach; dx <= reach; dx++)
      for (int dy = -reach; dy <= reach; dy++)
        for (int dz = -reach; dz <= reach; dz++) {
          float r2 = (dx * dx + dy * dy + dz * dz) * s * s;
          if (r2 < h * h) {
            float t = h * h - r2;
            restRho += kp * t * t * t;
          }
        }
    rho0 = restRho;
    std::cout << "[paint_splatter] rho0 (rest density) = " << rho0 << std::endl;
  }

  createGridBuffers();
  createLiveCountBuffers();

  // --- Initialize the compute UBO (per-frame copies filled below) ---
  compute.ubo = ComputeUbo{};
  compute.ubo.dt = kFixedDt;
  compute.ubo.particleCount = numParticles;
  compute.ubo.gravity = gravity;
  compute.ubo.h = h;
  compute.ubo.canvasMin = glm::vec4(-half, -kDomainHeight, -half, 0.f);
  compute.ubo.canvasMax = glm::vec4(half, 0.f, half, 0.f);
  compute.ubo.gridDim = glm::ivec4(gridDim, static_cast<int>(numCells));
  compute.ubo.rho0 = rho0;
  compute.ubo.epsCFM = epsCFM;
  compute.ubo.cohesionFloor = cohesionFloor;  // M8 bounded cohesion
  compute.ubo.dpClampFactor = dpClampFactor;  // M8 dp clamp
  compute.ubo.scorrK = scorrK;
  compute.ubo.scorrDq = scorrDqRatio * h;
  compute.ubo.scorrN = scorrN;
  compute.ubo.xsphC = xsphC;
  compute.ubo.kPoly6 = kPoly6Const(h);
  compute.ubo.kSpiky = kSpikyConst(h);
  {
    float dq2 = compute.ubo.scorrDq * compute.ubo.scorrDq;
    float t = h * h - dq2;
    float wq = compute.ubo.kPoly6 * t * t * t;
    compute.ubo.scorrDenom = (wq > 0.f) ? 1.f / wq : 0.f;
  }

  compute.uniformBuffers.reserve(MAX_CONCURRENT_FRAMES);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    compute.uniformBuffers.push_back(std::make_unique<vgeu::VgeuBuffer>(
        globalAllocator->getAllocator(), sizeof(ComputeUbo), 1,
        vk::BufferUsageFlagBits::eUniformBuffer, VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT |
            VMA_ALLOCATION_CREATE_HOST_ACCESS_ALLOW_TRANSFER_INSTEAD_BIT));
    std::memcpy(compute.uniformBuffers[i]->getMappedData(), &compute.ubo,
                sizeof(ComputeUbo));
  }

  // --- 2. Get compute queue (mirrors particle.cpp:161) ---
  compute.queue = vk::raii::Queue(device, compute.queueFamilyIndex, 0);

  // --- 3. Compute descriptor set layout: binding 0 = SSBO, binding 1 = UBO ---
  createComputeDescriptorSetLayout();

  // --- 4. Compute pipeline ---
  createComputePipeline();
  createEmitPipeline();

  // --- 5. Compute descriptor sets ---
  createComputeDescriptorSets();

  // --- 6. Compute command pool + buffers ---
  vk::CommandPoolCreateInfo cmdPoolCI(
      vk::CommandPoolCreateFlagBits::eResetCommandBuffer,
      compute.queueFamilyIndex);
  compute.cmdPool = vk::raii::CommandPool(device, cmdPoolCI);

  vk::CommandBufferAllocateInfo cmdBufAllocInfo(
      *compute.cmdPool, vk::CommandBufferLevel::ePrimary,
      MAX_CONCURRENT_FRAMES);
  compute.cmdBuffers = vk::raii::CommandBuffers(device, cmdBufAllocInfo);

  // --- 7. Create semaphores ---
  // Compute semaphores: signalled by compute, waited by graphics
  compute.semaphores.reserve(MAX_CONCURRENT_FRAMES);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    compute.semaphores.emplace_back(device, vk::SemaphoreCreateInfo());
  }

  // Graphics semaphores: signalled by graphics, waited by compute
  // Mirrors particle.cpp prepareGraphics() lines 106-120
  {
    std::vector<vk::Semaphore> semaphoresToSignal;
    semaphoresToSignal.reserve(MAX_CONCURRENT_FRAMES);
    graphics.semaphores.reserve(MAX_CONCURRENT_FRAMES);
    for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
      vk::raii::Semaphore& semaphore =
          graphics.semaphores.emplace_back(device, vk::SemaphoreCreateInfo());
      semaphoresToSignal.push_back(*semaphore);
    }
    // Initial signal so frame-0 compute submit does NOT deadlock waiting for
    // graphics (which has never run yet). Mirrors particle.cpp:117-119.
    vk::SubmitInfo submitInfo({}, {}, {}, semaphoresToSignal);
    queue.submit(submitInfo);
    queue.waitIdle();
  }
}

void VgeExample::createComputeDescriptorSetLayout() {
  std::vector<vk::DescriptorSetLayoutBinding> layoutBindings;
  // 0 particle SSBO (cur), 1 ComputeUbo, 2 cellCount, 3 cellStart,
  // 4 canvas tiles, 5 sortedIds, 6 deltaP, 7 particlesPrev (read-only, prev
  // buffer of the ping-pong chain; used by pbf_predict). All visible to every
  // PBF compute stage.
  layoutBindings.emplace_back(0, vk::DescriptorType::eStorageBuffer, 1,
                              vk::ShaderStageFlagBits::eCompute);
  layoutBindings.emplace_back(1, vk::DescriptorType::eUniformBuffer, 1,
                              vk::ShaderStageFlagBits::eCompute);
  for (uint32_t b = 2; b <= 6; b++) {
    layoutBindings.emplace_back(b, vk::DescriptorType::eStorageBuffer, 1,
                                vk::ShaderStageFlagBits::eCompute);
  }
  layoutBindings.emplace_back(7, vk::DescriptorType::eStorageBuffer, 1,
                              vk::ShaderStageFlagBits::eCompute);
  // 8 = canvas accumulation image (storage), written by deposit.comp (M6).
  // Bound in every compute set; only the deposit pass reads it.
  layoutBindings.emplace_back(8, vk::DescriptorType::eStorageImage, 1,
                              vk::ShaderStageFlagBits::eCompute);
  // 9 = liveCount (cur, M6-C-2 compaction atomic counter), 10 = prevLiveCount
  // (prev slot's counter, read-only, for pbf_predict's exact compaction range).
  layoutBindings.emplace_back(9, vk::DescriptorType::eStorageBuffer, 1,
                              vk::ShaderStageFlagBits::eCompute);
  layoutBindings.emplace_back(10, vk::DescriptorType::eStorageBuffer, 1,
                              vk::ShaderStageFlagBits::eCompute);
  // 11/12/13/14 = K/S accumulators (R32_UINT storage): 11-13 = per-RGB-channel
  // K/S*weight sums, 14 = weight sum. deposit.comp imageAtomicAdds into them;
  // resolve.comp reads them.
  for (uint32_t b = 11; b <= 14; b++) {
    layoutBindings.emplace_back(b, vk::DescriptorType::eStorageImage, 1,
                                vk::ShaderStageFlagBits::eCompute);
  }
  // 15 = dry layer (RGBA8 storage): settled paint, read+written by
  // resolve.comp.
  layoutBindings.emplace_back(15, vk::DescriptorType::eStorageImage, 1,
                              vk::ShaderStageFlagBits::eCompute);

  // 16 = predicted positions in cell order (the solver's working array).
  layoutBindings.emplace_back(16, vk::DescriptorType::eStorageBuffer, 1,
                              vk::ShaderStageFlagBits::eCompute);

  vk::DescriptorSetLayoutCreateInfo layoutCI({}, layoutBindings);
  compute.descriptorSetLayout = vk::raii::DescriptorSetLayout(device, layoutCI);

  vk::PipelineLayoutCreateInfo pipelineLayoutCI({},
                                                *compute.descriptorSetLayout);
  compute.pipelineLayout = vk::raii::PipelineLayout(device, pipelineLayoutCI);
}

void VgeExample::createComputePipeline() {
  auto makePipeline = [&](const std::string& name,
                          const vk::SpecializationInfo* spec = nullptr) {
    auto code = vgeu::readFile(getShadersPath() + "/paint_splatter/" + name +
                               ".comp.spv");
    vk::raii::ShaderModule module = vgeu::createShaderModule(device, code);
    vk::PipelineShaderStageCreateInfo stageCI(
        vk::PipelineShaderStageCreateFlags(), vk::ShaderStageFlagBits::eCompute,
        *module, "main", spec);
    vk::ComputePipelineCreateInfo pipelineCI(vk::PipelineCreateFlags(), stageCI,
                                             *compute.pipelineLayout);
    return vk::raii::Pipeline(device, pipelineCache, pipelineCI);
  };
  compute.pipeline = makePipeline("pbf_predict");
  compute.integrate = makePipeline("integrate");  // M8: per-substep integration
  compute.gridCount = makePipeline("grid_count");
  for (uint32_t pass = 0; pass < 2; pass++) {
    vk::SpecializationMapEntry entry(0, 0, sizeof(uint32_t));
    vk::SpecializationInfo spec(1, &entry, sizeof(uint32_t), &pass);
    compute.gridScan.push_back(makePipeline("grid_scan", &spec));
  }
  compute.gridScatter = makePipeline("grid_scatter");
  compute.gridOrder = makePipeline("grid_order");
  compute.lambda = makePipeline("pbf_lambda");
  compute.delta = makePipeline("pbf_delta");
  compute.apply = makePipeline("pbf_apply");
  compute.surface = makePipeline("surface");
  compute.velocity = makePipeline("pbf_velocity");
  compute.finalize = makePipeline("pbf_finalize");
  // Deposit shares the PBF pipeline layout (binding 8 = canvas image). Built
  // here but dispatched on the GRAPHICS queue (see buildCommandBuffers).
  compute.deposit = makePipeline("deposit");
  compute.resolve = makePipeline("resolve");
  {
    const uint32_t pass = 1;
    vk::SpecializationMapEntry entry(0, 0, sizeof(uint32_t));
    vk::SpecializationInfo spec(1, &entry, sizeof(uint32_t), &pass);
    compute.decay = makePipeline("resolve", &spec);
  }
}

// Emit pipeline (M5): its own layout = the compute descriptor-set layout (so it
// can write the particle SSBO at binding 0) plus an EmitPush push-constant
// range carrying the per-burst parameters.
void VgeExample::createEmitPipeline() {
  vk::PushConstantRange pushRange(vk::ShaderStageFlagBits::eCompute, 0,
                                  sizeof(EmitPush));
  vk::PipelineLayoutCreateInfo layoutCI({}, *compute.descriptorSetLayout,
                                        pushRange);
  compute.emitPipelineLayout = vk::raii::PipelineLayout(device, layoutCI);

  auto code =
      vgeu::readFile(getShadersPath() + "/paint_splatter/emit.comp.spv");
  vk::raii::ShaderModule module = vgeu::createShaderModule(device, code);
  vk::PipelineShaderStageCreateInfo stageCI(
      vk::PipelineShaderStageCreateFlags(), vk::ShaderStageFlagBits::eCompute,
      *module, "main", nullptr);
  vk::ComputePipelineCreateInfo pipelineCI(vk::PipelineCreateFlags(), stageCI,
                                           *compute.emitPipelineLayout);
  compute.emit = vk::raii::Pipeline(device, pipelineCache, pipelineCI);
}

// Reserve a contiguous slot range from the single global live count and enqueue
// one burst. With the ping-pong chain there is ONE evolving sim, so the burst
// is queued once (not per buffer) and drained into the current buffer; the
// predict pass then carries it forward. Append-only (no compaction until M6).
void VgeExample::enqueueDrop(const glm::vec3& origin, float holeRadius,
                             const glm::vec3& color, const glm::vec3& velocity,
                             float concentration, int amount,
                             const glm::vec3& segPrev, bool stream) {
  if (amount <= 0) return;
  uint32_t count = static_cast<uint32_t>(amount);
  // M6-C-2: slots are now assigned by a GPU atomic (no host baseIndex). Clamp
  // the burst against a conservative estimate of slots already in use this
  // frame (prevParticleCount is an upper bound on the surviving particles +
  // emittedThisFrame) so we never overflow the pool; the emit shader also drops
  // any overflow (idx >= kMax) as a hard backstop.
  uint32_t usedEst =
      std::min(kMaxParticles, prevParticleCount + emittedThisFrame);
  if (usedEst >= kMaxParticles) {
    poolFull = true;
    return;
  }
  uint32_t avail = kMaxParticles - usedEst;
  if (count > avail) {
    count = avail;
    poolFull = true;
  }

  const float spacing = kParticleSpacing;
  // A burst ball must at least hold `amount` particles at rest density, or it
  // explodes the moment the solver sees it. (A stream is flux-limited instead.)
  const float restRadius = spacing * std::cbrt(3.f * static_cast<float>(count) /
                                               (4.f * glm::pi<float>()));
  const float ballRadius =
      stream ? holeRadius : std::max(holeRadius, restRadius);

  EmitPush push{};
  push.originRadius = glm::vec4(origin, ballRadius);
  push.velConc = glm::vec4(velocity, concentration);
  push.color = glm::vec4(color, 0.f);
  push.mode = 1u;  // ball or stream; 2 = film
  push.count = count;
  push.seed = emitSeedCounter++;
  push.stream = stream ? 1u : 0u;
  // Ball sweep start: it sweeps
  // the spawn along [segPrev -> origin] (a moving stream). A static burst
  // passes segPrev == origin so the sweep collapses to a point.
  push.segPrev = segPrev;
  push.firstId = static_cast<uint32_t>(cumEmitted);

  emittedThisFrame += count;
  cumEmitted += count;
  pendingEmits.push_back({emitSubstep, push});
}

// The wet film a scene can start with: layers at rest spacing over the canvas.
void VgeExample::enqueueFilm() {
  const auto layers =
      static_cast<uint32_t>(std::lround(filmDepth / kParticleSpacing));
  const auto side = static_cast<uint32_t>(kCanvasWorld / kParticleSpacing);
  const uint32_t count = std::min(layers * side * side, kMaxParticles / 2u);
  if (count == 0) return;
  EmitPush push{};
  push.originRadius = glm::vec4(0.f, 0.f, 0.f, kParticleSpacing);
  push.velConc = glm::vec4(side, side, 0.f, 1.f);
  push.color = glm::vec4(filmColor, 0.f);
  push.mode = 2u;
  push.count = count;
  push.seed = emitSeedCounter++;
  push.firstId = static_cast<uint32_t>(cumEmitted);
  emittedThisFrame += count;
  cumEmitted += count;
  pendingEmits.push_back({0, push});
}

// Drain the pending bursts into the CURRENT buffer: one emit dispatch per
// burst. Since M6-C-2 each spawned particle reserves its slot via an atomicAdd
// on liveCount (binding 9), so emit must run AFTER pbf_predict has compacted
// the survivors -- the new particles then append right after them. Drained once
// per frame; the ping-pong chain carries them forward next frame.
void VgeExample::recordEmit(const vk::raii::CommandBuffer& cmd, uint32_t frame,
                            int substep) {
  if (std::none_of(pendingEmits.begin(), pendingEmits.end(),
                   [&](const auto& e) { return e.first == substep; }))
    return;
  // Bind the particle SSBO via the emit layout (its push-constant range makes
  // it a distinct, incompatible layout from the PBF passes' layout).
  cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute,
                         *compute.emitPipelineLayout, 0,
                         *compute.descriptorSets[frame], nullptr);
  cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *compute.emit);
  for (const auto& [emitAt, push] : pendingEmits) {
    if (emitAt != substep) continue;
    cmd.pushConstants<EmitPush>(*compute.emitPipelineLayout,
                                vk::ShaderStageFlagBits::eCompute, 0, push);
    cmd.dispatch((push.count + 255u) / 256u, 1, 1);
  }
  // emit (shader write) -> grid/solve (shader read/write) barrier.
  vk::MemoryBarrier mb(
      vk::AccessFlagBits::eShaderWrite,
      vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);
  cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                      vk::PipelineStageFlagBits::eComputeShader,
                      vk::DependencyFlags{}, mb, nullptr, nullptr);
}

// Decide how many constant-size substeps this frame simulates (see
// TimestepMode).
void VgeExample::resolveFrameSteps() {
  if (!simAdvance) {
    simTimeDebt = 0.f;
    return;
  }
  if (timestepMode == TimestepMode::Fixed ||
      simPaused) {  // simPaused here = a manual Step
    frameSubsteps = std::max(
        1, static_cast<int>(std::lround(
               static_cast<float>(substeps) *
               (timestepMode == TimestepMode::Fixed ? timeScale : 1.f))));
    return;
  }
  // Cap the catch-up at 1/30 s: below 30 fps the sim slows down instead of
  // spiralling (more substeps -> slower frame -> even more substeps).
  constexpr float kMaxFrameSim = 1.f / 30.f;
  const float maxFrameSim = kMaxFrameSim * std::max(1.f, timeScale);
  simTimeDebt = std::min(simTimeDebt + frameTimer * timeScale, maxFrameSim);
  // Always at least one substep: a frame that simulates nothing would show the
  // other ping-pong buffer, which is one frame older. The debt goes negative
  // and is paid back by later frames (only above 1/substepDt fps does it run
  // fast).
  frameSubsteps =
      std::max(1, static_cast<int>(std::floor(simTimeDebt / substepDt())));
  simTimeDebt =
      std::max(simTimeDebt - substepDt() * static_cast<float>(frameSubsteps),
               -kMaxFrameSim);
}

void VgeExample::stampGpu(const vk::raii::CommandBuffer& cmd, GpuStamp stamp) {
  const uint32_t q = currentFrameIndex * kGpuStamps + stamp;
  cmd.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, *gpuTimers, q);
}

// Read the timestamps of this slot's previous (finished) submission.
void VgeExample::readGpuTimers() {
  if (!gpuStampsValid[currentFrameIndex]) return;
  gpuStampsValid[currentFrameIndex] = 0;
  auto [result, t] = gpuTimers.getResults<uint64_t>(
      currentFrameIndex * kGpuStamps, kGpuStamps, kGpuStamps * sizeof(uint64_t),
      sizeof(uint64_t), vk::QueryResultFlagBits::e64);
  if (result != vk::Result::eSuccess) return;
  const double toMs =
      physicalDevice.getProperties().limits.timestampPeriod * 1e-6;
  // C++17 lambdas cannot capture a structured binding directly.
  auto ms = [&, &t = t](GpuStamp a, GpuStamp b) {
    return static_cast<float>(static_cast<double>(t[b] - t[a]) * toMs);
  };
  gpuMs.grid = ms(kStampSubstep, kStampGrid);
  gpuMs.solve = ms(kStampGrid, kStampSolve);
  gpuMs.finalize = ms(kStampSolve, kStampFinalize);
  gpuMs.sim = ms(kStampSimBegin, kStampSimEnd);
  gpuMs.surface = ms(kStampSimEnd, kStampSurface);
  gpuMs.deposit = ms(kStampDrawBegin, kStampDeposit);
  gpuMs.canvas = ms(kStampDrawBegin, kStampCanvas);
  gpuMs.splats = ms(kStampCanvas, kStampSplats);
  gpuMs.blur = ms(kStampSplats, kStampBlur);
  gpuMs.composite = ms(kStampBlur, kStampDrawEnd);
  gpuMs.substeps = gpuTimedSubsteps[currentFrameIndex];
}

// Liquid volume over tub volume (rounded corners as in pbf_delta.comp).
float VgeExample::tubFill() const {
  const float side = 2.f * kDomainHalf;
  const float rc = tubCornerRadius();
  const float area = side * side - (4.f - glm::pi<float>()) * rc * rc;
  const float height = glm::min(confineWallHeight, kDomainHeight * 0.95f);
  return static_cast<float>(liveCountDisplay) * kParticleSpacing *
         kParticleSpacing * kParticleSpacing / std::max(area * height, 1e-6f);
}

// Emit one substep of the continuous stream: streamRate*dt particles from every
// emitting spoid, swept along its motion this substep ([prevPos -> pos]) so a
// fast stroke stays connected. Running per substep, not per frame, makes the
// stream a function of simulation time only: a slow frame must not turn a
// curved swing into one straight segment, or spawn a whole frame of paint at
// once. A fractional accumulator carries the sub-particle remainder.
void VgeExample::emitStream(float emitDt) {
  if (!streamMode || spoids.empty()) return;
  if (confineToCanvas && stopWhenFull && tubFill() >= 1.f) return;
  bool anySelected = false;
  for (const Spoid& s : spoids) anySelected |= s.selected;
  auto isEmitter = [&](const Spoid& s) { return !anySelected || s.selected; };
  const bool dynFlow = flowFromDynamics &&
                       spoidControlMode == SpoidControlMode::Pendulum &&
                       !pendulumChains.empty();
  // Torricelli-style outflow factor at a spoid's attach node: sqrt(g_eff/g)
  // with g_eff = |g - a_centripetal|, a_centripetal = (v^2/L) toward pivot.
  auto flowFactor = [&](const Spoid& s) -> float {
    if (!dynFlow) return 1.f;
    const PendulumChain& c = pendulumChains[0];
    int ni =
        (s.nodeIndex < 0) ? static_cast<int>(c.nodes.size()) - 1 : s.nodeIndex;
    ni = std::max(1, std::min(ni, static_cast<int>(c.nodes.size()) - 1));
    const glm::vec3 toPivot = c.nodes[ni - 1].pos - c.nodes[ni].pos;
    float L = glm::length(toPivot);
    if (L < 1e-4f) return 1.f;
    float v = glm::length(c.nodes[ni].vel);
    glm::vec3 aCent = (v * v / L) * (toPivot / L);  // centripetal, toward pivot
    float gEff = glm::length(glm::vec3(0.f, gravity, 0.f) - aCent);
    float g = std::max(gravity, 1e-3f);
    return std::max(0.f, 1.f + flowGain * (std::sqrt(gEff / g) - 1.f));
  };
  for (Spoid& s : spoids) {
    if (!isEmitter(s)) continue;
    // massDrainRate==0 => the reservoir never depletes, so don't gate on it.
    if (massDrainRate > 0.f && s.paintMass <= 0.f) continue;  // empty
    // An incompressible liquid leaves the hole at (area * speed), so that is
    // the most this nozzle can pass: anything beyond is over rest density and
    // bursts apart. Speed is relative to the moving nozzle.
    glm::vec3 nozzleVel = (s.pos - s.prevPos) / emitDt;
    // A jump this fast is a teleport (restart, re-arranged spoids), not
    // motion.
    if (glm::length(nozzleVel) > 30.f) {
      nozzleVel = glm::vec3(0.f);
      s.prevPos = s.pos;
    }
    const glm::vec3 exitVel =
        glm::vec3(0.f, s.emissionVelocity, 0.f) +
        (inheritNozzleVelocity ? nozzleVel : glm::vec3(0.f));
    const float relSpeed = glm::length(exitVel - nozzleVel);
    const float flux = glm::pi<float>() * s.holeRadius * s.holeRadius *
                       relSpeed /
                       (kParticleSpacing * kParticleSpacing * kParticleSpacing);
    // A thread thinner than the particle spacing is a single-file chain. It
    // stretches as it falls and swings, so it is packed closer than the rest
    // spacing (a lone line is still far below rest density) to land unbroken.
    constexpr float kThreadPacking = 0.3f;
    const float maxRate =
        std::max(flux, relSpeed / (kThreadPacking * kParticleSpacing));
    s.emitAccum +=
        std::min(streamRate / particleVolume() * flowFactor(s), maxRate) *
        emitDt;
    int n = static_cast<int>(s.emitAccum);
    if (n > 0) {
      s.emitAccum -= static_cast<float>(n);
      enqueueDrop(s.pos, s.holeRadius, s.color, exitVel, s.concentration, n,
                  s.prevPos, true);
      s.paintMass -= massDrainRate * particleVolume() * static_cast<float>(n);
    }
  }
}

// Read keyboard input, run the spoid controller, clamp spoids to the domain,
// and turn this frame's emit triggers into droplet bursts. IJKL move spoids in
// the canvas plane, U/O change height, Space releases a drop from each selected
// spoid (WASD/arrows belong to the camera, so spoids use a separate key set).
void VgeExample::updateSpoids() {
  if (!spoidController) return;
  GLFWwindow* w = vgeuWindow->getGLFWwindow();
  InputState in;
  glm::vec3 mv(0.f);
  if (glfwGetKey(w, GLFW_KEY_L) == GLFW_PRESS) mv.x += 1.f;
  if (glfwGetKey(w, GLFW_KEY_J) == GLFW_PRESS) mv.x -= 1.f;
  if (glfwGetKey(w, GLFW_KEY_I) == GLFW_PRESS) mv.z += 1.f;
  if (glfwGetKey(w, GLFW_KEY_K) == GLFW_PRESS) mv.z -= 1.f;
  if (glfwGetKey(w, GLFW_KEY_O) == GLFW_PRESS)
    mv.y += 1.f;  // lower toward floor
  if (glfwGetKey(w, GLFW_KEY_U) == GLFW_PRESS) mv.y -= 1.f;  // raise
  in.move = mv;
  bool space = glfwGetKey(w, GLFW_KEY_SPACE) == GLFW_PRESS;
  in.emit = space && !spaceWasDown;  // edge-triggered: one burst per press
  spaceWasDown = space;

  std::vector<int> emitDrops;
  // The pendulum predict is symplectic Euler, whose bounded-energy property
  // only holds at a CONSTANT step, so run it in lock-step with the fluid
  // substeps.
  for (int s = 0; s < (simAdvance ? frameSubsteps : 0); s++) {
    emitSubstep = s;
    for (Spoid& spoid : spoids) spoid.prevPos = spoid.pos;
    spoidController->update(substepDt(), spoids, in, emitDrops);
    in.emit = false;  // edge-triggered: only the first substep sees it
    emitStream(substepDt());
  }
  emitSubstep = 0;  // bursts below start with the frame

  // Spoids may move OUTSIDE the canvas footprint (so a stroke can enter/leave
  // the painting) -- only a generous outer bound stops them being lost. y stays
  // between the floor and the ceiling.
  if (spoidControlMode == SpoidControlMode::Keyboard) {
    const float m = 0.05f;
    const float xzBound = 2.f * kDomainHalf;  // one canvas-width past each edge
    for (auto& s : spoids) {
      s.pos.x = glm::clamp(s.pos.x, -xzBound, xzBound);
      s.pos.z = glm::clamp(s.pos.z, -xzBound, xzBound);
      s.pos.y = glm::clamp(s.pos.y, -kDomainHeight + m, -0.1f);
    }
  }

  for (int idx : emitDrops) {
    const Spoid& s = spoids[idx];
    // Space / keyboard drop = a static burst (segPrev == origin).
    enqueueDrop(s.pos, s.holeRadius, s.color,
                glm::vec3(0.f, s.emissionVelocity, 0.f), s.concentration,
                burstCount(s), s.pos);
  }
}

// Arrange the spoids evenly on a circle in the X-Z plane (n-way angular split).
// A single spoid sits at the centre; >=2 spread around a circle whose radius
// fits inside the domain. Heights (pos.y) are preserved so vertical keyboard
// control still works.
void VgeExample::arrangeSpoidsCircle() {
  const int n = static_cast<int>(spoids.size());
  if (n == 0) return;
  // Re-level every spoid to the default spawn height (y) too, so
  // adding/removing a spoid resets the whole set to a clean starting layout.
  const float y = -1.25f;  // matches Spoid::pos default (M8: start height /2)
  // Phase 2: also seed each spoid's rotary-offset start angle evenly around the
  // ring so that with offsetR>0 the spoids paint an evenly-spaced rosette.
  auto seedAngle = [&](int i) {
    spoids[i].offsetAngle0 =
        glm::two_pi<float>() * static_cast<float>(i) / static_cast<float>(n);
    spoids[i].offsetPhase = spoids[i].offsetAngle0;
    spoids[i].offsetAxis = glm::vec3(1.f, 0.f, 0.f);  // reset transported frame
  };
  if (n == 1) {
    spoids[0].pos = glm::vec3(0.f, y, 0.f);
    seedAngle(0);
    return;
  }
  const float radius =
      kDomainHalf * spoidArrangeRadiusFrac;  // UI-tunable ring radius
  for (int i = 0; i < n; i++) {
    const float ang =
        glm::two_pi<float>() * static_cast<float>(i) / static_cast<float>(n);
    spoids[i].pos =
        glm::vec3(radius * std::cos(ang), y, radius * std::sin(ang));
    seedAngle(i);
  }
}

// Build pendulumChains[0] as a straight line hung from the pivot, displaced
// from the +Y (down) vertical by (initTheta, initPhi). node[0] = pivot (fixed).
void VgeExample::resetPendulum() {
  if (pendulumChains.empty()) pendulumChains.resize(1);
  PendulumChain& c = pendulumChains[0];
  if (c.blackburn) {
    // Blackburn (Lissajous): anchors A,B at the pivot height, separated along X
    // by anchorSep; junction J = node[1] at depth vDepth below the midpoint;
    // bob = node[2] lowerLen below J. A=node[0] (fixed). B=pivotB (fixed).
    const float s = 0.5f * c.anchorSep;
    const glm::vec3 mid = c.pivot;  // anchor-line midpoint
    const glm::vec3 A = mid - glm::vec3(s, 0.f, 0.f);
    const glm::vec3 B = mid + glm::vec3(s, 0.f, 0.f);
    const glm::vec3 J = mid + glm::vec3(0.f, c.vDepth, 0.f);
    const glm::vec3 P = J + glm::vec3(0.f, c.lowerLen, 0.f);
    c.numLinks = 2;
    c.pivotB = B;
    c.upperLenB = glm::length(J - B);
    c.linkLength.assign(2, 0.f);
    c.linkLength[0] = glm::length(J - A);  // A -> J
    c.linkLength[1] = c.lowerLen;          // J -> bob
    if (static_cast<int>(c.bobMass.size()) != 2) c.bobMass.assign(2, 1.0f);
    c.nodes.assign(3, PendulumNode{});
    c.nodes[0].pos = c.nodes[0].prevPos = A;
    c.nodes[0].invMass = 0.f;  // anchor A pinned
    auto setNode = [&](int i, const glm::vec3& p, float m) {
      c.nodes[i].pos = c.nodes[i].prevPos = p;
      c.nodes[i].vel = glm::vec3(0.f);
      c.nodes[i].invMass = (m > 0.f) ? 1.f / m : 0.f;
    };
    setNode(1, J, c.bobMass[0]);
    setNode(2, P, c.bobMass[1]);
    // Excite both perpendicular modes with a horizontal kick on the bob: X (the
    // fast, in-anchor-plane axis) from initSpeedRadial, Z (the slow,
    // out-of-plane axis) from initSpeedTangential. Different amplitudes/freqs
    // => Lissajous.
    c.nodes[2].vel = glm::vec3(c.initSpeedRadial, 0.f, c.initSpeedTangential);
    return;
  }
  const int n =
      std::max(1, std::min(c.numLinks, static_cast<int>(kMaxChainNodes) - 1));
  c.numLinks = n;
  // uniform link length + uniform default mass if not sized to n.
  c.linkLength.assign(n, c.totalLength / static_cast<float>(n));
  if (static_cast<int>(c.bobMass.size()) != n) c.bobMass.assign(n, 1.0f);
  // direction from vertical +Y by (theta, phi): theta from +Y, phi about Y.
  const float st = std::sin(c.initTheta), ct = std::cos(c.initTheta);
  const glm::vec3 dir(st * std::cos(c.initPhi), ct, st * std::sin(c.initPhi));
  c.nodes.assign(n + 1, PendulumNode{});
  c.nodes[0].pos = c.pivot;
  c.nodes[0].prevPos = c.pivot;
  c.nodes[0].invMass = 0.f;  // pivot pinned
  glm::vec3 p = c.pivot;
  for (int i = 1; i <= n; i++) {
    p += dir * c.linkLength[i - 1];
    c.nodes[i].pos = p;
    c.nodes[i].prevPos = p;
    c.nodes[i].vel = glm::vec3(0.f);
    float m = c.bobMass[i - 1];
    c.nodes[i].invMass = (m > 0.f) ? 1.0f / m : 0.f;  // m<=0 => pinned
  }
  // initial tip velocity, decomposed in the bob's sphere tangent plane at the
  // start pose: meridional e_theta (radial/中心방향, swings in the vertical
  // plane) + azimuthal e_phi (tangential/접선방향, circles about +Y). Both are
  // unit, perpendicular to the string, so neither fights the length constraint.
  if (n >= 1 && (c.initSpeedRadial != 0.f || c.initSpeedTangential != 0.f)) {
    const float sp = std::sin(c.initPhi), cp = std::cos(c.initPhi);
    const glm::vec3 eTheta(ct * cp, -st, ct * sp);  // d(dir)/dtheta
    const glm::vec3 ePhi(-sp, 0.f, cp);             // d(dir)/dphi (normalized)
    c.nodes[n].vel = eTheta * c.initSpeedRadial + ePhi * c.initSpeedTangential;
  }
}

glm::vec3 PendulumSpoidController::emissionPoint(const PendulumChain& c,
                                                 Spoid& s) const {
  if (c.nodes.size() < 2) return c.pivot;
  int ni =
      (s.nodeIndex < 0) ? static_cast<int>(c.nodes.size()) - 1 : s.nodeIndex;
  ni = std::max(1, std::min(ni, static_cast<int>(c.nodes.size()) - 1));
  glm::vec3 node = c.nodes[ni].pos;
  if (s.offsetR == 0.f) return node;
  // link direction at this node (node - parent).
  glm::vec3 d = node - c.nodes[ni - 1].pos;
  float dl = glm::length(d);
  if (dl < 1e-6f) return node;
  d /= dl;
  // CONTINUOUS perpendicular basis via parallel transport: reproject the stored
  // axis onto the plane perpendicular to the current string, instead of picking
  // a world axis each frame (which jumps as the string sweeps a cone -> the
  // offset circle stuttered). Small string change -> small basis change.
  glm::vec3 e1 = s.offsetAxis - d * glm::dot(d, s.offsetAxis);
  if (glm::dot(e1, e1) < 1e-8f) {
    // stored axis became parallel to the string: reseed from any perpendicular.
    glm::vec3 ref =
        (std::abs(d.x) < 0.9f) ? glm::vec3(1, 0, 0) : glm::vec3(0, 0, 1);
    e1 = glm::cross(d, ref);
  }
  e1 = glm::normalize(e1);
  s.offsetAxis = e1;  // carry the transported frame to the next call
  glm::vec3 e2 = glm::cross(d, e1);
  float ph = s.offsetPhase;  // angle0 + omega*t, advanced in update()
  return node + s.offsetR * (std::cos(ph) * e1 + std::sin(ph) * e2);
}

void PendulumSpoidController::update(float dt, std::vector<Spoid>& spoids,
                                     const InputState& in,
                                     std::vector<int>& emitDrops) {
  (void)in;
  (void)emitDrops;  // pendulum mode uses stream emission (render loop)
  for (PendulumChain& c : chains) stepChain(c, dt);  // no-op until later
  if (chains.empty()) return;
  for (Spoid& s : spoids) {
    s.offsetPhase += s.offsetOmega * dt;
    s.pos = emissionPoint(chains[0], s);
  }
}

void PendulumSpoidController::stepChain(PendulumChain& c, float dt) {
  if (c.nodes.size() < 2 || dt <= 0.f) return;
  const int sub = std::max(1, c.substeps);
  const float sdt = dt / static_cast<float>(sub);
  const float g = gravity;      // +Y (down on screen)
  const float maxSpeed = 50.f;  // coarse CFL safety net (world u/s)
  for (int s = 0; s < sub; s++) {
    // 1. predict (skip the fixed pivot, node 0)
    for (size_t i = 1; i < c.nodes.size(); i++) {
      PendulumNode& nd = c.nodes[i];
      if (nd.invMass == 0.f) continue;  // pinned
      nd.vel.y += g * sdt;
      nd.prevPos = nd.pos;
      nd.pos += nd.vel * sdt;
    }
    // 2. distance constraints (Gauss-Seidel)
    for (int it = 0; it < std::max(1, c.iters); it++) {
      for (size_t i = 1; i < c.nodes.size(); i++) {
        PendulumNode& a = c.nodes[i - 1];
        PendulumNode& b = c.nodes[i];
        float w = a.invMass + b.invMass;
        if (w == 0.f) continue;  // both pinned
        glm::vec3 d = b.pos - a.pos;
        float len = glm::length(d);
        if (len < 1e-6f) continue;
        float L = c.linkLength[i - 1];
        glm::vec3 corr = (len - L) / (w * len) * d;
        a.pos += a.invMass * corr;
        b.pos -= b.invMass * corr;
      }
      // Blackburn: extra constraint anchoring the junction (node[1]) to the
      // SECOND fixed anchor B. Together with the node[0]->node[1] (anchor A)
      // constraint this triangulates J in the A-B plane -> anisotropic swing.
      if (c.blackburn && c.nodes.size() >= 2 && c.nodes[1].invMass > 0.f) {
        PendulumNode& J = c.nodes[1];
        glm::vec3 d = J.pos - c.pivotB;
        float len = glm::length(d);
        if (len > 1e-6f) {
          J.pos -= (len - c.upperLenB) / len * d;  // B fixed: full corr on J
        }
      }
    }
    // 3. velocity update + 4. damping
    const float airK = std::max(0.f, 1.f - c.airDamping * sdt);
    for (size_t i = 1; i < c.nodes.size(); i++) {
      PendulumNode& nd = c.nodes[i];
      if (nd.invMass == 0.f) {
        nd.vel = glm::vec3(0.f);
        continue;
      }
      nd.vel = (nd.pos - nd.prevPos) / sdt;
      nd.vel *= airK;  // air resistance (global)
    }
    // joint/string friction: damp the relative velocity component ALONG each
    // link (energy lost at the string end).
    for (size_t i = 1; i < c.nodes.size(); i++) {
      PendulumNode& a = c.nodes[i - 1];
      PendulumNode& b = c.nodes[i];
      glm::vec3 d = b.pos - a.pos;
      float len = glm::length(d);
      if (len < 1e-6f) continue;
      glm::vec3 axis = d / len;
      glm::vec3 rel = b.vel - a.vel;
      float along = glm::dot(rel, axis);
      glm::vec3 damp = axis * (along * c.jointDamping);
      if (b.invMass > 0.f) b.vel -= damp;
      if (a.invMass > 0.f) a.vel += damp;
    }
    // stability: CFL speed cap + soft-clamp y above the floor (pivot exempt).
    for (size_t i = 1; i < c.nodes.size(); i++) {
      PendulumNode& nd = c.nodes[i];
      float sp = glm::length(nd.vel);
      if (sp > maxSpeed) nd.vel *= maxSpeed / sp;
      // floor y=0, ceiling y=-ceilingHeight (= kDomainHeight, scaled). keep
      // bobs above the floor; the bound tracks the world scale.
      nd.pos.y = glm::clamp(nd.pos.y, -ceilingHeight + 0.05f, -0.1f);
    }
  }
}

void VgeExample::setSpoidControlMode(SpoidControlMode mode) {
  spoidControlMode = mode;
  if (mode == SpoidControlMode::Pendulum) {
    resetPendulum();
    for (Spoid& s : spoids) s.offsetPhase = s.offsetAngle0;
    spoidController = std::make_unique<PendulumSpoidController>(
        pendulumChains, gravity, kDomainHeight);
  } else {
    spoidController = std::make_unique<KeyboardSpoidController>();
  }
}

// Live camera eye + orientation quaternion (from the inverse-view 3x3, which is
// a proper rotation for both setViewYXZ and lookAt-derived views).
void VgeExample::currentCameraEyeQuat(glm::vec3& eye, glm::quat& quat) const {
  eye = camera.getPosition();
  quat = glm::quat_cast(glm::mat3(camera.getInverseView()));
}

// Orientation quaternion for a look-at pose, matching setViewTarget's basis
// (which builds lookAtLH(eye, target, -up)).
glm::quat VgeExample::lookQuat(const glm::vec3& eye, const glm::vec3& target,
                               const glm::vec3& up) const {
  const glm::mat4 view = glm::lookAtLH(eye, target, -up);
  return glm::quat_cast(glm::mat3(glm::inverse(view)));
}

void VgeExample::startTopViewAnim() {
  // "from" = the pose currently ON SCREEN (eye + orientation), so both
  // directions ease from it. While locked the camera object holds the free-fly
  // pose at UI time (the controller set it last frame), so the held top pose
  // (cameraAnim.to*) must be used there, not the live camera.
  glm::vec3 nowEye;
  glm::quat nowQuat;
  if (cameraAnim.active) {
    float u = glm::clamp(cameraAnim.t / cameraAnim.duration, 0.f, 1.f);
    float e = u * u * (3.f - 2.f * u);
    nowEye = glm::mix(cameraAnim.fromEye, cameraAnim.toEye, e);
    nowQuat = glm::slerp(cameraAnim.fromQuat, cameraAnim.toQuat, e);
  } else if (cameraAnim.locked) {
    nowEye = cameraAnim.toEye;  // the held top pose
    nowQuat = cameraAnim.toQuat;
  } else {
    currentCameraEyeQuat(nowEye, nowQuat);
  }
  const bool atOrToTop =
      cameraAnim.locked || (cameraAnim.active && cameraAnim.toTop);
  cameraAnim.fromEye = nowEye;
  cameraAnim.fromQuat = nowQuat;
  if (atOrToTop) {
    // RETURN: animate back to the free-fly controller's current pose.
    currentCameraEyeQuat(cameraAnim.toEye, cameraAnim.toQuat);
    cameraAnim.toTop = false;
  } else {
    // GO TO TOP: overhead, framed to the (scaled) canvas. world -Y is "up".
    cameraAnim.toEye = glm::vec3(0.f, -1.5f * kCanvasWorld, 0.f);
    cameraAnim.toQuat =
        lookQuat(cameraAnim.toEye, glm::vec3(0.f), glm::vec3(0.f, 0.f, -1.f));
    cameraAnim.toTop = true;
  }
  // shortest-arc slerp: flip the destination if it is on the far hemisphere.
  if (glm::dot(cameraAnim.fromQuat, cameraAnim.toQuat) < 0.f)
    cameraAnim.toQuat = -cameraAnim.toQuat;
  cameraAnim.t = 0.f;
  cameraAnim.active = true;
  cameraAnim.locked = false;
}

void VgeExample::updateCameraAnim() {
  if (!cameraAnim.active && !cameraAnim.locked) return;
  glm::vec3 eye = cameraAnim.toEye;
  glm::quat quat = cameraAnim.toQuat;
  if (cameraAnim.active) {
    cameraAnim.t += frameTimer;
    float u = glm::clamp(cameraAnim.t / cameraAnim.duration, 0.f, 1.f);
    float e = u * u * (3.f - 2.f * u);  // smoothstep ease in/out
    eye = glm::mix(cameraAnim.fromEye, cameraAnim.toEye, e);
    quat =
        glm::slerp(cameraAnim.fromQuat, cameraAnim.toQuat, e);  // uniform spin
    if (u >= 1.f) {
      cameraAnim.active = false;
      // hold the top view; when returning, hand control back to the controller.
      cameraAnim.locked = cameraAnim.toTop;
    }
  }
  if (cameraAnim.active || cameraAnim.locked) {
    // inverseView = translate(eye) * rotation(quat); view is its inverse.
    const glm::mat4 invView =
        glm::translate(glm::mat4(1.f), eye) * glm::mat4_cast(quat);
    camera.setViewMatrix(glm::inverse(invView));
  }
}

void VgeExample::createComputeDescriptorSets() {
  vk::DescriptorSetAllocateInfo allocInfo(*descriptorPool,
                                          *compute.descriptorSetLayout);
  compute.descriptorSets.reserve(MAX_CONCURRENT_FRAMES);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    compute.descriptorSets.push_back(
        std::move(vk::raii::DescriptorSets(device, allocInfo).front()));
  }

  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    // Ping-pong: binding 0 = this frame's buffer (cur, written), binding 7 =
    // the previous frame's buffer (prev, read by pbf_predict). Mirrors
    // particle.cpp:252-261 (prevFrameIdx -> in, i -> out).
    const uint32_t prevIdx =
        (i + MAX_CONCURRENT_FRAMES - 1u) % MAX_CONCURRENT_FRAMES;
    vk::DescriptorBufferInfo ssboInfo(particleBuffers[i]->getBuffer(), 0,
                                      particleBuffers[i]->getBufferSize());
    vk::DescriptorBufferInfo prevInfo(
        particleBuffers[prevIdx]->getBuffer(), 0,
        particleBuffers[prevIdx]->getBufferSize());
    vk::DescriptorBufferInfo uboInfo =
        compute.uniformBuffers[i]->descriptorInfo();
    vk::DescriptorBufferInfo cellCountInfo(
        cellCountBuffers[i]->getBuffer(), 0,
        cellCountBuffers[i]->getBufferSize());
    vk::DescriptorBufferInfo cellStartInfo(
        cellStartBuffers[i]->getBuffer(), 0,
        cellStartBuffers[i]->getBufferSize());
    vk::DescriptorBufferInfo tileInfo = tileBuffer->descriptorInfo();
    vk::DescriptorBufferInfo sortedInfo(sortedIdBuffers[i]->getBuffer(), 0,
                                        sortedIdBuffers[i]->getBufferSize());
    vk::DescriptorBufferInfo sortedXInfo = sortedXBuffers[i]->descriptorInfo();
    vk::DescriptorBufferInfo deltaInfo(deltaPBuffers[i]->getBuffer(), 0,
                                       deltaPBuffers[i]->getBufferSize());
    // Canvas as a storage image (no sampler) in GENERAL layout for deposit.
    vk::DescriptorImageInfo canvasStoreInfo(
        nullptr, *canvasImage->getImageView(), vk::ImageLayout::eGeneral);
    // M6-C-2 ping-pong: binding 9 = this slot's live counter (cur, written),
    // binding 10 = the prev slot's counter (read by pbf_predict for the exact
    // compaction range). Same prevIdx as the particle 0/7 ping-pong above.
    vk::DescriptorBufferInfo liveInfo(liveCountBuffers[i]->getBuffer(), 0,
                                      liveCountBuffers[i]->getBufferSize());
    vk::DescriptorBufferInfo prevLiveInfo(
        liveCountBuffers[prevIdx]->getBuffer(), 0,
        liveCountBuffers[prevIdx]->getBufferSize());
    vk::DescriptorImageInfo densityInfo0(
        nullptr, *densityImages[0]->getImageView(), vk::ImageLayout::eGeneral);
    vk::DescriptorImageInfo densityInfo1(
        nullptr, *densityImages[1]->getImageView(), vk::ImageLayout::eGeneral);
    vk::DescriptorImageInfo densityInfo2(
        nullptr, *densityImages[2]->getImageView(), vk::ImageLayout::eGeneral);
    vk::DescriptorImageInfo densityInfo3(
        nullptr, *densityImages[3]->getImageView(), vk::ImageLayout::eGeneral);
    vk::DescriptorImageInfo dryInfo(nullptr, *dryCanvasImage->getImageView(),
                                    vk::ImageLayout::eGeneral);

    std::array<vk::WriteDescriptorSet, 17> writes{
        vk::WriteDescriptorSet(*compute.descriptorSets[i], 16, 0,
                               vk::DescriptorType::eStorageBuffer, nullptr,
                               sortedXInfo),
        vk::WriteDescriptorSet(*compute.descriptorSets[i], 0, 0,
                               vk::DescriptorType::eStorageBuffer, nullptr,
                               ssboInfo),
        vk::WriteDescriptorSet(*compute.descriptorSets[i], 1, 0,
                               vk::DescriptorType::eUniformBuffer, nullptr,
                               uboInfo),
        vk::WriteDescriptorSet(*compute.descriptorSets[i], 2, 0,
                               vk::DescriptorType::eStorageBuffer, nullptr,
                               cellCountInfo),
        vk::WriteDescriptorSet(*compute.descriptorSets[i], 3, 0,
                               vk::DescriptorType::eStorageBuffer, nullptr,
                               cellStartInfo),
        vk::WriteDescriptorSet(*compute.descriptorSets[i], 4, 0,
                               vk::DescriptorType::eStorageBuffer, nullptr,
                               tileInfo),
        vk::WriteDescriptorSet(*compute.descriptorSets[i], 5, 0,
                               vk::DescriptorType::eStorageBuffer, nullptr,
                               sortedInfo),
        vk::WriteDescriptorSet(*compute.descriptorSets[i], 6, 0,
                               vk::DescriptorType::eStorageBuffer, nullptr,
                               deltaInfo),
        vk::WriteDescriptorSet(*compute.descriptorSets[i], 7, 0,
                               vk::DescriptorType::eStorageBuffer, nullptr,
                               prevInfo),
        vk::WriteDescriptorSet(*compute.descriptorSets[i], 8, 0,
                               vk::DescriptorType::eStorageImage,
                               canvasStoreInfo),
        vk::WriteDescriptorSet(*compute.descriptorSets[i], 9, 0,
                               vk::DescriptorType::eStorageBuffer, nullptr,
                               liveInfo),
        vk::WriteDescriptorSet(*compute.descriptorSets[i], 10, 0,
                               vk::DescriptorType::eStorageBuffer, nullptr,
                               prevLiveInfo),
        vk::WriteDescriptorSet(*compute.descriptorSets[i], 11, 0,
                               vk::DescriptorType::eStorageImage, densityInfo0),
        vk::WriteDescriptorSet(*compute.descriptorSets[i], 12, 0,
                               vk::DescriptorType::eStorageImage, densityInfo1),
        vk::WriteDescriptorSet(*compute.descriptorSets[i], 13, 0,
                               vk::DescriptorType::eStorageImage, densityInfo2),
        vk::WriteDescriptorSet(*compute.descriptorSets[i], 14, 0,
                               vk::DescriptorType::eStorageImage, densityInfo3),
        vk::WriteDescriptorSet(*compute.descriptorSets[i], 15, 0,
                               vk::DescriptorType::eStorageImage, dryInfo),
    };
    device.updateDescriptorSets(writes, nullptr);
  }
}

// ---------------------------------------------------------------------------
// Per-frame UBO update
// ---------------------------------------------------------------------------
void VgeExample::updateGlobalUbo() {
  globalUbo.projection = camera.getProjection();
  globalUbo.view = camera.getView();
  globalUbo.inverseView = camera.getInverseView();
  // canvasInfo.w doubles as the density-debug-color flag for particle.vert.
  globalUbo.canvasInfo = glm::vec4(kCanvasWorld * 0.5f, kCanvasWorld * 0.5f,
                                   kCanvasWorld, colorByDensity ? 1.f : 0.f);
  globalUbo.renderParams =
      glm::vec4(pointScale * kParticleSpacing / 0.03f,
                static_cast<float>(fluidFB.height), maxPointSize, 0.f);
  globalUbo.mixParams = glm::vec4(
      static_cast<float>(mixMode), ksFloor,
      fluidWaterMode ? 0.f : hidingScale() / kPaintHidingDepth, mixStrength);
  std::memcpy(uniformBuffers[currentFrameIndex]->getMappedData(), &globalUbo,
              sizeof(GlobalUbo));
}

void VgeExample::updateComputeUbo() {
  compute.ubo.dt = substepDt();
  compute.ubo.frameDt = substepDt() * static_cast<float>(frameSubsteps);
  // M6-C-2 dispatch/draw upper bounds. prevParticleCount carries last frame's
  // bound; shrink it with the readback-derived bound (both are valid upper
  // bounds on the prev buffer's live count, so min stays valid). numParticles
  // then adds this frame's fresh emits. Correctness is enforced by the
  // in-shader liveCount/prevLiveCount guards -- these host counts only need to
  // be >= the true counts, which they are by construction.
  prevParticleCount = std::min(prevParticleCount, liveUpperFromReadback);
  numParticles = std::min(kMaxParticles, prevParticleCount + emittedThisFrame);
  compute.ubo.particleCount = numParticles;
  if (simAdvance) simFrame++;
  compute.ubo.frame = simFrame;
  compute.ubo.gravity = gravity;
  // Fluid domain box (collision walls): the full canvas footprint in x,z.
  compute.ubo.canvasMin =
      glm::vec4(-kDomainHalf, -kDomainHeight, -kDomainHalf, 0.f);
  compute.ubo.canvasMax = glm::vec4(kDomainHalf, 0.f, kDomainHalf, 0.f);
  // The parameters are tuned at spacing 0.03, h 0.1. The constraint gradients
  // scale with 1/h, so these keep the same behaviour at any particle size.
  const float hScale = kSmoothingRadius / 0.1f;
  // Live-tunable PBF params (grid dims / kernel constants fixed in prepare).
  compute.ubo.rho0 = rho0;
  compute.ubo.epsCFM = epsCFM / (hScale * hScale);
  compute.ubo.scorrK = scorrK * hScale * hScale;
  compute.ubo.scorrDq = scorrDqRatio * compute.ubo.h;
  compute.ubo.scorrN = scorrN;
  compute.ubo.xsphC = xsphC;
  compute.ubo.velDamp = velDamp;
  compute.ubo.velClampFactor = velClampFactor;
  compute.ubo.solverRelax = solverRelax;
  compute.ubo.dryRate = dryRate;  // used by deposit (M6-C drying)
  compute.ubo.depositStrength = depositStrength * particleVolume();
  compute.ubo.depositHeight = depositHeight;  // world height above floor
  compute.ubo.depositRadius = depositRadius;  // canvas stamp size (world units)
  // Summed over neighbours, so per neighbour it grows as their number drops.
  compute.ubo.surfaceTension =
      surfaceTension * std::pow((0.1f / 0.03f) / kSupportRatio, 3.f);
  compute.ubo.floorFriction = floorFriction;
  compute.ubo.colorDiffusion = colorDiffusion;
  compute.ubo.drySettle = drySettle;  // drying freezes near-floor motion
  compute.ubo.cohesionFloor = cohesionFloor;  // M8: bounded cohesion pull
  compute.ubo.dpClampFactor = dpClampFactor;  // M8: UBO-driven dp clamp
  compute.ubo.densityScale = densityScale;    // fixed-point accumulator scale
  compute.ubo.coverageK = coverageK * hidingScale();  // KM opacity buildup rate
  compute.ubo.mixMode = mixMode;            // 0 add, 1 subtractive, 2 KM
  compute.ubo.maxDensity = maxDensity;      // subtractive-mode density clamp
  compute.ubo.ksFloor = ksFloor;            // KM pigment reflectance floor
  compute.ubo.paintSetRate = paintSetRate;  // wet->dry settle rate (all modes)
  compute.ubo.accScale = accScale;
  compute.ubo.outlineAt = outlineConcentration();
  compute.ubo.relief =
      relief / std::max(depositStrength * pigmentSumPerDepth(), 1e-6f);
  compute.ubo.rim = rim;
  compute.ubo.mixStrength = mixStrength;
  compute.ubo.confineToCanvas = confineToCanvas ? 1.f : 0.f;  // x/z wall clamp
  // Tub rim height in ABSOLUTE world units above the floor. Clamp just under
  // the grid ceiling so the rim always sits inside the neighbour-search grid
  // (the one hard height bound the uniform-grid method actually needs); then
  // overflow spills correctly even when worldScale makes the domain short.
  compute.ubo.confineWallHeight =
      glm::min(confineWallHeight, kDomainHeight * 0.95f);
  {
    float dq2 = compute.ubo.scorrDq * compute.ubo.scorrDq;
    float t = compute.ubo.h * compute.ubo.h - dq2;
    float wq = compute.ubo.kPoly6 * t * t * t;
    compute.ubo.scorrDenom = (wq > 0.f) ? 1.f / wq : 0.f;
  }
  std::memcpy(compute.uniformBuffers[currentFrameIndex]->getMappedData(),
              &compute.ubo, sizeof(ComputeUbo));
}

// Debug READBACK (M3): record a copy of the particle SSBO into a host-visible
// buffer INSIDE the graphics command buffer (the buffer is owned by graphics
// there, after the compute->graphics acquire), so the queue-ownership ping-pong
// is left intact. The copy is read one frame later in consumeParticleReadback.
void VgeExample::recordParticleReadbackCopy() {
  if (!readbackRequest || numParticles == 0) return;
  const vk::raii::CommandBuffer& cmd = drawCmdBuffers[currentFrameIndex];
  // Make the compute-produced data visible to a transfer read (same queue).
  vk::BufferMemoryBarrier toTransfer(
      vk::AccessFlagBits::eVertexAttributeRead,
      vk::AccessFlagBits::eTransferRead, graphics.queueFamilyIndex,
      graphics.queueFamilyIndex,
      particleBuffers[currentFrameIndex]->getBuffer(), 0ull,
      sizeof(Particle) * numParticles);
  cmd.pipelineBarrier(vk::PipelineStageFlagBits::eVertexInput,
                      vk::PipelineStageFlagBits::eTransfer,
                      vk::DependencyFlags{}, nullptr, toTransfer, nullptr);
  cmd.copyBuffer(particleBuffers[currentFrameIndex]->getBuffer(),
                 readbackBuffers[currentFrameIndex]->getBuffer(),
                 vk::BufferCopy(0, 0, sizeof(Particle) * numParticles));
  readbackPending[currentFrameIndex] = 1;
  readbackRequest = false;
}

// Pause snapshot: on the pause-entry / Step frame (simAdvance && simPaused),
// copy the freshly-simulated particle buffer into the graphics-only
// frozenParticleBuffer so the following frozen frames all render identical data
// (no ping-pong alternation). Same in-graphics-cmd, same-queue pattern as the
// debug readback copy, so the QFOT ping-pong is untouched.
void VgeExample::recordFrozenCapture() {
  if (!(simAdvance && simPaused) || numParticles == 0) return;
  const vk::raii::CommandBuffer& cmd = drawCmdBuffers[currentFrameIndex];
  const vk::DeviceSize bytes = sizeof(Particle) * numParticles;
  vk::BufferMemoryBarrier toTransfer(
      vk::AccessFlagBits::eVertexAttributeRead,
      vk::AccessFlagBits::eTransferRead, graphics.queueFamilyIndex,
      graphics.queueFamilyIndex,
      particleBuffers[currentFrameIndex]->getBuffer(), 0ull, bytes);
  cmd.pipelineBarrier(vk::PipelineStageFlagBits::eVertexInput,
                      vk::PipelineStageFlagBits::eTransfer,
                      vk::DependencyFlags{}, nullptr, toTransfer, nullptr);
  cmd.copyBuffer(particleBuffers[currentFrameIndex]->getBuffer(),
                 frozenParticleBuffer->getBuffer(),
                 vk::BufferCopy(0, 0, bytes));
  // Make the snapshot visible to subsequent frames' vertex fetch (same queue).
  vk::BufferMemoryBarrier toVtx(vk::AccessFlagBits::eTransferWrite,
                                vk::AccessFlagBits::eVertexAttributeRead,
                                graphics.queueFamilyIndex,
                                graphics.queueFamilyIndex,
                                frozenParticleBuffer->getBuffer(), 0ull, bytes);
  cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
                      vk::PipelineStageFlagBits::eVertexInput,
                      vk::DependencyFlags{}, nullptr, toVtx, nullptr);
  frozenCount = numParticles;
}

// Read the previously-recorded copy (its fence has been waited on) and print
// the particle y range to verify collision clamping numerically.
void VgeExample::consumeParticleReadback() {
  if (!readbackPending[currentFrameIndex]) return;
  readbackPending[currentFrameIndex] = 0;
  if (numParticles == 0) return;
  const Particle* data = static_cast<const Particle*>(
      readbackBuffers[currentFrameIndex]->getMappedData());
  float minY = 1e30f, maxY = -1e30f;
  // Horizontal bounding-box extent (M8 cohesion check): a cohesive droplet
  // keeps a small x/z extent while falling; a dispersing cloud grows it.
  float minX = 1e30f, maxX = -1e30f, minZ = 1e30f, maxZ = -1e30f;
  double sumRho = 0.0, maxRho = 0.0;
  double sumSpeed = 0.0, maxSpeed = 0.0;  // vel.xyz magnitude (vel.w = density)
  uint32_t nearFloor = 0;                 // within 0.3 of the floor (y >= -0.3)
  double pileSpeedSum = 0.0, pileSpeedMax = 0.0;  // jiggle of the settled pile
  uint32_t nValid = 0;  // M6-C-2: skip the offscreen-parked compaction tail
  for (uint32_t i = 0; i < numParticles; i++) {
    if (data[i].pos.y > 1e6f) continue;  // pbf_finalize parked stale slots here
    nValid++;
    minY = std::min(minY, data[i].pos.y);
    maxY = std::max(maxY, data[i].pos.y);
    minX = std::min(minX, data[i].pos.x);
    maxX = std::max(maxX, data[i].pos.x);
    minZ = std::min(minZ, data[i].pos.z);
    maxZ = std::max(maxZ, data[i].pos.z);
    sumRho += data[i].vel.w;  // finalize stored rho/rho0 here
    maxRho = std::max(maxRho, static_cast<double>(data[i].vel.w));
    double sp = std::sqrt(data[i].vel.x * data[i].vel.x +
                          data[i].vel.y * data[i].vel.y +
                          data[i].vel.z * data[i].vel.z);
    sumSpeed += sp;
    maxSpeed = std::max(maxSpeed, sp);
    if (data[i].pos.y >= -0.3f) {
      nearFloor++;
      pileSpeedSum += sp;
      pileSpeedMax = std::max(pileSpeedMax, sp);
    }
  }
  if (nValid == 0) return;
  std::cout
      << "[paint_splatter] live=" << nValid << " (disp=" << liveCountDisplay
      << ") y[" << minY << "," << maxY
      << "] | rho/rho0 mean=" << (sumRho / nValid) << " max=" << maxRho
      << " | speed mean=" << (sumSpeed / nValid) << " max=" << maxSpeed
      << " | nearFloor%=" << (100.0 * nearFloor / nValid)
      << " | ext x=" << (maxX - minX) << " z=" << (maxZ - minZ)
      << " | PILE speed mean=" << (nearFloor ? pileSpeedSum / nearFloor : 0.0)
      << " max=" << pileSpeedMax
      << (spoidControlMode == SpoidControlMode::Pendulum &&
                  !pendulumChains.empty() && pendulumChains[0].nodes.size() >= 2
              ? " | tip=(" +
                    std::to_string(pendulumChains[0].nodes.back().pos.x) + "," +
                    std::to_string(pendulumChains[0].nodes.back().pos.y) + "," +
                    std::to_string(pendulumChains[0].nodes.back().pos.z) +
                    ") tipv=" +
                    std::to_string(
                        glm::length(pendulumChains[0].nodes.back().vel))
              : std::string())
      << std::endl
      << "[paint_splatter] gpu ms: sim=" << gpuMs.sim << " (" << gpuMs.substeps
      << " substeps; one: grid=" << gpuMs.grid << " solve=" << gpuMs.solve
      << " finalize=" << gpuMs.finalize << ") surface=" << gpuMs.surface
      << " canvas=" << gpuMs.canvas << " (deposit=" << gpuMs.deposit
      << ") splats=" << gpuMs.splats << " blur=" << gpuMs.blur
      << " rest=" << gpuMs.composite << std::endl;
}

// M6-C-2: read this slot's live-count copy (recorded when the slot was last
// submitted, its fence now waited on). Used for ImGui display and to derive a
// shrinking upper bound on the live count. live_now <= R + (emits since the
// copy), a valid bound that tracks particles drying out so the dispatch range
// does not peg at kMax. NOT used for correctness (the in-shader guards are).
void VgeExample::consumeLiveCountReadback() {
  uint32_t slot = currentFrameIndex;
  if (!liveReadbackValid[slot]) return;
  const auto* copy = static_cast<const uint32_t*>(
      liveCountReadbackBuffers[slot]->getMappedData());
  const uint32_t r = copy[0];
  liveCountDisplay = std::min(r, kMaxParticles);
  // The copy brings its own cumEmitted, so the two always belong together: in
  // the web version it arrives some frames later than the fence says.
  const uint32_t since = static_cast<uint32_t>(cumEmitted) - copy[1];
  uint64_t bound = static_cast<uint64_t>(r) + since;
  liveUpperFromReadback =
      static_cast<uint32_t>(std::min<uint64_t>(bound, kMaxParticles));
}

// ---------------------------------------------------------------------------
// render / draw
// ---------------------------------------------------------------------------
void VgeExample::render() {
  if (!prepared) return;

  // M6-C-2: count this frame's fresh emits (feeds the dispatch upper bound),
  // including the wet film a restart below may lay down.
  emittedThisFrame = 0;

  finishCanvasPng();

  if (hideUi) {
    uiOverlay->setVisible(false);
    hideUi = false;
  }
  if (pendingPreset >= 0) {
    presetUi = pendingPreset;
    applyPreset(static_cast<Preset>(pendingPreset));
    pendingPreset = -1;
    restartRequested = false;
  }
  if (restartRequested) {
    restartRequested = false;
    restartSimulation();
  }

  // Pending canvas clear (color-mixing mode change or "clear canvas" button).
  // Deferred here so the waitIdle never lands mid-frame-record (UI just flags).
  if (clearCanvasRequested) {
    clearCanvasRequested = false;
    clearCanvas();
  }

  // M7: handle a pending canvas->PNG save (does device.waitIdle internally).
  if (saveRequested) {
    saveRequested = false;
    saveCanvasPng();
  }

  // Debug pause/step: resolve whether the simulation advances this frame. When
  // frozen, emission + PBF compute + canvas deposit are all skipped (see
  // buildComputeCommandBuffers / buildCommandBuffers), leaving the last state
  // on screen for inspection. A single Step consumes simStepOnce.
  // Advance on: not paused, an explicit Step, OR the frame pause is first
  // engaged (one final step so the current buffer holds the latest state, which
  // is then snapshotted for flicker-free frozen rendering).
  bool pauseJustEngaged = simPaused && !prevPaused;
  simAdvance = !simPaused || simStepOnce || pauseJustEngaged;
  simStepOnce = false;
  prevPaused = simPaused;

  resolveFrameSteps();
  if (simAdvance) {
    simTime += substepDt() * static_cast<float>(frameSubsteps);
    if (pauseAt > 0.f && simTime >= pauseAt) {
      simPaused = true;  // from the next frame on
      pauseAt = 0.f;
    }
  }

  // Spoid keyboard control + emit triggers (Task 10).
  updateSpoids();

  // Emission: continuous STREAM (M8) takes precedence over the discrete
  // auto-burst. Both drop from the selected spoids (or all, if none selected).
  bool anySelected = false;
  for (const Spoid& s : spoids) anySelected |= s.selected;
  auto isEmitter = [&](const Spoid& s) { return !anySelected || s.selected; };

  // The continuous stream is emitted per substep (emitStream); only the timed
  // auto-burst is left here.
  const float emitDt = substepDt() * static_cast<float>(frameSubsteps);
  if (simAdvance && !streamMode && autoEmit && !spoids.empty()) {
    // Discrete auto-burst on a timer (M5): a static ball per interval.
    autoEmitTimer += emitDt;
    if (autoEmitTimer >= autoEmitInterval) {
      autoEmitTimer = 0.f;
      for (const Spoid& s : spoids) {
        if (!isEmitter(s)) continue;
        enqueueDrop(s.pos, s.holeRadius,
                    cycleBurstColor ? spoidPalette(burstIndex) : s.color,
                    glm::vec3(0.f, s.emissionVelocity, 0.f), s.concentration,
                    burstCount(s), s.pos);
      }
      burstIndex++;
    }
  }

  // The uniform buffers below belong to this frame slot, whose previous
  // submission may still be reading them (draw() used to wait only after they
  // were overwritten).
  vk::Result slotIdle =
      device.waitForFences(*waitFences[currentFrameIndex], VK_TRUE,
                           std::numeric_limits<uint64_t>::max());
  assert(slotIdle != vk::Result::eTimeout && "Timed out: waitFence");
  (void)slotIdle;

  readGpuTimers();
  updateCameraAnim();  // overrides the orbit view while animating/locked
  updateGlobalUbo();
  updateSsfUbo();
  updateComputeUbo();

  // Request a particle readback ~once per second (recorded in this frame's
  // graphics command buffer, read back one frame later).
  readbackTimer += frameTimer;
  if (readbackTimer >= 1.0f) {
    readbackTimer = 0.f;
    readbackRequest = true;
  }

  draw();
}

// ---------------------------------------------------------------------------
// draw: two-submit handshake mirroring particle.cpp:1298-1395
// ---------------------------------------------------------------------------
void VgeExample::draw() {
  vk::Result result =
      device.waitForFences(*waitFences[currentFrameIndex], VK_TRUE,
                           std::numeric_limits<uint64_t>::max());
  assert(result != vk::Result::eTimeout && "Timed out: waitFence");

  device.resetFences(*waitFences[currentFrameIndex]);

  // This frame slot's previous submission has completed; if it recorded a
  // debug readback copy, its host-visible buffer is now valid to read.
  consumeParticleReadback();
  consumeLiveCountReadback();  // M6-C-2: live count for display + dispatch
                               // bound

  prepareFrame();

  // --- Compute submit: wait graphics semaphore, signal compute semaphore ---
  // Mirrors particle.cpp:1356-1366
  {
    buildComputeCommandBuffers();
    vk::PipelineStageFlags computeWaitDstStageMask(
        vk::PipelineStageFlagBits::eComputeShader);
    vk::SubmitInfo computeSubmitInfo(*graphics.semaphores[currentFrameIndex],
                                     computeWaitDstStageMask,
                                     *compute.cmdBuffers[currentFrameIndex],
                                     *compute.semaphores[currentFrameIndex]);
    compute.queue.submit(computeSubmitInfo);
  }

  // --- Graphics submit: wait {compute semaphore, present semaphore},
  //     signal {graphics semaphore, render-complete semaphore} ---
  // Mirrors particle.cpp:1368-1393
  {
    buildCommandBuffers();

    std::vector<vk::PipelineStageFlags> graphicsWaitDstStageMasks{
        vk::PipelineStageFlagBits::eVertexInput,
        vk::PipelineStageFlagBits::eColorAttachmentOutput,
    };

    std::vector<vk::Semaphore> graphicsWaitSemaphores{
        *compute.semaphores[currentFrameIndex],
        *presentCompleteSemaphores[currentFrameIndex],
    };

    std::vector<vk::Semaphore> graphicsSignalSemaphores{
        *graphics.semaphores[currentFrameIndex],
        *renderCompleteSemaphores[currentFrameIndex],
    };

    vk::SubmitInfo graphicsSubmitInfo(
        graphicsWaitSemaphores, graphicsWaitDstStageMasks,
        *drawCmdBuffers[currentFrameIndex], graphicsSignalSemaphores);

    queue.submit(graphicsSubmitInfo, *waitFences[currentFrameIndex]);
  }

  submitFrame();
}

// ---------------------------------------------------------------------------
// buildComputeCommandBuffers: acquire barrier, dispatch, release barrier
// Mirrors particle.cpp:1510-1641
// ---------------------------------------------------------------------------
void VgeExample::buildComputeCommandBuffers() {
  compute.cmdBuffers[currentFrameIndex].begin({});

  // Acquire barrier graphics -> compute (if different queue families).
  // Skip on the very first dispatch per buffer: no graphics release precedes
  // it, so acquiring would be an unmatched ownership transfer (validation).
  // Mirrors particle.cpp:1513-1532
  if (graphics.queueFamilyIndex != compute.queueFamilyIndex &&
      !computeFirstUse[currentFrameIndex]) {
    vk::BufferMemoryBarrier bufBarrier(
        vk::AccessFlags{}, vk::AccessFlagBits::eShaderWrite,
        graphics.queueFamilyIndex, compute.queueFamilyIndex,
        particleBuffers[currentFrameIndex]->getBuffer(), 0ull,
        particleBuffers[currentFrameIndex]->getBufferSize());

    compute.cmdBuffers[currentFrameIndex].pipelineBarrier(
        vk::PipelineStageFlagBits::eTopOfPipe,
        vk::PipelineStageFlagBits::eComputeShader, vk::DependencyFlags{},
        nullptr, bufBarrier, nullptr);
  }
  computeFirstUse[currentFrameIndex] = 0;

  const vk::raii::CommandBuffer& ccmd = compute.cmdBuffers[currentFrameIndex];
  const uint32_t groupCount = (numParticles + 255u) / 256u;
  auto computeBarrier = [&]() {
    vk::MemoryBarrier mb(
        vk::AccessFlagBits::eShaderWrite,
        vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);
    ccmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                         vk::PipelineStageFlagBits::eComputeShader,
                         vk::DependencyFlags{}, mb, nullptr, nullptr);
  };

  // Debug pause: skip ALL sim work (compaction/emit/solve + the liveCount
  // reset/copy) when frozen, but keep the begin/end + QFOT acquire/release
  // barriers so the compute<->graphics semaphore/ownership handshake stays
  // paired. The particle buffers are left untouched -> particles freeze. dt=0
  // is NOT used (it would divide by zero in the velocity recovery v=(x*-x)/dt).
  if (simAdvance) {
    ccmd.resetQueryPool(*gpuTimers, currentFrameIndex * kGpuStamps,
                        kStampDrawBegin);
    stampGpu(ccmd, kStampSimBegin);
    // Compaction reads the previous slot's particles and live count, written by
    // the previous submission on this queue. The semaphores only pair compute
    // with graphics of the SAME slot, so order the two submissions here.
    {
      vk::MemoryBarrier mb(vk::AccessFlagBits::eShaderWrite,
                           vk::AccessFlagBits::eShaderRead |
                               vk::AccessFlagBits::eShaderWrite |
                               vk::AccessFlagBits::eTransferWrite);
      ccmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader |
                               vk::PipelineStageFlagBits::eTransfer,
                           vk::PipelineStageFlagBits::eComputeShader |
                               vk::PipelineStageFlagBits::eTransfer,
                           vk::DependencyFlags{}, mb, nullptr, nullptr);
    }
    // M6-C-2: reset THIS slot's live counter to 0 before compaction/emit
    // atomic-append into it. The prev slot's counter (binding 10) is left
    // intact so pbf_predict can read the exact valid range of the prev buffer.
    ccmd.fillBuffer(liveCountBuffers[currentFrameIndex]->getBuffer(), 0,
                    liveCountBuffers[currentFrameIndex]->getBufferSize(), 0u);
    {
      vk::MemoryBarrier mb(
          vk::AccessFlagBits::eTransferWrite,
          vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);
      ccmd.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
                           vk::PipelineStageFlagBits::eComputeShader,
                           vk::DependencyFlags{}, mb, nullptr, nullptr);
    }

    ccmd.bindDescriptorSets(
        vk::PipelineBindPoint::eCompute, *compute.pipelineLayout, 0,
        *compute.descriptorSets[currentFrameIndex], nullptr);

    // Compaction-predict, ONCE per frame (re-running per substep would
    // double-count via the atomic). Packs the prev buffer's survivors to the
    // front of cur and sets liveCount; dispatched on the upper bound, the
    // prevLiveCount[0] guard trims to the exact survivor range.
    if (groupCount > 0) {
      ccmd.bindPipeline(vk::PipelineBindPoint::eCompute, *compute.pipeline);
      ccmd.dispatch(groupCount, 1, 1);
      computeBarrier();  // predict writes liveCount -> emit must see it
    }

    // Each substep: append the paint released during it (same atomic as the
    // compaction), then grid build + solve + finalize. recordEmit binds the
    // emit pipeline layout, so rebind the PBF sets after it.
    for (int s = 0; s < frameSubsteps; s++) {
      recordEmit(ccmd, currentFrameIndex, s);
      ccmd.bindDescriptorSets(
          vk::PipelineBindPoint::eCompute, *compute.pipelineLayout, 0,
          *compute.descriptorSets[currentFrameIndex], nullptr);
      recordPbfSubstep(ccmd, currentFrameIndex, s == frameSubsteps - 1);
    }
    pendingEmits.clear();
    stampGpu(ccmd, kStampSimEnd);

    // Surface reconstruction for rendering (reuses the last substep's grid).
    if (groupCount > 0) {
      ccmd.bindPipeline(vk::PipelineBindPoint::eCompute, *compute.surface);
      ccmd.dispatch(groupCount, 1, 1);
      computeBarrier();
    }
    stampGpu(ccmd, kStampSurface);
    gpuStampsValid[currentFrameIndex] = 1;
    gpuTimedSubsteps[currentFrameIndex] = frameSubsteps;

    // M6-C-2: copy the final live count into the host-visible readback buffer
    // (ImGui display + dispatch-bound shrink). Same compute queue -> no QFOT.
    {
      vk::MemoryBarrier mb(vk::AccessFlagBits::eShaderWrite,
                           vk::AccessFlagBits::eTransferRead);
      ccmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                           vk::PipelineStageFlagBits::eTransfer,
                           vk::DependencyFlags{}, mb, nullptr, nullptr);
      ccmd.copyBuffer(liveCountBuffers[currentFrameIndex]->getBuffer(),
                      liveCountReadbackBuffers[currentFrameIndex]->getBuffer(),
                      vk::BufferCopy(0, 0, sizeof(uint32_t)));
      ccmd.updateBuffer<uint32_t>(
          liveCountReadbackBuffers[currentFrameIndex]->getBuffer(),
          sizeof(uint32_t), static_cast<uint32_t>(cumEmitted));
      liveReadbackValid[currentFrameIndex] = 1;
    }
  }  // if (simAdvance)

  // Release barrier compute -> graphics (if different queue families)
  // Mirrors particle.cpp:1621-1639
  if (graphics.queueFamilyIndex != compute.queueFamilyIndex) {
    vk::BufferMemoryBarrier bufBarrier(
        vk::AccessFlagBits::eShaderWrite, vk::AccessFlags{},
        compute.queueFamilyIndex, graphics.queueFamilyIndex,
        particleBuffers[currentFrameIndex]->getBuffer(), 0ull,
        particleBuffers[currentFrameIndex]->getBufferSize());

    compute.cmdBuffers[currentFrameIndex].pipelineBarrier(
        vk::PipelineStageFlagBits::eComputeShader,
        vk::PipelineStageFlagBits::eBottomOfPipe, vk::DependencyFlags{},
        nullptr, bufBarrier, nullptr);
  }

  compute.cmdBuffers[currentFrameIndex].end();

  // Carry this frame's dispatch upper bound as next frame's prev bound (an
  // upper bound on the prev buffer's live count). updateComputeUbo shrinks it
  // with the readback-derived bound before use. The exact prev count is read on
  // the GPU (binding 10) by pbf_predict, so this host value need only be >=.
  prevParticleCount = numParticles;
}

// One PBF substep: predict -> build neighbor grid -> {lambda, delta, apply} x
// solverIters -> finalize. A compute->compute buffer barrier separates every
// dispatch so each pass sees the previous one's writes (mirrors the multi-pass
// barrier structure of particle.cpp:1568-1619).
void VgeExample::recordPbfSubstep(const vk::raii::CommandBuffer& cmd,
                                  uint32_t frame, bool timed) {
  if (timed) stampGpu(cmd, kStampSubstep);
  const uint32_t groupCount = (numParticles + 255u) / 256u;

  // Generic compute->compute SSBO barrier (shader write -> shader read/write).
  auto barrier = [&]() {
    vk::MemoryBarrier mb(
        vk::AccessFlagBits::eShaderWrite,
        vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);
    cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                        vk::PipelineStageFlagBits::eComputeShader,
                        vk::DependencyFlags{}, mb, nullptr, nullptr);
  };
  auto dispatchParticles = [&](const vk::raii::Pipeline& pipe) {
    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipe);
    cmd.dispatch(groupCount, 1, 1);
  };

  // NOTE (M6-C-2/M8): predict (the compaction step) runs ONCE per frame in
  // buildComputeCommandBuffers, before emit -- NOT here -- because its atomic
  // append would double-count if repeated per substep. Force INTEGRATION,
  // however, must repeat per substep, so it runs here (integrate.comp) as the
  // first pass of each substep: apply gravity + predict x* = pos + v*dt over
  // the compacted cur buffer, then rebuild the grid over those predicted
  // positions.

  // 0. integrate external forces (gravity) -> predict x* (M8, per substep)
  dispatchParticles(compute.integrate);
  {
    // Also orders the fill below after the previous substep's use of the
    // counts.
    vk::MemoryBarrier mb(vk::AccessFlagBits::eShaderWrite,
                         vk::AccessFlagBits::eShaderRead |
                             vk::AccessFlagBits::eShaderWrite |
                             vk::AccessFlagBits::eTransferWrite);
    cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                        vk::PipelineStageFlagBits::eComputeShader |
                            vk::PipelineStageFlagBits::eTransfer,
                        vk::DependencyFlags{}, mb, nullptr, nullptr);
  }

  // 1. build neighbor grid: clear block sums -> count -> scan -> scatter. The
  // cell counts need no clear, the scatter of the last substep left them at 0.
  const uint32_t scanBlocks = (numCells + kScanBlock - 1u) / kScanBlock;
  cmd.fillBuffer(deltaPBuffers[frame]->getBuffer(), 0,
                 sizeof(uint32_t) * scanBlocks, 0u);
  // transfer-write (fill) -> shader-read barrier
  {
    vk::MemoryBarrier mb(
        vk::AccessFlagBits::eTransferWrite,
        vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite);
    cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
                        vk::PipelineStageFlagBits::eComputeShader,
                        vk::DependencyFlags{}, mb, nullptr, nullptr);
  }
  dispatchParticles(compute.gridCount);
  barrier();
  const uint32_t scanGroups = (scanBlocks + 63u) / 64u;
  for (uint32_t pass = 0; pass < 2; pass++) {
    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *compute.gridScan[pass]);
    cmd.dispatch(pass == 0 ? 1u : scanGroups, 1, 1);
    barrier();
  }
  dispatchParticles(compute.gridScatter);
  barrier();
  dispatchParticles(compute.gridOrder);
  barrier();

  if (timed) stampGpu(cmd, kStampGrid);

  // 3. solve: Jacobi iterations of {lambda -> delta -> apply}
  for (int it = 0; it < std::max(1, solverIters); it++) {
    dispatchParticles(compute.lambda);
    barrier();
    dispatchParticles(compute.delta);
    barrier();
    dispatchParticles(compute.apply);
    barrier();
  }

  if (timed) stampGpu(cmd, kStampSolve);

  // 4. recover velocities into deltaP, then finalize: XSPH + surface tension +
  // commit position (two passes so neighbour velocity reads do not race)
  dispatchParticles(compute.velocity);
  barrier();
  dispatchParticles(compute.finalize);
  barrier();
  if (timed) stampGpu(cmd, kStampFinalize);
}

// ---------------------------------------------------------------------------
// buildCommandBuffers: acquire barrier, canvas draw, particle draw, UI
// Mirrors particle.cpp:1397-1508
// ---------------------------------------------------------------------------
void VgeExample::buildCommandBuffers() {
  drawCmdBuffers[currentFrameIndex].begin({});
  drawCmdBuffers[currentFrameIndex].resetQueryPool(
      *gpuTimers, currentFrameIndex * kGpuStamps + kStampDrawBegin,
      kGpuStamps - kStampDrawBegin);
  stampGpu(drawCmdBuffers[currentFrameIndex], kStampDrawBegin);

  // Acquire barrier compute -> graphics (if different queue families)
  // Mirrors particle.cpp:1413-1431. The particle buffer is read both by the
  // deposit compute dispatch (shader read) below and the vertex stage, so the
  // acquire covers both stages/accesses.
  if (graphics.queueFamilyIndex != compute.queueFamilyIndex) {
    vk::BufferMemoryBarrier bufBarrier(
        vk::AccessFlags{},
        vk::AccessFlagBits::eVertexAttributeRead |
            vk::AccessFlagBits::eShaderRead,
        compute.queueFamilyIndex, graphics.queueFamilyIndex,
        particleBuffers[currentFrameIndex]->getBuffer(), 0ull,
        particleBuffers[currentFrameIndex]->getBufferSize());

    drawCmdBuffers[currentFrameIndex].pipelineBarrier(
        vk::PipelineStageFlagBits::eTopOfPipe,
        vk::PipelineStageFlagBits::eVertexInput |
            vk::PipelineStageFlagBits::eComputeShader,
        vk::DependencyFlags{}, nullptr, bufBarrier, nullptr);
  }

  // --- Deposit + resolve: deposit accumulates near-floor particle colour into
  //     the 4 K/S accumulator images (mode-specific quantity); resolve converts
  //     them -> the RGBA8 canvas. Both run as compute dispatches ON THE
  //     GRAPHICS QUEUE (those images are graphics-owned, no cross-queue
  //     transfer), before the render pass. A density barrier sequences
  //     deposit->resolve and a canvas barrier makes resolve's writes visible to
  //     the fragment sample. ---
  //     Skipped when the sim is paused (simAdvance=false) so the canvas freezes
  //     too instead of over-painting the frozen particles every frame.
  if (simAdvance && numParticles > 0) {
    // Cross-frame barrier: resolve() decays the accumulators and read-modify-
    // writes the dry layer, so the PREVIOUS frame's resolve writes to these 5
    // shared images must complete before this frame's deposit/resolve touch
    // them (otherwise a concurrent in-flight frame races the RMW / loses an
    // atomic add). Orders prior compute writes -> this frame's compute access.
    {
      std::array<vk::ImageMemoryBarrier, 5> preBarriers;
      for (int k = 0; k < 4; k++) {
        preBarriers[k] = vk::ImageMemoryBarrier(
            vk::AccessFlagBits::eShaderWrite,
            vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite,
            vk::ImageLayout::eGeneral, vk::ImageLayout::eGeneral,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            densityImages[k]->getImage(),
            vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0,
                                      1));
      }
      preBarriers[4] = vk::ImageMemoryBarrier(
          vk::AccessFlagBits::eShaderWrite,
          vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite,
          vk::ImageLayout::eGeneral, vk::ImageLayout::eGeneral,
          VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
          dryCanvasImage->getImage(),
          vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0,
                                    1));
      drawCmdBuffers[currentFrameIndex].pipelineBarrier(
          vk::PipelineStageFlagBits::eComputeShader,
          vk::PipelineStageFlagBits::eComputeShader |
              vk::PipelineStageFlagBits::eTransfer,
          vk::DependencyFlags{},
          vk::MemoryBarrier(vk::AccessFlagBits::eShaderWrite,
                            vk::AccessFlagBits::eShaderRead |
                                vk::AccessFlagBits::eShaderWrite |
                                vk::AccessFlagBits::eTransferWrite),
          nullptr, preBarriers);
    }
    // These sliders change the whole picture, not only where paint lands.
    if (const std::array<float, 5> now{coverageK * hidingScale(), maxDensity,
                                       outlineConcentration(),
                                       compute.ubo.relief, rim};
        now != resolvedWith) {
      resolvedWith = now;
      drawCmdBuffers[currentFrameIndex].fillBuffer(tileBuffer->getBuffer(), 0,
                                                   tileBuffer->getBufferSize(),
                                                   1u);  // kTileDirty
      drawCmdBuffers[currentFrameIndex].pipelineBarrier(
          vk::PipelineStageFlagBits::eTransfer,
          vk::PipelineStageFlagBits::eComputeShader, vk::DependencyFlags{},
          vk::MemoryBarrier(vk::AccessFlagBits::eTransferWrite,
                            vk::AccessFlagBits::eShaderRead |
                                vk::AccessFlagBits::eShaderWrite),
          nullptr, nullptr);
    }
    // Deposit: atomic-add the per-channel mixing quantity into the
    // accumulators.
    drawCmdBuffers[currentFrameIndex].bindPipeline(
        vk::PipelineBindPoint::eCompute, *compute.deposit);
    drawCmdBuffers[currentFrameIndex].bindDescriptorSets(
        vk::PipelineBindPoint::eCompute, *compute.pipelineLayout, 0,
        *compute.descriptorSets[currentFrameIndex], nullptr);
    drawCmdBuffers[currentFrameIndex].dispatch((numParticles + 255u) / 256u, 1,
                                               1);
    // Barrier: deposit writes (atomic) -> resolve reads, on all 4 accumulators
    // (3 K/S channels + weight).
    std::array<vk::ImageMemoryBarrier, 4> densityBarriers;
    for (int k = 0; k < 4; k++) {
      densityBarriers[k] = vk::ImageMemoryBarrier(
          vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eShaderRead,
          vk::ImageLayout::eGeneral, vk::ImageLayout::eGeneral,
          VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
          densityImages[k]->getImage(),
          vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0,
                                    1));
    }
    drawCmdBuffers[currentFrameIndex].pipelineBarrier(
        vk::PipelineStageFlagBits::eComputeShader,
        vk::PipelineStageFlagBits::eComputeShader, vk::DependencyFlags{},
        vk::MemoryBarrier(
            vk::AccessFlagBits::eShaderWrite,  // the tiles
            vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite),
        nullptr, densityBarriers);
    stampGpu(drawCmdBuffers[currentFrameIndex], kStampDeposit);

    // Resolve: density -> reflectance -> RGBA8 canvas. One thread per texel.
    drawCmdBuffers[currentFrameIndex].bindPipeline(
        vk::PipelineBindPoint::eCompute, *compute.resolve);
    drawCmdBuffers[currentFrameIndex].bindDescriptorSets(
        vk::PipelineBindPoint::eCompute, *compute.pipelineLayout, 0,
        *compute.descriptorSets[currentFrameIndex], nullptr);
    const uint32_t groups = (kCanvasTexRes + 15u) / 16u;
    drawCmdBuffers[currentFrameIndex].dispatch(groups, groups, 1);
    if (paintSetRate > 0.f) {
      // Settled paint leaves the sums, once resolve has read them.
      drawCmdBuffers[currentFrameIndex].pipelineBarrier(
          vk::PipelineStageFlagBits::eComputeShader,
          vk::PipelineStageFlagBits::eComputeShader, vk::DependencyFlags{},
          vk::MemoryBarrier(vk::AccessFlagBits::eShaderRead,
                            vk::AccessFlagBits::eShaderRead |
                                vk::AccessFlagBits::eShaderWrite),
          nullptr, nullptr);
      drawCmdBuffers[currentFrameIndex].bindPipeline(
          vk::PipelineBindPoint::eCompute, *compute.decay);
      const uint32_t accGroups =
          (kCanvasTexRes / static_cast<uint32_t>(accScale) + 15u) / 16u;
      drawCmdBuffers[currentFrameIndex].dispatch(accGroups, accGroups, 1);
    }

    // Barrier: resolve writes canvas -> fragment sample in the render pass.
    vk::ImageMemoryBarrier canvasBarrier(
        vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eShaderRead,
        vk::ImageLayout::eGeneral, vk::ImageLayout::eGeneral,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
        canvasImage->getImage(),
        vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1));
    drawCmdBuffers[currentFrameIndex].pipelineBarrier(
        vk::PipelineStageFlagBits::eComputeShader,
        vk::PipelineStageFlagBits::eFragmentShader, vk::DependencyFlags{},
        nullptr, nullptr, canvasBarrier);
  } else {
    stampGpu(drawCmdBuffers[currentFrameIndex], kStampDeposit);
  }
  stampGpu(drawCmdBuffers[currentFrameIndex], kStampCanvas);

  // --- Offscreen fluid depth pass (screen-space fluid rendering, slice 1) ---
  // Renders particles as points into linearDepth/color/depth targets, BEFORE
  // the main render pass, so the composite below can sample them. The
  // compute->graphics acquire barrier above already made the particle SSBO
  // available to the vertex stage; the render pass's final-layout transition
  // (eShaderReadOnlyOptimal) + subpass dependency make the targets sampleable
  // in the main pass without an extra barrier.
  if (renderMode != RenderMode::Sprite && numParticles > 0) {
    std::array<vk::ClearValue, 3> fclears;
    fclears[0].color = vk::ClearColorValue(0.f, 0.f, 0.f, 0.f);  // linear depth
    fclears[1].color = vk::ClearColorValue(0.f, 0.f, 0.f, 0.f);  // color
    fclears[2].depthStencil = vk::ClearDepthStencilValue(1.0f, 0);
    vk::RenderPassBeginInfo fbi(
        *fluidFB.renderPass, *fluidFB.frameBuffers[currentFrameIndex],
        vk::Rect2D({0, 0}, {fluidFB.width, fluidFB.height}), fclears);
    auto& cb = drawCmdBuffers[currentFrameIndex];
    cb.beginRenderPass(fbi, vk::SubpassContents::eInline);
    cb.setViewport(0, vk::Viewport(0.f, 0.f, (float)fluidFB.width,
                                   (float)fluidFB.height, 0.f, 1.f));
    cb.setScissor(0, vk::Rect2D({0, 0}, {fluidFB.width, fluidFB.height}));
    cb.bindPipeline(vk::PipelineBindPoint::eGraphics, *fluidDepthPipeline);
    cb.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *pipelineLayout, 0,
                          {*descriptorSets[currentFrameIndex]}, nullptr);
    // While frozen, render the graphics-only snapshot so both ping-pong frames
    // show identical data (no alternation flicker).
    const bool useFrozen = simPaused && !simAdvance;
    cb.bindVertexBuffers(
        0,
        (useFrozen ? frozenParticleBuffer : particleBuffers[currentFrameIndex])
            ->getBuffer(),
        {0});
    cb.draw(useFrozen ? frozenCount : numParticles, 1, 0, 0);
    cb.endRenderPass();
  }

  // --- Offscreen fluid thickness pass (screen-space fluid rendering, slice 3,
  // Task 3.1) ---
  // Renders the same imposter spheres additively (depth test/write OFF) into a
  // single RGBA16F target, accumulating per-pixel view-ray thickness. Consumed
  // by the composite's Beer-Lambert paint shading (Task 3.2); not sampled yet.
  if (renderMode != RenderMode::Sprite && numParticles > 0) {
    std::array<vk::ClearValue, 1> tclears;
    tclears[0].color = vk::ClearColorValue(0.f, 0.f, 0.f, 0.f);
    vk::RenderPassBeginInfo tbi(
        *fluidThicknessFB.renderPass,
        *fluidThicknessFB.frameBuffers[currentFrameIndex],
        vk::Rect2D({0, 0}, {fluidFB.width, fluidFB.height}), tclears);
    auto& cb = drawCmdBuffers[currentFrameIndex];
    cb.beginRenderPass(tbi, vk::SubpassContents::eInline);
    cb.setViewport(0, vk::Viewport(0.f, 0.f, (float)fluidFB.width,
                                   (float)fluidFB.height, 0.f, 1.f));
    cb.setScissor(0, vk::Rect2D({0, 0}, {fluidFB.width, fluidFB.height}));
    cb.bindPipeline(vk::PipelineBindPoint::eGraphics, *fluidThicknessPipeline);
    cb.bindDescriptorSets(vk::PipelineBindPoint::eGraphics,
                          *fluidThicknessPipelineLayout, 0,
                          {*descriptorSets[currentFrameIndex],
                           *frontDepthSets[currentFrameIndex]},
                          nullptr);
    // Same pause-snapshot logic as the depth pass: while frozen, render the
    // graphics-only snapshot so both ping-pong frames show identical data.
    const bool useFrozenThickness = simPaused && !simAdvance;
    cb.bindVertexBuffers(
        0,
        (useFrozenThickness ? frozenParticleBuffer
                            : particleBuffers[currentFrameIndex])
            ->getBuffer(),
        {0});
    cb.draw(useFrozenThickness ? frozenCount : numParticles, 1, 0, 0);
    cb.endRenderPass();
  }

  stampGpu(drawCmdBuffers[currentFrameIndex], kStampSplats);

  // --- Screen-space fluid bilateral blur (slice 2, Task 2.3) ---
  // Separable blur: pass X reads fluidFB.linearDepth and writes
  // fluidDepthTmp; pass Y reads fluidDepthTmp and writes fluidDepthSmooth.
  // Recorded on the GRAPHICS queue (drawCmdBuffers), between the offscreen
  // depth pass and the main render pass, so the (currently unused-by-the-
  // composite) fluidDepthSmooth is ready before the composite samples it in
  // a later task.
  if (renderMode != RenderMode::Sprite && numParticles > 0) {
    // The offscreen render pass's subpass dependency only makes linearDepth
    // visible to the FRAGMENT stage (for the composite); make its writes
    // (color-attachment-output) visible to the blur's COMPUTE storage-image
    // read as well -- required for correctness/validation.
    {
      vk::ImageMemoryBarrier b(
          vk::AccessFlagBits::eColorAttachmentWrite,
          vk::AccessFlagBits::eShaderRead, vk::ImageLayout::eGeneral,
          vk::ImageLayout::eGeneral, VK_QUEUE_FAMILY_IGNORED,
          VK_QUEUE_FAMILY_IGNORED,
          fluidFB.linearDepth[currentFrameIndex]->getImage(),
          vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0,
                                    1));
      drawCmdBuffers[currentFrameIndex].pipelineBarrier(
          vk::PipelineStageFlagBits::eColorAttachmentOutput,
          vk::PipelineStageFlagBits::eComputeShader, vk::DependencyFlags{},
          nullptr, nullptr, b);
    }

    auto& cb = drawCmdBuffers[currentFrameIndex];
    const uint32_t gx = (fluidFB.width + 15u) / 16u;
    const uint32_t gy = (fluidFB.height + 15u) / 16u;
    cb.bindPipeline(vk::PipelineBindPoint::eCompute, *fluidBlurPipeline);
    // World-space-constant blur radius (Green GDC2010 p.20): convert the world
    // blur radius to a screen scale via the projection's vertical focal length
    // and the fluid target height; the shader divides by |eyeZ| per pixel so
    // the kernel covers the same world size at any depth.
    const float focalPx =
        std::abs(camera.getProjection()[1][1]) * fluidFB.height * 0.5f;
    const float worldBlurScale = fluidBlurWorldRadius * focalPx;
    auto blurPass = [&](glm::ivec2 dir, const vk::raii::DescriptorSet& set,
                        vk::Image written) {
      BlurPush push{dir, fluidBlurMaxRadius, fluidBlurDepthSigma,
                    worldBlurScale};
      cb.pushConstants<BlurPush>(*fluidBlurPipelineLayout,
                                 vk::ShaderStageFlagBits::eCompute, 0, push);
      cb.bindDescriptorSets(vk::PipelineBindPoint::eCompute,
                            *fluidBlurPipelineLayout, 0, {*set}, nullptr);
      cb.dispatch(gx, gy, 1);
      imageBarrierGeneral(cb, written);
    };
    const vk::Image tmp = fluidDepthTmp[currentFrameIndex]->getImage();
    const vk::Image smooth = fluidDepthSmooth[currentFrameIndex]->getImage();
    // Repeating a small bilateral kernel smooths more evenly than one wide
    // pass, whose separable axes leave streaks.
    for (int it = 0; it < std::max(1, fluidBlurIterations); it++) {
      blurPass({1, 0},
               it == 0 ? fluidBlurSetsX[currentFrameIndex]
                       : fluidBlurSetsX2[currentFrameIndex],
               tmp);
      blurPass({0, 1}, fluidBlurSetsY[currentFrameIndex], smooth);
    }
  }

  // Mid-gray clear
  std::array<vk::ClearValue, 2> clearValues;
  clearValues[0].color = vk::ClearColorValue(0.5f, 0.5f, 0.5f, 1.0f);
  clearValues[1].depthStencil = vk::ClearDepthStencilValue(1.0f, 0);

  vk::RenderPassBeginInfo renderPassBeginInfo(
      *renderPass, *frameBuffers[currentImageIndex],
      vk::Rect2D(vk::Offset2D(0, 0), swapChainData->swapChainExtent),
      clearValues);
  stampGpu(drawCmdBuffers[currentFrameIndex], kStampBlur);
  drawCmdBuffers[currentFrameIndex].beginRenderPass(
      renderPassBeginInfo, vk::SubpassContents::eInline);

  // Viewport + scissor
  drawCmdBuffers[currentFrameIndex].setViewport(
      0, vk::Viewport(0.0f, 0.0f,
                      static_cast<float>(swapChainData->swapChainExtent.width),
                      static_cast<float>(swapChainData->swapChainExtent.height),
                      0.0f, 1.0f));
  drawCmdBuffers[currentFrameIndex].setScissor(
      0, vk::Rect2D(vk::Offset2D(0, 0), swapChainData->swapChainExtent));

  // --- Canvas quad ---
  drawCmdBuffers[currentFrameIndex].bindPipeline(
      vk::PipelineBindPoint::eGraphics, *pipeline);
  drawCmdBuffers[currentFrameIndex].bindDescriptorSets(
      vk::PipelineBindPoint::eGraphics, *pipelineLayout, 0,
      {*descriptorSets[currentFrameIndex]}, nullptr);
  drawCmdBuffers[currentFrameIndex].bindVertexBuffers(
      0, {vertexBuffer->getBuffer()}, {0});
  drawCmdBuffers[currentFrameIndex].bindIndexBuffer(indexBuffer->getBuffer(), 0,
                                                    vk::IndexType::eUint32);
  drawCmdBuffers[currentFrameIndex].drawIndexed(indexBuffer->getInstanceCount(),
                                                1, 0, 0, 0);

  // --- Fluid composite (screen-space fluid rendering, slice 1 debug view) ---
  // Fullscreen triangle sampling the offscreen fluid targets, drawn over the
  // canvas quad and before the legacy particle sprites.
  if (renderMode != RenderMode::Sprite && numParticles > 0) {
    auto& cb = drawCmdBuffers[currentFrameIndex];
    cb.bindPipeline(vk::PipelineBindPoint::eGraphics, *fluidCompositePipeline);
    cb.bindDescriptorSets(vk::PipelineBindPoint::eGraphics,
                          *fluidCompositePipelineLayout, 0,
                          {*ssfDescriptorSets[currentFrameIndex]}, nullptr);
    cb.draw(3, 1, 0, 0);
  }

  // --- Particle debug renderer ---
  if (renderMode == RenderMode::Sprite && showParticles && numParticles > 0) {
    drawCmdBuffers[currentFrameIndex].bindPipeline(
        vk::PipelineBindPoint::eGraphics, *particlePipeline);
    // reuse same set=0 descriptor (GlobalUbo)
    drawCmdBuffers[currentFrameIndex].bindDescriptorSets(
        vk::PipelineBindPoint::eGraphics, *pipelineLayout, 0,
        {*descriptorSets[currentFrameIndex]}, nullptr);
    vk::DeviceSize offset(0);
    const bool useFrozen = simPaused && !simAdvance;
    drawCmdBuffers[currentFrameIndex].bindVertexBuffers(
        0,
        (useFrozen ? frozenParticleBuffer : particleBuffers[currentFrameIndex])
            ->getBuffer(),
        offset);
    drawCmdBuffers[currentFrameIndex].draw(
        useFrozen ? frozenCount : numParticles, 1, 0, 0);
  }

  // --- Spoid markers (M5): one point per spoid via the particle pipeline ---
  if (showSpoids && !spoids.empty()) {
    uint32_t n =
        std::min<uint32_t>(static_cast<uint32_t>(spoids.size()), kMaxSpoids);
    Particle* m = static_cast<Particle*>(
        markerBuffers[currentFrameIndex]->getMappedData());
    for (uint32_t i = 0; i < n; i++) {
      m[i].pos = glm::vec4(spoids[i].pos, 1.f);
      m[i].vel = glm::vec4(0.f);      // density-debug tint reads vel.w (=0)
      m[i].predict = glm::vec4(0.f);  // unused by the renderer
      // Marker shows the spoid's paint colour (selection is shown in the UI).
      m[i].color = glm::vec4(spoids[i].color, 1.f);
    }
    drawCmdBuffers[currentFrameIndex].bindPipeline(
        vk::PipelineBindPoint::eGraphics, *markerPipeline);
    drawCmdBuffers[currentFrameIndex].bindDescriptorSets(
        vk::PipelineBindPoint::eGraphics, *pipelineLayout, 0,
        {*descriptorSets[currentFrameIndex]}, nullptr);
    vk::DeviceSize offset(0);
    drawCmdBuffers[currentFrameIndex].bindVertexBuffers(
        0, markerBuffers[currentFrameIndex]->getBuffer(), offset);
    drawCmdBuffers[currentFrameIndex].draw(n, 1, 0, 0);
  }

  // --- Tub outline: floor and rim of the box the fluid is confined to ---
  if (confineToCanvas) {
    Particle* lv = static_cast<Particle*>(
                       lineBuffers[currentFrameIndex]->getMappedData()) +
                   kChainLineVerts;
    // Same rounded rectangle as the wall collision in pbf_delta.comp.
    constexpr uint32_t kLoop = kTubLoopSegments;
    const float rc = tubCornerRadius();
    const float rim = -glm::min(confineWallHeight, kDomainHeight * 0.95f);
    auto corner = [&](uint32_t i) {
      i %= kLoop;
      const uint32_t quarter = i / (kLoop / 4);
      const float a =
          glm::half_pi<float>() *
          (static_cast<float>(quarter) + static_cast<float>(i % (kLoop / 4)) /
                                             static_cast<float>(kLoop / 4 - 1));
      const float c = kDomainHalf - rc;
      const glm::vec2 centre((quarter == 0 || quarter == 3) ? c : -c,
                             quarter < 2 ? c : -c);
      return centre + rc * glm::vec2(std::cos(a), std::sin(a));
    };
    uint32_t vc = 0;
    auto addLine = [&](const glm::vec2& a, float ya, const glm::vec2& b,
                       float yb) {
      lv[vc].pos = glm::vec4(a.x, ya, a.y, 1.f);
      lv[vc + 1].pos = glm::vec4(b.x, yb, b.y, 1.f);
      lv[vc].color = lv[vc + 1].color = glm::vec4(0.15f, 0.15f, 0.18f, 1.f);
      vc += 2;
    };
    for (uint32_t i = 0; i < kLoop; i++) {
      addLine(corner(i), 0.f, corner(i + 1), 0.f);
      addLine(corner(i), rim, corner(i + 1), rim);
      if (i % (kLoop / 4) == 0 || i % (kLoop / 4) == kLoop / 4 - 1)
        addLine(corner(i), 0.f, corner(i), rim);
    }
    auto& cb = drawCmdBuffers[currentFrameIndex];
    cb.bindPipeline(vk::PipelineBindPoint::eGraphics, *linePipeline);
    cb.setLineWidth(wideLinesEnabled ? 2.f : 1.f);
    cb.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *pipelineLayout, 0,
                          {*descriptorSets[currentFrameIndex]}, nullptr);
    cb.bindVertexBuffers(0, lineBuffers[currentFrameIndex]->getBuffer(), {0});
    cb.draw(vc, 1, kChainLineVerts, 0);
  }

  // --- Phase 2: pendulum chain (links + joints) ---
  if (showChain && spoidControlMode == SpoidControlMode::Pendulum &&
      !pendulumChains.empty()) {
    const PendulumChain& c = pendulumChains[0];
    const uint32_t nodeCount = std::min<uint32_t>(
        static_cast<uint32_t>(c.nodes.size()), kMaxChainNodes);
    if (nodeCount >= 2) {
      // joints
      Particle* jm = static_cast<Particle*>(
          jointMarkerBuffers[currentFrameIndex]->getMappedData());
      for (uint32_t i = 0; i < nodeCount; i++) {
        jm[i].pos = glm::vec4(c.nodes[i].pos, 1.f);
        jm[i].vel = glm::vec4(0.f);
        jm[i].predict = glm::vec4(0.f);
        jm[i].color = glm::vec4(0.9f, 0.9f, 0.2f, 1.f);  // joint = yellow
      }
      // Blackburn: the second fixed anchor B is not a chain node, so add it as
      // an extra joint marker after the nodes.
      uint32_t jointCount = nodeCount;
      if (c.blackburn && jointCount < kMaxChainNodes) {
        jm[jointCount].pos = glm::vec4(c.pivotB, 1.f);
        jm[jointCount].vel = glm::vec4(0.f);
        jm[jointCount].predict = glm::vec4(0.f);
        jm[jointCount].color = glm::vec4(0.9f, 0.9f, 0.2f, 1.f);
        jointCount++;
      }
      // links: two verts per segment (node i-1 -> node i)
      Particle* lv = static_cast<Particle*>(
          lineBuffers[currentFrameIndex]->getMappedData());
      const uint32_t links = nodeCount - 1;
      for (uint32_t i = 0; i < links; i++) {
        lv[2 * i].pos = glm::vec4(c.nodes[i].pos, 1.f);
        lv[2 * i].color = glm::vec4(0.7f, 0.7f, 0.7f, 1.f);  // string = grey
        lv[2 * i + 1].pos = glm::vec4(c.nodes[i + 1].pos, 1.f);
        lv[2 * i + 1].color = glm::vec4(0.7f, 0.7f, 0.7f, 1.f);
      }
      // spoid arms: a line from each spoid's attach node to its emission point
      // (the offset spoid position), drawn in the spoid's colour like a link.
      uint32_t vc = links * 2;
      const uint32_t lineCap = kChainLineVerts;
      for (const Spoid& s : spoids) {
        if (vc + 2 > lineCap) break;
        int ni =
            (s.nodeIndex < 0) ? static_cast<int>(nodeCount) - 1 : s.nodeIndex;
        ni = std::max(1, std::min(ni, static_cast<int>(nodeCount) - 1));
        lv[vc].pos = glm::vec4(c.nodes[ni].pos, 1.f);
        lv[vc].color = glm::vec4(glm::vec3(s.color), 1.f);
        lv[vc + 1].pos = glm::vec4(s.pos, 1.f);
        lv[vc + 1].color = glm::vec4(glm::vec3(s.color), 1.f);
        vc += 2;
      }
      // Blackburn: the second upper string, anchor B -> junction (node[1]).
      if (c.blackburn && nodeCount >= 2 && vc + 2 <= lineCap) {
        lv[vc].pos = glm::vec4(c.pivotB, 1.f);
        lv[vc].color = glm::vec4(0.7f, 0.7f, 0.7f, 1.f);
        lv[vc + 1].pos = glm::vec4(c.nodes[1].pos, 1.f);
        lv[vc + 1].color = glm::vec4(0.7f, 0.7f, 0.7f, 1.f);
        vc += 2;
      }
      vk::DeviceSize off(0);
      // lines (chain links + spoid arms)
      drawCmdBuffers[currentFrameIndex].bindPipeline(
          vk::PipelineBindPoint::eGraphics, *linePipeline);
      // eLineWidth is dynamic; clamp to 1 when wideLines is unsupported.
      drawCmdBuffers[currentFrameIndex].setLineWidth(
          wideLinesEnabled ? std::max(1.f, chainLineWidth) : 1.f);
      drawCmdBuffers[currentFrameIndex].bindDescriptorSets(
          vk::PipelineBindPoint::eGraphics, *pipelineLayout, 0,
          {*descriptorSets[currentFrameIndex]}, nullptr);
      drawCmdBuffers[currentFrameIndex].bindVertexBuffers(
          0, lineBuffers[currentFrameIndex]->getBuffer(), off);
      drawCmdBuffers[currentFrameIndex].draw(vc, 1, 0, 0);
      // joints (marker pipeline)
      drawCmdBuffers[currentFrameIndex].bindPipeline(
          vk::PipelineBindPoint::eGraphics, *markerPipeline);
      drawCmdBuffers[currentFrameIndex].bindVertexBuffers(
          0, jointMarkerBuffers[currentFrameIndex]->getBuffer(), off);
      drawCmdBuffers[currentFrameIndex].draw(jointCount, 1, 0, 0);
    }
  }

  // ImGui overlay
  drawUI(drawCmdBuffers[currentFrameIndex]);

  drawCmdBuffers[currentFrameIndex].endRenderPass();
  stampGpu(drawCmdBuffers[currentFrameIndex], kStampDrawEnd);

  // Debug readback copy (outside the render pass; buffer still owned by
  // graphics). The graphics submit's completion semaphore is waited on by the
  // next compute submit, so the copy finishes before compute overwrites.
  recordParticleReadbackCopy();
  recordFrozenCapture();

  // Release barrier graphics -> compute (if different queue families)
  // Mirrors particle.cpp:1487-1504
  if (graphics.queueFamilyIndex != compute.queueFamilyIndex) {
    vk::BufferMemoryBarrier bufBarrier(
        vk::AccessFlagBits::eVertexAttributeRead, vk::AccessFlags{},
        graphics.queueFamilyIndex, compute.queueFamilyIndex,
        particleBuffers[currentFrameIndex]->getBuffer(), 0ull,
        particleBuffers[currentFrameIndex]->getBufferSize());

    drawCmdBuffers[currentFrameIndex].pipelineBarrier(
        vk::PipelineStageFlagBits::eVertexInput,
        vk::PipelineStageFlagBits::eBottomOfPipe, vk::DependencyFlags{},
        nullptr, bufBarrier, nullptr);
  }

  drawCmdBuffers[currentFrameIndex].end();
}

void VgeExample::viewChanged() {
  camera.setAspectRatio(static_cast<float>(width) / static_cast<float>(height));
  // NOTE: UBO update deferred to render() to use correct frame index.
}

// ---------------------------------------------------------------------------
// ImGui panel
// ---------------------------------------------------------------------------
void VgeExample::onUpdateUIOverlay() {
  if (!ImGui::CollapsingHeader("Paint Splatter",
                               ImGuiTreeNodeFlags_DefaultOpen))
    return;

  // --- always visible: scene and playback ---
  if (ImGui::Combo("preset", &presetUi, kPresetNames,
                   static_cast<int>(std::size(kPresetNames))))
    pendingPreset = presetUi;
  if (uiOverlay->button("Restart")) restartRequested = true;
  ImGui::SameLine();
  if (uiOverlay->button("Reset values")) pendingPreset = presetUi;
  ImGui::SameLine();
  if (uiOverlay->button("Clear canvas")) clearCanvasRequested = true;
  if (uiOverlay->button(
          (cameraAnim.locked || (cameraAnim.active && cameraAnim.toTop))
              ? "Free camera"
              : "Top view"))
    startTopViewAnim();
  ImGui::SameLine();
  if (uiOverlay->button("Save PNG")) saveRequested = true;
  if (!saveStatus.empty()) ImGui::TextWrapped("%s", saveStatus.c_str());
  ImGui::Checkbox("Pause", &simPaused);
  if (simPaused) {
    ImGui::SameLine();
    if (ImGui::Button("Step")) simStepOnce = true;
  }
  ImGui::DragFloat("time scale", &timeScale, 0.02f, 0.05f, 8.f, "%.2f");
  ImGui::Text("Particles: %u   GPU sim: %.1f ms", liveCountDisplay, gpuMs.sim);
  if (poolFull)
    ImGui::TextColored(ImVec4(1.f, 0.4f, 0.3f, 1.f),
                       "particle pool full - drop rejected");

  // --- the liquid itself ---
  if (ImGui::CollapsingHeader("Paint", ImGuiTreeNodeFlags_DefaultOpen)) {
    if (ImGui::Combo(
            "kind", &paintKind,
            [](void*, int i, const char** text) {
              *text = kPaintKinds[i].name;
              return true;
            },
            nullptr, static_cast<int>(std::size(kPaintKinds))))
      applyPaintKind();
    if (ImGui::IsItemHovered())
      ImGui::SetTooltip(
          "Sets transparency, concentration, viscosity, drying and gloss.");
    ImGui::DragFloat("viscosity", &xsphC, 0.005f, 0.f, 1.f, "%.3f");
    ImGui::DragFloat("surface tension", &surfaceTension, 0.01f, 0.f, 5.f,
                     "%.2f");
    ImGui::DragFloat("cohesion", &cohesionFloor, 0.005f, 0.f, 1.f, "%.3f");
    ImGui::DragFloat("floor friction (/s)", &floorFriction, 1.f, 0.f, 500.f,
                     "%.0f");
    ImGui::DragFloat("dry rate (/s)", &dryRate, 0.02f, 0.f, 10.f, "%.2f");
    ImGui::DragFloat("colour diffusion (/s)", &colorDiffusion, 0.02f, 0.f, 20.f,
                     "%.2f");
    ImGui::DragFloat("gravity", &gravity, 0.05f, 0.f, 30.f, "%.2f");
  }

  // --- how it is poured ---
  if (ImGui::CollapsingHeader("Pouring", ImGuiTreeNodeFlags_DefaultOpen)) {
    ImGui::Checkbox("continuous stream", &streamMode);
    if (streamMode) {
      ImGui::DragFloat("stream rate (/s)", &streamRate, 20.f, 0.f, 20000.f,
                       "%.0f");
      ImGui::Checkbox("flow follows the swing", &flowFromDynamics);
      if (flowFromDynamics)
        ImGui::DragFloat("flow gain", &flowGain, 0.02f, 0.f, 5.f, "%.2f");
      ImGui::Checkbox("inherit nozzle velocity", &inheritNozzleVelocity);
      ImGui::DragFloat("mass drain rate", &massDrainRate, 1.0e-5f, 0.f, 1.0e-2f,
                       "%.5f");
    } else {
      ImGui::Checkbox("drop automatically", &autoEmit);
      if (autoEmit)
        ImGui::DragFloat("interval (s)", &autoEmitInterval, 0.01f, 0.05f, 5.f,
                         "%.2f");
    }
    int modeI = static_cast<int>(spoidControlMode);
    if (ImGui::RadioButton("keyboard", &modeI, 0))
      setSpoidControlMode(SpoidControlMode::Keyboard);
    ImGui::SameLine();
    if (ImGui::RadioButton("pendulum", &modeI, 1))
      setSpoidControlMode(SpoidControlMode::Pendulum);
    if (spoidControlMode == SpoidControlMode::Keyboard)
      ImGui::TextDisabled("IJKL move, U/O height, Space drop");
  }

  if (ImGui::CollapsingHeader("Spoids")) {
    // Edit mode: a single radio toggles "edit ALL spoids" -- param edits
    // below then apply to every spoid at once (per-spoid radios edit just
    // one).
    if (ImGui::RadioButton("edit ALL spoids", editAllSpoids)) {
      editAllSpoids = true;
    }

    for (int i = 0; i < static_cast<int>(spoids.size()); i++) {
      ImGui::PushID(i);
      ImGui::Checkbox("##sel", &spoids[i].selected);
      ImGui::SameLine();
      if (ImGui::RadioButton("edit", !editAllSpoids && selectedSpoidUi == i)) {
        editAllSpoids = false;
        selectedSpoidUi = i;
      }
      ImGui::SameLine();
      ImGui::Text("#%d (%.2f, %.2f, %.2f)", i, spoids[i].pos.x, spoids[i].pos.y,
                  spoids[i].pos.z);
      ImGui::PopID();
    }

    if (uiOverlay->button("+ Add spoid") && spoids.size() < kMaxSpoids) {
      // Inherit the currently-edited spoid's params (amount, holeRadius, ...)
      // so a freshly added spoid matches your latest tuning; only the colour
      // is assigned fresh from the palette.
      Spoid s = (selectedSpoidUi >= 0 &&
                 selectedSpoidUi < static_cast<int>(spoids.size()))
                    ? spoids[selectedSpoidUi]
                    : Spoid{};
      s.color = spoidPalette(static_cast<int>(spoids.size()));
      s.selected = true;
      spoids.push_back(s);
      // Re-spread all spoids evenly on a circle in the X-Z plane (+ reset y).
      arrangeSpoidsCircle();
    }
    if (uiOverlay->button("- Remove spoid") && spoids.size() > 1) {
      spoids.pop_back();
      if (selectedSpoidUi >= static_cast<int>(spoids.size())) {
        selectedSpoidUi = static_cast<int>(spoids.size()) - 1;
      }
      arrangeSpoidsCircle();
    }
    // Initial-layout ring radius (fraction of half-domain). Dragging it
    // re-runs the circular arrangement so the spoids re-spread (and re-level)
    // live.
    if (ImGui::DragFloat("arrange radius (xhalf)", &spoidArrangeRadiusFrac,
                         0.005f, 0.f, 1.5f, "%.3f"))
      arrangeSpoidsCircle();

    if (selectedSpoidUi >= 0 &&
        selectedSpoidUi < static_cast<int>(spoids.size())) {
      Spoid& s = spoids[selectedSpoidUi];
      ImGui::Separator();
      ImGui::Text(
          editAllSpoids ? "Editing ALL spoids (via #%d)" : "Editing spoid #%d",
          selectedSpoidUi);
      // In "edit ALL" mode a changed field is copied to every spoid; only that
      // field, so the others keep their own values.
      auto edited = [&](bool changed, auto Spoid::* field) {
        if (changed && editAllSpoids)
          for (Spoid& o : spoids) o.*field = s.*field;
      };
      edited(ImGui::DragFloat("hole radius", &s.holeRadius, 0.0005f, 0.001f,
                              0.5f, "%.4f"),
             &Spoid::holeRadius);
      edited(ImGui::DragFloat("speed", &s.emissionVelocity, 0.02f, 0.f, 8.f,
                              "%.2f"),
             &Spoid::emissionVelocity);
      if (!streamMode)
        edited(ImGui::DragInt("amount per drop", &s.amount, 1.f, 0, 2000),
               &Spoid::amount);
      edited(ImGui::DragFloat("concentration", &s.concentration, 0.005f, 0.f,
                              1.f, "%.3f"),
             &Spoid::concentration);
      if (ImGui::IsItemHovered())
        ImGui::SetTooltip(
            "Pigment in the liquid. Watery paint is pale, lets what is below\n"
            "through and hardly tints a stronger one. For new paint.");
      // Hue, saturation and value suit paint better than RGB. Only the default:
      // a right click on the colour still offers the others.
      static const bool hsv = [] {
        ImGui::SetColorEditOptions(
            ImGuiColorEditFlags_DisplayHSV | ImGuiColorEditFlags_Uint8 |
            ImGuiColorEditFlags_InputRGB | ImGuiColorEditFlags_PickerHueWheel);
        return true;
      }();
      (void)hsv;
      edited(ImGui::ColorEdit3("color", &s.color.x), &Spoid::color);
      if (spoidControlMode == SpoidControlMode::Pendulum) {
        edited(
            ImGui::DragFloat("offset r", &s.offsetR, 0.005f, 0.f, 1.f, "%.3f"),
            &Spoid::offsetR);
        edited(ImGui::DragFloat("offset angle0 (rad)", &s.offsetAngle0, 0.01f,
                                0.f, 6.28f, "%.2f"),
               &Spoid::offsetAngle0);
        edited(ImGui::DragFloat("offset omega (rad/s)", &s.offsetOmega, 0.02f,
                                -20.f, 20.f, "%.2f"),
               &Spoid::offsetOmega);
      }
      if (massDrainRate > 0.f) {
        ImGui::Text("paint left: %.0f %%", 100.f * s.paintMass);
        if (uiOverlay->button("refill paint"))
          for (Spoid& o : spoids)
            if (editAllSpoids || &o == &s) o.paintMass = 1.f;
      }
    }
  }

  if (spoidControlMode == SpoidControlMode::Pendulum &&
      !pendulumChains.empty() && ImGui::CollapsingHeader("Pendulum")) {
    PendulumChain& c = pendulumChains[0];
    bool rebuild = false;
    // Blackburn (Lissajous) pendulum: two anchors + triangulated junction.
    if (ImGui::Checkbox("Blackburn (Lissajous)", &c.blackburn)) {
      rebuild = true;
      // entering Blackburn: make sure BOTH perpendicular axes are kicked so
      // a Lissajous (not a 1D line) appears immediately.
      if (c.blackburn && c.initSpeedRadial == 0.f) c.initSpeedRadial = 1.5f;
    }
    if (c.blackburn) {
      rebuild |=
          ImGui::DragFloat("anchor sep", &c.anchorSep, 0.01f, 0.f, 3.f, "%.2f");
      rebuild |=
          ImGui::DragFloat("V depth (h)", &c.vDepth, 0.01f, 0.05f, 3.f, "%.2f");
      rebuild |= ImGui::DragFloat("lower len (L)", &c.lowerLen, 0.01f, 0.05f,
                                  3.f, "%.2f");
      const float ratio =
          std::sqrt((c.vDepth + c.lowerLen) / std::max(c.lowerLen, 1e-3f));
      ImGui::Text("freq ratio fx:fz ~ %.2f : 1 (set L,h for n:m)", ratio);
    } else {
      rebuild |= ImGui::DragInt("links (n)", &c.numLinks, 0.1f, 1,
                                static_cast<int>(kMaxChainNodes) - 1);
      rebuild |= ImGui::DragFloat("total length", &c.totalLength, 0.01f, 0.1f,
                                  2.8f, "%.2f");
    }
    rebuild |= ImGui::DragFloat3("pivot", &c.pivot.x, 0.01f);
    if (!c.blackburn) {
      rebuild |= ImGui::DragFloat("init theta (rad)", &c.initTheta, 0.01f, 0.f,
                                  3.14f, "%.2f");
      rebuild |= ImGui::DragFloat("init phi (rad)", &c.initPhi, 0.01f, 0.f,
                                  6.28f, "%.2f");
    }
    rebuild |= ImGui::DragFloat(
        c.blackburn ? "init speed X (fast)" : "init speed radial",
        &c.initSpeedRadial, 0.01f, -10.f, 10.f, "%.2f");
    rebuild |= ImGui::DragFloat(
        c.blackburn ? "init speed Z (slow)" : "init speed tangential",
        &c.initSpeedTangential, 0.01f, -10.f, 10.f, "%.2f");
    // finer steps + more decimals: small damping changes are visible.
    ImGui::DragFloat("air damping (/s)", &c.airDamping, 0.0002f, 0.f, 5.f,
                     "%.4f");
    // per-node mass (mass<=0 => pinned). Resize to numLinks lazily.
    if (static_cast<int>(c.bobMass.size()) != c.numLinks) {
      c.bobMass.assign(std::max(1, c.numLinks), 1.0f);
    }
    for (int i = 0; c.numLinks > 1 && i < static_cast<int>(c.bobMass.size());
         i++) {
      char lbl[32];
      std::snprintf(lbl, sizeof(lbl), "bob %d mass (<=0 pin)", i + 1);
      rebuild |= ImGui::DragFloat(lbl, &c.bobMass[i], 0.02f, 0.f, 10.f, "%.2f");
    }
    if (uiOverlay->button("reset pendulum") || rebuild) {
      resetPendulum();
      for (Spoid& s : spoids) s.offsetPhase = s.offsetAngle0;
    }
  }

  if (ImGui::CollapsingHeader("Canvas and tub")) {
    ImGui::Checkbox("tub walls", &confineToCanvas);
    if (confineToCanvas) {
      ImGui::DragFloat("wall height", &confineWallHeight, 0.01f, 0.f,
                       kDomainHeight, "%.3f");
      ImGui::Checkbox("stop pouring when full", &stopWhenFull);
      ImGui::Text("tub fill: %.0f %%", 100.f * tubFill());
    }
    // These two change the start of the scene.
    ImGui::DragFloat("world scale", &worldScale, 0.01f, 0.01f, kMaxWorldScale,
                     "%.3f");
    ImGui::DragFloat("wet film depth", &filmDepth, 0.002f, 0.f, 0.3f, "%.3f");
    ImGui::TextDisabled("%s", worldScale != appliedWorldScale
                                  ? "press Restart to apply the new scale"
                                  : "scale and film apply on Restart");
    ImGui::DragFloat("paint per particle", &depositStrength, 0.005f, 0.f, 2.f,
                     "%.3f");
    ImGui::DragFloat("stamp radius", &depositRadius, 0.001f, 0.005f, 0.14f,
                     "%.3f");
    // The accumulators hold units of the current model, so switching clears.
    if (ImGui::Combo("mix mode", &mixMode,
                     "Additive (RGB average)\0Subtractive (glazing)\0"
                     "Kubelka-Munk (pigment)\0"))
      clearCanvasRequested = true;
    if (mixMode == 1)
      ImGui::DragFloat("max density", &maxDensity, 0.05f, 0.5f, 32.f, "%.2f");
    ImGui::SliderFloat("transparency", &transparency, 0.f, 1.f, "%.2f");
    if (ImGui::IsItemHovered())
      ImGui::SetTooltip(
          "Of the liquid and of the dry paint.\n"
          "0: hides what is below; 1: barely tints it.");
    ImGui::SliderFloat("relief", &relief, 0.f, 2.f, "%.2f");
    if (ImGui::IsItemHovered())
      ImGui::SetTooltip(
          "Thickness of the dry paint, seen by its light and shadow.\n"
          "0: flat; 0.5: half has evaporated; 1: as poured.");
    ImGui::SliderFloat("dark rim", &rim, 0.f, 2.f, "%.2f");
    if (ImGui::IsItemHovered())
      ImGui::SetTooltip("Pigment that gathers at the edge, as in watercolour.");
    ImGui::DragFloat("coverage", &coverageK, 0.02f, 0.05f, 20.f, "%.2f");
    if (mixMode == 2) {
      ImGui::SliderFloat("pigment strength", &mixStrengthUi, 0.2f, 1.f, "%.2f");
      if (ImGui::IsItemHovered())
        ImGui::SetTooltip(
            "How much pigments darken each other when mixed.\n"
            "1: realistic, dull mixtures; lower: more colourful.\n"
            "Clears the canvas.");
      if (ImGui::IsItemDeactivatedAfterEdit()) {
        mixStrength = mixStrengthUi;
        clearCanvasRequested = true;
      }
      ImGui::DragFloat("darkest pigment", &ksFloor, 0.002f, 0.02f, 0.4f,
                       "%.3f");
    }
    // 0: strokes mix forever; higher: older paint sets and gets covered.
    ImGui::DragFloat("paint set rate", &paintSetRate, 0.02f, 0.f, 10.f, "%.2f");
  }

  if (ImGui::CollapsingHeader("Look")) {
    ImGui::Checkbox("water instead of paint", &fluidWaterMode);
    ImGui::DragFloat("gloss of wet paint", &wetGloss, 0.01f, 0.f, 2.f, "%.2f");
    ImGui::DragFloat("gloss sharpness", &fluidSpecPower, 1.f, 1.f, 256.f,
                     "%.0f");
    ImGui::DragFloat("gloss strength", &fluidSpecStrength, 0.01f, 0.f, 4.f);
    ImGui::DragFloat("ambient", &fluidAmbient, 0.01f, 0.f, 1.f);
    ImGui::DragFloat("diffuse wrap", &fluidDiffuseWrap, 0.01f, 0.f, 1.f,
                     "%.2f");
    ImGui::DragFloat3("light dir", &fluidLightDir.x, 0.01f, -1.f, 1.f);
    ImGui::DragFloat("thickness", &fluidThicknessScale, 0.05f, 0.f, 32.f);
    ImGui::DragFloat("smoothing radius", &fluidBlurWorldRadius, 0.001f, 0.f,
                     0.3f, "%.3f");
    ImGui::Checkbox("show liquid", &showParticles);
    ImGui::Checkbox("show spoids", &showSpoids);
    ImGui::Checkbox("show pendulum", &showChain);
  }

  if (ImGui::CollapsingHeader("Solver and debug")) {
    ImGui::Combo("timestep", reinterpret_cast<int*>(&timestepMode),
                 "real time\0fixed (repeatable)\0");
    if (timestepMode == TimestepMode::Fixed)
      ImGui::TextDisabled("%.4f s per frame, whatever the fps",
                          substepDt() * static_cast<float>(frameSubsteps));
    ImGui::DragInt("substeps per 1/120 s", &substeps, 0.1f, 1, 16);
    ImGui::DragInt("solver iterations", &solverIters, 0.1f, 1, 6);
    ImGui::DragFloat("softness (epsCFM)", &epsCFM, 10.f, 1.f, 1.0e6f, "%.0f",
                     ImGuiSliderFlags_Logarithmic);
    ImGui::DragFloat("air drag (/s)", &velDamp, 0.02f, 0.f, 20.f, "%.2f");

    int rm = static_cast<int>(renderMode);
    if (ImGui::Combo("render mode", &rm,
                     "Sprites (debug)\0Depth (debug)\0Fluid\0"))
      renderMode = static_cast<RenderMode>(rm);
    ImGui::Checkbox("show normals", &fluidDebugNormals);
    ImGui::Checkbox("sprites by density", &colorByDensity);

    ImGui::Text("GPU sim %.2f ms (%d substeps), surface %.2f", gpuMs.sim,
                gpuMs.substeps, gpuMs.surface);
    ImGui::Text(" substep: grid %.2f, solve %.2f, finalize %.2f", gpuMs.grid,
                gpuMs.solve, gpuMs.finalize);
    ImGui::Text(" draw: canvas %.2f, splats %.2f, blur %.2f, rest %.2f",
                gpuMs.canvas, gpuMs.splats, gpuMs.blur, gpuMs.composite);
    ImGui::Text(" particle bound %u / %u", numParticles, kMaxParticles);
  }
}

}  // namespace vge

VULKAN_EXAMPLE_MAIN()
