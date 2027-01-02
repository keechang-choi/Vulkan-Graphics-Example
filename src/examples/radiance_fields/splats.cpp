#include "splats.hpp"

#include "vgeu_gaussians.hpp"

// std
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>

namespace vge {

namespace {

// As in gaussians.slang
constexpr int kCoefficients = 9;
constexpr int kNumbers = 11 + 3 * kCoefficients;
constexpr int kScreen = 9;
constexpr int kSize = 3, kRotation = 6, kOpacity = 10, kColor = 11;
constexpr int kSplatBytes = 48;
constexpr int kDepth = 7;  // of the numbers of a splat
constexpr glm::vec3 kLow{-2.9f, -1.95f, -2.2f}, kHigh{2.9f, 0.35f, 2.2f};

constexpr int kKeyBits = 28;
constexpr int kMostPairs = 1 << 21;
constexpr int kMostTiles = 1 << 15;
constexpr int kGroup = 64, kTile = 16;

constexpr int kRelocateEvery = 100;  // steps
constexpr float kDead = 0.005f;      // opacity

using Stage = vk::PipelineStageFlagBits;
using Access = vk::AccessFlagBits;
using Usage = vk::BufferUsageFlagBits;

float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
float inverseSigmoid(float y) { return std::log(y / (1.f - y)); }

// Several Gaussians at one place that look like the one that was there:
// opacity and size of each, from how many there are.
struct Share {
  float opacity, scale;
};
Share shareOf(float opacity, int parts) {
  // In the middle: 1 - (1 - a)^n is the old opacity.
  const double a = 1.0 - std::pow(1.0 - opacity, 1.0 / parts);
  // Over the whole picture: the sum over all pixels stays the same. The
  // integral of 1 - (1 - a g)^n, where the integral of g^k is 1 / k of that of
  // g, by the binomial theorem.
  double sum = 0.0, term = 1.0;
  for (int k = 1; k <= parts; k++) {
    term *= -a * (parts - k + 1) / k;  // binomial(n, k) (-a)^k
    sum -= term / k;
  }
  return {static_cast<float>(a), static_cast<float>(std::sqrt(opacity / sum))};
}

}  // namespace

SplatField::SplatField(const FieldContext& context, const FieldSettings& wanted)
    : Field(context, wanted),
      gaussians(wanted.gaussians),
      pairs(kMostPairs),
      random(static_cast<uint32_t>(wanted.seed) + 100u) {
  if (settings.rate <= 0.f) settings.rate = 1.f;
  const vk::raii::Device& device = context.device;
  const std::vector<float> start = initialNumbers();
  count_ = static_cast<int>(start.size());
  parameters = createBuffer(start);
  gradients = createBuffer(
      std::vector<float>(static_cast<size_t>(gaussians) * kScreen));
  moments = createBuffer(std::vector<float>(2 * start.size()));
  const auto create = [&](vk::DeviceSize size) {
    return vgeu::createDeviceBuffer(
        context.allocator, size,
        Usage::eStorageBuffer | Usage::eTransferSrc | Usage::eTransferDst);
  };
  splats = create(static_cast<vk::DeviceSize>(gaussians) * kSplatBytes);
  tiles = create(kMostTiles * 8);
  used = create(8);
  order = create(static_cast<vk::DeviceSize>(gaussians) * 4);
  canvas = create(settings.structure > 0.f
                      ? 64 * static_cast<vk::DeviceSize>(context.photos.size) *
                            static_cast<vk::DeviceSize>(context.photos.size)
                      : 64);
  sort =
      std::make_unique<vgeu::GpuSort>(device, context.allocator, context.cache,
                                      context.glslShaders, kMostPairs);
  pairsOfFrame.assign(context.framesInFlight, kMostPairs);
  tilesOfPhoto = (context.photos.size + kTile - 1) / kTile;
  tilesOfPhoto *= tilesOfPhoto;
  createErrors(tilesOfPhoto * context.photos.testCount);

  table = std::make_unique<vgeu::DescriptorTable>(
      device,
      std::vector<vgeu::Binding>(16, {vk::DescriptorType::eStorageBuffer,
                                      vk::ShaderStageFlagBits::eCompute}),
      context.framesInFlight);
  // Only for the driver, whose layout has a type that is not const
  const auto info = [](const vgeu::VgeuBuffer& buffer) {
    return vk::DescriptorBufferInfo(buffer.getBuffer(), 0, VK_WHOLE_SIZE);
  };
  table->writeAll(0, info(context.photoBuffer));
  table->writeAll(2, info(*parameters));
  table->writeAll(3, info(*gradients));
  table->writeAll(4, info(*moments));
  table->writeAll(5, info(*splats));
  table->writeAll(6, info(sort->keys()));
  table->writeAll(7, info(sort->values()));
  table->writeAll(8, info(sort->sortedKeys(kKeyBits)));
  table->writeAll(9, info(sort->sortedValues(kKeyBits)));
  table->writeAll(10, info(*tiles));
  table->writeAll(13, info(*used));
  table->writeAll(14, info(*order));
  table->writeAll(15, info(*canvas));
  const size_t cameraCount = context.photos.cameras.size();
  for (uint32_t i = 0; i < context.framesInFlight; i++) {
    cameras.push_back(vgeu::createMappedBuffer(
        context.allocator, (cameraCount + 1) * sizeof(PhotoCamera),
        Usage::eStorageBuffer));
    std::memcpy(cameras[i]->getMappedData(), context.photos.cameras.data(),
                cameraCount * sizeof(PhotoCamera));
    usedCopies.push_back(std::make_unique<vgeu::VgeuBuffer>(
        context.allocator, 8, 1, Usage::eTransferDst, VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT));
    std::memset(usedCopies[i]->getMappedData(), 0, 8);
    table->write(i, 1, info(*cameras[i]));
    table->write(i, 12, info(*errors[i]));
  }

  layout = vgeu::createPipelineLayout(
      device, {table->layout()},
      {{vk::ShaderStageFlagBits::eCompute, 0, sizeof(Constants)}});
  const auto compute = [&](const char* name) {
    return vgeu::createComputePipeline(
        device, context.cache, context.shaders + "splat_" + name + ".comp.spv",
        *layout);
  };
  pipelines.clear = compute("clear");
  pipelines.project = compute("project");
  pipelines.ranges = compute("ranges");
  pipelines.draw = compute("draw");
  pipelines.measure = compute("measure");
  pipelines.backward = compute("backward");
  pipelines.adam = compute("adam");
  pipelines.derive = compute("derive");
  pipelines.canvas = compute("canvas");
  pipelines.windows = compute("windows");
}

// Gray, almost transparent balls anywhere: nothing about the scene is known.
std::vector<float> SplatField::initialNumbers() const {
  vgeu::Random numbers(static_cast<uint32_t>(settings.seed));
  const glm::vec3 size = kHigh - kLow;
  const float distance =
      std::cbrt(size.x * size.y * size.z / static_cast<float>(gaussians));
  std::vector<float> start(static_cast<size_t>(gaussians) * kNumbers);
  for (size_t i = 0; i < start.size(); i += kNumbers) {
    for (int k = 0; k < 3; k++)
      start[i + k] = kLow[k] + size[k] * numbers.uniform();
    for (int k = 0; k < 3; k++) start[i + kSize + k] = std::log(distance);
    start[i + kRotation + 3] = 1.f;
    start[i + kOpacity] = inverseSigmoid(0.1f);
  }
  return start;
}

void SplatField::setImage(vgeu::VgeuBuffer& image) {
  table->writeAll(11, image.descriptorInfo());
}

void SplatField::setCamera(uint32_t frame, const PhotoCamera& camera) {
  std::memcpy(static_cast<PhotoCamera*>(cameras[frame]->getMappedData()) +
                  context.photos.cameras.size(),
              &camera, sizeof(camera));
}

SplatField::Constants SplatField::constants(int width, int height,
                                            int camera) const {
  Constants values{};
  values.count = gaussians;
  values.step = step_ + 1;
  values.width = width;
  values.height = height;
  values.camera = camera;
  values.photoSize = context.photos.size;
  values.photoCount = static_cast<int>(context.photos.cameras.size());
  values.pairs = pairs;
  const int tileCount =
      ((width + kTile - 1) / kTile) * ((height + kTile - 1) / kTile);
  int tileBits = 1;
  while ((1 << tileBits) <= tileCount) tileBits++;
  values.depthBits = kKeyBits - tileBits;
  // The colors that depend on the direction come later. Otherwise they explain
  // what is only a wrong shape.
  values.emptyBlack = settings.emptyBlack ? 1 : 0;
  values.structure = settings.structure;
  values.degree = progress() < 0.1f ? 0 : progress() < 0.2f ? 1 : 2;
  // As in the paper, for a scene of this size: a hundredth at the end
  values.positionRate =
      settings.rate * 1.6e-4f * 7.f * std::pow(0.01f, progress());
  values.rate = settings.rate;
  values.noise = 5e5f * 1.6e-4f * std::pow(0.01f, progress());
  values.opacityCost = values.scaleCost = 0.01f;
  values.seed = settings.seed;
  values.changed = -1;
  values.reach2 = 8.f;  // exp(-8 / 2) = 0.018
  values.enough = 0.001f;
  return values;
}

// ---------------------------------------------------------------------------
// Recording

void SplatField::dispatch(const vk::raii::CommandBuffer& cmd, uint32_t frame,
                          const vk::raii::Pipeline& pipeline,
                          const Constants& values, int groupsX,
                          int groupsY) const {
  cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
  cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *layout, 0,
                         (*table)[frame], nullptr);
  cmd.pushConstants<Constants>(*layout, vk::ShaderStageFlagBits::eCompute, 0,
                               values);
  cmd.dispatch(static_cast<uint32_t>(groupsX), static_cast<uint32_t>(groupsY),
               1);
  vgeu::memoryBarrier(cmd, Stage::eComputeShader, Access::eShaderWrite,
                      Stage::eComputeShader | Stage::eFragmentShader,
                      Access::eShaderRead | Access::eShaderWrite);
}

void SplatField::recordLists(const vk::raii::CommandBuffer& cmd, uint32_t frame,
                             const Constants& values) const {
  const int tileCount = ((values.width + kTile - 1) / kTile) *
                        ((values.height + kTile - 1) / kTile);
  dispatch(cmd, frame, pipelines.clear, values,
           (std::max(values.pairs, tileCount) + kGroup - 1) / kGroup);
  dispatch(cmd, frame, pipelines.project, values,
           (gaussians + kGroup - 1) / kGroup);
  sort->record(cmd, static_cast<uint32_t>(values.pairs), kKeyBits);
  dispatch(cmd, frame, pipelines.ranges, values,
           (values.pairs + kGroup - 1) / kGroup);
}

void SplatField::recordTiles(const vk::raii::CommandBuffer& cmd, uint32_t frame,
                             const vk::raii::Pipeline& pipeline,
                             const Constants& values) const {
  dispatch(cmd, frame, pipeline, values, (values.width + kTile - 1) / kTile,
           (values.height + kTile - 1) / kTile);
}

void SplatField::recordWindows(const vk::raii::CommandBuffer& cmd,
                               uint32_t frame, const Constants& values) const {
  if (values.structure <= 0.f) return;
  recordTiles(cmd, frame, pipelines.canvas, values);
  recordTiles(cmd, frame, pipelines.windows, values);
}

// How many pairs of tile and Gaussian the last lists wanted
void SplatField::recordUsed(const vk::raii::CommandBuffer& cmd,
                            uint32_t frame) const {
  vgeu::memoryBarrier(cmd, Stage::eComputeShader, Access::eShaderWrite,
                      Stage::eTransfer, Access::eTransferRead);
  cmd.copyBuffer(used->getBuffer(), usedCopies[frame]->getBuffer(),
                 vk::BufferCopy(0, 0, 8));
  vgeu::memoryBarrier(cmd, Stage::eTransfer,
                      Access::eTransferRead | Access::eTransferWrite,
                      Stage::eTransfer | Stage::eHost,
                      Access::eTransferWrite | Access::eHostRead);
  cmd.fillBuffer(used->getBuffer(), 4, 4, 0);
  vgeu::memoryBarrier(cmd, Stage::eTransfer, Access::eTransferWrite,
                      Stage::eComputeShader,
                      Access::eShaderRead | Access::eShaderWrite);
}

void SplatField::beginFrame(uint32_t frame) {
  usedCopies[frame]->invalidate();
  auto* most = static_cast<uint32_t*>(usedCopies[frame]->getMappedData());
  const uint32_t before = most[1];
  most[1] = 0;
  const int room = pairsOfFrame[frame];
  if (static_cast<int>(before) > room)
    std::cout << "Some Gaussians were left out: " << before
              << " pairs with tiles, room for " << room << std::endl;
  // Larger photos and moved Gaussians change the number at once, and the answer
  // comes some frames later.
  if (level() != lastLevel) uncertain = 4;
  lastLevel = level();
  if (uncertain > 0) {
    uncertain--;
    pairs = kMostPairs;
  } else if (before > 0) {
    // Room for views with more
    const double wanted = 1.5 * before;
    pairs = static_cast<int>(std::min(std::max(wanted, 0.95 * pairs),
                                      static_cast<double>(kMostPairs)));
    pairs = std::min((pairs + 4095) / 4096 * 4096, kMostPairs);
  }
  if (step_ > relocatedAt && step_ - relocatedAt >= kRelocateEvery &&
      step_ >= 5 * kRelocateEvery && progress() < 0.85f)
    relocate();
}

void SplatField::recordStep(const vk::raii::CommandBuffer& cmd,
                            uint32_t frame) {
  const int photo =
      std::min(static_cast<int>(random.uniform() *
                                static_cast<float>(context.photos.trainCount)),
               context.photos.trainCount - 1);
  const int size = context.photos.size >> level();
  Constants values = constants(size, size, photo);
  values.level = level();
  recordLists(cmd, frame, values);
  recordWindows(cmd, frame, values);
  recordTiles(cmd, frame, pipelines.backward, values);
  dispatch(cmd, frame, pipelines.adam, values,
           (gaussians + kGroup - 1) / kGroup);
  step_++;
  pairsOfFrame[frame] = pairs;
  recordUsed(cmd, frame);
}

void SplatField::recordPicture(const vk::raii::CommandBuffer& cmd,
                               uint32_t frame, const Picture& picture) {
  Constants values = constants(picture.width, picture.height,
                               static_cast<int>(context.photos.cameras.size()));
  values.pairs = kMostPairs;  // nothing is known about this view
  recordLists(cmd, frame, values);
  recordTiles(cmd, frame, pipelines.draw, values);
}

Field::Test SplatField::recordTest(const vk::raii::CommandBuffer& cmd,
                                   uint32_t frame, int part) {
  const int size = context.photos.size;
  Constants values = constants(size, size, context.photos.trainCount + part);
  values.pairs = kMostPairs;  // as for pictures
  recordLists(cmd, frame, values);
  recordTiles(cmd, frame, pipelines.measure, values);
  vgeu::memoryBarrier(cmd, Stage::eComputeShader, Access::eShaderWrite,
                      Stage::eHost, Access::eHostRead);
  return {tilesOfPhoto, size * size, part};
}

Field::Test SplatField::recordQuickTest(const vk::raii::CommandBuffer& cmd,
                                        uint32_t frame) {
  const int size = context.photos.size, photos = context.photos.testCount;
  for (int i = 0; i < photos; i++) {
    Constants values = constants(size, size, context.photos.trainCount + i);
    values.firstError = i * tilesOfPhoto;
    values.pairs = kMostPairs;
    recordLists(cmd, frame, values);
    recordTiles(cmd, frame, pipelines.measure, values);
  }
  vgeu::memoryBarrier(cmd, Stage::eComputeShader, Access::eShaderWrite,
                      Stage::eHost, Access::eHostRead);
  return {photos * tilesOfPhoto, photos * size * size, -1};
}

// ---------------------------------------------------------------------------
// Between the steps

// Derivatives cannot create Gaussians. Those that became invisible continue
// where others are opaque, which share what they were (Kheradmand et al. 2024).
void SplatField::relocate() {
  context.device.waitIdle();
  relocatedAt = step_;
  uncertain = 4;
  pairs = kMostPairs;
  std::vector<float> g = readBack(*parameters, static_cast<size_t>(count_));
  std::vector<float> m = readBack(*moments, 2 * static_cast<size_t>(count_));
  std::vector<int> dead;
  std::vector<double> sums(static_cast<size_t>(gaussians));
  double sum = 0.0;
  for (int i = 0; i < gaussians; i++) {
    const float opacity =
        sigmoid(g[static_cast<size_t>(i) * kNumbers + kOpacity]);
    if (opacity < kDead)
      dead.push_back(i);
    else
      sum += opacity;
    sums[static_cast<size_t>(i)] = sum;
  }
  if (dead.empty() || sum <= 0.0) return;
  // The more opaque, the more likely
  std::vector<int> source(dead.size());
  std::vector<int> parts(static_cast<size_t>(gaussians), 1);
  for (int& s : source) {
    const auto at =
        std::upper_bound(sums.begin(), sums.end(), random.uniform() * sum);
    s = static_cast<int>(
        std::min<std::ptrdiff_t>(at - sums.begin(), gaussians - 1));
    parts[static_cast<size_t>(s)]++;
  }
  const auto forget = [&](size_t i) {
    std::fill_n(m.begin() + static_cast<std::ptrdiff_t>(2 * i * kNumbers),
                2 * kNumbers, 0.f);
  };
  for (size_t i = 0; i < parts.size(); i++) {
    if (parts[i] == 1) continue;
    float* numbers = &g[i * kNumbers];
    const Share share =
        shareOf(std::min(sigmoid(numbers[kOpacity]), 0.9999f), parts[i]);
    numbers[kOpacity] = inverseSigmoid(share.opacity);
    for (int k = 0; k < 3; k++) numbers[kSize + k] += std::log(share.scale);
    forget(i);
  }
  for (size_t i = 0; i < dead.size(); i++) {
    const auto to = static_cast<size_t>(dead[i]);
    const float* from = &g[static_cast<size_t>(source[i]) * kNumbers];
    float* numbers = &g[to * kNumbers];
    std::copy_n(from, kNumbers, numbers);
    // Not at the same place, or the two would stay the same forever
    const glm::quat turn(numbers[kRotation + 3], numbers[kRotation],
                         numbers[kRotation + 1], numbers[kRotation + 2]);
    glm::vec3 move{0.f};
    for (int k = 0; k < 3; k++)
      move[k] = 0.5f * random.normal() * std::exp(numbers[kSize + k]);
    move = glm::normalize(turn) * move;
    for (int k = 0; k < 3; k++) numbers[k] += move[k];
    forget(to);
  }
  write(*parameters, g);
  write(*moments, m);
}

std::vector<Field::Part> SplatField::state() const {
  const auto numbers = static_cast<size_t>(count_);
  return {{parameters.get(), numbers}, {moments.get(), 2 * numbers}};
}

void SplatField::savePly(const std::string& path) const {
  context.device.waitIdle();
  const std::vector<float> all =
      readBack(*parameters, static_cast<size_t>(count_));
  vgeu::GaussianCloud cloud;
  for (size_t i = 0; i < all.size(); i += kNumbers) {
    const float* g = &all[i];
    vgeu::GaussianCloud::Gaussian out;
    out.position = {g[0], g[1], g[2]};
    out.opacity = sigmoid(g[kOpacity]);
    if (out.opacity < kDead) continue;
    out.scale = {std::exp(g[kSize]), std::exp(g[kSize + 1]),
                 std::exp(g[kSize + 2])};
    out.rotation = glm::normalize(glm::quat(
        g[kRotation + 3], g[kRotation], g[kRotation + 1], g[kRotation + 2]));
    for (int k = 0; k < kCoefficients; k++)
      out.harmonics[static_cast<size_t>(k)] = {
          g[kColor + 3 * k], g[kColor + 3 * k + 1], g[kColor + 3 * k + 2]};
    cloud.gaussians.push_back(out);
  }
  vgeu::saveCloud(path, cloud);
  std::cout << "saved " << cloud.gaussians.size() << " Gaussians to " << path
            << std::endl;
}

// ---------------------------------------------------------------------------

bool SplatField::checkGradients() {
  // In the middle of a training
  for (int i = 0; i < 40; i++) {
    beginFrame(0);
    submit([&](const vk::raii::CommandBuffer& cmd) {
      for (int k = 0; k < 10; k++) recordStep(cmd, 0);
    });
  }
  const int size = context.photos.size;
  Constants values = constants(size, size, 3);
  values.degree = 2;
  values.pairs = kMostPairs;
  values.absolute = 1;
  // The usual limits cut the picture off, which has no derivative.
  values.reach2 = 40.f;
  values.enough = 0.f;
  // The picture jumps where two Gaussians change their order, and those at the
  // same depth come in another order each time. The derivatives know nothing of
  // that, so here the order stays as it is now.
  submit([&](const vk::raii::CommandBuffer& cmd) {
    dispatch(cmd, 0, pipelines.project, values,
             (gaussians + kGroup - 1) / kGroup);
  });
  const std::vector<float> screen =
      readBack(*splats, static_cast<size_t>(gaussians) * kSplatBytes / 4);
  const auto depthOf = [&](int i) {
    return screen[static_cast<size_t>(i) * (kSplatBytes / 4) + kDepth];
  };
  std::vector<int> nearest(static_cast<size_t>(gaussians));
  std::iota(nearest.begin(), nearest.end(), 0);
  std::stable_sort(nearest.begin(), nearest.end(),
                   [&](int a, int b) { return depthOf(a) < depthOf(b); });
  std::vector<float> ranks(nearest.size());
  for (size_t i = 0; i < nearest.size(); i++)
    ranks[static_cast<size_t>(nearest[i])] = static_cast<float>(i);
  write(*order, ranks);
  values.fixedOrder = 1;
  submit([&](const vk::raii::CommandBuffer& cmd) {
    recordLists(cmd, 0, values);
    recordWindows(cmd, 0, values);
    recordTiles(cmd, 0, pipelines.backward, values);
    dispatch(cmd, 0, pipelines.derive, values,
             (gaussians + kGroup - 1) / kGroup);
  });
  const std::vector<float> derived =
      readBack(*moments, 2 * static_cast<size_t>(count_));
  const auto lossOfTiles = [&](int changed, float epsilon) {
    values.changed = changed;
    values.epsilon = epsilon;
    submit([&](const vk::raii::CommandBuffer& cmd) {
      recordLists(cmd, 0, values);
      recordWindows(cmd, 0, values);
      recordTiles(cmd, 0, pipelines.measure, values);
      vgeu::memoryBarrier(cmd, Stage::eComputeShader, Access::eShaderWrite,
                          Stage::eHost, Access::eHostRead);
    });
    errors[0]->invalidate();
    const auto* loss = static_cast<const float*>(errors[0]->getMappedData());
    return std::vector<float>(loss, loss + tilesOfPhoto);
  };
  // Every number is judged alone and with several changes: a wrong derivative
  // fits with none of them, and then most of the numbers fail. Not chosen are
  // Gaussians close to the camera, where the linear projection is far from the
  // real one.
  struct Kind {
    const char* name;
    int first, count;
  };
  constexpr int kChosen = 40;
  bool good = true;
  for (const Kind& kind :
       {Kind{"position", 0, 3}, Kind{"size", kSize, 3},
        Kind{"rotation", kRotation, 4}, Kind{"opacity", kOpacity, 1},
        Kind{"color", kColor, 3 * kCoefficients}}) {
    // Large derivatives more often: small ones drown in rounding errors.
    std::vector<double> sums(static_cast<size_t>(count_));
    double sum = 0.0;
    for (int i = 0; i < count_; i++) {
      const float value = derived[2 * static_cast<size_t>(i)];
      if (i % kNumbers >= kind.first &&
          i % kNumbers < kind.first + kind.count &&
          depthOf(i / kNumbers) > 1.f && std::isfinite(value))
        sum += std::abs(value);
      sums[static_cast<size_t>(i)] = sum;
    }
    if (sum == 0.0) return false;
    int right = 0;
    std::vector<double> differences;
    for (int k = 0; k < kChosen; k++) {
      const auto i =
          static_cast<int>(std::upper_bound(sums.begin(), sums.end(),
                                            0.999 * random.uniform() * sum) -
                           sums.begin());
      double best = 1e30, closest = 1e30, rounding = 0.0;
      for (const float epsilon : {1e-2f, 3e-3f, 1e-3f}) {
        const auto high = lossOfTiles(i, epsilon);
        const auto low = lossOfTiles(i, -epsilon);
        double numeric = 0.0;
        for (size_t t = 0; t < high.size(); t++)
          numeric += static_cast<double>(high[t]) - low[t];
        numeric /= 2.0 * epsilon;
        closest = std::min(
            closest, std::abs(numeric - derived[2 * static_cast<size_t>(i)]));
        // The sum of a tile is exact to 24 bits, which hides small derivatives.
        // This is as much as the largest change of the number lets through.
        if (rounding == 0.0)
          rounding = 6e-8 * *std::max_element(high.begin(), high.end()) *
                     std::sqrt(static_cast<double>(high.size())) /
                     (2.0 * epsilon);
        best = std::min(
            best, std::abs(numeric - derived[2 * static_cast<size_t>(i)]) /
                      std::max(std::abs(numeric), 1e-30));
      }
      differences.push_back(best);
      if (best < 0.02 || closest < rounding) right++;
    }
    std::sort(differences.begin(), differences.end());
    std::cout << "  " << kind.name << ": " << right << " of " << kChosen
              << " within 2%, half of them within "
              << 100.0 * differences[kChosen / 2] << "%" << std::endl;
    good = good && right >= kChosen * 9 / 10;
  }
  return good;
}

}  // namespace vge
