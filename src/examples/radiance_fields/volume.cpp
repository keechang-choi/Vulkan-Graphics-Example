#include "volume.hpp"

#include "vgeu_random.hpp"

// std
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>

namespace vge {

namespace {

// As in fields.slang
constexpr int kWidth = 64, kBands = 9, kDirection = 12, kFeatures = 48;
constexpr int kLast = 32;
constexpr int kLevels = 8, kChannels = 4, kTable = 1 << 15;
constexpr int kHidden = 48, kGridFeatures = 15;
constexpr int kCells = 96 * 40 * 72;

constexpr int kGroup = 64, kAdamGroup = 256;
constexpr int kMostRays = 32768;  // for one test
constexpr int kQuickTest = 8192;

using Stage = vk::PipelineStageFlagBits;
using Access = vk::AccessFlagBits;
using Usage = vk::BufferUsageFlagBits;

}  // namespace

VolumeField::VolumeField(const FieldContext& context,
                         const FieldSettings& wanted)
    : Field(context, wanted) {
  if (settings.rate <= 0.f) settings.rate = isGrid() ? 0.01f : 0.002f;
  const std::vector<float> start = initialNumbers();
  count_ = static_cast<int>(start.size());
  parameters = createBuffer(start);
  gradients = createBuffer(std::vector<float>(start.size()));
  moments = createBuffer(std::vector<float>(2 * start.size()));
  // Unknown: look everywhere
  occupancy = createBuffer(std::vector<float>(kCells, 0.5f));
  checked = vgeu::createMappedBuffer(context.allocator, 4096 * sizeof(int),
                                     Usage::eStorageBuffer);

  table = std::make_unique<vgeu::DescriptorTable>(
      context.device,
      std::vector<vgeu::Binding>(9, {vk::DescriptorType::eStorageBuffer,
                                     vk::ShaderStageFlagBits::eCompute}),
      context.framesInFlight);
  table->writeAll(0, context.photoBuffer.descriptorInfo());
  table->writeAll(2, parameters->descriptorInfo());
  table->writeAll(3, gradients->descriptorInfo());
  table->writeAll(4, moments->descriptorInfo());
  table->writeAll(5, occupancy->descriptorInfo());
  table->writeAll(8, checked->descriptorInfo());
  createErrors(kMostRays);
  const size_t cameraCount = context.photos.cameras.size();
  for (uint32_t i = 0; i < context.framesInFlight; i++) {
    cameras.push_back(vgeu::createMappedBuffer(
        context.allocator, (cameraCount + 1) * sizeof(PhotoCamera),
        Usage::eStorageBuffer));
    std::memcpy(cameras[i]->getMappedData(), context.photos.cameras.data(),
                cameraCount * sizeof(PhotoCamera));
    table->write(i, 1, cameras[i]->descriptorInfo());
    table->write(i, 7, errors[i]->descriptorInfo());
  }

  layout = vgeu::createPipelineLayout(
      context.device, {table->layout()},
      {{vk::ShaderStageFlagBits::eCompute, 0, sizeof(Constants)}});
  const std::string number = isGrid() ? "2" : "1";
  const auto compute = [&](const std::string& name) {
    return vgeu::createComputePipeline(context.device, context.cache,
                                       context.shaders + name + ".comp.spv",
                                       *layout);
  };
  pipelines.train = compute("train" + number);
  pipelines.adam = compute("adam");
  pipelines.occupy = compute("occupy" + number);
  pipelines.draw = compute("draw" + number);
  pipelines.measure = compute("measure" + number);
  pipelines.check = compute("check" + number);
}

std::vector<float> VolumeField::initialNumbers() const {
  std::vector<float> start;
  vgeu::Random random(static_cast<uint32_t>(settings.seed));
  const auto add = [&](float limit) {
    start.push_back((2.f * random.uniform() - 1.f) * limit);
  };
  // He et al. 2015: what goes through a layer with ReLU keeps its size.
  const auto addLayer = [&](int inputs, int outputs) {
    const float w = std::sqrt(6.f / static_cast<float>(inputs));
    const float b = 1.f / std::sqrt(static_cast<float>(inputs));
    for (int row = 0; row < outputs; row++) {
      for (int i = 0; i < inputs; i++) add(w);
      add(b);
    }
  };
  if (isGrid()) {
    for (int i = 0; i < kLevels * kTable * kChannels; i++) add(0.01f);
    addLayer(kLevels * kChannels, kHidden);
    addLayer(kHidden, kGridFeatures + 1);
    addLayer(kGridFeatures + kDirection, kLast);
  } else {
    addLayer(6 * kBands, kWidth);
    for (int i = 0; i < 3; i++) addLayer(kWidth, kWidth);
    addLayer(kWidth, kFeatures + 1);
    addLayer(kFeatures + kDirection, kLast);
  }
  addLayer(kLast, 3);
  return start;
}

void VolumeField::setImage(vgeu::VgeuBuffer& image) {
  table->writeAll(6, image.descriptorInfo());
}

void VolumeField::setCamera(uint32_t frame, const PhotoCamera& camera) {
  std::memcpy(static_cast<PhotoCamera*>(cameras[frame]->getMappedData()) +
                  context.photos.cameras.size(),
              &camera, sizeof(camera));
}

VolumeField::Constants VolumeField::constants() const {
  Constants values{};
  values.count = count_;
  values.step = step_ + 1;
  values.rays = settings.rays;
  // Slowly at the very start, and a thirtieth at the end
  values.rate = settings.rate * std::pow(1.f / 30.f, progress()) *
                std::min(static_cast<float>(step_ + 1) / 200.f, 1.f);
  values.photoSize = context.photos.size;
  values.level = level();
  values.trainCount = context.photos.trainCount;
  values.testCount = context.photos.testCount;
  values.seed = settings.seed;
  values.fogCost = settings.fogCost;
  return values;
}

void VolumeField::dispatch(const vk::raii::CommandBuffer& cmd, uint32_t frame,
                           const vk::raii::Pipeline& pipeline,
                           const Constants& values, int groups) const {
  cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
  cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *layout, 0,
                         (*table)[frame], nullptr);
  cmd.pushConstants<Constants>(*layout, vk::ShaderStageFlagBits::eCompute, 0,
                               values);
  cmd.dispatch(static_cast<uint32_t>(groups), 1, 1);
  vgeu::memoryBarrier(cmd, Stage::eComputeShader, Access::eShaderWrite,
                      Stage::eComputeShader | Stage::eFragmentShader,
                      Access::eShaderRead | Access::eShaderWrite);
}

void VolumeField::recordStep(const vk::raii::CommandBuffer& cmd,
                             uint32_t frame) {
  const Constants values = constants();
  dispatch(cmd, frame, pipelines.train, values, values.rays);
  dispatch(cmd, frame, pipelines.adam, values,
           (count_ + kAdamGroup - 1) / kAdamGroup);
  if (step_ % 8 == 0) {
    Constants cells = values;
    cells.step = step_ / 8;  // decides which cubes
    dispatch(cmd, frame, pipelines.occupy, cells,
             (kCells / 8 + kGroup - 1) / kGroup);
  }
  step_++;
}

void VolumeField::recordPicture(const vk::raii::CommandBuffer& cmd,
                                uint32_t frame, const Picture& picture) {
  Constants values = constants();
  values.width = picture.width;
  values.height = picture.height;
  values.first = picture.first;
  values.stride = picture.stride;
  values.keep = picture.keep;
  values.seed = picture.seed;
  constexpr int kMost = 65535;  // that every GPU can do at once
  for (int done = 0; done < picture.count; done += kMost) {
    values.first = picture.first + done;
    dispatch(cmd, frame, pipelines.draw, values,
             std::min(picture.count - done, kMost));
  }
}

Field::Test VolumeField::measure(const vk::raii::CommandBuffer& cmd,
                                 uint32_t frame, int first, int count,
                                 bool whole) const {
  Constants values = constants();
  values.first = first;
  values.wholeTest = whole;
  dispatch(cmd, frame, pipelines.measure, values, count);
  vgeu::memoryBarrier(cmd, Stage::eComputeShader, Access::eShaderWrite,
                      Stage::eHost, Access::eHostRead);
  return {count, count, -1};
}

Field::Test VolumeField::recordQuickTest(const vk::raii::CommandBuffer& cmd,
                                         uint32_t frame) {
  return measure(cmd, frame, 0, kQuickTest, false);
}

int VolumeField::testParts() const {
  const int pixels = context.photos.size * context.photos.size;
  return context.photos.testCount * ((pixels + kMostRays - 1) / kMostRays);
}

Field::Test VolumeField::recordTest(const vk::raii::CommandBuffer& cmd,
                                    uint32_t frame, int part) {
  const int pixels = context.photos.size * context.photos.size;
  const int perPhoto = testParts() / context.photos.testCount;
  const int photo = part / perPhoto, first = part % perPhoto * kMostRays;
  Test test = measure(cmd, frame, photo * pixels + first,
                      std::min(pixels - first, kMostRays), true);
  test.photo = photo;
  return test;
}

std::vector<Field::Part> VolumeField::state() const {
  const auto numbers = static_cast<size_t>(count_);
  return {{parameters.get(), numbers},
          {moments.get(), 2 * numbers},
          {occupancy.get(), kCells}};
}

bool VolumeField::checkGradients() {
  constexpr int kRays = 64, kNumbers = 256;
  // In the middle of a training, not only for the numbers of the start
  for (int i = 0; i < 20; i++)
    submit([&](const vk::raii::CommandBuffer& cmd) {
      for (int k = 0; k < 20; k++) recordStep(cmd, 0);
    });
  Constants values = constants();
  values.rays = kRays;
  values.fogCost = 0.f;  // is not part of what the check measures
  submit([&](const vk::raii::CommandBuffer& cmd) {
    dispatch(cmd, 0, pipelines.train, values, kRays);
  });
  const std::vector<float> all =
      readBack(*gradients, static_cast<size_t>(count_));
  // Of the grid only what these rays have seen has a derivative.
  std::vector<int> candidates;
  for (int i = 0; i < count_; i++)
    if (all[i] != 0.f) candidates.push_back(i);
  if (candidates.empty()) return false;
  vgeu::Random random(9);
  auto* numbers = static_cast<int*>(checked->getMappedData());
  for (int i = 0; i < kNumbers; i++)
    numbers[i] = candidates[static_cast<size_t>(
        random.uniform() * static_cast<float>(candidates.size()))];
  // ReLU bends, which spoils the comparison less for smaller changes, and
  // rounding errors spoil it more. A wrong derivative fits with none of them,
  // so the best one counts.
  double best = 1.0;
  for (const float epsilon : {1e-2f, 3e-3f, 1e-3f, 3e-4f}) {
    values.epsilon = epsilon;
    submit([&](const vk::raii::CommandBuffer& cmd) {
      dispatch(cmd, 0, pipelines.check, values, kRays * kNumbers);
      vgeu::memoryBarrier(cmd, Stage::eComputeShader, Access::eShaderWrite,
                          Stage::eHost, Access::eHostRead);
    });
    errors[0]->invalidate();
    const auto* parts = static_cast<const float*>(errors[0]->getMappedData());
    double difference = 0.0, length = 0.0;
    for (int i = 0; i < kNumbers; i++) {
      double numeric = 0.0;
      for (int k = 0; k < kRays; k++) numeric += parts[i * kRays + k];
      const double generated = all[numbers[i]];
      difference += (numeric - generated) * (numeric - generated);
      length += numeric * numeric;
    }
    const double relative = std::sqrt(difference / std::max(length, 1e-30));
    best = std::min(best, relative);
    std::cout << "  change " << epsilon << ": differs by " << 100.0 * relative
              << "%" << std::endl;
  }
  return best < 0.02;
}

}  // namespace vge
