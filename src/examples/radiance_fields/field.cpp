#include "field.hpp"

// std
#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace vge {

using Usage = vk::BufferUsageFlagBits;

float Field::progress() const {
  return std::min(
      static_cast<float>(step_) / static_cast<float>(settings.steps), 1.f);
}

int Field::level() const {
  if (!settings.coarse) return 0;
  return progress() < 0.02f ? 2 : progress() < 0.06f ? 1 : 0;
}

Field::Buffer Field::createBuffer(const std::vector<float>& data) const {
  return vgeu::createDeviceBuffer(
      context.device, context.allocator, context.queue, context.commandPool,
      data.data(), data.size() * sizeof(float),
      Usage::eStorageBuffer | Usage::eTransferSrc | Usage::eTransferDst);
}

void Field::createErrors(int count) {
  for (uint32_t i = 0; i < context.framesInFlight; i++)
    errors.push_back(std::make_unique<vgeu::VgeuBuffer>(
        context.allocator, sizeof(float), static_cast<uint32_t>(count),
        Usage::eStorageBuffer, VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
            VMA_ALLOCATION_CREATE_MAPPED_BIT));
}

double Field::sumOfErrors(uint32_t frame, const Test& test) const {
  errors[frame]->invalidate();
  const auto* values =
      static_cast<const float*>(errors[frame]->getMappedData());
  double sum = 0.0;
  for (int i = 0; i < test.values; i++) sum += values[i];
  return sum;
}

std::vector<float> Field::readBack(const vgeu::VgeuBuffer& buffer,
                                   size_t count) const {
  vgeu::VgeuBuffer copy(context.allocator, sizeof(float),
                        static_cast<uint32_t>(count), Usage::eTransferDst,
                        VMA_MEMORY_USAGE_AUTO,
                        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                            VMA_ALLOCATION_CREATE_MAPPED_BIT);
  submit([&](const vk::raii::CommandBuffer& cmd) {
    cmd.copyBuffer(buffer.getBuffer(), copy.getBuffer(),
                   vk::BufferCopy(0, 0, count * sizeof(float)));
  });
  copy.invalidate();
  std::vector<float> values(count);
  std::memcpy(values.data(), copy.getMappedData(), count * sizeof(float));
  return values;
}

void Field::write(const vgeu::VgeuBuffer& buffer,
                  const std::vector<float>& values) const {
  const Buffer copy = vgeu::createMappedBuffer(
      context.allocator, values.size() * sizeof(float), Usage::eTransferSrc);
  std::memcpy(copy->getMappedData(), values.data(),
              values.size() * sizeof(float));
  submit([&](const vk::raii::CommandBuffer& cmd) {
    cmd.copyBuffer(copy->getBuffer(), buffer.getBuffer(),
                   vk::BufferCopy(0, 0, values.size() * sizeof(float)));
  });
}

void Field::save(const std::string& path) {
  context.device.waitIdle();
  std::ofstream file(path, std::ios::binary);
  const std::array<int, 3> head{settings.method, count_, step_};
  file.write(reinterpret_cast<const char*>(head.data()), sizeof(head));
  for (const Part& part : state()) {
    const std::vector<float> values = readBack(*part.buffer, part.count);
    file.write(reinterpret_cast<const char*>(values.data()),
               static_cast<std::streamsize>(part.count * sizeof(float)));
  }
  if (!file) throw std::runtime_error("Cannot write " + path);
}

void Field::load(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  std::array<int, 3> head{};
  file.read(reinterpret_cast<char*>(head.data()), sizeof(head));
  if (!file || head[0] != settings.method || head[1] != count_)
    throw std::runtime_error(path + " was not saved by this method.");
  for (const Part& part : state()) {
    std::vector<float> values(part.count);
    file.read(reinterpret_cast<char*>(values.data()),
              static_cast<std::streamsize>(part.count * sizeof(float)));
    if (!file) throw std::runtime_error(path + " is too short.");
    write(*part.buffer, values);
  }
  step_ = head[2];
}

}  // namespace vge
