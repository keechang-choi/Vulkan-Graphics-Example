#include "environment.hpp"

#include "vgeu_build.hpp"
#include "vgeu_utils.hpp"

// libs
#include <stb_image.h>

#include <glm/gtc/packing.hpp>

// std
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vge {
namespace {

// Running sums, from 0 to 1
void toDistribution(float* sums, uint32_t count) {
  const float total = sums[count];
  for (uint32_t i = 0; i <= count; i++) {
    sums[i] = total > 0.f ? sums[i] / total
                          : static_cast<float>(i) / static_cast<float>(count);
  }
}

}  // namespace

Environment::Environment(const vk::raii::Device& device, VmaAllocator allocator,
                         const vk::raii::Queue& queue,
                         const vk::raii::CommandPool& commandPool,
                         const std::string& path, float constant) {
  int width = 1, height = 1, channels = 0;
  std::vector<float> pixels(4, constant);
  if (!path.empty()) {
    float* loaded = stbi_loadf(path.c_str(), &width, &height, &channels, 4);
    if (!loaded) throw std::runtime_error("failed to load " + path);
    pixels.assign(loaded, loaded + size_t{4} * width * height);
    stbi_image_free(loaded);
    tableWidth = std::min(1024, width);
    tableHeight = std::min(512, height);
  }

  // Brightness of the blocks of a smaller picture. Rows near the poles cover
  // less of the sphere: sin(theta).
  std::vector<float> brightness(size_t{tableWidth} * tableHeight, 0.f);
  for (int y = 0; y < height; y++) {
    const float sinTheta = std::sin(3.14159265f * (y + 0.5f) / height);
    const uint32_t row =
        static_cast<uint32_t>(uint64_t(y) * tableHeight / height);
    for (int x = 0; x < width; x++) {
      const float* p = &pixels[size_t{4} * (size_t(y) * width + x)];
      const uint32_t column =
          static_cast<uint32_t>(uint64_t(x) * tableWidth / width);
      brightness[size_t{row} * tableWidth + column] +=
          (0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2]) * sinTheta;
    }
  }
  // A little bit of everything: directions with a density of 0 would be lost.
  float average = 0.f;
  for (const float value : brightness) average += value / brightness.size();
  for (float& value : brightness) value += 0.01f * average;

  // First which row, then which column of that row
  std::vector<float> sums(tableHeight + 1 + tableHeight * (tableWidth + 1));
  float* rows = sums.data();
  rows[0] = 0.f;
  for (uint32_t y = 0; y < tableHeight; y++) {
    float* columns = rows + tableHeight + 1 + size_t{y} * (tableWidth + 1);
    columns[0] = 0.f;
    for (uint32_t x = 0; x < tableWidth; x++)
      columns[x + 1] = columns[x] + brightness[size_t{y} * tableWidth + x];
    rows[y + 1] = rows[y] + columns[tableWidth];
    toDistribution(columns, tableWidth);
  }
  toDistribution(rows, tableHeight);
  table = vgeu::createDeviceBuffer(device, allocator, queue, commandPool,
                                   sums.data(), sums.size() * sizeof(float),
                                   vk::BufferUsageFlagBits::eStorageBuffer);

  // Texture with half floats
  const vk::Format format = vk::Format::eR16G16B16A16Sfloat;
  const vk::Extent2D extent{static_cast<uint32_t>(width),
                            static_cast<uint32_t>(height)};
  auto staging =
      vgeu::createMappedBuffer(allocator, pixels.size() * sizeof(uint16_t),
                               vk::BufferUsageFlagBits::eTransferSrc);
  auto* halves = static_cast<uint16_t*>(staging->getMappedData());
  for (size_t i = 0; i < pixels.size(); i++)
    halves[i] = glm::packHalf1x16(std::min(pixels[i], 65504.f));
  image = std::make_unique<vgeu::VgeuImage>(
      device, allocator, format, extent, vk::ImageTiling::eOptimal,
      vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst,
      vk::ImageLayout::eUndefined, VMA_MEMORY_USAGE_AUTO, 0,
      vk::ImageAspectFlagBits::eColor, 1);
  vgeu::oneTimeSubmit(
      device, commandPool, queue, [&](const vk::raii::CommandBuffer& cmd) {
        vgeu::setImageLayout(cmd, image->getImage(), format, 0, 1,
                             vk::ImageLayout::eUndefined,
                             vk::ImageLayout::eTransferDstOptimal);
        cmd.copyBufferToImage(
            staging->getBuffer(), image->getImage(),
            vk::ImageLayout::eTransferDstOptimal,
            vk::BufferImageCopy(0, 0, 0,
                                {vk::ImageAspectFlagBits::eColor, 0, 0, 1}, {},
                                vk::Extent3D(extent, 1)));
        vgeu::setImageLayout(cmd, image->getImage(), format, 0, 1,
                             vk::ImageLayout::eTransferDstOptimal,
                             vk::ImageLayout::eShaderReadOnlyOptimal);
      });
  vk::SamplerCreateInfo samplerCI({}, vk::Filter::eLinear, vk::Filter::eLinear);
  samplerCI.addressModeV = vk::SamplerAddressMode::eClampToEdge;
  sampler = vk::raii::Sampler(device, samplerCI);
}

}  // namespace vge
