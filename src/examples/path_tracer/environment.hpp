#pragma once

#include "vgeu_buffer.hpp"

// std
#include <memory>
#include <string>
#include <vector>

namespace vge {

// A picture of the sky as a light source, with a table for choosing directions
// as often as they are bright.
struct Environment {
  Environment(const vk::raii::Device& device, VmaAllocator allocator,
              const vk::raii::Queue& queue,
              const vk::raii::CommandPool& commandPool,
              // of an .hdr file, empty: the same light everywhere
              const std::string& path, float constant = 0.f);

  std::unique_ptr<vgeu::VgeuImage> image;
  vk::raii::Sampler sampler = nullptr;
  std::unique_ptr<vgeu::VgeuBuffer> table;
  uint32_t tableWidth = 1;
  uint32_t tableHeight = 1;
};

}  // namespace vge
