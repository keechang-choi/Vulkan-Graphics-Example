#pragma once

// std
#include <cstdint>
#include <string>
#include <vector>

namespace vge {

constexpr int kHiddenSide = 192;  // as in inverse.slang

// One of our models (helmet, fox, apple) as a grid: for every corner the
// distance to the surface (a float), color and roughness (8 bits for each), and
// metalness. Only the program knows it; the training sees photos of it.
std::vector<uint32_t> createHiddenObject(const std::string& name,
                                         const std::string& assets);

}  // namespace vge
