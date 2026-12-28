#pragma once

#include "vgeu_gaussians.hpp"

// std
#include <cstdint>
#include <string>

namespace vge {

using vgeu::GaussianCloud;

// About count flat Gaussians on the surfaces of our models. name: models, or
// ball for the gold ball alone
GaussianCloud createCloud(const std::string& name, uint32_t count,
                          const std::string& assets);

}  // namespace vge
