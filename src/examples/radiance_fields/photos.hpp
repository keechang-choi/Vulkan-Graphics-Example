#pragma once

#include <glm/glm.hpp>

// std
#include <cstdint>
#include <string>
#include <vector>

namespace vge {

// Matches Camera in fields.slang.
struct PhotoCamera {
  glm::vec4 rows[3];  // camera to world, w: position
  glm::vec4 lens;     // tan of half the angle of view, x and y
};

// Pictures of a scene and where they were taken, as path_tracer --photos writes
// them: first those for training, then those for testing.
struct Photos {
  int size = 0;  // pixels, square
  int trainCount = 0, testCount = 0;
  std::vector<PhotoCamera> cameras;
  // All as they are, then half and a quarter as large. 8 bits for each color
  std::vector<uint32_t> pixels;
};

Photos loadPhotos(const std::string& directory);

}  // namespace vge
