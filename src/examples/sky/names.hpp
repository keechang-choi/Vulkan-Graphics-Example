#pragma once

#include "weather.hpp"

// libs
#include <glm/glm.hpp>

// std
#include <string>
#include <vector>

namespace vge {

struct FrameUbo;

// Latin or English, and Korean (UTF-8)
struct Name {
  std::string english, korean;
};

// Names of the clouds in the whole sky, those that stand out first
std::vector<Name> generaOf(const Clouds& clouds);

// Matches Answer in shaders/sky/pick.comp: parts of the view that something
// hides in one direction.
struct Answer {
  glm::vec4 low{0.f};     // heaps, sheet, towers, rain
  glm::vec4 middle{0.f};  // heaps, sheet, lenses, virga
  glm::vec4 high{0.f};    // fibers, veil, ripples, what is left of the sky
  glm::vec4 more{0.f};    // distance, height, height of the heap, question
};
// What is there in a direction, the most special first
std::vector<Name> identify(const glm::vec3& direction, const FrameUbo& frame,
                           const Clouds& clouds, const Answer& answer);

}  // namespace vge
