#pragma once

// How drops and crystals scatter light, computed once at the start as tables
// over the angle between the old and the new direction.

// libs
#include <glm/glm.hpp>

// std
#include <vector>

namespace vge::optics {

// As in clouds.glsl. The angle of entry i is pi * (i / (kAngles - 1))^2, so
// that small angles have most entries.
constexpr int kAngles = 2048;
float angleOf(int entry);

// Phase functions for 680, 550 and 440 nm: the integral over the sphere is 1.
using Table = std::vector<glm::vec4>;

// Droplets of a cloud with this mean diameter: Mie theory for spheres
Table droplets(float micrometers);
// Hexagonal prisms of ice, turned in all directions: rays
Table crystals();
// Rain: rays through a sphere, for the two rainbows
Table rain();

// Integral over the sphere, for checks
glm::vec3 integral(const Table& table);
// Mean cosine
glm::vec3 asymmetry(const Table& table);

}  // namespace vge::optics
