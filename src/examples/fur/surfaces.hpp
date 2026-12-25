#pragma once

// libs
#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>

// std
#include <algorithm>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

namespace vge {

struct SurfacePoint {
  glm::vec3 position;
  glm::vec3 normal;
  glm::vec2 uv;
};

// Models without a file: u and v from 0 to 1 give a point in space. +y is up.
struct Surface {
  std::vector<SurfacePoint> points;
  std::vector<uint32_t> indices;

  void add(int columns, int rows,
           const std::function<glm::vec3(float, float)>& position) {
    const uint32_t first = static_cast<uint32_t>(points.size());
    for (int row = 0; row <= rows; row++) {
      for (int column = 0; column <= columns; column++) {
        const float u = float(column) / columns, v = float(row) / rows;
        // The normal is orthogonal to the directions in which u and v grow.
        const float e = 1e-3f;
        const glm::vec3 du = position(u + e, v) - position(u - e, v);
        const glm::vec3 dv = position(u, v + e) - position(u, v - e);
        points.push_back({position(u, v),
                          glm::normalize(glm::cross(dv, du) + 1e-12f),
                          {u, v}});
        if (row == rows || column == columns) continue;
        const uint32_t a = first + row * (columns + 1) + column;
        const uint32_t b = a + columns + 1;
        for (const uint32_t i : {a, b, a + 1, a + 1, b, b + 1})
          indices.push_back(i);
      }
    }
  }
};

inline Surface createSurface(const std::string& name) {
  using glm::vec3;
  const float turn = glm::two_pi<float>();
  Surface surface;
  // A tube around a closed curve
  const auto tube = [&](int columns, int rows, float radius,
                        const std::function<vec3(float)>& curve) {
    surface.add(columns, rows, [=](float u, float v) {
      const vec3 center = curve(u);
      const vec3 along = glm::normalize(curve(u + 1e-3f) - curve(u - 1e-3f));
      const vec3 side =
          glm::normalize(glm::cross(along, vec3{0.13f, 0.21f, 1.f}));
      const vec3 other = glm::cross(along, side);
      return center +
             radius * (side * std::cos(turn * v) + other * std::sin(turn * v));
    });
  };
  if (name == "torus") {
    tube(96, 32, 0.32f, [=](float u) {
      return vec3{std::cos(turn * u), std::sin(turn * u), 0.f};
    });
  } else if (name == "knot") {
    tube(384, 24, 0.24f, [=](float u) {
      const float t = turn * u;
      return vec3{std::sin(t) + 2.f * std::sin(2.f * t),
                  std::cos(t) - 2.f * std::cos(2.f * t), -std::sin(3.f * t)} *
             0.5f;
    });
  } else if (name == "cube") {
    for (int axis = 0; axis < 3; axis++) {
      for (const float side : {-1.f, 1.f}) {
        surface.add(16, 16, [=](float u, float v) {
          vec3 p;
          p[axis] = side;
          p[(axis + 1) % 3] = (1.f - 2.f * u) * side;
          p[(axis + 2) % 3] = 2.f * v - 1.f;
          return p;
        });
      }
    }
  } else if (name == "hills") {
    surface.add(96, 96, [](float u, float v) {
      const float x = 2.f * u - 1.f, z = 2.f * v - 1.f;
      const float y = 0.16f * std::sin(5.f * x) * std::cos(4.f * z) +
                      0.10f * std::sin(9.f * z + 2.f * x);
      return vec3{x, y, z};
    });
  } else if (name == "seashell") {
    surface.add(384, 32, [=](float u, float v) {
      const float grow = std::exp(2.6f * (std::clamp(u, 0.f, 1.f) - 1.f));
      const float t = 3.5f * turn * u;
      // The wide end is closed by a round cap.
      const float cap = std::clamp((u - 0.96f) / 0.04f, 0.f, 0.9999f);
      const float r = 0.42f * grow * std::sqrt(1.f - cap * cap);
      const float outward = 0.62f * grow + r * std::cos(turn * v);
      return vec3{outward * std::cos(t),
                  1.5f * (1.f - grow) + r * std::sin(turn * v),
                  outward * std::sin(t)};
    });
  }
  return surface;
}

}  // namespace vge
