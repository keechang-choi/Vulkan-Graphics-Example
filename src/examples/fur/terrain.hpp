#pragma once

#include "surfaces.hpp"

namespace vge {

inline const std::vector<std::string>& terrainNames() {
  static const std::vector<std::string> names{
      "hills", "dunes", "mountain", "island", "valley", "terraces", "planet"};
  return names;
}

namespace terrain {

inline float hash(int x, int z) {
  uint32_t h = static_cast<uint32_t>(x) * 374761393u +
               static_cast<uint32_t>(z) * 668265263u;
  h = (h ^ (h >> 13)) * 1274126177u;
  return static_cast<float>((h ^ (h >> 16)) & 0xffffffu) / 16777216.f;
}

// Random heights on a grid, smooth in between
inline float noise(float x, float z) {
  const int ix = static_cast<int>(std::floor(x));
  const int iz = static_cast<int>(std::floor(z));
  const auto fade = [](float t) {
    return t * t * t * (t * (6.f * t - 15.f) + 10.f);
  };
  const float u = fade(x - ix), v = fade(z - iz);
  return glm::mix(glm::mix(hash(ix, iz), hash(ix + 1, iz), u),
                  glm::mix(hash(ix, iz + 1), hash(ix + 1, iz + 1), u), v);
}

// Several of them, each smaller and with more detail ("fractal")
inline float fractal(float x, float z, int octaves) {
  float sum = 0.f, size = 0.5f;
  for (int i = 0; i < octaves; i++) {
    sum += size * noise(x, z);
    x = 2.03f * x + 17.f;
    z = 2.03f * z + 31.f;
    size *= 0.5f;
  }
  return sum;  // 0 to 1
}

inline float height(const std::string& name, float x, float z) {
  const float r = std::sqrt(x * x + z * z);
  if (name == "dunes") {
    // Gentle on the side of the wind, steep on the other one
    const float along = 2.2f * x + 0.5f * z + 1.2f * noise(1.5f * x, 1.5f * z);
    const float t = along - std::floor(along);
    const float wave = t < 0.72f ? t / 0.72f : (1.f - t) / 0.28f;
    return 0.2f * glm::smoothstep(0.f, 1.f, wave) +
           0.1f * fractal(2.f * x, 2.f * z, 3);
  }
  if (name == "mountain") {
    const float rough = fractal(3.f * x + 5.f, 3.f * z + 2.f, 6);
    return 0.8f * std::exp(-2.2f * r * r) * (0.35f + 1.1f * rough) +
           0.12f * rough;
  }
  if (name == "island") {
    const float land = 0.62f * std::exp(-2.8f * r * r) - 0.16f +
                       0.3f * (fractal(2.6f * x + 9.f, 2.6f * z, 5) - 0.45f);
    return std::max(land, 0.f);
  }
  if (name == "valley") {
    // The river comes towards the camera.
    const float river = x - 0.28f * std::sin(2.6f * z);
    const float bank = glm::smoothstep(0.1f, 0.85f, std::abs(river));
    return bank * (0.45f + 0.4f * fractal(3.f * x, 3.f * z + 4.f, 5));
  }
  if (name == "terraces") {
    // Steps for fields, like those for rice
    const float h = 5.f * (0.9f * fractal(1.3f * x + 3.f, 1.3f * z + 7.f, 3) +
                           0.22f * z + 0.12f);
    const float step = std::floor(h);
    return 0.16f * (step + glm::smoothstep(0.82f, 1.f, h - step));
  }
  return 0.16f * std::sin(5.f * x) * std::cos(4.f * z) +
         0.10f * std::sin(9.f * z + 2.f * x) + 0.26f;
}

// Color of the ground, and how well plants grow there (w)
inline glm::vec4 ground(const std::string& name, float h, float slope, float x,
                        float z) {
  const float detail = fractal(9.f * x, 9.f * z, 4);
  const glm::vec3 soil =
      glm::vec3{0.16f, 0.105f, 0.06f} * (0.7f + 0.6f * detail);
  const glm::vec3 rock =
      glm::vec3{0.30f, 0.285f, 0.27f} * (0.6f + 0.8f * detail);
  const glm::vec3 sand =
      glm::vec3{0.68f, 0.52f, 0.33f} * (0.85f + 0.3f * detail);
  const glm::vec3 water{0.02f, 0.13f, 0.20f};
  if (name == "dunes") {
    // Only here and there, in the hollows
    const float grow =
        glm::smoothstep(0.17f, 0.09f, h) *
        glm::smoothstep(0.42f, 0.55f, fractal(5.f * x, 5.f * z, 3));
    return glm::vec4(sand, grow);
  }
  const float steep =
      name == "hills" ? 0.f : glm::smoothstep(0.9f, 1.6f, slope);
  glm::vec4 result(glm::mix(soil, rock, steep), 1.f - steep);
  if (name == "mountain") {
    const float snow = glm::smoothstep(0.50f, 0.60f, h + 0.15f * detail) *
                       (1.f - 0.6f * steep);
    result = glm::mix(result, glm::vec4(0.85f, 0.88f, 0.93f, 0.f), snow);
    // Shorter and shorter on the way up
    result.w *= glm::smoothstep(0.6f, 0.1f, h);
  } else if (name == "island") {
    if (h <= 1e-4f) return glm::vec4(water, 0.f);
    const float beach = glm::smoothstep(0.075f, 0.03f, h);
    result = glm::mix(result, glm::vec4(sand, 0.f), beach);
  } else if (name == "valley") {
    if (h <= 0.002f) return glm::vec4(water, 0.f);
    const float shore = glm::smoothstep(0.05f, 0.012f, h);
    result = glm::mix(result, glm::vec4(rock, 0.f), shore);
  } else if (name == "terraces") {
    result.w = slope > 0.5f ? 0.f : 1.f;
    result = glm::vec4(slope > 0.5f ? rock : soil, result.w);
  }
  return result;
}

}  // namespace terrain

// A piece of land from -1 to 1, with +y up, or a small planet
inline Surface createTerrain(const std::string& name) {
  using glm::vec3;
  Surface surface;
  const auto paint =
      [&](size_t first,
          const std::function<glm::vec4(const SurfacePoint&)>& ground) {
        for (size_t i = first; i < surface.points.size(); i++) {
          const glm::vec4 g = ground(surface.points[i]);
          surface.points[i].color = 0.2f * vec3(g);
          surface.points[i].growth = g.w;
        }
      };
  if (name == "planet") {
    const auto bump = [](const vec3& n) {
      // Three flat patterns, each fades out where it would be stretched
      const vec3 w = n * n;
      const vec3 q = 1.9f * n + 20.f;
      const float height = w.x * terrain::fractal(q.y, q.z, 5) +
                           w.y * terrain::fractal(q.z + 7.f, q.x, 5) +
                           w.z * terrain::fractal(q.x + 3.f, q.y, 5);
      return 0.55f * (height - 0.46f);
    };
    const float turn = glm::two_pi<float>();
    surface.add(256, 128, [=](float u, float v) {
      const float theta = glm::pi<float>() * std::clamp(v, 0.002f, 0.998f);
      const vec3 n{std::sin(theta) * std::cos(turn * u), std::cos(theta),
                   -std::sin(theta) * std::sin(turn * u)};
      return n * (1.f + std::max(bump(n), 0.f));
    });
    paint(0, [](const SurfacePoint& p) {
      const float h = glm::length(p.position) - 1.f;
      if (h < 1e-3f) return glm::vec4(0.02f, 0.13f, 0.22f, 0.f);
      const vec3 n = glm::normalize(p.position);
      const float up = std::max(std::abs(glm::dot(p.normal, n)), 1e-3f);
      const float slope = 0.7f * std::sqrt(std::max(1.f - up * up, 0.f)) / up;
      return terrain::ground("island", h * 1.6f, slope,
                             p.position.x + p.position.y,
                             p.position.z - p.position.y);
    });
    return surface;
  }

  surface.add(160, 160, [&](float u, float v) {
    const float x = 2.f * u - 1.f, z = 2.f * v - 1.f;
    return vec3{x, terrain::height(name, x, z), z};
  });
  paint(0, [&](const SurfacePoint& p) {
    const float up = std::max(std::abs(p.normal.y), 1e-3f);
    const float slope = std::sqrt(std::max(1.f - up * up, 0.f)) / up;
    return terrain::ground(name, p.position.y, slope, p.position.x,
                           p.position.z);
  });
  // Cut out of the ground: walls down to the same depth
  const size_t walls = surface.points.size();
  for (int side = 0; side < 4; side++) {
    surface.add(160, 10, [&](float u, float v) {
      // A bit inside, or the normals there would mix with those of the top.
      const float a = 2.f * u - 1.f, edge = 0.998f;
      const vec3 p = side == 0   ? vec3{a, 0.f, -edge}
                     : side == 1 ? vec3{edge, 0.f, a}
                     : side == 2 ? vec3{-a, 0.f, edge}
                                 : vec3{-edge, 0.f, -a};
      const float top = terrain::height(name, p.x, p.z) - 0.001f;
      return vec3{p.x, glm::mix(top, -0.2f, v), p.z};
    });
  }
  paint(walls, [](const SurfacePoint& p) {
    // Layers of earth
    const float layer = terrain::noise(3.f * (p.position.x + p.position.z),
                                       40.f * p.position.y);
    return glm::vec4(vec3{0.2f, 0.13f, 0.08f} * (0.6f + 0.7f * layer), 0.f);
  });
  return surface;
}

}  // namespace vge
