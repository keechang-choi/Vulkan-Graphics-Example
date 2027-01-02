#include "hidden.hpp"

#include "vgeu_models.hpp"

// libs
#include <glm/gtc/matrix_transform.hpp>

// std
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace vge {

namespace {

constexpr float kHalf = 1.1f;    // of the cube, as in inverse.slang
constexpr float kRadius = 0.9f;  // leaves some room to the border
constexpr int kSide = kHiddenSide;
constexpr float kCell = 2.f * kHalf / static_cast<float>(kSide - 1);
constexpr float kFar = std::numeric_limits<float>::max();

struct Source {
  const char* name;
  const char* path;
  float angle;  // around the axis up, so that the viewer sees the front
  float roughness = 1.f;  // if the file has no texture of it
  glm::mat3 upright{1.f};
};

size_t indexOf(glm::ivec3 q) {
  return (static_cast<size_t>(q.z) * kSide + static_cast<size_t>(q.y)) * kSide +
         static_cast<size_t>(q.x);
}
bool inside(glm::ivec3 q) {
  return glm::all(glm::greaterThanEqual(q, glm::ivec3(0))) &&
         glm::all(glm::lessThan(q, glm::ivec3(kSide)));
}
glm::vec3 placeOf(glm::ivec3 q) { return glm::vec3(q) * kCell - kHalf; }

// Weights of the corners for the nearest point of a triangle (Ericson 2005)
glm::vec3 nearest(glm::vec3 p, glm::vec3 a, glm::vec3 b, glm::vec3 c) {
  const glm::vec3 ab = b - a, ac = c - a, ap = p - a;
  const float d1 = glm::dot(ab, ap), d2 = glm::dot(ac, ap);
  if (d1 <= 0.f && d2 <= 0.f) return {1.f, 0.f, 0.f};
  const glm::vec3 bp = p - b;
  const float d3 = glm::dot(ab, bp), d4 = glm::dot(ac, bp);
  if (d3 >= 0.f && d4 <= d3) return {0.f, 1.f, 0.f};
  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f) {
    const float v = d1 / (d1 - d3);
    return {1.f - v, v, 0.f};
  }
  const glm::vec3 cp = p - c;
  const float d5 = glm::dot(ab, cp), d6 = glm::dot(ac, cp);
  if (d6 >= 0.f && d5 <= d6) return {0.f, 0.f, 1.f};
  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.f && d2 >= 0.f && d6 <= 0.f) {
    const float w = d2 / (d2 - d6);
    return {1.f - w, 0.f, w};
  }
  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.f && d4 - d3 >= 0.f && d5 - d6 >= 0.f) {
    const float w = (d4 - d3) / (d4 - d3 + d5 - d6);
    return {0.f, 1.f - w, w};
  }
  const float sum = va + vb + vc;
  return sum > 0.f ? glm::vec3{va, vb, vc} / sum : glm::vec3{1.f, 0.f, 0.f};
}

// Turned, and as large as the ball in which the cameras look. +y is down here.
void place(std::vector<vgeu::SurfaceMesh>& meshes, const Source& source) {
  const glm::mat3 flip{{1.f, 0.f, 0.f}, {0.f, -1.f, 0.f}, {0.f, 0.f, -1.f}};
  const glm::mat3 turn =
      flip *
      glm::mat3(glm::rotate(glm::mat4{1.f}, glm::radians(source.angle),
                            glm::vec3{0.f, 1.f, 0.f})) *
      source.upright;
  glm::vec3 low{kFar}, high{-kFar};
  for (auto& mesh : meshes)
    for (glm::vec3& p : mesh.positions) {
      p = turn * p;
      low = glm::min(low, p);
      high = glm::max(high, p);
    }
  const glm::vec3 middle = 0.5f * (low + high);
  float radius = 0.f;
  for (const auto& mesh : meshes)
    for (const glm::vec3& p : mesh.positions)
      radius = std::max(radius, glm::distance(p, middle));
  for (auto& mesh : meshes)
    for (glm::vec3& p : mesh.positions) p = (p - middle) * (kRadius / radius);
}

// From the places where it is known to the others, step by step
void spreadDistance(std::vector<float>& distance) {
  for (const int way : {1, -1}) {
    for (int i = 0; i < kSide * kSide * kSide; i++) {
      const int at = way > 0 ? i : kSide * kSide * kSide - 1 - i;
      const glm::ivec3 q{at % kSide, at / kSide % kSide, at / kSide / kSide};
      float& here = distance[static_cast<size_t>(at)];
      for (int k = 0; k < 13; k++) {  // those that this pass has seen
        const glm::ivec3 o{k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1};
        const glm::ivec3 other = q + way * o;
        if (!inside(other) || distance[indexOf(other)] == kFar) continue;
        here = std::min(
            here, distance[indexOf(other)] + kCell * glm::length(glm::vec3(o)));
      }
    }
  }
}

// What can be reached from a corner of the cube without coming close to the
// surface is outside. The files are open shells, so a normal does not tell it.
std::vector<bool> findOutside(const std::vector<float>& distance) {
  std::vector<bool> outside(distance.size());
  std::vector<glm::ivec3> open{glm::ivec3(0)};
  outside[0] = true;
  const std::array<glm::ivec3, 6> ways{
      glm::ivec3{1, 0, 0},  glm::ivec3{-1, 0, 0}, glm::ivec3{0, 1, 0},
      glm::ivec3{0, -1, 0}, glm::ivec3{0, 0, 1},  glm::ivec3{0, 0, -1}};
  std::vector<size_t> border;
  while (!open.empty()) {
    const glm::ivec3 q = open.back();
    open.pop_back();
    for (const glm::ivec3& way : ways) {
      const glm::ivec3 next = q + way;
      if (!inside(next) || outside[indexOf(next)]) continue;
      // Two neighbours on two sides cannot both be as far as this.
      if (distance[indexOf(next)] > 0.51f * kCell) {
        outside[indexOf(next)] = true;
        open.push_back(next);
      } else {
        border.push_back(indexOf(next));
      }
    }
  }
  for (const size_t i : border) outside[i] = true;
  return outside;
}

uint32_t byteOf(float value) {
  return static_cast<uint32_t>(std::lround(glm::clamp(value, 0.f, 1.f) * 255));
}

}  // namespace

std::vector<uint32_t> createHiddenObject(const std::string& name,
                                         const std::string& assets) {
  // The helmet lies on its side in the file.
  const std::array<Source, 3> sources{
      Source{"helmet",
             "/models/DamagedHelmet/glTF/DamagedHelmet.gltf",
             60.f,
             1.f,
             {{0.f, 0.f, -1.f}, {1.f, 0.f, 0.f}, {0.f, -1.f, 0.f}}},
      Source{"fox", "/models/fox-normal/fox-normal.gltf", 80.f, 0.6f},
      Source{"apple", "/models/apple/food_apple_01_4k.gltf", 30.f}};
  const auto source =
      std::find_if(sources.begin(), sources.end(),
                   [&](const Source& s) { return name == s.name; });
  if (source == sources.end())
    throw std::runtime_error("There is no object " + name + ".");
  vgeu::SurfaceModel model(assets + source->path);
  place(model.meshes, *source);

  // The nearest triangle, for the corners close to one
  struct Near {
    int mesh = -1;
    size_t triangle = 0;
    glm::vec3 weights{0.f};
  };
  constexpr int kBand = 3;
  const size_t corners = static_cast<size_t>(kSide) * kSide * kSide;
  std::vector<float> distance(corners, kFar);
  std::vector<Near> near(corners);
  for (size_t m = 0; m < model.meshes.size(); m++) {
    const auto& at = model.meshes[m].positions;
    for (size_t t = 0; t + 2 < at.size(); t += 3) {
      const glm::vec3 low = glm::min(at[t], glm::min(at[t + 1], at[t + 2]));
      const glm::vec3 high = glm::max(at[t], glm::max(at[t + 1], at[t + 2]));
      const glm::ivec3 from = glm::max(
          glm::ivec3(glm::floor((low + kHalf) / kCell)) - kBand, glm::ivec3(0));
      const glm::ivec3 to =
          glm::min(glm::ivec3(glm::ceil((high + kHalf) / kCell)) + kBand,
                   glm::ivec3(kSide - 1));
      for (int z = from.z; z <= to.z; z++)
        for (int y = from.y; y <= to.y; y++)
          for (int x = from.x; x <= to.x; x++) {
            const glm::vec3 p = placeOf({x, y, z});
            const glm::vec3 w = nearest(p, at[t], at[t + 1], at[t + 2]);
            const float d = glm::distance(
                p, w.x * at[t] + w.y * at[t + 1] + w.z * at[t + 2]);
            const size_t i = indexOf({x, y, z});
            if (d >= distance[i]) continue;
            distance[i] = d;
            near[i] = {static_cast<int>(m), t, w};
          }
    }
  }
  spreadDistance(distance);
  const std::vector<bool> outside = findOutside(distance);

  std::vector<uint32_t> packed(3 * corners);
  for (size_t i = 0; i < corners; i++) {
    // One cell thicker than it is: a shell without a thickness would fall
    // between the corners.
    const float f = (outside[i] ? distance[i] : -distance[i]) - kCell;
    std::memcpy(&packed[3 * i], &f, sizeof(float));
    if (near[i].mesh < 0) continue;
    const auto& mesh = model.meshes[static_cast<size_t>(near[i].mesh)];
    const size_t t = near[i].triangle;
    const glm::vec3 w = near[i].weights;
    const glm::vec2 uv =
        w.x * mesh.uvs[t] + w.y * mesh.uvs[t + 1] + w.z * mesh.uvs[t + 2];
    const glm::vec3 color = mesh.factor * vgeu::averageColor(mesh.color, uv);
    const glm::vec3 rough = vgeu::averageValue(mesh.roughness, uv);
    // Smoother than 0.2 the light would be sharper than the grids can hold.
    const float roughness =
        mesh.roughness ? mesh.roughnessFactor * rough.g : source->roughness;
    const float metalness =
        mesh.roughness ? mesh.metalnessFactor * rough.b : 0.f;
    // The square root, for the dark colors
    packed[3 * i + 1] = byteOf(std::sqrt(color.r)) |
                        byteOf(std::sqrt(color.g)) << 8 |
                        byteOf(std::sqrt(color.b)) << 16 |
                        byteOf(std::max(roughness, 0.2f)) << 24;
    packed[3 * i + 2] = byteOf(metalness);
  }
  return packed;
}

}  // namespace vge
