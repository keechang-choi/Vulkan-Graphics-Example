#include "vge_shapes.hpp"

#include "vgeu_build.hpp"
#include "vgeu_random.hpp"

// libs
#include <glm/gtc/constants.hpp>

// std
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace vge {

ShapeSet::ShapeSet(const vk::raii::PhysicalDevice& physicalDevice,
                   const vk::raii::Device& device, VmaAllocator allocator,
                   const vk::raii::Queue& queue,
                   const vk::raii::CommandPool& commandPool,
                   const std::string& assets)
    : physicalDevice(physicalDevice),
      device(device),
      allocator(allocator),
      queue(queue),
      commandPool(commandPool) {
  const float turn = glm::two_pi<float>();
  box = addBox();
  sphere = addGrid(96, 48, [=](float u, float v) {
    const float theta = v * glm::pi<float>();
    return glm::vec3{std::sin(theta) * std::cos(turn * u), std::cos(theta),
                     std::sin(theta) * std::sin(turn * u)};
  });
  torus = addGrid(96, 32, [=](float u, float v) {
    const float r = 1.f + 0.34f * std::cos(turn * v);
    return glm::vec3{r * std::cos(turn * u), r * std::sin(turn * u),
                     0.34f * std::sin(turn * v)};
  });
  knot = addGrid(256, 24, [=](float u, float v) {
    const auto line = [=](float t) {
      const float r = 0.75f + 0.3f * std::cos(3.f * turn * t);
      return glm::vec3{r * std::cos(2.f * turn * t),
                       0.42f * std::sin(3.f * turn * t),
                       r * std::sin(2.f * turn * t)};
    };
    const glm::vec3 along = glm::normalize(line(u + 1e-3f) - line(u - 1e-3f));
    const glm::vec3 a =
        glm::normalize(glm::cross(along, glm::vec3{0.f, 1.f, 0.f}));
    const glm::vec3 b = glm::cross(along, a);
    return line(u) + 0.17f * (a * std::cos(turn * v) + b * std::sin(turn * v));
  });
  column = addGrid(48, 1, [=](float u, float v) {
    return glm::vec3{std::cos(turn * u), 1.f - 2.f * v, std::sin(turn * u)};
  });
  addFox(assets + "/models/fox-normal/fox-normal.gltf");
  std::vector<ShapeVertex> corners;
  for (const auto& [x, y] : {std::pair{-1.f, -1.f}, std::pair{1.f, -1.f},
                             std::pair{1.f, 1.f}, std::pair{-1.f, 1.f}}) {
    corners.push_back({glm::vec4(x, y, 0.f, 0.5f + 0.5f * x),
                       glm::vec4(0.f, 0.f, -1.f, 0.5f + 0.5f * y)});
  }
  quad = addMesh(corners, {0, 1, 2, 0, 2, 3});
}

void ShapeSet::upload(bool rayTracing) {
  const vk::BufferUsageFlags usage =
      vk::BufferUsageFlagBits::eStorageBuffer |
      (rayTracing ? vk::BufferUsageFlagBits::eShaderDeviceAddress |
                        vk::BufferUsageFlagBits::
                            eAccelerationStructureBuildInputReadOnlyKHR
                  : vk::BufferUsageFlags{});
  vertexBuffer = vgeu::createDeviceBuffer(
      device, allocator, queue, commandPool, allVertices.data(),
      allVertices.size() * sizeof(ShapeVertex), usage);
  indexBuffer = vgeu::createDeviceBuffer(
      device, allocator, queue, commandPool, allIndices.data(),
      allIndices.size() * sizeof(uint32_t),
      usage | vk::BufferUsageFlagBits::eIndexBuffer);
  if (rayTracing) {
    const vk::DeviceAddress vertexAddress = getAddress(device, *vertexBuffer);
    const vk::DeviceAddress indexAddress = getAddress(device, *indexBuffer);
    for (const Mesh& mesh : meshes) {
      bottomLevels.push_back(std::make_unique<AccelerationStructure>(
          physicalDevice, device, allocator, queue, commandPool,
          AccelerationStructure::Mesh{
              vertexAddress + mesh.firstVertex * sizeof(ShapeVertex),
              sizeof(ShapeVertex), mesh.vertexCount,
              indexAddress + mesh.firstIndex * sizeof(uint32_t),
              mesh.indexCount / 3}));
    }
  }
}

// ---------------------------------------------------------------------------
// Meshes

uint32_t ShapeSet::addMesh(const std::vector<ShapeVertex>& meshVertices,
                           std::vector<uint32_t> meshIndices) {
  // Every triangle the same way around, seen from outside. Then the GPU can
  // tell the front from the back.
  for (size_t i = 0; i + 2 < meshIndices.size(); i += 3) {
    const ShapeVertex& a = meshVertices[meshIndices[i]];
    const ShapeVertex& b = meshVertices[meshIndices[i + 1]];
    const ShapeVertex& c = meshVertices[meshIndices[i + 2]];
    const glm::vec3 n = glm::cross(glm::vec3(b.positionU - a.positionU),
                                   glm::vec3(c.positionU - a.positionU));
    if (glm::dot(n, glm::vec3(a.normalV + b.normalV + c.normalV)) < 0.f)
      std::swap(meshIndices[i + 1], meshIndices[i + 2]);
  }
  meshes.push_back({static_cast<uint32_t>(allVertices.size()),
                    static_cast<uint32_t>(meshVertices.size()),
                    static_cast<uint32_t>(allIndices.size()),
                    static_cast<uint32_t>(meshIndices.size())});
  allVertices.insert(allVertices.end(), meshVertices.begin(),
                     meshVertices.end());
  allIndices.insert(allIndices.end(), meshIndices.begin(), meshIndices.end());
  return static_cast<uint32_t>(meshes.size() - 1);
}

// A surface given by a function of two numbers from 0 to 1
uint32_t ShapeSet::addGrid(
    uint32_t columns, uint32_t rows,
    const std::function<glm::vec3(float, float)>& position) {
  std::vector<ShapeVertex> gridVertices;
  std::vector<uint32_t> gridIndices;
  for (uint32_t row = 0; row <= rows; row++) {
    for (uint32_t c = 0; c <= columns; c++) {
      const float u = float(c) / columns, v = float(row) / rows;
      const float e = 1e-3f;
      // Not exactly at a pole, there one of the directions has no length.
      const float vn = std::clamp(v, 0.002f, 0.998f);
      const glm::vec3 n =
          glm::normalize(glm::cross(position(u, vn + e) - position(u, vn - e),
                                    position(u + e, vn) - position(u - e, vn)));
      gridVertices.push_back({glm::vec4(position(u, v), u), glm::vec4(n, v)});
      if (row == rows || c == columns) continue;
      const uint32_t a = row * (columns + 1) + c, b = a + columns + 1;
      for (const uint32_t index : {a, a + 1, b, b, a + 1, b + 1})
        gridIndices.push_back(index);
    }
  }
  // The largest radius from the vertical axis is outside: is the normal there
  // turned out as well?
  const auto outermost =
      std::max_element(gridVertices.begin(), gridVertices.end(),
                       [](const ShapeVertex& a, const ShapeVertex& b) {
                         return glm::length(glm::vec3(a.positionU)) <
                                glm::length(glm::vec3(b.positionU));
                       });
  if (glm::dot(glm::vec3(outermost->normalV), glm::vec3(outermost->positionU)) <
      0.f) {
    for (ShapeVertex& vertex : gridVertices)
      vertex.normalV = glm::vec4(-glm::vec3(vertex.normalV), vertex.normalV.w);
  }
  return addMesh(gridVertices, gridIndices);
}

uint32_t ShapeSet::addBox() {
  std::vector<ShapeVertex> boxVertices;
  std::vector<uint32_t> boxIndices;
  for (int axis = 0; axis < 3; axis++) {
    for (const float side : {-1.f, 1.f}) {
      glm::vec3 n{0.f}, a{0.f}, b{0.f};
      n[axis] = side;
      a[(axis + 1) % 3] = 1.f;
      b[(axis + 2) % 3] = 1.f;
      const auto first = static_cast<uint32_t>(boxVertices.size());
      for (const auto& [s, t] : {std::pair{-1.f, -1.f}, std::pair{1.f, -1.f},
                                 std::pair{1.f, 1.f}, std::pair{-1.f, 1.f}}) {
        boxVertices.push_back({glm::vec4(n + a * s + b * t, 0.5f + 0.5f * s),
                               glm::vec4(n, 0.5f + 0.5f * t)});
      }
      for (const uint32_t index : {0u, 1u, 2u, 0u, 2u, 3u})
        boxIndices.push_back(first + index);
    }
  }
  return addMesh(boxVertices, boxIndices);
}

// One unit high, its feet at the origin, looking along +z
void ShapeSet::addFox(const std::string& path) {
  foxModel = std::make_unique<vgeu::glTF::Model>(device, allocator, queue,
                                                 commandPool, 1);
  std::vector<vgeu::glTF::Vertex> source;
  std::vector<uint32_t> sourceIndices;
  foxModel->loadFromFile(path, vgeu::FileLoadingFlagBits::kPreTransformVertices,
                         1.f, &source, &sourceIndices);
  texture = foxModel->getMaterials().front().baseColorTexture->descriptorInfo;
  glm::vec3 low{std::numeric_limits<float>::max()}, high{-low};
  for (const auto& vertex : source) {
    low = glm::min(low, glm::vec3(vertex.pos));
    high = glm::max(high, glm::vec3(vertex.pos));
  }
  const glm::vec3 center = 0.5f * (low + high);
  const float scale = 1.f / (high.y - low.y);
  std::vector<ShapeVertex> foxVertices;
  for (const auto& vertex : source) {
    // In the file up is +y.
    const glm::vec3 p =
        (glm::vec3(vertex.pos) - glm::vec3{center.x, low.y, center.z}) *
        glm::vec3{scale, -scale, scale};
    const glm::vec3 n = glm::vec3(vertex.normal) * glm::vec3{1.f, -1.f, 1.f};
    foxVertices.push_back(
        {glm::vec4(p, vertex.uv.x), glm::vec4(n, vertex.uv.y)});
  }
  fox = addMesh(foxVertices, sourceIndices);
}

uint32_t ShapeSet::addHair(uint32_t strands, uint32_t segments, float length) {
  std::vector<ShapeVertex> hairVertices;
  std::vector<uint32_t> hairIndices;
  vgeu::Random random(7);
  const auto offset = [&] { return 2.f * random.uniform() - 1.f; };
  for (uint32_t i = 0; i < strands; i++) {
    // Points of a spiral from pole to pole lie evenly on a sphere.
    const float y = 1.f - 2.f * (float(i) + 0.5f) / float(strands);
    const float angle = 2.399963f * float(i);
    const float r = std::sqrt(1.f - y * y);
    glm::vec3 p{r * std::cos(angle), y, r * std::sin(angle)};
    glm::vec3 direction =
        glm::normalize(p + 0.35f * glm::vec3{offset(), offset(), offset()});
    const float step =
        length * (0.75f + 0.25f * random.uniform()) / float(segments);
    for (uint32_t k = 0; k <= segments; k++) {
      const float along = float(k) / float(segments);
      for (const float side : {-1.f, 1.f})
        hairVertices.push_back(
            {glm::vec4(p, side), glm::vec4(direction, along)});
      if (k < segments) {
        const auto a = static_cast<uint32_t>(hairVertices.size()) - 2;
        for (const uint32_t index : {a, a + 1, a + 2, a + 2, a + 1, a + 3})
          hairIndices.push_back(index);
      }
      p += step * direction;
      direction = glm::normalize(direction + glm::vec3{0.12f * offset(),
                                                       0.22f + 0.12f * offset(),
                                                       0.12f * offset()});
    }
  }
  // Not addMesh(), which turns triangles by their normals.
  meshes.push_back({static_cast<uint32_t>(allVertices.size()),
                    static_cast<uint32_t>(hairVertices.size()),
                    static_cast<uint32_t>(allIndices.size()),
                    static_cast<uint32_t>(hairIndices.size())});
  allVertices.insert(allVertices.end(), hairVertices.begin(),
                     hairVertices.end());
  allIndices.insert(allIndices.end(), hairIndices.begin(), hairIndices.end());
  return static_cast<uint32_t>(meshes.size() - 1);
}

}  // namespace vge
