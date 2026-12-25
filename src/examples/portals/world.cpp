#include "world.hpp"

#include "vgeu_build.hpp"

// libs
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

// std
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>

namespace vge {
namespace {

constexpr float kFarPlace = 60.f;  // x of the second place

// Height above the floor instead of y, which points down
glm::vec3 at(float x, float height, float z) { return {x, -height, z}; }

glm::mat4 place(glm::vec3 position, float turn, glm::vec3 scale) {
  glm::mat4 m = glm::translate(glm::mat4{1.f}, position);
  m = glm::rotate(m, turn, glm::vec3{0.f, 1.f, 0.f});
  return glm::scale(m, scale);
}

// Coordinates on a surface: right, up, normal and center
glm::mat4 frameOf(const Surface& s) {
  return glm::mat4(
      glm::vec4(glm::vec3(s.right), 0.f), glm::vec4(glm::vec3(s.up), 0.f),
      glm::vec4(glm::vec3(s.normal), 0.f), glm::vec4(glm::vec3(s.center), 1.f));
}

}  // namespace

World::World(const vk::raii::PhysicalDevice& physicalDevice,
             const vk::raii::Device& device, VmaAllocator allocator,
             const vk::raii::Queue& queue,
             const vk::raii::CommandPool& commandPool,
             const std::string& assets, const WorldSettings& settings,
             bool rayTracing)
    : device(device),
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

  addSurfaces(settings);
  addPlaces();
  fixedObjects = objects.size();

  const vk::BufferUsageFlags usage =
      vk::BufferUsageFlagBits::eStorageBuffer |
      (rayTracing ? vk::BufferUsageFlagBits::eShaderDeviceAddress |
                        vk::BufferUsageFlagBits::
                            eAccelerationStructureBuildInputReadOnlyKHR
                  : vk::BufferUsageFlags{});
  vertexBuffer = vgeu::createDeviceBuffer(
      device, allocator, queue, commandPool, vertices.data(),
      vertices.size() * sizeof(WorldVertex), usage);
  indexBuffer = vgeu::createDeviceBuffer(
      device, allocator, queue, commandPool, indices.data(),
      indices.size() * sizeof(uint32_t),
      usage | vk::BufferUsageFlagBits::eIndexBuffer);
  if (rayTracing) {
    const vk::DeviceAddress vertexAddress = getAddress(device, *vertexBuffer);
    const vk::DeviceAddress indexAddress = getAddress(device, *indexBuffer);
    for (const Mesh& mesh : meshes) {
      bottomLevels.push_back(std::make_unique<AccelerationStructure>(
          physicalDevice, device, allocator, queue, commandPool,
          AccelerationStructure::Mesh{
              vertexAddress + mesh.firstVertex * sizeof(WorldVertex),
              sizeof(WorldVertex), mesh.vertexCount,
              indexAddress + mesh.firstIndex * sizeof(uint32_t),
              mesh.indexCount / 3}));
    }
  }
  update(0.f, false);
}

// ---------------------------------------------------------------------------
// Mirrors, panes and portals

uint32_t World::addSurface(SurfaceKind kind, glm::vec3 center, float turn,
                           float halfWidth, float halfHeight, glm::vec3 color) {
  const auto index = static_cast<uint32_t>(surfaces.size());
  const glm::vec3 up{0.f, -1.f, 0.f};
  const glm::vec3 normal{std::sin(turn), 0.f, -std::cos(turn)};
  Surface s;
  s.center = glm::vec4(center, static_cast<float>(kind));
  s.right = glm::vec4(glm::cross(up, normal), halfWidth);
  s.up = glm::vec4(up, halfHeight);
  s.normal = glm::vec4(normal, static_cast<float>(index));
  s.color = glm::vec4(color, kind == SurfaceKind::kMirror ? 0.f : 1.f);
  // A mirror: into the coordinates of the surface, turn the normal around, and
  // back
  const glm::mat4 frame = frameOf(s);
  s.transform = frame * glm::scale(glm::mat4{1.f}, glm::vec3{1.f, 1.f, -1.f}) *
                glm::inverse(frame);
  s.inverseTransform = glm::inverse(s.transform);
  surfaces.push_back(s);
  return index;
}

void World::addFrame(const Surface& s, glm::vec3 color, float glow,
                     float width) {
  const glm::mat4 frame = frameOf(s);
  const float w = s.right.w, h = s.up.w;
  const auto bar = [&](float x, float y, float halfX, float halfY) {
    addObject(box,
              glm::scale(glm::translate(frame, glm::vec3{x, y, 0.f}),
                         glm::vec3{halfX, halfY, width}),
              color, 0, glow);
  };
  for (const float side : {-1.f, 1.f}) {
    bar(side * (w + width), 0.f, width, h + 2.f * width);
    bar(0.f, side * (h + width), w, width);
  }
}

void World::addSurfaces(const WorldSettings& settings) {
  const glm::vec3 silver{0.45f, 0.48f, 0.5f};
  const auto addMirror = [&](glm::vec3 center, float turn) {
    const Surface s = surfaces[addSurface(SurfaceKind::kMirror, center, turn,
                                          1.05f, 1.35f, silver)];
    addFrame(s, {0.45f, 0.3f, 0.16f}, 0.f, 0.06f);
    // Light must not come in from behind.
    addObject(
        box,
        glm::scale(glm::translate(frameOf(s), glm::vec3{0.f, 0.f, -0.04f}),
                   glm::vec3{s.right.w, s.up.w, 0.02f}),
        {0.3f, 0.2f, 0.12f});
  };
  if (settings.mirror) {
    const float turn = 0.95f;
    const glm::vec3 center = at(-3.3f, 1.5f, 2.6f);
    addMirror(center, turn);
    if (settings.secondMirror) {
      const glm::vec3 normal{std::sin(turn), 0.f, -std::cos(turn)};
      addMirror(center + 4.6f * normal, turn + glm::pi<float>());
    }
  }
  if (settings.portals) {
    firstPortal = static_cast<int>(surfaces.size());
    const glm::vec3 blue{0.1f, 0.4f, 1.f}, orange{1.f, 0.42f, 0.06f};
    const uint32_t a = addSurface(SurfaceKind::kPortal, at(0.f, 1.3f, 3.2f),
                                  0.f, 0.95f, 1.2f, blue);
    const uint32_t b =
        settings.facingPortals
            ? addSurface(SurfaceKind::kPortal, at(0.f, 1.3f, -2.4f),
                         glm::pi<float>(), 0.95f, 1.2f, orange)
            : addSurface(SurfaceKind::kPortal, at(kFarPlace, 1.3f, -2.5f),
                         glm::pi<float>() + 0.5f, 0.95f, 1.2f, orange);
    // Who walks into one of them against its normal comes out of the other one
    // along its normal: half a turn between the coordinates of both.
    const glm::mat4 half =
        glm::scale(glm::mat4{1.f}, glm::vec3{-1.f, 1.f, -1.f});
    for (const auto& [from, to] : {std::pair{a, b}, std::pair{b, a}}) {
      Surface& s = surfaces[from];
      s.normal.w = static_cast<float>(to);
      s.transform = frameOf(surfaces[to]) * half * glm::inverse(frameOf(s));
      s.inverseTransform = glm::inverse(s.transform);
      addFrame(s, glm::vec3(s.color), 0.9f, 0.05f);
    }
  }
  if (settings.windows) {
    for (const auto& [kind, x] : {std::pair{SurfaceKind::kWindow, 2.3f},
                                  std::pair{SurfaceKind::kFrosted, 4.3f}}) {
      const Surface s = surfaces[addSurface(kind, at(x, 1.35f, 1.2f), 0.f,
                                            0.95f, 1.2f, {0.6f, 0.68f, 0.7f})];
      addFrame(s, {0.8f, 0.8f, 0.78f}, 0.f, 0.05f);
    }
  }
}

// ---------------------------------------------------------------------------
// Objects

void World::addPlaces() {
  const float f = kFarPlace;
  // Here: noon, a floor of tiles
  addObject(box, place(at(0.f, -0.1f, 1.f), 0.f, {11.f, 0.1f, 11.f}),
            {0.62f, 0.62f, 0.6f}, 1);
  addObject(sphere, place(at(-1.5f, 0.45f, 0.6f), 0.f, glm::vec3{0.45f}),
            {0.8f, 0.16f, 0.1f});
  addObject(torus, place(at(2.f, 0.95f, 3.6f), 0.5f, glm::vec3{0.7f}),
            {0.95f, 0.65f, 0.1f});
  addObject(box, place(at(3.3f, 0.5f, 2.9f), 0.6f, glm::vec3{0.5f}),
            {0.12f, 0.45f, 0.42f});
  addObject(sphere, place(at(4.5f, 0.7f, 2.2f), 0.f, glm::vec3{0.7f}),
            {0.18f, 0.3f, 0.75f});
  addObject(sphere, place(at(5.1f, 0.35f, 4.4f), 0.f, glm::vec3{0.35f}),
            {0.85f, 0.3f, 0.5f});
  for (const float x : {-6.f, -2.2f, 2.2f, 6.f}) {
    addObject(column, place(at(x, 1.7f, 7.5f), 0.f, {0.28f, 1.7f, 0.28f}),
              {0.78f, 0.76f, 0.7f});
    addObject(box, place(at(x, 3.5f, 7.5f), 0.f, {0.42f, 0.1f, 0.42f}),
              {0.78f, 0.76f, 0.7f});
  }
  addObject(box, place(at(0.f, 3.75f, 7.5f), 0.f, {6.6f, 0.15f, 0.45f}),
            {0.7f, 0.68f, 0.62f});
  // What the mirror shows is behind the camera.
  addObject(box, place(at(2.4f, 0.9f, -4.2f), 0.3f, {0.35f, 0.9f, 0.35f}),
            {0.15f, 0.5f, 0.2f});
  addObject(knot, place(at(2.4f, 2.4f, -4.2f), 0.3f, glm::vec3{0.6f}),
            {0.75f, 0.25f, 0.7f});
  addObject(sphere, place(at(-0.8f, 0.6f, -4.8f), 0.f, glm::vec3{0.6f}),
            {0.9f, 0.8f, 0.3f});

  // There: a desert in the evening
  addObject(box, place(at(f, -0.1f, 1.f), 0.f, {11.f, 0.1f, 11.f}),
            {0.78f, 0.5f, 0.3f});
  addObject(knot, place(at(f + 1.6f, 1.75f, 3.4f), 0.4f, glm::vec3{1.3f}),
            {0.2f, 0.55f, 0.6f});
  addObject(box, place(at(f + 1.6f, 0.4f, 3.4f), 0.4f, {0.8f, 0.4f, 0.8f}),
            {0.55f, 0.35f, 0.28f});
  for (int i = 0; i < 9; i++) {
    const float angle = 0.698f * i;
    addObject(column,
              place(at(f + 7.5f * std::sin(angle), 1.3f + 0.35f * (i % 3),
                       1.f + 7.5f * std::cos(angle)),
                    0.f, {0.35f, 1.3f + 0.35f * (i % 3), 0.35f}),
              {0.72f, 0.45f, 0.33f});
  }
  addObject(sphere, place(at(f - 2.4f, 0.8f, 2.8f), 0.f, glm::vec3{0.8f}),
            {0.9f, 0.86f, 0.8f});
  addObject(sphere, place(at(f - 0.6f, 0.25f, 0.7f), 0.f, glm::vec3{0.25f}),
            {0.8f, 0.2f, 0.12f});
}

void World::update(float time, bool foxWalks) {
  const glm::vec4 all{0.f, 0.f, 0.f, 1.f};
  objects.resize(fixedObjects);
  indexCounts.resize(fixedObjects);
  instances.resize(std::min(instances.size(), fixedObjects));
  const float size = 1.15f;
  if (!foxWalks || firstPortal < 0) {
    addObject(fox, place(at(0.75f, 0.f, 1.1f), 2.3f, glm::vec3{size}),
              glm::vec3{1.f}, 2);
  } else {
    // A figure eight around the middle of the portal. It is behind the portal
    // for one half of the way, that is in the other place.
    const Surface& s = surfaces[firstPortal];
    const float t = 0.55f * time;
    const auto way = [&](float t) {
      return glm::vec3(s.center) * glm::vec3{1.f, 0.f, 1.f} +
             glm::vec3(s.right) * (0.75f * std::sin(2.f * t)) +
             glm::vec3(s.normal) * (2.3f * std::sin(t));
    };
    const glm::vec3 p = way(t);
    const glm::vec3 forward = way(t + 0.01f) - way(t - 0.01f);
    const float hop = 0.05f * std::abs(std::sin(7.f * time));
    const glm::mat4 model =
        place(p - glm::vec3{0.f, hop, 0.f}, std::atan2(forward.x, forward.z),
              glm::vec3{size});
    const auto front = [](const Surface& surface) {
      const glm::vec3 n = glm::vec3(surface.normal);
      return glm::vec4(n, -glm::dot(n, glm::vec3(surface.center)));
    };
    const float distance = glm::dot(front(s), glm::vec4(p, 1.f));
    const float reach = 1.1f;  // half of the fox, and a bit
    const bool halfway = std::abs(distance) < reach;
    // The same fox on both sides, each cut off where the portal is
    if (distance > -reach) {
      addObject(fox, model, glm::vec3{1.f}, 2, 0.f, halfway ? front(s) : all);
    }
    if (distance < reach) {
      addObject(fox, s.transform * model, glm::vec3{1.f}, 2, 0.f,
                halfway ? front(surfaces[s.exit()]) : all);
    }
  }
  if (!bottomLevels.empty()) {
    instances.clear();
    for (size_t i = 0; i < objects.size(); i++) {
      AccelerationStructure::Instance instance;
      instance.transform = objects[i].model;
      instance.index = static_cast<uint32_t>(i);
      instance.opaque = objects[i].clip == all;
      const auto mesh = std::find_if(
          meshes.begin(), meshes.end(),
          [&](const Mesh& m) { return m.firstIndex == objects[i].firstIndex; });
      instance.mesh = bottomLevels[mesh - meshes.begin()].get();
      instances.push_back(instance);
    }
  }
}

void World::addObject(uint32_t mesh, const glm::mat4& model, glm::vec3 color,
                      uint32_t pattern, float glow, glm::vec4 clip) {
  WorldObject object;
  object.model = model;
  object.color = glm::vec4(color, glow);
  object.clip = clip;
  object.firstIndex = meshes[mesh].firstIndex;
  object.firstVertex = meshes[mesh].firstVertex;
  object.pattern = pattern;
  objects.push_back(object);
  indexCounts.push_back(meshes[mesh].indexCount);
}

// ---------------------------------------------------------------------------
// Meshes

uint32_t World::addMesh(const std::vector<WorldVertex>& meshVertices,
                        std::vector<uint32_t> meshIndices) {
  // Every triangle the same way around, seen from outside. Then the GPU can
  // tell the front from the back.
  for (size_t i = 0; i + 2 < meshIndices.size(); i += 3) {
    const WorldVertex& a = meshVertices[meshIndices[i]];
    const WorldVertex& b = meshVertices[meshIndices[i + 1]];
    const WorldVertex& c = meshVertices[meshIndices[i + 2]];
    const glm::vec3 n = glm::cross(glm::vec3(b.positionU - a.positionU),
                                   glm::vec3(c.positionU - a.positionU));
    if (glm::dot(n, glm::vec3(a.normalV + b.normalV + c.normalV)) < 0.f)
      std::swap(meshIndices[i + 1], meshIndices[i + 2]);
  }
  meshes.push_back({static_cast<uint32_t>(vertices.size()),
                    static_cast<uint32_t>(meshVertices.size()),
                    static_cast<uint32_t>(indices.size()),
                    static_cast<uint32_t>(meshIndices.size())});
  vertices.insert(vertices.end(), meshVertices.begin(), meshVertices.end());
  indices.insert(indices.end(), meshIndices.begin(), meshIndices.end());
  return static_cast<uint32_t>(meshes.size() - 1);
}

// A surface given by a function of two numbers from 0 to 1
uint32_t World::addGrid(
    uint32_t columns, uint32_t rows,
    const std::function<glm::vec3(float, float)>& position) {
  std::vector<WorldVertex> gridVertices;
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
                       [](const WorldVertex& a, const WorldVertex& b) {
                         return glm::length(glm::vec3(a.positionU)) <
                                glm::length(glm::vec3(b.positionU));
                       });
  if (glm::dot(glm::vec3(outermost->normalV), glm::vec3(outermost->positionU)) <
      0.f) {
    for (WorldVertex& vertex : gridVertices)
      vertex.normalV = glm::vec4(-glm::vec3(vertex.normalV), vertex.normalV.w);
  }
  return addMesh(gridVertices, gridIndices);
}

uint32_t World::addBox() {
  std::vector<WorldVertex> boxVertices;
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
void World::addFox(const std::string& path) {
  foxModel = std::make_unique<vgeu::glTF::Model>(device, allocator, queue,
                                                 commandPool, 1);
  std::vector<vgeu::glTF::Vertex> source;
  std::vector<uint32_t> sourceIndices;
  foxModel->loadFromFile(path, vgeu::FileLoadingFlagBits::kPreTransformVertices,
                         1.f, &source, &sourceIndices);
  foxTexture =
      foxModel->getMaterials().front().baseColorTexture->descriptorInfo;
  glm::vec3 low{std::numeric_limits<float>::max()}, high{-low};
  for (const auto& vertex : source) {
    low = glm::min(low, glm::vec3(vertex.pos));
    high = glm::max(high, glm::vec3(vertex.pos));
  }
  const glm::vec3 center = 0.5f * (low + high);
  const float scale = 1.f / (high.y - low.y);
  std::vector<WorldVertex> foxVertices;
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

}  // namespace vge
