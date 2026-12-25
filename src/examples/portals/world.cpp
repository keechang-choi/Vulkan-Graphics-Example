#include "world.hpp"

// libs
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

// std
#include <algorithm>
#include <cmath>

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
    : shapes(physicalDevice, device, allocator, queue, commandPool, assets) {
  addSurfaces(settings);
  addPlaces();
  fixedObjects = objects.size();

  shapes.upload(rayTracing);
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
    addObject(shapes.box,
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
        shapes.box,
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
  addObject(shapes.box, place(at(0.f, -0.1f, 1.f), 0.f, {11.f, 0.1f, 11.f}),
            {0.62f, 0.62f, 0.6f}, 1);
  addObject(shapes.sphere, place(at(-1.5f, 0.45f, 0.6f), 0.f, glm::vec3{0.45f}),
            {0.8f, 0.16f, 0.1f});
  addObject(shapes.torus, place(at(2.f, 0.95f, 3.6f), 0.5f, glm::vec3{0.7f}),
            {0.95f, 0.65f, 0.1f});
  addObject(shapes.box, place(at(3.3f, 0.5f, 2.9f), 0.6f, glm::vec3{0.5f}),
            {0.12f, 0.45f, 0.42f});
  addObject(shapes.sphere, place(at(4.5f, 0.7f, 2.2f), 0.f, glm::vec3{0.7f}),
            {0.18f, 0.3f, 0.75f});
  addObject(shapes.sphere, place(at(5.1f, 0.35f, 4.4f), 0.f, glm::vec3{0.35f}),
            {0.85f, 0.3f, 0.5f});
  for (const float x : {-6.f, -2.2f, 2.2f, 6.f}) {
    addObject(shapes.column,
              place(at(x, 1.7f, 7.5f), 0.f, {0.28f, 1.7f, 0.28f}),
              {0.78f, 0.76f, 0.7f});
    addObject(shapes.box, place(at(x, 3.5f, 7.5f), 0.f, {0.42f, 0.1f, 0.42f}),
              {0.78f, 0.76f, 0.7f});
  }
  addObject(shapes.box, place(at(0.f, 3.75f, 7.5f), 0.f, {6.6f, 0.15f, 0.45f}),
            {0.7f, 0.68f, 0.62f});
  // What the mirror shows is behind the camera.
  addObject(shapes.box,
            place(at(2.4f, 0.9f, -4.2f), 0.3f, {0.35f, 0.9f, 0.35f}),
            {0.15f, 0.5f, 0.2f});
  addObject(shapes.knot, place(at(2.4f, 2.4f, -4.2f), 0.3f, glm::vec3{0.6f}),
            {0.75f, 0.25f, 0.7f});
  addObject(shapes.sphere, place(at(-0.8f, 0.6f, -4.8f), 0.f, glm::vec3{0.6f}),
            {0.9f, 0.8f, 0.3f});

  // There: a desert in the evening
  addObject(shapes.box, place(at(f, -0.1f, 1.f), 0.f, {11.f, 0.1f, 11.f}),
            {0.78f, 0.5f, 0.3f});
  addObject(shapes.knot,
            place(at(f + 1.6f, 1.75f, 3.4f), 0.4f, glm::vec3{1.3f}),
            {0.2f, 0.55f, 0.6f});
  addObject(shapes.box,
            place(at(f + 1.6f, 0.4f, 3.4f), 0.4f, {0.8f, 0.4f, 0.8f}),
            {0.55f, 0.35f, 0.28f});
  for (int i = 0; i < 9; i++) {
    const float angle = 0.698f * i;
    addObject(shapes.column,
              place(at(f + 7.5f * std::sin(angle), 1.3f + 0.35f * (i % 3),
                       1.f + 7.5f * std::cos(angle)),
                    0.f, {0.35f, 1.3f + 0.35f * (i % 3), 0.35f}),
              {0.72f, 0.45f, 0.33f});
  }
  addObject(shapes.sphere,
            place(at(f - 2.4f, 0.8f, 2.8f), 0.f, glm::vec3{0.8f}),
            {0.9f, 0.86f, 0.8f});
  addObject(shapes.sphere,
            place(at(f - 0.6f, 0.25f, 0.7f), 0.f, glm::vec3{0.25f}),
            {0.8f, 0.2f, 0.12f});
}

void World::update(float time, bool foxWalks) {
  const glm::vec4 all{0.f, 0.f, 0.f, 1.f};
  objects.resize(fixedObjects);
  objectMeshes.resize(fixedObjects);
  instances.resize(std::min(instances.size(), fixedObjects));
  const float size = 1.15f;
  if (!foxWalks || firstPortal < 0) {
    addObject(shapes.fox, place(at(0.75f, 0.f, 1.1f), 2.3f, glm::vec3{size}),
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
      addObject(shapes.fox, model, glm::vec3{1.f}, 2, 0.f,
                halfway ? front(s) : all);
    }
    if (distance < reach) {
      addObject(shapes.fox, s.transform * model, glm::vec3{1.f}, 2, 0.f,
                halfway ? front(surfaces[s.exit()]) : all);
    }
  }
  if (shapes.hasStructures()) {
    instances.clear();
    for (size_t i = 0; i < objects.size(); i++) {
      AccelerationStructure::Instance instance;
      instance.transform = objects[i].model;
      instance.index = static_cast<uint32_t>(i);
      instance.opaque = objects[i].clip == all;
      instance.mesh = shapes.structure(objectMeshes[i]);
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
  object.firstIndex = shapes[mesh].firstIndex;
  object.firstVertex = shapes[mesh].firstVertex;
  object.pattern = pattern;
  objects.push_back(object);
  objectMeshes.push_back(mesh);
}

}  // namespace vge
