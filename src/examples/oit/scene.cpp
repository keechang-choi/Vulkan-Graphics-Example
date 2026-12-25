#include "scene.hpp"

// libs
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

// std
#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>

namespace vge {
namespace {

// Height above the floor instead of y, which points down
glm::vec3 at(float x, float height, float z) { return {x, -height, z}; }

glm::mat4 place(glm::vec3 position, float turn, glm::vec3 scale) {
  glm::mat4 m = glm::translate(glm::mat4{1.f}, position);
  m = glm::rotate(m, turn, glm::vec3{0.f, 1.f, 0.f});
  return glm::scale(m, scale);
}

const glm::vec3 kGlassPlace = at(-0.9f, 1.f, 1.f);
const glm::vec3 kSmokePlace = at(3.6f, 1.1f, 1.6f);
const glm::vec3 kHairPlace = at(-4.6f, 0.9f, 1.2f);
constexpr float kHairWidth = 0.0035f;

std::vector<Scene::Run> runsOf(const std::vector<uint32_t>& meshes,
                               size_t first, size_t end) {
  std::vector<Scene::Run> runs;
  for (size_t i = first; i < end; i++) {
    if (runs.empty() || runs.back().mesh != meshes[i])
      runs.push_back({meshes[i], static_cast<uint32_t>(i), 0});
    runs.back().count++;
  }
  return runs;
}

}  // namespace

Scene::Scene(const vk::raii::PhysicalDevice& physicalDevice,
             const vk::raii::Device& device, VmaAllocator allocator,
             const vk::raii::Queue& queue,
             const vk::raii::CommandPool& commandPool,
             const std::string& assets, const std::string& name, int puffs,
             bool rayTracing)
    : shapes(physicalDevice, device, allocator, queue, commandPool, assets),
      glass(name == "glass" || name == "all"),
      smoke(name == "smoke" || name == "all"),
      hair(name == "hair" || name == "all"),
      puffs(puffs) {
  if (hair) strands = shapes.addHair(9000, 8, 0.75f);
  shapes.upload(rayTracing);

  const auto solid = [&](uint32_t mesh, const glm::mat4& model, glm::vec3 color,
                         Pattern pattern = Pattern::kPlain) {
    add(mesh, model, glm::vec4(color, 1.f), pattern, 1.f);
  };
  solid(shapes.box, place(at(0.f, -0.1f, 2.f), 0.f, {12.f, 0.1f, 9.f}),
        {0.62f, 0.62f, 0.6f}, Pattern::kChecker);
  for (int i = 0; i < 7; i++) {
    const float x = -7.2f + 2.4f * i;
    solid(
        shapes.column, place(at(x, 1.6f, 5.6f), 0.f, {0.25f, 1.6f, 0.25f}),
        i % 2 ? glm::vec3{0.75f, 0.72f, 0.66f} : glm::vec3{0.3f, 0.36f, 0.45f});
    solid(shapes.box, place(at(x, 3.3f, 5.6f), 0.f, {0.36f, 0.1f, 0.36f}),
          {0.75f, 0.72f, 0.66f});
  }
  if (glass) {
    solid(shapes.sphere, place(at(-2.2f, 0.35f, 2.6f), 0.f, glm::vec3{0.35f}),
          {0.9f, 0.7f, 0.15f});
    solid(shapes.torus, place(at(0.7f, 0.7f, 2.9f), 0.4f, glm::vec3{0.5f}),
          {0.85f, 0.2f, 0.12f});
  }
  if (smoke) {
    solid(shapes.fox,
          place(kSmokePlace * glm::vec3{1.f, 0.f, 1.f}, 2.4f, glm::vec3{1.2f}),
          glm::vec3{1.f}, Pattern::kTextured);
  }
  if (hair) {
    // The heads below the hair
    for (const float side : {-1.f, 1.f})
      solid(shapes.sphere,
            place(kHairPlace + glm::vec3{0.85f * side, 0.1f, 0.4f * side}, 0.f,
                  glm::vec3{0.5f}),
            {0.35f, 0.22f, 0.16f});
  }
  opaqueCount = objects.size();
  opaque = runsOf(meshes, 0, opaqueCount);
}

glm::vec3 Scene::middle() const {
  if (glass && smoke) return at(-0.5f, 1.f, 1.2f);
  return glass ? kGlassPlace : smoke ? kSmokePlace : kHairPlace;
}

void Scene::add(uint32_t mesh, const glm::mat4& model, glm::vec4 color,
                Pattern pattern, float radius, glm::vec4 material) {
  SceneObject object;
  object.model = object.previousModel = model;
  object.color = color;
  object.material = material;
  object.pattern = static_cast<uint32_t>(pattern);
  objects.push_back(object);
  meshes.push_back(mesh);
  radii.push_back(radius);
}

void Scene::addTransparent(float time) {
  if (glass) {
    // Three panes through the same axis. None of them is in front of the
    // others, so no order of the panes is right.
    const std::array<glm::vec4, 3> colors{glm::vec4{0.9f, 0.12f, 0.1f, 0.5f},
                                          glm::vec4{0.1f, 0.7f, 0.2f, 0.5f},
                                          glm::vec4{0.12f, 0.25f, 0.95f, 0.5f}};
    for (int i = 0; i < 3; i++) {
      const float turn = 0.35f + i * glm::pi<float>() / 3.f;
      add(shapes.quad, place(at(-2.2f, 1.f, 0.9f), turn, {0.85f, 0.95f, 1.f}),
          colors[i], Pattern::kPlain, 1.3f, {0.15f, 0.f, 0.f, 0.f});
    }
    add(shapes.fox, place(at(0.1f, 0.f, 1.2f), 2.2f, glm::vec3{1.35f}),
        {0.75f, 0.95f, 1.f, 0.45f}, Pattern::kTextured, 1.4f,
        {0.2f, 0.f, 0.f, 0.f});
    for (int i = 0; i < 9; i++) {
      const float phase = 2.4f * i, t = 0.35f * time + phase;
      const float size = 0.14f + 0.05f * static_cast<float>(i % 4);
      add(shapes.sphere,
          place(
              at(-1.f + 2.1f * std::sin(0.61f * phase + 0.2f * t),
                 1.05f + 0.75f * std::sin(t), 0.6f + 0.9f * std::cos(0.7f * t)),
              0.f, glm::vec3{size}),
          {1.f, 1.f, 1.f, 0.06f}, Pattern::kBubble, size);
    }
  }
  if (hair) {
    const std::array<glm::vec4, 2> colors{glm::vec4{0.85f, 0.5f, 0.16f, 0.7f},
                                          glm::vec4{0.16f, 0.4f, 0.85f, 0.7f}};
    for (int i = 0; i < 2; i++) {
      const float side = i ? 1.f : -1.f;
      add(strands,
          place(kHairPlace + glm::vec3{0.85f * side, 0.1f, 0.4f * side},
                0.1f * std::sin(time), glm::vec3{0.5f}),
          colors[i], Pattern::kHair, 1.f, {0.5f, 0.f, kHairWidth, 0.f});
    }
  }
  if (smoke) {
    for (int i = 0; i < puffs; i++) {
      const float lot = glm::fract(0.61803f * i);
      const float age = glm::fract(lot + 0.07f * time);
      const float side = i % 2 ? 1.f : -1.f;
      // Two columns that wind around each other
      const float turn = 5.f * age + side * glm::half_pi<float>() + 0.3f * time;
      const float spread = 0.12f + 0.4f * age;
      const float wobble = glm::two_pi<float>() * glm::fract(0.7548f * i);
      const glm::vec3 p =
          kSmokePlace +
          glm::vec3{0.42f * std::cos(turn) + spread * std::cos(wobble),
                    0.95f - 2.1f * age,
                    0.42f * std::sin(turn) + spread * std::sin(wobble)};
      const float alpha = 0.38f * (1.f - age) * std::min(age * 10.f, 1.f);
      const glm::vec3 color =
          i % 2 ? glm::vec3{1.f, 0.42f, 0.12f} : glm::vec3{0.16f, 0.42f, 1.f};
      const float size = 0.16f + 0.3f * age;
      add(shapes.quad, place(p, 0.f, glm::vec3{size}), glm::vec4(color, alpha),
          Pattern::kSmoke, size);
    }
  }
}

void Scene::update(float time, glm::vec3 eye, glm::vec3 forward) {
  objects.resize(opaqueCount);
  meshes.resize(opaqueCount);
  radii.resize(opaqueCount);
  addTransparent(time);
  const size_t end = objects.size(), count = end - opaqueCount;
  transparent = runsOf(meshes, opaqueCount, end);

  // The bounds, and the order from back to front by the middle of each object
  const auto start = std::chrono::high_resolution_clock::now();
  std::vector<float> distances(count);
  nearest = 1e9f;
  farthest = 0.f;
  for (size_t i = 0; i < count; i++) {
    const size_t k = opaqueCount + i;
    distances[i] = glm::dot(glm::vec3(objects[k].model[3]) - eye, forward);
    nearest = std::min(nearest, distances[i] - radii[k]);
    farthest = std::max(farthest, distances[i] + radii[k]);
  }
  nearest = std::max(nearest, 0.1f);
  farthest = std::max(farthest, nearest + 0.1f);
  std::vector<uint32_t> order(count);
  std::iota(order.begin(), order.end(), 0u);
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
    return distances[a] > distances[b];
  });
  sortMilliseconds = std::chrono::duration<float, std::milli>(
                         std::chrono::high_resolution_clock::now() - start)
                         .count();
  objects.reserve(end + count);
  for (const uint32_t i : order) {
    objects.push_back(objects[opaqueCount + i]);
    meshes.push_back(meshes[opaqueCount + i]);
  }
  sorted = runsOf(meshes, end, meshes.size());

  if (!shapes.hasStructures()) return;
  instances.clear();
  for (size_t i = opaqueCount; i < end; i++) {
    const auto pattern = static_cast<Pattern>(objects[i].pattern);
    if (pattern == Pattern::kSmoke || pattern == Pattern::kHair) continue;
    AccelerationStructure::Instance instance;
    instance.transform = objects[i].model;
    instance.index = static_cast<uint32_t>(i);
    instance.opaque = false;
    instance.mesh = shapes.structure(meshes[i]);
    instances.push_back(instance);
  }
}

}  // namespace vge
