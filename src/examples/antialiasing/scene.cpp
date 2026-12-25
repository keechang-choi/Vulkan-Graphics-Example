#include "scene.hpp"

// libs
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

// std
#include <cmath>

namespace vge {
namespace {

// Height above the floor instead of y, which points down
glm::vec3 at(float x, float height, float z) { return {x, -height, z}; }

glm::mat4 place(glm::vec3 position, float turn, glm::vec3 scale) {
  glm::mat4 m = glm::translate(glm::mat4{1.f}, position);
  m = glm::rotate(m, turn, glm::vec3{0.f, 1.f, 0.f});
  return glm::scale(m, scale);
}

const glm::vec3 kWheel = at(-1.05f, 1.15f, 1.3f);
const glm::vec4 kIron{0.12f, 0.13f, 0.15f, 1.f};

}  // namespace

Scene::Scene(const vk::raii::PhysicalDevice& physicalDevice,
             const vk::raii::Device& device, VmaAllocator allocator,
             const vk::raii::Queue& queue,
             const vk::raii::CommandPool& commandPool,
             const std::string& assets)
    : shapes(physicalDevice, device, allocator, queue, commandPool, assets) {
  const float turn = glm::two_pi<float>();
  const uint32_t ring = shapes.addGrid(128, 10, [=](float u, float v) {
    const float r = 1.f + 0.02f * std::cos(turn * v);
    return glm::vec3{r * std::cos(turn * u), r * std::sin(turn * u),
                     0.02f * std::sin(turn * v)};
  });
  const uint32_t hair = shapes.addHair(5000, 8, 0.8f);
  shapes.upload(false);

  add(shapes.box, place(at(0.f, -0.1f, 14.f), 0.f, {30.f, 0.1f, 22.f}),
      {0.75f, 0.73f, 0.7f, 1.f}, Pattern::kChecker);
  // A Siemens star on a board, turned a little
  const glm::mat4 board =
      place(at(-2.95f, 1.15f, 1.5f), 0.25f, {0.85f, 0.85f, 1.f});
  add(shapes.quad, board, glm::vec4{1.f}, Pattern::kStar);
  add(shapes.box,
      glm::scale(glm::translate(board, {0.f, 0.f, 0.03f}),
                 {1.04f, 1.04f, 0.02f}),
      {0.3f, 0.2f, 0.13f, 1.f});

  // The fence, its posts, and wires above it
  add(shapes.quad, place(at(0.f, 0.9f, 4.2f), 0.f, {6.f, 0.9f, 1.f}),
      {0.5f, 0.52f, 0.55f, 1.f}, Pattern::kFence, {0.4f, 0.6f, 60.f, 9.f});
  for (int i = 0; i < 7; i++) {
    const float x = -6.f + 2.f * i;
    addLine(at(x, 0.f, 4.25f), at(x, 2.9f, 4.25f), 0.035f, kIron);
  }
  for (int i = 0; i < 4; i++) {
    const float h = 2.f + 0.25f * i;
    addLine(at(-6.f, h, 4.25f), at(6.f, h + 0.35f, 4.25f), 0.006f, kIron);
  }
  // Far away
  for (int i = 0; i < 90; i++) {
    const float x = -18.f + 0.4f * i;
    addLine(at(x, 0.f, 16.f), at(x + 0.12f, 2.2f, 16.f), 0.03f,
            i % 2 ? glm::vec4{0.85f, 0.83f, 0.8f, 1.f} : kIron);
  }
  add(shapes.column, place(at(-7.f, 2.6f, 11.f), 0.f, {0.5f, 2.6f, 0.5f}),
      {0.55f, 0.25f, 0.18f, 1.f});

  add(hair, place(at(2.f, 0.5f, 0.9f), 0.f, glm::vec3{0.36f}),
      {0.5f, 0.27f, 0.1f, 1.f}, Pattern::kHair, {0.5f, 0.f, 0.0035f, 0.f});
  add(shapes.sphere, place(at(2.f, 0.5f, 0.9f), 0.f, glm::vec3{0.36f}),
      {0.16f, 0.08f, 0.04f, 1.f});
  // Hammered metal
  add(shapes.knot, place(at(3.35f, 1.f, 1.9f), 0.5f, glm::vec3{0.8f}),
      {0.95f, 0.7f, 0.35f, 1.f}, Pattern::kBumpy, {0.22f, 1.f, 1600.f, 130.f});
  // Neon light in front of a dark wall
  add(shapes.box, place(at(3.9f, 2.5f, 3.6f), 0.f, {0.8f, 0.6f, 0.05f}),
      {0.02f, 0.02f, 0.025f, 1.f});
  add(ring, place(at(3.6f, 2.5f, 3.45f), 0.f, glm::vec3{0.4f}),
      {1.f, 0.25f, 0.1f, 16.f});
  addLine(at(4.2f, 2.1f, 3.45f), at(4.55f, 2.9f, 3.45f), 0.012f,
          {0.15f, 0.6f, 1.f, 16.f});

  firstOfWheel = objects.size();
  const auto part = [&](uint32_t mesh, const glm::mat4& model,
                        glm::vec4 color) {
    wheelParts.push_back(model);
    add(mesh, model, color, Pattern::kPlain, {0.3f, 0.f, 0.f, 0.f});
  };
  part(ring, glm::scale(glm::mat4{1.f}, glm::vec3{0.85f}), kIron);
  part(shapes.sphere, glm::scale(glm::mat4{1.f}, glm::vec3{0.07f}), kIron);
  for (int i = 0; i < 24; i++) {
    glm::mat4 m =
        glm::rotate(glm::mat4{1.f}, turn * i / 24.f, glm::vec3{0.f, 0.f, 1.f});
    m = glm::translate(m, glm::vec3{0.f, 0.43f, 0.f});
    part(shapes.box, glm::scale(m, glm::vec3{0.004f, 0.41f, 0.004f}), kIron);
  }
  endOfWheel = objects.size();
  addLine(kWheel + glm::vec3{-0.35f, 1.15f, 0.05f}, kWheel, 0.02f, kIron);
  addLine(kWheel + glm::vec3{0.35f, 1.15f, 0.05f}, kWheel, 0.02f, kIron);
  fox = add(shapes.fox, foxPlace(0.f), glm::vec4{1.f}, Pattern::kTextured);

  for (size_t i = 0; i < objects.size(); i++) {
    if (runs.empty() || runs.back().mesh != meshes[i])
      runs.push_back({meshes[i], static_cast<uint32_t>(i), 0});
    runs.back().count++;
  }
}

size_t Scene::add(uint32_t mesh, const glm::mat4& model, glm::vec4 color,
                  Pattern pattern, glm::vec4 material) {
  SceneObject object;
  object.model = object.previousModel = model;
  object.color = color;
  object.material = material;
  object.pattern = static_cast<uint32_t>(pattern);
  objects.push_back(object);
  meshes.push_back(mesh);
  return objects.size() - 1;
}

void Scene::addLine(glm::vec3 from, glm::vec3 to, float radius,
                    glm::vec4 color) {
  const glm::vec3 y = 0.5f * (to - from);
  const glm::vec3 x =
      glm::normalize(glm::cross(y, glm::vec3{0.1f, 0.02f, 1.f}));
  const glm::vec3 z = glm::normalize(glm::cross(x, y));
  add(shapes.column,
      glm::mat4(glm::vec4(x * radius, 0.f), glm::vec4(y, 0.f),
                glm::vec4(z * radius, 0.f), glm::vec4(0.5f * (from + to), 1.f)),
      color);
}

glm::mat4 Scene::wheelTurn(float time) const {
  return glm::rotate(glm::translate(glm::mat4{1.f}, kWheel), 0.35f * time,
                     glm::vec3{0.f, 0.f, 1.f});
}

// Runs from side to side and turns around at the ends
glm::mat4 Scene::foxPlace(float time) const {
  const float t = 0.8f * time;
  const auto way = [](float t) {
    return at(0.55f + 0.55f * std::sin(t), 0.f, 1.35f + 0.35f * std::cos(t));
  };
  const glm::vec3 forward = way(t + 0.01f) - way(t - 0.01f);
  return place(
      way(t) - glm::vec3{0.f, 0.05f * std::abs(std::sin(8.f * t)), 0.f},
      std::atan2(forward.x, forward.z), glm::vec3{0.95f});
}

void Scene::update(float time) {
  const auto move = [&](SceneObject& object, const glm::mat4& model) {
    object.previousModel = moved ? object.model : model;
    object.model = model;
  };
  const glm::mat4 turn = wheelTurn(time);
  for (size_t i = firstOfWheel; i < endOfWheel; i++)
    move(objects[i], turn * wheelParts[i - firstOfWheel]);
  move(objects[fox], foxPlace(time));
  moved = true;
}

}  // namespace vge
