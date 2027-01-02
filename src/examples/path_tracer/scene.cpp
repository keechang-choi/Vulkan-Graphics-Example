#include "scene.hpp"

#include "vgeu_build.hpp"

// std
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace vge {
namespace {

SceneMaterial matte(glm::vec3 color) {
  SceneMaterial material;
  material.baseColor = glm::vec4(color, 0.f);
  return material;
}

SceneMaterial metal(glm::vec3 color, float roughness) {
  SceneMaterial material = matte(color);
  material.metallic = 1.f;
  material.roughness = roughness;
  return material;
}

SceneMaterial plastic(glm::vec3 color, float roughness) {
  SceneMaterial material = matte(color);
  material.roughness = roughness;
  return material;
}

SceneMaterial glass(float refraction, float roughness = 0.f,
                    glm::vec3 color = glm::vec3{1.f}) {
  SceneMaterial material;
  material.roughness = roughness;
  material.baseColor = glm::vec4(color, 1.f);
  material.emission.w = refraction;
  return material;
}

glm::mat4 place(glm::vec3 position, float scale, float degrees = 0.f) {
  glm::mat4 m = glm::translate(glm::mat4{1.f}, position);
  m = glm::rotate(m, glm::radians(degrees), glm::vec3{0.f, 1.f, 0.f});
  return glm::scale(m, glm::vec3{scale});
}

const glm::vec3 kGold{1.f, 0.77f, 0.34f};

}  // namespace

const std::vector<std::string>& Scene::names() {
  static const std::vector<std::string> names{"cornell", "spheres", "models",
                                              "lights",  "glass",   "furnace",
                                              "table",   "room"};
  return names;
}

Scene::Scene(const vk::raii::PhysicalDevice& physicalDevice,
             const vk::raii::Device& device, VmaAllocator allocator,
             const vk::raii::Queue& queue,
             const vk::raii::CommandPool& commandPool,
             const std::string& assets, const std::string& name)
    : physicalDevice(physicalDevice),
      device(device),
      allocator(allocator),
      queue(queue),
      commandPool(commandPool),
      assets(assets) {
  if (name == "spheres")
    createSpheres();
  else if (name == "models")
    createModels(false);
  else if (name == "table")
    createModels(true);
  else if (name == "room")
    createRoom();
  else if (name == "lights")
    createLightTest();
  else if (name == "glass")
    createGlass();
  else if (name == "furnace")
    createFurnace();
  else
    createCornellBox();
  upload();
}

// ---------------------------------------------------------------------------
// Scenes

// The classic test: everything about the light is easy to check by eye.
void Scene::createCornellBox() {
  camera = {{0.f, 1.f, -3.75f}, {0.f, 1.f, 0.f}, 38.f, 3.6f};
  const SceneMaterial white = matte({0.73f, 0.73f, 0.73f});
  const glm::vec3 x{2.f, 0.f, 0.f}, y{0.f, 2.f, 0.f}, z{0.f, 0.f, 2.f};
  const glm::vec3 corner{-1.f, 0.f, -1.f};
  // One sided, seen from the inside only: the camera can look through walls.
  const auto wall = [&](glm::vec3 from, glm::vec3 edge1, glm::vec3 edge2,
                        const SceneMaterial& material) {
    addObject(addQuad(from, edge1, edge2), material, glm::mat4{1.f}, true);
  };
  wall(corner, z, x, white);                             // floor
  wall(corner + y, x, z, white);                         // ceiling
  wall(corner + z, y, x, white);                         // back
  wall(corner, y, z, matte({0.65f, 0.05f, 0.05f}));      // left
  wall(corner + x, z, y, matte({0.12f, 0.45f, 0.15f}));  // right
  addLight({-0.3f, 1.98f, -0.3f}, {0.6f, 0.f, 0.f}, {0.f, 0.f, 0.6f},
           glm::vec3{17.f, 12.5f, 7.5f});

  glm::mat4 box = place({-0.38f, 0.6f, 0.38f}, 1.f, 18.f);
  box = glm::scale(box, glm::vec3{0.28f, 0.6f, 0.28f});
  addObject(addBox(), white, box);
  const uint32_t sphere = addSphere();
  addObject(sphere, metal({0.95f, 0.95f, 0.95f}, 0.f),
            place({0.48f, 0.34f, 0.35f}, 0.34f));
  addObject(sphere, glass(1.5f), place({0.12f, 0.27f, -0.42f}, 0.27f));
}

void Scene::createSpheres() {
  camera = {{0.f, 2.6f, -8.6f}, {0.f, 1.25f, 0.f}, 32.f, 8.6f};
  hasSky = true;
  addObject(addQuad({-40.f, 0.f, -40.f}, {0.f, 0.f, 80.f}, {80.f, 0.f, 0.f}),
            plastic({0.35f, 0.35f, 0.36f}, 0.6f));
  const uint32_t sphere = addSphere();
  for (int i = 0; i < 7; i++) {
    const float x = (i - 3) * 1.0f;
    const float roughness = i / 6.f;
    addObject(sphere, metal(kGold, roughness), place({x, 2.55f, 0.6f}, 0.43f));
    addObject(sphere, plastic({0.65f, 0.06f, 0.05f}, roughness),
              place({x, 1.5f, 0.3f}, 0.43f));
    addObject(sphere, glass(1.f + 0.2f * i), place({x, 0.45f, 0.f}, 0.43f));
  }
}

// On a table the scene ends somewhere: radiance_fields learns it from pictures.
void Scene::createModels(bool onTable) {
  camera = {{0.6f, 1.75f, -5.6f}, {0.f, 0.85f, 0.f}, 32.f, 5.2f};
  hasSky = true;
  const SceneMaterial ground = plastic({0.42f, 0.38f, 0.34f}, 0.45f);
  if (onTable) {
    addObject(
        addBox(), ground,
        glm::scale(place({0.f, -0.1f, 0.f}, 1.f), glm::vec3{2.7f, 0.1f, 2.f}));
  } else {
    addObject(addQuad({-40.f, 0.f, -40.f}, {0.f, 0.f, 80.f}, {80.f, 0.f, 0.f}),
              ground);
  }
  SceneMaterial shining;
  shining.emission = glm::vec4(3.f, 3.f, 3.f, 1.5f);
  // It lies on its side in the file.
  const glm::mat3 upright{{0.f, 0.f, -1.f}, {1.f, 0.f, 0.f}, {0.f, -1.f, 0.f}};
  addModel("/models/DamagedHelmet/glTF/DamagedHelmet.gltf", 1.7f,
           {0.f, 0.f, 0.3f}, 195.f, shining, upright);
  addModel("/models/fox-normal/fox-normal.gltf", 1.15f, {-1.75f, 0.f, 0.2f},
           140.f, plastic(glm::vec3{1.f}, 0.8f));
  addModel("/models/apple/food_apple_01_4k.gltf", 0.62f, {1.2f, 0.f, -0.9f},
           30.f, plastic(glm::vec3{1.f}, 0.25f));
  const uint32_t sphere = addSphere();
  addObject(sphere, metal(kGold, 0.15f), place({1.75f, 0.5f, 0.6f}, 0.5f));
  addObject(sphere, glass(1.5f), place({-0.65f, 0.3f, -1.1f}, 0.3f));
}

// Our models in a closed room: most of their light comes from the walls.
void Scene::createRoom() {
  camera = {{0.f, 1.25f, -5.4f}, {0.f, 0.95f, 0.f}, 34.f, 5.2f};
  const SceneMaterial white = matte({0.73f, 0.72f, 0.7f});
  const glm::vec3 x{3.6f, 0.f, 0.f}, y{0.f, 2.4f, 0.f}, z{0.f, 0.f, 3.f};
  const glm::vec3 corner{-1.8f, 0.f, -1.5f};
  const auto wall = [&](glm::vec3 from, glm::vec3 edge1, glm::vec3 edge2,
                        const SceneMaterial& material) {
    addObject(addQuad(from, edge1, edge2), material, glm::mat4{1.f}, true);
  };
  wall(corner, z, x, matte({0.55f, 0.42f, 0.3f}));     // floor
  wall(corner + y, x, z, white);                       // ceiling
  wall(corner + z, y, x, white);                       // back
  wall(corner, y, z, matte({0.7f, 0.12f, 0.08f}));     // left
  wall(corner + x, z, y, matte({0.1f, 0.35f, 0.6f}));  // right
  addLight({-0.4f, 2.38f, -0.4f}, {0.8f, 0.f, 0.f}, {0.f, 0.f, 0.8f},
           glm::vec3{15.f, 12.5f, 9.5f});
  SceneMaterial shining;
  shining.emission = glm::vec4(3.f, 3.f, 3.f, 1.5f);
  const glm::mat3 upright{{0.f, 0.f, -1.f}, {1.f, 0.f, 0.f}, {0.f, -1.f, 0.f}};
  addModel("/models/DamagedHelmet/glTF/DamagedHelmet.gltf", 1.35f,
           {0.15f, 0.f, 0.45f}, 195.f, shining, upright);
  addModel("/models/fox-normal/fox-normal.gltf", 1.05f, {-1.05f, 0.f, -0.1f},
           140.f, plastic(glm::vec3{1.f}, 0.8f));
  addModel("/models/apple/food_apple_01_4k.gltf", 0.5f, {1.05f, 0.f, -0.5f},
           30.f, plastic(glm::vec3{1.f}, 0.25f));
}

// Glass from smooth to rough, in a room with one lamp
void Scene::createGlass() {
  camera = {{0.f, 1.7f, -6.f}, {0.f, 0.75f, 0.f}, 30.f, 6.f};
  addObject(addQuad({-6.f, 0.f, -7.f}, {0.f, 0.f, 9.f}, {12.f, 0.f, 0.f}),
            plastic({0.6f, 0.58f, 0.55f}, 0.5f));
  addObject(addQuad({-6.f, 0.f, 2.f}, {0.f, 5.f, 0.f}, {12.f, 0.f, 0.f}),
            matte({0.35f, 0.45f, 0.55f}));
  const uint32_t box = addBox();
  const uint32_t sphere = addSphere();
  for (int i = 0; i < 9; i++) {
    glm::mat4 bar = place({(i - 4) * 0.62f, 0.75f, 1.2f}, 1.f);
    addObject(box,
              matte(i % 2 ? glm::vec3{0.8f, 0.25f, 0.1f}
                          : glm::vec3{0.1f, 0.3f, 0.6f}),
              glm::scale(bar, glm::vec3{0.12f, 0.75f, 0.05f}));
  }
  for (int i = 0; i < 5; i++) {
    addObject(sphere, glass(1.5f, 0.15f * i),
              place({(i - 2) * 1.05f, 0.47f, -0.3f}, 0.47f));
  }
  addLight({-1.2f, 4.2f, -2.5f}, {2.4f, 0.f, 0.f}, {0.f, 0.f, 1.6f},
           glm::vec3{9.f, 8.2f, 7.f});
}

// White things in white light from everywhere have to disappear. What can be
// seen is a mistake of the material model.
void Scene::createFurnace() {
  camera = {{0.f, 0.5f, -8.f}, {0.f, 0.5f, 0.f}, 32.f, 8.f};
  hasSky = whiteSky = true;
  const uint32_t sphere = addSphere();
  for (int i = 0; i < 7; i++) {
    const float x = (i - 3) * 1.0f, roughness = i / 6.f;
    addObject(sphere, metal(glm::vec3{1.f}, roughness),
              place({x, 1.05f, 0.f}, 0.43f));
    addObject(sphere, glass(1.5f, roughness), place({x, -0.05f, 0.f}, 0.43f));
  }
}

// After Veach 1997: small and large lights, smooth and rough plates. Neither
// way of choosing directions is good for all combinations.
void Scene::createLightTest() {
  camera = {{0.f, 2.4f, -7.5f}, {0.f, 1.1f, 0.f}, 34.f, 7.5f};
  addObject(addQuad({-12.f, 0.f, -12.f}, {0.f, 0.f, 24.f}, {24.f, 0.f, 0.f}),
            matte({0.4f, 0.4f, 0.4f}));
  addObject(addQuad({-12.f, 0.f, 4.f}, {0.f, 12.f, 0.f}, {24.f, 0.f, 0.f}),
            matte({0.4f, 0.4f, 0.4f}));
  const glm::vec3 lightMiddle{0.f, 3.f, 2.6f};
  const std::array<glm::vec3, 4> colors{
      glm::vec3{1.f, 0.55f, 0.35f}, glm::vec3{1.f, 0.9f, 0.45f},
      glm::vec3{0.5f, 1.f, 0.6f}, glm::vec3{0.5f, 0.7f, 1.f}};
  for (int i = 0; i < 4; i++) {
    // The same power from areas of very different size
    const float size = std::array<float, 4>{0.06f, 0.2f, 0.45f, 0.85f}[i];
    const glm::vec3 middle =
        lightMiddle + glm::vec3{(i - 1.5f) * 1.35f, 0.f, 0.f};
    const glm::vec3 forward =
        glm::normalize(glm::vec3{0.f, 0.8f, -0.8f} - middle);
    const glm::vec3 right =
        glm::normalize(glm::cross(glm::vec3{0.f, 1.f, 0.f}, forward));
    const glm::vec3 up = glm::cross(forward, right);
    addLight(middle - 0.5f * size * (right + up), right * size, up * size,
             colors[i] * 3.2f / (size * size));
  }
  for (int i = 0; i < 4; i++) {
    const glm::vec3 middle{0.f, 0.22f + 0.36f * i, -1.7f + 1.05f * i};
    // Turned so that the camera sees the lights in the plate
    const glm::vec3 normal =
        glm::normalize(glm::normalize(camera.position - middle) +
                       glm::normalize(lightMiddle - middle));
    const glm::vec3 right{1.f, 0.f, 0.f};
    const glm::vec3 up = glm::cross(normal, right);
    const float roughness = std::array<float, 4>{0.42f, 0.26f, 0.15f, 0.07f}[i];
    addObject(
        addQuad(middle - 2.4f * right - 0.42f * up, up * 0.84f, right * 4.8f),
        metal({0.75f, 0.75f, 0.75f}, roughness));
  }
}

// ---------------------------------------------------------------------------
// Parts

uint32_t Scene::addMesh(const std::vector<SceneVertex>& meshVertices,
                        const std::vector<uint32_t>& meshIndices) {
  meshes.push_back({static_cast<uint32_t>(vertices.size()),
                    static_cast<uint32_t>(meshVertices.size()),
                    static_cast<uint32_t>(indices.size()),
                    static_cast<uint32_t>(meshIndices.size())});
  vertices.insert(vertices.end(), meshVertices.begin(), meshVertices.end());
  indices.insert(indices.end(), meshIndices.begin(), meshIndices.end());
  return static_cast<uint32_t>(meshes.size() - 1);
}

uint32_t Scene::addQuad(glm::vec3 corner, glm::vec3 edge1, glm::vec3 edge2) {
  const glm::vec3 n = glm::normalize(glm::cross(edge1, edge2));
  return addMesh({{glm::vec4(corner, 0.f), glm::vec4(n, 0.f)},
                  {glm::vec4(corner + edge1, 1.f), glm::vec4(n, 0.f)},
                  {glm::vec4(corner + edge1 + edge2, 1.f), glm::vec4(n, 1.f)},
                  {glm::vec4(corner + edge2, 0.f), glm::vec4(n, 1.f)}},
                 {0, 1, 2, 0, 2, 3});
}

uint32_t Scene::addSphere() {
  constexpr uint32_t kColumns = 128, kRows = 64;
  std::vector<SceneVertex> sphereVertices;
  std::vector<uint32_t> sphereIndices;
  for (uint32_t row = 0; row <= kRows; row++) {
    for (uint32_t column = 0; column <= kColumns; column++) {
      const float u = float(column) / kColumns, v = float(row) / kRows;
      const float theta = v * glm::pi<float>(), phi = u * glm::two_pi<float>();
      const glm::vec3 p{std::sin(theta) * std::cos(phi), std::cos(theta),
                        std::sin(theta) * std::sin(phi)};
      sphereVertices.push_back({glm::vec4(p, u), glm::vec4(p, v)});
      if (row == kRows || column == kColumns) continue;
      const uint32_t a = row * (kColumns + 1) + column, b = a + kColumns + 1;
      for (const uint32_t index : {a, a + 1, b, b, a + 1, b + 1})
        sphereIndices.push_back(index);
    }
  }
  return addMesh(sphereVertices, sphereIndices);
}

uint32_t Scene::addBox() {
  std::vector<SceneVertex> boxVertices;
  std::vector<uint32_t> boxIndices;
  for (int axis = 0; axis < 3; axis++) {
    for (const float side : {-1.f, 1.f}) {
      glm::vec3 n{0.f}, a{0.f}, b{0.f};
      n[axis] = side;
      a[(axis + 1) % 3] = 1.f;
      b[(axis + 2) % 3] = side;
      const uint32_t first = static_cast<uint32_t>(boxVertices.size());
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

void Scene::addObject(uint32_t mesh, const SceneMaterial& material,
                      const glm::mat4& transform, bool oneSided, int light) {
  AccelerationStructure::Instance instance;
  instance.transform = transform;
  instance.index = static_cast<uint32_t>(objects.size());
  instance.oneSided = oneSided;
  // Shadow rays can leave glass out.
  instance.mask = material.baseColor.w > 0.5f ? 0x02 : 0x01;
  instances.push_back(instance);
  instanceMeshes.push_back(mesh);
  objects.push_back({meshes[mesh].firstIndex, meshes[mesh].firstVertex,
                     static_cast<uint32_t>(materials.size()), light});
  materials.push_back(material);
}

void Scene::addLight(glm::vec3 corner, glm::vec3 edge1, glm::vec3 edge2,
                     glm::vec3 emission) {
  const glm::vec3 n = glm::cross(edge1, edge2);
  SceneLight light;
  light.corner = glm::vec4(corner, glm::length(n));
  light.edge1 = glm::vec4(edge1, 0.f);
  light.edge2 = glm::vec4(edge2, 0.f);
  light.emission = glm::vec4(emission, 0.f);
  light.normal = glm::vec4(glm::normalize(n), 0.f);
  SceneMaterial material = matte(glm::vec3{0.f});
  material.emission = glm::vec4(emission, 1.5f);
  // It is also an object, or no ray could see it.
  addObject(addQuad(corner, edge1, edge2), material, glm::mat4{1.f}, false,
            static_cast<int>(lights.size()));
  lights.push_back(light);
}

void Scene::addModel(const std::string& file, float height, glm::vec3 position,
                     float angle, SceneMaterial material,
                     const glm::mat3& turn) {
  auto model = std::make_unique<vgeu::glTF::Model>(device, allocator, queue,
                                                   commandPool, 1);
  // Also the normal map and the others, not only the base color
  std::vector<vgeu::glTF::Vertex> modelVertices;
  std::vector<uint32_t> modelIndices;
  model->loadFromFile(assets + file,
                      vgeu::FileLoadingFlagBits::kPreTransformVertices, 1.f,
                      &modelVertices, &modelIndices);
  glm::vec3 low{std::numeric_limits<float>::max()}, high{-low};
  std::vector<SceneVertex> meshVertices;
  for (const auto& vertex : modelVertices) {
    const glm::vec3 p = turn * glm::vec3(vertex.pos);
    const glm::vec3 n = turn * glm::vec3(vertex.normal);
    low = glm::min(low, p);
    high = glm::max(high, p);
    meshVertices.push_back(
        {glm::vec4(p, vertex.uv.x), glm::vec4(n, vertex.uv.y)});
  }
  const auto& source = model->getMaterials().front();
  const std::array<const vgeu::Texture*, 4> sources{
      source.baseColorTexture, source.metallicRoughnessTexture,
      source.normalTexture, source.emissiveTexture};
  const bool complete = material.emission.x > 0.f;  // all maps are in the file
  for (int i = 0; i < 4; i++) {
    if (!sources[i] || (i > 0 && !complete)) continue;
    material.textures[i] = static_cast<int>(textures.size());
    textures.push_back(sources[i]->descriptorInfo);
  }
  if (complete) material.metallic = material.roughness = 1.f;

  glm::mat4 transform = place(position, height / (high.y - low.y), angle);
  const glm::vec3 center = 0.5f * (low + high);
  transform = glm::translate(transform, -glm::vec3{center.x, low.y, center.z});
  addObject(addMesh(meshVertices, modelIndices), material, transform);
  models.push_back(std::move(model));
}

void Scene::upload() {
  // +y was up until here.
  const glm::mat4 flip = glm::scale(glm::mat4{1.f}, glm::vec3{1.f, -1.f, 1.f});
  for (auto& instance : instances)
    instance.transform = flip * instance.transform;
  for (SceneLight& light : lights) {
    for (glm::vec4* v :
         {&light.corner, &light.edge1, &light.edge2, &light.normal})
      v->y = -v->y;
  }
  camera.position.y = -camera.position.y;
  camera.target.y = -camera.target.y;

  const auto uploadData = [&](const void* data, size_t size,
                              vk::BufferUsageFlags usage) {
    return vgeu::createDeviceBuffer(
        device, allocator, queue, commandPool, data, size,
        usage | vk::BufferUsageFlagBits::eStorageBuffer);
  };
  // The build of the acceleration structures reads these two by address.
  const vk::BufferUsageFlags geometry =
      vk::BufferUsageFlagBits::eShaderDeviceAddress |
      vk::BufferUsageFlagBits::eAccelerationStructureBuildInputReadOnlyKHR;
  vertexBuffer = uploadData(vertices.data(),
                            vertices.size() * sizeof(SceneVertex), geometry);
  indexBuffer =
      uploadData(indices.data(), indices.size() * sizeof(uint32_t), geometry);
  objectBuffer =
      uploadData(objects.data(), objects.size() * sizeof(SceneObject), {});
  materialBuffer = uploadData(materials.data(),
                              materials.size() * sizeof(SceneMaterial), {});
  std::vector<SceneLight> lightData = lights;
  if (lightData.empty()) lightData.resize(1);  // a buffer cannot be empty
  lightBuffer =
      uploadData(lightData.data(), lightData.size() * sizeof(SceneLight), {});

  // A tree for every mesh, and one above them for the objects
  const vk::DeviceAddress vertexAddress = getAddress(device, *vertexBuffer);
  const vk::DeviceAddress indexAddress = getAddress(device, *indexBuffer);
  for (const Mesh& mesh : meshes) {
    bottomLevels.push_back(std::make_unique<AccelerationStructure>(
        physicalDevice, device, allocator, queue, commandPool,
        AccelerationStructure::Mesh{
            vertexAddress + mesh.firstVertex * sizeof(SceneVertex),
            sizeof(SceneVertex), mesh.vertexCount,
            indexAddress + mesh.firstIndex * sizeof(uint32_t),
            mesh.indexCount / 3}));
  }
  for (size_t i = 0; i < instances.size(); i++) {
    instances[i].mesh = bottomLevels[instanceMeshes[i]].get();
    triangleCount += meshes[instanceMeshes[i]].indexCount / 3;
  }
  topLevel = std::make_unique<AccelerationStructure>(
      physicalDevice, device, allocator, queue, commandPool, instances);
}

}  // namespace vge
