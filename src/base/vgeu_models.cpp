#include "vgeu_models.hpp"

// libs
#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

// std
#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <stdexcept>

namespace vgeu {

namespace {

template <typename T>
void read(const tinygltf::Model& model, int index, std::vector<T>& out) {
  const auto& accessor = model.accessors.at(index);
  const auto& view = model.bufferViews.at(accessor.bufferView);
  if (accessor.componentType != TINYGLTF_COMPONENT_TYPE_FLOAT)
    throw std::runtime_error("Only float vertices are supported.");
  const unsigned char* data = model.buffers.at(view.buffer).data.data() +
                              view.byteOffset + accessor.byteOffset;
  const int stride = accessor.ByteStride(view);
  for (size_t i = 0; i < accessor.count; i++) {
    T value;
    std::memcpy(&value, data + i * stride, sizeof(T));
    out.push_back(value);
  }
}

// All triangles, three vertices for each
std::vector<SurfaceMesh> readMeshes(const tinygltf::Model& model) {
  std::vector<SurfaceMesh> meshes;
  const auto image = [&](int texture) -> const tinygltf::Image* {
    return texture < 0 ? nullptr
                       : &model.images.at(model.textures.at(texture).source);
  };
  const std::function<void(int, glm::mat4)> visit = [&](int index,
                                                        glm::mat4 parent) {
    const tinygltf::Node& node = model.nodes.at(index);
    glm::mat4 local{1.f};
    if (node.matrix.size() == 16) {
      local = glm::mat4(glm::make_mat4(node.matrix.data()));
    } else {
      if (node.translation.size() == 3)
        local = glm::translate(
            local, glm::vec3(glm::make_vec3(node.translation.data())));
      if (node.rotation.size() == 4)
        local *=
            glm::mat4_cast(glm::quat(glm::make_quat(node.rotation.data())));
      if (node.scale.size() == 3)
        local = glm::scale(local, glm::vec3(glm::make_vec3(node.scale.data())));
    }
    const glm::mat4 world = parent * local;
    if (node.mesh >= 0) {
      for (const auto& primitive : model.meshes.at(node.mesh).primitives) {
        std::vector<glm::vec3> positions, normals;
        std::vector<glm::vec2> uvs;
        read(model, primitive.attributes.at("POSITION"), positions);
        read(model, primitive.attributes.at("NORMAL"), normals);
        read(model, primitive.attributes.at("TEXCOORD_0"), uvs);
        std::vector<uint32_t> indices;
        if (primitive.indices < 0) {
          for (uint32_t i = 0; i < positions.size(); i++) indices.push_back(i);
        } else {
          const auto& accessor = model.accessors.at(primitive.indices);
          const auto& view = model.bufferViews.at(accessor.bufferView);
          const unsigned char* data =
              model.buffers.at(view.buffer).data.data() + view.byteOffset +
              accessor.byteOffset;
          const bool small =
              accessor.componentType == TINYGLTF_COMPONENT_TYPE_UNSIGNED_SHORT;
          for (size_t i = 0; i < accessor.count; i++) {
            uint32_t value = 0;
            std::memcpy(&value, data + i * (small ? 2 : 4), small ? 2 : 4);
            indices.push_back(value);
          }
        }
        SurfaceMesh mesh;
        const glm::mat3 turn = glm::inverseTranspose(glm::mat3(world));
        // A skin places the mesh, not its node. In the rest pose it is where
        // the file has it.
        const bool skinned = node.skin >= 0;
        for (const uint32_t i : indices) {
          mesh.positions.push_back(
              skinned ? positions.at(i)
                      : glm::vec3(world * glm::vec4(positions.at(i), 1.f)));
          mesh.normals.push_back(
              glm::normalize(skinned ? normals.at(i) : turn * normals.at(i)));
          mesh.uvs.push_back(uvs.at(i));
        }
        if (primitive.material >= 0) {
          const auto& material = model.materials.at(primitive.material);
          const auto& pbr = material.pbrMetallicRoughness;
          mesh.color = image(pbr.baseColorTexture.index);
          mesh.emission = image(material.emissiveTexture.index);
          mesh.factor = glm::vec3(glm::make_vec3(pbr.baseColorFactor.data()));
          mesh.roughness = image(pbr.metallicRoughnessTexture.index);
          mesh.roughnessFactor = static_cast<float>(pbr.roughnessFactor);
          mesh.metalnessFactor = static_cast<float>(pbr.metallicFactor);
        }
        meshes.push_back(std::move(mesh));
      }
    }
    for (const int child : node.children) visit(child, world);
  };
  for (const int root : model.scenes.at(std::max(model.defaultScene, 0)).nodes)
    visit(root, glm::mat4{1.f});
  return meshes;
}

template <typename Function>
glm::vec3 average(const tinygltf::Image* image, glm::vec2 uv,
                  const Function& value) {
  if (!image || image->bits != 8) return glm::vec3{1.f};
  constexpr int kReach = 2;
  const int w = image->width, h = image->height, n = image->component;
  const int x = static_cast<int>(std::floor(uv.x * static_cast<float>(w)));
  const int y = static_cast<int>(std::floor(uv.y * static_cast<float>(h)));
  glm::vec3 sum{0.f};
  for (int dy = -kReach; dy <= kReach; dy++)
    for (int dx = -kReach; dx <= kReach; dx++) {
      const int u = ((x + dx) % w + w) % w, v = ((y + dy) % h + h) % h;
      const unsigned char* c = image->image.data() + (v * w + u) * n;
      sum += value(glm::vec3(c[0], c[1], c[2]) / 255.f);
    }
  return sum / static_cast<float>((2 * kReach + 1) * (2 * kReach + 1));
}

}  // namespace

SurfaceModel::SurfaceModel(const std::string& path) {
  tinygltf::TinyGLTF loader;
  std::string error, warning;
  if (!loader.LoadASCIIFromFile(&model, &error, &warning, path))
    throw std::runtime_error("Cannot read " + path + ": " + error);
  meshes = readMeshes(model);
}

glm::vec3 averageColor(const tinygltf::Image* image, glm::vec2 uv) {
  return average(image, uv,
                 [](glm::vec3 c) { return glm::pow(c, glm::vec3{2.2f}); });
}

glm::vec3 averageValue(const tinygltf::Image* image, glm::vec2 uv) {
  return average(image, uv, [](glm::vec3 c) { return c; });
}

}  // namespace vgeu
