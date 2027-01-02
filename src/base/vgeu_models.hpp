#pragma once

// Triangles and textures of a glTF file on the CPU, for what is made from a
// surface instead of drawn: Gaussians, or a grid of distances.

#include "vgeu_gltf.hpp"

// libs
#include <glm/glm.hpp>

// std
#include <string>
#include <vector>

namespace vgeu {

struct SurfaceMesh {  // three vertices for each triangle
  std::vector<glm::vec3> positions, normals;
  std::vector<glm::vec2> uvs;
  const tinygltf::Image* color = nullptr;
  const tinygltf::Image* emission = nullptr;
  const tinygltf::Image* roughness = nullptr;  // green, and blue: metalness
  glm::vec3 factor{1.f};
  float roughnessFactor = 1.f, metalnessFactor = 1.f;
};

// In the coordinates of the file, in its rest pose
struct SurfaceModel {
  explicit SurfaceModel(const std::string& path);
  SurfaceModel(const SurfaceModel&) = delete;
  SurfaceModel& operator=(const SurfaceModel&) = delete;

  std::vector<SurfaceMesh> meshes;

private:
  tinygltf::Model model;  // has the images
};

// The average over a small square, or fine textures become noise. White if
// there is no image.
glm::vec3 averageColor(const tinygltf::Image* image, glm::vec2 uv);
// The same for numbers that are no colors
glm::vec3 averageValue(const tinygltf::Image* image, glm::vec2 uv);

}  // namespace vgeu
