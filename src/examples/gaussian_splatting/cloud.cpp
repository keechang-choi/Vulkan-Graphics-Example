#include "cloud.hpp"

#include "vgeu_gltf.hpp"
#include "vgeu_random.hpp"

// libs
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

// std
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace vge {

std::array<float, 16> sphericalHarmonics(glm::vec3 d) {
  const float xx = d.x * d.x, yy = d.y * d.y, zz = d.z * d.z;
  return {0.28209479f,
          -0.48860251f * d.y,
          0.48860251f * d.z,
          -0.48860251f * d.x,
          1.0925484f * d.x * d.y,
          -1.0925484f * d.y * d.z,
          0.31539157f * (2.f * zz - xx - yy),
          -1.0925484f * d.x * d.z,
          0.54627422f * (xx - yy),
          -0.59004359f * d.y * (3.f * xx - yy),
          2.8906114f * d.x * d.y * d.z,
          -0.45702648f * d.y * (4.f * zz - xx - yy),
          0.37317633f * d.z * (2.f * zz - 3.f * xx - 3.f * yy),
          -0.45702648f * d.x * (4.f * zz - xx - yy),
          1.4453057f * d.z * (xx - yy),
          -0.59004359f * d.x * (xx - 3.f * yy)};
}

// ---------------------------------------------------------------------------
// Files. The numbers in them are those that were trained: the logarithm of the
// scale and, for the opacity, the inverse of 1 / (1 + exp(-x)).

namespace {
constexpr float kAverage = 0.28209479f;  // the first harmonic

std::vector<std::string> propertyNames() {
  std::vector<std::string> names{"x",  "y",      "z",      "nx",    "ny",
                                 "nz", "f_dc_0", "f_dc_1", "f_dc_2"};
  for (int i = 0; i < 45; i++) names.push_back("f_rest_" + std::to_string(i));
  names.push_back("opacity");
  for (int i = 0; i < 3; i++) names.push_back("scale_" + std::to_string(i));
  for (int i = 0; i < 4; i++) names.push_back("rot_" + std::to_string(i));
  return names;
}
}  // namespace

GaussianCloud loadCloud(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("Cannot open " + path);
  const auto fail = [&](const std::string& why) {
    throw std::runtime_error(path + ": " + why);
  };
  std::string line;
  const auto next = [&] {
    if (!std::getline(file, line)) fail("the header does not end");
    if (!line.empty() && line.back() == '\r') line.pop_back();
  };
  next();
  if (line != "ply") fail("not a .ply file");
  size_t count = 0;
  std::vector<std::string> properties;
  bool vertices = false, binary = false;
  for (next(); line != "end_header"; next()) {
    std::istringstream words(line);
    std::string word, type, name;
    words >> word;
    if (word == "format") {
      words >> type;
      binary = type == "binary_little_endian";
    } else if (word == "element") {
      words >> name;
      vertices = name == "vertex";
      if (vertices)
        words >> count;
      else if (count == 0)
        fail("the Gaussians are not the first element");
    } else if (word == "property" && vertices) {
      words >> type >> name;
      if (type != "float") fail("only properties of type float are supported");
      properties.push_back(name);
    }
  }
  if (!binary) fail("only binary_little_endian is supported");

  const auto find = [&](const std::string& name) {
    const auto found = std::find(properties.begin(), properties.end(), name);
    return found == properties.end()
               ? -1
               : static_cast<int>(found - properties.begin());
  };
  const auto need = [&](const std::string& name) {
    const int index = find(name);
    if (index < 0) fail("no property " + name + ", so not from 3DGS");
    return index;
  };
  const int x = need("x"), y = need("y"), z = need("z");
  const int color = need("f_dc_0"), opacity = need("opacity");
  const int scale = need("scale_0"), rotation = need("rot_0");
  // All of red, then all of green, then all of blue
  const int rest = find("f_rest_0");
  int perChannel = 0;
  while (rest >= 0 && perChannel < 15 &&
         find("f_rest_" + std::to_string(3 * perChannel + 2)) >= 0)
    perChannel++;

  // The size of the file, not the number in its header, decides about memory.
  const size_t stride = properties.size();
  const auto begin = file.tellg();
  file.seekg(0, std::ios::end);
  const auto bytes = static_cast<size_t>(file.tellg() - begin);
  file.seekg(begin);
  if (count == 0 || count > bytes / (stride * sizeof(float)))
    fail("it is shorter than its header says");

  GaussianCloud cloud;
  cloud.gaussians.reserve(count);
  std::vector<float> row(stride);
  for (size_t i = 0; i < count; i++) {
    file.read(reinterpret_cast<char*>(row.data()),
              static_cast<std::streamsize>(stride * sizeof(float)));
    if (!file) fail("cannot read all of it");
    GaussianCloud::Gaussian g;
    g.position = {row[x], row[y], row[z]};
    g.opacity = 1.f / (1.f + std::exp(-row[opacity]));
    g.scale = glm::exp(glm::vec3{row[scale], row[scale + 1], row[scale + 2]});
    g.rotation =
        glm::normalize(glm::quat{row[rotation], row[rotation + 1],
                                 row[rotation + 2], row[rotation + 3]});
    g.harmonics[0] = {row[color], row[color + 1], row[color + 2]};
    for (int k = 0; k < perChannel; k++)
      for (int c = 0; c < 3; c++)
        g.harmonics[k + 1][c] = row[rest + c * perChannel + k];
    const glm::vec3 check = g.position + g.scale;
    if (std::isfinite(check.x + check.y + check.z + g.opacity + g.rotation.w))
      cloud.gaussians.push_back(g);
  }

  // The file does not say where the cameras were. Look at the middle: half of
  // all is on each side of it, however far away single ones are.
  std::array<std::vector<float>, 3> sorted;
  for (int axis = 0; axis < 3; axis++) {
    for (const auto& g : cloud.gaussians)
      sorted[axis].push_back(g.position[axis]);
    std::sort(sorted[axis].begin(), sorted[axis].end());
  }
  float size = 0.f;
  for (int axis = 0; axis < 3; axis++) {
    const auto& values = sorted[axis];
    cloud.target[axis] = values[values.size() / 2];
    size = std::max(size,
                    values[values.size() * 4 / 5] - values[values.size() / 5]);
  }
  cloud.eye = cloud.target + size * glm::vec3{0.f, -0.5f, -1.6f};
  return cloud;
}

void saveCloud(const std::string& path, const GaussianCloud& cloud) {
  std::ofstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("Cannot write " + path);
  const std::vector<std::string> names = propertyNames();
  file << "ply\nformat binary_little_endian 1.0\nelement vertex "
       << cloud.gaussians.size() << '\n';
  for (const std::string& name : names)
    file << "property float " << name << '\n';
  file << "end_header\n";
  std::vector<float> row(names.size());
  for (const auto& g : cloud.gaussians) {
    const float opacity = glm::clamp(g.opacity, 1e-6f, 1.f - 1e-6f);
    size_t at = 0;
    const auto put = [&](float value) { row[at++] = value; };
    for (int c = 0; c < 3; c++) put(g.position[c]);
    for (int c = 0; c < 3; c++) put(0.f);
    for (int c = 0; c < 3; c++) put(g.harmonics[0][c]);
    for (int c = 0; c < 3; c++)
      for (int k = 1; k < 16; k++) put(g.harmonics[k][c]);
    put(std::log(opacity / (1.f - opacity)));
    for (int c = 0; c < 3; c++) put(std::log(g.scale[c]));
    for (const float q :
         {g.rotation.w, g.rotation.x, g.rotation.y, g.rotation.z})
      put(q);
    file.write(reinterpret_cast<const char*>(row.data()),
               static_cast<std::streamsize>(row.size() * sizeof(float)));
  }
}

// ---------------------------------------------------------------------------
// Gaussians from meshes. +y is up here, until the end.

namespace {

struct SurfacePoint {
  glm::vec3 position, normal;
  glm::vec3 color;     // what it reflects
  glm::vec3 emission;  // what it adds
};

struct Mesh {
  std::vector<glm::vec3> positions, normals;
  std::vector<glm::vec2> uvs;
  const tinygltf::Image* color = nullptr;
  const tinygltf::Image* emission = nullptr;
  glm::vec3 factor{1.f};
};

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
std::vector<Mesh> readMeshes(const tinygltf::Model& model) {
  std::vector<Mesh> meshes;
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
        Mesh mesh;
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

glm::vec3 toLinear(glm::vec3 c) { return glm::pow(c, glm::vec3{2.2f}); }

// The average over a small square, or fine textures become noise
glm::vec3 sample(const tinygltf::Image* image, glm::vec2 uv) {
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
      sum += toLinear(glm::vec3(c[0], c[1], c[2]) / 255.f);
    }
  return sum / static_cast<float>((2 * kReach + 1) * (2 * kReach + 1));
}

const glm::vec3 kSun = glm::normalize(glm::vec3{-0.5f, 0.8f, -0.55f});

// Light from every direction, for the ball to reflect
glm::vec3 skyColor(glm::vec3 d) {
  const float up = d.y;
  const glm::vec3 sky =
      glm::mix(glm::vec3{0.75f, 0.85f, 0.95f}, glm::vec3{0.16f, 0.34f, 0.72f},
               glm::clamp(up, 0.f, 1.f));
  const glm::vec3 ground{0.22f, 0.17f, 0.12f};
  const float sun = std::pow(std::max(glm::dot(d, kSun), 0.f), 40.f);
  return glm::mix(ground, sky, glm::smoothstep(-0.08f, 0.08f, up)) +
         3.f * sun * glm::vec3{1.f, 0.9f, 0.7f};
}

// Which points the sun does not reach: the nearest one in each small square,
// seen from the sun
class Shadow {
public:
  explicit Shadow(const std::vector<SurfacePoint>& points)
      : depth(kSize * kSize, std::numeric_limits<float>::max()) {
    right = glm::normalize(glm::cross(kSun, glm::vec3{0.f, 1.f, 0.f}));
    up = glm::cross(right, kSun);
    for (const SurfacePoint& point : points) {
      const glm::ivec2 cell = cellOf(point.position);
      const float d = -glm::dot(point.position, kSun);
      for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++)
          if (float* at = find(cell + glm::ivec2{x, y})) *at = std::min(*at, d);
    }
  }
  float light(glm::vec3 position) {
    const glm::ivec2 cell = cellOf(position);
    const float d = -glm::dot(position, kSun) - 0.05f;
    float sum = 0.f;
    for (int y = -2; y <= 2; y++)
      for (int x = -2; x <= 2; x++) {
        const float* at = find(cell + glm::ivec2{x, y});
        sum += !at || *at >= d ? 1.f : 0.f;
      }
    return sum / 25.f;
  }

private:
  static constexpr int kSize = 512;
  static constexpr float kExtent = 4.f;
  glm::ivec2 cellOf(glm::vec3 p) const {
    const glm::vec2 at{glm::dot(p, right), glm::dot(p, up)};
    return glm::ivec2(
        glm::floor((at / kExtent * 0.5f + 0.5f) * static_cast<float>(kSize)));
  }
  float* find(glm::ivec2 c) {
    const bool inside = c.x >= 0 && c.y >= 0 && c.x < kSize && c.y < kSize;
    return inside ? &depth[c.y * kSize + c.x] : nullptr;
  }
  std::vector<float> depth;
  glm::vec3 right, up;
};

class Builder {
public:
  explicit Builder(float density) : density(density) {}

  std::vector<SurfacePoint> points;

  // height: of the model. angle: around the axis up, in degrees
  void addModel(const std::string& path, float height, glm::vec3 position,
                float angle, const glm::mat3& upright = glm::mat3{1.f}) {
    tinygltf::TinyGLTF loader;
    tinygltf::Model model;
    std::string error, warning;
    if (!loader.LoadASCIIFromFile(&model, &error, &warning, path))
      throw std::runtime_error("Cannot read " + path + ": " + error);
    std::vector<Mesh> meshes = readMeshes(model);
    glm::vec3 low{std::numeric_limits<float>::max()}, high{-low};
    for (Mesh& mesh : meshes)
      for (glm::vec3& p : mesh.positions) {
        p = upright * p;
        low = glm::min(low, p);
        high = glm::max(high, p);
      }
    const float scale = height / (high.y - low.y);
    const glm::vec3 feet{0.5f * (low.x + high.x), low.y,
                         0.5f * (low.z + high.z)};
    const glm::mat3 turn = glm::mat3(glm::rotate(
        glm::mat4{1.f}, glm::radians(angle), glm::vec3{0.f, 1.f, 0.f}));
    for (Mesh& mesh : meshes) {
      for (glm::vec3& p : mesh.positions)
        p = turn * ((p - feet) * scale) + position;
      for (glm::vec3& n : mesh.normals) n = turn * (upright * n);
      scatter(mesh);
    }
  }

  void addGround(float size, glm::vec3 color) {
    const auto n = static_cast<size_t>(4.f * size * size * density * 0.35f);
    for (size_t i = 0; i < n; i++) {
      const glm::vec2 at = (2.f * nextEven() - 1.f) * size;
      points.push_back({{at.x, 0.f, at.y},
                        {0.f, 1.f, 0.f},
                        color * (0.92f + 0.16f * random.uniform()),
                        glm::vec3{0.f}});
    }
  }

private:
  // Points spread evenly, however large the triangles are
  void scatter(const Mesh& mesh) {
    float rest = 0.f;
    for (size_t t = 0; t + 2 < mesh.positions.size(); t += 3) {
      const glm::vec3 &a = mesh.positions[t], &b = mesh.positions[t + 1],
                      &c = mesh.positions[t + 2];
      const float area = 0.5f * glm::length(glm::cross(b - a, c - a));
      for (rest += area * density; rest >= 1.f; rest -= 1.f) {
        const glm::vec2 even = nextEven();
        float u = even.x, v = even.y;
        if (u + v > 1.f) {
          u = 1.f - u;
          v = 1.f - v;
        }
        const float w = 1.f - u - v;
        const glm::vec2 uv =
            w * mesh.uvs[t] + u * mesh.uvs[t + 1] + v * mesh.uvs[t + 2];
        const glm::vec3 normal = w * mesh.normals[t] + u * mesh.normals[t + 1] +
                                 v * mesh.normals[t + 2];
        points.push_back(
            {w * a + u * b + v * c, glm::normalize(normal),
             mesh.factor * sample(mesh.color, uv),
             mesh.emission ? sample(mesh.emission, uv) : glm::vec3{0.f}});
      }
    }
  }

  // Independent random points leave holes and heaps. These keep a distance to
  // each other: Roberts 2018, the R2 sequence.
  glm::vec2 nextEven() {
    even = glm::fract(even + glm::vec2{0.7548777f, 0.5698403f});
    return even;
  }

  float density;  // points for an area of 1
  glm::vec2 even{0.5f};
  vgeu::Random random{3};
};

// Turns the z axis to the normal
glm::quat rotationTo(glm::vec3 normal) {
  const glm::vec3 z{0.f, 0.f, 1.f};
  const float c = glm::dot(z, normal);
  if (c < -0.9999f) return {0.f, 1.f, 0.f, 0.f};
  const glm::vec3 axis = glm::cross(z, normal);
  return glm::normalize(glm::quat{1.f + c, axis.x, axis.y, axis.z});
}

glm::vec3 toScreen(glm::vec3 light) {
  light = light * (2.51f * light + 0.03f) /
          (light * (2.43f * light + 0.59f) + 0.14f);  // as in tonemap.glsl
  return glm::pow(glm::clamp(light, 0.f, 1.f), glm::vec3{1.f / 2.2f});
}

GaussianCloud::Gaussian flatGaussian(glm::vec3 position, glm::vec3 normal,
                                     float radius) {
  GaussianCloud::Gaussian g;
  g.position = position;
  g.opacity = 0.95f;
  g.scale = {radius, radius, 0.1f * radius};
  g.rotation = rotationTo(normal);
  return g;
}

// What a gold ball shows depends on the direction, so it needs all of the
// harmonics: each is the average of the color times its function.
void addBall(GaussianCloud& cloud, glm::vec3 center, float radius, int count) {
  constexpr int kDirections = 256;
  const float golden = glm::pi<float>() * (3.f - std::sqrt(5.f));
  const auto onSphere = [&](int i, int n) {  // evenly
    const float y =
        1.f - 2.f * (static_cast<float>(i) + 0.5f) / static_cast<float>(n);
    const float r = std::sqrt(1.f - y * y),
                phi = golden * static_cast<float>(i);
    return glm::vec3{r * std::cos(phi), y, r * std::sin(phi)};
  };
  std::vector<glm::vec3> directions;
  std::vector<std::array<float, 16>> values;
  for (int i = 0; i < kDirections; i++) {
    const glm::vec3 d = onSphere(i, kDirections);
    directions.push_back(d);
    // In the files up is -y.
    values.push_back(sphericalHarmonics({d.x, -d.y, d.z}));
  }
  const float size =
      radius * std::sqrt(4.f * glm::pi<float>() / static_cast<float>(count));
  for (int i = 0; i < count; i++) {
    const glm::vec3 normal = onSphere(i, count);
    auto g = flatGaussian(center + radius * normal, normal, 0.7f * size);
    for (int k = 0; k < kDirections; k++) {
      const glm::vec3 color =
          toScreen(glm::vec3{1.f, 0.71f, 0.29f} *
                   skyColor(glm::reflect(directions[k], normal))) -
          0.5f;
      for (int j = 0; j < 16; j++)
        g.harmonics[j] += color * values[k][j] * 4.f * glm::pi<float>() /
                          static_cast<float>(kDirections);
    }
    cloud.gaussians.push_back(g);
  }
}

}  // namespace

GaussianCloud createCloud(const std::string& name, uint32_t count,
                          const std::string& assets) {
  GaussianCloud cloud;
  if (name == "ball") {
    addBall(cloud, {0.f, 0.6f, 0.f}, 0.6f,
            static_cast<int>(std::min(count, 20000u)));
    cloud.eye = {0.f, -1.0f, -3.f};
    cloud.target = {0.f, -0.6f, 0.f};
  } else {
    // The scene "models" of path_tracer has a surface of about 35.
    constexpr float kArea = 34.f;
    const float density = static_cast<float>(count) / kArea;
    Builder builder(density);
    // It lies on its side in the file.
    const glm::mat3 upright{
        {0.f, 0.f, -1.f}, {1.f, 0.f, 0.f}, {0.f, -1.f, 0.f}};
    builder.addModel(assets + "/models/DamagedHelmet/glTF/DamagedHelmet.gltf",
                     1.7f, {0.f, 0.f, 0.3f}, 195.f, upright);
    builder.addModel(assets + "/models/fox-normal/fox-normal.gltf", 1.15f,
                     {-1.75f, 0.f, 0.2f}, 140.f);
    builder.addModel(assets + "/models/apple/food_apple_01_4k.gltf", 0.62f,
                     {1.2f, 0.f, -0.9f}, 30.f);
    builder.addGround(3.f, {0.42f, 0.38f, 0.34f});
    Shadow shadow(builder.points);
    const float radius = 0.75f / std::sqrt(density);
    for (const SurfacePoint& point : builder.points) {
      const float sun = std::max(glm::dot(point.normal, kSun), 0.f) *
                        shadow.light(point.position);
      const glm::vec3 sky =
          glm::mix(glm::vec3{0.24f, 0.2f, 0.17f}, glm::vec3{0.45f, 0.55f, 0.7f},
                   0.5f + 0.5f * point.normal.y);
      const glm::vec3 light = sky + 2.2f * sun * glm::vec3{1.f, 0.93f, 0.82f};
      const bool ground = point.position.y == 0.f && point.normal.y == 1.f;
      auto g = flatGaussian(point.position, point.normal,
                            ground ? radius * 1.7f : radius);
      g.harmonics[0] =
          (toScreen(point.color * light + 3.f * point.emission) - 0.5f) /
          kAverage;
      cloud.gaussians.push_back(g);
    }
    addBall(cloud, {1.75f, 0.5f, 0.6f}, 0.5f,
            static_cast<int>(std::min(density * 3.14f, 20000.f)));
    cloud.eye = {0.75f, -1.9f, -6.6f};
    cloud.target = {0.15f, -0.75f, 0.f};
  }
  // Mirrored, because up is -y in this repository
  for (auto& g : cloud.gaussians) {
    g.position.y = -g.position.y;
    // The ellipsoid is flat along its z axis and round otherwise.
    g.rotation = rotationTo(g.rotation * glm::vec3{0.f, 0.f, 1.f} *
                            glm::vec3{1.f, -1.f, 1.f});
  }
  return cloud;
}

}  // namespace vge
