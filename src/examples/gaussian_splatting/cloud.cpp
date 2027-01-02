#include "cloud.hpp"

#include "vgeu_models.hpp"
#include "vgeu_random.hpp"

// libs
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

// std
#include <algorithm>
#include <cmath>
#include <limits>

namespace vge {

// ---------------------------------------------------------------------------
// Gaussians from meshes. +y is up here, until the end.

namespace {

constexpr float kAverage = 0.28209479f;  // the first harmonic

struct SurfacePoint {
  glm::vec3 position, normal;
  glm::vec3 color;     // what it reflects
  glm::vec3 emission;  // what it adds
};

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
    vgeu::SurfaceModel model(path);
    auto& meshes = model.meshes;
    glm::vec3 low{std::numeric_limits<float>::max()}, high{-low};
    for (vgeu::SurfaceMesh& mesh : meshes)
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
    for (vgeu::SurfaceMesh& mesh : meshes) {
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
  void scatter(const vgeu::SurfaceMesh& mesh) {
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
        points.push_back({w * a + u * b + v * c, glm::normalize(normal),
                          mesh.factor * vgeu::averageColor(mesh.color, uv),
                          mesh.emission ? vgeu::averageColor(mesh.emission, uv)
                                        : glm::vec3{0.f}});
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
    values.push_back(vgeu::sphericalHarmonics({d.x, -d.y, d.z}));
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
