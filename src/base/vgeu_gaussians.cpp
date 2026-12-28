#include "vgeu_gaussians.hpp"

// std
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace vgeu {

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

}  // namespace vgeu
