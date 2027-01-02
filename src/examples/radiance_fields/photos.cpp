#include "photos.hpp"

// libs
#include <stb_image.h>

// std
#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace vge {

Photos loadPhotos(const std::string& directory) {
  std::ifstream file(directory + "/cameras.txt");
  if (!file)
    throw std::runtime_error("There are no photos in " + directory +
                             ". Make them with\n  path_tracer --headless "
                             "--width 400 --height 400 --photos " +
                             directory);
  struct Entry {
    std::string name;
    bool test;
    PhotoCamera camera;
  };
  std::vector<Entry> entries;
  for (std::string line; std::getline(file, line);) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream words(line);
    Entry entry{};
    std::string use;
    words >> entry.name >> use >> entry.camera.lens.x >> entry.camera.lens.y;
    for (glm::vec4& row : entry.camera.rows)
      for (int i = 0; i < 4; i++) words >> row[i];
    if (!words) throw std::runtime_error("Cannot read this camera: " + line);
    entry.test = use == "test";
    entries.push_back(entry);
  }
  std::stable_partition(entries.begin(), entries.end(),
                        [](const Entry& entry) { return !entry.test; });

  Photos photos;
  for (const Entry& entry : entries) {
    int w = 0, h = 0, channels = 0;
    stbi_uc* data = stbi_load((directory + "/" + entry.name).c_str(), &w, &h,
                              &channels, STBI_rgb_alpha);
    if (!data) throw std::runtime_error("Cannot read " + entry.name);
    if (photos.size == 0) photos.size = w;
    const bool good = w == h && w == photos.size && w % 4 == 0;
    for (int i = 0; good && i < w * h; i++) {
      const stbi_uc* c = data + 4 * i;
      photos.pixels.push_back(c[0] | c[1] << 8 | c[2] << 16 | 255u << 24);
    }
    stbi_image_free(data);
    if (!good)
      throw std::runtime_error(entry.name +
                               ": all photos have to be squares of one size, a "
                               "multiple of 4");
    photos.cameras.push_back(entry.camera);
    (entry.test ? photos.testCount : photos.trainCount)++;
  }
  if (photos.trainCount == 0 || photos.testCount == 0)
    throw std::runtime_error("Photos for training and for testing are needed.");

  // Smaller ones: the average of 2 x 2 pixels
  size_t from = 0;
  for (int size = photos.size; size > photos.size / 4; size /= 2) {
    const size_t count = photos.cameras.size() * size * size;
    for (size_t photo = 0; photo < photos.cameras.size(); photo++)
      for (int y = 0; y < size; y += 2)
        for (int x = 0; x < size; x += 2) {
          uint32_t result = 255u << 24;
          for (int shift = 0; shift < 24; shift += 8) {
            uint32_t sum = 2;
            for (int k = 0; k < 4; k++)
              sum += photos.pixels[from + (photo * size + y + k / 2) * size +
                                   x + k % 2] >>
                         shift &
                     255u;
            result |= sum / 4 << shift;
          }
          photos.pixels.push_back(result);
        }
    from += count;
  }
  return photos;
}

}  // namespace vge
