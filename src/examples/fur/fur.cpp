#include "fur.hpp"

#include "surfaces.hpp"
#include "terrain.hpp"
#include "vgeu_random.hpp"

// std
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <tuple>

namespace vge {
namespace {

constexpr uint32_t kPoints = 16;    // of a strand, see fur.glsl
constexpr uint32_t kGuides = 2048;  // strands in the middle of the clumps
constexpr uint32_t kMaxStrands = 1u << 17;
constexpr uint32_t kSkinMaterials = 8;  // as in skin.glsl
#ifdef __EMSCRIPTEN__
constexpr uint32_t kSkinBindings = 1;
#else
constexpr uint32_t kSkinBindings = 3 * kSkinMaterials;
#endif
constexpr float kTimeStep = 1.f / 120.f;
constexpr vk::Extent2D kShadowSize{2048, 2048};
constexpr vk::Format kSceneFormat = vk::Format::eR16G16B16A16Sfloat;
constexpr vk::Format kShadowFormat = vk::Format::eD32Sfloat;

const char* const kStepNames[] = {
    "1 shells",     "2 shaded shells",           "3 strands",
    "4 simulation", "5 light and shadows",       "6 clumps, curls, thin tips",
    "7 materials",  "8 growing and falling out",
};
// The files of the models. Those without one are in surfaces.hpp.
struct ModelFile {
  std::string name;
  std::string path;
  float angle = 0.f;  // about the vertical axis, to show its good side
  bool lies = false;  // on its side in the file
};
const std::vector<ModelFile> kModelFiles{
    {"sphere", "/models/sphere/smooth_sphere.gltf"},
    {"fox", "/models/fox-normal/fox-normal.gltf", 125.f},
    {"apple", "/models/apple/food_apple_01_4k.gltf"},
    {"helmet", "/models/DamagedHelmet/glTF/DamagedHelmet.gltf", 200.f, true},
    {"ship", "/models/dutch_ship_medium_1k/dutch_ship_medium_1k.gltf", 60.f},
    {"torus", ""},
    {"knot", ""},
    {"cube", ""},
    {"seashell", ""},
};
const std::vector<std::string> kModels = [] {
  std::vector<std::string> names;
  for (const ModelFile& file : kModelFiles) names.push_back(file.name);
  for (const std::string& name : terrainNames()) names.push_back(name);
  return names;
}();
const std::vector<std::string> kMaterials{"hair",    "own",    "leaf",  "iron",
                                          "gold",    "copper", "glass", "amber",
                                          "plastic", "neon",   "oil"};
const std::vector<std::string> kPatterns{"all", "top", "stripes", "spots",
                                         "mohawk"};
const std::vector<std::string> kPresets{
    "none",          "steel-wool",    "iron-hedgehog", "glass-urchin",
    "gold-fox",      "copper-curls",  "neon-anemone",  "oil-helmet",
    "grass-hills",   "mohawk-helmet", "hairy-ship",    "amber-shell",
    "plastic-brush", "own-helmet",    "own-ship",      "flower-hills",
    "wheat-field",   "reed-valley",   "alpine",        "hairy-planet",
    "running-fox",   "neon-runner",   "poodle-fox",    "ringlet-fox",
    "wavy-fox",      "fluffy-fox",    "shaggy-fox",    "matted-fox",
    "swirl-fox",     "sheep",         "afro",          "candy-wool",
    "gold-ringlets"};
const std::vector<std::string> kPaths{"stand", "circle"};
const std::vector<std::string> kGrasses{"none",   "lawn",  "meadow",   "tall",
                                        "wheat",  "reeds", "lavender", "dry",
                                        "frozen", "alien"};

bool isTerrain(const std::string& model) {
  const auto& names = terrainNames();
  return std::find(names.begin(), names.end(), model) != names.end();
}
const std::vector<std::string> kLooks{
    "soft",   "long", "curly",    "wet",    "hedgehog",
    "peach",  "wavy", "ringlets", "poodle", "afro",
    "fluffy", "wool", "shaggy",   "matted", "swirl"};
const std::vector<std::string> kBrushes{"none", "comb",  "blow",
                                        "trim", "pluck", "grow"};

FurStyle createStyle(const std::string& look) {
  FurStyle style;
  if (look == "long") {
    style.length = 0.55f;
    style.stiffness = 0.03f;
    style.gravity = 9.f;
    style.frizz = 0.03f;
    style.clump = 0.5f;
    style.inertia = 0.6f;
  } else if (look == "curly") {
    style.length = 0.26f;
    style.curlRadius = 0.022f;
    style.curlTurns = 3.f;
    style.lay = 0.4f;
    style.clump = 0.55f;
    style.radius = 0.0013f;
    style.stiffness = 0.25f;
  } else if (look == "wet") {
    style.length = 0.2f;
    style.clump = 1.f;
    style.frizz = 0.f;
    style.lay = 1.6f;
    style.curlRadius = 0.002f;
    style.randomLength = 0.15f;
  } else if (look == "hedgehog") {
    style.length = 0.32f;
    style.radius = 0.0045f;
    style.taper = 1.f;
    style.randomLength = 0.25f;
    style.curlRadius = 0.f;
    style.frizz = 0.f;
    style.clump = 0.f;
    style.lay = 0.9f;
    style.gravity = 0.f;
    style.stiffness = 0.6f;
    style.strandCount = 12000;
  } else if (look == "peach") {
    style.length = 0.05f;
    style.radius = 0.0007f;
    style.clump = 0.f;
    style.lay = 0.3f;
    style.stiffness = 0.5f;
  } else if (look == "wavy") {
    style.length = 0.5f;
    style.curlRadius = 0.04f;
    style.curlTurns = 2.f;
    style.flatCurls = 1.f;
    style.randomCurls = 0.3f;
    style.locks = 0.9f;
    style.clump = 0.85f;
    style.randomLength = 0.2f;
    style.frizz = 0.015f;
    style.stiffness = 0.2f;
    style.lay = 1.2f;
    style.gravity = 6.f;
  } else if (look == "ringlets") {
    style.length = 0.5f;
    style.radius = 0.0018f;
    style.curlRadius = 0.034f;
    style.curlTurns = 3.f;
    style.randomCurls = 0.35f;
    style.locks = 1.f;
    style.clump = 0.9f;
    style.randomLength = 0.1f;
    style.frizz = 0.01f;
    style.stiffness = 0.3f;
    style.lay = 0.6f;
    style.gravity = 5.f;
  } else if (look == "poodle") {
    style.length = 0.17f;
    style.radius = 0.0014f;
    style.curlRadius = 0.017f;
    style.curlTurns = 2.5f;
    style.randomCurls = 0.6f;
    style.locks = 0.93f;
    style.clump = 0.6f;
    style.randomLength = 0.2f;
    style.lay = 0.15f;
    style.gravity = 0.f;
    style.stiffness = 0.5f;
    style.strandCount = 130000;
  } else if (look == "afro") {
    style.length = 0.34f;
    style.radius = 0.0013f;
    style.curlRadius = 0.024f;
    style.curlTurns = 3.f;
    style.zigzag = 0.7f;
    style.randomCurls = 1.f;
    style.clump = 0.65f;
    style.randomLength = 0.25f;
    style.lay = 0.05f;
    style.gravity = 0.f;
    style.stiffness = 0.5f;
    style.frizz = 0.06f;
    style.strandCount = 130000;
    style.locks = 0.94f;
    style.noise = 0.3f;
    style.noiseSize = 0.2f;
  } else if (look == "fluffy") {
    style.length = 0.36f;
    style.radius = 0.0012f;
    style.curlRadius = 0.01f;
    style.randomCurls = 1.f;
    style.clump = 0.2f;
    style.randomLength = 0.5f;
    style.lay = 0.45f;
    style.gravity = 2.f;
    style.stiffness = 0.25f;
    style.frizz = 0.09f;
    style.noise = 0.35f;
    style.undercoat = 0.55f;
    style.strandCount = 130000;
  } else if (look == "wool") {
    style.length = 0.2f;
    style.radius = 0.0015f;
    style.curlRadius = 0.026f;
    style.curlTurns = 1.8f;
    style.randomCurls = 0.7f;
    style.locks = 0.9f;
    style.clump = 0.8f;
    style.randomLength = 0.15f;
    style.lay = 0.f;
    style.gravity = 1.f;
    style.stiffness = 0.5f;
    style.frizz = 0.05f;
    style.noise = 0.6f;
    style.noiseSize = 0.12f;
    style.undercoat = 0.3f;
    style.strandCount = 130000;
  } else if (look == "shaggy") {
    style.length = 0.55f;
    style.curlRadius = 0.012f;
    style.curlTurns = 1.3f;
    style.randomCurls = 1.f;
    style.locks = 0.8f;
    style.clump = 0.7f;
    style.lay = 0.7f;
    style.gravity = 5.f;
    style.stiffness = 0.12f;
    style.frizz = 0.04f;
    style.noise = 0.7f;
    style.noiseSize = 0.28f;
    style.patchy = 0.5f;
  } else if (look == "matted") {
    style.length = 0.3f;
    style.randomLength = 0.2f;
    style.clump = 1.f;
    style.lay = 0.6f;
    style.gravity = 4.f;
    style.stiffness = 0.35f;
    style.frizz = 0.03f;
    style.noise = 1.3f;
    style.noiseSize = 0.13f;
    style.patchy = 0.8f;
  } else if (look == "swirl") {
    style.length = 0.2f;
    style.radius = 0.0013f;
    style.randomLength = 0.2f;
    style.clump = 0.1f;
    style.curlRadius = 0.f;
    style.lay = 0.5f;
    style.gravity = 0.f;
    style.stiffness = 0.35f;
    style.frizz = 0.015f;
    style.noise = 1.8f;
    style.noiseSize = 0.55f;
    style.strandCount = 130000;
  }
  return style;
}

// Any fur, always the same one for the same seed
FurStyle createRandomStyle(int seed) {
  std::mt19937 generator(static_cast<uint32_t>(seed));
  // Not std::uniform_real_distribution: its results depend on the compiler.
  const auto between = [&](float low, float high) {
    return low + (high - low) * static_cast<float>(generator() >> 8) /
                     static_cast<float>(1 << 24);
  };
  // Most values are 0 for half of the seeds, or everything would look alike.
  const auto maybe = [&](float high) {
    const bool on = between(0.f, 1.f) > 0.5f;
    const float value = between(0.2f, 1.f) * high;
    return on ? value : 0.f;
  };
  FurStyle style;
  const float size = between(0.f, 1.f);
  style.length = 0.1f + 0.45f * size * size;
  style.radius = between(0.0011f, 0.0022f);
  style.randomLength = between(0.1f, 0.5f);
  style.curlRadius = maybe(0.035f);
  style.curlTurns = between(0.8f, 3.5f);
  style.flatCurls = maybe(1.f);
  style.zigzag = maybe(1.f);
  style.randomCurls = between(0.f, 1.f);
  style.locks = between(0.f, 1.f) > 0.4f ? between(0.85f, 1.f) : 0.f;
  style.clump = between(0.f, 1.f);
  style.frizz = between(0.f, 0.12f);
  style.noise = maybe(1.5f);
  style.noiseSize = between(0.1f, 0.6f);
  style.patchy = maybe(0.8f);
  style.undercoat = maybe(0.6f);
  style.lay = between(0.f, 1.2f);
  style.gravity = between(0.f, 7.f);
  style.stiffness = between(0.1f, 0.5f);
  style.strandCount = 120000;
  return style;
}

// For --set, and in the user interface with the same names
std::vector<std::pair<std::string, float*>> styleValues(FurStyle& s) {
  return {{"length", &s.length},
          {"radius", &s.radius},
          {"taper", &s.taper},
          {"random-length", &s.randomLength},
          {"curl-radius", &s.curlRadius},
          {"curl-turns", &s.curlTurns},
          {"flat-curls", &s.flatCurls},
          {"zigzag", &s.zigzag},
          {"random-curls", &s.randomCurls},
          {"locks", &s.locks},
          {"clump", &s.clump},
          {"frizz", &s.frizz},
          {"noise", &s.noise},
          {"noise-size", &s.noiseSize},
          {"patchy", &s.patchy},
          {"undercoat", &s.undercoat},
          {"lay", &s.lay},
          {"gravity", &s.gravity},
          {"stiffness", &s.stiffness}};
}

int indexOf(const std::vector<std::string>& names, const std::string& name) {
  return static_cast<int>(std::find(names.begin(), names.end(), name) -
                          names.begin());
}

bool combo(const char* label, const std::vector<std::string>& names,
           std::string& value) {
  bool changed = false;
  if (ImGui::BeginCombo(label, value.c_str())) {
    for (const std::string& name : names) {
      if (ImGui::Selectable(name.c_str(), name == value) && name != value) {
        value = name;
        changed = true;
      }
    }
    ImGui::EndCombo();
  }
  return changed;
}

}  // namespace

VgeExample::VgeExample() : VgeBase() { title = "Fur Example"; }
VgeExample::~VgeExample() {}

void VgeExample::setupCommandLineParser(CLI::App& app) {
  VgeBase::setupCommandLineParser(app);
  app.add_option("--step", opts.step, "Learning step, see docs/12_fur.md")
      ->check(CLI::Range(1, static_cast<int>(Step::kCount)))
      ->capture_default_str();
  app.add_option("--model", opts.model)->check(CLI::IsMember(kModels));
  app.add_option("--model-file", opts.modelFile, "Any glTF file instead")
      ->check(CLI::ExistingFile);
  app.add_option("--preset", opts.preset,
                 "Model, look and material together. The options for these "
                 "replace a part of it")
      ->check(CLI::IsMember(kPresets));
  app.add_option("--material", opts.material, "What the strands are made of")
      ->check(CLI::IsMember(kMaterials));
  app.add_option("--grass", opts.grass,
                 "Plants instead of fur, on hills if there is no --model")
      ->check(CLI::IsMember(kGrasses));
  app.add_option("--dye", opts.dye,
                 "How much of the texture colors strands of other materials")
      ->check(CLI::Range(0.f, 1.f));
  app.add_option("--vary", opts.vary,
                 "How much strands differ between the materials of a model")
      ->check(CLI::Range(0.f, 1.f));
  app.add_option("--pattern", opts.pattern, "Where they grow")
      ->check(CLI::IsMember(kPatterns));
  app.add_option("--look", opts.look, "Preset of the fur parameters")
      ->check(CLI::IsMember(kLooks));
  app.add_option("--brush", opts.brush, "Brush that moves by itself")
      ->check(CLI::IsMember(kBrushes))
      ->capture_default_str();
  app.add_option("--grow-seconds", opts.growSeconds,
                 "Step 8: time to grow to the full length")
      ->check(CLI::Range(0.2f, 60.f));
  app.add_option("--fall-rate", opts.fallRate,
                 "Step 8: part of the strands that falls out per second")
      ->check(CLI::Range(0.f, 5.f));
  app.add_option("--grow-again", opts.growAgain,
                 "Step 8: strands on the ground vanish and grow again");
  app.add_option("--start-bare", opts.startBare,
                 "Step 8: without any fur at first");
  app.add_option("--animation", opts.animation,
                 "Of the fox. 0: run, 1: survey, 2: walk, -1: none")
      ->check(CLI::Range(-1, 2));
  app.add_option("--path", opts.path,
                 "circle: the fox gets ahead when it walks or runs")
      ->check(CLI::IsMember(kPaths));
  app.add_option("--animation-speed", opts.animationSpeed)
      ->check(CLI::Range(0.f, 3.f))
      ->capture_default_str();
  app.add_option("--shells", opts.shellCount)->check(CLI::Range(1, 128));
  app.add_option("--light-model", opts.lightModel,
                 "1: Kajiya-Kay, 2: Marschner")
      ->check(CLI::Range(1, 2));
  app.add_option("--shadow", opts.shadow)->check(CLI::Range(0.f, 1.f));
  app.add_option("--strands", opts.strandCount)
      ->check(CLI::Range(1, int(kMaxStrands)));
  app.add_option("--random-fur", opts.randomFur,
                 "Any fur, the same one for the same number")
      ->check(CLI::Range(1, 1000000));
  app.add_option("--set", opts.set,
                 "Values of the look, such as noise=0.5 curl-radius=0.03");
  app.add_option("--length", opts.length, "Of the strands, the fox is 2 high")
      ->check(CLI::Range(0.02f, 2.f));
}

void VgeExample::setOptions(const std::optional<Options>& options) {
  if (options) {
    opts = *options;
    return;
  }
  const Options given = opts;
  applyPreset();
  if (!given.model.empty()) opts.model = given.model;
  if (given.animation != Options::kFromPreset) opts.animation = given.animation;
  if (!given.path.empty()) opts.path = given.path;
  if (!given.look.empty() && given.look != opts.look) {
    opts.look = given.look;
    applyLook();
    applyMaterial();
  }
  if (!given.material.empty() && given.material != opts.material) {
    opts.material = given.material;
    applyLook();
    applyMaterial();
  }
  if (!given.grass.empty()) {
    opts.grass = given.grass;
    if (given.model.empty() && given.modelFile.empty() &&
        opts.grass != "none" && !isTerrain(opts.model))
      opts.model = "hills";
    applyGrass();
  }
  if (given.dye >= 0.f) opts.textureAmount = given.dye;
  if (!given.pattern.empty()) opts.pattern = given.pattern;
  if (given.strandCount > 0) opts.style.strandCount = given.strandCount;
  if (given.randomFur > 0) opts.style = createRandomStyle(given.randomFur);
  if (given.length > 0.f) opts.style.length = given.length;
  for (const std::string& entry : given.set) {
    const size_t split = entry.find('=');
    bool known = false;
    for (const auto& [name, value] : styleValues(opts.style)) {
      if (split == std::string::npos || entry.substr(0, split) != name)
        continue;
      *value = std::strtof(entry.c_str() + split + 1, nullptr);
      known = true;
    }
    if (!known) throw std::runtime_error("--set " + entry + ": unknown");
  }
}

void VgeExample::applyLook() { opts.style = createStyle(opts.look); }

// Colors and light, and how the strands move: steel springs back, glass does
// not bend at all.
void VgeExample::applyMaterial() {
  FurStyle& style = opts.style;
  StrandMaterial& m = opts.strandMaterial;
  const std::string& name = opts.material;
  m = StrandMaterial{};
  opts.plant = Plant{};
  opts.grass = "none";
  const Options defaults;
  opts.rootColor = defaults.rootColor;
  opts.tipColor = defaults.tipColor;
  opts.textureAmount = 1.f;
  opts.randomColor = 0.5f;
  opts.roughness = defaults.roughness;
  if (name == "hair") return;
  if (name == "own") {
    m.hair = false;
    m.own = true;
    opts.roughness = 0.4f;
    opts.randomColor = 0.35f;
    return;
  }

  m.hair = false;
  opts.textureAmount = 0.f;
  opts.randomColor = 0.15f;
  const auto color = [&](glm::vec3 root, glm::vec3 tip) {
    opts.rootColor = root;
    opts.tipColor = tip;
  };
  // Wires and rods are thicker than hair, or their shape could not be seen.
  const auto thick = [&](float radius, int count) {
    style.radius = std::max(style.radius, radius);
    style.strandCount = std::min(style.strandCount, count);
  };
  if (name == "iron" || name == "gold" || name == "copper") {
    m.metallic = 1.f;
    thick(0.003f, 45000);
    style.stiffness = std::max(style.stiffness, 0.35f);
    style.damping = 0.02f;  // swings for a while
    style.gravity *= 0.5f;
    style.frizz *= 0.5f;
    if (name == "iron") {
      color({0.42f, 0.41f, 0.40f}, {0.62f, 0.63f, 0.64f});
      opts.roughness = 0.35f;
    } else if (name == "gold") {
      color({0.80f, 0.50f, 0.16f}, {1.f, 0.77f, 0.34f});
      opts.roughness = 0.2f;
    } else {
      color({0.55f, 0.22f, 0.13f}, {0.95f, 0.64f, 0.54f});
      opts.roughness = 0.25f;
    }
  } else if (name == "glass" || name == "amber") {
    m.transmission = 1.f;
    thick(0.006f, 14000);
    style.stiffness = 0.85f;
    style.gravity = 0.f;
    style.frizz = 0.f;
    opts.roughness = 0.04f;
    if (name == "glass")
      color({0.80f, 0.92f, 0.90f}, {0.97f, 1.f, 1.f});
    else
      color({0.70f, 0.18f, 0.02f}, {1.f, 0.62f, 0.12f});
  } else if (name == "plastic") {
    thick(0.004f, 30000);
    style.stiffness = std::max(style.stiffness, 0.3f);
    opts.roughness = 0.25f;
    color({0.02f, 0.12f, 0.45f}, {0.05f, 0.45f, 0.85f});
  } else if (name == "leaf") {
    style.stiffness = std::max(style.stiffness, 0.2f);
    opts.roughness = 0.5f;
    opts.plant.translucency = 0.6f;
    opts.randomColor = 0.6f;
    color({0.02f, 0.055f, 0.008f}, {0.16f, 0.30f, 0.045f});
  } else if (name == "neon") {
    m.glow = 5.f;
    thick(0.0035f, 25000);
    opts.roughness = 0.3f;
    color({0.02f, 0.10f, 0.30f}, {0.15f, 0.9f, 1.f});
  } else if (name == "oil") {
    m.metallic = 0.6f;
    m.thinFilm = 1.f;
    thick(0.0028f, 50000);
    opts.roughness = 0.2f;
    color({0.02f, 0.02f, 0.03f}, {0.05f, 0.05f, 0.06f});
  }
}

void VgeExample::applyPreset() {
  const std::string& name = opts.preset;
  FurStyle& style = opts.style;
  const auto use = [&](const char* model, const char* look,
                       const char* material, const char* pattern = "all") {
    opts.model = model;
    opts.look = look;
    opts.material = material;
    opts.pattern = pattern;
    applyLook();
    applyMaterial();
  };
  const auto grow = [&](const char* model, const char* grass) {
    opts.model = model;
    opts.pattern = "all";
    opts.grass = grass;
    applyGrass();
  };
  use("fox", "soft", "hair");
  opts.animation = 1;
  opts.path = "stand";
  if (name == "steel-wool") {
    use("sphere", "curly", "iron");
    style.curlRadius = 0.035f;
    style.radius = 0.0022f;
    style.strandCount = 60000;
    style.clump = 0.f;
    style.frizz = 0.15f;
  } else if (name == "iron-hedgehog") {
    use("apple", "hedgehog", "iron");
    style.length = 0.45f;
    style.radius = 0.008f;
    style.strandCount = 5000;
    style.lay = 0.5f;
  } else if (name == "glass-urchin") {
    use("sphere", "hedgehog", "glass");
    style.length = 0.75f;
    style.radius = 0.02f;
    style.strandCount = 1100;
    style.taper = 0.6f;
    style.lay = 0.f;
  } else if (name == "gold-fox") {
    use("fox", "soft", "gold");
  } else if (name == "copper-curls") {
    use("knot", "curly", "copper");
    style.radius = 0.0045f;
    style.strandCount = 16000;
    style.clump = 0.f;
    style.curlRadius = 0.028f;
  } else if (name == "neon-anemone") {
    use("torus", "long", "neon");
    style.gravity = -3.f;  // like under water
    style.clump = 0.1f;
    style.strandCount = 9000;
    style.radius = 0.005f;
  } else if (name == "oil-helmet") {
    use("helmet", "soft", "oil");
  } else if (name == "grass-hills") {
    grow("hills", "tall");
  } else if (name == "mohawk-helmet") {
    use("helmet", "long", "hair", "mohawk");
    style.length = 0.6f;
    style.stiffness = 0.5f;
    style.gravity = 0.f;
    style.lay = 0.1f;
    style.radius = 0.003f;
    opts.randomColor = 0.8f;
    opts.textureAmount = 0.f;
    opts.rootColor = {0.25f, 0.01f, 0.02f};
    opts.tipColor = {0.9f, 0.08f, 0.05f};
  } else if (name == "hairy-ship") {
    use("ship", "soft", "hair");
    style.length = 0.12f;
  } else if (name == "amber-shell") {
    use("seashell", "hedgehog", "amber");
    style.length = 0.25f;
    style.radius = 0.008f;
    style.strandCount = 7000;
    style.lay = 0.f;
  } else if (name == "plastic-brush") {
    use("cube", "hedgehog", "plastic", "stripes");
    style.length = 0.35f;
    style.lay = 0.f;
    style.strandCount = 30000;
  } else if (name == "own-helmet") {
    use("helmet", "soft", "own");
    style.length = 0.14f;
  } else if (name == "own-ship") {
    use("ship", "soft", "own");
    style.length = 0.07f;
    style.radius = 0.0013f;
    style.strandCount = 130000;
  } else if (name == "flower-hills") {
    grow("hills", "meadow");
  } else if (name == "wheat-field") {
    grow("terraces", "wheat");
  } else if (name == "reed-valley") {
    grow("valley", "reeds");
  } else if (name == "alpine") {
    grow("mountain", "meadow");
    style.length = 0.09f;
  } else if (name == "hairy-planet") {
    grow("planet", "alien");
  } else if (name == "running-fox") {
    use("fox", "long", "hair");
    style.length = 0.4f;
    opts.animation = 0;
    opts.path = "circle";
  } else if (name == "poodle-fox") {
    use("fox", "poodle", "hair");
  } else if (name == "ringlet-fox") {
    use("fox", "ringlets", "hair");
  } else if (name == "wavy-fox") {
    use("fox", "wavy", "hair");
  } else if (name == "fluffy-fox") {
    use("fox", "fluffy", "hair");
  } else if (name == "shaggy-fox") {
    use("fox", "shaggy", "hair");
  } else if (name == "matted-fox") {
    use("fox", "matted", "hair");
  } else if (name == "swirl-fox") {
    use("fox", "swirl", "hair");
  } else if (name == "sheep") {
    use("fox", "wool", "hair");
    opts.textureAmount = 0.f;
    opts.randomColor = 0.2f;
    opts.rootColor = {0.42f, 0.34f, 0.24f};
    opts.tipColor = {0.88f, 0.82f, 0.70f};
  } else if (name == "afro") {
    use("sphere", "afro", "hair");
    opts.textureAmount = 0.f;
    opts.rootColor = {0.02f, 0.012f, 0.008f};
    opts.tipColor = {0.12f, 0.06f, 0.03f};
  } else if (name == "candy-wool") {
    use("torus", "wool", "hair");
    style.length = 0.28f;
    opts.rootColor = {0.75f, 0.20f, 0.42f};
    opts.tipColor = {1.f, 0.62f, 0.78f};
  } else if (name == "gold-ringlets") {
    use("sphere", "ringlets", "gold");
    style.length = 0.75f;
    style.curlRadius = 0.05f;
  } else if (name == "neon-runner") {
    use("fox", "soft", "neon");
    style.length = 0.3f;
    opts.animation = 0;
    opts.path = "circle";
  }
}

// Blades of grass are strands too: stiff at the root, upright, a point at the
// tip. Some of them carry a flower or an ear.
void VgeExample::applyGrass() {
  const std::string name = opts.grass;
  if (name.empty() || name == "none") {
    applyLook();
    applyMaterial();
    return;
  }
  opts.look = "soft";
  opts.material = "leaf";
  applyLook();
  applyMaterial();
  opts.grass = name;
  FurStyle& style = opts.style;
  Plant& plant = opts.plant;
  style.length = 0.13f;
  style.radius = 0.0022f;
  style.taper = 1.f;
  style.randomLength = 0.5f;
  style.lay = 0.f;
  style.clump = 0.15f;
  style.curlRadius = 0.f;
  style.frizz = 0.06f;
  style.gravity = 2.5f;
  style.stiffness = 0.2f;
  style.strandCount = 130000;
  plant.patches = 0.8f;
  const auto color = [&](glm::vec3 root, glm::vec3 tip) {
    opts.rootColor = root;
    opts.tipColor = tip;
  };
  const auto heads = [&](float part, float length, float thickness,
                         glm::vec3 headColor) {
    plant.heads = part;
    plant.headLength = length;
    plant.headThickness = thickness;
    plant.headColor = headColor;
  };
  if (name == "lawn") {
    style.length = 0.045f;
    style.radius = 0.0016f;
    style.randomLength = 0.15f;
    style.stiffness = 0.5f;
    plant.patches = 0.35f;
    color({0.02f, 0.06f, 0.008f}, {0.09f, 0.25f, 0.035f});
  } else if (name == "meadow") {
    heads(0.035f, 0.14f, 5.5f, {1.f, 1.f, 1.f});
    plant.manyColors = true;
  } else if (name == "tall") {
    style.length = 0.26f;
    style.radius = 0.0035f;
    style.strandCount = 90000;
    style.gravity = 3.f;
  } else if (name == "wheat") {
    style.length = 0.17f;
    style.radius = 0.0016f;
    style.randomLength = 0.15f;
    style.gravity = 1.5f;
    color({0.14f, 0.10f, 0.03f}, {0.55f, 0.37f, 0.11f});
    heads(0.55f, 0.27f, 3.2f, {0.62f, 0.38f, 0.10f});
    plant.patches = 0.4f;
  } else if (name == "reeds") {
    style.length = 0.24f;
    style.radius = 0.0028f;
    style.strandCount = 70000;
    style.stiffness = 0.35f;
    color({0.05f, 0.08f, 0.02f}, {0.34f, 0.40f, 0.12f});
    heads(0.06f, 0.2f, 3.2f, {0.22f, 0.10f, 0.045f});
  } else if (name == "lavender") {
    style.length = 0.12f;
    style.radius = 0.0014f;
    style.randomLength = 0.25f;
    style.clump = 0.45f;
    color({0.05f, 0.09f, 0.03f}, {0.24f, 0.34f, 0.16f});
    heads(0.45f, 0.35f, 3.6f, {0.36f, 0.20f, 0.78f});
    plant.patches = 0.3f;
  } else if (name == "dry") {
    style.gravity = 4.f;
    style.frizz = 0.12f;
    color({0.18f, 0.11f, 0.04f}, {0.62f, 0.46f, 0.22f});
  } else if (name == "frozen") {
    style.stiffness = 0.7f;
    style.gravity = 0.5f;
    opts.roughness = 0.2f;
    color({0.08f, 0.14f, 0.12f}, {0.80f, 0.90f, 0.98f});
    plant.patches = 0.3f;
  } else if (name == "alien") {
    style.length = 0.2f;
    style.curlRadius = 0.01f;
    style.curlTurns = 1.5f;
    color({0.10f, 0.01f, 0.16f}, {0.65f, 0.10f, 0.55f});
    heads(0.03f, 0.1f, 6.f, {0.1f, 0.95f, 0.75f});
    opts.strandMaterial.glow = 0.4f;
  }
}

bool VgeExample::usesMaterial() const {
  return opts.step >= static_cast<int>(Step::kMaterial) &&
         !opts.strandMaterial.hair;
}

void VgeExample::initVulkan() {
  if (opts.model == "fox" && opts.modelFile.empty())
    camera.setViewTarget(glm::vec3{0.35f, -1.95f, -4.0f},
                         glm::vec3{0.05f, -0.95f, 0.f});
  else if (isTerrain(opts.model) && opts.model != "planet" &&
           opts.modelFile.empty())
    camera.setViewTarget(glm::vec3{0.6f, -1.9f, -3.6f},
                         glm::vec3{0.f, -0.42f, 0.f});
  else
    camera.setViewTarget(glm::vec3{0.f, -2.f, -4.2f},
                         glm::vec3{0.f, -1.25f, 0.f});
  camera.setPerspectiveProjection(
      glm::radians(45.f),
      static_cast<float>(width) / static_cast<float>(height), 0.1f, 64.f);
  VgeBase::initVulkan();
}

void VgeExample::getEnabledFeatures() {
  // for the textures of the model
  enabledFeatures.samplerAnisotropy =
      physicalDevice.getFeatures().samplerAnisotropy;
  // Neighboring strands grow on parts with different textures.
  features12.descriptorIndexing = false;
  features12.shaderSampledImageArrayNonUniformIndexing = true;
  deviceCreatepNextChain = &features12;
}

void VgeExample::prepare() {
  VgeBase::prepare();
  loadModel();
  growRoots();
  createBuffers();
  createShadowMap();
  createSceneTarget();
  sky = std::make_unique<vgeu::IBLBaker>(
      device, globalAllocator->getAllocator(), queue, commandPool);
  vgeu::IBLBakeConfig skyConfig;
  skyConfig.hdrPath =
      getAssetsPath() + "/textures/hdr/tree_lined_driveway_4k.hdr";
  skyConfig.commonShadersPath = getShadersPath() + "/common";
  sky->bake(skyConfig);
  createDescriptors();
  createPipelines();
  queryPool = vk::raii::QueryPool(
      device, vk::QueryPoolCreateInfo({}, vk::QueryType::eTimestamp,
                                      kTimestamps * MAX_CONCURRENT_FRAMES));
  prepared = true;
}

// ---------------------------------------------------------------------------
// Model and roots

void VgeExample::loadModel() {
  const bool fox = opts.model == "fox" && opts.modelFile.empty();
  const bool land = opts.modelFile.empty() && isTerrain(opts.model);
  const ModelFile file = land ? ModelFile{opts.model, ""}
                              : kModelFiles[indexOf(kModels, opts.model)];
  const bool computed = opts.modelFile.empty() && file.path.empty();
  // A computed surface needs the texture of some file, an empty one.
  const std::string path =
      !opts.modelFile.empty()
          ? opts.modelFile
          : getAssetsPath() + (computed ? kModelFiles[0].path : file.path);
  vgeu::FileLoadingFlags flags{};
  if (!fox) flags = vgeu::FileLoadingFlagBits::kPreTransformVertices;
  model = std::make_unique<vgeu::glTF::Model>(
      device, globalAllocator->getAllocator(), queue, commandPool,
      MAX_CONCURRENT_FRAMES);
  std::vector<vgeu::glTF::Vertex> vertices;
  model->loadFromFile(path, flags, 1.f, &vertices, &indices);
  if (computed) {
    const Surface surface =
        land ? createTerrain(opts.model) : createSurface(opts.model);
    vertices.clear();
    indices = surface.indices;
    for (const SurfacePoint& point : surface.points) {
      vgeu::glTF::Vertex vertex{};
      vertex.pos = glm::vec4(point.position, 1.f);
      vertex.normal = glm::vec4(point.normal, 0.f);
      vertex.uv = point.uv;
      vertex.color = glm::vec4(point.color, point.growth);
      vertices.push_back(vertex);
    }
  } else if (opts.modelFile.empty() && file.lies) {
    for (auto& vertex : vertices) {
      vertex.pos = glm::vec4(vertex.pos.y, -vertex.pos.z, -vertex.pos.x, 1.f);
      vertex.normal =
          glm::vec4(vertex.normal.y, -vertex.normal.z, -vertex.normal.x, 0.f);
    }
  }
  hasTexture = land || (!computed &&
                        (opts.model != "sphere" || !opts.modelFile.empty()));
  // Every vertex remembers which material it belongs to.
  std::vector<uint32_t> materialOf(vertices.size(), 0);
  const auto& materials = model->getMaterials();
  // Without a texture: white
  const vgeu::Texture* white = materials.back().occlusionTexture;
  for (size_t i = 0; i < std::min<size_t>(materials.size(), kSkinMaterials);
       i++) {
    const auto& source = materials[i];
    SkinMaterial material;
    if (computed) {
      material.color = glm::vec4(land ? glm::vec3{1.f} : glm::vec3{0.8f}, 1.f);
    } else {
      material.color = source.baseColorFactor;
      material.metallic = source.metallicFactor;
      material.roughness = source.roughnessFactor;
      if (source.alphaMode !=
          vgeu::glTF::Material::AlphaMode::kALPHAMODE_OPAQUE)
        material.cutoff = 0.5f;
    }
    skinMaterials.push_back(material);
    const bool textured = !computed && source.baseColorTexture;
    skinTextures.push_back(textured ? source.baseColorTexture : white);
    skinTextures.push_back(source.metallicRoughnessTexture);
    skinTextures.push_back(source.emissiveTexture);
  }
#ifdef __EMSCRIPTEN__
  createSkinLayers();
#endif
  skinTextures.resize(3 * kSkinMaterials, white);
  if (!computed) {
    for (const auto& range : model->getMaterialRanges())
      for (uint32_t i = 0; i < range.indexCount; i++)
        materialOf[indices[range.firstIndex + i]] =
            std::min(range.material, kSkinMaterials - 1);
  }
  for (const auto& vertex : vertices) vertexColors.push_back(vertex.color);

  // Every model gets the same size. In the files up is +y, here it is -y.
  glm::vec3 low{std::numeric_limits<float>::max()}, high{-low};
  for (const auto& vertex : vertices) {
    low = glm::min(low, glm::vec3(vertex.pos));
    high = glm::max(high, glm::vec3(vertex.pos));
  }
  const glm::vec3 center = 0.5f * (low + high);
  const float width = std::max(high.x - low.x, high.z - low.z);
  const float scale =
      2.f / (fox ? high.y - low.y : std::max(high.y - low.y, 0.7f * width));
  const float bottom = fox || (land && opts.model != "planet") ? 0.f : -0.25f;
  modelMatrix = glm::translate(glm::mat4{1.f}, glm::vec3{0.f, bottom, 0.f});
  modelMatrix = glm::rotate(
      modelMatrix, glm::radians(opts.modelFile.empty() ? file.angle : 0.f),
      glm::vec3{0.f, 1.f, 0.f});
  modelMatrix = glm::scale(modelMatrix, glm::vec3{scale, -scale, scale});
  modelMatrix = glm::translate(
      modelMatrix, glm::vec3{-center.x, -low.y, -center.z + (fox ? 8.f : 0.f)});

  // Low poly models have a normal per triangle: at every edge the shells would
  // tear apart, and the strands would leave a gap. Vertices in the same place
  // get the same normal here, the average of their triangles.
  using Key = std::tuple<int, int, int>;
  const float grid = 5e3f * scale;
  const auto keyOf = [&](const glm::vec4& p) {
    return Key(std::lround(p.x * grid), std::lround(p.y * grid),
               std::lround(p.z * grid));
  };
  std::map<Key, glm::vec3> smoothNormals;
  for (size_t i = 0; i + 2 < indices.size(); i += 3) {
    const auto &a = vertices[indices[i]], &b = vertices[indices[i + 1]],
               &c = vertices[indices[i + 2]];
    // As long as the area of the triangle: large ones count more.
    glm::vec3 n =
        glm::cross(glm::vec3(b.pos - a.pos), glm::vec3(c.pos - a.pos));
    if (glm::dot(n, glm::vec3(a.normal)) < 0.f) n = -n;
    for (const auto* vertex : {&a, &b, &c})
      smoothNormals.try_emplace(keyOf(vertex->pos), 0.f).first->second += n;
  }

  restVertices.reserve(vertices.size());
  float landGrowth = 1.f;
  for (const auto& vertex : vertices) {
    const glm::vec3 p = vertex.pos;
    if (land) landGrowth = vertex.color.w;
    const glm::vec3 n =
        glm::normalize(smoothNormals.at(keyOf(vertex.pos)) + 1e-12f);
    // Along the body to the tail and down, or just down
    glm::vec3 flow =
        fox ? glm::vec3{0.f, -0.35f, -1.f} : glm::vec3{0.f, -1.f, 0.f};
    float length = land ? landGrowth : 1.f;
    if (fox) {
      // Short at the nose and the ears, and on the legs. Long on the tail.
      const float face =
          glm::smoothstep(28.f, 58.f, p.z) * glm::smoothstep(35.f, 48.f, p.y);
      const float legs = (1.f - glm::smoothstep(20.f, 34.f, p.y)) *
                         glm::smoothstep(-52.f, -42.f, p.z);
      const float tail = 1.f - glm::smoothstep(-60.f, -40.f, p.z);
      length = glm::mix(1.f, 0.16f, face) * glm::mix(1.f, 0.25f, legs) *
               glm::mix(1.f, 1.35f, tail);
    }
    flow -= n * glm::dot(flow, n);
    RestVertex rest;
    rest.position = glm::vec4(p, fox ? vertex.pos.w : -1.f);
    rest.normal = glm::vec4(n, length);
    rest.flow = glm::vec4(flow, 0.f);
    rest.joints = vertex.joint0;
    rest.weights = vertex.weight0;
    rest.uv = glm::vec4(
        vertex.uv, static_cast<float>(materialOf[restVertices.size()]), 0.f);
    restVertices.push_back(rest);
  }
}

// Spreads the strands evenly over the surface, whatever the triangles look
// like: large triangles get more of them.
void VgeExample::growRoots() {
  vgeu::Random random(7);
  const size_t triangleCount = indices.size() / 3;
  std::vector<float> areaSum(triangleCount);
  float total = 0.f;
  const auto position = [&](size_t index) {
    return glm::vec3(restVertices[indices[index]].position);
  };
  for (size_t t = 0; t < triangleCount; t++) {
    const glm::vec3 a = position(3 * t);
    const float area = 0.5f * glm::length(glm::cross(position(3 * t + 1) - a,
                                                     position(3 * t + 2) - a));
    // No strands for bare ground
    bool grows = false;
    for (size_t k = 0; k < 3; k++)
      grows |= restVertices[indices[3 * t + k]].normal.w > 0.02f;
    total += grows ? area : 0.f;
    areaSum[t] = total;
  }

  roots.resize(kMaxStrands);
  std::vector<glm::vec3> places(kMaxStrands), normals(kMaxStrands);
  for (uint32_t i = 0; i < kMaxStrands; i++) {
    // The first triangle whose sum of areas is above a random part of all
    const auto found = std::upper_bound(areaSum.begin(), areaSum.end(),
                                        random.uniform() * total);
    const size_t t =
        std::min<size_t>(found - areaSum.begin(), triangleCount - 1);
    // Even on a triangle: points in the other half of the parallelogram are
    // turned back into it.
    float u = random.uniform(), v = random.uniform();
    if (u + v > 1.f) {
      u = 1.f - u;
      v = 1.f - v;
    }
    roots[i] = {static_cast<uint32_t>(t), u,   v, random.uniform(),
                glm::vec2{0.f},           1.f, i};
    places[i] = (1.f - u - v) * position(3 * t) + u * position(3 * t + 1) +
                v * position(3 * t + 2);
    normals[i] = glm::vec3(restVertices[indices[3 * t]].normal);
  }

  // The first strands are guides, any others belong to the nearest one. The
  // guides are sorted by z, so that the search can stop early.
  std::vector<uint32_t> order(kGuides);
  std::iota(order.begin(), order.end(), 0u);
  std::sort(order.begin(), order.end(),
            [&](uint32_t a, uint32_t b) { return places[a].z < places[b].z; });
  std::vector<float> zs(kGuides);
  for (uint32_t i = 0; i < kGuides; i++) zs[i] = places[order[i]].z;
  for (uint32_t i = kGuides; i < kMaxStrands; i++) {
    const glm::vec3 p = places[i];
    float best = std::numeric_limits<float>::max();
    const int start = static_cast<int>(
        std::lower_bound(zs.begin(), zs.end(), p.z) - zs.begin());
    const auto visit = [&](int k) {
      const float dz = zs[k] - p.z;
      if (dz * dz > best) return false;
      const uint32_t guide = order[k];
      const glm::vec3 d = places[guide] - p;
      // Not one on the other side of an ear or a leg
      const float penalty =
          glm::dot(normals[guide], normals[i]) < 0.3f ? 1e6f : 1.f;
      const float distance = glm::dot(d, d) * penalty;
      if (distance < best) {
        best = distance;
        roots[i].clump = guide;
      }
      return true;
    };
    for (int k = start; k < static_cast<int>(kGuides) && visit(k); k++) {
    }
    for (int k = start - 1; k >= 0 && visit(k); k--) {
    }
  }
}

// ---------------------------------------------------------------------------
// Resources

void VgeExample::createBuffers() {
  const VmaAllocator allocator = globalAllocator->getAllocator();
  const auto storage = vk::BufferUsageFlagBits::eStorageBuffer;
  const auto upload = [&](const auto& data) {
    return vgeu::createDeviceBuffer(device, allocator, queue, commandPool,
                                    data.data(), data.size() * sizeof(data[0]),
                                    storage);
  };
  restVertexBuffer = upload(restVertices);
  indexBuffer = upload(indices);
  rootBuffer = upload(roots);
  skinMaterialBuffer = upload(skinMaterials);
  vertexColorBuffer = upload(vertexColors);
  lifeBuffer = upload(
      std::vector<glm::vec4>(kMaxStrands, glm::vec4{1.f, 0.f, 0.f, 0.f}));
  lifeStart = opts.startBare ? 1 : 2;
  dyeBuffer = vgeu::createDeviceBuffer(
      allocator, vk::DeviceSize{kMaxStrands} * 3 * sizeof(glm::vec4), storage);
  constexpr vk::DeviceSize kVertexSize = 5 * sizeof(glm::vec4);
  vertexBuffer = vgeu::createDeviceBuffer(
      allocator, restVertices.size() * kVertexSize, storage);
  const vk::DeviceSize points =
      vk::DeviceSize{kMaxStrands} * kPoints * sizeof(glm::vec4);
  positionBuffer = vgeu::createDeviceBuffer(allocator, points, storage);
  previousBuffer = vgeu::createDeviceBuffer(allocator, points, storage);
  // center, motion, distance, nearest (all bits set: nothing found)
  std::array<uint32_t, 12> brush{};
  brush[9] = 0xffffffffu;
  brushBuffer = upload(brush);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    uniformBuffers.push_back(vgeu::createMappedBuffer(
        allocator, sizeof(FurUbo), vk::BufferUsageFlagBits::eUniformBuffer));
    skinBuffers.push_back(
        vgeu::createMappedBuffer(allocator, sizeof(SkinData), storage));
  }
}

void VgeExample::createShadowMap() {
  shadowMap = std::make_unique<vgeu::VgeuImage>(
      device, globalAllocator->getAllocator(), kShadowFormat, kShadowSize,
      vk::ImageTiling::eOptimal,
      vk::ImageUsageFlagBits::eDepthStencilAttachment |
          vk::ImageUsageFlagBits::eSampled,
      vk::ImageLayout::eUndefined, VMA_MEMORY_USAGE_AUTO,
      VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT,
      vk::ImageAspectFlagBits::eDepth, 1);
  const vk::AttachmentDescription attachment(
      {}, kShadowFormat, vk::SampleCountFlagBits::e1,
      vk::AttachmentLoadOp::eClear, vk::AttachmentStoreOp::eStore,
      vk::AttachmentLoadOp::eDontCare, vk::AttachmentStoreOp::eDontCare,
      vk::ImageLayout::eUndefined, vk::ImageLayout::eShaderReadOnlyOptimal);
  const vk::AttachmentReference depth(
      0, vk::ImageLayout::eDepthStencilAttachmentOptimal);
  // Not all in one constructor call: with only {} before it, the compiler takes
  // &depth for the color attachments, and there would be no depth buffer.
  vk::SubpassDescription subpass;
  subpass.pDepthStencilAttachment = &depth;
  const auto depthStages = vk::PipelineStageFlagBits::eEarlyFragmentTests |
                           vk::PipelineStageFlagBits::eLateFragmentTests;
  // Not before the last frame has read the map, and read it only when it is
  // complete
  const std::array<vk::SubpassDependency, 2> dependencies{
      vk::SubpassDependency(VK_SUBPASS_EXTERNAL, 0,
                            vk::PipelineStageFlagBits::eFragmentShader,
                            depthStages, vk::AccessFlagBits::eShaderRead,
                            vk::AccessFlagBits::eDepthStencilAttachmentWrite),
      vk::SubpassDependency(0, VK_SUBPASS_EXTERNAL, depthStages,
                            vk::PipelineStageFlagBits::eFragmentShader,
                            vk::AccessFlagBits::eDepthStencilAttachmentWrite,
                            vk::AccessFlagBits::eShaderRead)};
  shadowPass = vk::raii::RenderPass(
      device, vk::RenderPassCreateInfo({}, attachment, subpass, dependencies));
  shadowFramebuffer = vk::raii::Framebuffer(
      device,
      vk::FramebufferCreateInfo({}, *shadowPass, *shadowMap->getImageView(),
                                kShadowSize.width, kShadowSize.height, 1));
  vk::SamplerCreateInfo samplerCI;
  samplerCI.addressModeU = vk::SamplerAddressMode::eClampToEdge;
  samplerCI.addressModeV = vk::SamplerAddressMode::eClampToEdge;
  shadowSampler = vk::raii::Sampler(device, samplerCI);
  sceneSampler = vk::raii::Sampler(device, samplerCI);
}

void VgeExample::createSceneTarget() {
  const vk::Extent2D extent = swapChainData->swapChainExtent;
  const auto samples = vk::SampleCountFlagBits::e4;
  const auto create = [&](vk::Format format, vk::ImageUsageFlags usage,
                          vk::ImageAspectFlags aspect,
                          vk::SampleCountFlagBits count) {
    return std::make_unique<vgeu::VgeuImage>(
        device, globalAllocator->getAllocator(), format, extent,
        vk::ImageTiling::eOptimal, usage, vk::ImageLayout::eUndefined,
        VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT,
        aspect, 1, count);
  };
  sceneColor = create(kSceneFormat, vk::ImageUsageFlagBits::eColorAttachment,
                      vk::ImageAspectFlagBits::eColor, samples);
  sceneDepth =
      create(kShadowFormat, vk::ImageUsageFlagBits::eDepthStencilAttachment,
             vk::ImageAspectFlagBits::eDepth, samples);
  sceneResolved =
      create(kSceneFormat,
             vk::ImageUsageFlagBits::eColorAttachment |
                 vk::ImageUsageFlagBits::eSampled,
             vk::ImageAspectFlagBits::eColor, vk::SampleCountFlagBits::e1);

  if (!*scenePass) {
    const auto dontCare = vk::AttachmentLoadOp::eDontCare;
    const std::array<vk::AttachmentDescription, 3> attachments{
        vk::AttachmentDescription(
            {}, kSceneFormat, samples, vk::AttachmentLoadOp::eClear,
            vk::AttachmentStoreOp::eDontCare, dontCare,
            vk::AttachmentStoreOp::eDontCare, vk::ImageLayout::eUndefined,
            vk::ImageLayout::eColorAttachmentOptimal),
        vk::AttachmentDescription(
            {}, kShadowFormat, samples, vk::AttachmentLoadOp::eClear,
            vk::AttachmentStoreOp::eDontCare, dontCare,
            vk::AttachmentStoreOp::eDontCare, vk::ImageLayout::eUndefined,
            vk::ImageLayout::eDepthStencilAttachmentOptimal),
        vk::AttachmentDescription({}, kSceneFormat, vk::SampleCountFlagBits::e1,
                                  dontCare, vk::AttachmentStoreOp::eStore,
                                  dontCare, vk::AttachmentStoreOp::eDontCare,
                                  vk::ImageLayout::eUndefined,
                                  vk::ImageLayout::eShaderReadOnlyOptimal)};
    const vk::AttachmentReference color(
        0, vk::ImageLayout::eColorAttachmentOptimal);
    const vk::AttachmentReference depth(
        1, vk::ImageLayout::eDepthStencilAttachmentOptimal);
    const vk::AttachmentReference resolve(
        2, vk::ImageLayout::eColorAttachmentOptimal);
    const vk::SubpassDescription subpass({}, vk::PipelineBindPoint::eGraphics,
                                         {}, color, resolve, &depth);
    const auto output = vk::PipelineStageFlagBits::eColorAttachmentOutput |
                        vk::PipelineStageFlagBits::eEarlyFragmentTests |
                        vk::PipelineStageFlagBits::eLateFragmentTests;
    const auto writes = vk::AccessFlagBits::eColorAttachmentWrite |
                        vk::AccessFlagBits::eDepthStencilAttachmentWrite;
    const std::array<vk::SubpassDependency, 2> dependencies{
        vk::SubpassDependency(
            VK_SUBPASS_EXTERNAL, 0,
            output | vk::PipelineStageFlagBits::eFragmentShader, output, writes,
            writes | vk::AccessFlagBits::eDepthStencilAttachmentRead),
        vk::SubpassDependency(0, VK_SUBPASS_EXTERNAL, output,
                              vk::PipelineStageFlagBits::eFragmentShader,
                              writes, vk::AccessFlagBits::eShaderRead)};
    scenePass = vk::raii::RenderPass(
        device,
        vk::RenderPassCreateInfo({}, attachments, subpass, dependencies));
  }
  const std::array<vk::ImageView, 3> views{*sceneColor->getImageView(),
                                           *sceneDepth->getImageView(),
                                           *sceneResolved->getImageView()};
  sceneFramebuffer = vk::raii::Framebuffer(
      device, vk::FramebufferCreateInfo({}, *scenePass, views, extent.width,
                                        extent.height, 1));
}

void VgeExample::createDescriptors() {
  using Type = vk::DescriptorType;
  const auto all = vk::ShaderStageFlagBits::eCompute |
                   vk::ShaderStageFlagBits::eVertex |
                   vk::ShaderStageFlagBits::eFragment;
  // The numbers of the bindings in the shaders
  descriptors = std::make_unique<vgeu::DescriptorTable>(
      device,
      std::vector<vgeu::Binding>{
          {Type::eUniformBuffer, all},
          {Type::eStorageBuffer, all},
          {Type::eStorageBuffer, all},
          {Type::eStorageBuffer, all},
          {Type::eStorageBuffer, all},
          {Type::eStorageBuffer, all},
          {Type::eStorageBuffer, all},
          {Type::eCombinedImageSampler, all, kSkinBindings},
          {Type::eCombinedImageSampler, all},
          {Type::eStorageBuffer, all},
          {Type::eStorageBuffer, all},
          {Type::eCombinedImageSampler, all},
          {Type::eCombinedImageSampler, all},
          {Type::eCombinedImageSampler, all},
          {Type::eCombinedImageSampler, all},
          {Type::eStorageBuffer, all},
          {Type::eStorageBuffer, all},
          {Type::eStorageBuffer, all},
          {Type::eStorageBuffer, all}},
      MAX_CONCURRENT_FRAMES);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    descriptors->write(i, 0, uniformBuffers[i]->descriptorInfo());
    descriptors->write(i, 10, skinBuffers[i]->descriptorInfo());
  }
  descriptors->writeAll(1, vertexBuffer->descriptorInfo());
  descriptors->writeAll(2, indexBuffer->descriptorInfo());
  descriptors->writeAll(3, rootBuffer->descriptorInfo());
  descriptors->writeAll(4, positionBuffer->descriptorInfo());
  descriptors->writeAll(5, previousBuffer->descriptorInfo());
  descriptors->writeAll(6, brushBuffer->descriptorInfo());
#ifdef __EMSCRIPTEN__
  descriptors->writeAll(
      7, vk::DescriptorImageInfo(skinTextures[0]->descriptorInfo.sampler,
                                 *skinLayersView,
                                 vk::ImageLayout::eShaderReadOnlyOptimal));
#else
  for (uint32_t i = 0; i < skinTextures.size(); i++)
    descriptors->writeAll(7, skinTextures[i]->descriptorInfo, i);
#endif
  descriptors->writeAll(15, skinMaterialBuffer->descriptorInfo());
  descriptors->writeAll(18, lifeBuffer->descriptorInfo());
  descriptors->writeAll(16, dyeBuffer->descriptorInfo());
  descriptors->writeAll(17, vertexColorBuffer->descriptorInfo());
  descriptors->writeAll(
      8, shadowMap->descriptorImageInfo(
             *shadowSampler, vk::ImageLayout::eShaderReadOnlyOptimal));
  descriptors->writeAll(9, restVertexBuffer->descriptorInfo());
  uint32_t binding = 11;
  for (const vgeu::VgeuImage* map : {&sky->envCubemap(), &sky->irradianceMap(),
                                     &sky->prefilteredMap(), &sky->brdfLut()}) {
    descriptors->writeAll(
        binding++,
        vk::DescriptorImageInfo(*sky->iblSampler(), *map->getImageView(),
                                vk::ImageLayout::eShaderReadOnlyOptimal));
  }

  compositeDescriptors = std::make_unique<vgeu::DescriptorTable>(
      device,
      std::vector<vgeu::Binding>{
          {Type::eCombinedImageSampler, vk::ShaderStageFlagBits::eFragment}},
      1);
  windowResized();
}

void VgeExample::createPipelines() {
  const std::string shaders = getShadersPath() + "/fur/";
  // The only push constant is a flag: 1 in the shadow pass, or in the second
  // pass of pick.comp.
  pipelineLayout = vgeu::createPipelineLayout(
      device, {descriptors->layout()},
      {{vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eCompute, 0,
        sizeof(uint32_t)}});
  compositeLayout =
      vgeu::createPipelineLayout(device, {compositeDescriptors->layout()});

  const auto compute = [&](const char* name) {
    return vgeu::createComputePipeline(device, pipelineCache, shaders + name,
                                       *pipelineLayout);
  };
  pipelines.skin = compute("skin.comp.spv");
  pipelines.dye = compute("dye.comp.spv");
  pipelines.pick = compute("pick.comp.spv");
  pipelines.simulate = compute("strand_sim.comp.spv");

  vgeu::GraphicsPipelineInfo info;
  info.layout = *pipelineLayout;
  info.renderPass = *scenePass;
  info.samples = vk::SampleCountFlagBits::e4;
  const auto graphics = [&](const char* vert, const char* frag) {
    info.vertexShader = shaders + vert;
    info.fragmentShader = frag ? shaders + frag : "";
    return vgeu::createGraphicsPipeline(device, pipelineCache, info);
  };
  pipelines.body = graphics("body.vert.spv", "body.frag.spv");
  pipelines.shell = graphics("shell.vert.spv", "shell.frag.spv");
  pipelines.sky = graphics("sky.vert.spv", "sky.frag.spv");
  info.topology = vk::PrimitiveTopology::eTriangleStrip;
  pipelines.ground = graphics("ground.vert.spv", "ground.frag.spv");
  info.topology = vk::PrimitiveTopology::eTriangleList;
  pipelines.strand = graphics("strand.vert.spv", "strand.frag.spv");

  info.samples = vk::SampleCountFlagBits::e1;
  info.renderPass = *shadowPass;
  info.colorAttachments = 0;
  pipelines.bodyShadow = graphics("body.vert.spv", nullptr);
  pipelines.strandShadow = graphics("strand.vert.spv", nullptr);

  info.colorAttachments = 1;
  info.renderPass = *renderPass;
  info.layout = *compositeLayout;
  info.depthTest = info.depthWrite = false;
  pipelines.composite = graphics("composite.vert.spv", "composite.frag.spv");
}

void VgeExample::viewChanged() {
  camera.setAspectRatio(static_cast<float>(width) / static_cast<float>(height));
}

void VgeExample::windowResized() {
  if (prepared || resized) createSceneTarget();
  compositeDescriptors->writeAll(
      0, sceneResolved->descriptorImageInfo(
             *sceneSampler, vk::ImageLayout::eShaderReadOnlyOptimal));
}

#ifdef __EMSCRIPTEN__
void VgeExample::createSkinLayers() {
  const auto layers = static_cast<uint32_t>(skinTextures.size());
  uint32_t size = 1;
  for (const vgeu::Texture* texture : skinTextures)
    size = std::max({size, texture->width, texture->height});
  size = std::min(size, 1024u);
  const vk::Format format = vk::Format::eR8G8B8A8Unorm;
  // No memory and no layout transitions: vk_webgpu.cpp needs neither.
  skinLayers = vk::raii::Image(
      device, vk::ImageCreateInfo(
                  {}, vk::ImageType::e2D, format, {size, size, 1}, 1, layers,
                  vk::SampleCountFlagBits::e1, vk::ImageTiling::eOptimal,
                  vk::ImageUsageFlagBits::eTransferDst |
                      vk::ImageUsageFlagBits::eSampled));
  const vk::ImageSubresourceRange all(vk::ImageAspectFlagBits::eColor, 0, 1, 0,
                                      layers);
  skinLayersView = vk::raii::ImageView(
      device,
      vk::ImageViewCreateInfo({}, *skinLayers, vk::ImageViewType::e2DArray,
                              format, {}, all));
  vgeu::oneTimeSubmit(
      device, commandPool, queue, [&](const vk::raii::CommandBuffer& cmd) {
        for (uint32_t i = 0; i < layers; i++) {
          const vgeu::Texture& source = *skinTextures[i];
          const auto corner = [](uint32_t w, uint32_t h) {
            return vk::Offset3D(static_cast<int32_t>(w),
                                static_cast<int32_t>(h), 1);
          };
          const auto color = vk::ImageAspectFlagBits::eColor;
          const vk::ImageBlit blit(
              {color, 0, 0, 1},
              {vk::Offset3D{}, corner(source.width, source.height)},
              {color, 0, i, 1}, {vk::Offset3D{}, corner(size, size)});
          cmd.blitImage(source.vgeuImage->getImage(),
                        vk::ImageLayout::eTransferSrcOptimal, *skinLayers,
                        vk::ImageLayout::eTransferDstOptimal, blit,
                        vk::Filter::eLinear);
        }
      });
}
#endif

// ---------------------------------------------------------------------------
// Frame

void VgeExample::updateMouse() {
  bool pressed = false;
  if (opts.brush != "none") {
    pressed = time > 0.3f;
    brushMode = indexOf(kBrushes, opts.brush);
    brushPosition = glm::vec2{width * (0.5f + 0.16f * std::sin(time * 2.5f)),
                              height * 0.45f};
  } else if (!ImGui::GetIO().WantCaptureMouse || brushPressed) {
    pressed = mouseData.left || mouseData.right || mouseData.middle;
    if (pressed) {
      brushMode = mouseData.right ? 2 : mouseData.middle ? 3 : opts.leftButton;
      brushPosition = mouseData.mousePos;
    }
  }
  if (opts.step < static_cast<int>(Step::kSimulation)) pressed = false;
  if (pressed && !brushPressed) brushBegins = true;
  brushPressed = pressed;
}

// Round curls need more than the points of the simulation.
uint32_t VgeExample::strandDetail() const {
  const FurStyle& style = opts.style;
  const bool round = opts.step >= static_cast<int>(Step::kStyle) &&
                     style.curlRadius > 0.012f && style.curlTurns > 1.f &&
                     style.zigzag < 0.5f;
  return round ? 2 : 1;
}

glm::vec3 VgeExample::walkingDirection() const {
  const glm::vec3 ahead = glm::normalize(glm::vec3(modelMatrix[2]));
  return glm::mat3(
             glm::rotate(glm::mat4{1.f}, heading, glm::vec3{0.f, 1.f, 0.f})) *
         ahead;
}

// The pose of the skeleton, and the way that the fox has gone
void VgeExample::updateFox(float dt) {
  if (opts.model != "fox" || !opts.modelFile.empty()) return;
  if (shownAnimation != opts.animation) {
    const bool first = shownAnimation == Options::kFromPreset;
    shownAnimation = opts.animation;
    if (!first) {
      oldPose = pose;
      fade = 1.f;
    }
  }
  if (opts.animation >= 0) animationTime += dt * opts.animationSpeed;
  model->updateAnimation(currentFrameIndex, opts.animation, animationTime,
                         true);
  std::vector<vgeu::glTF::MeshMatricesData> matrices;
  model->getSkinMatrices(matrices);
  pose = matrices.front();
  // For a moment this short, matrices can be mixed like numbers.
  fade = std::max(fade - dt / 0.25f, 0.f);
  if (fade > 0.f) {
    const float old = fade * fade * (3.f - 2.f * fade);
    pose.matrix += (oldPose.matrix - pose.matrix) * old;
    for (int i = 0; i < MAX_JOINT_MATRICES; i++)
      pose.jointMatrices[i] +=
          (oldPose.jointMatrices[i] - pose.jointMatrices[i]) * old;
  }

  // As fast as the feet go back while they are on the ground, in units of the
  // model: run, survey, walk
  constexpr std::array<float, 3> kSpeeds{300.f, 0.f, 135.f};
  constexpr float kRadius = 5.f;
  float target = 0.f;
  if (opts.path == "circle" && opts.animation >= 0)
    target = kSpeeds[opts.animation] * opts.animationSpeed *
             glm::length(glm::vec3(modelMatrix[2]));
  walkingSpeed += (target - walkingSpeed) * (1.f - std::exp(-dt / 0.12f));
  heading += walkingSpeed / kRadius * dt;
  place += walkingDirection() * walkingSpeed * dt;
}

void VgeExample::updateUniforms() {
  const FurStyle& style = opts.style;
  const Step step = static_cast<Step>(opts.step);
  const bool styled = step >= Step::kStyle;

  ubo.projection = camera.getProjection();
  // The camera goes with the fox, but does not turn with it.
  const glm::vec3 eye = camera.getPosition() + place;
  ubo.view = glm::translate(camera.getView(), -place);
  ubo.cameraPosition = glm::vec4(eye, time);
  ubo.place = glm::vec4(place, opts.path == "circle" ? 1.f : 0.f);

  const float angle = glm::radians(opts.lightAngle);
  const glm::vec3 light =
      glm::normalize(glm::vec3{std::sin(angle), -0.95f, -std::cos(angle)});
  ubo.lightDirection = glm::vec4(light, opts.lightIntensity);
  // A camera for the light, just large enough for the model
  const glm::vec3 center = place + glm::vec3{0.f, -1.1f, 0.f};
  const float radius = 2.7f;
  const glm::vec3 forward = -light;
  const glm::vec3 right =
      glm::normalize(glm::cross(forward, glm::vec3{0.f, 1.f, 0.f}));
  const glm::vec3 up = glm::cross(forward, right);
  glm::mat4 lightMatrix{1.f};
  const glm::vec3 origin = center - forward * radius;
  for (int i = 0; i < 3; i++) {
    lightMatrix[i][0] = right[i] / radius;
    lightMatrix[i][1] = up[i] / radius;
    lightMatrix[i][2] = forward[i] / (2.f * radius);
  }
  lightMatrix[3] = glm::vec4(-glm::dot(right, origin) / radius,
                             -glm::dot(up, origin) / radius,
                             -glm::dot(forward, origin) / (2.f * radius), 1.f);
  ubo.lightViewProjection = lightMatrix;

  ubo.rootColor =
      glm::vec4(opts.rootColor, hasTexture ? opts.textureAmount : 0.f);
  ubo.tipColor = glm::vec4(
      opts.tipColor, step >= Step::kShadedShells ? opts.randomColor : 0.f);
  ubo.strand = glm::vec4(style.length, style.radius, styled ? style.taper : 0.f,
                         step == Step::kShells ? 0.f : style.randomLength);
  ubo.style = styled ? glm::vec4(style.curlRadius, style.curlTurns, style.frizz,
                                 style.clump)
                     : glm::vec4(0.f);
  ubo.curls =
      glm::vec4(style.flatCurls, style.randomCurls, style.locks, style.zigzag);
  ubo.noise = styled ? glm::vec4(style.noise, std::max(style.noiseSize, 0.02f),
                                 style.patchy, style.undercoat)
                     : glm::vec4(0.f, 1.f, 0.f, 0.f);
  ubo.physics =
      glm::vec4(style.gravity, style.stiffness, style.damping, style.inertia);
  ubo.wind = glm::vec4(opts.wind, opts.gusts);
  // Strands stay behind by themselves, shells have no memory.
  if (step < Step::kStrands)
    ubo.wind -= glm::vec4(3.f * walkingSpeed * walkingDirection(), 0.f);
  ubo.brush = glm::vec4(opts.brushRadius, opts.brushStrength, brushMode,
                        opts.trimLength);
  // Shells get their own cheap shadow, only strands are in the shadow map.
  const bool hairLight = step >= Step::kHairLight;
  ubo.shading = glm::vec4(hairLight                     ? opts.lightModel
                          : step == Step::kShadedShells ? 1
                                                        : 0,
                          hairLight ? opts.shadow : 0.f, opts.roughness,
                          styled && opts.fadeThin ? 1.f : 0.f);
  ubo.shell = glm::vec4(opts.shellCount, opts.shellDensity, opts.shellThickness,
                        step == Step::kShells ? 0.f : 1.f);
  ubo.lay =
      glm::vec4(step == Step::kShells ? 0.f : style.lay,
                step >= Step::kMaterial ? indexOf(kPatterns, opts.pattern) : 0,
                opts.patternSize,
                hasTexture && step >= Step::kMaterial &&
                        (opts.pattern != "all" || isTerrain(opts.model))
                    ? 1.f
                    : 0.f);
  const StrandMaterial& m = opts.strandMaterial;
  const bool material = usesMaterial();
  ubo.material =
      material ? glm::vec4(m.metallic, m.transmission, m.refraction, m.glow)
               : glm::vec4(0.f);
  ubo.surface = glm::vec4(m.thinFilm, opts.skyIntensity,
                          material && opts.showSky ? 1.f : 0.f,
                          material ? (m.own ? 2.f : 1.f) : 0.f);
  const Plant& plant = opts.plant;
  if (material) {
    ubo.plant = glm::vec4(plant.heads, plant.headLength, plant.headThickness,
                          plant.translucency);
    ubo.plantColor = glm::vec4(plant.headColor, plant.manyColors ? 1.f : 0.f);
    ubo.plantMore = glm::vec4(plant.patches, opts.vary, 0.f, 0.f);
  } else {
    ubo.plant = ubo.plantColor = ubo.plantMore = glm::vec4(0.f);
  }

  // The change of the state must not get lost in a frame without simulation.
  const bool lives = step >= Step::kLife;
  const float fallRate =
      time < fallAllUntil ? std::max(opts.fallRate, 1.5f) : opts.fallRate;
  ubo.life = lives ? glm::vec4(opts.growSeconds, fallRate,
                               opts.growAgain ? 1.f : 0.f, lifeStart)
                   : glm::vec4(0.f, 0.f, 0.f, 2.f);

  const glm::vec2 ndc = 2.f * brushPosition / glm::vec2(width, height) - 1.f;
  const glm::vec3 direction = glm::mat3(camera.getInverseView()) *
                              glm::vec3{ndc.x / ubo.projection[0][0],
                                        ndc.y / ubo.projection[1][1], 1.f};
  ubo.mouseOrigin = glm::vec4(eye, brushPressed ? 1.f : 0.f);
  ubo.mouseDirection =
      glm::vec4(glm::normalize(direction), brushBegins ? 1.f : 0.f);
  ubo.step =
      glm::vec4(kTimeStep, resetStrands ? 1.f : 0.f, static_cast<float>(height),
                step >= Step::kSimulation ? 1.f : 0.f);
  ubo.counts = glm::uvec4(style.strandCount, indices.size() / 3,
                          restVertices.size(), substeps);
  std::memcpy(uniformBuffers[currentFrameIndex]->getMappedData(), &ubo,
              sizeof(ubo));

  SkinData skin;
  skin.model = modelMatrix;
  skin.place = glm::rotate(glm::translate(glm::mat4{1.f}, place), heading,
                           glm::vec3{0.f, 1.f, 0.f});
  skin.mesh = pose;
  std::memcpy(skinBuffers[currentFrameIndex]->getMappedData(), &skin,
              sizeof(skin));
}

void VgeExample::render() {
  if (!prepared) return;
  const vk::Result result =
      device.waitForFences(*waitFences[currentFrameIndex], VK_TRUE,
                           std::numeric_limits<uint64_t>::max());
  assert(result != vk::Result::eTimeout && "Timed out: waitFence");
  device.resetFences(*waitFences[currentFrameIndex]);
  prepareFrame();

  // The fence says that the last times of this frame index are ready.
  if (drawnFrames >= MAX_CONCURRENT_FRAMES) {
    const auto stamps = queryPool
                            .getResults<uint64_t>(
                                currentFrameIndex * kTimestamps, kTimestamps,
                                kTimestamps * sizeof(uint64_t),
                                sizeof(uint64_t), vk::QueryResultFlagBits::e64)
                            .second;
    const float period =
        physicalDevice.getProperties().limits.timestampPeriod * 1e-6f;
    for (size_t i = 0; i < gpuTimes.size(); i++) {
      const float ms = static_cast<float>(stamps[i + 1] - stamps[i]) * period;
      gpuTimes[i] += (ms - gpuTimes[i]) * (drawnFrames < 10 ? 1.f : 0.05f);
    }
  }
  drawnFrames++;

  // The simulation has its own time step, whatever the frame rate is. Frames
  // without a step draw the last state again.
  if (!paused) stepRest += std::min(frameTimer, 0.05f);
  substeps = static_cast<uint32_t>(stepRest / kTimeStep + 0.001f);
  stepRest = std::max(stepRest - substeps * kTimeStep, 0.f);
  updateFox(substeps * kTimeStep);
  time += substeps * kTimeStep;

  updateMouse();
  if (resetRoots) {
    device.waitIdle();
    rootBuffer = vgeu::createDeviceBuffer(
        device, globalAllocator->getAllocator(), queue, commandPool,
        roots.data(), roots.size() * sizeof(Root),
        vk::BufferUsageFlagBits::eStorageBuffer);
    descriptors->writeAll(3, rootBuffer->descriptorInfo());
    resetRoots = false;
  }
  updateUniforms();
  recordCommands();

  const vk::PipelineStageFlags waitStage =
      vk::PipelineStageFlagBits::eColorAttachmentOutput;
  queue.submit(vk::SubmitInfo(*presentCompleteSemaphores[currentFrameIndex],
                              waitStage, *drawCmdBuffers[currentFrameIndex],
                              *renderCompleteSemaphores[currentFrameIndex]),
               *waitFences[currentFrameIndex]);
  submitFrame();
}

void VgeExample::recordCommands() {
  const vk::raii::CommandBuffer& cmd = drawCmdBuffers[currentFrameIndex];
  const uint32_t firstQuery = currentFrameIndex * kTimestamps;
  cmd.begin({});
  cmd.resetQueryPool(*queryPool, firstQuery, kTimestamps);
  cmd.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe, *queryPool,
                     firstQuery);
  for (const auto point :
       {vk::PipelineBindPoint::eCompute, vk::PipelineBindPoint::eGraphics}) {
    cmd.bindDescriptorSets(point, *pipelineLayout, 0,
                           (*descriptors)[currentFrameIndex], nullptr);
  }

  if (substeps > 0 || resetStrands) {
    recordSimulation(cmd);
    resetStrands = false;
    lifeStart = 0;
    brushBegins = false;
  }
  cmd.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, *queryPool,
                     firstQuery + 1);
  recordShadow(cmd);
  cmd.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, *queryPool,
                     firstQuery + 2);
  recordScene(cmd);
  cmd.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, *queryPool,
                     firstQuery + 3);

  std::array<vk::ClearValue, 2> clearValues;
  clearValues[1].depthStencil = vk::ClearDepthStencilValue(1.f, 0);
  cmd.beginRenderPass(
      vk::RenderPassBeginInfo(
          *renderPass, *frameBuffers[currentImageIndex],
          vk::Rect2D({0, 0}, swapChainData->swapChainExtent), clearValues),
      vk::SubpassContents::eInline);
  vgeu::setFullViewport(cmd, swapChainData->swapChainExtent);
  cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *pipelines.composite);
  cmd.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *compositeLayout, 0,
                         (*compositeDescriptors)[0], nullptr);
  cmd.draw(3, 1, 0, 0);
  drawUI(cmd);
  cmd.endRenderPass();
  cmd.end();
}

void VgeExample::recordSimulation(const vk::raii::CommandBuffer& cmd) {
  const auto compute = vk::PipelineStageFlagBits::eComputeShader;
  const auto read = vk::AccessFlagBits::eShaderRead;
  const auto write = vk::AccessFlagBits::eShaderWrite;
  const auto drawing = vk::PipelineStageFlagBits::eVertexShader |
                       vk::PipelineStageFlagBits::eFragmentShader;
  const auto groups = [](size_t count) {
    return static_cast<uint32_t>((count + 63) / 64);
  };
  const auto dispatch = [&](const vk::raii::Pipeline& pipeline, size_t count) {
    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
    cmd.dispatch(groups(count), 1, 1);
    vgeu::memoryBarrier(cmd, compute, write, compute, read | write);
  };
  const auto flag = [&](uint32_t value) {
    cmd.pushConstants<uint32_t>(
        *pipelineLayout,
        vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eCompute, 0,
        value);
  };

  // The frame before this one may still be drawing from the same buffers.
  vgeu::memoryBarrier(cmd, drawing | compute, write, compute, read | write);
  flag(0);
  dispatch(pipelines.skin, restVertices.size());
  if (!dyed) dispatch(pipelines.dye, kMaxStrands);
  dyed = true;
  if (drawsStrands()) {
    dispatch(pipelines.pick, indices.size() / 3);
    flag(1);
    dispatch(pipelines.pick, 1);
    dispatch(pipelines.simulate, opts.style.strandCount);
  }
  vgeu::memoryBarrier(cmd, compute, write, drawing, read);
}

void VgeExample::recordShadow(const vk::raii::CommandBuffer& cmd) {
  const vk::ClearValue clear(vk::ClearDepthStencilValue(1.f, 0));
  cmd.beginRenderPass(
      vk::RenderPassBeginInfo(*shadowPass, *shadowFramebuffer,
                              vk::Rect2D({0, 0}, kShadowSize), clear),
      vk::SubpassContents::eInline);
  vgeu::setFullViewport(cmd, kShadowSize);
  cmd.pushConstants<uint32_t>(
      *pipelineLayout,
      vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eCompute, 0,
      1u);
  if (ubo.shading.y > 0.f) {
    cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *pipelines.bodyShadow);
    cmd.draw(static_cast<uint32_t>(indices.size()), 1, 0, 0);
    cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *pipelines.strandShadow);
    cmd.draw(6 * (kPoints - 1) * strandDetail(), opts.style.strandCount, 0, 0);
  }
  cmd.endRenderPass();
}

void VgeExample::recordScene(const vk::raii::CommandBuffer& cmd) {
  std::array<vk::ClearValue, 3> clearValues;
  clearValues[0].color = vk::ClearColorValue(0.30f, 0.33f, 0.38f, 1.f);
  clearValues[1].depthStencil = vk::ClearDepthStencilValue(1.f, 0);
  cmd.beginRenderPass(
      vk::RenderPassBeginInfo(
          *scenePass, *sceneFramebuffer,
          vk::Rect2D({0, 0}, swapChainData->swapChainExtent), clearValues),
      vk::SubpassContents::eInline);
  vgeu::setFullViewport(cmd, swapChainData->swapChainExtent);
  cmd.pushConstants<uint32_t>(
      *pipelineLayout,
      vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eCompute, 0,
      0u);
  const uint32_t indexCount = static_cast<uint32_t>(indices.size());
  if (ubo.surface.z > 0.f) {
    cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *pipelines.sky);
    cmd.draw(3, 1, 0, 0);
  }
  cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *pipelines.ground);
  cmd.draw(4, 1, 0, 0);
  cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *pipelines.body);
  cmd.draw(indexCount, 1, 0, 0);
  if (drawsStrands()) {
    cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *pipelines.strand);
    cmd.draw(6 * (kPoints - 1) * strandDetail(), opts.style.strandCount, 0, 0);
  } else {
    cmd.bindPipeline(vk::PipelineBindPoint::eGraphics, *pipelines.shell);
    cmd.draw(indexCount, opts.shellCount, 0, 0);
  }
  cmd.endRenderPass();
}

void VgeExample::renderLoopEnding() {
  if (maxFrames) {
    std::cout << "GPU: simulation " << gpuTimes[0] << " ms, shadow map "
              << gpuTimes[1] << " ms, scene " << gpuTimes[2] << " ms"
              << std::endl;
  }
}

void VgeExample::onUpdateUIOverlay() {
  ImGui::SetWindowSize(ImVec2(400.f, 760.f), ImGuiCond_FirstUseEver);
  FurStyle& style = opts.style;
  int stepIndex = opts.step - 1;
  if (ImGui::Combo("step", &stepIndex, kStepNames,
                   static_cast<int>(Step::kCount))) {
    opts.step = stepIndex + 1;
    lifeStart = opts.startBare ? 1 : 2;
    resetStrands = true;
  }
  if (opts.step >= static_cast<int>(Step::kMaterial) &&
      combo("preset", kPresets, opts.preset)) {
    const std::string before = opts.model;
    const bool fromFile = !opts.modelFile.empty();
    opts.modelFile.clear();
    applyPreset();
    resetStrands = true;
    if (opts.model != before || fromFile) restart = true;
  }
  if (combo("model", kModels, opts.model)) {
    opts.modelFile.clear();
    restart = true;
  }
  if (combo("look", kLooks, opts.look)) {
    applyLook();
    applyMaterial();
    resetStrands = true;
  }
  if (opts.step >= static_cast<int>(Step::kStyle)) {
    if (ImGui::Button("random fur")) {
      opts.randomFur++;
      opts.style = createRandomStyle(opts.randomFur);
      resetStrands = true;
    }
    ImGui::SameLine();
    ImGui::Text("--random-fur %d", opts.randomFur);
  }
  if (opts.step >= static_cast<int>(Step::kMaterial)) {
    if (combo("material", kMaterials, opts.material)) {
      applyLook();
      applyMaterial();
      resetStrands = true;
    }
    if (combo("grass", kGrasses, opts.grass)) {
      applyGrass();
      resetStrands = true;
    }
    if (combo("grows", kPatterns, opts.pattern)) resetStrands = true;
    if (opts.pattern != "all" &&
        ImGui::SliderFloat("pattern size", &opts.patternSize, 0.05f, 1.5f))
      resetStrands = true;
  }
  if (opts.model == "fox") {
    int animation = opts.animation + 1;
    if (ImGui::Combo("animation", &animation, "none\0run\0survey\0walk\0"))
      opts.animation = animation - 1;
    ImGui::SliderFloat("its speed", &opts.animationSpeed, 0.f, 3.f);
    combo("path", kPaths, opts.path);
  }
  if (gpuTimes[2] > 0.f)  // the web version has no timers
    ImGui::Text("GPU: simulation %.2f, shadow %.2f, scene %.2f ms", gpuTimes[0],
                gpuTimes[1], gpuTimes[2]);

  const Step step = static_cast<Step>(opts.step);
  if (step >= Step::kSimulation &&
      ImGui::CollapsingHeader("mouse", ImGuiTreeNodeFlags_DefaultOpen)) {
    ImGui::TextUnformatted("right: blow, middle: trim, left:");
    ImGui::RadioButton("comb", &opts.leftButton, 1);
    ImGui::SameLine();
    ImGui::RadioButton("blow", &opts.leftButton, 2);
    ImGui::SameLine();
    ImGui::RadioButton("trim", &opts.leftButton, 3);
    if (step >= Step::kLife) {
      ImGui::RadioButton("pluck", &opts.leftButton, 4);
      ImGui::SameLine();
      ImGui::RadioButton("grow", &opts.leftButton, 5);
    } else if (opts.leftButton > 3) {
      opts.leftButton = 1;
    }
    ImGui::SliderFloat("brush size", &opts.brushRadius, 0.05f, 1.f);
    ImGui::SliderFloat("brush strength", &opts.brushStrength, 0.1f, 3.f);
    ImGui::SliderFloat("trim to", &opts.trimLength, 0.02f, 1.f);
    if (ImGui::Button("grow back")) resetRoots = true;
  }
  if (step >= Step::kLife &&
      ImGui::CollapsingHeader("life", ImGuiTreeNodeFlags_DefaultOpen)) {
    ImGui::SliderFloat("seconds to grow", &opts.growSeconds, 0.2f, 20.f);
    ImGui::SliderFloat("falls out per second", &opts.fallRate, 0.f, 1.f);
    ImGui::Checkbox("grows again", &opts.growAgain);
    if (ImGui::Button("start bare")) lifeStart = 1;
    ImGui::SameLine();
    if (ImGui::Button("full")) lifeStart = 2;
    ImGui::SameLine();
    if (ImGui::Button("all fall out")) fallAllUntil = time + 3.f;
  }
  if (step < Step::kStrands) {
    ImGui::SliderInt("shells", &opts.shellCount, 1, 128);
    ImGui::SliderFloat("density", &opts.shellDensity, 5.f, 80.f);
    ImGui::SliderFloat("thickness", &opts.shellThickness, 0.05f, 0.7f);
  } else {
    ImGui::SliderInt("strands", &style.strandCount, 1000, kMaxStrands);
    ImGui::SliderFloat("radius", &style.radius, 0.0003f, 0.03f, "%.4f");
  }
  if (usesMaterial() &&
      ImGui::CollapsingHeader("material", ImGuiTreeNodeFlags_DefaultOpen)) {
    StrandMaterial& m = opts.strandMaterial;
    if (m.own) {
      ImGui::TextUnformatted("color, metal and roughness of the model");
      ImGui::SliderFloat("differences", &opts.vary, 0.f, 1.f);
    }
    Plant& plant = opts.plant;
    if (plant.translucency > 0.f) {
      ImGui::SliderFloat("light through leaves", &plant.translucency, 0.01f,
                         1.f);
      ImGui::SliderFloat("patches", &plant.patches, 0.f, 1.f);
      ImGui::SliderFloat("flowers, ears", &plant.heads, 0.f, 1.f);
      ImGui::SliderFloat("their length", &plant.headLength, 0.05f, 0.6f);
      ImGui::SliderFloat("their size", &plant.headThickness, 1.f, 12.f);
      ImGui::ColorEdit3("their color", &plant.headColor.x);
      ImGui::Checkbox("many colors", &plant.manyColors);
    }
    ImGui::SliderFloat("metal", &m.metallic, 0.f, 1.f);
    ImGui::SliderFloat("clear", &m.transmission, 0.f, 1.f);
    ImGui::SliderFloat("refraction", &m.refraction, 1.01f, 2.5f);
    ImGui::SliderFloat("rough", &opts.roughness, 0.04f, 1.f);
    ImGui::SliderFloat("glow", &m.glow, 0.f, 20.f);
    ImGui::SliderFloat("oil film", &m.thinFilm, 0.f, 1.f);
    ImGui::SliderFloat("sky light", &opts.skyIntensity, 0.f, 3.f);
    ImGui::Checkbox("show the sky", &opts.showSky);
  }
  if (ImGui::CollapsingHeader("shape", ImGuiTreeNodeFlags_DefaultOpen)) {
    ImGui::SliderFloat("length", &style.length, 0.02f, 1.f);
    ImGui::SliderFloat("random length", &style.randomLength, 0.f, 1.f);
    ImGui::SliderFloat("lies flat", &style.lay, 0.f, 3.f);
    if (step >= Step::kStyle) {
      ImGui::SliderFloat("clumps", &style.clump, 0.f, 1.f);
      ImGui::SliderFloat("curl radius", &style.curlRadius, 0.f, 0.06f);
      ImGui::SliderFloat("curl turns", &style.curlTurns, 0.f, 6.f);
      ImGui::SliderFloat("flat curls", &style.flatCurls, 0.f, 1.f);
      ImGui::SliderFloat("zigzag", &style.zigzag, 0.f, 1.f);
      ImGui::SliderFloat("random curls", &style.randomCurls, 0.f, 1.f);
      ImGui::SliderFloat("locks", &style.locks, 0.f, 1.f);
      ImGui::SliderFloat("frizz", &style.frizz, 0.f, 0.4f);
      ImGui::SliderFloat("noise", &style.noise, 0.f, 2.f);
      ImGui::SliderFloat("noise size", &style.noiseSize, 0.05f, 1.f);
      ImGui::SliderFloat("patchy", &style.patchy, 0.f, 1.f);
      ImGui::SliderFloat("undercoat", &style.undercoat, 0.f, 0.9f);
      ImGui::SliderFloat("thin tips", &style.taper, 0.f, 1.f);
      ImGui::Checkbox("fade strands thinner than a pixel", &opts.fadeThin);
    }
  }
  if (step >= Step::kShadedShells && ImGui::CollapsingHeader("movement")) {
    ImGui::SliderFloat("gravity", &style.gravity, -10.f, 20.f);
    ImGui::SliderFloat("stiffness", &style.stiffness, 0.f, 0.9f);
    ImGui::SliderFloat("damping", &style.damping, 0.f, 0.5f);
    ImGui::SliderFloat("inertia", &style.inertia, 0.f, 1.f);
    ImGui::SliderFloat3("wind", &opts.wind.x, -20.f, 20.f, "%.0f");
    ImGui::SliderFloat("gusts", &opts.gusts, 0.f, 3.f);
  }
  if (step >= Step::kShadedShells && ImGui::CollapsingHeader("light")) {
    if (step >= Step::kHairLight) {
      ImGui::RadioButton("Kajiya-Kay", &opts.lightModel, 1);
      ImGui::SameLine();
      ImGui::RadioButton("Marschner", &opts.lightModel, 2);
      ImGui::SliderFloat("shadow", &opts.shadow, 0.f, 1.f);
    }
    ImGui::SliderFloat("roughness", &opts.roughness, 0.05f, 1.f);
    ImGui::SliderFloat("light angle", &opts.lightAngle, -180.f, 180.f, "%.0f");
    ImGui::SliderFloat("light", &opts.lightIntensity, 0.f, 5.f);
  }
  if (ImGui::CollapsingHeader("color")) {
    ImGui::ColorEdit3("root", &opts.rootColor.x);
    ImGui::ColorEdit3("tip", &opts.tipColor.x);
    if (hasTexture)
      ImGui::SliderFloat("texture", &opts.textureAmount, 0.f, 1.f);
    ImGui::SliderFloat("random", &opts.randomColor, 0.f, 1.f);
  }
}

}  // namespace vge

VULKAN_EXAMPLE_MAIN()
