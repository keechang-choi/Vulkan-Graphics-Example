#include "weather.hpp"

// std
#include <algorithm>
#include <cmath>
#include <utility>

namespace vge {
namespace {

float saturate(float x) { return std::clamp(x, 0.f, 1.f); }
float smooth(float from, float to, float x) {
  const float t = saturate((x - from) / (to - from));
  return t * t * (3.f - 2.f * t);
}
float mixed(float a, float b, float t) { return a + (b - a) * t; }
constexpr float kDegree = 0.01745329252f;

}  // namespace

std::array<float, Weather::kCount> Weather::values() const {
  return {humidityLow, humidityMid, humidityHigh, instability,
          pressure,    temperature, wind,         windFrom,
          shear,       haze,        crystals};
}

Weather Weather::from(const std::array<float, kCount>& v) {
  return {v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10]};
}

Weather mix(const Weather& a, const Weather& b, float t) {
  auto values = a.values();
  const auto other = b.values();
  for (size_t i = 0; i < values.size(); i++)
    values[i] = mixed(values[i], other[i], t);
  return Weather::from(values);
}

const std::vector<Preset>& presets() {
  //                 humidity           instab. hPa    C    wind from  shear
  //                 haze crystals
  static const std::vector<Preset> all{
      {"clear",
       {0.22f, 0.1f, 0.3f, 0.2f, 1028.f, 20.f, 3.f, 290.f, 0.5f, 0.8f, 0.4f}},
      {"fair",
       {0.64f, 0.2f, 0.4f, 0.56f, 1018.f, 21.f, 6.f, 270.f, 0.5f, 1.f, 0.4f}},
      {"wisps",
       {0.3f, 0.15f, 0.62f, 0.3f, 1016.f, 17.f, 6.f, 260.f, 0.9f, 0.8f, 0.5f}},
      {"mackerel",
       {0.25f, 0.5f, 0.42f, 0.72f, 1012.f, 16.f, 6.f, 240.f, 0.5f, 1.f, 0.4f}},
      {"halo",
       {0.25f, 0.15f, 0.9f, 0.05f, 1010.f, 12.f, 7.f, 230.f, 0.4f, 0.9f,
        0.85f}},
      {"mixed",
       {0.62f, 0.46f, 0.5f, 0.55f, 1011.f, 16.f, 8.f, 240.f, 0.6f, 1.2f, 0.5f}},
      {"overcast",
       {0.86f, 0.75f, 0.6f, 0.08f, 1006.f, 11.f, 6.f, 210.f, 0.3f, 1.8f, 0.3f}},
      {"rain",
       {0.95f, 0.95f, 0.8f, 0.12f, 994.f, 10.f, 10.f, 200.f, 0.4f, 2.2f, 0.3f}},
      {"breaking",
       {0.74f, 0.3f, 0.5f, 0.42f, 1008.f, 13.f, 10.f, 280.f, 0.5f, 0.9f, 0.4f}},
      {"storm",
       {0.75f, 0.45f, 0.5f, 1.f, 1000.f, 27.f, 9.f, 230.f, 0.7f, 1.6f, 0.4f}},
  };
  return all;
}

int presetOf(const std::string& name) {
  const auto& all = presets();
  for (size_t i = 0; i < all.size(); i++)
    if (name == all[i].name) return static_cast<int>(i);
  return -1;
}

Clouds cloudsOf(const Weather& w) {
  Clouds c{};
  // Low pressure: the air rises and cools down, clouds form. High pressure:
  // it sinks and gets warmer, they dissolve.
  const float lift = std::clamp((1013.f - w.pressure) / 25.f, -1.f, 1.f);
  const float low = saturate(w.humidityLow + 0.10f * lift);
  const float mid = saturate(w.humidityMid + 0.08f * lift);
  const float high = saturate(w.humidityHigh);

  // Rising air cools by 1 degree in 100 m, its dew point by 0.2: they meet
  // after 125 m for each degree between them.
  const float gap = 1.5f + 17.f * (1.f - low) * (1.f - low) + 3.f * (1.f - low);
  c.lowBase = std::clamp(0.125f * gap, 0.45f, 2.2f);

  c.heaps =
      smooth(0.35f, 0.95f, low) * smooth(0.12f, 0.5f, w.instability) * 1.25f;
  c.towers = smooth(0.72f, 1.f, w.instability) * smooth(0.5f, 0.75f, low);
  c.heapHeight = mixed(0.6f, 3.4f, w.instability * w.instability) *
                 mixed(0.75f, 1.2f, low);
  c.sheet = smooth(0.58f, 0.88f, low) *
            (1.f - 0.92f * smooth(0.3f, 0.75f, w.instability));
  const float deep = smooth(0.75f, 0.95f, mid) * smooth(0.8f, 0.95f, low);
  c.sheetThickness = mixed(0.45f + 0.5f * w.instability, 2.6f, deep);
  c.rain = saturate(deep * smooth(0.1f, 0.6f, lift) + c.towers);

  // Warm air is higher, and so is everything in it.
  const float warm = std::clamp((w.temperature - 15.f) / 20.f, -1.f, 1.f);
  // The shader puts parts of the layers up to 1.9 and 3 km higher.
  c.midBase = 2.8f + 0.4f * warm;
  c.mid = smooth(0.25f, 0.85f, mid);
  c.midHeaps = smooth(0.2f, 0.6f, w.instability);
  c.midThickness = mixed(1.5f, 0.75f, c.midHeaps);
  c.highBase = 7.f + 0.7f * warm;
  c.highThickness = 1.3f;
  c.veil =
      smooth(0.55f, 0.95f, high) * (1.f - smooth(0.2f, 0.55f, w.instability));
  c.fibers = smooth(0.15f, 0.8f, high) * (1.f - 0.6f * c.veil);
  c.ripples = smooth(0.3f, 0.6f, high) * smooth(0.55f, 0.8f, w.instability) *
              (1.f - c.towers);
  c.flatCrystals = w.crystals * w.crystals;

  // One layer leads, the others only go with it. A soft choice: when the
  // weather changes, another one takes over little by little.
  const float lows = std::max({c.heaps, c.sheet, 1.3f * c.towers});
  const float mids = 0.95f * c.mid;
  const float highs = 0.8f * std::max({c.fibers, c.veil, c.ripples});
  const float most = std::max({lows, mids, highs, 0.05f});
  c.mainLow = smooth(0.55f, 1.f, lows / most);
  c.mainMid = smooth(0.55f, 1.f, mids / most);
  c.mainHigh = smooth(0.55f, 1.f, highs / most);
  const float low2 = mixed(0.55f, 1.f, c.mainLow);
  c.heaps *= low2;
  c.sheet *= mixed(0.7f, 1.f, c.mainLow);
  c.mid *= mixed(0.5f, 1.f, c.mainMid);
  const float high2 = mixed(0.55f, 1.f, c.mainHigh);
  c.fibers *= high2;
  c.veil *= high2;
  c.ripples *= high2;

  const float tropopause = 10.8f + 1.2f * warm;
  c.lowTop = c.lowBase + std::max(c.heapHeight * 1.3f + 1.1f,
                                  1.9f * c.sheetThickness + 0.5f);
  c.lowTop = mixed(c.lowTop, tropopause, smooth(0.f, 0.25f, c.towers));
  return c;
}

std::vector<std::string> generaOf(const Clouds& c) {
  // Names of a layer with how much it stands out
  std::vector<std::pair<float, std::string>> found;
  std::vector<std::string> names;
  const auto finish = [&](float amount) {
    for (std::string& name : names) found.emplace_back(amount, std::move(name));
    names.clear();
  };
  if (c.sheet > 0.12f) {
    if (c.sheetThickness > 1.4f)
      names.push_back("Nimbostratus");
    else
      names.push_back(c.heaps > 0.12f ? "Stratocumulus" : "Stratus");
  }
  if (c.heaps > 0.1f) {
    names.push_back(c.heapHeight < 0.95f  ? "Cumulus humilis"
                    : c.heapHeight < 1.7f ? "Cumulus mediocris"
                                          : "Cumulus congestus");
  }
  if (c.towers > 0.12f) names.push_back("Cumulonimbus");
  finish(c.mainLow);
  if (c.mid > 0.1f) {
    if (c.midHeaps > 0.25f) names.push_back("Altocumulus");
    if (c.midHeaps < 0.75f) names.push_back("Altostratus");
  }
  finish(c.mainMid);
  if (c.ripples > 0.15f) names.push_back("Cirrocumulus");
  if (c.veil > 0.12f) names.push_back("Cirrostratus");
  if (c.fibers > 0.08f) names.push_back("Cirrus");
  finish(c.mainHigh);
  std::stable_sort(
      found.begin(), found.end(),
      [](const auto& a, const auto& b) { return a.first > b.first; });
  for (auto& [amount, name] : found) names.push_back(std::move(name));
  return names;
}

SunPosition sunAt(float hour, float latitude, float dayOfYear) {
  const float tilt =
      -23.44f * kDegree *
      std::cos(2.f * 180.f * kDegree * (dayOfYear + 10.f) / 365.f);
  const float turn = (hour - 12.f) * 15.f * kDegree, at = latitude * kDegree;
  SunPosition sun;
  sun.up = std::sin(at) * std::sin(tilt) +
           std::cos(at) * std::cos(tilt) * std::cos(turn);
  sun.north = std::cos(at) * std::sin(tilt) -
              std::sin(at) * std::cos(tilt) * std::cos(turn);
  sun.west = std::cos(tilt) * std::sin(turn);
  sun.elevation = std::asin(std::clamp(sun.up, -1.f, 1.f));
  return sun;
}

float refractionAt(float elevation, float pressure, float temperature) {
  // Below this nobody sees the sun, and the formula is not made for it.
  const float up = std::max(elevation / kDegree, -1.5f);
  const float minutes = 1.02f / std::tan((up + 10.3f / (up + 5.11f)) * kDegree);
  return minutes / 60.f * kDegree * pressure / 1010.f * 283.f /
         (273.f + temperature);
}

}  // namespace vge
