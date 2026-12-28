#pragma once

// The state of the sky. A few quantities of the air decide which clouds there
// are. These are rules of thumb and not a simulation.

// std
#include <array>
#include <string>
#include <vector>

namespace vge {

struct Weather {
  float humidityLow = 0.55f;   // 0 to 1, 0 to 2 km
  float humidityMid = 0.3f;    // 2 to 6 km
  float humidityHigh = 0.35f;  // 6 to 12 km
  float instability = 0.4f;    // 0: layers stay apart, 1: warm air shoots up
  float pressure = 1016.f;     // hPa
  float temperature = 18.f;    // degrees Celsius on the ground
  float wind = 7.f;            // m/s near the ground
  float windFrom = 250.f;      // degrees, 270: from the west
  float shear = 0.5f;          // how much the wind grows with the height
  float haze = 1.f;            // 1: clear air
  float crystals = 0.5f;       // how regular they are: halos

  static constexpr int kCount = 11;
  std::array<float, kCount> values() const;
  static Weather from(const std::array<float, kCount>& values);
};
Weather mix(const Weather& a, const Weather& b, float t);

struct Preset {
  const char* name;
  Weather weather;
};
// In the order in which the weather passes through them on its own
const std::vector<Preset>& presets();
int presetOf(const std::string& name);  // -1: there is none

// What the shaders need to draw it. Lengths in km, parts from 0 to 1
struct Clouds {
  float lowBase, lowTop;
  float heaps, heapHeight;
  float sheet, sheetThickness;
  float towers, rain;
  float midBase, midThickness, mid, midHeaps;
  float highBase, highThickness, fibers, veil, ripples;
  float flatCrystals;
  // Varieties and rare guests
  float lenses, streets, waves, asperitas, mamma, virga, nets;
  float calm;  // nights without wind: fog in the valleys
  // How much the low, middle and high clouds stand out, 0 to 1
  float mainLow, mainMid, mainHigh;
};
Clouds cloudsOf(const Weather& weather);

struct SunPosition {
  float north, up, west;  // direction
  float elevation;        // radians, without refraction
};
SunPosition sunAt(float hour, float latitude, float dayOfYear);
// In radians, for a real elevation (Saemundsson 1986)
float refractionAt(float elevation, float pressure, float temperature);

}  // namespace vge
