#include "optics.hpp"

// std
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <random>

namespace vge::optics {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr std::array<double, 3> kWavelengths{0.680, 0.550, 0.440};  // um
constexpr std::array<double, 3> kWater{1.3305, 1.3334, 1.3384};
constexpr std::array<double, 3> kIce{1.3070, 1.3110, 1.3168};

int entryOf(double angle) {
  const double x = std::sqrt(std::clamp(angle / kPi, 0.0, 1.0));
  return static_cast<int>(std::lround(x * (kAngles - 1)));
}

// The part of the sphere between the middles of the neighbors
double solidAngle(int entry) {
  const auto edge = [](double i) {
    const double x = std::clamp(i / (kAngles - 1), 0.0, 1.0);
    return std::cos(kPi * x * x);
  };
  return 2.0 * kPi * (edge(entry - 0.5) - edge(entry + 0.5));
}

void normalize(Table& table) {
  const glm::vec3 sum = integral(table);
  for (glm::vec4& entry : table) entry /= glm::vec4(sum, 1.f);
}

// Average over the disc of the sun and over noise
Table smooth(const Table& table, double radius) {
  Table result(table.size());
  for (int i = 0; i < kAngles; i++) {
    const double angle = angleOf(i);
    const int from = entryOf(angle - radius), to = entryOf(angle + radius);
    glm::dvec4 sum{0.0};
    double weights = 0.0;
    for (int k = from; k <= to; k++) {
      const double d = (angleOf(k) - angle) / radius;
      const double w = std::max(1.0 - d * d, 1e-3) * solidAngle(k);
      sum += w * glm::dvec4(table[k]);
      weights += w;
    }
    result[i] = glm::vec4(sum / weights);
  }
  return result;
}

// Light that goes on after a surface between two materials, for both
// polarizations. eta: index behind divided by the one in front
struct Fresnel {
  double s, p;  // reflected
};
Fresnel reflected(double cosine, double eta) {
  const double k = 1.0 - (1.0 - cosine * cosine) / (eta * eta);
  if (k <= 0.0) return {1.0, 1.0};
  const double t = std::sqrt(k);
  const double s = (cosine - eta * t) / (cosine + eta * t);
  const double p = (eta * cosine - t) / (eta * cosine + t);
  return {s * s, p * p};
}

}  // namespace

float angleOf(int entry) {
  const float x = static_cast<float>(entry) / (kAngles - 1);
  return static_cast<float>(kPi) * x * x;
}

glm::vec3 integral(const Table& table) {
  glm::dvec3 sum{0.0};
  for (int i = 0; i < kAngles; i++) sum += glm::dvec3(table[i]) * solidAngle(i);
  return glm::vec3(sum);
}

glm::vec3 asymmetry(const Table& table) {
  glm::dvec3 sum{0.0};
  for (int i = 0; i < kAngles; i++)
    sum += glm::dvec3(table[i]) * solidAngle(i) *
           std::cos(static_cast<double>(angleOf(i)));
  return glm::vec3(sum);
}

// Bohren and Huffman 1983, chapter 4, for a real index of refraction
Table droplets(float micrometers) {
  constexpr int kSizes = 14, kColors = 3;
  // Droplets of a cloud differ in size, which washes out most rings.
  constexpr double kSpread = 0.13;
  std::vector<glm::dvec3> sums(kAngles, glm::dvec3{0.0});
  std::vector<double> cosines(kAngles);
  for (int i = 0; i < kAngles; i++)
    cosines[i] = std::cos(static_cast<double>(angleOf(i)));

  for (int channel = 0; channel < 3; channel++) {
    for (int part = 0; part < kSizes * kColors; part++) {
      const double z = -2.0 + 4.0 * (part / kColors + 0.5) / kSizes;
      const double radius = 0.5 * micrometers * std::exp(kSpread * z);
      const double wavelength =
          kWavelengths[channel] + 0.025 * (part % kColors - 1);
      const double weight = std::exp(-0.5 * z * z);
      const double m = kWater[channel];
      const double x = 2.0 * kPi * radius / wavelength;
      const int terms = static_cast<int>(x + 4.0 * std::cbrt(x) + 2.0);

      // Logarithmic derivative, downwards because that is stable
      const double mx = m * x;
      const int start = std::max(terms, static_cast<int>(mx)) + 16;
      std::vector<double> derivative(start + 1, 0.0);
      for (int n = start; n > 0; n--)
        derivative[n - 1] = n / mx - 1.0 / (derivative[n] + n / mx);

      std::vector<std::complex<double>> a(terms + 1), b(terms + 1);
      double psi0 = std::cos(x), psi1 = std::sin(x);
      double chi0 = -std::sin(x), chi1 = std::cos(x);
      std::complex<double> xi1{psi1, -chi1};
      for (int n = 1; n <= terms; n++) {
        const double psi = (2.0 * n - 1.0) * psi1 / x - psi0;
        const double chi = (2.0 * n - 1.0) * chi1 / x - chi0;
        const std::complex<double> xi{psi, -chi};
        const double da = derivative[n] / m + n / x;
        const double db = derivative[n] * m + n / x;
        a[n] = (da * psi - psi1) / (da * xi - xi1);
        b[n] = (db * psi - psi1) / (db * xi - xi1);
        psi0 = psi1;
        psi1 = psi;
        chi0 = chi1;
        chi1 = chi;
        xi1 = {psi1, -chi1};
      }
      for (int i = 0; i < kAngles; i++) {
        double before = 0.0, pi = 1.0;
        std::complex<double> s1{0.0}, s2{0.0};
        for (int n = 1; n <= terms; n++) {
          const double tau = n * cosines[i] * pi - (n + 1.0) * before;
          const double f = (2.0 * n + 1.0) / (n * (n + 1.0));
          s1 += f * (a[n] * pi + b[n] * tau);
          s2 += f * (a[n] * tau + b[n] * pi);
          const double next =
              ((2.0 * n + 1.0) * cosines[i] * pi - (n + 1.0) * before) / n;
          before = pi;
          pi = next;
        }
        sums[i][channel] += weight * (std::norm(s1) + std::norm(s2));
      }
    }
  }
  Table table(kAngles);
  for (int i = 0; i < kAngles; i++) table[i] = glm::vec4(sums[i], 0.f);
  table = smooth(table, 0.0047);
  normalize(table);
  return table;
}

Table crystals() {
  // Prism around z: six sides at the distance 1 (apothem), and two ends
  struct Plane {
    glm::dvec3 normal;
    double distance;
  };
  std::mt19937 random(7);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  std::vector<glm::dvec3> bins(kAngles, glm::dvec3{0.0});
  constexpr int kRays = 500000;
  for (int ray = 0; ray < kRays; ray++) {
    // Short plates to long columns
    const double half = std::exp(-0.9 + 2.0 * uniform(random));
    std::array<Plane, 8> planes;
    for (int i = 0; i < 6; i++)
      planes[i] = {{std::cos(i * kPi / 3.0), std::sin(i * kPi / 3.0), 0.0},
                   1.0};
    planes[6] = {{0.0, 0.0, 1.0}, half};
    planes[7] = {{0.0, 0.0, -1.0}, half};
    // Turning the light instead of the crystal is the same.
    const double up = 2.0 * uniform(random) - 1.0;
    const double turn = 2.0 * kPi * uniform(random);
    const double flat = std::sqrt(1.0 - up * up);
    const glm::dvec3 into{flat * std::cos(turn), flat * std::sin(turn), up};
    const glm::dvec3 u = glm::normalize(
        glm::cross(into, std::abs(into.z) < 0.9 ? glm::dvec3{0, 0, 1}
                                                : glm::dvec3{1, 0, 0}));
    const glm::dvec3 v = glm::cross(into, u);
    const double size = std::sqrt(half * half + 1.34);
    const glm::dvec3 origin =
        size * ((2.0 * uniform(random) - 1.0) * u +
                (2.0 * uniform(random) - 1.0) * v - 2.0 * into);
    double enter = -1e9, leave = 1e9;
    int face = -1;
    for (int i = 0; i < 8; i++) {
      const double along = glm::dot(planes[i].normal, into);
      const double gap =
          planes[i].distance - glm::dot(planes[i].normal, origin);
      if (std::abs(along) < 1e-12) {
        if (gap < 0.0) leave = -1e9;
        continue;
      }
      const double t = gap / along;
      if (along < 0.0) {
        if (t > enter) {
          enter = t;
          face = i;
        }
      } else {
        leave = std::min(leave, t);
      }
    }
    if (face < 0 || enter >= leave) continue;  // missed

    // The same random numbers for all colors, so that noise has no color
    std::array<double, 10> choices;
    for (double& c : choices) c = uniform(random);
    for (int channel = 0; channel < 3; channel++) {
      const double index = kIce[channel];
      glm::dvec3 at = origin + enter * into, d = into;
      const glm::dvec3& n = planes[face].normal;
      const double cosine = -glm::dot(n, d);
      const Fresnel outside = reflected(cosine, index);
      bool inside = choices[0] > 0.5 * (outside.s + outside.p);
      if (inside) {
        const double t =
            std::sqrt(1.0 - (1.0 - cosine * cosine) / (index * index));
        d = glm::normalize(d / index + (cosine / index - t) * n);
      } else {
        d = d + 2.0 * cosine * n;
      }
      bool done = !inside;
      for (int bounce = 1; inside && bounce < 10; bounce++) {
        double nearest = 1e9;
        int next = -1;
        for (int i = 0; i < 8; i++) {
          const double along = glm::dot(planes[i].normal, d);
          if (along <= 1e-12) continue;
          const double t =
              (planes[i].distance - glm::dot(planes[i].normal, at)) / along;
          if (t < nearest) {
            nearest = t;
            next = i;
          }
        }
        if (next < 0) break;
        at += std::max(nearest, 0.0) * d;
        const glm::dvec3& m = planes[next].normal;
        const double c = glm::dot(m, d);
        const Fresnel f = reflected(c, 1.0 / index);
        if (choices[bounce] < 0.5 * (f.s + f.p)) {
          d -= 2.0 * c * m;
          continue;
        }
        const double t =
            std::sqrt(std::max(1.0 - (1.0 - c * c) * index * index, 0.0));
        d = glm::normalize(d * index + (t - c * index) * m);
        done = true;
        break;
      }
      if (!done) continue;
      const double angle = std::acos(std::clamp(glm::dot(d, into), -1.0, 1.0));
      // Between parallel faces light only shifts, as if nothing was there.
      if (angle > 0.002) bins[entryOf(angle)][channel] += 1.0;
    }
  }
  Table table(kAngles);
  for (int i = 0; i < kAngles; i++)
    table[i] = glm::vec4(bins[i] / solidAngle(i), 0.f);
  table = smooth(table, 0.0095);
  normalize(table);
  // Diffraction and rough crystals: light close to the old direction
  for (int i = 0; i < kAngles; i++) {
    const double g = 0.96, c = std::cos(static_cast<double>(angleOf(i)));
    const double forward =
        (1.0 - g * g) / (4.0 * kPi * std::pow(1.0 + g * g - 2.0 * g * c, 1.5));
    table[i] = 0.65f * table[i] + glm::vec4(static_cast<float>(0.35 * forward));
  }
  return table;
}

Table rain() {
  std::vector<glm::dvec3> bins(kAngles, glm::dvec3{0.0});
  constexpr int kRays = 200000;
  for (int channel = 0; channel < 3; channel++) {
    const double index = kWater[channel];
    for (int i = 0; i < kRays; i++) {
      const double b = std::sqrt((i + 0.5) / kRays);  // even over the disc
      const double in = std::asin(b), out = std::asin(b / index);
      const Fresnel f = reflected(std::cos(in), index);
      for (int bounces = 0; bounces <= 3; bounces++) {
        // 0: from the outside, 1: straight through, 2 and 3: the rainbows
        double turned = kPi - 2.0 * in;
        double s = f.s, p = f.p;
        if (bounces > 0) {
          const int k = bounces - 1;
          turned = 2.0 * (in - out) + k * (kPi - 2.0 * out);
          s = (1.0 - f.s) * (1.0 - f.s) * std::pow(f.s, k);
          p = (1.0 - f.p) * (1.0 - f.p) * std::pow(f.p, k);
        }
        turned = std::acos(std::clamp(std::cos(turned), -1.0, 1.0));
        bins[entryOf(turned)][channel] += 0.5 * (s + p);
      }
    }
  }
  Table table(kAngles);
  for (int i = 0; i < kAngles; i++)
    table[i] = glm::vec4(bins[i] / solidAngle(i), 0.f);
  table = smooth(table, 0.006);
  normalize(table);
  return table;
}

}  // namespace vge::optics
