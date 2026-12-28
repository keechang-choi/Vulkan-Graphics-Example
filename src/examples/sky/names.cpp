#include "names.hpp"

#include "sky.hpp"

// std
#include <algorithm>
#include <cmath>
#include <utility>

namespace vge {
namespace {

const Name kCumulus{"Cumulus", "쌘구름 (적운)"};
const Name kStratocumulus{"Stratocumulus", "층쌘구름 (층적운)"};
const Name kStratus{"Stratus", "층구름 (층운)"};
const Name kNimbostratus{"Nimbostratus", "비층구름 (난층운)"};
const Name kCumulonimbus{"Cumulonimbus", "쌘비구름 (적란운)"};
const Name kAltocumulus{"Altocumulus", "높쌘구름 (고적운)"};
const Name kAltostratus{"Altostratus", "높층구름 (고층운)"};
const Name kCirrus{"Cirrus", "새털구름 (권운)"};
const Name kCirrocumulus{"Cirrocumulus", "털쌘구름 (권적운)"};
const Name kCirrostratus{"Cirrostratus", "털층구름 (권층운)"};

Name with(const Name& genus, const Name& more) {
  return {genus.english + " " + more.english,
          genus.korean + ", " + more.korean};
}
Name heapOf(float height) {
  return with(kCumulus, height < 0.95f  ? Name{"humilis", "넓적구름"}
                        : height < 1.7f ? Name{"mediocris", "중간구름"}
                                        : Name{"congestus", "봉우리구름"});
}
Name sheetOf(const Clouds& c) {
  return c.sheetThickness > 1.4f ? kNimbostratus
         : c.heaps > 0.12f       ? kStratocumulus
                                 : kStratus;
}

using Found = std::vector<std::pair<float, Name>>;
std::vector<Name> sorted(Found& found) {
  std::stable_sort(
      found.begin(), found.end(),
      [](const auto& a, const auto& b) { return a.first > b.first; });
  std::vector<Name> names;
  for (auto& [amount, name] : found) names.push_back(std::move(name));
  return names;
}

float angleBetween(const glm::vec3& a, const glm::vec3& b) {
  return glm::degrees(std::acos(std::clamp(glm::dot(a, b), -1.f, 1.f)));
}

}  // namespace

std::vector<Name> generaOf(const Clouds& c) {
  Found found;
  const auto add = [&](float amount, const Name& name) {
    found.emplace_back(amount, name);
  };
  if (c.sheet > 0.12f) add(c.mainLow, sheetOf(c));
  if (c.heaps > 0.1f)
    add(c.mainLow, c.streets > 0.45f ? with(kCumulus, {"radiatus", "방사구름"})
                                     : heapOf(c.heapHeight));
  if (c.towers > 0.12f) add(c.mainLow, kCumulonimbus);
  if (c.lenses > 0.15f)
    add(c.mainMid, with(kAltocumulus, {"lenticularis", "렌즈구름"}));
  if (c.mid > 0.1f) {
    if (c.midHeaps > 0.25f)
      add(c.mainMid, c.waves > 0.55f
                         ? with(kAltocumulus, {"undulatus", "파도구름"})
                         : kAltocumulus);
    if (c.midHeaps < 0.75f) add(c.mainMid, kAltostratus);
  }
  if (c.ripples > 0.15f) add(c.mainHigh, kCirrocumulus);
  if (c.veil > 0.12f) add(c.mainHigh, kCirrostratus);
  if (c.fibers > 0.08f) add(c.mainHigh, kCirrus);
  return sorted(found);
}

std::vector<Name> identify(const glm::vec3& d, const FrameUbo& f,
                           const Clouds& c, const Answer& a) {
  Found found;
  const auto add = [&](float amount, const Name& name) {
    found.emplace_back(amount, name);
  };
  const glm::vec3 sun{f.sun}, moon{f.moon}, light{f.light};
  const float up = glm::degrees(std::asin(std::clamp(d.y, -1.f, 1.f)));
  const float sunUp = glm::degrees(f.sun.w);
  if (up < 0.5f) {
    if (f.rare.w > 0.25f && up > -4.f) add(2.f, {"Valley fog", "골안개"});
    add(1.f, {"Hills", "언덕"});
    return sorted(found);
  }
  const float rest = a.high.w;
  const bool day = f.light.w > 0.3f;

  // Sun, moon, and what crystals and droplets make of their light
  const float away = angleBetween(d, light);
  const float lightUp = glm::degrees(std::asin(light.y));
  const float side = std::abs(glm::degrees(std::atan2(
      d.x * light.z - d.z * light.x, d.x * light.x + d.z * light.z)));
  if (rest > 0.05f && sunUp > -1.f && angleBetween(d, sun) < 1.5f)
    add(9.f, {"Sun", "해"});
  if (rest > 0.05f && f.moon.w > 0.f && angleBetween(d, moon) < 2.2f)
    add(9.f, {"Moon", "달"});
  // As in clouds.frag: some crystals are in the gaps, too.
  const float damp = std::min(2.f * f.high.z + 2.f * f.high.w, 1.f);
  const float ice = a.high.x + a.high.y + 0.08f * damp * rest;
  const float regular = ice * f.highShape.z, flat = ice * f.highShape.y;
  const float level = std::abs(up - lightUp);
  // Smallest angle to the side of the sundogs (Bravais)
  const float y = light.y, across = std::sqrt(std::max(1.f - y * y, 1e-4f));
  const float bent = 0.5f * std::sqrt(1.311f * 1.311f - y * y) / across;
  const float dog =
      bent < 1.f ? glm::degrees(2.f * std::asin(bent)) - 60.f : 1e3f;
  if (lightUp > -1.f && day) {
    if (flat > 0.008f && level < 2.5f && side > dog - 1.5f && side < dog + 5.f)
      add(8.f, {"Sun dog (parhelion)", "무리해 (환일)"});
    else if (flat > 0.05f && level < 1.2f && side > 30.f)
      add(5.f, {"Parhelic circle", "무리해테 (환일환)"});
    if (flat > 0.02f && lightUp < 8.f && side < 1.6f && away > 1.5f &&
        away < 14.f)
      add(6.f, {"Sun pillar", "해기둥"});
    if (flat > 0.02f && side < 14.f && std::abs(away - 22.8f) < 2.2f)
      add(7.f, up > lightUp ? Name{"Upper tangent arc", "상단접호"}
                            : Name{"Lower tangent arc", "하단접호"});
    const float zenithal = 1.311f * 1.311f - across * across;
    if (flat > 0.01f && zenithal < 1.f && side < 60.f &&
        std::abs(up - glm::degrees(std::asin(std::sqrt(zenithal)))) < 2.5f)
      add(8.f, {"Circumzenithal arc", "천정호"});
    const float horizontal = 1.311f * 1.311f - y * y;
    if (flat > 0.01f && horizontal < 1.f && side < 60.f &&
        std::abs(up - glm::degrees(std::acos(std::sqrt(horizontal)))) < 2.5f)
      add(8.f, {"Circumhorizontal arc", "수평호"});
    const float rain = a.low.w;
    if (rain > 0.02f && away > 136.8f && away < 140.5f)
      add(8.f, {"Rainbow", "무지개"});
    if (rain > 0.02f && away > 126.f && away < 130.5f)
      add(8.f, {"Secondary rainbow", "2차 무지개"});
  }
  if (regular > 0.012f && std::abs(away - 22.6f) < 1.7f)
    add(6.5f, day ? Name{"22-degree halo", "22도 무리 (햇무리)"}
                  : Name{"22-degree halo", "22도 무리 (달무리)"});
  if (regular > 0.02f && std::abs(away - 46.5f) < 1.8f && day)
    add(6.f, {"46-degree halo", "46도 무리"});
  const float drops = a.middle.x + a.middle.y + a.middle.z;
  if (drops > 0.05f && rest > 0.15f && away > 1.5f && away < 6.f)
    add(6.f, {"Corona", "광환"});
  else if (drops > 0.05f && rest > 0.2f && day && away > 3.f && away < 28.f)
    add(4.f, {"Cloud iridescence", "꽃구름 (채운)"});

  // The airplane, as in compose.frag
  if (f.trail.y > 0.1f && rest > 0.1f) {
    const float far = (f.trail.x - 0.3f) / d.y;
    const glm::vec2 o = glm::vec2(d.x, d.z) * far - glm::vec2(f.plane);
    const glm::vec2 way{f.plane.z, f.plane.w};
    const float ahead = glm::dot(o, way);
    const float off = std::abs(o.x * way.y - o.y * way.x);
    const float width = 0.02f * far;  // about one degree
    if (std::abs(ahead) < 0.15f + width && off < 0.1f + width)
      add(10.f, {"Airplane", "비행기"});
    else if (ahead < 0.f && -ahead < 2.f * f.trail.z &&
             off < width + 0.1f * std::pow(-ahead, 0.62f))
      add(7.5f, {"Contrail", "비행운"});
  }

  // Clouds, by how much of the view they take
  const float some = 0.06f;
  const auto cloud = [&](float amount, const Name& name) {
    if (amount > some) add(1.f + amount, name);
  };
  if (a.low.z > some)
    cloud(a.low.z, a.more.y > 7.f
                       ? with(kCumulonimbus, {"capillatus", "복슬구름"})
                       : kCumulonimbus);
  if (a.low.z > some && f.flash.z > 0.05f) add(9.5f, {"Lightning", "번개"});
  Name heap = heapOf(a.more.z);
  if (c.streets > 0.45f) {
    heap.english += " radiatus";
    heap.korean += ", 방사구름";
  }
  cloud(a.low.x, heap);
  Name sheet = sheetOf(c);
  if (c.asperitas > 0.4f) sheet = with(sheet, {"asperitas", "거친물결구름"});
  cloud(a.low.y, sheet);
  cloud(a.low.w, {"Rain", "비"});
  if (a.middle.z > 0.03f)
    add(3.f, with(kAltocumulus, {"lenticularis", "렌즈구름"}));
  Name middle = kAltocumulus;
  if (c.nets > 0.6f)
    middle = with(middle, {"lacunosus", "벌집구름"});
  else if (c.waves > 0.55f)
    middle = with(middle, {"undulatus", "파도구름"});
  cloud(a.middle.x, middle);
  cloud(a.middle.y, c.mamma > 0.35f ? with(kAltostratus, {"mamma", "유방구름"})
                                    : kAltostratus);
  if (a.middle.w > 0.03f) add(2.5f, {"Virga", "꼬리구름"});
  if (f.hole.w > 0.3f) {
    const float far = (f.mid.x + 1.5f - 0.3f) / d.y;
    const glm::vec2 o = glm::vec2(d.x, d.z) * far +
                        glm::vec2(f.midMoved.x, f.midMoved.y) -
                        glm::vec2(f.hole);
    if (glm::length(o) < 1.1f * f.hole.z)
      add(5.f, with(kAltocumulus, {"cavum", "구멍구름"}));
  }
  cloud(a.high.x, with(kCirrus, {"fibratus", "명주실구름"}));
  cloud(a.high.y, kCirrostratus);
  cloud(a.high.z, kCirrocumulus);

  if (found.empty()) {
    if (sunUp < -12.f) {
      add(1.f, {"Starry sky", "별이 뜬 하늘"});
    } else if (sunUp < 5.f && up < 25.f) {
      const float turn = std::abs(glm::degrees(
          std::atan2(d.x * sun.z - d.z * sun.x, d.x * sun.x + d.z * sun.z)));
      if (turn > 110.f && sunUp < 1.f && up > 3.f && up < 18.f)
        add(1.f, {"Belt of Venus", "비너스의 띠"});
      else
        add(1.f, f.sun.z > 0.f ? Name{"Evening glow", "저녁노을"}
                               : Name{"Morning glow", "아침노을"});
    } else if (sunUp < -4.f) {
      add(1.f, {"Twilight sky", "어스름 하늘"});
    } else {
      add(1.f, {"Blue sky", "파란 하늘"});
    }
  }
  std::vector<Name> names = sorted(found);
  if (names.size() > 5) names.resize(5);
  return names;
}

}  // namespace vge
