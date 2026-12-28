// Shape of all clouds and light in them
layout(std430, set = 0, binding = 1) readonly buffer Phases { vec4 phases[]; };
layout(set = 1, binding = 0) uniform sampler2D transmittance;
layout(set = 1, binding = 1) uniform sampler2D many;
layout(set = 1, binding = 2) uniform sampler2D ambientLight;
layout(set = 1, binding = 3) uniform sampler2D lowMap;
layout(set = 1, binding = 4) uniform sampler2D highMap;
layout(set = 1, binding = 5) uniform sampler3D shapeNoise;
layout(set = 1, binding = 6) uniform sampler3D detailNoise;
#define TRANSMITTANCE transmittance
#define MANY many
#include "air.glsl"
#include "weather_map.glsl"

const int kAngles = 2048;  // as in optics.hpp
const int kDroplets = 0, kIce = 1, kRain = 2;
vec3 phaseOf(int table, float cosine) {
  float x = sqrt(acos(clamp(cosine, -1.0, 1.0)) / PI) * float(kAngles - 1);
  int i = min(int(x), kAngles - 2);
  return mix(phases[table * kAngles + i].rgb, phases[table * kAngles + i + 1].rgb, x - float(i));
}
float henyeyGreenstein(float c, float g) {
  return (1.0 - g * g) / (4.0 * PI * pow(max(1.0 + g * g - 2.0 * g * c, 1e-4), 1.5));
}
float remap(float x, float a, float b) { return saturate((x - a) / (b - a)); }

// Extinction per km
const float kLowDense = 38.0, kSheetDense = 36.0, kMidDense = 9.0;

vec4 lowAt(vec2 p) { return textureLod(lowMap, mapPlace(p), 0.0); }
// Bent by noise more and more with the height, or towers would have flat walls
vec4 lowAround(vec3 p, float h) {
  vec3 q = vec3(p.x + frame.lowMoved.x, h - frame.shear.w * 0.00025, p.z + frame.lowMoved.y);
  vec2 n = textureLod(shapeNoise, q / 11.0, 0.0).ga - vec2(0.45, 0.5);
  float up = h - frame.low.x;
  return lowAt(p.xz + n * (0.5 + 5.0 * smoothstep(0.2, 6.0, up)));
}
vec4 highAt(vec2 p) { return textureLod(highMap, mapPlace(p), 0.0); }

// detail: 0 for light rays. inside: 0 at the surface to 1 deep in the cloud
// Where the air at p was before the mouse has pushed it
vec3 calm(vec3 p, float layer) {
  if (frame.gustCount.x < 0.5) return p;
  float strength;
  p.xz -= pushed(p.xz, layer, strength);
  return p;
}

float lowDensity(vec3 p, float h, vec4 map, float detail, out float inside) {
  inside = 0.0;
  float base = frame.low.x;
  float above = h - base;  // of the sheet
  float up = above - map.w;
  if (above < 0.0) return 0.0;
  p = calm(p, frame.low.x + 0.6);
  vec3 q = vec3(p.x + frame.lowMoved.x, h, p.z + frame.lowMoved.y);

  // Heaps: flat below, round on top; towers spread below the tropopause.
  float part = up / map.y;
  float tower = smoothstep(4.0, 7.0, map.y);
  float narrow = mix(0.85, 0.35, tower) * part * part;
  float anvil = tower * smoothstep(0.62, 0.86, part) * 0.75;
  part = max(part, 0.0);
  float d = map.x - narrow * (1.0 - anvil) + anvil * smoothstep(0.05, 0.4, map.x) * 0.5;
  d *= smoothstep(0.0, 0.06, part) * (1.0 - smoothstep(mix(0.8, 0.93, tower), 1.0, part));
  // No loose pieces where a tower is too thin to stand
  d *= mix(1.0, smoothstep(0.1, 0.5, map.x), smoothstep(2.0, 4.5, map.y) * smoothstep(0.2, 0.6, part));
  d = map.x > 0.01 ? d : 0.0;

  // Sheet. Its base and its thickness change from place to place.
  float s = 0.0;
  if (map.z > 0.01) {
    vec4 wide = textureLod(shapeNoise, vec3(q.x, 0.0, q.z) / vec3(15.0, 1.0, 11.0) + 0.17, 0.0);
    float thick = frame.lowShape.y * mix(0.45, 1.25, wide.g);
    float level = (above - 0.22 * smoothstep(0.2, 0.8, wide.b) * (1.0 - frame.lowShape.w) - 0.35 * frame.lowShape.y * saturate(wide.a * 1.6 - 0.5)) / thick;
    s = map.z * smoothstep(0.0, 0.35, level) * (1.0 - smoothstep(0.5, 1.0, level));
  }
  if (d <= 0.0 && s <= 0.0) return 0.0;

  // Slowly changes in place: the noise goes up through the cloud.
  vec3 at = (q - vec3(0.0, frame.shear.w * 0.00035, 0.0)) / 5.2;
  vec4 n = textureLod(shapeNoise, at, 0.0);
  float lumps = n.r * 0.55 + n.b * 0.45;
  if (tower > 0.0) {
    float large = textureLod(shapeNoise, at * 0.37 + 0.3, 0.0).g;
    lumps = mix(lumps, large * 0.62 + lumps * 0.45, tower);
  }
  float cut = 0.5 - (lumps - 0.5) * 2.3;
  if (detail > 0.0) {
    vec2 fine = textureLod(detailNoise, q / 0.83, 0.0).rg;
    // Wisps at the base and where a cloud dissolves, billows above
    float growing = smoothstep(0.25, 0.7, map.x);
    float billow = smoothstep(0.02, 0.2, part) * growing;
    float edge = mix(fine.g, 1.0 - fine.r, billow);
    vec2 finer = textureLod(detailNoise, q.zxy / 0.21, 0.0).rg;
    edge = mix(edge, mix(finer.g, 1.0 - finer.r, billow), 0.36);
    cut += (edge - 0.5) * mix(0.62, 0.36, tower) * detail;
  }
  cut = clamp(cut, 0.0, 0.97);
  float heap = d > 0.0 ? saturate((d - cut * 0.92) / (1.0 - cut * 0.92)) : 0.0;
  // Stratocumulus: rolls and heaps with gaps when the air is not quite stable
  float rolls = smoothstep(0.05, 0.4, frame.low.z);
  float whole = saturate((s - cut * 0.4) / (1.0 - cut * 0.4));
  float sheet = s > 0.0 ? mix(whole, saturate((s * 0.72 - cut) * 2.6), rolls) : 0.0;
  inside = max(heap * heap, sheet);
  // Light gets through the rim: a thin veil around the cloud, then density
  // that rises slowly to the inside. Longer where the cloud dissolves.
  float crisp = smoothstep(0.35, 0.85, map.x);
  float veil = d > 0.0 ? saturate((d - cut * 0.92) / 0.34 + 1.0) : 0.0;
  float soft = smoothstep(0.0, mix(0.9, 0.6, crisp), heap);
  float grain = 0.03 * veil * veil * veil + soft * mix(soft, 1.0, 0.2 * crisp);
  return kLowDense * grain * mix(0.5, 1.0, saturate(part * 1.6)) +
         kSheetDense * smoothstep(0.0, 0.5, sheet);
}

float midDensity(vec3 p, float h, vec4 map, float detail, out float inside) {
  inside = 0.0;
  if (map.x <= 0.0) return 0.0;
  p = calm(p, frame.mid.x + 0.9);
  vec3 q = vec3(p.x + frame.midMoved.x, h, p.z + frame.midMoved.y);
  // Several decks at other heights, with slopes between them
  float deck = textureLod(shapeNoise, vec3(q.x, 0.0, q.z) / 70.0 + 0.61, 0.0).a;
  float fold = textureLod(shapeNoise, vec3(q.x, 0.0, q.z) / 17.0 + 0.13, 0.0).a;
  float part = (h - frame.mid.x - kMidSpread * saturate((deck - 0.3) * 1.9 + (fold - 0.5) * 0.5)) / frame.mid.y;
  if (part <= 0.0 || part >= 1.0) return 0.0;
  vec3 at = (q - vec3(0.0, frame.shear.w * 0.0002, 0.0)) / 3.6;
  float heap = 0.0, sheet = 0.0;
  if (map.y > 0.0) {
    vec4 n = textureLod(shapeNoise, at, 0.0);
    // Heaps in rows across the wind: waves in the air
    float along = dot(q.xz, frame.shear.xy);
    float wave = sin(along * 5.2 + 7.0 * (n.a - 0.5) + 1.2 * sin(along * 0.31));
    float lumps = mix(n.g, n.b, 0.45) + 0.06 * wave + 0.25 * (n.a - 0.5);
    if (detail > 0.0) {
      vec2 fine = textureLod(detailNoise, q / 0.62, 0.0).rg;
      lumps += (mix(fine.g, fine.r, smoothstep(0.3, 0.8, map.x)) - 0.5) * 0.36;
    }
    float dome = smoothstep(0.0, 0.2, part) * (1.0 - smoothstep(0.25, 0.8, part));
    heap = saturate((lumps - mix(0.85, 0.44, map.x) - 0.3 * (1.0 - dome)) * mix(1.4, 4.2, map.x));
    heap *= mix(0.3, 1.0, map.x);  // few and thin, or many and dense
  }
  if (map.y < 1.0) {
    vec3 drawn = vec3(dot(q.xz, frame.shear.xy) / 21.0, part * 0.15,
                      dot(q.xz, vec2(-frame.shear.y, frame.shear.x)) / 9.0);
    float bands = textureLod(shapeNoise, drawn, 0.0).a * 0.65 + textureLod(shapeNoise, at * 0.6, 0.0).a * 0.35;
    float flat1 = smoothstep(0.0, 0.3, part) * (1.0 - smoothstep(0.6, 1.0, part));
    sheet = saturate(map.x * flat1 * (bands * 2.6 - 0.75)) * 0.4;
  }
  inside = mix(sheet, heap, map.y);
  return kMidDense * inside;
}

// How far the wind has moved the fibers to the side, in km. Sines instead of the
// noise texture: its small octaves and its texels would show as sharp bends.
// The slope across stays below 1, so that nothing folds.
float winding(float u, float v) {
  return 6.0 * sin(u / 29.0 + 1.1 * sin(v / 37.0 + 0.7) + 0.6 * sin(u / 71.0 + 2.1)) +
         2.6 * sin(u / 11.7 - v / 23.0 + 1.3 * sin(u / 43.0 + v / 31.0)) +
         9.0 * sin(u / 83.0 + v / 61.0 + 4.0) +
         0.9 * sin(u / 4.3 + v / 5.5 + 1.5 * sin(u / 13.0 - v / 9.0));
}

// Ice: thin, drawn out by the wind that changes with the height
float highDensity(vec3 p, float h, vec4 map) {
  vec2 wind = frame.shear.xy;
  p = calm(p, frame.high.x + 1.5);
  vec2 q2 = vec2(p.x, p.z) + frame.highMoved.xy;
  float deck = 0.46 + 0.28 * sin(q2.x / 21.0 + 1.3 * sin(q2.y / 33.0)) + 0.18 * sin(q2.y / 13.0 - q2.x / 37.0 + 2.0);
  float part = (h - frame.high.x - kHighSpread * deck) / frame.high.y;
  float along = dot(q2, wind), across = dot(q2, vec2(-wind.y, wind.x));
  float density = 0.0;
  if (map.z > 0.0 && part > 0.0 && part < 1.0) {
    // A thin sheet that rises and sinks from place to place. A thick layer would
    // hold the pattern like columns, and the view along them sees a smear.
    float middle = 0.5 + 0.16 * sin(q2.x / 6.3 + 1.4 * sin(q2.y / 9.1)) + 0.12 * sin(q2.y / 4.9 - q2.x / 11.0);
    float off = (part - middle) / 0.11;
    // The crystals fall and stay behind.
    float behind = -off * 0.25 * frame.shear.z;
    vec2 w = vec2(along + behind, across);
    w += vec2(3.2 * sin(across / 9.0 + 1.7 * sin(along / 17.0)) + 1.1 * sin(across / 3.7 + along / 7.0 + 1.0),
              winding(along, across));
    float level = part * 0.1 + frame.shear.w * 1.1e-5;
    // Hardly longer than wide: a wide view draws out the corners already, and
    // more than that looks like a photo of something that moved.
    float coarse = textureLod(shapeNoise, vec3(w.x / 14.5, level, w.y / 10.5), 0.0).a;
    float fine = textureLod(shapeNoise, vec3(w.x / 6.3, level, w.y / 4.9) + 0.21, 0.0).a;
    float haze = textureLod(shapeNoise, vec3(q2.x, h * 0.8, q2.y) / 19.0 + 0.37, 0.0).a;
    // Thin threads where a noise passes its middle: they curl and end by themselves.
    float thread = textureLod(shapeNoise, vec3(w.x / 5.6, level, w.y / 3.9) + 0.57, 0.0).a;
    thread = 1.0 - saturate(abs(thread - 0.5) * 6.0);
    // Not the same everywhere: tufts, some with threads and some only a haze
    float tuft = textureLod(shapeNoise, vec3(w.x / 58.0, 0.6, w.y / 37.0) + 0.13, 0.0).a;
    float combed = smoothstep(0.36, 0.64, textureLod(shapeNoise, vec3(q2.x, 0.0, q2.y) / 130.0 + 0.71, 0.0).a);
    float threads = 0.48 * coarse + 0.27 * fine + 0.25 * haze + (thread - 0.5) * 0.09 * combed;
    threads += (smoothstep(0.32, 0.64, tuft) - 0.6) * 0.17;
    float f = saturate((threads - mix(0.62, 0.38, map.z)) * 3.6);
    density += f * f * map.z * 1.4 * exp(-off * off);
  }
  // The veil lies flat above, the ripples below.
  part = (h - frame.high.x - 0.6 * kHighSpread) / frame.high.y;
  if (frame.high.w > 0.0 && part > 0.0 && part < 1.0) {
    float soft = textureLod(shapeNoise, vec3(along / 60.0, part * 0.2, across / 24.0), 0.0).a;
    density += 0.24 * frame.high.w * smoothstep(0.75, 0.25, soft - 0.6 * frame.high.w) * mix(0.55, 1.25, soft) * smoothstep(0.0, 0.3, part) *
               (1.0 - smoothstep(0.6, 1.0, part));
  }
  part = (h - frame.high.x - 0.15 * kHighSpread) / frame.high.y;
  if (frame.highShape.x > 0.0 && part > 0.0 && part < 1.0) {
    // Cirrocumulus: grains in ripples
    vec4 n = textureLod(shapeNoise, vec3(q2.x, h * 1.5, q2.y) / 2.4, 0.0);
    vec4 where = textureLod(shapeNoise, vec3(q2.x, 0.0, q2.y) / 55.0 + 0.4, 0.0);
    float wave = 0.5 + 0.5 * sin(along * 13.0 + 9.0 * (n.a - 0.5));
    float grains = saturate((n.g * 0.65 + 0.35 * wave - 0.52) * 3.0);
    float patch1 = smoothstep(0.62, 0.38, where.a / max(frame.highShape.x * 1.4, 0.01) * 0.6);
    density += 1.3 * grains * patch1 * smoothstep(0.3, 0.4, part) * (1.0 - smoothstep(0.5, 0.6, part));
  }
  return density;
}

// How much of the light arrives below the clouds, from the maps alone. For the
// ground and for rays of light in the air
float shadowAt(vec3 p, float h) {
  vec3 l = frame.light.xyz;
  if (l.y < 0.015) return 1.0;
  vec2 a = p.xz + l.xz * max(frame.low.x + 0.4 - h, 0.0) / l.y;
  vec2 b = p.xz + l.xz * max(frame.mid.x + 0.3 - h, 0.0) / l.y;
  vec4 low = lowAt(a), high = highAt(b);
  float depth = 6.0 * smoothstep(0.2, 0.95, low.x) + 5.0 * smoothstep(0.2, 0.95, low.z) * frame.lowShape.y +
                1.6 * smoothstep(0.3, 0.9, high.x);
  return exp(-depth);
}
