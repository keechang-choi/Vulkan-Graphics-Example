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

#ifdef PICK
// Of which kind the last density was, for pick.comp
float isHeap, isSheet, isMidHeap, isMidSheet, isLens, isVirga, isFiber, isVeil, isRipple;
#define NOTE(what, value) what = value
#else
#define NOTE(what, value)
#endif

// Extinction per km
const float kLowDense = 38.0, kSheetDense = 36.0, kMidDense = 9.0;

// The map may be some frames old: the clouds have moved on since then.
vec4 lowAt(vec2 p) { return textureLod(lowMap, mapPlace(p + frame.since.xy), 0.0); }
// Bent by noise more and more with the height, or towers would have flat walls
vec4 lowAround(vec3 p, float h) {
  vec3 q = vec3(p.x + frame.lowMoved.x, h - frame.shear.w * 0.0006, p.z + frame.lowMoved.y);
  vec2 n = textureLod(shapeNoise, q / 11.0, 0.0).ga - vec2(0.45, 0.5);
  float up = h - frame.low.x;
  return lowAt(p.xz + n * (0.5 + 5.0 * smoothstep(0.2, 6.0, up)));
}
// It holds the middle and high clouds and the rain, and each has its own wind.
vec4 highAt(vec2 p, vec2 since) { return textureLod(highMap, mapPlace(p + since), 0.0); }

// detail: 0 for light rays. inside: 0 at the surface to 1 deep in the cloud
// Where the air at p was before the mouse has pushed it
vec3 calm(vec3 p, float layer) {
#ifdef PLAIN
  return p;
#endif
  if (frame.gustCount.x < 0.5) return p;
  float strength;
  p.xz -= pushed(p.xz, layer, strength);
  return p;
}

// 1 where the last sheet of lowDensity() was thin
float thinPlace = 0.0;

// How far the last place was from anything of the layer, in km of height. Only
// where its shape alone tells it, otherwise 0
float lowGap = 0.0, midGap = 0.0, highGap = 0.0;

float lowDensity(vec3 p, float h, vec4 map, float detail, out float inside) {
  inside = 0.0;
  thinPlace = 0.0;
  float base = frame.low.x;
  float above = h - base;  // of the sheet
  float up = above - map.w;
  lowGap = 0.0;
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
  float s = 0.0, filled = 1.0, loose = 0.0;
  // Higher than this the sheet never comes, wherever it is thick and raised.
  float sheetTop = 1.95 * frame.lowShape.y + 1.5 + frame.waves.z;
  if (map.z > 0.01 && above < sheetTop) {
    vec4 wide = textureLod(shapeNoise, vec3(q.x, frame.shear.w * 8e-5, q.z) / vec3(15.0, 1.0, 11.0) + 0.17, 0.0);
    float thick = frame.lowShape.y * mix(0.45, 1.25, wide.g);
    // A closed sheet, not the rolls of Stratocumulus; and a deep one, with rain
    loose = 1.0 - smoothstep(0.05, 0.4, frame.low.z);
    float deep = smoothstep(1.0, 2.2, frame.lowShape.y);
    if (loose > 0.0) {
      // Thick and thin places: through the thin ones comes light.
      float thin = textureLod(shapeNoise, vec3(q.x, 0.4 + frame.shear.w * 5e-5, q.z) / vec3(8.3, 1.0, 6.7) + 0.39, 0.0).a;
      thin = smoothstep(0.36, 0.66, thin);
      thinPlace = loose * thin;
      thick *= mix(1.0, mix(1.25, mix(0.6, 0.4, deep), thin), loose);
      filled = mix(1.0, mix(1.35, mix(0.3, 0.12, deep), thin), loose);
    }
    float level = (above - 0.22 * smoothstep(0.2, 0.8, wide.b) * (1.0 - frame.lowShape.w) - 0.35 * frame.lowShape.y * saturate(wide.a * 1.6 - 0.5)) / thick;
    if (frame.waves.z > 0.0) {  // Asperitas: the base like a rough sea from below
      vec2 w = q.xz + 0.9 * (wide.ga - 0.5) * 6.0;
      float sea = sin(w.x * 2.1 + 1.6 * sin(w.y * 0.9 + frame.shear.w * 0.0011)) * sin(w.y * 1.3 + 1.3 * sin(w.x * 1.1));
      // Round crests: where a plain abs() turns, the base would have edges.
      sea = 1.0 - (sqrt(sea * sea + 0.2) - 0.45) * 1.9 + 0.5 * sin(w.x * 0.8 - w.y * 1.7 + frame.shear.w * 0.0009);
      // Far away the rows would look like scales.
      level -= frame.waves.z * exp(-length(p.xz) / 9.0) * (0.20 + 0.36 * sea) / thick;
    }
    // How far the shreds can move the base at most: 1.1 is more than their sum.
    // Outside of that nothing of the sheet is here, and the noise is not needed.
    float reach = loose * mix(0.55, 1.1, deep) * 1.1 / thick;
    if (loose > 0.0 && level > -reach && level < 1.0 + reach) {
      // Not a cloth: lumps and shreds of all sizes hang from the base, larger
      // and lower ones under a rain cloud.
      vec3 r = q - vec3(0.0, frame.shear.w * 0.0006, 0.0);
      vec4 torn = textureLod(shapeNoise, r / vec3(2.9, 2.2, 2.4) + 0.7, 0.0);
      float shreds = 0.6 * (torn.a - 0.5) + 0.4 * (torn.r - 0.5);
      if (deep > 0.0) shreds += deep * 0.9 * (textureLod(shapeNoise, r / vec3(7.1, 5.0, 5.9) + 0.23, 0.0).a - 0.5);
      if (detail > 0.0) {
        vec2 fine = textureLod(detailNoise, (q - vec3(0.0, frame.shear.w * 0.0004, 0.0)) / 0.9, 0.0).rg;
        shreds += 0.22 * (fine.g - 0.5) * detail;
      }
      level -= loose * mix(0.55, 1.1, deep) * shreds / thick;
      filled *= mix(1.0, saturate(1.0 + 1.6 * shreds), loose);
    }
    s = map.z * smoothstep(0.0, 0.35, level) * (1.0 - smoothstep(0.5, 1.0, level));
  }
  if (d <= 0.0 && s <= 0.0) {
    if (map.z <= 0.01 || above >= sheetTop) lowGap = up < 0.0 ? -up : max(up - map.y, map.x > 0.01 ? 0.0 : 0.3);
    return 0.0;
  }

  // Slowly changes in place: the noise goes up through the cloud.
  vec3 at = (q - vec3(0.0, frame.shear.w * 0.0008, 0.0)) / 5.2;
  vec4 n = textureLod(shapeNoise, at, 0.0);
  float lumps = n.r * 0.55 + n.b * 0.45;
  if (tower > 0.0) {
    float large = textureLod(shapeNoise, at * 0.37 + 0.3, 0.0).g;
    lumps = mix(lumps, large * 0.62 + lumps * 0.45, tower);
  }
  float cut = 0.5 - (lumps - 0.5) * 2.3;
  // The details can lower it by this much at most. Is it empty even then, as
  // around every cloud, they are not needed.
  float least = clamp(cut - 0.5 * mix(0.62, 0.36, tower) * detail, 0.0, 0.97);
  if (d <= least * 0.92 - 0.34 && s <= least * 0.4) return 0.0;
  if (detail > 0.0) {
    vec2 fine = textureLod(detailNoise, (q - vec3(0.0, frame.shear.w * 0.0005, 0.0)) / 0.83, 0.0).rg;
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
  float heapDense = kLowDense * grain * mix(0.5, 1.0, saturate(part * 1.6));
  // Where it is loose the density rises slowly from the base: no hard surface.
  float sheetDense = kSheetDense * filled * mix(smoothstep(0.0, 0.5, sheet), sheet * sheet * 1.3, loose);
  NOTE(isHeap, heapDense);
  NOTE(isSheet, sheetDense);
  return heapDense + sheetDense;
}

// Lenticularis: where a wind flows over hills it rises and sinks in waves. The
// cloud stays at the crest while the air runs through it. Plates lie on top of
// each other where layers of the air are damp and dry in turn.
const vec4 kLenses[7] = vec4[7](  // x north, z west, height over the base, radius
    vec4(3.5, 9.0, 1.3, 3.0), vec4(-6.5, 13.0, 2.0, 4.2), vec4(12.0, 5.0, 1.7, 3.6),
    vec4(-9.0, -8.0, 1.5, 3.4), vec4(6.0, -14.0, 2.1, 4.4), vec4(-19.0, 3.0, 1.2, 4.6),
    vec4(17.0, 21.0, 2.2, 5.2));
float lensDensity(vec3 p, float h) {
  float sum = 0.0;
  for (int i = 0; i < 7; i++) {
    vec4 l = kLenses[i];
    float time = frame.shear.w / 1300.0 + float(i) * 2.4;
    float grown = frame.rare.y * smoothstep(-0.9, 0.3, sin(time));
    if (grown < 0.01) continue;
    vec2 o = p.xz - l.xy - 0.6 * vec2(sin(time * 0.7), cos(time * 0.6));
    // Long across the wind
    o = vec2(dot(o, frame.shear.xy) * 1.5, dot(o, vec2(-frame.shear.y, frame.shear.x)) * 0.8) /
        (l.w * (0.5 + 0.5 * grown));
    float r2 = dot(o, o);
    if (r2 > 1.5) continue;
    float up = h - frame.mid.x - l.z;
    if (up < -0.9 || up > 1.8) continue;
    vec3 flow = vec3(p.x + 0.4 * frame.midMoved.x, h * 2.0, p.z + 0.4 * frame.midMoved.y);
    vec4 n = textureLod(shapeNoise, flow / 9.0, 0.0);
    r2 += 0.34 * (n.a - 0.5) + 0.05 * sin(o.x * 5.0 + 2.0 * o.y);
    int plates = 1 + (i * 2 + 1) % 4;
    for (int k = 0; k < plates; k++) {
      float size = 1.0 - 0.17 * float(k) + 0.1 * sin(float(i * 3 + k) * 2.3);
      float x = o.x + 0.10 * sin(float(k + i) * 1.9);
      float e = (r2 + (x - o.x) * 2.0 * o.x) / (size * size);
      if (e >= 1.0) continue;
      // Bent like a plate upside down
      float middle = 0.40 * float(k) - 0.34 * e * size;
      float thick = 0.21 * sqrt(1.0 - e);
      float off = (up - middle) / thick;
      sum = max(sum, grown * smoothstep(1.0, 0.35, abs(off)) * smoothstep(0.0, 0.45, 1.0 - e) *
                         (0.8 + 0.2 * sin(up * 46.0 + 4.0 * n.a)));
    }
  }
  return 13.0 * sum;
}

float midDensity(vec3 p, float h, vec4 map, float detail, out float inside) {
  inside = 0.0;
#ifdef PLAIN
  float lens = 0.0;
#else
  float lens = frame.rare.y > 0.0 ? lensDensity(p, h) : 0.0;
#endif
  NOTE(isLens, lens);
  NOTE(isMidHeap, 0.0);
  NOTE(isMidSheet, 0.0);
  NOTE(isVirga, 0.0);
  inside = saturate(lens / 13.0);
  midGap = frame.rare.y > 0.0 ? 0.0 : 0.5;
  if (map.x <= 0.0) return lens;
  p = calm(p, frame.mid.x + 0.9);
  vec3 q = vec3(p.x + frame.midMoved.x, h, p.z + frame.midMoved.y);
  // Several decks at other heights, with slopes between them
  float deck = textureLod(shapeNoise, vec3(q.x, 0.0, q.z) / 70.0 + 0.61, 0.0).a;
  float fold = textureLod(shapeNoise, vec3(q.x, frame.shear.w * 0.0014, q.z) / 17.0 + 0.13, 0.0).a;
  float part = (h - frame.mid.x - kMidSpread * saturate((deck - 0.3) * 1.9 + (fold - 0.5) * 0.5)) / frame.mid.y;
  midGap = frame.rare.y > 0.0 || (frame.rare.x > 0.0 && part < 0.0) || frame.hole.w > 0.0
               ? 0.0 : frame.mid.y * max(-part, part - 1.0);
  if (midGap > 0.0) return 0.0;
  midGap = 0.0;
  float hole = 0.0;
#ifndef PLAIN
  if (frame.hole.w > 0.0) {
    // Cavum: something has frozen the droplets, and they fall out.
    vec2 o = (q.xz - frame.hole.xy) / frame.hole.z;
    float e = length(o) + 0.5 * (fold - 0.5) + 0.12 * sin(5.0 * atan(o.y, o.x) + 1.0);
    hole = frame.hole.w * smoothstep(1.1, 0.75, e);
  }
#endif
  // Virga: rain or snow that dries up on its way
  float virga = 0.0;
  float fall = -part * frame.mid.y;
  bool falling = fall > -0.4 * frame.mid.y && fall < 1.5;
  float wet = 0.0;
  if (falling && frame.rare.x > 0.0)
    wet = frame.rare.x * smoothstep(0.52, 0.66, textureLod(shapeNoise, vec3(q.x, 0.3, q.z) / 47.0 + 0.27, 0.0).a);
  wet = max(wet * smoothstep(0.2, 0.7, map.x), 1.1 * hole * smoothstep(0.25, 0.6, map.x) * saturate(1.0 - 1.6 * length(q.xz - frame.hole.xy) / frame.hole.z));
  if (wet > 0.0 && falling) {
    // Slower wind below: the streaks stay behind and bend.
    float down = max(fall, 0.0);
    vec2 s = q.xz + frame.shear.xy * 0.55 * down * down;
    float streaks = textureLod(shapeNoise, vec3(s.x, h * 0.10 + frame.shear.w * 2e-4, s.y) / 2.3, 0.0).a;
    float finer = textureLod(shapeNoise, vec3(s.x, h * 0.16 + frame.shear.w * 3e-4, s.y) / 0.9 + 0.4, 0.0).a;
    float reach = 0.45 + 1.1 * streaks;
    virga = 0.75 * wet * smoothstep(0.40, 0.68, 0.7 * streaks + 0.3 * finer) * smoothstep(-0.4, 0.1, fall) *
            smoothstep(reach, 0.0, down);
    NOTE(isVirga, virga);
  }
  map.x *= 1.0 - hole;
  if (part <= 0.0 || part >= 1.0) return lens + virga;
  vec3 at = (q - vec3(0.0, frame.shear.w * 0.0005, 0.0)) / 3.6;
  float heap = 0.0, sheet = 0.0;
  if (map.y > 0.0) {
    vec4 n = textureLod(shapeNoise, at, 0.0);
    // Heaps in rows across the wind: waves in the air
    float along = dot(q.xz, frame.shear.xy);
    float wave = sin(along * 5.2 + 7.0 * (n.a - 0.5) + 1.2 * sin(along * 0.31));
    float lumps = mix(n.g, n.b, 0.45) + mix(0.06, 0.2, frame.waves.y) * smoothstep(75.0, 30.0, length(p.xz)) * wave + 0.25 * (n.a - 0.5);
    if (frame.rare.z > 0.0) {
      // Lacunosus: dry air sinks where the heaps were, a net is left.
      float net = frame.rare.z * smoothstep(0.5, 0.62, textureLod(shapeNoise, vec3(q.x, 0.7, q.z) / 61.0 + 0.83, 0.0).a);
      lumps = mix(lumps, 1.12 - n.g - 0.1 * n.b, net);
    }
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
  float both = mix(sheet, heap, map.y);
  NOTE(isMidHeap, kMidDense * heap * map.y);
  NOTE(isMidSheet, kMidDense * sheet * (1.0 - map.y));
  inside = max(inside, both);
  return kMidDense * both + lens + virga;
}

// How far the wind has moved the fibers to the side, in km. Sines instead of the
// noise texture: its small octaves and its texels would show as sharp bends.
// The slope across stays below 1, so that nothing folds.
float winding(float u, float v) {
  float t = frame.shear.w / 1000.0;
  return 6.0 * sin(u / 29.0 + 0.21 * t + 1.1 * sin(v / 37.0 + 0.7) + 0.6 * sin(u / 71.0 + 2.1)) +
         2.6 * sin(u / 11.7 - v / 23.0 - 0.5 * t + 1.3 * sin(u / 43.0 + v / 31.0)) +
         9.0 * sin(u / 83.0 + v / 61.0 + 4.0) +
         0.9 * sin(u / 4.3 + v / 5.5 + 0.9 * t + 1.5 * sin(u / 13.0 - v / 9.0));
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
  highGap = 0.0;
  NOTE(isFiber, 0.0);
  NOTE(isVeil, 0.0);
  NOTE(isRipple, 0.0);
  if (map.z > 0.0 && part > 0.0 && part < 1.0) {
    // A thin sheet that rises and sinks from place to place. A thick layer would
    // hold the pattern like columns, and the view along them sees a smear.
    float middle = 0.5 + 0.16 * sin(q2.x / 6.3 + 1.4 * sin(q2.y / 9.1)) + 0.12 * sin(q2.y / 4.9 - q2.x / 11.0);
    float off = (part - middle) / 0.065;
    // Most of the layer is far from the sheet: there all this noise is not needed.
    if (frame.high.w <= 0.0 && frame.highShape.x <= 0.0)
      highGap = max((abs(off) - 2.45) * 0.065 * frame.high.y, 0.0);
    if (off * off < 6.0) {
      // The crystals fall and stay behind. Only a little: the view adds up all
      // heights, and a pattern that moves with them would be smeared.
      float behind = -off * 0.04 * frame.shear.z;
      vec2 w = vec2(along + behind, across);
      w += vec2(3.2 * sin(across / 9.0 + 1.7 * sin(along / 17.0)) + 1.1 * sin(across / 3.7 + along / 7.0 + 1.0),
                winding(along, across));
      float level = part * 0.1 + frame.shear.w * 4e-5;
      // Hardly longer than wide: a wide view draws out the corners already, and
      // more than that looks like a photo of something that moved.
      float coarse = textureLod(shapeNoise, vec3(w.x / 12.5, level, w.y / 11.5), 0.0).a;
      float fine = textureLod(shapeNoise, vec3(w.x / 5.6, level, w.y / 5.2) + 0.21, 0.0).a;
      // Small and crisp, or a thin cloud looks like one out of focus
      float crisp = textureLod(shapeNoise, vec3(w.x / 1.9 + 0.4 * w.y, level, w.y / 1.7) + 0.43, 0.0).a;
      float haze = textureLod(shapeNoise, vec3(q2.x, h * 0.8, q2.y) / 19.0 + 0.37, 0.0).a;
      // Thin threads where a noise passes its middle: they curl and end by themselves.
      float thread = textureLod(shapeNoise, vec3(w.x / 4.9, level, w.y / 4.1) + 0.57, 0.0).a;
      thread = 1.0 - saturate(abs(thread - 0.5) * 6.0);
      // Not the same everywhere: tufts, some with threads and some only a haze
      float tuft = textureLod(shapeNoise, vec3(w.x / 50.0, 0.6, w.y / 43.0) + 0.13, 0.0).a;
      float combed = smoothstep(0.36, 0.64, textureLod(shapeNoise, vec3(q2.x, 0.0, q2.y) / 130.0 + 0.71, 0.0).a);
      float threads = 0.48 * coarse + 0.27 * fine + 0.25 * haze + (thread - 0.5) * 0.09 * combed;
      threads += (crisp - 0.5) * 0.17;
      threads += (smoothstep(0.32, 0.64, tuft) - 0.6) * 0.17;
      // Where it begins or ends it is a faint breath without a clear edge, not a
      // smaller piece of the same cloud.
      float f = saturate((threads - mix(0.52, 0.38, map.z)) * mix(2.4, 3.6, map.z));
      density += f * f * map.z * smoothstep(0.0, 0.8, map.z) * 2.3 * exp(-off * off);
      NOTE(isFiber, density);
    }
  }
  // The veil lies flat above, the ripples below.
  part = (h - frame.high.x - 0.6 * kHighSpread) / frame.high.y;
  if (frame.high.w > 0.0 && part > 0.0 && part < 1.0) {
    float soft = textureLod(shapeNoise, vec3(along / 60.0, part * 0.2, across / 24.0), 0.0).a;
    float veil = 0.24 * frame.high.w * smoothstep(0.75, 0.25, soft - 0.6 * frame.high.w) * mix(0.55, 1.25, soft) *
                 smoothstep(0.0, 0.3, part) * (1.0 - smoothstep(0.6, 1.0, part));
    NOTE(isVeil, veil);
    density += veil;
  }
  part = (h - frame.high.x - 0.15 * kHighSpread) / frame.high.y;
  if (frame.highShape.x > 0.0 && part > 0.0 && part < 1.0) {
    // Cirrocumulus: grains in ripples
    vec4 n = textureLod(shapeNoise, vec3(q2.x, h * 1.5, q2.y) / 2.4, 0.0);
    vec4 where = textureLod(shapeNoise, vec3(q2.x, 0.0, q2.y) / 55.0 + 0.4, 0.0);
    float wave = 0.5 + 0.5 * sin(along * 13.0 + 9.0 * (n.a - 0.5));
    // Far away they are smaller than a step of the ray, and only their mean is left.
    float grains = mix(0.3, saturate((n.g * 0.65 + 0.35 * wave - 0.52) * 3.0), smoothstep(48.0, 20.0, length(p.xz)));
    float patch1 = smoothstep(0.62, 0.38, where.a / max(frame.highShape.x * 1.4, 0.01) * 0.6);
    float ripple = 1.3 * grains * patch1 * smoothstep(0.3, 0.4, part) * (1.0 - smoothstep(0.5, 0.6, part));
    NOTE(isRipple, ripple);
    density += ripple;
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
  vec4 low = lowAt(a), high = highAt(b, frame.since.zw);
  float depth = 6.0 * smoothstep(0.2, 0.95, low.x) + 5.0 * smoothstep(0.2, 0.95, low.z) * frame.lowShape.y +
                1.6 * smoothstep(0.3, 0.9, high.x);
  return exp(-depth);
}
