#version 450
#extension GL_GOOGLE_include_directive : require
#include "frame.glsl"
#include "weather_map.glsl"
// Where there are clouds, seen from above. Each heap has a life: it grows,
// lasts, dissolves, and starts again in another place.
layout(location = 0) in vec2 inNdc;
layout(location = 0) out vec4 outLow;   // heaps, their height, sheet, base of heaps
layout(location = 1) out vec4 outHigh;  // middle, its heaps, fibers, rain

float valueNoise(vec3 p) {
  vec3 c = floor(p), f = p - c;
  f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  float v[8];
  for (int i = 0; i < 8; i++)
    v[i] = hash33(c + vec3(i & 1, (i >> 1) & 1, (i >> 2) & 1) + 57.0).x;
  vec4 a = mix(vec4(v[0], v[2], v[4], v[6]), vec4(v[1], v[3], v[5], v[7]), f.x);
  vec2 b = mix(a.xz, a.yw, f.y);
  return mix(b.x, b.y, f.z);
}
float fbm(vec2 p, float time, int octaves) {
  float sum = 0.0, amount = 0.5, all = 0.0;
  for (int i = 0; i < octaves; i++) {
    sum += amount * valueNoise(vec3(p, time));
    all += amount;
    amount *= 0.5;
    p = mat2(1.6, 1.2, -1.2, 1.6) * p + 17.3;
    time = time * 1.5 + 5.1;
  }
  return sum / all;
}
// 1 where a noise belongs to the given part of the area
float covered(float noise, float cover, float soft) {
  // The noise is close to a bell curve around 0.5
  float edge = mix(0.86, 0.14, cover);
  return cover <= 0.0 ? 0.0 : smoothstep(edge - soft * 0.5, edge + soft * 0.5, noise);
}

// x: cover, y: height, z: base, 0 to 1
vec3 heaps(vec2 p, float size, float lifetime, float chance, float salt, float rough) {
  vec2 cell = floor(p / size);
  float empty = 1.0, height = 0.0, base = 0.0, weights = 1e-4, arounds = 1e-5;
  for (int y = -1; y <= 1; y++)
    for (int x = -1; x <= 1; x++) {
      vec2 c = cell + vec2(x, y);
      vec3 fixed3 = hash32(c + salt);
      float age = frame.shear.w / (lifetime * (0.7 + 0.6 * fixed3.x)) + fixed3.y;
      vec3 now = hash32(c + salt + 31.7 * mod(floor(age), 64.0));
      vec3 more = hash32(c + salt + 11.9 + 47.1 * mod(floor(age), 64.0));
      age = fract(age);
      // Soft, so that more or less humidity makes a heap grow or shrink
      float strong = smoothstep(0.0, 0.25, chance - now.z * 0.95) *
                     smoothstep(0.0, 0.35, age) * (1.0 - smoothstep(0.62, 1.0, age));
      vec2 middle = (c + 0.2 + 0.6 * now.xy) * size;
      float radius = size * mix(0.35, 0.85, more.x * more.x) * (0.35 + 0.65 * strong);
      // Longer than wide, each in another direction
      float turn = more.z * PI, longer = 1.0 + 0.7 * now.x;
      vec2 o = mat2(cos(turn), sin(turn), -sin(turn), cos(turn)) * (p - middle);
      float even = length(o * vec2(1.0 / longer, longer * 0.85)) / radius;
      float d = even + rough;
      float blob = strong * smoothstep(1.0, 0.1, d);
      empty *= 1.0 - blob;
      float w = blob * blob + 1e-6;
      // Most stay low, few grow tall. Young and small ones may float higher.
      height += w * mix(0.22, 1.25, more.y * more.y) * smoothstep(0.0, 0.8, strong);
      // Wider than the heap itself, so that its base stays nearly level
      float around = strong * exp(-1.2 * even * even) + 1e-4;
      base += around * now.y * mix(1.0, 0.45, more.x);
      arounds += around;
      weights += w;
    }
  return vec3(1.0 - empty, height / weights, base / arounds);
}

void main() {
  vec2 place = mapPosition(gl_FragCoord.xy / frame.previousLens.w), here = place;
  float time = frame.shear.w;

  float blown;
  here = place - pushed(place, frame.low.x + 0.6, blown);
  vec2 p = here + frame.lowMoved.xy;
  vec2 bent = p + 1.1 * (vec2(fbm(p * 0.45, time / 1500.0, 3), fbm(p * 0.45 + 40.0, time / 1500.0, 3)) - 0.5);
  float region = fbm(p / 26.0, time / 6000.0, 3);

  // New weather comes with the wind: there it has already changed, on the other
  // side of the sky it is still as before.
  vec2 from = vec2(cos(frame.mainLayer.w), sin(frame.mainLayer.w));
  float arrived = smoothstep(-0.9, 0.9, dot(here, from) / (25.0 + length(here)) + 1.6 * (region - 0.5));
  vec4 low = mix(frame.lateLow, vec4(frame.low.zw, frame.lowShape.z, frame.lowShape.w), arrived);
  vec4 upper = mix(frame.lateHigh, vec4(frame.mid.zw, frame.high.z, frame.lowShape.x), arrived);
  float chance = low.x * mix(0.45, 1.45, smoothstep(0.3, 0.7, region));
  // Ragged outlines, from large bays to small ones
  float rough = 1.5 * (fbm(p * 0.8, time / 900.0, 5) - 0.5);
  vec3 small = heaps(bent, 2.6, 1500.0, chance, 3.0, rough);
  vec3 large = heaps(bent, 6.5, 2600.0, chance * 0.85, 91.0, rough * 0.8);
  // Towers are rare, wide and long-lived.
  float towers = low.z;
  vec3 tower = towers > 0.0 ? heaps(bent, 17.0, 5200.0, towers * 0.72, 211.0, rough * 0.6) : vec3(0.0);
  // A few large ones among many small ones, where these clouds matter most
  float lead = frame.mainLayer.x * smoothstep(0.25, 0.7, low.x);
  vec3 giant = lead > 0.0 ? heaps(bent, 11.0, 4200.0, 0.5 * lead, 157.0, rough * 0.7) : vec3(0.0);
  if (giant.x > large.x) large = vec3(giant.x, giant.y * 1.25, giant.z);
  float cover = saturate(1.35 * (1.0 - (1.0 - small.x) * (1.0 - large.x)));
  float height = upper.w *
                 (small.x * small.y * 0.55 + large.x * large.y) / max(small.x + large.x, 1e-3);
  float base = mix(small.z, 0.6 * large.z, smoothstep(0.0, 0.6, large.x));
  base = saturate(base * 0.75 + 0.9 * (fbm(p / 19.0 + 71.0, time / 6000.0, 2) - 0.4));
  float grown = smoothstep(0.05, 0.6, tower.x);
  base *= kLowSpread * (1.0 - grown);
  height = mix(height, max(height, frame.low.y - frame.low.x), grown * mix(0.65, 1.0, tower.y));
  // The wind frays what it pushes.
  cover = max(cover, tower.x) * (1.0 - 0.4 * blown);

  float sheetNoise = fbm(p / 9.0, time / 2400.0, 5);
  float sheet = covered(sheetNoise, low.y, 0.35);
  // Showers fall from the large heaps between the towers, too.
  float showers = low.z * 0.75 * smoothstep(0.45, 0.9, large.x);
  float rain = low.w *
               max(max(smoothstep(0.15, 0.6, tower.x), showers), sheet * smoothstep(0.35, 0.6, region));
  outLow = vec4(cover, max(height, 0.05), sheet, base);

  here = place - pushed(place, frame.mid.x + 0.9, blown);
  p = here + frame.midMoved.xy;
  // The other layers keep to the gaps of the one that stands out.
  float gaps = (0.5 - region) * 0.7;
  float mid = covered(fbm(p / 15.0, time / 3600.0, 4) + gaps * frame.mainLayer.x, upper.x, 0.3);
  float kind = saturate(upper.y + 0.9 * (fbm(p / 40.0 + 9.0, time / 7000.0, 2) - 0.5));

  here = place - pushed(place, frame.high.x + 1.5, blown);
  p = here + frame.highMoved.xy;
  float fibers = covered(fbm(p / 28.0, time / 5000.0, 4) + gaps * max(frame.mainLayer.x, frame.mainLayer.y),
                         upper.z, 0.45);
  outHigh = vec4(mid, kind, fibers, rain);
}
