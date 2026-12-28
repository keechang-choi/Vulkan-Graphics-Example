#version 450
#extension GL_GOOGLE_include_directive : require
#include "frame.glsl"
#include "clouds.glsl"
// Marches through all layers. The picture is smaller than the window; every
// frame looks at another pixel of each block (temporal.frag puts them together).
layout(location = 0) in vec2 inNdc;
layout(location = 0) out vec4 outColor;     // light, w: what is left of the sky
layout(location = 1) out vec4 outDistance;  // km

const float kFarthest = 260.0;

float interleaved(vec2 p) { return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }

// Depth of the clouds between a point and the light
float depthToLight(vec3 p, float h, float jitter) {
  vec3 l = frame.light.xyz;
  float depth = 0.0, dt = 0.045, t = dt * jitter, inside;
  for (int i = 0; i < 7; i++) {
    float hi = heightAt(h, l.y, t);
    vec3 q = p + l * t;
    if (hi < frame.low.y && hi > frame.low.x)
      depth += lowDensity(q, hi, lowAround(q, hi), i < 2 ? 0.35 : 0.0, inside) * dt;
    if (hi > frame.mid.x && hi < frame.mid.x + frame.mid.y + kMidSpread)
      depth += midDensity(q, hi, highAt(q.xz), 0.0, inside) * dt;
    t += dt;
    dt *= 1.85;
  }
  // What is further up, from the map
  if (h < frame.mid.x && l.y > 0.02) {
    vec4 m = highAt(p.xz + l.xz * (frame.mid.x - h) / l.y);
    depth += 2.2 * smoothstep(0.3, 0.9, m.x);
  }
  return depth;
}

// All orders of scattering, as a sum in which every term sees a thinner cloud
// (Wrenninge 2013)
vec3 cloudLight(float depth, vec3 phase, float cosine) {
  vec3 sum = phase * exp(-depth);
  float a = 0.2, b = 0.6, c = 0.6;
  for (int i = 0; i < 5; i++) {
    float forward = henyeyGreenstein(cosine, 0.8 * c);
    float back = henyeyGreenstein(cosine, -0.25 * c);
    sum += b * mix(forward, back, 0.3) * exp(-a * depth);
    a *= 0.47;
    b *= 0.64;
    c *= 0.6;
  }
  return sum;
}

// Crystals that float like leaves, flat side down: sundogs left and right of
// the sun, and the circumzenithal arc
vec3 flatCrystals(vec3 d) {
  vec3 s = frame.light.xyz;
  float sunUp = asin(clamp(s.y, -1.0, 1.0)), up = asin(clamp(d.y, -1.0, 1.0));
  float side = abs(atan(d.x * s.z - d.z * s.x, dot(d.xz, s.xz)));
  vec3 ice = vec3(1.3070, 1.3110, 1.3168);
  vec3 light = vec3(0.0);
  float cosUp = cos(sunUp);
  if (sunUp > -0.02 && sunUp < 1.0) {
    vec3 bent = sqrt(ice * ice - s.y * s.y) / cosUp;  // Bravais
    vec3 least = 2.0 * asin(min(bent * 0.5, vec3(1.0))) - PI / 3.0;
    vec3 past = side - least;
    vec3 tail = smoothstep(vec3(-0.012), vec3(0.008), past) * exp(-max(past, vec3(0.0)) * 22.0);
    float level = (up - sunUp) / 0.016;
    light += tail * exp(-0.5 * level * level) * 7.0;
  }
  vec3 height = ice * ice - cosUp * cosUp;
  if (sunUp > 0.0 && height.b < 1.0) {
    vec3 arc = (up - asin(sqrt(height))) / 0.011;
    light += exp(-0.5 * arc * arc) * 0.55 * (1.0 - smoothstep(0.5, 1.4, side));
  }
  return light * frame.highShape.y;
}

void main() {
  vec2 cell = floor(gl_FragCoord.xy);
  float scale = frame.steps.z;
  int n = int(frame.steps.y);
  vec2 offset = vec2(0.0);
  if (scale > 1.5) {
    int blocks = int(scale * scale);
    int k = (n * (scale > 2.5 ? 7 : 1)) % blocks;
    if (scale < 2.5) k = k == 1 ? 3 : k == 2 ? 1 : k == 3 ? 2 : 0;
    offset = vec2(k % int(scale), k / int(scale));
  }
  vec4 d4 = directionOf((cell * scale + offset + 0.5) / frame.size.xy, frame.view, frame.lens);
  vec3 d = d4.xyz;
  outColor = vec4(0.0, 0.0, 0.0, 1.0);
  outDistance = vec4(kFarthest);
  float ground = wayToGround(kEye, d.y);
  if (d4.w < 0.5) return;

  float jitter = fract(interleaved(cell) + 0.61803399 * float(n % 64));
  float cosine = dot(d, frame.light.xyz);
  vec3 dropletPhase = phaseOf(kDroplets, cosine);
  vec3 icePhase = mix(vec3(henyeyGreenstein(cosine, 0.75)), phaseOf(kIce, cosine), 0.6 * frame.highShape.z);
  icePhase += flatCrystals(d);
  vec3 rainPhase = phaseOf(kRain, cosine);
  vec3 skyLight = texelFetch(ambientLight, ivec2(0, 0), 0).rgb;
  vec3 groundLight = texelFetch(ambientLight, ivec2(1, 0), 0).rgb;

  bool raining = frame.lowShape.w > 0.001;
  float lowBase = frame.low.x, lowTop = frame.low.y;
  float midTop = frame.mid.x + frame.mid.y + kMidSpread;
  float highTop = frame.high.x + frame.high.y + kHighSpread;
  float end = ground > 0.0 ? ground : wayUpTo(kEye, d.y, highTop);
  end = min(end, kFarthest);
  float t = 0.0;
  if (!raining) t = ground > 0.0 ? end : wayUpTo(kEye, d.y, lowBase);

  vec3 light = vec3(0.0);
  float rest = 1.0, distances = 0.0, weights = 0.0;
  bool first = true;
  int most = int(frame.steps.x);
  for (int i = 0; i < most; i++) {
    float h = heightAt(kEye, d.y, t);
    // Between the layers: go on at the next one
    bool inRain = raining && h < lowBase;
    bool inLow = h >= lowBase && h < lowTop;
    bool inMid = h >= frame.mid.x && h < midTop;
    bool inHigh = h >= frame.high.x && h < highTop;
    if (!(inRain || inLow || inMid || inHigh)) {
      float next = h < lowBase ? lowBase : h < frame.mid.x ? frame.mid.x : frame.high.x;
      t = max(wayUpTo(kEye, d.y, next + 0.0005), t + 0.001);
      first = true;
      if (t >= end) break;
      continue;
    }
    float slope = max(abs(d.y), 0.02);
    float dt = 1e3;
    if (inRain) dt = min(dt, 0.35 + 0.05 * t);
    if (inLow) dt = min(dt, 0.03 + 0.005 * t);
    if (inMid) dt = min(dt, min(frame.mid.y / slope / 12.0, 0.05 + 0.012 * t));
    if (inHigh) dt = min(dt, min(frame.high.y / slope / 18.0, 0.3 + 0.015 * t));
    if (first) {
      t += dt * jitter;
      first = false;
      h = heightAt(kEye, d.y, t);
    }
    if (t >= end) break;
    vec3 p = d * t;
    vec4 low = inLow ? lowAround(p, h) : inRain ? lowAt(p.xz) : vec4(0.0);
    vec4 high = inMid || inHigh || inRain ? highAt(p.xz) : vec4(0.0);
    float inside = 0.0, midInside = 0.0;
    float water = 0.0, rain = 0.0, ice = 0.0;
    float detail = 1.0 - smoothstep(25.0, 70.0, t);
    if (inLow) water = lowDensity(p, h, low, max(detail, 0.001), inside);
    if (inMid) {
      water += midDensity(p, h, high, detail, midInside);
      inside = max(inside, midInside);
    }
    if (inHigh) ice = highDensity(p, h, high);
    if (inRain) {
      float streaks = textureLod(shapeNoise, vec3(p.x + frame.lowMoved.x, h * 0.12 + frame.shear.w * 0.004,
                                                  p.z + frame.lowMoved.y) / 3.0, 0.0).a;
      rain = 0.55 * high.w * smoothstep(0.25, 0.7, streaks) * mix(0.5, 1.0, h / lowBase);
    }
    float extinction = water + rain + ice;
    if (extinction > 1e-4) {
      // The top of a tower is ice, too, but far denser than Cirrus.
      float up = ((kGround + kEye) * frame.light.y + t * cosine) / (kGround + h);
      vec3 arriving = lightAt(h, up) * frame.light.w;
      float depth = 0.0;
      if (water > 0.0 || inRain) depth = depthToLight(p, h, 0.5 + 0.5 * jitter);
      vec3 source = vec3(0.0);
      if (water > 0.0) source += water * cloudLight(depth, dropletPhase, cosine);
      if (rain > 0.0)
        source += rain * (rainPhase + 0.4 / (4.0 * PI)) * exp(-depth) * shadowAt(p, h);
      if (ice > 0.0) source += ice * (icePhase + 0.35 / (4.0 * PI)) ;
      source *= arriving;
      // From all other sides: less reaches the inside and the base
      float above = inLow ? saturate((h - lowBase - low.w) / max(low.y, frame.lowShape.y)) : 0.7;
      float open = mix(1.0, 0.68, inside);
      float covered = inLow || inRain ? 1.0 - 0.55 * saturate(max(low.x, low.z)) * (1.0 - above) : 1.0;
      // Under a tower or a deep rain cloud it is dark.
      float deep = inLow || inRain ? max(smoothstep(1.5, 4.5, low.y) * smoothstep(0.1, 0.5, low.x),
                                         low.z * smoothstep(1.0, 2.6, frame.lowShape.y)) : 0.0;
      float gloom = 1.0 - 0.55 * deep * (1.0 - above) * (1.0 - above);
      covered *= gloom;
      source *= inLow ? gloom : 1.0;
      source += extinction * (skyLight * open * covered * mix(0.32, 0.85, above) +
                              groundLight * open * (1.0 - 0.6 * above));
      float through = exp(-extinction * dt);
      light += rest * source * (1.0 - through) / extinction;
      float weight = rest * (1.0 - through);
      distances += weight * t;
      weights += weight;
      rest *= through;
      if (rest < 0.008) {
        rest = 0.0;
        break;
      }
    }
    // Nothing on the map: larger steps
    bool empty = extinction <= 0.0 && !inRain && !inHigh && !inMid && low.x < 0.02 && low.z < 0.02;
    t += empty ? dt * 3.0 : dt;
  }

  float mean = weights > 1e-4 ? distances / weights : end;
  if (weights > 1e-4) {
    vec3 airRest;
    vec3 inFront = throughAir(d, 0.0, mean, 10, airRest);
    light = light * airRest + inFront * (1.0 - rest);
  }

  // Air in the shadow of clouds does not glow. That part is taken away again.
  float reach = min(min(mean, ground > 0.0 ? ground : 1e3), 70.0);
  if (frame.light.y > 0.015) {
    vec3 missing = vec3(0.0), airRest = vec3(1.0);
    const int count = 14;
    float dt = reach / float(count);
    for (int i = 0; i < count; i++) {
      float s = (float(i) + jitter) * dt, h = heightAt(kEye, d.y, s);
      if (h > lowBase) break;
      Air a = airAt(h);
      float up = ((kGround + kEye) * frame.light.y + s * cosine) / (kGround + h);
      float dark = 1.0 - shadowAt(d * s, h);
      missing += airRest * dark * dt * lightAt(h, up) * frame.light.w *
                 (a.rayleigh * rayleighPhase(cosine) + a.haze * hazePhase(cosine));
      airRest *= exp(-a.extinction * dt);
    }
    light -= missing;
  }
  outColor = vec4(light, rest);
  outDistance = vec4(mean);
}
