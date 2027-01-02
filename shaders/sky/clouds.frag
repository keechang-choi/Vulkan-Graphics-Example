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
  // Seven steps, or six larger ones. Both go 3.9 km: on a shorter way a deep
  // cloud would seem thin and bright.
  bool few = frame.rough.z > 0.5;
  int count = few ? 6 : 7;
  float depth = 0.0, dt = few ? 0.06 : 0.045, from = 0.0, inside;
  for (int i = 0; i < count; i++) {
    // Always near the start of the step. Anywhere within it gave stripes: one
    // place, chosen anew for every pixel, then stands for two kilometers.
    float t = from + (few ? 0.06 : 0.045) * jitter;
    float hi = heightAt(h, l.y, t);
    if (l.y > 0.0 && hi >= frame.mid.x + frame.mid.y + kMidSpread) break;
    vec3 q = p + l * t;
    if (hi < frame.low.y && hi > frame.low.x)
      depth += lowDensity(q, hi, lowAround(q, hi), i < 2 && !few ? 0.35 : 0.0, inside) * dt;
    if (hi > frame.mid.x && hi < frame.mid.x + frame.mid.y + kMidSpread)
      depth += midDensity(q, hi, highAt(q.xz, frame.since.zw), 0.0, inside) * dt;
    from += dt;
    dt *= few ? 2.02 : 1.85;
  }
  // What is further up, from the map
  if (h < frame.mid.x && l.y > 0.02) {
    vec4 m = highAt(p.xz + l.xz * (frame.mid.x - h) / l.y, frame.since.zw);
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
// the sun, the circles around the zenith and along the horizon, the pillar and
// the circle at the height of the sun. Pencils that lie flat: the arcs that
// touch the halo above and below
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
    light += tail * exp(-0.5 * level * level) * 4.5;
    // Mirrored by upright faces: white, all around the horizon
    light += 0.05 * exp(-0.5 * level * level) * smoothstep(0.1, 0.5, side);
    // Mirrored by the nearly level faces while the sun is low
    float wide = side * cosUp / 0.011, far = abs(up - sunUp);
    light += 2.2 * exp(-0.5 * wide * wide) * exp(-far / 0.10) * smoothstep(0.22, 0.03, sunUp);
  }
  vec2 across = d.xz - s.xz;
  if (sunUp > -0.02 && dot(across, across) > 1e-6) {
    // The one axis for which the ray stays symmetric in the crystal. Along it
    // nothing changes, across it the ice seems to bend more (Bravais).
    vec2 axis = normalize(vec2(-across.y, across.x));
    float c = dot(axis, s.xz), rest = max(1.0 - c * c, 1e-3);
    vec3 a = vec3(axis.x, 0.0, axis.y) * c;
    float turned = acos(clamp(dot(d - a, s - a) / rest, -1.0, 1.0));
    vec3 bent = sqrt(ice * ice - c * c) / sqrt(rest) * 0.5;
    vec3 past = turned - (2.0 * asin(min(bent, vec3(1.0))) - PI / 3.0);
    vec3 arc = smoothstep(vec3(-0.010), vec3(0.006), past) * exp(-max(past, vec3(0.0)) * 26.0);
    light += arc * 1.5 * exp(-c * c * 9.0) * step(bent.b, 0.999);
  }
  // In at a side, out at the base: only below a very high sun
  vec3 low = ice * ice - s.y * s.y;
  if (low.b < 1.0) {
    vec3 arc = (up - acos(sqrt(low))) / 0.013;
    light += exp(-0.5 * arc * arc) * 0.5 * (1.0 - smoothstep(0.6, 1.5, side));
  }
  vec3 height = ice * ice - cosUp * cosUp;
  if (sunUp > 0.0 && height.b < 1.0) {
    vec3 arc = (up - asin(sqrt(height))) / 0.011;
    light += exp(-0.5 * arc * arc) * 0.42 * (1.0 - smoothstep(0.5, 1.4, side));
  }
  return light * frame.highShape.y;
}

// Droplets of the same size at a thin rim: every size has its corona at another
// angle, and together they shimmer like mother-of-pearl.
vec3 iridescence(float away, float size) {
  float x = away * mix(16.0, 44.0, size);
  vec3 bands = 0.5 + 0.5 * cos(2.0 * PI * (x * vec3(0.80, 0.98, 1.22) - vec3(0.0, 0.05, 0.1)));
  return mix(vec3(1.0), bands * 1.9, 0.55 * smoothstep(0.08, 0.17, away) * smoothstep(0.55, 0.2, away));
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

  // The pattern moves on in every frame, or it would stay as a grid at the rims.
  float jitter = interleaved(cell + 5.588238 * float(n % 64));
  float cosine = dot(d, frame.light.xyz);
  vec3 dropletPhase = phaseOf(kDroplets, cosine);
  // In the light of the moon eyes hardly see colors: halos and bows are pale.
  float colors = smoothstep(0.002, 0.3, frame.light.w);
  vec3 icePhase = mix(vec3(henyeyGreenstein(cosine, 0.75)), phaseOf(kIce, cosine), 0.6 * frame.highShape.z);
  icePhase += flatCrystals(d) * mix(0.06, 1.0, colors);
  vec3 rainPhase = phaseOf(kRain, cosine);
  icePhase = mix(mix(vec3(henyeyGreenstein(cosine, 0.75)), vec3(luminance(icePhase)), 0.35), icePhase, colors);
  rainPhase = mix(mix(vec3(0.25 / PI), vec3(luminance(rainPhase)), 0.25), rainPhase, colors);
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
  float lastDepth = -1.0;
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
    if (inHigh) dt = min(dt, min(frame.high.y / slope / 26.0, 0.3 + 0.015 * t));
    // Every ray has to reach the highest layer. One that ran out of steps would
    // leave high clouds only in a circle overhead, with a sharp edge.
    dt *= (1.0 + 0.5 * frame.rough.z) * (1.0 + 5.0 * smoothstep(0.55, 1.0, float(i) / float(most)));
    if (first) {
      t += dt * jitter;
      first = false;
      h = heightAt(kEye, d.y, t);
    }
    if (t >= end) break;
    bool toBase = false;
    if (inRain && frame.rough.z > 0.5) {
      // A large step in the rain ends at the cloud, not somewhere in it: the
      // dark base would be left out.
      float way = max(wayUpTo(kEye, d.y, lowBase + 0.0005) - t, 0.001);
      toBase = way < dt;
      dt = min(dt, way);
    }
    vec3 p = d * t;
    vec4 low = inLow ? lowAround(p, h) : inRain ? lowAt(p.xz) : vec4(0.0);
    vec4 high = inMid || inHigh || inRain ? highAt(p.xz, inMid ? frame.since.zw : inHigh ? frame.rough.xy : frame.since.xy) : vec4(0.0);
    float inside = 0.0, midInside = 0.0;
    float water = 0.0, rain = 0.0, ice = 0.0;
    float detail = 1.0 - smoothstep(25.0, 70.0, t);
    if (inLow) water = lowDensity(p, h, low, max(detail, 0.001), inside);
    float thin = inLow ? thinPlace : 0.0;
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
      // For rain the map alone tells enough when it has to be fast.
      if (water > 0.0 || (inRain && frame.rough.z < 0.5)) {
        // Behind much cloud, and where there is hardly any, every second step
        // uses the depth of the one before.
        bool again = lastDepth >= 0.0 && (rest < 0.3 || extinction * dt * rest < 0.004);
        depth = again ? lastDepth : depthToLight(p, h, frame.rough.z > 0.5 ? fract(jitter + 0.61803399 * float(i)) : 0.5 + 0.5 * jitter);
        lastDepth = again ? -1.0 : depth;
      }
      vec3 source = vec3(0.0);
      if (water > 0.0) {
        vec3 shine = cloudLight(depth, dropletPhase, cosine);
        float rim = inMid ? smoothstep(2.0, 0.3, depth) * smoothstep(0.75, 0.15, midInside) * colors : 0.0;
        if (rim > 0.0 && cosine > 0.8) {
          float size = textureLod(shapeNoise, (p + vec3(frame.midMoved.x, 0.0, frame.midMoved.y)) / 6.1, 0.0).a;
          shine *= mix(vec3(1.0), iridescence(acos(min(cosine, 1.0)), saturate(size * 1.6 - 0.3 + 0.3 * midInside)), rim);
        }
        source += water * shine;
      }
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
                                         low.z * smoothstep(1.0, 2.6, frame.lowShape.y) * (1.0 - 0.75 * thin)) : 0.0;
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
    // Nothing here: larger steps. The sheet of the fibers is seldom, but thicker
    // than two of them.
    bool empty = extinction <= 1e-4 && !inRain && (!inLow || (low.x < 0.02 && low.z < 0.02)) &&
                 (!inMid || (high.x < 0.02 && frame.rare.y <= 0.0));
    t += dt * (empty ? (inHigh ? 2.0 : 3.0) : 1.0);
    if (toBase) first = true;
  }

  float mean = weights > 1e-4 ? distances / weights : end;
  if (weights > 1e-4) {
    vec3 airRest;
    vec3 inFront = throughAir(d, 0.0, mean, frame.rough.z > 0.5 ? 5 : 10, airRest);
    light = light * airRest + inFront * (1.0 - rest);
  }

  // Crystals too few to be seen as a cloud: halos and arcs go on in the blue gaps.
  if (d.y > 0.02 && frame.light.y > -0.05) {
    float damp = saturate(2.0 * frame.high.z + 2.0 * frame.high.w) * (0.35 + 0.65 * frame.highShape.z);
    vec2 p = d.xz / d.y * frame.high.x + frame.highMoved.xy;
    float patchy = 0.75 + 0.25 * sin(p.x / 9.0 + 1.6 * sin(p.y / 13.0));
    float few = 0.03 * damp * patchy / max(d.y, 0.25) * smoothstep(0.02, 0.15, d.y);
    light += rest * few * icePhase * lightAt(frame.high.x, frame.light.y) * frame.light.w * lightAt(kEye, d.y);
  }

  // Air in the shadow of clouds does not glow. That part is taken away again.
  float reach = min(min(mean, ground > 0.0 ? ground : 1e3), 70.0);
  if (frame.light.y > 0.015) {
    vec3 missing = vec3(0.0), airRest = vec3(1.0);
    int count = frame.rough.z > 0.5 ? 7 : 14;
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
