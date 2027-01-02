#include "../common/tonemap.glsl"
#include "frame.glsl"
#include "clouds.glsl"
// Sky, sun, moon, stars and hills behind the clouds; brightness of the picture
layout(set = 1, binding = 7) uniform sampler2D skyView;
layout(set = 1, binding = 8) uniform sampler2D cloudPicture;
layout(location = 0) in vec2 inNdc;
layout(location = 0) out vec4 outColor;

vec3 skyAt(vec3 d) {
  return textureLod(skyView, (skyPlace(d) * vec2(255.0, 191.0) + 0.5) / vec2(256.0, 192.0), 0.0).rgb;
}

// A disc as the air bends it: flat at the horizon. Returns 0 at the rim, 1 in
// the middle, negative outside
float discAt(vec3 d, vec3 to, float realUp, float radius) {
  float up = asin(clamp(d.y, -1.0, 1.0));
  up -= refraction(up);
  vec2 a = normalize(d.xz + 1e-7), b = normalize(to.xz + 1e-7);
  float side = atan(a.x * b.y - a.y * b.x, dot(a, b)) * cos(realUp);
  float r = length(vec2(side, up - realUp)) / radius;
  return 1.0 - r;
}

vec3 starsAt(vec3 d) {
  vec3 q = abs(d);
  float side = max(q.x, max(q.y, q.z));
  vec3 c = d / side * 130.0, cell = floor(c);
  vec3 r = hash33(cell + 300.0);
  float bright = pow(r.x, 60.0) * 0.02;
  float size = length(c - cell - 0.5 - (r - 0.5) * 0.4);
  return mix(vec3(1.0, 0.75, 0.55), vec3(0.65, 0.8, 1.0), r.y) * bright * smoothstep(0.35, 0.0, size);
}

// Height of the hills as an angle, by direction
float ridge(vec2 a, float turn, float rough) {
  float x = atan(a.x, a.y) + turn, sum = 0.0;
  sum += sin(x * 3.0 + 1.3) + 0.6 * sin(x * 7.0 + 4.1) + 0.4 * sin(x * 13.0 + 0.7);
  // Not smaller than this: bumps of about a pixel would look like a saw.
  sum += rough * 0.3 * sin(x * 29.0 + 1.6 * sin(x * 11.0));
  return sum * 0.3;
}

// An airplane far above and its trail: droplets of the exhaust freeze. In dry
// air they are gone after a few kilometers, in damp air they spread for long.
vec3 withPlane(vec3 color, vec3 d, vec3 through) {
  if (frame.trail.y <= 0.0 || d.y < 0.02) return color;
  float h = frame.trail.x, t = wayUpTo(kEye, d.y, h);
  vec2 p = d.xz * t, o = p - frame.plane.xy, way = frame.plane.zw;
  float ahead = dot(o, way), side = dot(o, vec2(-way.y, way.x)), behind = -ahead;
  if (abs(side) > 4.0) return color;
  float pixel = t * 2.0 * frame.lens.y / frame.window.y;  // km
  if (behind > 0.17) {
    float b = behind - 0.17;
    vec2 air = p + frame.highMoved.xy;
    float old = smoothstep(2.0, 30.0, b);
    vec4 n = textureLod(shapeNoise, vec3(air.x, 3.0, air.y) / 5.7, 0.0);
    vec4 finer = textureLod(shapeNoise, vec3(air.x, 1.0, air.y) / 1.9, 0.0);
    float wide = 0.022 + 0.030 * pow(b, 0.62);
    float off = side + (n.a - 0.5) * 2.4 * wide * old + 0.35 * old * sin(b / 9.0 + frame.trail.w * 0.02);
    // The wind is not the same everywhere: with time it bends the line.
    float along = dot(air, way), bent = smoothstep(3.0, 45.0, b);
    off += bent * (1.1 * sin(along / 11.0 + 0.8 * sin(along / 23.0)) + 0.4 * sin(along / 4.7 + 1.0));
    // Two engines, two threads that soon become one
    float apart = 0.035 * exp(-b * 0.35);
    float soft = sqrt(wide * wide * mix(0.35, 1.0, smoothstep(0.0, 3.0, b)) + 0.4 * pixel * pixel);
    float across = exp(-(off - apart) * (off - apart) / (soft * soft)) + exp(-(off + apart) * (off + apart) / (soft * soft));
    float puffs = mix(1.0, smoothstep(0.25, 0.7, 0.55 * n.b + 0.45 * finer.a), 0.25 + 0.65 * old);
    float amount = 1.1 * across * (wide / soft) * puffs * smoothstep(0.0, 0.25, b) * exp(-b / frame.trail.z) *
                   (1.0 - 0.45 * old);
    float cosine = dot(d, frame.light.xyz);
    vec3 lit = lightAt(h, frame.light.y) * frame.light.w * through *
                   (0.10 + 0.5 * henyeyGreenstein(cosine, 0.6)) +
               0.5 * texelFetch(ambientLight, ivec2(0, 0), 0).rgb;
    color = mix(color, lit + 0.35 * color, frame.trail.y * (1.0 - exp(-amount)));
  }
  // The airplane is drawn five times as large as it is.
  const float half1 = 0.16;
  float u = ahead / half1, v = abs(side) / half1, a = max(pixel / half1, 0.02);
  if (abs(u) < 1.6 && v < 1.6) {
    float body = smoothstep(a, -a, v - 0.10 * sqrt(max(1.0 - pow(abs(u), 5.0), 0.0))) * step(abs(u), 1.0);
    float wing = smoothstep(a, -a, u - 0.30 + 0.62 * v) * smoothstep(-a, a, u + 0.10 + 0.36 * v) * smoothstep(a, -a, v - 0.98);
    float tail = smoothstep(a, -a, u + 0.66 + 0.55 * v) * smoothstep(-a, a, u + 0.90 + 0.25 * v) * smoothstep(a, -a, v - 0.38);
    float shape = max(body, max(wing, tail)) * frame.trail.y;
    vec3 dark = 0.30 * skyAt(d) + 0.003 * lightAt(h, frame.light.y) * frame.light.w * through;
    color = mix(color, dark, shape);
    float night = smoothstep(-0.05, -0.12, frame.sun.y);
    float blink = smoothstep(0.93, 1.0, sin(frame.trail.w * 5.0));
    color += night * 0.004 * (vec3(1.0, 0.25, 0.2) * blink * exp(-40.0 * (u * u + v * v)) +
                              vec3(0.9, 1.0, 0.9) * exp(-60.0 * (u * u + (v - 0.95) * (v - 0.95))));
  }
  return color;
}

// Where a lightning goes, as an angle to the side
float jagged(float y, float seed) {
  float sum = 0.0, wide = 1.0, often = 5.0;
  for (int i = 0; i < 6; i++) {
    float x = y * often + seed * 7.3 + float(i) * 3.1, c = floor(x);
    sum += wide * (mix(hash12(vec2(c, seed)), hash12(vec2(c + 1.0, seed)), x - c) - 0.5);
    wide *= 0.52;
    often *= 2.1;
  }
  return sum;
}
vec3 withLightning(vec3 color, vec3 d, vec4 clouds, float bright) {
  if (frame.flash.z <= 0.0) return color;
  float up = asin(clamp(d.y, -1.0, 1.0));
  float side = atan(d.x, d.z) - frame.flash.x;
  side -= 2.0 * PI * floor(side / (2.0 * PI) + 0.5);
  float seed = frame.flash.w, top = frame.flash.y;
  // From within the clouds, brightest close to it
  float away = length(vec2(side * 0.8, max(up - top, 0.0) * 0.9 + max(top - up, 0.0) * 1.6));
  float thick = 0.35 + 0.65 * smoothstep(0.0, 1.0, luminance(clouds.rgb) / (bright + 1e-9));
  vec3 violet = vec3(0.80, 0.84, 1.0);
  color += frame.flash.z * bright * violet * (1.0 - clouds.a) * thick * (6.0 * exp(-away * 6.0) + 1.0 * exp(-away * 1.8));
  // Only out of a cloud
  vec3 place = placeOf(vec3(sin(frame.flash.x) * cos(top), sin(top), cos(frame.flash.x) * cos(top)), frame.view, frame.lens);
  float covered = place.z > 0.5 ? 1.0 - textureLod(cloudPicture, clamp(place.xy, vec2(0.0), vec2(1.0)), 0.0).a : 0.0;
  if (up < top && covered > 0.5 && hash12(vec2(seed, 3.0)) > 0.35) {
    float y = (top - up) / top, pixel = max(2.0 * frame.lens.y / frame.window.y, 2e-4);
    float path = 0.20 * top * 3.0 * (jagged(y, seed) - jagged(0.0, seed));
    float x = abs(side - path);
    float bolt = exp(-x * x / (pixel * pixel * 0.9)) + 0.05 * exp(-x / 0.006);
    // One branch that ends in the air
    float from = 0.2 + 0.3 * hash12(vec2(seed, 9.0)), b = y - from;
    if (b > 0.0) {
      float turn = hash12(vec2(seed, 5.0)) > 0.5 ? 1.0 : -1.0;
      float path2 = 0.20 * top * 3.0 * (jagged(from, seed) - jagged(0.0, seed)) + turn * b * top * 0.8 +
                    0.08 * top * 3.0 * (jagged(b + 5.0, seed) - jagged(5.0, seed));
      float x2 = abs(side - path2);
      bolt += 0.45 * smoothstep(0.42, 0.1, b) * exp(-x2 * x2 / (pixel * pixel * 0.6));
    }
    color += frame.flash.z * bright * 40.0 * violet * bolt * smoothstep(0.0, 0.05, y);
  }
  return color;
}

void main() {
  vec2 uv = gl_FragCoord.xy / frame.window.xy;
  vec4 d4 = directionOf(uv, frame.view, frame.lens);
  vec3 d = d4.xyz;
  vec4 clouds = textureLod(cloudPicture, uv, 0.0);
  vec3 skyLight = texelFetch(ambientLight, ivec2(0, 0), 0).rgb;
  vec3 groundLight = texelFetch(ambientLight, ivec2(1, 0), 0).rgb;

  vec3 color = skyAt(d);
  vec3 through = lightAt(kEye, d.y);
  // Most pixels are far from the sun, and by day nobody sees the stars.
  float sunDisc = dot(d, frame.sun.xyz) > 0.999 ? discAt(d, frame.sun.xyz, frame.sun.w, 0.00465) : -1.0;
  if (sunDisc > -0.3 && d.y > -0.02) {
    // Darker at the rim: there the light comes from higher, colder layers.
    float m = sqrt(1.0 - (1.0 - saturate(sunDisc)) * (1.0 - saturate(sunDisc)));
    color += through * pow(vec3(max(m, 0.02)), vec3(0.4, 0.5, 0.65)) * smoothstep(-0.12, 0.12, sunDisc) * 14700.0;
  }
  if (frame.moon.w > 0.0) {
    // Six times as large as it is: in a wide view the real one is only a dot,
    // and people remember it large.
    const float radius = 0.028;
    vec3 m = frame.moon.xyz, side = normalize(vec3(m.z, 0.0, -m.x) + 1e-6);
    vec2 q = vec2(dot(d, side), dot(d, cross(side, m))) / radius;
    float r = dot(d, m) > 0.0 ? length(q) : 9.0;
    float soft = max(1.5 * frame.lens.y * 2.0 / frame.window.y / radius, 0.02);
    // The dark plains, roughly where they are
    float seas = 0.0;
    const vec4 plains[7] = vec4[7](vec4(-0.38, 0.42, 0.36, 1.0), vec4(0.18, 0.40, 0.23, 1.0), vec4(0.40, 0.16, 0.25, 0.95),
                                   vec4(0.72, 0.27, 0.14, 0.9), vec4(0.62, -0.10, 0.19, 0.7), vec4(-0.58, -0.02, 0.36, 0.85),
                                   vec4(-0.22, -0.38, 0.24, 0.75));
    vec2 rough = q + 0.05 * vec2(sin(q.y * 13.0 + 1.0) + sin(q.x * 21.0), sin(q.x * 15.0) + sin(q.y * 23.0 + 2.0));
    for (int i = 0; i < 7; i++)
      seas = max(seas, plains[i].w * smoothstep(1.25, 0.6, length(rough - plains[i].xy) / plains[i].z));
    float ray = 0.12 * exp(-24.0 * dot(q - vec2(-0.12, -0.72), q - vec2(-0.12, -0.72)));
    color += through * frame.moon.w * smoothstep(1.0 + soft, 1.0 - soft, r) * 1.1 * (0.95 - 0.5 * seas + ray);
  }
  if (frame.sun.y < 0.1) color += starsAt(d) * through;
  color = withPlane(color, d, through);
  color = max(color * clouds.a + clouds.rgb, vec3(0.0));
  color = withLightning(color, d, clouds, max(luminance(skyLight), 1e-4));

  // Glare: the eye and the lens spread the light of a visible sun.
  vec3 sunPlace = placeOf(frame.sun.xyz, frame.view, frame.lens);
  if (frame.sun.y > -0.01 && sunPlace.z > 0.5) {
    float open = 0.0;
    vec2 near = clamp(sunPlace.xy, vec2(0.0), vec2(1.0));
    float r = 0.004 / max(frame.lens.y, 0.1);
    for (int i = 0; i < 5; i++) {
      vec2 o = i == 0 ? vec2(0.0) : vec2(cos(float(i) * 1.571), sin(float(i) * 1.571)) * r;
      open += 0.2 * textureLod(cloudPicture, near + o * vec2(frame.window.y / frame.window.x, 1.0), 0.0).a;
    }
    float away = acos(clamp(dot(d, frame.sun.xyz), -1.0, 1.0));
    color += lightAt(kEye, frame.sun.y) * open *
             (0.0009 / (away * away + 0.0006) + 0.02 * exp(-away * 5.0));
  }

#ifndef SKY_ONLY
  // Only a quiet edge below the sky: three rows of hills, the far ones pale
  float up = asin(clamp(d.y, -1.0, 1.0));
  // The edge is as soft as a pixel is large, or it would show steps.
  float pixel = max(fwidth(up), 1e-5);
  if (up < 0.06) {
    vec2 a = normalize(d.xz + 1e-7);
    vec3 rows = vec3(0.010 + 0.009 * ridge(a, 0.0, 0.6), -0.001 + 0.007 * ridge(a, 2.1, 1.0),
                     -0.016 + 0.006 * ridge(a, 4.4, 1.6));
    vec3 far3 = vec3(42.0, 17.0, 6.0);
    float under = 1.0 - 0.6 * max(frame.low.w, frame.mid.z * (1.0 - frame.mid.w));
    for (int row = 0; row < 3; row++) {
      float edge = rows[row] - up;
      if (edge <= -pixel) continue;
      float distance1 = row == 2 ? min(far3.z, kEye / max(-d.y, 0.02)) : far3[row];
      vec3 p = d * distance1;
      // Woods and fields from above, only just different
      float near = smoothstep(8.0, 1.0, distance1);
      float fields = 0.0;
      if (near > 0.0) {
        float wide = textureLod(shapeNoise, vec3(p.x, 1.3, p.z) / 7.3 + 0.2, 0.0).a;
        float small = textureLod(shapeNoise, vec3(p.z, 0.9, -p.x) / 2.9 + 0.6, 0.0).a;
        fields = 4.0 * (wide - 0.5) + 2.0 * (small - 0.5);
      }
      vec3 albedo = vec3(0.030, 0.033, 0.028) * (1.0 + 0.28 * near * fields);
      vec3 direct = lightAt(kEye, frame.light.y) * frame.light.w * max(frame.light.y + 0.05, 0.0) *
                    mix(0.5, 1.0, shadowAt(p, 0.0));
      vec3 rest;
      vec3 air = throughAir(d, 0.0, distance1, 8, rest);
      vec3 hills = albedo * (direct / PI + skyLight * under) * rest + air * under;
      if (frame.rare.w > 0.0) {
        // Fog collects between the hills in calm, clear nights.
        float x = atan(a.x, a.y), slow = frame.shear.w * 2e-4;
        float level = 0.0045 + 0.0022 * sin(x * 9.0 + 2.0 * float(row) + slow) + 0.0012 * sin(x * 23.0 - 1.4 * slow + float(row));
        float fog = smoothstep(level - 0.002, level + 0.006, edge) * (row == 2 ? 0.7 * smoothstep(0.030, 0.008, edge) : 1.0);
        // Not in every valley
        fog *= smoothstep(-0.5, 0.7, sin(x * 5.0 + 1.9 * float(row)) + 0.6 * sin(x * 14.0 + float(row) - slow));
        vec3 white = 0.7 * skyLight + 0.07 * lightAt(kEye, frame.light.y) * frame.light.w;
        hills = mix(hills, white * rest + air * under, 0.75 * frame.rare.w * fog);
      }
      color = mix(color, hills, smoothstep(-pixel, pixel, edge));
    }
  }
#endif

  // The eye gets used to the brightness, but not completely.
  float bright = luminance(skyLight) + 0.35 * luminance(groundLight);
  float exposure = frame.highShape.w * 0.5 / pow(max(bright, 2.5e-6), 0.8);
  exposure *= mix(0.42, 1.0, smoothstep(0.0, 0.02, bright)) ;
  // Bright clouds all over the sky: the pupil gets smaller.
  exposure *= 1.0 - 0.3 * saturate(frame.mid.z * frame.mid.w + 0.6 * frame.high.w);
  color = encode(toneMap(color * exposure));
  color += (hash12(gl_FragCoord.xy + frame.steps.y) - 0.5) / 255.0;
  outColor = vec4(color * d4.w, 1.0);
}
