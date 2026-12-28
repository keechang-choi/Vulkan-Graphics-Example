#version 450
#extension GL_GOOGLE_include_directive : require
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
  sum += rough * (0.3 * sin(x * 31.0) + 0.17 * sin(x * 67.0 + 2.0) + 0.1 * sin(x * 149.0 + 1.0) + 0.05 * sin(x * 311.0));
  return sum * 0.3;
}

void main() {
  vec2 uv = gl_FragCoord.xy / frame.size.xy;
  vec4 d4 = directionOf(uv, frame.view, frame.lens);
  vec3 d = d4.xyz;
  vec4 clouds = textureLod(cloudPicture, uv, 0.0);
  vec3 skyLight = texelFetch(ambientLight, ivec2(0, 0), 0).rgb;
  vec3 groundLight = texelFetch(ambientLight, ivec2(1, 0), 0).rgb;

  vec3 color = skyAt(d);
  vec3 through = lightAt(kEye, d.y);
  float sunDisc = discAt(d, frame.sun.xyz, frame.sun.w, 0.00465);
  if (sunDisc > -0.3 && d.y > -0.02) {
    // Darker at the rim: there the light comes from higher, colder layers.
    float m = sqrt(1.0 - (1.0 - saturate(sunDisc)) * (1.0 - saturate(sunDisc)));
    color += through * pow(vec3(max(m, 0.02)), vec3(0.4, 0.5, 0.65)) * smoothstep(-0.12, 0.12, sunDisc) * 14700.0;
  }
  if (frame.moon.w > 0.0) {
    float moonDisc = discAt(d, frame.moon.xyz, asin(clamp(frame.moon.y, -1.0, 1.0)), 0.0065);
    float spots = 0.75 + 0.35 * sin(d.x * 700.0) * sin(d.z * 900.0 + 1.0);
    color += through * frame.moon.w * smoothstep(-0.1, 0.1, moonDisc) * 60.0 * spots;
  }
  color += starsAt(d) * through;
  color = max(color * clouds.a + clouds.rgb, vec3(0.0));

  // Glare: the eye and the lens spread the light of a visible sun.
  vec3 sunPlace = placeOf(frame.sun.xyz, frame.view, frame.lens);
  if (frame.sun.y > -0.01 && sunPlace.z > 0.5) {
    float open = 0.0;
    vec2 near = clamp(sunPlace.xy, vec2(0.0), vec2(1.0));
    float r = 0.004 / max(frame.lens.y, 0.1);
    for (int i = 0; i < 5; i++) {
      vec2 o = i == 0 ? vec2(0.0) : vec2(cos(float(i) * 1.571), sin(float(i) * 1.571)) * r;
      open += 0.2 * textureLod(cloudPicture, near + o * vec2(frame.size.y / frame.size.x, 1.0), 0.0).a;
    }
    float away = acos(clamp(dot(d, frame.sun.xyz), -1.0, 1.0));
    color += lightAt(kEye, frame.sun.y) * open *
             (0.0009 / (away * away + 0.0006) + 0.02 * exp(-away * 5.0));
  }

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
      const vec3 albedo = vec3(0.030, 0.033, 0.028);
      vec3 direct = lightAt(kEye, frame.light.y) * frame.light.w * max(frame.light.y + 0.05, 0.0) *
                    mix(0.5, 1.0, shadowAt(p, 0.0));
      vec3 rest;
      vec3 air = throughAir(d, 0.0, distance1, 8, rest);
      vec3 hills = albedo * (direct / PI + skyLight * under) * rest + air * under;
      color = mix(color, hills, smoothstep(-pixel, pixel, edge));
    }
  }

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
