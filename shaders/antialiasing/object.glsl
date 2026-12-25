#include "frame.glsl"
#include "../common/tonemap.glsl"
#ifndef PER
#define PER
#endif
layout(location = 0) PER in vec3 inWorld;
layout(location = 1) PER in vec3 inNormal;
layout(location = 2) PER in vec2 inUv;
layout(location = 3) PER in float inAlpha;
layout(location = 4) flat in uint inObject;
layout(location = 5) PER in vec4 inNow;
layout(location = 6) PER in vec4 inBefore;

// Average of a pattern of stripes of 0 and 1 (each half as wide as the period)
// over a pixel that is w periods wide
float stripes(float x, float w) {
  w = max(w, 1e-4);
  // The integral of the stripes is known, so the average is exact.
  vec2 e = vec2(x + 0.5 * w, x - 0.5 * w);
  vec2 sum = 0.5 * floor(e) + max(fract(e) - 0.5, 0.0);
  return (sum.x - sum.y) / w;
}

// A fence of wires. Returns how much of the pixel they cover.
float fence(vec2 uv, vec2 cells) {
  vec2 q = uv * cells;
  vec2 along = vec2(q.x + q.y, q.x - q.y);
  vec2 d = abs(fract(along) - 0.5);
  const float wire = 0.07;
  float inside = max(d.x, d.y) - (0.5 - wire);
  float width = max(max(fwidth(along.x), fwidth(along.y)), 1e-4);
  if ((pass.flags & kCoverage) == 0) return inside > 0.0 ? 1.0 : 0.0;
  // Far away, the average over many wires
  float average = 1.0 - (1.0 - 2.0 * wire) * (1.0 - 2.0 * wire);
  return mix(clamp(inside / width + 0.5, 0.0, 1.0), average, smoothstep(0.25, 0.8, width));
}

vec4 shadeObject() {
  Object object = objects[inObject];
  bool prefilter = (pass.flags & kPrefilter) != 0;
  vec3 v = normalize(cameraPosition() - inWorld);
  vec3 n = normalize(inNormal);
  vec3 color = object.color.rgb;
  float alpha = inAlpha, roughness = object.material.x;

  if (object.pattern == kHair) {
    vec3 t = n, h = normalize(v + kSunDirection);
    float tl = dot(t, kSunDirection), th = dot(t, h);
    color *= mix(0.35, 1.0, inUv.y);
    return vec4(color * (sqrt(max(1.0 - tl * tl, 0.0)) * kSunColor * 0.8 + ambientLight(-t)) +
                0.12 * pow(sqrt(max(1.0 - th * th, 0.0)), 60.0), alpha);
  }
  if (dot(n, v) < 0.0) n = -n;
  if (object.pattern == kChecker) {
    vec2 p = inWorld.xz;
    vec2 w = prefilter ? fwidth(p) : vec2(0.0);
    vec2 s = 2.0 * vec2(stripes(p.x, w.x), stripes(p.y, w.y)) - 1.0;
    color *= mix(0.25, 1.0, 0.5 + 0.5 * s.x * s.y);
  } else if (object.pattern == kTextured) {
    color *= pow(textureLod(foxTexture, inUv, 0.0).rgb, vec3(2.2));
  } else if (object.pattern == kStar) {
    // A Siemens star: towards the middle its rays get thinner than any pixel.
    vec2 p = inUv * 2.0 - 1.0;
    float r = length(p);
    float turns = atan(p.y, p.x) / (2.0 * PI) * 48.0;
    float w = prefilter ? 48.0 / (2.0 * PI) * max(length(dFdx(p)), length(dFdy(p))) / max(r, 1e-4) : 0.0;
    float edge = clamp((0.94 - r) / max(fwidth(r), 1e-4) + 0.5, 0.0, 1.0);
    if (!prefilter) edge = step(r, 0.94);
    color = mix(vec3(0.8), vec3(mix(0.02, 0.8, stripes(turns, w))), edge);
  } else if (object.pattern == kFence) {
    alpha = fence(inUv, object.material.zw);
    if (alpha <= 0.0) discard;
  } else if (object.pattern == kBumpy) {
    // Hammered metal: dents that are smaller than a pixel when far away
    vec3 a = normalize(cross(n, vec3(0.0, 1.0, 0.01))), b = cross(n, a);
    vec2 q = inUv * object.material.zw;
    n = normalize(n + 0.35 * (a * cos(q.x) + b * cos(q.y)));
    if (prefilter) {
      // How much the normal changes within a pixel, as additional roughness
      // (Kaplanyan et al. 2016, Tokuyoshi and Kaplanyan 2019)
      vec3 dx = dFdx(n), dy = dFdy(n);
      // A step of d over the pixel has a variance of d * d / 12, half of it for
      // each direction of the surface.
      float variance = (dot(dx, dx) + dot(dy, dy)) / 24.0;
      float a2 = pow(roughness, 4.0) + min(2.0 * variance, 0.18);
      roughness = pow(a2, 0.25);
    }
  }
  float metallic = object.material.y;
  float glint = sunGlint(n, v, roughness);
  float f = fresnel(max(dot(n, v), 0.0));
  vec3 light = max(dot(n, kSunDirection), 0.0) * kSunColor + ambientLight(n);
  vec3 diffuse = color * light + 0.04 * glint * kSunColor;
  vec3 metal = mix(color, vec3(1.0), f) * (skyColor(reflect(-v, n)) + glint * kSunColor);
  color = mix(diffuse, metal, metallic);
  if (object.color.a > 1.0) color = object.color.rgb * object.color.a;  // glows
  return vec4(color, alpha);
}

vec4 finish(vec4 c) {
  if ((pass.flags & kShowPartial) != 0) {
    int samples = int(pass.flags >> 8);
    float gray = dot(toneMap(c.rgb), vec3(0.2, 0.7, 0.1));
    bool partial = bitCount(gl_SampleMaskIn[0]) < samples;
    return vec4(partial ? vec3(1.0, 0.1, 0.02) : vec3(0.35 * gray), c.a);
  }
  return (pass.flags & kHdr) != 0 ? c : vec4(toneMap(c.rgb), c.a);
}
