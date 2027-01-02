#version 450
#extension GL_GOOGLE_include_directive : require
#include "frame.glsl"
layout(set = 1, binding = 0) uniform sampler2D transmittance;
#define TRANSMITTANCE transmittance
#include "air.glsl"
// Hillaire 2020, 5.5: what is scattered twice is computed, and all further
// times are a geometric series of it.
layout(location = 0) in vec2 inNdc;
layout(location = 0) out vec4 outColor;

void main() {
  vec2 place = (gl_FragCoord.xy - 0.5) / 31.0;
  float mu = place.x * 2.0 - 1.0;
  float h = clamp(place.y * place.y * kAirTop, 0.001, kAirTop - 0.01);
  vec3 light = vec3(sqrt(max(1.0 - mu * mu, 0.0)), mu, 0.0);
  vec3 second = vec3(0.0), again = vec3(0.0);
  const int directions = 64, steps = 20;
  const float albedo = 0.2;
  for (int i = 0; i < directions; i++) {
    float up = 1.0 - (2.0 * float(i) + 1.0) / float(directions);
    float turn = float(i) * 2.399963;
    vec3 d = vec3(cos(turn) * sqrt(1.0 - up * up), up, sin(turn) * sqrt(1.0 - up * up));
    float ground = wayToGround(h, d.y);
    float way = ground > 0.0 ? ground : wayUpTo(h, d.y, kAirTop);
    vec3 rest = vec3(1.0);
    float dt = way / float(steps), c = dot(d, light);
    for (int k = 0; k < steps; k++) {
      float t = (float(k) + 0.5) * dt;
      float hk = heightAt(h, d.y, t);
      float uk = ((kGround + h) * mu + t * c) / (kGround + hk);
      Air a = airAt(hk);
      vec3 scattering = a.rayleigh + a.haze;
      vec3 through = exp(-a.extinction * dt);
      vec3 part = rest * (1.0 - through) / max(a.extinction, vec3(1e-7));
      second += part * scattering * lightAt(hk, uk) / (4.0 * PI);
      again += part * scattering;
      rest *= through;
    }
    if (ground > 0.0) {
      float uk = ((kGround + h) * mu + way * c) / kGround;
      second += rest * lightAt(0.0, uk) * max(uk, 0.0) * albedo / PI;
    }
  }
  second /= float(directions);
  again /= float(directions);
  outColor = vec4(second / (1.0 - again), 1.0);
}
