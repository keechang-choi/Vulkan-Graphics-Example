// Noise that repeats after `period` cells
vec3 cellHash(vec3 p, float period) {
  p = mod(p, period);
  uvec3 q = uvec3(p) * uvec3(1597334673u, 3812015801u, 2798796415u);
  uint n = q.x ^ q.y ^ q.z;
  uvec3 r = n * uvec3(1597334673u, 3812015801u, 2798796415u);
  r ^= r >> 15u;
  r *= 2246822519u;
  r ^= r >> 13u;
  return vec3(r) / 4294967295.0;
}
// 1 in the middle of round cells, 0 between them
float worley(vec3 p, float period) {
  p *= period;
  vec3 cell = floor(p), f = p - cell;
  float nearest = 1.0;
  for (int z = -1; z <= 1; z++)
    for (int y = -1; y <= 1; y++)
      for (int x = -1; x <= 1; x++) {
        vec3 o = vec3(x, y, z);
        vec3 d = o + cellHash(cell + o, period) - f;
        nearest = min(nearest, dot(d, d));
      }
  return 1.0 - sqrt(nearest);
}
float gradientNoise(vec3 p, float period) {
  p *= period;
  vec3 cell = floor(p), f = p - cell;
  vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  float v[8];
  for (int i = 0; i < 8; i++) {
    vec3 o = vec3(i & 1, (i >> 1) & 1, (i >> 2) & 1);
    v[i] = dot(cellHash(cell + o, period) * 2.0 - 1.0, f - o);
  }
  vec4 a = mix(vec4(v[0], v[2], v[4], v[6]), vec4(v[1], v[3], v[5], v[7]), u.x);
  vec2 b = mix(a.xz, a.yw, u.y);
  return mix(b.x, b.y, u.z);
}
float worleySum(vec3 p, float period) {
  return worley(p, period) * 0.625 + worley(p, period * 2.0) * 0.25 +
         worley(p, period * 4.0) * 0.125;
}
