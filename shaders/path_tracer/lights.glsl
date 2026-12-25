// Choosing points on the lights, and the sky as a light.
layout(set = 0, binding = 8) uniform sampler2D environmentMap;
// For each texel of a smaller version of the sky: the sums that are needed to
// choose texels as often as they are bright. First the rows, then the columns.
layout(std430, set = 0, binding = 9) readonly buffer EnvironmentTable { float environmentTable[]; };
layout(std430, set = 0, binding = 10) readonly buffer Lights { Light lights[]; };

// World up is -y.
vec2 directionToUv(vec3 d) {
  float u = atan(d.z, d.x) / (2.0 * PI) + 0.5 + frame.environment.y;
  return vec2(fract(u), acos(clamp(-d.y, -1.0, 1.0)) / PI);
}

vec3 uvToDirection(vec2 uv) {
  float phi = (uv.x - 0.5 - frame.environment.y) * 2.0 * PI;
  float theta = uv.y * PI;
  return vec3(sin(theta) * cos(phi), -cos(theta), sin(theta) * sin(phi));
}

vec3 environmentLight(vec3 d) {
  return textureLod(environmentMap, directionToUv(d), 0.0).rgb * frame.environment.x;
}

float environmentPdf(vec3 d) {
  uvec2 size = frame.environmentSize.xy;
  vec2 uv = directionToUv(d);
  uvec2 texel = min(uvec2(uv * vec2(size)), size - 1);
  uint row = size.y + 1 + texel.y * (size.x + 1);
  float py = environmentTable[texel.y + 1] - environmentTable[texel.y];
  float px = environmentTable[row + texel.x + 1] - environmentTable[row + texel.x];
  float sinTheta = sin(uv.y * PI);
  // Per texel, then per area of the picture, then per solid angle
  return px * py * float(size.x * size.y) / max(2.0 * PI * PI * sinTheta, 1e-6);
}

// The last entry that is not above u, and how far u is on the way to the next
float searchTable(uint first, uint count, float u) {
  uint low = 0, high = count;
  while (high - low > 1) {
    uint middle = (low + high) / 2;
    if (environmentTable[first + middle] <= u) low = middle; else high = middle;
  }
  float a = environmentTable[first + low], b = environmentTable[first + low + 1];
  return float(low) + clamp((u - a) / max(b - a, 1e-12), 0.0, 0.9999);
}

vec3 sampleEnvironment(vec2 u) {
  uvec2 size = frame.environmentSize.xy;
  float y = searchTable(0, size.y, u.x);
  float x = searchTable(size.y + 1 + uint(y) * (size.x + 1), size.x, u.y);
  return uvToDirection(vec2(x, y) / vec2(size));
}

// Density per solid angle of hitting this point of a light, if its points are
// chosen evenly and all lights equally often
float lightPdf(int light, vec3 from, vec3 point, vec3 direction) {
  float cosine = max(-dot(direction, lights[light].normal.xyz), 0.0);
  if (cosine <= 0.0) return 0.0;
  vec3 d = point - from;
  return dot(d, d) / (cosine * lights[light].corner.w * float(frame.frame.w));
}
