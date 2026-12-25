#version 450
// Step 7: temporal antialiasing. Every frame looks at another place inside of
// the pixels. The average over frames is as good as many samples per pixel, if
// one finds out where everything was before. The same idea as resolve.comp of
// the path tracer.
layout(set = 0, binding = 0) uniform sampler2D image;
layout(set = 0, binding = 1) uniform sampler2D before;  // linear filter
layout(set = 0, binding = 2) uniform sampler2D motionImage;
layout(set = 0, binding = 3) uniform sampler2D depthImage;
layout(push_constant) uniform Pass {
  uint first;      // there is no history yet
  uint useMotion;
  uint useClamp;
  float weight;    // of the new frame
} pass;
layout(location = 0) out vec4 outColor;
layout(location = 1) out vec4 outHistory;

// Brightness and two colors: boxes around colors are smaller like this.
vec3 toYCoCg(vec3 c) {
  return vec3(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * c.r - 0.5 * c.b, -0.25 * c.r + 0.5 * c.g - 0.25 * c.b);
}
vec3 toRgb(vec3 c) { return vec3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z); }

// Catmull-Rom: reading between pixels again and again with the usual linear
// filter would blur the history a little more in every frame. 5 reads instead
// of 16, because the hardware can do 4 at once (Jimenez 2016).
vec3 readHistory(vec2 uv, vec2 size) {
  vec2 p = uv * size, middle = floor(p - 0.5) + 0.5, f = p - middle;
  vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f)), w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f)), w3 = f * f * (-0.5 + 0.5 * f);
  vec2 w12 = w1 + w2, p12 = (middle + w2 / w12) / size;
  vec2 p0 = (middle - 1.0) / size, p3 = (middle + 2.0) / size;
  vec4 sum = vec4(0.0);
  sum += vec4(textureLod(before, vec2(p12.x, p0.y), 0.0).rgb, 1.0) * w12.x * w0.y;
  sum += vec4(textureLod(before, vec2(p0.x, p12.y), 0.0).rgb, 1.0) * w0.x * w12.y;
  sum += vec4(textureLod(before, p12, 0.0).rgb, 1.0) * w12.x * w12.y;
  sum += vec4(textureLod(before, vec2(p3.x, p12.y), 0.0).rgb, 1.0) * w3.x * w12.y;
  sum += vec4(textureLod(before, vec2(p12.x, p3.y), 0.0).rgb, 1.0) * w12.x * w3.y;
  return max(sum.rgb / sum.a, 0.0);
}

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy), last = textureSize(image, 0) - 1;
  vec2 size = vec2(last + 1);
  vec3 now = texelFetch(image, p, 0).rgb;
  // The colors around here, and the nearest thing: edges belong to it.
  vec3 sum = vec3(0.0), squares = vec3(0.0);
  ivec2 nearest = p;
  float depth = 2.0;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      ivec2 q = clamp(p + ivec2(x, y), ivec2(0), last);
      vec3 c = toYCoCg(texelFetch(image, q, 0).rgb);
      sum += c;
      squares += c * c;
      float d = texelFetch(depthImage, q, 0).r;
      if (d < depth) { depth = d; nearest = q; }
    }
  }
  vec2 uv = gl_FragCoord.xy / size;
  if (pass.useMotion == 1) uv -= texelFetch(motionImage, nearest, 0).rg;
  vec3 color = now;
  if (pass.first == 0 && all(greaterThan(uv, vec2(0.0))) && all(lessThan(uv, vec2(1.0)))) {
    vec3 history = readHistory(uv, size);
    if (pass.useClamp == 1) {
      // Something that is not around here now is a ghost of the past. Moves it
      // towards the average until it is within the usual spread.
      vec3 mean = sum / 9.0, spread = 1.25 * sqrt(max(squares / 9.0 - mean * mean, 0.0)) + 1e-4;
      vec3 away = toYCoCg(history) - mean;
      vec3 much = abs(away) / spread;
      history = toRgb(mean + away / max(max(much.x, max(much.y, much.z)), 1.0));
    }
    color = mix(history, now, pass.weight);
  }
  outColor = outHistory = vec4(max(color, 0.0), 1.0);
}
