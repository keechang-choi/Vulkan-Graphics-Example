// What a surface looks like. All methods share this, so that they only differ
// in how they put the layers together.

// Colors of a film as thin as the wavelength of light: two reflections that
// are a bit out of step (see soap_bubble)
vec3 thinFilm(float cosine, float nanometers) {
  float inside = sqrt(1.0 - (1.0 - cosine * cosine) / (1.33 * 1.33));
  vec3 phase = 4.0 * PI * 1.33 * nanometers * inside / vec3(620.0, 540.0, 450.0);
  return 0.5 - 0.5 * cos(phase);
}

// The color is not multiplied with alpha yet.
vec4 shade(Object object, vec3 world, vec3 normal, vec2 uv, float coverage) {
  vec3 v = normalize(cameraPosition() - world);
  float alpha = object.color.a * coverage;
  vec3 color = object.color.rgb;

  if (object.pattern == kSmoke) {
    float r2 = dot(uv, uv);
    if (r2 >= 1.0) return vec4(0.0);
    // Lit like a ball
    vec3 n = normalize(mat3(frame.inverseView) * vec3(uv, -sqrt(1.0 - r2)));
    float light = 0.5 + 0.5 * dot(n, kSunDirection);
    return vec4(color * (light * kSunColor * 0.55 + ambientLight(n)), alpha * pow(1.0 - r2, frame.bounds.z));
  }
  if (object.pattern == kHair) {
    // Kajiya and Kay: a thin cylinder is brightest across the light
    vec3 t = normalize(normal), h = normalize(v + kSunDirection);
    float tl = dot(t, kSunDirection), th = dot(t, h);
    color *= mix(0.45, 1.0, uv.y);
    return vec4(color * (sqrt(max(1.0 - tl * tl, 0.0)) * kSunColor * 0.6 + ambientLight(-t)) +
                kSunColor * 0.12 * pow(sqrt(max(1.0 - th * th, 0.0)), 60.0), alpha);
  }

  vec3 n = normalize(normal);
  if (object.pattern == kChecker) {
    ivec2 tile = ivec2(floor(world.xz + 0.01));
    color *= ((tile.x + tile.y) & 1) == 0 ? 1.0 : 0.62;
  } else if (object.pattern == kTextured) {
    color *= pow(textureLod(foxTexture, uv, 0.0).rgb, vec3(2.2));
  }
  bool transparent = object.color.a < 1.0;
  if (transparent && dot(n, v) < 0.0) n = -n;  // the inside
  float cosine = max(dot(n, v), 0.0);
  if (object.pattern == kBubble) {
    // The film is thicker at the bottom.
    vec3 film = thinFilm(cosine, mix(180.0, 620.0, 0.5 + 0.5 * normal.y));
    float reflected = fresnel(cosine);
    color = film * (skyColor(reflect(-v, n)) * 1.6 + 6.0 * sunGlint(n, v, 0.12));
    return vec4(color, clamp(alpha + 0.75 * reflected, 0.0, 1.0));
  }
  float glint = sunGlint(n, v, object.material.x);
  vec3 light = max(dot(n, kSunDirection), 0.0) * kSunColor + ambientLight(n);
  if (!transparent) return vec4(color * light + 0.04 * glint * kSunColor, 1.0);
  // Glass: it also lets light through to the side that faces the camera.
  light = mix(light, abs(dot(n, kSunDirection)) * kSunColor + ambientLight(n), 0.7);
  float reflected = fresnel(cosine);
  alpha = mix(alpha, 1.0, reflected);
  return vec4(mix(color * light, skyColor(reflect(-v, n)), reflected) + 0.3 * glint * kSunColor, alpha);
}
