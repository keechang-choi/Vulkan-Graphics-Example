// Strands of any material, not only hair: wires, glass fibers, glowing tubes.
// Include after light.glsl.

layout(set = 0, binding = 11) uniform samplerCube skyMap;
layout(set = 0, binding = 12) uniform samplerCube irradianceMap;   // blurred for matte surfaces
layout(set = 0, binding = 13) uniform samplerCube reflectionMap;   // blurrier with every mip level
layout(set = 0, binding = 14) uniform sampler2D brdfTable;

// Of the strand that is shaded
float strandMetallic = ubo.material.x;
float strandRoughness = ubo.shading.z;

vec3 skyReflection(vec3 direction, float roughness) {
  return min(textureLod(reflectionMap, direction, roughness * 4.0).rgb, 30.0) * ubo.surface.y;
}

// What a ray sees that leaves the fur: the ground or the sky
vec3 surroundings(vec3 origin, vec3 direction, float roughness) {
  vec3 sky = roughness < 0.05 ? min(textureLod(skyMap, direction, 0.0).rgb, 30.0) * ubo.surface.y
                              : skyReflection(direction, roughness);
  if (direction.y <= 0.0) return sky;
  float t = -origin.y / direction.y;
  vec3 ground = vec3(0.42, 0.44, 0.47) * (0.35 + 0.65 * max(-ubo.lightDirection.y, 0.0));
  return mix(ground, sky, smoothstep(4.0, 12.0, length(origin.xz + direction.xz * t)));
}

// Colors of a film as thin as the wavelength of light, like oil or a soap bubble
vec3 thinFilm(float cosine, float nanometers) {
  const float index = 1.4;
  float inside = sqrt(1.0 - (1.0 - cosine * cosine) / (index * index));
  return 0.5 - 0.5 * cos(4.0 * PI * index * nanometers * inside / vec3(650.0, 532.0, 450.0));
}

float ggx(float cosine, float alpha) {
  float d = cosine * cosine * (alpha * alpha - 1.0) + 1.0;
  return alpha * alpha / (PI * d * d);
}

// One normal of the strand. h: place across the strand, -1 to 1
vec3 shadeCylinder(vec3 world, vec3 T, vec3 V, float h, vec3 bodyNormal, vec3 color, float s,
                   float visibility) {
  float metallic = strandMetallic;
  float transmission = ubo.material.y;
  float ior = ubo.material.z;
  float roughness = max(strandRoughness, 0.04);
  vec3 L = ubo.lightDirection.xyz;

  // The side that faces the viewer, and the direction across
  vec3 facing = normalize(V - T * dot(V, T) + 1e-6);
  vec3 across = cross(T, facing);
  vec3 N = facing * sqrt(max(1.0 - h * h, 0.0)) + across * h;
  float cosV = clamp(dot(N, V), 0.02, 1.0);

  float dielectric = (ior - 1.0) / (ior + 1.0);
  vec3 F0 = mix(vec3(dielectric * dielectric), color, metallic);
  if (ubo.surface.x > 0.0)
    F0 = mix(F0, thinFilm(cosV, 250.0 + 350.0 * s), ubo.surface.x);

  // Reflection of the surroundings, unless the body or other strands are there
  vec3 R = reflect(-V, N);
  float open = smoothstep(-0.4, 0.4, dot(R, bodyNormal)) * mix(0.35, 1.0, s);
  vec2 table = texture(brdfTable, vec2(cosV, roughness)).rg;
  // There the light comes after one more reflection, with the color once more.
  vec3 hidden = color * skyReflection(reflect(R, bodyNormal), 0.5) * mix(0.15, 0.7, s);
  vec3 result = mix(hidden, surroundings(world, R, roughness), open) * (F0 * table.x + table.y);

  // The lamp
  float cosL = max(dot(N, L), 0.0);
  vec3 H = normalize(V + L);
  float alpha = roughness * roughness;
  vec3 F = F0 + (1.0 - F0) * pow(1.0 - clamp(dot(V, H), 0.0, 1.0), 5.0);
  float k = alpha * 0.5;
  float shape = 1.0 / (4.0 * mix(cosV, 1.0, k) * mix(max(cosL, 1e-3), 1.0, k));
  vec3 lamp = vec3(ubo.lightDirection.w * visibility * cosL);
  result += min(F * ggx(max(dot(N, H), 0.0), alpha) * shape, 40.0) * lamp;

  vec3 F1 = F0 + (1.0 - F0) * pow(1.0 - cosV, 5.0);
  vec3 matte = (1.0 - F1) * (1.0 - metallic) * (1.0 - transmission) * color;
  result += matte * (texture(irradianceMap, N).rgb * ubo.surface.y * mix(0.3, 1.0, s) + lamp * 0.8);

  if (ubo.plant.w > 0.0) {
    // A leaf is thin: seen against the light it shines, in a more yellow green.
    float behind = max(-dot(N, L), 0.0) * (0.5 + 0.5 * pow(max(-dot(V, L), 0.0), 2.0));
    result += ubo.plant.w * color * vec3(1.35, 1.15, 0.5) * behind * ubo.lightDirection.w * visibility;
  }

  if (transmission > 0.0) {
    // Glass: across the strand it is a circle. The light bends at the front and
    // at the back by the same angle, along the strand its direction stays.
    float along = dot(-V, T);
    float inPlane = sqrt(max(1.0 - along * along, 1e-4));
    float index = sqrt(max(ior * ior - along * along, 1e-4)) / inPlane;  // Bravais
    float outer = asin(clamp(h, -1.0, 1.0));
    float inner = asin(clamp(h / index, -1.0, 1.0));
    float turn = 2.0 * (outer - inner);
    vec3 D = normalize((-facing * cos(turn) - across * sin(turn)) * inPlane + T * along);
    // Colored glass: the longer the way through it, the deeper the color
    vec3 absorbed = pow(clamp(color, 0.001, 1.0), vec3(cos(inner)));
    vec3 behind = surroundings(world, D, roughness);
    // Towards the body there are other strands. They send the light of the sky
    // back after a few more turns.
    vec3 back = reflect(D, bodyNormal);
    vec3 body = color * color * skyReflection(back, 0.3) * mix(0.1, 0.9, s * s);
    behind = mix(body, behind, smoothstep(-0.5, 0.15, dot(D, bodyNormal)));
    result += transmission * (1.0 - F1) * absorbed * behind;
  }
  // Light that comes out at the tip, like from an optical fiber
  return result + color * ubo.material.w * (0.08 + s * s * s);
}

vec3 shadeMaterial(vec3 world, vec3 T, vec3 bodyNormal, float across, bool thin, vec3 color, float s) {
  vec3 V = normalize(ubo.cameraPosition.xyz - world);
  // Glass throws a lighter shadow.
  float density = 26.0 / ubo.strand.x * 0.35 * (1.0 - 0.8 * ubo.material.y);
  float visibility = lightVisibility(world, density);
  if (!thin) return shadeCylinder(world, T, V, across, bodyNormal, color, s, visibility);
  // All of the strand is in one pixel: the average of its normals
  vec3 sum = vec3(0.0);
  for (int i = -1; i <= 1; i++)
    sum += shadeCylinder(world, T, V, float(i) * 0.67, bodyNormal, color, s, visibility);
  return sum / 3.0;
}
