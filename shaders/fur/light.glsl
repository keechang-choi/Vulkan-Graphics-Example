// Light on hair and on the ground. Include after fur.glsl.

layout(set = 0, binding = 7) uniform sampler2D modelTexture;
layout(set = 0, binding = 8) uniform sampler2D shadowMap;

const float PI = 3.14159265;

vec3 furColor(vec2 uv, float s, float random) {
  vec3 texel = pow(textureLod(modelTexture, uv, 0.0).rgb, vec3(2.2));
  vec3 color = mix(ubo.rootColor.rgb, ubo.tipColor.rgb, s);
  color = mix(color, texel * mix(0.55, 1.15, s), ubo.rootColor.w);
  // Strands differ, or the fur looks like plastic.
  return color * (1.0 + ubo.tipColor.w * (random - 0.5));
}

// Part of the light that gets to a point. Hair lets some of it through, so the
// shadow grows with the depth below the first strand that the light meets.
float lightVisibility(vec3 world, float density) {
  if (ubo.shading.y <= 0.0) return 1.0;
  vec4 p = ubo.lightViewProjection * vec4(world, 1.0);
  vec2 uv = p.xy * 0.5 + 0.5;
  if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))) || p.z > 1.0) return 1.0;
  vec2 texel = 1.0 / vec2(textureSize(shadowMap, 0));
  // The projection is orthographic, depth is proportional to distance. This is
  // the depth of one unit of distance:
  mat4 m = ubo.lightViewProjection;
  float depthPerUnit = length(vec3(m[0][2], m[1][2], m[2][2]));
  float sum = 0.0;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      float first = textureLod(shadowMap, uv + vec2(x, y) * 1.5 * texel, 0.0).r;
      float depth = max((p.z - first) / depthPerUnit - 0.012, 0.0);
      sum += exp(-density * depth);
    }
  }
  return mix(1.0, sum / 9.0, ubo.shading.y);
}

float gaussian(float x, float width) {
  return exp(-0.5 * x * x / (width * width)) / (sqrt(2.0 * PI) * width);
}

// Kajiya and Kay 1989: a hair is a very thin cylinder. Its normals point in all
// directions around the tangent, so only the angle to the tangent matters.
vec3 kajiyaKay(vec3 T, vec3 L, vec3 V, vec3 color, float roughness) {
  float TL = dot(T, L);
  float TV = dot(T, V);
  float sinTL = sqrt(max(1.0 - TL * TL, 0.0));
  float sinTV = sqrt(max(1.0 - TV * TV, 0.0));
  float exponent = mix(120.0, 8.0, roughness);
  float specular = pow(max(sinTL * sinTV - TL * TV, 0.0), exponent);
  return color * sinTL * 0.75 + vec3(0.16) * specular;
}

// Marschner et al. 2003, with the fits of Karis 2016: light takes three ways
// through a hair, R: reflected, TT: through it, TRT: reflected on its back.
vec3 marschner(vec3 T, vec3 L, vec3 V, vec3 color, float roughness, float backlight) {
  float sinL = clamp(dot(T, L), -1.0, 1.0);
  float sinV = clamp(dot(T, V), -1.0, 1.0);
  float cosD = cos(0.5 * abs(asin(sinV) - asin(sinL)));
  vec3 Lp = L - sinL * T;
  vec3 Vp = V - sinV * T;
  float cosPhi = dot(Lp, Vp) / max(sqrt(dot(Lp, Lp) * dot(Vp, Vp)), 1e-4);
  float cosHalfPhi = sqrt(clamp(0.5 + 0.5 * cosPhi, 0.0, 1.0));

  // The scales of a hair tilt the highlights towards root and tip.
  const float shift = 0.035;
  float b = max(roughness * roughness, 0.02);
  float h = sinL + sinV;
  float MR = gaussian(h + 2.0 * shift, b);
  float MTT = gaussian(h - shift, 0.5 * b);
  float MTRT = gaussian(h - 4.0 * shift, 2.0 * b);

  const float F0 = 0.046;  // of a refractive index of 1.55
  float fresnel = F0 + (1.0 - F0) * pow(1.0 - sqrt(clamp(0.5 + 0.5 * dot(L, V), 0.0, 1.0)), 5.0);
  float NR = 0.25 * cosHalfPhi * fresnel;

  // On its way the light is absorbed, this gives hair its color.
  vec3 c = clamp(color, 0.001, 1.0);
  float n = 1.19 / cosD + 0.36 * cosD;
  float a = 1.0 / n;
  float hTT = cosHalfPhi * (1.0 + a * (0.6 - 0.8 * cosPhi));
  float fTT = F0 + (1.0 - F0) * pow(1.0 - clamp(cosD * sqrt(max(1.0 - hTT * hTT, 0.0)), 0.0, 1.0), 5.0);
  vec3 absorptionTT = pow(c, vec3(0.5 * sqrt(max(1.0 - hTT * hTT * a * a, 0.0)) / cosD));
  vec3 NTT = (1.0 - fTT) * (1.0 - fTT) * absorptionTT * exp(-3.65 * cosPhi - 3.98);

  float fTRT = F0 + (1.0 - F0) * pow(1.0 - clamp(cosD * 0.5, 0.0, 1.0), 5.0);
  vec3 NTRT = (1.0 - fTRT) * (1.0 - fTRT) * fTRT * pow(c, vec3(0.8 / cosD)) *
              exp(17.0 * cosPhi - 16.78);

  vec3 single = MR * NR + MTT * NTT * backlight + MTRT * NTRT;
  // Light that has visited many hairs already, without it fur is too dark.
  float sinTL = sqrt(max(1.0 - sinL * sinL, 0.0));
  vec3 many = sqrt(c) * c * (0.25 + 0.75 * sinTL) * 0.5;
  return single * PI * 0.6 + many;
}

// normal: of the skin below the hair
vec3 shadeHair(vec3 world, vec3 T, vec3 normal, vec3 color, float s) {
  vec3 V = normalize(ubo.cameraPosition.xyz - world);
  vec3 L = ubo.lightDirection.xyz;
  vec3 sky = mix(vec3(0.30, 0.26, 0.24), vec3(0.62, 0.70, 0.85), 0.5 - 0.5 * normal.y);
  float occlusion = mix(0.35, 1.0, s);  // the skin is in the shadow of all hair
  vec3 ambient = color * sky * 0.55 * occlusion;

  if (ubo.shading.x < 0.5)  // like any other surface
    return ambient + color * max(dot(normal, L), 0.0) * ubo.lightDirection.w * 0.7;

  float visibility = lightVisibility(world, 26.0 / ubo.strand.x * 0.35);
  // Fur is not transparent as a whole, the body blocks the light from behind.
  float wrap = ubo.shading.y > 0.0 ? 1.0 : clamp(dot(normal, L) * 0.6 + 0.4, 0.0, 1.0);
  vec3 direct = ubo.shading.x < 1.5
                    ? kajiyaKay(T, L, V, color, ubo.shading.z)
                    : marschner(T, L, V, color, ubo.shading.z, visibility);
  return ambient + direct * visibility * wrap * ubo.lightDirection.w;
}
