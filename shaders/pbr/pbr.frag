#version 450

layout(set = 0, binding = 0) uniform sampler2D samplerPosition;
layout(set = 0, binding = 1) uniform sampler2D samplerNormal;
layout(set = 0, binding = 2) uniform sampler2D samplerAlbedo;
layout(set = 0, binding = 3) uniform sampler2D samplerArm;
layout(set = 0, binding = 4) uniform sampler2D samplerEmissive;
layout(set = 0, binding = 5) uniform sampler2D samplerDepth;
layout(set = 0, binding = 7) uniform sampler2D samplerHeight;

// IBL textures (set=1)
layout(set = 1, binding = 0) uniform samplerCube irradianceMap;
layout(set = 1, binding = 1) uniform samplerCube prefilteredMap;
layout(set = 1, binding = 2) uniform sampler2D brdfLut;

layout(location = 0) in vec2 inUV;
layout(constant_id = 0) const int DISPLAY_TARGET_INDEX = 0;
layout(location = 0) out vec4 outFragColor;

#define PI 3.14159265359

struct Light {
  vec4 position;
  vec3 color;
  float radius;
};
#define MAX_LIGHTS 10
layout(set = 0, binding = 6) uniform UBO {
  Light lights[MAX_LIGHTS];
  vec4 viewPos;
  int displayDebugTarget;
  int numLights;
  float nearPlane;
  float farPlane;
  float farClamp;
  int useDirectionalLight;
  float ambientStrength;
  vec2 _pad;
  vec4 dirLightDir;  // xyz = direction toward light (normalized)
  vec3 dirLightColor;
  float _pad2;
  int useIBL;
}
ubo;

#ifdef VGE_WEB
// WebGPU has no filtering of depth textures.
float readDepth(vec2 uv) {
  ivec2 size = textureSize(samplerDepth, 0);
  vec2 p = uv * vec2(size) - 0.5;
  ivec2 base = ivec2(floor(p));
  vec2 f = fract(p);
  float d[4];
  for (int i = 0; i < 4; i++) {
    ivec2 texel = clamp(base + ivec2(i & 1, i >> 1), ivec2(0), size - 1);
    d[i] = texelFetch(samplerDepth, texel, 0).r;
  }
  return mix(mix(d[0], d[1], f.x), mix(d[2], d[3], f.x), f.y);
}
#else
float readDepth(vec2 uv) { return texture(samplerDepth, uv).r; }
#endif

// Normal Distribution: Trowbridge-Reitz GGX
float DistributionGGX(vec3 N, vec3 H, float roughness) {
  float a = roughness * roughness;
  float a2 =
      max(a * a, 1e-4);  // clamp: roughness=0 -> a2=0 -> NDF=0 (no specular)
  float NdotH = max(dot(N, H), 0.0);
  float denom = (NdotH * NdotH * (a2 - 1.0) + 1.0);
  return a2 / (PI * denom * denom + 1e-7);
}

// Geometry: Schlick-GGX single term
float GeometrySchlickGGX(float NdotV, float roughness) {
  float r = roughness + 1.0;
  float k = (r * r) / 8.0;
  return NdotV / (NdotV * (1.0 - k) + k);
}

// Geometry: Smith's method
float GeometrySmith(vec3 N, vec3 V, vec3 L, float roughness) {
  float NdotV = max(dot(N, V), 0.0);
  float NdotL = max(dot(N, L), 0.0);
  return GeometrySchlickGGX(NdotV, roughness) *
         GeometrySchlickGGX(NdotL, roughness);
}

// Fresnel-Schlick
vec3 FresnelSchlick(float cosTheta, vec3 F0) {
  return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 FresnelSchlickRoughness(float cosTheta, vec3 F0, float roughness) {
  return F0 + (max(vec3(1.0 - roughness), F0) - F0) *
                  pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 PBR(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo, float roughness,
         float metallic, vec3 F0) {
  vec3 H = normalize(V + L);
  float NDF = DistributionGGX(N, H, roughness);
  float G = GeometrySmith(N, V, L, roughness);
  vec3 F = FresnelSchlick(max(dot(H, V), 0.0), F0);

  vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
  float NdotL = max(dot(N, L), 0.0);
  vec3 specular = (NDF * G * F) / max(4.0 * max(dot(N, V), 0.0) * NdotL, 0.001);

  return (kD * albedo / PI + specular) * radiance * NdotL;
}

void main() {
  // Write G-buffer depth so the skybox (depth=1.0) only renders in background.
  float gDepth = readDepth(inUV);
  gl_FragDepth = gDepth;

  // Background pixels have no geometry — skip PBR, skybox will cover them.
  if (gDepth >= 1.0) {
    outFragColor = vec4(0.0, 0.0, 0.0, 1.0);
    return;
  }

  vec3 fragPos = texture(samplerPosition, inUV).rgb;
  vec3 N = normalize(texture(samplerNormal, inUV).rgb);
  vec4 albedoSample = texture(samplerAlbedo, inUV);
  // sRGB -> linear
  vec3 albedo = pow(albedoSample.rgb, vec3(2.2));
  vec3 arm = texture(samplerArm, inUV).rgb;
  float ao = arm.r;
  float roughness = arm.g;
  float metallic = arm.b;
  vec3 emissive = texture(samplerEmissive, inUV).rgb;

  // Debug display target
  int displayTargetIndex = DISPLAY_TARGET_INDEX;
  if (displayTargetIndex == 0) displayTargetIndex = ubo.displayDebugTarget;
  if (displayTargetIndex > 0) {
    switch (displayTargetIndex) {
      case 1:
        outFragColor.rgb = fragPos;
        break;
      case 2:
        outFragColor.rgb = N * 0.5 + 0.5;
        break;
      case 3:
        outFragColor.rgb = albedoSample.rgb;
        break;
      case 4:
        outFragColor.rgb = arm.rgb;
        break;
      case 5:
        outFragColor.rgb = vec3(ao);
        break;
      case 6:
        outFragColor.rgb = vec3(roughness);
        break;
      case 7:
        outFragColor.rgb = vec3(metallic);
        break;
      case 8:
        outFragColor.rgb = emissive;
        break;
      case 9: {
        float depth = readDepth(inUV);
        float sd = depth * 2.0 - 1.0;
        float ld = (2.0 * ubo.nearPlane * ubo.farPlane) /
                   (ubo.farPlane + ubo.nearPlane -
                    sd * (ubo.farPlane - ubo.nearPlane));
        ld = (ld - ubo.nearPlane) / (ubo.farPlane - ubo.nearPlane);
        ld = ld * (ubo.farPlane - ubo.nearPlane) /
             (ubo.farClamp - ubo.nearPlane);
        outFragColor.rgb = vec3(1.0 - clamp(ld, 0.0, 1.0));
        break;
      }
      case 10:
        outFragColor.rgb = texture(samplerHeight, inUV).rrr;
        break;
      case 11:
        // Irradiance map lookup: shows the raw irradiance on each surface point
        outFragColor.rgb = texture(irradianceMap, N).rgb;
        break;
    }
    outFragColor.a = 1.0;
    return;
  }

  // PBR: Cook-Torrance BRDF
  vec3 F0 = mix(vec3(0.04), albedo, metallic);
  vec3 V = normalize(ubo.viewPos.xyz - fragPos);

  vec3 Lo = vec3(0.0);
  if (ubo.useDirectionalLight != 0) {
    // Directional light: fixed direction, no attenuation
    vec3 L = normalize(ubo.dirLightDir.xyz);
    Lo = PBR(N, V, L, ubo.dirLightColor, albedo, roughness, metallic, F0);
  } else {
    for (int i = 0; i < ubo.numLights; i++) {
      vec3 L = normalize(ubo.lights[i].position.xyz - fragPos);
      float dist = length(ubo.lights[i].position.xyz - fragPos);
      float attenuation = ubo.lights[i].radius / (dist * dist + 1.0);
      vec3 radiance = ubo.lights[i].color * attenuation;
      Lo += PBR(N, V, L, radiance, albedo, roughness, metallic, F0);
    }
  }

  vec3 ambient;
  if (ubo.useIBL != 0) {
    vec3 kS = FresnelSchlickRoughness(max(dot(N, V), 0.0), F0, roughness);
    vec3 kD = (1.0 - kS) * (1.0 - metallic);
    vec3 irradiance = texture(irradianceMap, N).rgb;
    vec3 diffuse = irradiance * albedo;

    const float MAX_REFLECTION_LOD = 9.0;
    vec3 R = reflect(-V, N);
    vec3 prefilteredColor =
        textureLod(prefilteredMap, R, roughness * MAX_REFLECTION_LOD).rgb;
    vec2 brdf = texture(brdfLut, vec2(max(dot(N, V), 0.0), roughness)).rg;
    vec3 specular = prefilteredColor * (kS * brdf.x + brdf.y);

    ambient = (kD * diffuse + specular) * ao;
  } else {
    ambient = vec3(ubo.ambientStrength) * albedo * ao;
  }
  vec3 color = ambient + Lo + emissive;

  // Reinhard tone mapping
  color = color / (color + vec3(1.0));
  // Gamma correction (linear -> sRGB)
  color = pow(color, vec3(1.0 / 2.2));

  outFragColor = vec4(color, 1.0);
}
