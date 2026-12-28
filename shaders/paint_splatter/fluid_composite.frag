#version 450
#extension GL_GOOGLE_include_directive : require
#include "mixing.glsl"
layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 1) uniform sampler2D fluidColor;  // r = sqrt(concentration), a = wetness
layout(set = 0, binding = 2) uniform SsfUbo {
  mat4 invProjection;
  vec4 lightDir;
  vec4 params0;   // x specPower y specStrength z thicknessScale w mode
  vec4 params1;   // x ambient y thickness blur
  vec4 texel;     // xy = 1/w,1/h ; z = debug-depth-view flag
  // Opacity per depth of x opaque and y transparent paint, z = 1 opaque .. 0 clear,
  // w = gloss
  vec4 params2;
} ssf;
layout(set = 0, binding = 3) uniform sampler2D fluidDepthSmooth;
layout(set = 0, binding = 4) uniform GlobalUbo {
  mat4 projection;
  mat4 view;
  mat4 inverseView;
  vec4 canvasInfo;
  vec4 renderParams;
  vec4 mixParams;  // x = mix mode, y = K/S floor, w = strength
} g;
layout(set = 0, binding = 5) uniform sampler2D fluidThickness;  // mixing units*a, a = pigment
layout(set = 0, binding = 6) uniform sampler2D canvasTex;       // the painting

// Always read at the centre of a pixel, and not every GPU can filter this format.
float readDepth(vec2 uv) {
  ivec2 size = textureSize(fluidDepthSmooth, 0);
  return texelFetch(fluidDepthSmooth,
                    clamp(ivec2(uv * vec2(size)), ivec2(0), size - 1), 0).r;
}

// Reconstruct a view-space position from screen uv + stored eye-z.
vec3 viewPos(vec2 uv, float eyeZ) {
  vec2 ndc = uv * 2.0 - 1.0;
  vec4 vp = ssf.invProjection * vec4(ndc, 0.0, 1.0);
  vp /= vp.w;
  vec3 dir = vp.xyz / vp.z;   // ray with z = 1
  return dir * eyeZ;          // scale so the point's eye-z equals eyeZ
}

float hwDepth(float eyeZ) {
  vec4 c = g.projection * vec4(0.0, 0.0, eyeZ, 1.0);
  return c.z / c.w;
}

// Edge-aware partial difference of view-space position along one screen axis.
// Reference (Green / van der Laan): take BOTH the forward and backward
// difference (each oriented toward +axis) and keep whichever has the smaller
// depth change, so the reconstructed normal never spans a silhouette/depth
// discontinuity. A background (0.0) neighbour IS a silhouette edge, so it is
// made unselectable. `off` is the +axis texel step.
vec3 axisDiff(vec3 P, vec2 uv, vec2 off) {
  float zp = readDepth(uv + off);
  float zm = readDepth(uv - off);
  vec3 dp = viewPos(uv + off, zp) - P;  // forward, oriented +axis
  vec3 dm = P - viewPos(uv - off, zm);  // backward, oriented +axis
  float ap = (zp == 0.0) ? 1e20 : abs(dp.z);
  float am = (zm == 0.0) ? 1e20 : abs(dm.z);
  return (ap <= am) ? dp : dm;  // both-bg -> dp (isolated speck, harmless)
}

// Procedural studio environment for the reflections (no cubemap asset). `d` is
// a WORLD-space direction; the engine's up axis is -y. A soft gradient plus a
// broad softbox around the key light: glossy liquid is recognised mostly by the
// shape of what it reflects.
vec3 envColor(vec3 d, vec3 lightW) {
  float up = clamp(-d.y * 0.5 + 0.5, 0.0, 1.0);  // 0 = down, 1 = up
  vec3 col = mix(vec3(0.42, 0.42, 0.44), vec3(0.62, 0.72, 0.85), up);
  float box = smoothstep(0.90, 0.97, dot(d, lightW));
  return col + vec3(1.6) * box;
}

// What a view-space ray leaving the surface sees BEHIND the liquid. The only
// scene geometry behind it is the canvas plane (y = 0), so intersect that
// analytically and sample the painting: real refraction without capturing the
// scene colour to a separate target first.
vec3 sceneBehind(vec3 Pv, vec3 dirV) {
  const vec3 kClear = vec3(0.5);  // matches the main pass clear colour
  vec3 o = (g.inverseView * vec4(Pv, 1.0)).xyz;
  vec3 d = mat3(g.inverseView) * dirV;
  if (d.y <= 1e-4) return kClear;    // heading up / parallel: never hits
  if (o.y > 0.03) return kClear;     // dripping below the canvas
  float t = max(-o.y, 0.0) / d.y;    // floor at y = 0, liquid at y < 0
  vec2 uv = (o.xz + d.xz * t) / (2.0 * g.canvasInfo.xy) + 0.5;
  if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))))
    return kClear;
  return textureLod(canvasTex, uv, 0.0).rgb;
}

void main() {
  float z = readDepth(vUv);
  if (z == 0.0) discard;  // background (no fluid)

  // Debug mode: the (blurred) depth, darker with distance, and a new band
  // every 0.05 world units, like the contour lines of a map.
  if (ssf.texel.z > 0.5) {
    float band = 0.55 + 0.45 * fract(-z * 20.0);
    outColor = vec4(vec3(band / (1.0 + 0.1 * z * z)), 1.0);
    gl_FragDepth = hwDepth(z);
    return;
  }

  // Reconstruct the surface normal from the smoothed depth, using edge-aware
  // partial differences so silhouettes stay crisp (see axisDiff above).
  vec2 t = ssf.texel.xy;
  vec3 P = viewPos(vUv, z);
  vec3 dx = axisDiff(P, vUv, vec2(t.x, 0.0));
  vec3 dy = axisDiff(P, vUv, vec2(0.0, t.y));
  // View space here is x right, y down, z forward, so cross(dy, dx) faces the
  // camera (cross(dx, dy) points INTO the liquid). lightDir points TOWARD the
  // light. Both signs matter: flipping the two together leaves dot(N, L) intact
  // but breaks every term involving V (Fresnel, specular).
  vec3 N = normalize(cross(dy, dx));
  vec3 L = normalize(ssf.lightDir.xyz);
  vec3 V = normalize(-P);

  // Debug: visualize the reconstructed normal as RGB (N*0.5+0.5).
  if (ssf.texel.w > 0.5) {
    outColor = vec4(N * 0.5 + 0.5, 1.0);
    gl_FragDepth = hwDepth(z);
    return;
  }

  // Blur the additive colour/thickness (Green p.45) so absorption and hue shade
  // smoothly instead of showing per-particle discs. 5x5 gaussian taps spaced
  // params1.y / 4 WORLD units apart (constant on the surface at any distance);
  // 0 disables the blur. The taps must be closer together than the particles,
  // or the blur aliases and lets the particle grid through.
  vec2 to = vec2(ssf.texel.x / ssf.texel.y, 1.0) *
            (0.25 * ssf.params1.y * abs(g.projection[1][1]) / z);
  const float tw[5] = float[](0.0625, 0.25, 0.375, 0.25, 0.0625);
  vec4 ct = vec4(0.0);
  // Wetness, concentration of the front particles, blurred the same way.
  vec3 wetSum = vec3(0.0);
  for (int tj = -2; tj <= 2; ++tj)
    for (int ti = -2; ti <= 2; ++ti) {
      vec2 at = vUv + vec2(ti, tj) * to;
      float w = tw[ti + 2] * tw[tj + 2];
      ct += texture(fluidThickness, at) * w;
      if (readDepth(at) != 0.0) {
        vec4 front = texture(fluidColor, at);
        wetSum += vec3(front.a, front.r * front.r, 1.0) * w;
      }
    }
  float wet = wetSum.x / max(wetSum.z, 1e-6);
  float conc = max(wetSum.y / max(wetSum.z, 1e-6), 1.0 / 255.0);
  vec3 base = (ct.a > 1e-6) ? fromMix(ct.rgb / ct.a, int(g.mixParams.x), g.mixParams.w)
                            : vec3(1.0);
  float pigmentDepth = ct.a * ssf.params0.z;  // thicknessScale
  float thick = pigmentDepth / conc;           // of the liquid itself

  vec3 H = normalize(L + V);
  // Floored: screen-space normals are unreliable at grazing angles, where the
  // full Fresnel ramp would turn that noise into white combs along the rims.
  float NdV = clamp(dot(N, V), 0.25, 1.0);
  float spec = pow(max(dot(N, H), 0.0), ssf.params0.x) * ssf.params0.y;
  mat3 toWorld = mat3(g.inverseView);
  vec3 refl = envColor(toWorld * reflect(-V, N), toWorld * L);
  vec3 behind = sceneBehind(P, refract(-V, N, 1.0 / 1.33));

  vec3 col;
  if (ssf.params0.w > 0.5) {
    // ---- Water mode: Fresnel mix of the reflected environment and the painting
    // refracted through the liquid, tinted by Beer-Lambert absorption. ----
    // Vanishing films reflect nothing, which also hides the noisy normals at
    // the very rim of a puddle.
    float fres = (0.02 + 0.98 * pow(1.0 - NdV, 5.0)) * (1.0 - exp(-4.0 * thick));
    vec3 trans = behind * exp(-(1.0 - base) * pigmentDepth);
    col = mix(trans, refl, fres) + vec3(spec) * (1.0 - exp(-4.0 * thick));
  } else {
    // ---- Paint mode: pigmented glossy liquid. ----
    // Wrapped diffuse (Green p.37): soften the terminator (lightDir.w knob).
    float wrap = max(ssf.lightDir.w, 0.0);
    float diff = max((dot(N, L) + wrap) / (1.0 + wrap), 0.0);
    // Thicker paint absorbs toward its own hue (deep core).
    vec3 pigment = base * exp(-(1.0 - base) * min(pigmentDepth, 4.0) * 0.15);
    vec3 body = pigment * (ssf.params1.x + (1.0 - ssf.params1.x) * diff);
    // Drying paint loses its gloss and its height bit by bit, until it looks
    // like the flat, matt mark on the canvas. Then nothing jumps when the last
    // of it is gone.
    float gloss = smoothstep(0.0, 1.0, wet);
    body = mix(base, body, gloss);
    // Thin films let the canvas through, so edges and fine threads fade out
    // instead of ending in a hard cut-out.
    // Pigment hides well: a sheet one particle thick is already ~70 % opaque.
    // Transparent and watery paint does not (see liquidOpacity on the host).
    float glassy = 1.0 - ssf.params2.z * conc * conc;
    float rim = smoothstep(0.0, 0.15, wet);
    // Then the amount matters: measured across the film, not along the view, and
    // without what has already gone into the canvas.
    float depth = ct.a * mix(1.0, NdV * wet, glassy);
    float opacity = (1.0 - exp(-mix(ssf.params2.x, ssf.params2.y, glassy) * depth)) * rim;
    // However little it hides, its surface is as glossy as that of water.
    float film = mix(opacity, (1.0 - exp(-4.0 * thick)) * rim, glassy);
    float fres = 0.04 + 0.96 * pow(1.0 - NdV, 5.0);
    // Opaque paint covers, transparent paint filters like coloured glass. On white
    // paper both leave the colour that resolve.comp gives the dry mark.
    col = mix(mix(behind, body, opacity),
              behind * mix(vec3(1.0), base, opacity), glassy);
    float shine = film * gloss * ssf.params2.w;
    col = mix(col, refl, min(fres * shine, 1.0)) + vec3(spec) * shine;
  }
  outColor = vec4(col, 1.0);
  gl_FragDepth = hwDepth(z);
}
