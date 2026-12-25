#version 450
#extension GL_GOOGLE_include_directive : require
#include "fur.glsl"
#include "color.glsl"

// Turns every strand (instance) into a ribbon of quads facing the camera. No
// vertex buffers: the points come straight from the simulation.
layout(std430, set = 0, binding = 1) readonly buffer Vertices { Vertex vertices[]; };
layout(std430, set = 0, binding = 2) readonly buffer Indices { uint indices[]; };
layout(std430, set = 0, binding = 3) readonly buffer Roots { Root roots[]; };
layout(std430, set = 0, binding = 4) readonly buffer Positions { vec4 positions[]; };
layout(std430, set = 0, binding = 6) readonly buffer BrushState { Brush brush; };
layout(std430, set = 0, binding = 16) readonly buffer Dyes { Dye dyes[]; };
layout(std430, set = 0, binding = 18) readonly buffer Lives { Life lives[]; };
layout(push_constant) uniform Pass { uint shadow; } pass;

layout(location = 0) out vec3 outWorld;
layout(location = 1) out vec3 outTangent;
layout(location = 2) flat out vec3 outNormal;
layout(location = 3) out vec3 outColor;
layout(location = 4) out vec2 outAlongAlpha;
layout(location = 5) out float outAcross;
layout(location = 6) flat out vec2 outSurface;  // metallic, roughness
layout(location = 7) flat out vec3 outGlow;

// Smooth random values, for patches of other colors
float patches(vec2 p) {
  vec2 cell = floor(p), f = smoothstep(0.0, 1.0, fract(p));
  vec4 h = vec4(hash13(vec3(cell, 5.0)), hash13(vec3(cell + vec2(1, 0), 5.0)),
                hash13(vec3(cell + vec2(0, 1), 5.0)), hash13(vec3(cell + vec2(1, 1), 5.0)));
  return mix(mix(h.x, h.y, f.x), mix(h.z, h.w, f.x), f.y);
}

vec3 pointOf(uint strand, uint clump, int i) {
  vec3 p = positions[strand * uint(kPoints) + uint(i)].xyz;
  bool together = lives[strand].falling == 0.0 && lives[clump].falling == 0.0;
  if (ubo.style.w > 0.0 && clump != strand && together && !isUndercoat(strand, roots[strand].random)) {
    // Tips come together around the guide strand, like wet or dirty fur.
    float s = float(i) / float(kPoints - 1);
    vec3 own = p;
    vec3 guideRoot = positions[clump * uint(kPoints)].xyz;
    vec3 guide = positions[clump * uint(kPoints) + uint(i)].xyz;
    // A guide of another length or far away must not pull too hard.
    float reach = distance(guideRoot, positions[strand * uint(kPoints)].xyz);
    float pull = ubo.style.w * smoothstep(0.1, 1.0, s) *
                 (1.0 - smoothstep(0.5, 1.2, reach / ubo.strand.x));
    if (ubo.life.x > 0.0) pull *= clamp(lives[clump].growth, 0.0, 1.0);
    p = mix(own, guide, pull);
  }
  return p;
}

void main() {
  const int corner = gl_VertexIndex % 6;
  const int side = (corner == 1 || corner == 2 || corner == 4) ? 1 : 0;
  const int next = (corner == 2 || corner == 4 || corner == 5) ? 1 : 0;
  // A curl has only a few points per turn. A smooth curve through them
  // (Catmull-Rom) hides the corners, the simulation does not need more points.
  int detail = int(ubo.detail.x);
  int piece = gl_VertexIndex / 6 + next;
  int i = min(piece / detail, kPoints - 2 + int(detail == 1));
  float f = float(piece - i * detail) / float(detail);
  uint strand = uint(gl_InstanceIndex);
  Root root = roots[strand];

  vec3 p = pointOf(strand, root.clump, i);
  vec3 before = pointOf(strand, root.clump, max(i - 1, 0));
  vec3 after = pointOf(strand, root.clump, min(i + 1, kPoints - 1));
  vec3 tangent = after - before;
  if (detail > 1) {
    vec3 last = pointOf(strand, root.clump, min(i + 2, kPoints - 1));
    vec3 a = 2.0 * p, b = after - before;
    vec3 c = 2.0 * before - 5.0 * p + 4.0 * after - last;
    vec3 d = 3.0 * p - before - 3.0 * after + last;
    p = 0.5 * (a + f * (b + f * (c + f * d)));
    tangent = b + f * (2.0 * c + 3.0 * f * d);
  }
  vec3 T = normalize(tangent + 1e-7);
  float s = (float(i) + f) / float(kPoints - 1);

  float w = 1.0 - root.u - root.v;
  uint i0 = indices[3 * root.triangle];
  uint i1 = indices[3 * root.triangle + 1];
  uint i2 = indices[3 * root.triangle + 2];
  outNormal = normalize(w * vertices[i0].normal.xyz + root.u * vertices[i1].normal.xyz +
                        root.v * vertices[i2].normal.xyz);
  Dye dye = dyes[strand];

  float radius = ubo.strand.y * mix(1.0, 1.0 - ubo.strand.z, s);
  if (isOwn()) radius *= 1.0 + 0.9 * dye.surface.x * ubo.plantMore.y;  // wires are thicker

  if (ubo.life.x > 0.0) {
    // Thin while it is young, and before it vanishes on the ground
    Life life = lives[strand];
    radius *= mix(0.5, 1.0, clamp(life.growth, 0.0, 1.0));
    if (ubo.life.z > 0.5)
      radius *= 1.0 - smoothstep(0.7, 1.0, life.landed / (kLies * (0.6 + 0.4 * root.random)));
  }

  // Flowers and ears: thicker and of another color at the end of some strands
  float lot = fract(root.random * 97.31);
  float head = 0.0;
  if (lot < ubo.plant.x) {
    float at = (s - 1.0 + ubo.plant.y) / max(ubo.plant.y, 1e-3);  // 0..1 along the head
    if (at > -0.01) {
      head = 1.0;
      radius = max(radius, ubo.strand.y * ubo.plant.z * sqrt(max(sin(PI * clamp(at, 0.04, 0.96)), 0.0)));
    }
  }
  float alpha = 1.0;
  if (pass.shadow == 1) {
    vec3 across = normalize(cross(T, ubo.lightDirection.xyz) + 1e-7);
    p += across * radius * 1.5 * float(2 * side - 1);
    gl_Position = ubo.lightViewProjection * vec4(p, 1.0);
  } else {
    vec3 V = ubo.cameraPosition.xyz - p;
    if (ubo.shading.w > 0.5) {
      // Thinner than a pixel it would flicker: keep one pixel of width and
      // make it transparent by the same amount instead.
      float depth = (ubo.view * vec4(p, 1.0)).z;
      float pixel = depth / (0.5 * ubo.step.z * abs(ubo.projection[1][1]));
      alpha = min(2.0 * radius / pixel, 1.0);
      radius = max(radius, 0.5 * pixel);
    }
    vec3 across = normalize(cross(T, V) + 1e-7);
    p += across * radius * float(2 * side - 1);
    gl_Position = ubo.projection * ubo.view * vec4(p, 1.0);
  }

  // Nothing grows here.
  if (distance(positions[strand * uint(kPoints)].xyz, positions[strand * uint(kPoints) + 1].xyz) <
      1e-4)
    gl_Position = vec4(0.0);

  outWorld = p;
  outAcross = float(2 * side - 1);
  outTangent = T;
  outAlongAlpha = vec2(s, alpha);
  outColor = furColor(dye.color.rgb, s, root.random);
  outSurface = isOwn() ? dye.surface.xy : vec2(ubo.material.x, ubo.shading.z);
  outGlow = isOwn() ? dye.glow.rgb : vec3(0.0);
  if (ubo.plantMore.x > 0.0) {
    vec2 place = (w * vertices[i0].restPosition + root.u * vertices[i1].restPosition +
                  root.v * vertices[i2].restPosition).xz;
    float patch_ = 0.65 * patches(place * 2.3) + 0.35 * patches(place * 7.1 + 20.0);
    outColor *= mix(vec3(1.0), mix(vec3(0.55, 0.75, 0.6), vec3(1.5, 1.2, 0.75), patch_), ubo.plantMore.x);
  }
  if (head > 0.0) {
    vec3 color = ubo.plantColor.rgb;
    if (ubo.plantColor.w > 0.5) {
      const vec3 colors[5] = vec3[](vec3(0.95, 0.93, 0.85), vec3(1.0, 0.72, 0.05), vec3(0.85, 0.08, 0.05),
                                    vec3(0.45, 0.2, 0.8), vec3(0.95, 0.35, 0.6));
      color = colors[int(fract(root.random * 531.7) * 4.999)];
    }
    outColor = color * (0.75 + 0.5 * fract(root.random * 31.7));
  }
  // Show where the brush is.
  if (brush.center.w > 0.5) {
    float d = distance(positions[strand * uint(kPoints)].xyz, brush.center.xyz) / ubo.brush.x;
    outColor += vec3(0.25, 0.5, 0.9) * 0.6 * smoothstep(0.08, 0.0, abs(d - 0.95));
  }
}
