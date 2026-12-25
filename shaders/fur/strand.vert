#version 450
#extension GL_GOOGLE_include_directive : require
#include "fur.glsl"
#include "light.glsl"

// Turns every strand (instance) into a ribbon of quads facing the camera. No
// vertex buffers: the points come straight from the simulation.
layout(std430, set = 0, binding = 1) readonly buffer Vertices { Vertex vertices[]; };
layout(std430, set = 0, binding = 2) readonly buffer Indices { uint indices[]; };
layout(std430, set = 0, binding = 3) readonly buffer Roots { Root roots[]; };
layout(std430, set = 0, binding = 4) readonly buffer Positions { vec4 positions[]; };
layout(std430, set = 0, binding = 6) readonly buffer BrushState { Brush brush; };
layout(push_constant) uniform Pass { uint shadow; } pass;

layout(location = 0) out vec3 outWorld;
layout(location = 1) out vec3 outTangent;
layout(location = 2) flat out vec3 outNormal;
layout(location = 3) out vec3 outColor;
layout(location = 4) out vec2 outAlongAlpha;
layout(location = 5) out float outAcross;

vec3 pointOf(uint strand, uint clump, int i) {
  vec3 p = positions[strand * uint(kPoints) + uint(i)].xyz;
  if (ubo.style.w > 0.0 && clump != strand) {
    // Tips come together around the guide strand, like wet or dirty fur.
    float s = float(i) / float(kPoints - 1);
    vec3 own = p;
    vec3 guideRoot = positions[clump * uint(kPoints)].xyz;
    vec3 guide = positions[clump * uint(kPoints) + uint(i)].xyz;
    // A guide of another length or far away must not pull too hard.
    float reach = distance(guideRoot, positions[strand * uint(kPoints)].xyz);
    float pull = ubo.style.w * smoothstep(0.1, 1.0, s) *
                 (1.0 - smoothstep(0.5, 1.2, reach / ubo.strand.x));
    p = mix(own, guide, pull);
  }
  return p;
}

void main() {
  const int corner = gl_VertexIndex % 6;
  const int side = (corner == 1 || corner == 2 || corner == 4) ? 1 : 0;
  const int next = (corner == 2 || corner == 4 || corner == 5) ? 1 : 0;
  int i = gl_VertexIndex / 6 + next;
  uint strand = uint(gl_InstanceIndex);
  Root root = roots[strand];

  vec3 p = pointOf(strand, root.clump, i);
  vec3 before = pointOf(strand, root.clump, max(i - 1, 0));
  vec3 after = pointOf(strand, root.clump, min(i + 1, kPoints - 1));
  vec3 T = normalize(after - before + 1e-7);
  float s = float(i) / float(kPoints - 1);

  float w = 1.0 - root.u - root.v;
  uint i0 = indices[3 * root.triangle];
  uint i1 = indices[3 * root.triangle + 1];
  uint i2 = indices[3 * root.triangle + 2];
  outNormal = normalize(w * vertices[i0].normal.xyz + root.u * vertices[i1].normal.xyz +
                        root.v * vertices[i2].normal.xyz);
  vec2 uv = w * vertices[i0].uv.xy + root.u * vertices[i1].uv.xy + root.v * vertices[i2].uv.xy;

  float radius = ubo.strand.y * mix(1.0, 1.0 - ubo.strand.z, s);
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
  outColor = furColor(uv, s, root.random);
  // Show where the brush is.
  if (brush.center.w > 0.5) {
    float d = distance(positions[strand * uint(kPoints)].xyz, brush.center.xyz) / ubo.brush.x;
    outColor += vec3(0.25, 0.5, 0.9) * 0.6 * smoothstep(0.08, 0.0, abs(d - 0.95));
  }
}
