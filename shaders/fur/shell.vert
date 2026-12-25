#version 450
#extension GL_GOOGLE_include_directive : require
#include "fur.glsl"

// Draws the model once per layer, each a bit further outside.
layout(std430, set = 0, binding = 1) readonly buffer Vertices { Vertex vertices[]; };
layout(std430, set = 0, binding = 2) readonly buffer Indices { uint indices[]; };
layout(std430, set = 0, binding = 17) readonly buffer VertexColors { vec4 vertexColors[]; };

layout(location = 0) out vec3 outWorld;
layout(location = 1) out vec3 outNormal;
layout(location = 2) out vec3 outTangent;
layout(location = 3) out vec3 outRest;
layout(location = 4) out vec2 outUv;
layout(location = 5) out float outHeight;
layout(location = 6) flat out uint outMaterial;
layout(location = 7) out vec3 outVertexColor;

void main() {
  Vertex v = vertices[indices[gl_VertexIndex]];
  float h = (float(gl_InstanceIndex) + 1.0) / ubo.shell.x;
  float len = ubo.strand.x * v.position.w;
  vec3 n = v.normal.xyz;

  vec3 lean = vec3(0.0);
  if (ubo.shell.w > 0.5) {
    // Bent by combing, gravity and wind: more and more towards the tips
    float time = ubo.cameraPosition.w;
    float gust = sin(time * 2.3 + dot(v.position.xyz, vec3(1.7, 0.6, 1.1)));
    vec3 force = vec3(0.0, ubo.physics.x, 0.0) + ubo.wind.xyz * (1.0 + ubo.wind.w * gust);
    lean = v.flow.xyz + force * 0.05;
    lean -= n * dot(lean, n);  // along the skin
    lean *= 1.0 / max(1.0, length(lean) / 1.2);
  }
  // Along a curve n*h + lean*h^2, and its derivative
  vec3 offset = n * h + lean * h * h;
  outTangent = normalize(n + 2.0 * lean * h);
  outWorld = v.position.xyz + offset / (1.0 + dot(lean, lean) * 0.3) * len;
  outNormal = n;
  outRest = v.restPosition.xyz;
  outUv = v.uv.xy;
  outMaterial = uint(v.uv.z + 0.5);
  outVertexColor = vertexColors[indices[gl_VertexIndex]].rgb;
  outHeight = h;
  gl_Position = ubo.projection * ubo.view * vec4(outWorld, 1.0);
}
