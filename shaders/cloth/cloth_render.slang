// The graphics shaders of the cloth example. A function <name>_<stage> becomes
// slang/cloth/<name>.<stage>.spv, see cmake/Slang.cmake.
#include "../common/vge.slang"

struct Global {
  float4x4 projection;
  float4x4 view;
  float4x4 inverseView;
  float4 lightPos;
  float2 screenDim;
  float2 pointSize;

  float4 project(float3 world) {
    return mul(projection, mul(view, float4(world, 1.0)));
  }
  float3 eye() { return mul(inverseView, float4(0.0, 0.0, 0.0, 1.0)).xyz; }
};
struct Model {
  float4x4 matrix;
  float4 color;
};

BIND(0, 0) ConstantBuffer<Global> global;
BIND(0, 1) ConstantBuffer<Model> model;
BIND(0, 2) Sampler2D colorMap;

struct ModelVertex {
  [[vk::location(0)]] float3 position : POSITION;
  [[vk::location(1)]] float3 normal : NORMAL;
  [[vk::location(2)]] float4 color : COLOR;
  [[vk::location(3)]] float3 tangent : TANGENT;
  [[vk::location(4)]] float2 uv : TEXCOORD;
};
struct ClothVertex {
  [[vk::location(0)]] float3 position : POSITION;
  [[vk::location(1)]] float3 normal : NORMAL;
  [[vk::location(2)]] float2 uv : TEXCOORD;
};
struct SimpleVertex {
  [[vk::location(0)]] float3 position : POSITION;
  [[vk::location(1)]] float3 normal : NORMAL;
  [[vk::location(2)]] float4 color : COLOR;
  [[vk::location(3)]] float2 uv : TEXCOORD;
};

// ---- Lit surfaces -----------------------------------------------------------
struct Lit {
  float4 position : SV_Position;
  [[vk::location(0)]] float3 normal : NORMAL;
  [[vk::location(1)]] float4 color : COLOR;
  [[vk::location(2)]] float2 uv : TEXCOORD;
  [[vk::location(3)]] float3 toEye : TO_EYE;
  [[vk::location(4)]] float3 toLight : TO_LIGHT;

  __init(float3 world, float3 worldNormal, float4 color, float2 uv) {
    this.position = clipPosition(global.project(world));
    this.normal = normalize(worldNormal);
    this.color = color;
    this.uv = uv;
    this.toEye = normalize(global.eye() - world);
    this.toLight = normalize(global.lightPos.xyz - world);
  }

  float3 shade(float3 albedo, float ambient) {
    const float3 n = normalize(normal);
    const float3 l = normalize(toLight);
    const float3 h = normalize(l + normalize(toEye));
    return albedo * ambient + max(dot(n, l), 0.0) * albedo +
           pow(max(dot(h, n), 0.0), 64.0) * 0.35;
  }
};

float4 modelColor() {
  return float4(model.color.rgb, clamp(model.color.a, 0.0, 1.0));
}

[shader("vertex")]
Lit phong_vert(ModelVertex v) {
  // The compute shader has applied the matrix.
  return Lit(v.position, v.normal, modelColor(), v.uv);
}

[shader("vertex")]
Lit cloth_vert(ClothVertex v) {
  return Lit(mul(model.matrix, float4(v.position, 1.0)).xyz,
             transformNormal(model.matrix, v.normal), modelColor(), v.uv);
}

[shader("vertex")]
Lit simpleMesh_vert(SimpleVertex v) {
  return Lit(mul(model.matrix, float4(v.position, 1.0)).xyz,
             transformNormal(model.matrix, v.normal), v.color, v.uv);
}

[shader("fragment")]
float4 phong_frag(Lit v, bool front : SV_IsFrontFace) : SV_Target {
  // Sampled before the branch, WGSL insists on it.
  const float3 texel = colorMap.Sample(v.uv).rgb;
  const float3 albedo =
      front ? lerp(texel, v.color.rgb, v.color.a) : float3(0.0, 1.0, 0.0);
  return float4(v.shade(albedo, 0.15), 1.0);
}

[shader("fragment")]
float4 simpleMesh_frag(Lit v) : SV_Target {
  const float a = model.color.a > 1.0 ? frac(model.color.a) : model.color.a;
  const float3 albedo = lerp(v.color.rgb, model.color.rgb, a);
  const float alpha = v.color.a;
  if (abs(1.0 - alpha) < 1e-4) return float4(albedo, 1.0);
  float4 color = float4(v.shade(albedo, 0.3), alpha);
  if (alpha == 0.0) {
    const float size = 0.05;
    const bool2 first = frac(v.uv / (size * 2.0)) < 0.5;
    color.a = first.x != first.y ? 0.1 : 1.0;
  }
  return color;
}

// ---- Wireframes and lines ---------------------------------------------------
struct Flat {
  float4 position : SV_Position;
  [[vk::location(0)]] float4 color : COLOR;
  [[vk::location(1)]] float2 uv : TEXCOORD;
};

Flat wire(float3 position, float2 uv) {
  Flat v;
  v.position = clipPosition(global.project(position));
  v.color =
      model.color.a <= -1.0 ? float4(model.color.rgb, 1.0) : model.color;
  v.uv = uv;
  return v;
}

[shader("vertex")]
Flat wireframe_vert(ModelVertex v) { return wire(v.position, v.uv); }

[shader("vertex")]
Flat wireCloth_vert(ClothVertex v) { return wire(v.position, v.uv); }

[shader("fragment")]
float4 wireframe_frag(Flat v) : SV_Target {
  const float3 texel = colorMap.Sample(v.uv).rgb;
  return float4(lerp(texel, v.color.rgb, v.color.a), 1.0);
}

struct Line {
  float4 position : SV_Position;
  [[vk::location(0)]] float4 color : COLOR;
};

[shader("vertex")]
Line simpleLine_vert(SimpleVertex v) {
  Line o;
  o.position = clipPosition(
      global.project(mul(model.matrix, float4(v.position, 1.0)).xyz));
  o.color = model.color.a >= 3.0   ? float4(1.0, 0.0, 0.0, 1.0)
            : model.color.a >= 2.0 ? float4(1.0)
                                   : v.color;
  return o;
}

[shader("fragment")]
float4 simpleLine_frag(Line v) : SV_Target { return v.color; }

// ---- Normals ----------------------------------------------------------------
struct NormalLine {
  float4 position : SV_Position;
  [[vk::location(0)]] float3 color : COLOR;

  // End 0 is at the vertex, end 1 at the tip.
  __init(float3 position, float3 normal, float end) {
    this.position =
        clipPosition(global.project(position + end * 0.1 * normal));
    this.color = float3(1.0, end, 0.0);
  }
};

#ifdef WEB
// There is no geometry shader: two vertices for each one of the cloth.
[shader("vertex")]
NormalLine cloth_normal_vert(ClothVertex v, uint end : SV_VertexID) {
  return NormalLine(v.position, v.normal, float(end));
}
#else
struct NormalSource {
  float4 position : SV_Position;
  [[vk::location(0)]] float3 normal : NORMAL;
};

[shader("vertex")]
NormalSource cloth_normal_vert(ClothVertex v) {
  NormalSource o;
  o.position = float4(v.position, 0.0);
  o.normal = v.normal;
  return o;
}

[shader("geometry")]
[maxvertexcount(6)]
void cloth_normal_geom(triangle NormalSource corners[3],
                       inout LineStream<NormalLine> lines) {
  for (int i = 0; i < 3; i++) {
    lines.Append(NormalLine(corners[i].position.xyz, corners[i].normal, 0.0));
    lines.Append(NormalLine(corners[i].position.xyz, corners[i].normal, 1.0));
    lines.RestartStrip();
  }
}
#endif

[shader("fragment")]
float4 cloth_normal_frag(NormalLine v) : SV_Target {
  return float4(v.color, 1.0);
}
