// Skinning of the models that the cloth collides with.
#include "../common/vge.slang"

struct VertexIn {
  float4 pos;  // w: index of the skin
  float4 normal;
  float4 color;
  float4 joints;
  float4 weights;
  float4 tangent;
  float2 uv;
};
struct VertexOut {
  float4 pos;
  float4 normal;
  float4 color;
  float4 tangent;
  float2 uv;
};
struct Skin {
  float4x4 node;
  float4x4 joints[64];
  float4 jointCount;
};
struct Model {
  float4x4 matrix;
  float4 color;
};

[[vk::constant_id(2)]] const int LOCAL_SIZE = 1;

BIND(0, 1) StructuredBuffer<VertexIn> verticesIn;
BIND(0, 2) ConstantBuffer<Model> model;
BIND(0, 3) StructuredBuffer<Skin> skins;
BIND(1, 3) RWStructuredBuffer<VertexOut> verticesOut;

[shader("compute")]
GROUP_SIZE(LOCAL_SIZE, 1, 1)
void model_animate_comp(uint3 id : SV_DispatchThreadID) {
  if (id.x >= countOf(verticesIn)) return;
  const VertexIn v = verticesIn[id.x];
  float4x4 transform = model.matrix;
  const int skin = int(v.pos.w);
  if (skin >= 0) {
    float4x4 blended = float4x4(0.0);
    for (int i = 0; i < 4; i++)
      blended += v.weights[i] * skins[skin].joints[int(v.joints[i])];
    transform = mul(mul(transform, skins[skin].node), blended);
  }
  VertexOut o;
  o.pos = mul(transform, float4(v.pos.xyz, 1.0));
  o.normal = float4(normalize(transformNormal(transform, v.normal.xyz)), 0.0);
  o.color = v.color;
  o.tangent = float4(
      normalize(mul(transform, float4(v.tangent.xyz, 0.0)).xyz), v.tangent.w);
  o.uv = v.uv;
  verticesOut[id.x] = o;
}
