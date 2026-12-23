#include "../common/vge.slang"

struct Global {
  float4x4 projection;
  float4x4 view;
  float4x4 model;
};
BIND(0, 0) ConstantBuffer<Global> global;

struct Varying {
  float4 position : SV_Position;
  [[vk::location(0)]] float3 color : COLOR;
};

[shader("vertex")]
Varying simple_shader_vert([[vk::location(0)]] float3 position : POSITION,
                           [[vk::location(1)]] float3 color : COLOR) {
  Varying v;
  const float4 world = mul(global.model, float4(position, 1.0));
  v.position =
      clipPosition(mul(global.projection, mul(global.view, world)));
  v.color = color;
  return v;
}

[shader("fragment")]
float4 simple_shader_frag(Varying v) : SV_Target { return float4(v.color, 1.0); }
