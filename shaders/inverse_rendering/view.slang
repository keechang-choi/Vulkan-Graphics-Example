// The window: 3 x 2 pictures that the compute shaders have written

[[vk::binding(0)]] StructuredBuffer<float4> image;
[[vk::binding(1)]] StructuredBuffer<float> pictures;  // of step 1

struct View {
  int2 size;
  int step;
  int edgeSize;
  float exposure;
};
[[vk::push_constant]] View view;

struct Corner {
  float4 position : SV_Position;
};

[shader("vertex")]
Corner inverse_show_vert(uint i: SV_VulkanVertexID) {
  Corner corner;
  corner.position =
      float4(float2(float((i << 1) & 2), float(i & 2)) * 2.0 - 1.0, 0.0, 1.0);
  return corner;
}

// Step 1. Above: target, without derivative, soft edge. Below: with the motion
// of the edge. White: both, orange: missing, blue: too much
float3 edges(float2 at) {
  int2 cell = int2(at * float2(3.0, 2.0));
  float2 p = frac(at * float2(3.0, 2.0));
  int place = cell.y * 3 + cell.x;
  if (place > 3) return float3(0.09);
  int n = view.edgeSize;
  int2 pixel = int2(p * float(n));
  int i = pixel.y * n + pixel.x;
  float wanted = pictures[3 * n * n + i];
  if (place == 0) return float3(wanted);
  float c = pictures[(place - 1) * n * n + i];
  return min(c, wanted) * float3(1.0) + max(wanted - c, 0.0) * float3(0.95, 0.45, 0.1) +
         max(c - wanted, 0.0) * float3(0.15, 0.45, 0.95);
}

[shader("fragment")]
float4 inverse_show_frag(Corner input) : SV_Target {
  int2 pixel = min(int2(input.position.xy), view.size - 1);
  if (view.step == 1)
    return float4(edges((float2(pixel) + 0.5) / float2(view.size)), 1.0);
  float4 c = image[pixel.y * view.size.x + pixel.x];
  // w: this is light, not a color to be shown as it is
  float3 light = c.rgb * view.exposure;
  light = light / (1.0 + 0.5 * light);
  return float4(c.w > 0.5 ? pow(light, float3(1.0 / 2.2)) : c.rgb, 1.0);
}
