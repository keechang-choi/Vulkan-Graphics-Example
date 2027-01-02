// Shows what is there of the picture so far: a pixel that has not been computed
// yet looks like the one of the coarser picture.

[[vk::binding(0)]] StructuredBuffer<float4> image;
[[vk::binding(1)]] StructuredBuffer<uint> photos;

struct View {
  int2 size;
  int photo;  // -1: the camera is not where one was taken
  int photoSize;
  int show;  // 0: learned, 1: photo, 2: half and half, 3: difference x4
  float split;
};
[[vk::push_constant]] View view;

struct Corner {
  float4 position : SV_Position;
};

[shader("vertex")]
Corner view_vert(uint i: SV_VulkanVertexID) {
  Corner corner;
  corner.position =
      float4(float2(float((i << 1) & 2), float(i & 2)) * 2.0 - 1.0, 0.0, 1.0);
  return corner;
}

float3 learned(int2 pixel) {
  for (int s = 1; s <= 8; s *= 2) {
    int2 p = pixel / s * s;
    float4 c = image[p.y * view.size.x + p.x];
    if (c.w > 0.0) return c.rgb / c.w;
  }
  return float3(0.0);
}

float3 photo(int2 pixel) {
  float side = float(view.size.y);
  float2 at = (float2(pixel) + 0.5 - 0.5 * float2(view.size)) / side + 0.5;
  if (any(at < 0.0) || any(at >= 1.0)) return float3(0.0);
  int2 p = int2(at * float(view.photoSize));
  uint c = photos[(view.photo * view.photoSize + p.y) * view.photoSize + p.x];
  return float3(float(c & 255u), float((c >> 8) & 255u), float((c >> 16) & 255u)) / 255.0;
}

[shader("fragment")]
float4 view_frag(Corner input) : SV_Target {
  int2 pixel = min(int2(input.position.xy), view.size - 1);
  float3 color = learned(pixel);
  if (view.photo >= 0 && view.show > 0) {
    float3 wanted = photo(pixel);
    float x = input.position.x / float(view.size.x);
    if (view.show == 3)
      color = min(4.0 * abs(color - wanted), 1.0);
    else if (view.show == 1 || x > view.split)
      color = wanted;
    if (view.show == 2 && abs(x - view.split) * float(view.size.x) < 1.0)
      color = float3(1.0);
  }
  return float4(color, 1.0);
}
