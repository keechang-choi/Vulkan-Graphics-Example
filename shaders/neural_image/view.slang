// The target and what was learned, next to each other

[[vk::binding(0)]] StructuredBuffer<float4> target;
[[vk::binding(1)]] StructuredBuffer<float4> mlp;
[[vk::binding(2)]] StructuredBuffer<float4> encoded;
[[vk::binding(3)]] StructuredBuffer<float4> grid;
[[vk::binding(4)]] StructuredBuffer<float4> gaussians;

struct View {
  float2 window;
  float2 middle;  // of what is seen, 0 to 1
  float zoom;
  int size;    // of a picture
  int only;    // 0: all methods
  int showError;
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

float3 at(int picture, int2 pixel) {
  int i = pixel.y * view.size + pixel.x;
  switch (picture) {
    case 0: return target[i].rgb;
    case 1: return mlp[i].rgb;
    case 2: return encoded[i].rgb;
    case 3: return grid[i].rgb;
    default: return gaussians[i].rgb;
  }
}

[shader("fragment")]
float4 view_frag(Corner input) : SV_Target {
  // 3 x 2 pictures, the last place is for the UI, or 2 x 1
  float2 cells = view.only == 0 ? float2(3.0, 2.0) : float2(2.0, 1.0);
  float2 cell = view.window / cells;
  int2 which = int2(input.position.xy / cell);
  int picture = which.y * int(cells.x) + which.x;
  if (picture > 4) return float4(0.02, 0.02, 0.02, 1.0);
  if (view.only != 0 && picture == 1) picture = view.only;

  float side = min(cell.x, cell.y) - 4.0;
  float2 p = (input.position.xy - (float2(which) + 0.5) * cell) / side;
  if (max(abs(p.x), abs(p.y)) > 0.5) return float4(0.02, 0.02, 0.02, 1.0);
  int2 pixel = int2(floor((p / view.zoom + view.middle) * float(view.size)));
  if (any(pixel < 0) || any(pixel >= view.size))
    return float4(0.02, 0.02, 0.02, 1.0);
  float3 color = at(picture, pixel);
  if (view.showError == 1 && picture != 0)
    color = min(4.0 * abs(color - at(0, pixel)), 1.0);
  // As in a PNG file, which is what the window expects
  return float4(color, 1.0);
}
