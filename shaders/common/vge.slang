// What differs between Vulkan and WebGPU, for all Slang shaders. WEB is defined
// when the target is WGSL. The numbers must match src/webgpu/vk_webgpu.cpp.
#pragma once

#ifdef WEB
// 4 bind groups hold 8 descriptor sets, and a Sampler2D also takes the next
// binding for its sampler.
#define BIND(binding_, set_) \
  [[vk::binding((binding_) * 2 + ((set_) % 2) * 400, (set_) / 2)]]
#define PUSH_CONSTANT [[vk::binding(902, 0)]]
// Slang has no constants for this in WGSL. scripts/slang_to_wgsl.py puts some in
// the place of these numbers.
#define GROUP_SIZE(x, y, z) [numthreads(7919, 7907, 7901)]
#else
#define BIND(binding_, set_) [[vk::binding(binding_, set_)]]
#define PUSH_CONSTANT [[vk::push_constant]]
#define GROUP_SIZE(x, y, z) [numthreads(x, y, z)]
#endif

// The y axis of the clip space points down in Vulkan and up in WebGPU.
float4 clipPosition(float4 position) {
#ifdef WEB
  position.y = -position.y;
#endif
  return position;
}

// A float in a buffer that several invocations add to.
struct AtomicFloat {
#if defined(WEB) || defined(NO_FLOAT_ATOMICS)
  Atomic<uint> bits;

  [mutating] float load() { return asfloat(bits.load()); }
  [mutating] void store(float value) { bits.store(asuint(value)); }
  [mutating] void add(float value) {
    uint expected = bits.load();
    while (true) {
      const uint found =
          bits.compareExchange(expected, asuint(asfloat(expected) + value));
      if (found == expected) break;
      expected = found;
    }
  }
#else
  Atomic<float> number;

  [mutating] float load() { return number.load(); }
  [mutating] void store(float value) { number.store(value); }
  [mutating] void add(float value) { number.add(value); }
#endif
};

// inverse(transpose(m)) * normal, Slang has no inverse().
float3 transformNormal(float4x4 m, float3 normal) {
  const float4x4 columns = transpose(m);
  const float3 a = columns[0].xyz, b = columns[1].xyz, c = columns[2].xyz;
  return (cross(b, c) * normal.x + cross(c, a) * normal.y +
          cross(a, b) * normal.z) / dot(a, cross(b, c));
}

uint countOf<T>(StructuredBuffer<T> buffer) {
  uint count, stride;
  buffer.GetDimensions(count, stride);
  return count;
}
uint countOf<T>(RWStructuredBuffer<T> buffer) {
  uint count, stride;
  buffer.GetDimensions(count, stride);
  return count;
}
