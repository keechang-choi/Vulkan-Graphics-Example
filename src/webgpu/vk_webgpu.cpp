// The part of the Vulkan API that the examples use, on top of WebGPU, so that
// they build for the browser from the same sources. Not a general Vulkan
// implementation. The ideas:
//
// - Command buffers are lists of functions that vkQueueSubmit() replays into a
//   WGPUCommandEncoder.
// - WebGPU orders the work of its only queue itself and tracks the resource
//   states: barriers, semaphores, fences and layouts have nothing to do.
// - Host visible memory lives in the wasm heap. vkQueueSubmit() uploads what
//   the submitted commands use and what the example has changed.
// - A VkDescriptorSetLayout does not say everything that a WebGPU layout needs
//   (is a storage buffer read-only? which kind of texture?). The WGSL does, so
//   layouts come from the shaders, and bind groups are created when drawing.
// - Shaders are WGSL made by scripts/glsl_to_wgsl.py, which changes binding
//   numbers and replaces points, image atomics and more. Its description lists
//   what this file has to do for them.
// - Nothing can wait for the GPU in a browser. What the GPU writes to host
//   visible memory arrives a few frames later, and vkGetFenceStatus() tells
//   when.
// - Wireframes are drawn as lines, with an index buffer made for them.
//
// Anything unsupported ends in fail(), never in a silently wrong picture.

#include <emscripten/emscripten.h>
#include <vulkan/vulkan.h>
#include <webgpu/webgpu.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

namespace {

[[noreturn]] void fail(const std::string& what) {
  std::fprintf(stderr, "vk_webgpu: not supported: %s\n", what.c_str());
  std::abort();
}

WGPUStringView view(const std::string& s) { return {s.data(), s.size()}; }
std::string str(WGPUStringView s) {
  if (!s.data) return "";
  return s.length == WGPU_STRLEN ? std::string(s.data)
                                 : std::string(s.data, s.length);
}

constexpr uint64_t alignUp(uint64_t value, uint64_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

// ---- Objects ----------------------------------------------------------------
// Non-dispatchable handles are 64-bit integers on a 32-bit platform.
template <typename T, typename Handle>
T* from(Handle handle) {
  return reinterpret_cast<T*>(static_cast<uintptr_t>(handle));
}
template <typename Handle, typename T>
Handle to(T* object) {
  return static_cast<Handle>(reinterpret_cast<uintptr_t>(object));
}

// Numbers that scripts/glsl_to_wgsl.py uses too.
constexpr uint32_t kSetStride = 400;
constexpr uint32_t kViewportBinding = 900;
constexpr uint32_t kPushConstantBinding = 902;
uint32_t setOf(uint32_t group, uint32_t binding) {
  return 2 * group + binding / kSetStride;
}
uint32_t bindingOf(uint32_t binding) { return binding % kSetStride / 2; }

// Also the alignment that every device allows for offsets of uniform buffers.
constexpr uint32_t kPushConstantSize = 256;

struct Memory {
  std::unique_ptr<uint8_t[]> host;  // only for host visible types
};

struct Buffer {
  WGPUBuffer gpu = nullptr;
  uint64_t size = 0;
  Memory* memory = nullptr;
  uint64_t offset = 0;
  // What the GPU has, to skip uploads. Only for small buffers.
  std::vector<uint8_t> uploaded;
  // Of index buffers, for wireframes.
  bool isIndexBuffer = false;
  std::vector<uint8_t> indices;
  WGPUBuffer wireframe = nullptr;

  void dropWireframe() {
    if (wireframe) wgpuBufferRelease(wireframe);
    wireframe = nullptr;
  }
  uint8_t* host() const {
    return memory && memory->host ? memory->host.get() + offset : nullptr;
  }
};

struct Image {
  WGPUTexture gpu = nullptr;
  // Instead of a texture: size (ivec4) and texels, see usesTexelBuffer().
  WGPUBuffer texels = nullptr;
  VkImageCreateInfo info{};
  // Swapchain images get another texture in every frame.
  bool presentable = false;
  uint32_t generation = 0;
};

struct ImageView {
  Image* image;
  VkImageViewCreateInfo info;
  WGPUTextureView gpu = nullptr;
  uint32_t generation = 0;
};

struct Sampler {
  WGPUSampler gpu;
};

struct Binding {
  uint32_t group;
  uint32_t binding;  // number in the WGSL
  WGPUBindGroupLayoutEntry layout;
};

struct ShaderModule {
  WGPUShaderModule gpu = nullptr;
  std::vector<Binding> bindings;
  std::set<uint32_t> overrides;
};

struct SetLayout {
  std::map<uint32_t, VkDescriptorType> bindings;
};

struct PipelineLayout {
  std::vector<SetLayout*> sets;
};

// Shared between pipelines with equal layouts, so that bind groups are too.
struct GroupLayout {
  WGPUBindGroupLayout gpu;
  std::vector<WGPUBindGroupLayoutEntry> entries;
};

struct Descriptor {
  VkDescriptorType type;
  Buffer* buffer = nullptr;
  uint64_t offset = 0;
  uint64_t range = 0;
  ImageView* view = nullptr;
  Sampler* sampler = nullptr;
};

struct DescriptorSet;
// Two descriptor sets share a group, WebGPU has only 4.
struct GroupKey {
  const GroupLayout* layout;
  std::array<DescriptorSet*, 2> sets;
  WGPUBuffer viewport;
  WGPUBuffer pushConstants;
  bool operator<(const GroupKey& o) const {
    return std::tie(layout, sets, viewport, pushConstants) <
           std::tie(o.layout, o.sets, o.viewport, o.pushConstants);
  }
};
std::map<GroupKey, WGPUBindGroup>& bindGroups() {
  static std::map<GroupKey, WGPUBindGroup> groups;
  return groups;
}

struct DescriptorSet {
  SetLayout* layout;
  std::map<uint32_t, Descriptor> descriptors;
  std::set<GroupKey> groups;

  void dropGroups() {
    for (const GroupKey& key : groups) {
      const auto found = bindGroups().find(key);
      if (found == bindGroups().end()) continue;  // dropped by the other set
      wgpuBindGroupRelease(found->second);
      bindGroups().erase(found);
    }
    groups.clear();
  }
  ~DescriptorSet() { dropGroups(); }
};

struct DescriptorPool {
  std::set<DescriptorSet*> sets;
};

struct RenderPass {
  std::vector<VkAttachmentDescription> attachments;
  std::vector<uint32_t> colors;
  std::vector<uint32_t> resolves;  // empty, or one for each color
  uint32_t depth = VK_ATTACHMENT_UNUSED;
};

struct Framebuffer {
  std::vector<ImageView*> views;
  uint32_t width, height;
};

struct Pipeline {
  WGPURenderPipeline render = nullptr;
  WGPUComputePipeline compute = nullptr;
  std::vector<const GroupLayout*> groups;
  bool usesPushConstants = false;
  std::optional<VkViewport> viewport;
  std::optional<VkRect2D> scissor;
  std::optional<uint32_t> stencilReference;  // if it is not dynamic
  // Each vertex becomes an instance with this number of vertices: 6 for points,
  // 2 where a geometry shader draws a line for each vertex.
  uint32_t expand = 0;
  bool wireframe = false;
};

struct Replay;
struct CommandBuffer {
  std::vector<std::function<void(Replay&)>> commands;
  std::set<Buffer*> hostInputs;  // buffers whose content may come from the host
};
struct CommandPool {
  std::set<CommandBuffer*> buffers;
};

struct Fence {
  // Copies to the host that have not arrived.
  std::shared_ptr<int> pending = std::make_shared<int>(0);
};

struct Surface {
  WGPUSurface gpu;
};

struct Swapchain {
  Surface* surface;
  std::vector<Image*> images;
  uint32_t next = 0;
};

struct Device {
  WGPUInstance instance;
  WGPUDevice gpu;
  WGPUQueue queue;
  WGPULimits limits = WGPU_LIMITS_INIT;
  std::string name;
  std::map<std::string, std::unique_ptr<GroupLayout>> groupLayouts;
};

Device& device() {
  static Device* d = [] {
    auto* created = new Device;
    // Requested by the page (web/vge.js), because that is asynchronous.
    created->gpu = emscripten_webgpu_get_device();
    created->instance = wgpuCreateInstance(nullptr);
    created->queue = wgpuDeviceGetQueue(created->gpu);
    wgpuDeviceGetLimits(created->gpu, &created->limits);
    WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
    wgpuDeviceGetAdapterInfo(created->gpu, &info);
    created->name = "WebGPU";
    for (const std::string& part : {str(info.vendor), str(info.architecture)})
      if (!part.empty()) created->name += " " + part;
    return created;
  }();
  return *d;
}

// ---- Enums ------------------------------------------------------------------
struct FormatInfo {
  WGPUTextureFormat gpu;
  uint32_t texelSize;
};
FormatInfo formatInfo(VkFormat format) {
  switch (format) {
    case VK_FORMAT_R8_UNORM:
      return {WGPUTextureFormat_R8Unorm, 1};
    case VK_FORMAT_R8G8_UNORM:
      return {WGPUTextureFormat_RG8Unorm, 2};
    case VK_FORMAT_R8G8B8A8_UNORM:
      return {WGPUTextureFormat_RGBA8Unorm, 4};
    case VK_FORMAT_R8G8B8A8_SRGB:
      return {WGPUTextureFormat_RGBA8UnormSrgb, 4};
    case VK_FORMAT_B8G8R8A8_UNORM:
      return {WGPUTextureFormat_BGRA8Unorm, 4};
    case VK_FORMAT_R16_SFLOAT:
      return {WGPUTextureFormat_R16Float, 2};
    case VK_FORMAT_R16G16_SFLOAT:
      return {WGPUTextureFormat_RG16Float, 4};
    case VK_FORMAT_R16G16B16A16_SFLOAT:
      return {WGPUTextureFormat_RGBA16Float, 8};
    case VK_FORMAT_R16G16B16A16_UNORM:
      // Optional in WebGPU. Converted when uploading, see toHalfFloats().
      return {WGPUTextureFormat_RGBA16Float, 8};
    case VK_FORMAT_R32_SFLOAT:
      return {WGPUTextureFormat_R32Float, 4};
    case VK_FORMAT_R32_UINT:
      return {WGPUTextureFormat_R32Uint, 4};
    case VK_FORMAT_R32G32B32A32_SFLOAT:
      return {WGPUTextureFormat_RGBA32Float, 16};
    case VK_FORMAT_D16_UNORM:
      return {WGPUTextureFormat_Depth16Unorm, 2};
    case VK_FORMAT_D32_SFLOAT:
      return {WGPUTextureFormat_Depth32Float, 4};
    case VK_FORMAT_D24_UNORM_S8_UINT:
      return {WGPUTextureFormat_Depth24PlusStencil8, 0};
    default:
      return {WGPUTextureFormat_Undefined, 0};
  }
}
FormatInfo requireFormat(VkFormat format) {
  FormatInfo info = formatInfo(format);
  if (info.gpu == WGPUTextureFormat_Undefined)
    fail("format " + std::to_string(format));
  return info;
}
bool isDepth(VkFormat format) {
  return format == VK_FORMAT_D16_UNORM || format == VK_FORMAT_D32_SFLOAT ||
         format == VK_FORMAT_D24_UNORM_S8_UINT;
}
bool hasStencil(VkFormat format) {
  return format == VK_FORMAT_D24_UNORM_S8_UINT;
}

WGPUVertexFormat vertexFormat(VkFormat format) {
  switch (format) {
    case VK_FORMAT_R32_SFLOAT:
      return WGPUVertexFormat_Float32;
    case VK_FORMAT_R32G32_SFLOAT:
      return WGPUVertexFormat_Float32x2;
    case VK_FORMAT_R32G32B32_SFLOAT:
      return WGPUVertexFormat_Float32x3;
    case VK_FORMAT_R32G32B32A32_SFLOAT:
      return WGPUVertexFormat_Float32x4;
    case VK_FORMAT_R32_UINT:
      return WGPUVertexFormat_Uint32;
    case VK_FORMAT_R8G8B8A8_UNORM:
      return WGPUVertexFormat_Unorm8x4;
    default:
      fail("vertex format " + std::to_string(format));
  }
}

WGPUCompareFunction compareFunction(VkCompareOp op) {
  switch (op) {
    case VK_COMPARE_OP_NEVER:
      return WGPUCompareFunction_Never;
    case VK_COMPARE_OP_LESS:
      return WGPUCompareFunction_Less;
    case VK_COMPARE_OP_EQUAL:
      return WGPUCompareFunction_Equal;
    case VK_COMPARE_OP_LESS_OR_EQUAL:
      return WGPUCompareFunction_LessEqual;
    case VK_COMPARE_OP_GREATER:
      return WGPUCompareFunction_Greater;
    case VK_COMPARE_OP_NOT_EQUAL:
      return WGPUCompareFunction_NotEqual;
    case VK_COMPARE_OP_GREATER_OR_EQUAL:
      return WGPUCompareFunction_GreaterEqual;
    case VK_COMPARE_OP_ALWAYS:
      return WGPUCompareFunction_Always;
    default:
      fail("compare operation");
  }
}

WGPUStencilOperation stencilOperation(VkStencilOp op) {
  switch (op) {
    case VK_STENCIL_OP_KEEP:
      return WGPUStencilOperation_Keep;
    case VK_STENCIL_OP_ZERO:
      return WGPUStencilOperation_Zero;
    case VK_STENCIL_OP_REPLACE:
      return WGPUStencilOperation_Replace;
    case VK_STENCIL_OP_INCREMENT_AND_CLAMP:
      return WGPUStencilOperation_IncrementClamp;
    case VK_STENCIL_OP_DECREMENT_AND_CLAMP:
      return WGPUStencilOperation_DecrementClamp;
    case VK_STENCIL_OP_INVERT:
      return WGPUStencilOperation_Invert;
    case VK_STENCIL_OP_INCREMENT_AND_WRAP:
      return WGPUStencilOperation_IncrementWrap;
    case VK_STENCIL_OP_DECREMENT_AND_WRAP:
      return WGPUStencilOperation_DecrementWrap;
    default:
      fail("stencil operation");
  }
}
WGPUStencilFaceState stencilFace(const VkStencilOpState& state) {
  WGPUStencilFaceState face = WGPU_STENCIL_FACE_STATE_INIT;
  face.compare = compareFunction(state.compareOp);
  face.failOp = stencilOperation(state.failOp);
  face.depthFailOp = stencilOperation(state.depthFailOp);
  face.passOp = stencilOperation(state.passOp);
  return face;
}

WGPUBlendFactor blendFactor(VkBlendFactor factor) {
  switch (factor) {
    case VK_BLEND_FACTOR_ZERO:
      return WGPUBlendFactor_Zero;
    case VK_BLEND_FACTOR_ONE:
      return WGPUBlendFactor_One;
    case VK_BLEND_FACTOR_SRC_COLOR:
      return WGPUBlendFactor_Src;
    case VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR:
      return WGPUBlendFactor_OneMinusSrc;
    case VK_BLEND_FACTOR_DST_COLOR:
      return WGPUBlendFactor_Dst;
    case VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR:
      return WGPUBlendFactor_OneMinusDst;
    case VK_BLEND_FACTOR_SRC_ALPHA:
      return WGPUBlendFactor_SrcAlpha;
    case VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA:
      return WGPUBlendFactor_OneMinusSrcAlpha;
    case VK_BLEND_FACTOR_DST_ALPHA:
      return WGPUBlendFactor_DstAlpha;
    case VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA:
      return WGPUBlendFactor_OneMinusDstAlpha;
    default:
      fail("blend factor");
  }
}
WGPUBlendComponent blendComponent(VkBlendFactor src, VkBlendFactor dst,
                                  VkBlendOp op) {
  WGPUBlendComponent c = WGPU_BLEND_COMPONENT_INIT;
  c.srcFactor = blendFactor(src);
  c.dstFactor = blendFactor(dst);
  switch (op) {
    case VK_BLEND_OP_ADD:
      c.operation = WGPUBlendOperation_Add;
      break;
    case VK_BLEND_OP_SUBTRACT:
      c.operation = WGPUBlendOperation_Subtract;
      break;
    case VK_BLEND_OP_REVERSE_SUBTRACT:
      c.operation = WGPUBlendOperation_ReverseSubtract;
      break;
    case VK_BLEND_OP_MIN:
    case VK_BLEND_OP_MAX:
      c.operation = op == VK_BLEND_OP_MIN ? WGPUBlendOperation_Min
                                          : WGPUBlendOperation_Max;
      c.srcFactor = c.dstFactor = WGPUBlendFactor_One;
      break;
    default:
      fail("blend operation");
  }
  return c;
}

WGPUPrimitiveTopology topology(VkPrimitiveTopology t) {
  switch (t) {
    case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
      return WGPUPrimitiveTopology_LineList;
    case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
      return WGPUPrimitiveTopology_LineStrip;
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
      return WGPUPrimitiveTopology_TriangleList;
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
      return WGPUPrimitiveTopology_TriangleStrip;
    default:
      fail("primitive topology " + std::to_string(t));
  }
}

WGPUShaderStage shaderStages(VkShaderStageFlags stages) {
  WGPUShaderStage result = WGPUShaderStage_None;
  if (stages & VK_SHADER_STAGE_VERTEX_BIT) result |= WGPUShaderStage_Vertex;
  if (stages & VK_SHADER_STAGE_FRAGMENT_BIT) result |= WGPUShaderStage_Fragment;
  if (stages & VK_SHADER_STAGE_COMPUTE_BIT) result |= WGPUShaderStage_Compute;
  return result;
}

// ---- Resources --------------------------------------------------------------
std::set<Buffer*>& liveBuffers() {
  static std::set<Buffer*> buffers;
  return buffers;
}

// Images that shaders only use as storage: WebGPU has no atomics for them, and
// can read and write only few formats in the same shader.
bool usesTexelBuffer(const VkImageCreateInfo& info) {
  return (info.usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
         !(info.usage & (VK_IMAGE_USAGE_SAMPLED_BIT |
                         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) &&
         (info.format == VK_FORMAT_R32_UINT ||
          info.format == VK_FORMAT_R8G8B8A8_UNORM);
}

// The size of the viewport, for shaders that draw points. One buffer for each
// size, so that a frame can use several.
WGPUBuffer viewportBuffer(float width, float height) {
  static std::map<std::pair<float, float>, WGPUBuffer> buffers;
  WGPUBuffer& buffer = buffers[{width, height}];
  if (!buffer) {
    WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
    d.size = 16;
    d.usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;
    buffer = wgpuDeviceCreateBuffer(device().gpu, &d);
    const float data[4] = {width, height, 0.f, 0.f};
    wgpuQueueWriteBuffer(device().queue, buffer, 0, data, sizeof(data));
  }
  return buffer;
}

WGPUTextureView gpuView(ImageView& v) {
  if (v.gpu && v.generation == v.image->generation) return v.gpu;
  if (v.gpu) wgpuTextureViewRelease(v.gpu);
  const auto& range = v.info.subresourceRange;
  const auto& image = v.image->info;
  WGPUTextureViewDescriptor d = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
  d.format = requireFormat(v.info.format).gpu;
  switch (v.info.viewType) {
    case VK_IMAGE_VIEW_TYPE_2D:
      d.dimension = WGPUTextureViewDimension_2D;
      break;
    case VK_IMAGE_VIEW_TYPE_CUBE:
      d.dimension = WGPUTextureViewDimension_Cube;
      break;
    case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
      d.dimension = WGPUTextureViewDimension_2DArray;
      break;
    case VK_IMAGE_VIEW_TYPE_3D:
      d.dimension = WGPUTextureViewDimension_3D;
      break;
    default:
      fail("image view type");
  }
  d.baseMipLevel = range.baseMipLevel;
  d.mipLevelCount = range.levelCount == VK_REMAINING_MIP_LEVELS
                        ? image.mipLevels - range.baseMipLevel
                        : range.levelCount;
  d.baseArrayLayer = range.baseArrayLayer;
  d.arrayLayerCount = range.layerCount == VK_REMAINING_ARRAY_LAYERS
                          ? image.arrayLayers - range.baseArrayLayer
                          : range.layerCount;
  if (hasStencil(v.info.format) &&
      range.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT &&
      (image.usage & VK_IMAGE_USAGE_SAMPLED_BIT)) {
    fail("sampling a depth-stencil image");
  }
  v.gpu = wgpuTextureCreateView(v.image->gpu, &d);
  v.generation = v.image->generation;
  return v.gpu;
}

// Bigger buffers are uploaded with every submit that uses them. In practice
// these are staging buffers, which are used once.
constexpr uint64_t kMaxComparedSize = 1 << 20;

void upload(Buffer& b) {
  const uint8_t* host = b.host();
  if (!host) return;
  const size_t size = static_cast<size_t>(alignUp(b.size, 4));
  if (size <= kMaxComparedSize) {
    if (b.uploaded.size() == size &&
        std::memcmp(b.uploaded.data(), host, size) == 0) {
      return;
    }
    b.uploaded.assign(host, host + size);
  }
  b.dropWireframe();
  wgpuQueueWriteBuffer(device().queue, b.gpu, 0, host, size);
}

const GroupLayout* groupLayout(std::vector<WGPUBindGroupLayoutEntry> entries) {
  std::ostringstream key;
  for (const auto& e : entries) {
    key << e.binding << ',' << e.visibility << ',' << e.buffer.type << ','
        << e.buffer.hasDynamicOffset << ',' << e.sampler.type << ','
        << e.texture.sampleType << ',' << e.texture.viewDimension << ','
        << e.storageTexture.access << ',' << e.storageTexture.format << ';';
  }
  auto& layout = device().groupLayouts[key.str()];
  if (!layout) {
    WGPUBindGroupLayoutDescriptor d = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
    d.entryCount = entries.size();
    d.entries = entries.data();
    layout = std::make_unique<GroupLayout>(GroupLayout{
        wgpuDeviceCreateBindGroupLayout(device().gpu, &d), entries});
  }
  return layout.get();
}

WGPUBindGroup bindGroup(const GroupKey& key, uint32_t groupIndex) {
  const auto cached = bindGroups().find(key);
  if (cached != bindGroups().end()) return cached->second;

  std::vector<WGPUBindGroupEntry> entries;
  for (const auto& e : key.layout->entries) {
    WGPUBindGroupEntry entry = WGPU_BIND_GROUP_ENTRY_INIT;
    entry.binding = e.binding;
    if (e.binding == kViewportBinding || e.binding == kPushConstantBinding) {
      const bool isViewport = e.binding == kViewportBinding;
      entry.buffer = isViewport ? key.viewport : key.pushConstants;
      entry.size = isViewport ? 16 : kPushConstantSize;
      entries.push_back(entry);
      continue;
    }
    const uint32_t setIndex = setOf(groupIndex, e.binding);
    const std::string name = "descriptor " +
                             std::to_string(bindingOf(e.binding)) + " of set " +
                             std::to_string(setIndex);
    const DescriptorSet* set = key.sets[setIndex % 2];
    if (!set) fail(name + ": the set is not bound");
    const auto found = set->descriptors.find(bindingOf(e.binding));
    if (found == set->descriptors.end()) fail(name + " was not written");
    const Descriptor& descriptor = found->second;
    if (e.buffer.type != WGPUBufferBindingType_BindingNotUsed) {
      if (descriptor.view) {
        entry.buffer = descriptor.view->image->texels;
        if (!entry.buffer) fail(name + ": this use of a storage image");
        entry.size = wgpuBufferGetSize(entry.buffer);
        entries.push_back(entry);
        continue;
      }
      entry.buffer = descriptor.buffer->gpu;
      entry.offset = descriptor.offset;
      const uint64_t available =
          wgpuBufferGetSize(entry.buffer) - descriptor.offset;
      // WGSL rounds the size of a uniform struct up to 16 bytes, C++ does not.
      entry.size =
          descriptor.range == VK_WHOLE_SIZE
              ? available
              : std::min(
                    alignUp(descriptor.range,
                            e.buffer.type == WGPUBufferBindingType_Uniform ? 16
                                                                           : 4),
                    available);
    } else if (e.sampler.type != WGPUSamplerBindingType_BindingNotUsed) {
      entry.sampler = descriptor.sampler->gpu;
    } else {
      if (!descriptor.view->image->gpu) fail(name + ": texture access");
      entry.textureView = gpuView(*descriptor.view);
    }
    entries.push_back(entry);
  }
  WGPUBindGroupDescriptor d = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
  d.layout = key.layout->gpu;
  d.entryCount = entries.size();
  d.entries = entries.data();
  for (DescriptorSet* set : key.sets)
    if (set) set->groups.insert(key);
  return bindGroups()[key] = wgpuDeviceCreateBindGroup(device().gpu, &d);
}

// Every triangle a, b, c of the index buffer becomes the lines ab, bc, ca.
WGPUBuffer wireframeIndices(Buffer& b, VkIndexType type) {
  if (b.wireframe) return b.wireframe;
  const uint8_t* source = b.host() ? b.host() : b.indices.data();
  if (!b.host() && b.indices.empty()) fail("wireframe without known indices");
  const bool small = type == VK_INDEX_TYPE_UINT16;
  const size_t count = static_cast<size_t>(b.size) / (small ? 2 : 4) / 3 * 3;
  std::vector<uint32_t> lines;
  lines.reserve(count * 2);
  const auto index = [&](size_t i) -> uint32_t {
    return small ? reinterpret_cast<const uint16_t*>(source)[i]
                 : reinterpret_cast<const uint32_t*>(source)[i];
  };
  for (size_t i = 0; i < count; i += 3)
    for (size_t j = 0; j < 3; j++) {
      lines.push_back(index(i + j));
      lines.push_back(index(i + (j + 1) % 3));
    }
  WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
  d.size = std::max<size_t>(lines.size() * 4, 4);
  d.usage = WGPUBufferUsage_Index | WGPUBufferUsage_CopyDst;
  b.wireframe = wgpuDeviceCreateBuffer(device().gpu, &d);
  wgpuQueueWriteBuffer(device().queue, b.wireframe, 0, lines.data(),
                       lines.size() * 4);
  return b.wireframe;
}

// The same for draws without an index buffer, for at least this many vertices.
WGPUBuffer wireframeSequence(uint32_t vertices) {
  static WGPUBuffer buffer = nullptr;
  static uint32_t capacity = 0;
  if (vertices <= capacity) return buffer;
  capacity = std::max(vertices, capacity * 2) / 3 * 3 + 3;
  std::vector<uint32_t> lines;
  lines.reserve(size_t{capacity} * 2);
  for (uint32_t i = 0; i < capacity; i += 3)
    lines.insert(lines.end(), {i, i + 1, i + 1, i + 2, i + 2, i});
  if (buffer) wgpuBufferRelease(buffer);
  WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
  d.size = lines.size() * 4;
  d.usage = WGPUBufferUsage_Index | WGPUBufferUsage_CopyDst;
  buffer = wgpuDeviceCreateBuffer(device().gpu, &d);
  wgpuQueueWriteBuffer(device().queue, buffer, 0, lines.data(), d.size);
  return buffer;
}

// ---- Copies to the host -----------------------------------------------------
struct Readback {
  WGPUBuffer staging;
  size_t size;
  std::function<void(const uint8_t*)> deliver;
};
// Those of one submit arrive together, so that they belong to each other.
struct ReadbackGroup {
  std::vector<Readback> readbacks;
  std::shared_ptr<int> pending;  // of the fence, may be null
  size_t missing = 0;
  bool failed = false;

  void arrived() {
    if (--missing > 0) return;
    for (Readback& r : readbacks) {
      if (!failed)
        r.deliver(static_cast<const uint8_t*>(
            wgpuBufferGetConstMappedRange(r.staging, 0, r.size)));
      wgpuBufferRelease(r.staging);
    }
    if (pending) --*pending;
    delete this;
  }
};

WGPUBuffer createStaging(uint64_t size) {
  WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
  d.size = size;
  d.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
  return wgpuDeviceCreateBuffer(device().gpu, &d);
}

// After the submit.
void startReadbacks(std::vector<Readback> readbacks,
                    const std::shared_ptr<int>& pending) {
  if (readbacks.empty()) return;
  if (pending) ++*pending;
  auto* group = new ReadbackGroup{std::move(readbacks), pending};
  group->missing = group->readbacks.size();
  // A copy: the group may be gone after the last callback.
  std::vector<std::pair<WGPUBuffer, size_t>> buffers;
  for (const Readback& r : group->readbacks)
    buffers.emplace_back(r.staging, r.size);
  for (const auto& [staging, size] : buffers) {
    WGPUBufferMapCallbackInfo callback = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    callback.mode = WGPUCallbackMode_AllowSpontaneous;
    callback.userdata1 = group;
    callback.callback = [](WGPUMapAsyncStatus status, WGPUStringView message,
                           void* userdata, void*) {
      auto* group = static_cast<ReadbackGroup*>(userdata);
      if (status != WGPUMapAsyncStatus_Success) {
        group->failed = true;
        std::fprintf(stderr, "vk_webgpu: reading back: %s\n",
                     str(message).c_str());
      }
      group->arrived();
    };
    wgpuBufferMapAsync(staging, WGPUMapMode_Read, 0, size, callback);
  }
}

// ---- Push constants ---------------------------------------------------------
// Every change gets another part of a uniform buffer. The buffers are filled
// right before the submit, and used again by the next one.
struct PushConstants {
  static constexpr uint32_t kSlots = 256;
  struct Chunk {
    WGPUBuffer gpu;
    std::vector<uint8_t> data;
  };
  std::vector<Chunk> chunks;
  uint32_t used = 0;  // slots

  struct Slot {
    WGPUBuffer buffer;
    uint32_t offset;
  };
  Slot add(const std::array<uint8_t, kPushConstantSize>& values) {
    const uint32_t chunk = used / kSlots;
    if (chunk == chunks.size()) {
      WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
      d.size = kSlots * kPushConstantSize;
      d.usage = WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst;
      chunks.push_back({wgpuDeviceCreateBuffer(device().gpu, &d),
                        std::vector<uint8_t>(kSlots * kPushConstantSize)});
    }
    const uint32_t offset = used++ % kSlots * kPushConstantSize;
    std::copy(values.begin(), values.end(),
              chunks[chunk].data.begin() + offset);
    return {chunks[chunk].gpu, offset};
  }
  void upload() {
    for (uint32_t i = 0; i * kSlots < used; i++) {
      const uint32_t slots = std::min(used - i * kSlots, kSlots);
      wgpuQueueWriteBuffer(device().queue, chunks[i].gpu, 0,
                           chunks[i].data.data(), slots * kPushConstantSize);
    }
    used = 0;
  }
};
PushConstants& pushConstantBuffers() {
  static PushConstants p;
  return p;
}

// ---- Replaying command buffers ----------------------------------------------
struct BindPoint {
  Pipeline* pipeline = nullptr;
  struct Set {
    DescriptorSet* set = nullptr;
    std::vector<uint32_t> offsets;
  };
  std::array<Set, 8> sets;
  bool dirty = true;
};

struct Replay {
  WGPUCommandEncoder encoder;
  WGPURenderPassEncoder render = nullptr;
  WGPUComputePassEncoder compute = nullptr;
  BindPoint graphicsState, computeState;
  std::array<uint8_t, kPushConstantSize> pushConstants{};
  PushConstants::Slot pushSlot{};
  bool pushConstantsDirty = true;
  // of the framebuffer
  uint32_t width = 0, height = 0;
  VkViewport viewport{};
  struct {
    Buffer* buffer = nullptr;
    VkDeviceSize offset = 0;
    VkIndexType type = VK_INDEX_TYPE_UINT32;
    WGPUBuffer bound = nullptr;
  } indices;
  std::vector<Readback> readbacks;
  std::set<Buffer*> hostOutputs;  // host visible, written by shaders

  void endCompute() {
    if (!compute) return;
    wgpuComputePassEncoderEnd(compute);
    wgpuComputePassEncoderRelease(compute);
    compute = nullptr;
  }
  WGPUCommandEncoder transfer() {
    endCompute();
    return encoder;
  }

  template <typename SetGroup>
  void bindGroups(BindPoint& state, const SetGroup& setGroup) {
    if (!state.pipeline) fail("draw or dispatch without a pipeline");
    if (state.pipeline->usesPushConstants && pushConstantsDirty) {
      pushSlot = pushConstantBuffers().add(pushConstants);
      pushConstantsDirty = false;
      graphicsState.dirty = computeState.dirty = true;
    }
    if (!state.dirty) return;
    state.dirty = false;
    for (uint32_t i = 0; i < state.pipeline->groups.size(); i++) {
      const GroupLayout* layout = state.pipeline->groups[i];
      GroupKey key{layout, {}, nullptr, nullptr};
      std::vector<uint32_t> offsets;
      for (const auto& e : layout->entries) {
        if (e.binding == kViewportBinding) {
          key.viewport = viewportBuffer(viewport.width, viewport.height);
          continue;
        }
        if (e.binding == kPushConstantBinding) {
          key.pushConstants = pushSlot.buffer;
          offsets.push_back(pushSlot.offset);
          continue;
        }
        const uint32_t setIndex = setOf(i, e.binding);
        const auto& bound = state.sets[setIndex];
        if (!bound.set) fail("set " + std::to_string(setIndex) + " not bound");
        // Only what the shaders use: others may be gone already.
        key.sets[setIndex % 2] = bound.set;
        const uint32_t binding = bindingOf(e.binding);
        if (e.buffer.hasDynamicOffset) {
          size_t position = 0;
          for (const auto& [other, type] : bound.set->layout->bindings) {
            if (other == binding) break;
            position += type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
                        type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC;
          }
          offsets.push_back(bound.offsets.at(position));
        }
        if (e.buffer.type == WGPUBufferBindingType_Storage) {
          Buffer* buffer = bound.set->descriptors[binding].buffer;
          if (buffer && buffer->host()) hostOutputs.insert(buffer);
        }
      }
      setGroup(i, bindGroup(key, i), offsets);
    }
  }

  // Copies what is in a host visible buffer at the end of this submit.
  void readBack(Buffer* b, uint64_t offset, uint64_t size) {
    size = alignUp(size, 4);
    WGPUBuffer staging = createStaging(size);
    wgpuCommandEncoderCopyBufferToBuffer(transfer(), b->gpu, offset, staging, 0,
                                         size);
    readbacks.push_back({staging, static_cast<size_t>(size),
                         [b, offset, size](const uint8_t* data) {
                           if (!liveBuffers().count(b) || !b->host()) return;
                           const size_t n = static_cast<size_t>(
                               std::min(size, b->size - offset));
                           std::memcpy(b->host() + offset, data, n);
                           // The GPU has it already.
                           if (b->uploaded.size() >= offset + n)
                             std::memcpy(b->uploaded.data() + offset, data, n);
                         }});
  }

  void useIndices(bool wireframe) {
    if (!indices.buffer) fail("indexed draw without an index buffer");
    WGPUBuffer wanted = wireframe
                            ? wireframeIndices(*indices.buffer, indices.type)
                            : indices.buffer->gpu;
    if (wireframe && indices.offset != 0) fail("wireframe with an offset");
    if (indices.bound == wanted) return;
    indices.bound = wanted;
    wgpuRenderPassEncoderSetIndexBuffer(
        render, wanted,
        !wireframe && indices.type == VK_INDEX_TYPE_UINT16
            ? WGPUIndexFormat_Uint16
            : WGPUIndexFormat_Uint32,
        indices.offset, WGPU_WHOLE_SIZE);
  }

  void prepareDraw() {
    if (!render) fail("draw outside of a render pass");
    bindGroups(graphicsState, [&](uint32_t i, WGPUBindGroup group,
                                  const std::vector<uint32_t>& offsets) {
      wgpuRenderPassEncoderSetBindGroup(render, i, group, offsets.size(),
                                        offsets.data());
    });
  }

  WGPUComputePassEncoder prepareDispatch() {
    if (!compute) {
      compute = wgpuCommandEncoderBeginComputePass(encoder, nullptr);
      computeState.dirty = true;
      pushConstantsDirty = true;
    }
    if (computeState.dirty && computeState.pipeline)
      wgpuComputePassEncoderSetPipeline(compute,
                                        computeState.pipeline->compute);
    bindGroups(computeState, [&](uint32_t i, WGPUBindGroup group,
                                 const std::vector<uint32_t>& offsets) {
      wgpuComputePassEncoderSetBindGroup(compute, i, group, offsets.size(),
                                         offsets.data());
    });
    return compute;
  }

  void setViewport(const VkViewport& v) {
    // WebGPU has no negative heights: Vulkan code uses them to flip y.
    if (v.height < 0) fail("viewport with a negative height");
    wgpuRenderPassEncoderSetViewport(render, v.x, v.y, v.width, v.height,
                                     v.minDepth, v.maxDepth);
    viewport = v;
    graphicsState.dirty = true;
  }
  void setScissor(const VkRect2D& r) {
    // WebGPU does not allow a scissor beyond the attachments.
    const uint32_t x = std::min<uint32_t>(std::max(r.offset.x, 0), width);
    const uint32_t y = std::min<uint32_t>(std::max(r.offset.y, 0), height);
    wgpuRenderPassEncoderSetScissorRect(render, x, y,
                                        std::min(r.extent.width, width - x),
                                        std::min(r.extent.height, height - y));
  }
};

WGPUTexelCopyTextureInfo textureCopy(Image* image,
                                     const VkImageSubresourceLayers& layers,
                                     const VkOffset3D& offset, uint32_t layer) {
  WGPUTexelCopyTextureInfo info = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
  info.texture = image->gpu;
  info.mipLevel = layers.mipLevel;
  info.origin = {static_cast<uint32_t>(offset.x),
                 static_cast<uint32_t>(offset.y),
                 layers.baseArrayLayer + layer};
  return info;
}

void record(VkCommandBuffer commandBuffer,
            std::function<void(Replay&)> command) {
  reinterpret_cast<CommandBuffer*>(commandBuffer)
      ->commands.push_back(std::move(command));
}
void usesFromHost(VkCommandBuffer commandBuffer, Buffer* buffer) {
  reinterpret_cast<CommandBuffer*>(commandBuffer)->hostInputs.insert(buffer);
}

// ---- Shaders ----------------------------------------------------------------
void reflect(ShaderModule& module, const std::string& wgsl) {
  // Tint writes one declaration per line, always in this form.
  static const std::regex declaration(
      R"(@group\((\d+)u\) @binding\((\d+)u\) var(?:<(\w+)(?:, (\w+))?>)? ?\w+ : ([^;]+);)");
  for (std::sregex_iterator m(wgsl.begin(), wgsl.end(), declaration), end;
       m != end; ++m) {
    Binding b{};
    b.group = std::stoul((*m)[1]);
    b.binding = std::stoul((*m)[2]);
    b.layout = WGPU_BIND_GROUP_LAYOUT_ENTRY_INIT;
    b.layout.binding = b.binding;
    const std::string space = (*m)[3], access = (*m)[4], type = (*m)[5];
    static const std::map<std::string, WGPUTextureFormat> storageFormats{
        {"r32float", WGPUTextureFormat_R32Float},
        {"r32uint", WGPUTextureFormat_R32Uint},
        {"rgba8unorm", WGPUTextureFormat_RGBA8Unorm},
        {"rgba16float", WGPUTextureFormat_RGBA16Float},
        {"rgba32float", WGPUTextureFormat_RGBA32Float}};
    static const std::regex storageTexture(
        R"(texture_storage_([23])d<(\w+), (\w+)>)");
    std::smatch storage;
    if (std::regex_match(type, storage, storageTexture)) {
      const auto format = storageFormats.find(storage[2]);
      if (format == storageFormats.end()) fail("storage texture " + type);
      b.layout.storageTexture.format = format->second;
      b.layout.storageTexture.viewDimension = storage[1] == "3"
                                                  ? WGPUTextureViewDimension_3D
                                                  : WGPUTextureViewDimension_2D;
      b.layout.storageTexture.access =
          storage[3] == "write"  ? WGPUStorageTextureAccess_WriteOnly
          : storage[3] == "read" ? WGPUStorageTextureAccess_ReadOnly
                                 : WGPUStorageTextureAccess_ReadWrite;
    } else if (space == "uniform") {
      b.layout.buffer.type = WGPUBufferBindingType_Uniform;
    } else if (space == "storage") {
      b.layout.buffer.type = access == "read_write"
                                 ? WGPUBufferBindingType_Storage
                                 : WGPUBufferBindingType_ReadOnlyStorage;
    } else if (type == "sampler") {
      b.layout.sampler.type = WGPUSamplerBindingType_Filtering;
    } else if (type == "texture_2d<f32>") {
      b.layout.texture.sampleType = WGPUTextureSampleType_Float;
      b.layout.texture.viewDimension = WGPUTextureViewDimension_2D;
    } else if (type == "texture_2d_array<f32>") {
      b.layout.texture.sampleType = WGPUTextureSampleType_Float;
      b.layout.texture.viewDimension = WGPUTextureViewDimension_2DArray;
    } else if (type == "texture_3d<f32>") {
      b.layout.texture.sampleType = WGPUTextureSampleType_Float;
      b.layout.texture.viewDimension = WGPUTextureViewDimension_3D;
    } else if (type == "texture_cube<f32>") {
      b.layout.texture.sampleType = WGPUTextureSampleType_Float;
      b.layout.texture.viewDimension = WGPUTextureViewDimension_Cube;
    } else {
      fail("shader binding of type " + type);
    }
    module.bindings.push_back(b);
  }
  // Shaders only read textures without a sampler if these may have a depth
  // format, which WebGPU cannot filter.
  for (Binding& b : module.bindings) {
    if (b.layout.texture.sampleType != WGPUTextureSampleType_Float) continue;
    const bool hasSampler = std::any_of(
        module.bindings.begin(), module.bindings.end(), [&](const Binding& o) {
          return o.group == b.group && o.binding == b.binding + 1;
        });
    if (!hasSampler)
      b.layout.texture.sampleType = WGPUTextureSampleType_UnfilterableFloat;
  }
  static const std::regex override(R"(@id\((\d+)u?\) override)");
  for (std::sregex_iterator m(wgsl.begin(), wgsl.end(), override), end;
       m != end; ++m) {
    module.overrides.insert(std::stoul((*m)[1]));
  }
}

std::string readShader(const VkShaderModuleCreateInfo& info) {
  const std::string code(reinterpret_cast<const char*>(info.pCode),
                         info.codeSize);
  constexpr uint32_t kSpirvMagic = 0x07230203;
  if (info.codeSize < 20 || info.pCode[0] != kSpirvMagic) return code;
  // Only the ImGui backend still brings SPIR-V, the build translates it apart.
  constexpr uint32_t kOpEntryPoint = 15;
  const uint32_t* end = info.pCode + info.codeSize / 4;
  for (const uint32_t* word = info.pCode + 5; word < end; word += *word >> 16) {
    if ((*word & 0xffff) != kOpEntryPoint) continue;
    const std::string path = word[1] == 0 ? "/shaders/imgui/imgui.vert.wgsl"
                                          : "/shaders/imgui/imgui.frag.wgsl";
    std::ifstream file(path, std::ios::binary);
    if (!file) fail("missing " + path);
    return {std::istreambuf_iterator<char>(file), {}};
  }
  fail("SPIR-V without an entry point");
}

struct Stage {
  ShaderModule* module;
  std::vector<std::string> names;
  std::vector<WGPUConstantEntry> constants;

  explicit Stage(const VkPipelineShaderStageCreateInfo& info)
      : module(from<ShaderModule>(info.module)) {
    const VkSpecializationInfo* s = info.pSpecializationInfo;
    if (!s) return;
    names.reserve(s->mapEntryCount);
    for (uint32_t i = 0; i < s->mapEntryCount; i++) {
      const VkSpecializationMapEntry& e = s->pMapEntries[i];
      // WebGPU rejects constants that the shader does not have.
      if (!module->overrides.count(e.constantID)) continue;
      if (e.size != 4) fail("specialization constant size");
      int32_t value;
      std::memcpy(&value, static_cast<const char*>(s->pData) + e.offset, 4);
      names.push_back(std::to_string(e.constantID));
      WGPUConstantEntry entry = WGPU_CONSTANT_ENTRY_INIT;
      entry.key = view(names.back());
      entry.value = value;
      constants.push_back(entry);
    }
  }
};

WGPUPipelineLayout createLayout(
    Pipeline& pipeline, const PipelineLayout& layout,
    const std::vector<std::pair<ShaderModule*, WGPUShaderStage>>& stages) {
  // At least one, for the push constants.
  std::vector<std::map<uint32_t, WGPUBindGroupLayoutEntry>> groups(
      std::max<size_t>((layout.sets.size() + 1) / 2, 1));
  for (const auto& [module, stage] : stages) {
    for (const Binding& b : module->bindings) {
      auto [it, isNew] = groups.at(b.group).try_emplace(b.binding, b.layout);
      it->second.visibility |= stage;
      // One stage writes to it, another one only reads.
      if (b.layout.buffer.type == WGPUBufferBindingType_Storage)
        it->second.buffer.type = WGPUBufferBindingType_Storage;
      // One stage has a sampler for it, another one only the declaration.
      if (b.layout.texture.sampleType == WGPUTextureSampleType_Float)
        it->second.texture.sampleType = WGPUTextureSampleType_Float;
      if (b.binding == kViewportBinding) continue;
      if (b.binding == kPushConstantBinding) {
        it->second.buffer.hasDynamicOffset = true;
        pipeline.usesPushConstants = true;
        continue;
      }
      const VkDescriptorType type = layout.sets.at(setOf(b.group, b.binding))
                                        ->bindings.at(bindingOf(b.binding));
      if (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
          type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) {
        it->second.buffer.hasDynamicOffset = true;
      }
    }
  }
  std::vector<WGPUBindGroupLayout> gpuLayouts;
  for (const auto& group : groups) {
    std::vector<WGPUBindGroupLayoutEntry> entries;
    for (const auto& [binding, entry] : group) entries.push_back(entry);
    pipeline.groups.push_back(groupLayout(entries));
    gpuLayouts.push_back(pipeline.groups.back()->gpu);
  }
  WGPUPipelineLayoutDescriptor d = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
  d.bindGroupLayoutCount = gpuLayouts.size();
  d.bindGroupLayouts = gpuLayouts.data();
  return wgpuDeviceCreatePipelineLayout(device().gpu, &d);
}

Pipeline* createGraphicsPipeline(const VkGraphicsPipelineCreateInfo& info) {
  auto pipeline = std::make_unique<Pipeline>();
  const auto& pass = *from<RenderPass>(info.renderPass);

  std::vector<std::pair<ShaderModule*, WGPUShaderStage>> modules;
  std::unique_ptr<Stage> vertex, fragment;
  VkPrimitiveTopology vkTopology = info.pInputAssemblyState->topology;
  if (vkTopology == VK_PRIMITIVE_TOPOLOGY_POINT_LIST) {
    pipeline->expand = 6;
    vkTopology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  }
  for (uint32_t i = 0; i < info.stageCount; i++) {
    const auto& stage = info.pStages[i];
    if (stage.stage == VK_SHADER_STAGE_GEOMETRY_BIT) {
      // The only one of the examples draws a line for each vertex. In the web
      // version its vertex shader does.
      pipeline->expand = 2;
      vkTopology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
      continue;
    }
    if (stage.stage == VK_SHADER_STAGE_VERTEX_BIT)
      vertex = std::make_unique<Stage>(stage);
    else if (stage.stage == VK_SHADER_STAGE_FRAGMENT_BIT)
      fragment = std::make_unique<Stage>(stage);
    else
      fail("shader stage " + std::to_string(stage.stage));
    modules.emplace_back(from<ShaderModule>(stage.module),
                         shaderStages(stage.stage));
  }

  WGPURenderPipelineDescriptor d = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
  d.layout =
      createLayout(*pipeline, *from<PipelineLayout>(info.layout), modules);

  // vertices
  const auto& input = *info.pVertexInputState;
  std::vector<std::vector<WGPUVertexAttribute>> attributes;
  std::vector<WGPUVertexBufferLayout> buffers;
  uint32_t numSlots = 0;
  for (uint32_t i = 0; i < input.vertexBindingDescriptionCount; i++)
    numSlots =
        std::max(numSlots, input.pVertexBindingDescriptions[i].binding + 1);
  attributes.resize(numSlots);
  buffers.resize(numSlots, WGPU_VERTEX_BUFFER_LAYOUT_INIT);
  for (uint32_t i = 0; i < input.vertexAttributeDescriptionCount; i++) {
    const auto& a = input.pVertexAttributeDescriptions[i];
    WGPUVertexAttribute attribute = WGPU_VERTEX_ATTRIBUTE_INIT;
    attribute.format = vertexFormat(a.format);
    attribute.offset = a.offset;
    attribute.shaderLocation = a.location;
    attributes.at(a.binding).push_back(attribute);
  }
  for (uint32_t i = 0; i < input.vertexBindingDescriptionCount; i++) {
    const auto& b = input.pVertexBindingDescriptions[i];
    buffers[b.binding].stepMode =
        b.inputRate == VK_VERTEX_INPUT_RATE_INSTANCE || pipeline->expand
            ? WGPUVertexStepMode_Instance
            : WGPUVertexStepMode_Vertex;
    buffers[b.binding].arrayStride = b.stride;
    buffers[b.binding].attributeCount = attributes[b.binding].size();
    buffers[b.binding].attributes = attributes[b.binding].data();
  }
  d.vertex.module = vertex->module->gpu;
  d.vertex.constantCount = vertex->constants.size();
  d.vertex.constants = vertex->constants.data();
  d.vertex.bufferCount = buffers.size();
  d.vertex.buffers = buffers.data();

  // primitives
  const auto& raster = *info.pRasterizationState;
  if (raster.polygonMode == VK_POLYGON_MODE_LINE &&
      vkTopology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST) {
    pipeline->wireframe = true;
    vkTopology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
  } else if (raster.polygonMode != VK_POLYGON_MODE_FILL && !pipeline->expand) {
    fail("polygon mode");
  }
  if (raster.cullMode == VK_CULL_MODE_FRONT_AND_BACK) fail("cull mode");
  d.primitive.topology = topology(vkTopology);
  if (d.primitive.topology == WGPUPrimitiveTopology_LineStrip ||
      d.primitive.topology == WGPUPrimitiveTopology_TriangleStrip) {
    d.primitive.stripIndexFormat = WGPUIndexFormat_Uint32;
  }
  // The flipped y changes nothing here: the picture on the framebuffer is that
  // of Vulkan, and both define the front face there.
  d.primitive.frontFace = raster.frontFace == VK_FRONT_FACE_CLOCKWISE
                              ? WGPUFrontFace_CW
                              : WGPUFrontFace_CCW;
  d.primitive.cullMode =
      raster.cullMode == VK_CULL_MODE_FRONT_BIT  ? WGPUCullMode_Front
      : raster.cullMode == VK_CULL_MODE_BACK_BIT ? WGPUCullMode_Back
                                                 : WGPUCullMode_None;
  if (pipeline->expand) d.primitive.cullMode = WGPUCullMode_None;
  if (info.pMultisampleState) {
    // WebGPU has 1 or 4 samples.
    const auto& state = *info.pMultisampleState;
    if (state.rasterizationSamples != VK_SAMPLE_COUNT_1_BIT &&
        state.rasterizationSamples != VK_SAMPLE_COUNT_4_BIT)
      fail("this number of samples");
    if (state.sampleShadingEnable) fail("sample shading");
    // The bits have the value of the number.
    d.multisample.count = state.rasterizationSamples;
    if (state.pSampleMask) d.multisample.mask = *state.pSampleMask;
    d.multisample.alphaToCoverageEnabled = state.alphaToCoverageEnable;
  }

  // depth
  WGPUDepthStencilState depth = WGPU_DEPTH_STENCIL_STATE_INIT;
  if (pass.depth != VK_ATTACHMENT_UNUSED) {
    const auto* state = info.pDepthStencilState;
    const bool test = state && state->depthTestEnable;
    depth.format = requireFormat(pass.attachments[pass.depth].format).gpu;
    depth.depthWriteEnabled = test && state->depthWriteEnable
                                  ? WGPUOptionalBool_True
                                  : WGPUOptionalBool_False;
    depth.depthCompare = test ? compareFunction(state->depthCompareOp)
                              : WGPUCompareFunction_Always;
    if (state && state->stencilTestEnable) {
      depth.stencilFront = stencilFace(state->front);
      depth.stencilBack = stencilFace(state->back);
      depth.stencilReadMask = state->front.compareMask;
      depth.stencilWriteMask = state->front.writeMask;
      pipeline->stencilReference = state->front.reference;
    }
    if (raster.depthBiasEnable &&
        d.primitive.topology == WGPUPrimitiveTopology_TriangleList) {
      depth.depthBias = static_cast<int32_t>(raster.depthBiasConstantFactor);
      depth.depthBiasSlopeScale = raster.depthBiasSlopeFactor;
      depth.depthBiasClamp = raster.depthBiasClamp;
    }
    d.depthStencil = &depth;
  }

  // colors
  std::vector<WGPUBlendState> blends(pass.colors.size());
  std::vector<WGPUColorTargetState> targets;
  for (size_t i = 0; i < pass.colors.size(); i++) {
    const auto& state = info.pColorBlendState->pAttachments[i];
    WGPUColorTargetState target = WGPU_COLOR_TARGET_STATE_INIT;
    target.format = requireFormat(pass.attachments[pass.colors[i]].format).gpu;
    // The bits have the same order: r, g, b, a.
    target.writeMask = state.colorWriteMask;
    if (state.blendEnable) {
      blends[i].color =
          blendComponent(state.srcColorBlendFactor, state.dstColorBlendFactor,
                         state.colorBlendOp);
      blends[i].alpha =
          blendComponent(state.srcAlphaBlendFactor, state.dstAlphaBlendFactor,
                         state.alphaBlendOp);
      target.blend = &blends[i];
    }
    targets.push_back(target);
  }
  WGPUFragmentState fragmentState = WGPU_FRAGMENT_STATE_INIT;
  if (fragment) {
    fragmentState.module = fragment->module->gpu;
    fragmentState.constantCount = fragment->constants.size();
    fragmentState.constants = fragment->constants.data();
    fragmentState.targetCount = targets.size();
    fragmentState.targets = targets.data();
    d.fragment = &fragmentState;
  }

  // static viewport and scissor
  bool dynamicViewport = false, dynamicScissor = false;
  if (info.pDynamicState) {
    for (uint32_t i = 0; i < info.pDynamicState->dynamicStateCount; i++) {
      const VkDynamicState state = info.pDynamicState->pDynamicStates[i];
      dynamicViewport |= state == VK_DYNAMIC_STATE_VIEWPORT;
      dynamicScissor |= state == VK_DYNAMIC_STATE_SCISSOR;
      if (state == VK_DYNAMIC_STATE_STENCIL_REFERENCE)
        pipeline->stencilReference.reset();
    }
  }
  if (info.pViewportState) {
    if (!dynamicViewport && info.pViewportState->pViewports)
      pipeline->viewport = info.pViewportState->pViewports[0];
    if (!dynamicScissor && info.pViewportState->pScissors)
      pipeline->scissor = info.pViewportState->pScissors[0];
  }

  pipeline->render = wgpuDeviceCreateRenderPipeline(device().gpu, &d);
  wgpuPipelineLayoutRelease(d.layout);
  return pipeline.release();
}

}  // namespace

// ---- Vulkan functions -------------------------------------------------------
extern "C" {

// -- instance and physical device
VKAPI_ATTR VkResult VKAPI_CALL vkCreateInstance(const VkInstanceCreateInfo*,
                                                const VkAllocationCallbacks*,
                                                VkInstance* instance) {
  *instance = reinterpret_cast<VkInstance>(&device());
  return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroyInstance(VkInstance,
                                             const VkAllocationCallbacks*) {}
VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateInstanceVersion(uint32_t* version) {
  *version = VK_API_VERSION_1_3;
  return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL
vkEnumerateInstanceLayerProperties(uint32_t* count, VkLayerProperties*) {
  *count = 0;
  return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateInstanceExtensionProperties(
    const char*, uint32_t* count, VkExtensionProperties*) {
  *count = 0;
  return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL vkEnumeratePhysicalDevices(
    VkInstance, uint32_t* count, VkPhysicalDevice* devices) {
  *count = 1;
  if (devices) devices[0] = reinterpret_cast<VkPhysicalDevice>(&device());
  return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL vkEnumerateDeviceExtensionProperties(
    VkPhysicalDevice, const char*, uint32_t* count,
    VkExtensionProperties* properties) {
  static const char* names[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME,
                                VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME};
  *count = std::size(names);
  if (properties) {
    for (size_t i = 0; i < std::size(names); i++) {
      properties[i] = {};
      std::strcpy(properties[i].extensionName, names[i]);
      properties[i].specVersion = 1;
    }
  }
  return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL
vkGetPhysicalDeviceProperties(VkPhysicalDevice, VkPhysicalDeviceProperties* p) {
  *p = {};
  p->apiVersion = VK_API_VERSION_1_3;
  // With this type, the memory allocator only takes host visible memory for
  // buffers that the examples write to directly.
  p->deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
  std::snprintf(p->deviceName, sizeof(p->deviceName), "%s",
                device().name.c_str());
  const WGPULimits& l = device().limits;
  VkPhysicalDeviceLimits& v = p->limits;
  v.maxImageDimension2D = l.maxTextureDimension2D;
  v.maxImageDimensionCube = l.maxTextureDimension2D;
  v.maxImageArrayLayers = l.maxTextureArrayLayers;
  v.maxUniformBufferRange = static_cast<uint32_t>(
      std::min<uint64_t>(l.maxUniformBufferBindingSize, UINT32_MAX));
  v.maxStorageBufferRange = static_cast<uint32_t>(
      std::min<uint64_t>(l.maxStorageBufferBindingSize, UINT32_MAX));
  v.maxPushConstantsSize = kPushConstantSize;
  v.maxMemoryAllocationCount = 4096;
  v.maxSamplerAllocationCount = 4000;
  v.bufferImageGranularity = 1;
  v.maxBoundDescriptorSets = l.maxBindGroups;
  v.maxComputeSharedMemorySize = l.maxComputeWorkgroupStorageSize;
  v.maxComputeWorkGroupInvocations = l.maxComputeInvocationsPerWorkgroup;
  for (uint32_t& n : v.maxComputeWorkGroupCount)
    n = l.maxComputeWorkgroupsPerDimension;
  v.maxComputeWorkGroupSize[0] = l.maxComputeWorkgroupSizeX;
  v.maxComputeWorkGroupSize[1] = l.maxComputeWorkgroupSizeY;
  v.maxComputeWorkGroupSize[2] = l.maxComputeWorkgroupSizeZ;
  v.maxSamplerAnisotropy = 16.f;
  v.maxColorAttachments = l.maxColorAttachments;
  v.minMemoryMapAlignment = 64;
  v.minUniformBufferOffsetAlignment = l.minUniformBufferOffsetAlignment;
  v.minStorageBufferOffsetAlignment = l.minStorageBufferOffsetAlignment;
  v.nonCoherentAtomSize = 4;
  v.lineWidthRange[0] = v.lineWidthRange[1] = 1.f;
  v.pointSizeRange[0] = 1.f;
  v.pointSizeRange[1] = 1024.f;
  v.framebufferColorSampleCounts = v.framebufferDepthSampleCounts =
      VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT;
}
VKAPI_ATTR void VKAPI_CALL
vkGetPhysicalDeviceFeatures(VkPhysicalDevice, VkPhysicalDeviceFeatures* f) {
  *f = {};
  f->samplerAnisotropy = VK_TRUE;
  f->independentBlend = VK_TRUE;
  f->fillModeNonSolid = VK_TRUE;
  f->largePoints = VK_TRUE;
  f->geometryShader = VK_TRUE;  // see createGraphicsPipeline()
}
VKAPI_ATTR void VKAPI_CALL
vkGetPhysicalDeviceFeatures2(VkPhysicalDevice d, VkPhysicalDeviceFeatures2* f) {
  vkGetPhysicalDeviceFeatures(d, &f->features);
  for (auto* next = static_cast<VkBaseOutStructure*>(f->pNext); next;
       next = next->pNext) {
    if (next->sType ==
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT) {
      // cloth.comp does it with compare and swap in the web version.
      reinterpret_cast<VkPhysicalDeviceShaderAtomicFloatFeaturesEXT*>(next)
          ->shaderBufferFloat32AtomicAdd = VK_TRUE;
    }
  }
}
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceQueueFamilyProperties(
    VkPhysicalDevice, uint32_t* count, VkQueueFamilyProperties* families) {
  *count = 1;
  if (!families) return;
  families[0] = {};
  families[0].queueFlags =
      VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;
  families[0].queueCount = 1;
  families[0].minImageTransferGranularity = {1, 1, 1};
}

constexpr uint32_t kDeviceMemory = 0;
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceMemoryProperties(
    VkPhysicalDevice, VkPhysicalDeviceMemoryProperties* p) {
  *p = {};
  p->memoryHeapCount = 2;
  p->memoryHeaps[0] = {VkDeviceSize{4} << 30, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
  // Allocated in blocks of an eighth, in the wasm heap.
  p->memoryHeaps[1] = {VkDeviceSize{256} << 20,
                       VK_MEMORY_HEAP_DEVICE_LOCAL_BIT};
  p->memoryTypeCount = 2;
  p->memoryTypes[kDeviceMemory] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0};
  p->memoryTypes[1] = {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                           VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                       1};
}
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceMemoryProperties2(
    VkPhysicalDevice d, VkPhysicalDeviceMemoryProperties2* p) {
  vkGetPhysicalDeviceMemoryProperties(d, &p->memoryProperties);
}
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFormatProperties(
    VkPhysicalDevice, VkFormat format, VkFormatProperties* p) {
  *p = {};
  if (formatInfo(format).gpu == WGPUTextureFormat_Undefined) return;
  p->optimalTilingFeatures =
      VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT |
      VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
      (isDepth(format) ? VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT
                       : VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
                             VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT |
                             VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT |
                             VK_FORMAT_FEATURE_BLIT_SRC_BIT |
                             VK_FORMAT_FEATURE_BLIT_DST_BIT |
                             VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT);
  // Optional, and missing on many phones
  if ((format == VK_FORMAT_R32_SFLOAT ||
       format == VK_FORMAT_R32G32B32A32_SFLOAT) &&
      !wgpuDeviceHasFeature(device().gpu, WGPUFeatureName_Float32Blendable))
    p->optimalTilingFeatures &= ~VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT;
}

// -- device and queue
VKAPI_ATTR VkResult VKAPI_CALL vkCreateDevice(VkPhysicalDevice,
                                              const VkDeviceCreateInfo*,
                                              const VkAllocationCallbacks*,
                                              VkDevice* d) {
  *d = reinterpret_cast<VkDevice>(&device());
  return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroyDevice(VkDevice,
                                           const VkAllocationCallbacks*) {}
VKAPI_ATTR void VKAPI_CALL vkGetDeviceQueue(VkDevice, uint32_t, uint32_t,
                                            VkQueue* queue) {
  *queue = reinterpret_cast<VkQueue>(&device());
}
VKAPI_ATTR VkResult VKAPI_CALL vkDeviceWaitIdle(VkDevice) { return VK_SUCCESS; }
VKAPI_ATTR VkResult VKAPI_CALL vkQueueWaitIdle(VkQueue) { return VK_SUCCESS; }

VKAPI_ATTR VkResult VKAPI_CALL vkQueueSubmit(VkQueue, uint32_t count,
                                             const VkSubmitInfo* submits,
                                             VkFence fence) {
  std::shared_ptr<int> pending;
  if (fence) pending = from<Fence>(fence)->pending;
  for (uint32_t i = 0; i < count; i++) {
    for (uint32_t j = 0; j < submits[i].commandBufferCount; j++) {
      auto* commandBuffer =
          reinterpret_cast<CommandBuffer*>(submits[i].pCommandBuffers[j]);
      // One submit for each: an upload must not overtake earlier commands.
      Replay replay;
      replay.encoder = wgpuDeviceCreateCommandEncoder(device().gpu, nullptr);
      for (Buffer* b : commandBuffer->hostInputs) upload(*b);
      for (const auto& command : commandBuffer->commands) command(replay);
      replay.endCompute();
      for (Buffer* b : replay.hostOutputs) replay.readBack(b, 0, b->size);
      pushConstantBuffers().upload();
      WGPUCommandBuffer finished =
          wgpuCommandEncoderFinish(replay.encoder, nullptr);
      wgpuQueueSubmit(device().queue, 1, &finished);
      wgpuCommandBufferRelease(finished);
      wgpuCommandEncoderRelease(replay.encoder);
      startReadbacks(std::move(replay.readbacks), pending);
    }
  }
  return VK_SUCCESS;
}

// -- synchronization: semaphores do nothing, but must not be null
VKAPI_ATTR VkResult VKAPI_CALL vkCreateSemaphore(VkDevice,
                                                 const VkSemaphoreCreateInfo*,
                                                 const VkAllocationCallbacks*,
                                                 VkSemaphore* semaphore) {
  *semaphore = to<VkSemaphore>(&device());
  return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroySemaphore(VkDevice, VkSemaphore,
                                              const VkAllocationCallbacks*) {}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateFence(VkDevice, const VkFenceCreateInfo*,
                                             const VkAllocationCallbacks*,
                                             VkFence* fence) {
  *fence = to<VkFence>(new Fence);
  return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroyFence(VkDevice, VkFence fence,
                                          const VkAllocationCallbacks*) {
  delete from<Fence>(fence);
}
VKAPI_ATTR VkResult VKAPI_CALL vkGetFenceStatus(VkDevice, VkFence fence) {
  return *from<Fence>(fence)->pending == 0 ? VK_SUCCESS : VK_NOT_READY;
}
// Cannot wait. Whoever reads data of the GPU after this has to check
// vkGetFenceStatus() as well.
VKAPI_ATTR VkResult VKAPI_CALL vkWaitForFences(VkDevice, uint32_t,
                                               const VkFence*, VkBool32,
                                               uint64_t) {
  return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL vkResetFences(VkDevice, uint32_t count,
                                             const VkFence* fences) {
  for (uint32_t i = 0; i < count; i++)
    from<Fence>(fences[i])->pending = std::make_shared<int>(0);
  return VK_SUCCESS;
}

// -- memory
VKAPI_ATTR VkResult VKAPI_CALL
vkAllocateMemory(VkDevice, const VkMemoryAllocateInfo* info,
                 const VkAllocationCallbacks*, VkDeviceMemory* memory) {
  auto* m = new Memory;
  if (info->memoryTypeIndex != kDeviceMemory) {
    // zeroed, like new WebGPU buffers
    m->host.reset(new (std::nothrow)
                      uint8_t[static_cast<size_t>(info->allocationSize)]());
    if (!m->host) {
      delete m;
      return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
  }
  *memory = to<VkDeviceMemory>(m);
  return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkFreeMemory(VkDevice, VkDeviceMemory memory,
                                        const VkAllocationCallbacks*) {
  delete from<Memory>(memory);
}
VKAPI_ATTR VkResult VKAPI_CALL vkMapMemory(VkDevice, VkDeviceMemory memory,
                                           VkDeviceSize offset, VkDeviceSize,
                                           VkMemoryMapFlags, void** data) {
  auto* m = from<Memory>(memory);
  if (!m->host) return VK_ERROR_MEMORY_MAP_FAILED;
  *data = m->host.get() + offset;
  return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkUnmapMemory(VkDevice, VkDeviceMemory) {}
VKAPI_ATTR VkResult VKAPI_CALL
vkFlushMappedMemoryRanges(VkDevice, uint32_t, const VkMappedMemoryRange*) {
  return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL
vkInvalidateMappedMemoryRanges(VkDevice, uint32_t, const VkMappedMemoryRange*) {
  return VK_SUCCESS;
}

// -- buffers
VKAPI_ATTR VkResult VKAPI_CALL vkCreateBuffer(VkDevice,
                                              const VkBufferCreateInfo* info,
                                              const VkAllocationCallbacks*,
                                              VkBuffer* buffer) {
  WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
  // Uniform structs are padded to 16 bytes in WGSL. In storage buffers the size
  // gives the length of arrays, so no more than needed there.
  d.size = alignUp(info->size,
                   info->usage & VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT ? 16 : 4);
  d.usage = WGPUBufferUsage_CopySrc | WGPUBufferUsage_CopyDst;
  if (info->usage & VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT)
    d.usage |= WGPUBufferUsage_Uniform;
  if (info->usage & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)
    d.usage |= WGPUBufferUsage_Storage;
  if (info->usage & VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)
    d.usage |= WGPUBufferUsage_Vertex;
  if (info->usage & VK_BUFFER_USAGE_INDEX_BUFFER_BIT)
    d.usage |= WGPUBufferUsage_Index;
  if (info->usage & VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT)
    d.usage |= WGPUBufferUsage_Indirect;
  auto* b = new Buffer;
  b->size = info->size;
  b->isIndexBuffer = info->usage & VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
  b->gpu = wgpuDeviceCreateBuffer(device().gpu, &d);
  liveBuffers().insert(b);
  *buffer = to<VkBuffer>(b);
  return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroyBuffer(VkDevice, VkBuffer buffer,
                                           const VkAllocationCallbacks*) {
  auto* b = from<Buffer>(buffer);
  if (!b) return;
  // Not wgpuBufferDestroy(): submitted work may still use it.
  wgpuBufferRelease(b->gpu);
  b->dropWireframe();
  liveBuffers().erase(b);
  delete b;
}
VKAPI_ATTR void VKAPI_CALL vkGetBufferMemoryRequirements(
    VkDevice, VkBuffer buffer, VkMemoryRequirements* r) {
  *r = {alignUp(from<Buffer>(buffer)->size, 16), 256, 0b11};
}
VKAPI_ATTR void VKAPI_CALL vkGetBufferMemoryRequirements2(
    VkDevice d, const VkBufferMemoryRequirementsInfo2* info,
    VkMemoryRequirements2* r) {
  vkGetBufferMemoryRequirements(d, info->buffer, &r->memoryRequirements);
}
VKAPI_ATTR void VKAPI_CALL vkGetDeviceBufferMemoryRequirements(
    VkDevice, const VkDeviceBufferMemoryRequirements* info,
    VkMemoryRequirements2* r) {
  r->memoryRequirements = {alignUp(info->pCreateInfo->size, 16), 256, 0b11};
}
VKAPI_ATTR VkResult VKAPI_CALL vkBindBufferMemory(VkDevice, VkBuffer buffer,
                                                  VkDeviceMemory memory,
                                                  VkDeviceSize offset) {
  from<Buffer>(buffer)->memory = from<Memory>(memory);
  from<Buffer>(buffer)->offset = offset;
  return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL vkBindBufferMemory2(
    VkDevice d, uint32_t count, const VkBindBufferMemoryInfo* infos) {
  for (uint32_t i = 0; i < count; i++)
    vkBindBufferMemory(d, infos[i].buffer, infos[i].memory,
                       infos[i].memoryOffset);
  return VK_SUCCESS;
}

// -- images
VKAPI_ATTR VkResult VKAPI_CALL vkCreateImage(VkDevice,
                                             const VkImageCreateInfo* info,
                                             const VkAllocationCallbacks*,
                                             VkImage* image) {
  const bool volume = info->imageType == VK_IMAGE_TYPE_3D;
  if (!volume && info->imageType != VK_IMAGE_TYPE_2D) fail("image type");
  if (usesTexelBuffer(*info)) {
    WGPUBufferDescriptor b = WGPU_BUFFER_DESCRIPTOR_INIT;
    b.size = 16 + uint64_t{4} * info->extent.width * info->extent.height;
    b.usage = WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst |
              WGPUBufferUsage_CopySrc;
    auto* i = new Image;
    i->info = *info;
    i->texels = wgpuDeviceCreateBuffer(device().gpu, &b);
    const uint32_t size[4] = {info->extent.width, info->extent.height, 0, 0};
    wgpuQueueWriteBuffer(device().queue, i->texels, 0, size, sizeof(size));
    *image = to<VkImage>(i);
    return VK_SUCCESS;
  }
  WGPUTextureDescriptor d = WGPU_TEXTURE_DESCRIPTOR_INIT;
  d.usage = WGPUTextureUsage_CopySrc | WGPUTextureUsage_CopyDst;
  if (info->usage & VK_IMAGE_USAGE_SAMPLED_BIT)
    d.usage |= WGPUTextureUsage_TextureBinding;
  if (info->usage & VK_IMAGE_USAGE_STORAGE_BIT)
    d.usage |= WGPUTextureUsage_StorageBinding;
  if (info->usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                     VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
    d.usage |= WGPUTextureUsage_RenderAttachment;
  // Clearing and scaling are render passes in WebGPU.
  if ((info->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) && !isDepth(info->format))
    d.usage |=
        WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding;
  d.dimension = volume ? WGPUTextureDimension_3D : WGPUTextureDimension_2D;
  d.size = {info->extent.width, info->extent.height,
            volume ? info->extent.depth : info->arrayLayers};
  d.format = requireFormat(info->format).gpu;
  d.mipLevelCount = info->mipLevels;
  d.sampleCount = info->samples;
  auto* i = new Image;
  i->info = *info;
  i->gpu = wgpuDeviceCreateTexture(device().gpu, &d);
  *image = to<VkImage>(i);
  return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroyImage(VkDevice, VkImage image,
                                          const VkAllocationCallbacks*) {
  auto* i = from<Image>(image);
  if (!i) return;
  if (i->gpu) wgpuTextureRelease(i->gpu);
  if (i->texels) wgpuBufferRelease(i->texels);
  delete i;
}
static VkMemoryRequirements imageRequirements(const VkImageCreateInfo& info) {
  // Only a size for the allocator, the textures have their own memory.
  const uint64_t texel = std::max(requireFormat(info.format).texelSize, 4u);
  return {alignUp(texel * info.extent.width * info.extent.height *
                      info.extent.depth * info.arrayLayers *
                      (info.mipLevels > 1 ? 2 : 1),
                  256),
          256, 1u << kDeviceMemory};
}
VKAPI_ATTR void VKAPI_CALL
vkGetImageMemoryRequirements(VkDevice, VkImage image, VkMemoryRequirements* r) {
  *r = imageRequirements(from<Image>(image)->info);
}
VKAPI_ATTR void VKAPI_CALL vkGetImageMemoryRequirements2(
    VkDevice, const VkImageMemoryRequirementsInfo2* info,
    VkMemoryRequirements2* r) {
  r->memoryRequirements = imageRequirements(from<Image>(info->image)->info);
}
VKAPI_ATTR void VKAPI_CALL vkGetDeviceImageMemoryRequirements(
    VkDevice, const VkDeviceImageMemoryRequirements* info,
    VkMemoryRequirements2* r) {
  r->memoryRequirements = imageRequirements(*info->pCreateInfo);
}
VKAPI_ATTR VkResult VKAPI_CALL vkBindImageMemory(VkDevice, VkImage,
                                                 VkDeviceMemory, VkDeviceSize) {
  return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL
vkBindImageMemory2(VkDevice, uint32_t, const VkBindImageMemoryInfo*) {
  return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL
vkCreateImageView(VkDevice, const VkImageViewCreateInfo* info,
                  const VkAllocationCallbacks*, VkImageView* v) {
  *v = to<VkImageView>(new ImageView{from<Image>(info->image), *info});
  return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroyImageView(VkDevice, VkImageView v,
                                              const VkAllocationCallbacks*) {
  auto* imageView = from<ImageView>(v);
  if (!imageView) return;
  if (imageView->gpu) wgpuTextureViewRelease(imageView->gpu);
  delete imageView;
}
static WGPUAddressMode addressMode(VkSamplerAddressMode mode) {
  switch (mode) {
    case VK_SAMPLER_ADDRESS_MODE_REPEAT:
      return WGPUAddressMode_Repeat;
    case VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT:
      return WGPUAddressMode_MirrorRepeat;
    default:  // WebGPU has no border colors
      return WGPUAddressMode_ClampToEdge;
  }
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateSampler(VkDevice,
                                               const VkSamplerCreateInfo* info,
                                               const VkAllocationCallbacks*,
                                               VkSampler* sampler) {
  if (info->compareEnable) fail("comparison sampler");
  WGPUSamplerDescriptor d = WGPU_SAMPLER_DESCRIPTOR_INIT;
  d.addressModeU = addressMode(info->addressModeU);
  d.addressModeV = addressMode(info->addressModeV);
  d.addressModeW = addressMode(info->addressModeW);
  const bool linearMag = info->magFilter == VK_FILTER_LINEAR;
  const bool linearMin = info->minFilter == VK_FILTER_LINEAR;
  const bool linearMip = info->mipmapMode == VK_SAMPLER_MIPMAP_MODE_LINEAR;
  d.magFilter = linearMag ? WGPUFilterMode_Linear : WGPUFilterMode_Nearest;
  d.minFilter = linearMin ? WGPUFilterMode_Linear : WGPUFilterMode_Nearest;
  d.mipmapFilter =
      linearMip ? WGPUMipmapFilterMode_Linear : WGPUMipmapFilterMode_Nearest;
  // ImGui passes a negative minLod, WebGPU starts at 0.
  d.lodMinClamp = std::max(info->minLod, 0.f);
  d.lodMaxClamp = std::max(info->maxLod, d.lodMinClamp);
  // WebGPU allows anisotropy only if all filters are linear.
  d.maxAnisotropy =
      info->anisotropyEnable && linearMag && linearMin && linearMip
          ? static_cast<uint16_t>(info->maxAnisotropy)
          : 1;
  *sampler =
      to<VkSampler>(new Sampler{wgpuDeviceCreateSampler(device().gpu, &d)});
  return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroySampler(VkDevice, VkSampler sampler,
                                            const VkAllocationCallbacks*) {
  auto* s = from<Sampler>(sampler);
  if (!s) return;
  wgpuSamplerRelease(s->gpu);
  delete s;
}

// -- descriptors
VKAPI_ATTR VkResult VKAPI_CALL vkCreateDescriptorSetLayout(
    VkDevice, const VkDescriptorSetLayoutCreateInfo* info,
    const VkAllocationCallbacks*, VkDescriptorSetLayout* layout) {
  auto* l = new SetLayout;
  for (uint32_t i = 0; i < info->bindingCount; i++) {
    const auto& b = info->pBindings[i];
    if (b.descriptorCount > 1) fail("descriptor arrays");
    l->bindings[b.binding] = b.descriptorType;
  }
  *layout = to<VkDescriptorSetLayout>(l);
  return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroyDescriptorSetLayout(
    VkDevice, VkDescriptorSetLayout, const VkAllocationCallbacks*) {
  // Kept: Vulkan allows destroying it while descriptor sets still refer to it.
}
VKAPI_ATTR VkResult VKAPI_CALL
vkCreatePipelineLayout(VkDevice, const VkPipelineLayoutCreateInfo* info,
                       const VkAllocationCallbacks*, VkPipelineLayout* layout) {
  auto* l = new PipelineLayout;
  for (uint32_t i = 0; i < info->setLayoutCount; i++)
    l->sets.push_back(from<SetLayout>(info->pSetLayouts[i]));
  *layout = to<VkPipelineLayout>(l);
  return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroyPipelineLayout(
    VkDevice, VkPipelineLayout layout, const VkAllocationCallbacks*) {
  delete from<PipelineLayout>(layout);
}
VKAPI_ATTR VkResult VKAPI_CALL
vkCreateDescriptorPool(VkDevice, const VkDescriptorPoolCreateInfo*,
                       const VkAllocationCallbacks*, VkDescriptorPool* pool) {
  *pool = to<VkDescriptorPool>(new DescriptorPool);
  return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroyDescriptorPool(
    VkDevice, VkDescriptorPool pool, const VkAllocationCallbacks*) {
  auto* p = from<DescriptorPool>(pool);
  if (!p) return;
  for (DescriptorSet* set : p->sets) delete set;
  delete p;
}
VKAPI_ATTR VkResult VKAPI_CALL vkAllocateDescriptorSets(
    VkDevice, const VkDescriptorSetAllocateInfo* info, VkDescriptorSet* sets) {
  auto* pool = from<DescriptorPool>(info->descriptorPool);
  for (uint32_t i = 0; i < info->descriptorSetCount; i++) {
    auto* set = new DescriptorSet{from<SetLayout>(info->pSetLayouts[i])};
    pool->sets.insert(set);
    sets[i] = to<VkDescriptorSet>(set);
  }
  return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL
vkFreeDescriptorSets(VkDevice, VkDescriptorPool pool, uint32_t count,
                     const VkDescriptorSet* sets) {
  for (uint32_t i = 0; i < count; i++) {
    auto* set = from<DescriptorSet>(sets[i]);
    if (from<DescriptorPool>(pool)->sets.erase(set)) delete set;
  }
  return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkUpdateDescriptorSets(
    VkDevice, uint32_t count, const VkWriteDescriptorSet* writes,
    uint32_t copyCount, const VkCopyDescriptorSet*) {
  if (copyCount > 0) fail("copying descriptor sets");
  for (uint32_t i = 0; i < count; i++) {
    const auto& w = writes[i];
    auto* set = from<DescriptorSet>(w.dstSet);
    set->dropGroups();
    for (uint32_t j = 0; j < w.descriptorCount; j++) {
      // More elements than the binding has go on in the next binding.
      Descriptor& d = set->descriptors[w.dstBinding + j];
      d = {w.descriptorType};
      switch (w.descriptorType) {
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
        case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
        case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
          d.buffer = from<Buffer>(w.pBufferInfo[j].buffer);
          d.offset = w.pBufferInfo[j].offset;
          d.range = w.pBufferInfo[j].range;
          break;
        case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
        case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
        case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
        case VK_DESCRIPTOR_TYPE_SAMPLER:
          d.view = from<ImageView>(w.pImageInfo[j].imageView);
          d.sampler = from<Sampler>(w.pImageInfo[j].sampler);
          break;
        default:
          fail("descriptor type");
      }
    }
  }
}

// -- shaders and pipelines
VKAPI_ATTR VkResult VKAPI_CALL
vkCreateShaderModule(VkDevice, const VkShaderModuleCreateInfo* info,
                     const VkAllocationCallbacks*, VkShaderModule* module) {
  const std::string code = readShader(*info);
  WGPUShaderSourceWGSL source = WGPU_SHADER_SOURCE_WGSL_INIT;
  source.code = view(code);
  WGPUShaderModuleDescriptor d = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
  d.nextInChain = &source.chain;
  auto* m = new ShaderModule;
  m->gpu = wgpuDeviceCreateShaderModule(device().gpu, &d);
  reflect(*m, code);
  *module = to<VkShaderModule>(m);
  return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroyShaderModule(VkDevice,
                                                 VkShaderModule module,
                                                 const VkAllocationCallbacks*) {
  auto* m = from<ShaderModule>(module);
  if (!m) return;
  wgpuShaderModuleRelease(m->gpu);
  delete m;
}
VKAPI_ATTR VkResult VKAPI_CALL
vkCreatePipelineCache(VkDevice, const VkPipelineCacheCreateInfo*,
                      const VkAllocationCallbacks*, VkPipelineCache* cache) {
  *cache = to<VkPipelineCache>(&device());
  return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroyPipelineCache(
    VkDevice, VkPipelineCache, const VkAllocationCallbacks*) {}
VKAPI_ATTR VkResult VKAPI_CALL
vkCreateGraphicsPipelines(VkDevice, VkPipelineCache, uint32_t count,
                          const VkGraphicsPipelineCreateInfo* infos,
                          const VkAllocationCallbacks*, VkPipeline* pipelines) {
  for (uint32_t i = 0; i < count; i++)
    pipelines[i] = to<VkPipeline>(createGraphicsPipeline(infos[i]));
  return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL
vkCreateComputePipelines(VkDevice, VkPipelineCache, uint32_t count,
                         const VkComputePipelineCreateInfo* infos,
                         const VkAllocationCallbacks*, VkPipeline* pipelines) {
  for (uint32_t i = 0; i < count; i++) {
    auto* p = new Pipeline;
    const Stage stage(infos[i].stage);
    WGPUComputePipelineDescriptor d = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
    d.layout = createLayout(*p, *from<PipelineLayout>(infos[i].layout),
                            {{stage.module, WGPUShaderStage_Compute}});
    d.compute.module = stage.module->gpu;
    d.compute.constantCount = stage.constants.size();
    d.compute.constants = stage.constants.data();
    p->compute = wgpuDeviceCreateComputePipeline(device().gpu, &d);
    wgpuPipelineLayoutRelease(d.layout);
    pipelines[i] = to<VkPipeline>(p);
  }
  return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroyPipeline(VkDevice, VkPipeline pipeline,
                                             const VkAllocationCallbacks*) {
  auto* p = from<Pipeline>(pipeline);
  if (!p) return;
  if (p->render) wgpuRenderPipelineRelease(p->render);
  if (p->compute) wgpuComputePipelineRelease(p->compute);
  delete p;
}

// -- render passes
VKAPI_ATTR VkResult VKAPI_CALL
vkCreateRenderPass(VkDevice, const VkRenderPassCreateInfo* info,
                   const VkAllocationCallbacks*, VkRenderPass* pass) {
  if (info->subpassCount != 1) fail("render pass with several subpasses");
  const auto& subpass = info->pSubpasses[0];
  if (subpass.inputAttachmentCount > 0) fail("input attachments");
  auto* p = new RenderPass;
  p->attachments.assign(info->pAttachments,
                        info->pAttachments + info->attachmentCount);
  for (uint32_t i = 0; i < subpass.colorAttachmentCount; i++)
    p->colors.push_back(subpass.pColorAttachments[i].attachment);
  if (subpass.pResolveAttachments) {
    for (uint32_t i = 0; i < subpass.colorAttachmentCount; i++)
      p->resolves.push_back(subpass.pResolveAttachments[i].attachment);
  }
  if (subpass.pDepthStencilAttachment)
    p->depth = subpass.pDepthStencilAttachment->attachment;
  *pass = to<VkRenderPass>(p);
  return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroyRenderPass(VkDevice, VkRenderPass pass,
                                               const VkAllocationCallbacks*) {
  delete from<RenderPass>(pass);
}
VKAPI_ATTR VkResult VKAPI_CALL
vkCreateFramebuffer(VkDevice, const VkFramebufferCreateInfo* info,
                    const VkAllocationCallbacks*, VkFramebuffer* framebuffer) {
  auto* f = new Framebuffer{{}, info->width, info->height};
  for (uint32_t i = 0; i < info->attachmentCount; i++)
    f->views.push_back(from<ImageView>(info->pAttachments[i]));
  *framebuffer = to<VkFramebuffer>(f);
  return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroyFramebuffer(VkDevice,
                                                VkFramebuffer framebuffer,
                                                const VkAllocationCallbacks*) {
  delete from<Framebuffer>(framebuffer);
}

// -- command buffers
VKAPI_ATTR VkResult VKAPI_CALL
vkCreateCommandPool(VkDevice, const VkCommandPoolCreateInfo*,
                    const VkAllocationCallbacks*, VkCommandPool* pool) {
  *pool = to<VkCommandPool>(new CommandPool);
  return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroyCommandPool(VkDevice, VkCommandPool pool,
                                                const VkAllocationCallbacks*) {
  auto* p = from<CommandPool>(pool);
  if (!p) return;
  for (CommandBuffer* buffer : p->buffers) delete buffer;
  delete p;
}
VKAPI_ATTR VkResult VKAPI_CALL
vkAllocateCommandBuffers(VkDevice, const VkCommandBufferAllocateInfo* info,
                         VkCommandBuffer* buffers) {
  if (info->level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
    fail("secondary command buffers");
  for (uint32_t i = 0; i < info->commandBufferCount; i++) {
    auto* buffer = new CommandBuffer;
    from<CommandPool>(info->commandPool)->buffers.insert(buffer);
    buffers[i] = reinterpret_cast<VkCommandBuffer>(buffer);
  }
  return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL
vkFreeCommandBuffers(VkDevice, VkCommandPool pool, uint32_t count,
                     const VkCommandBuffer* buffers) {
  for (uint32_t i = 0; i < count; i++) {
    auto* buffer = reinterpret_cast<CommandBuffer*>(buffers[i]);
    if (from<CommandPool>(pool)->buffers.erase(buffer)) delete buffer;
  }
}
VKAPI_ATTR VkResult VKAPI_CALL vkResetCommandBuffer(VkCommandBuffer buffer,
                                                    VkCommandBufferResetFlags) {
  auto* b = reinterpret_cast<CommandBuffer*>(buffer);
  b->commands.clear();
  b->hostInputs.clear();
  return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL
vkBeginCommandBuffer(VkCommandBuffer buffer, const VkCommandBufferBeginInfo*) {
  return vkResetCommandBuffer(buffer, 0);
}
VKAPI_ATTR VkResult VKAPI_CALL vkEndCommandBuffer(VkCommandBuffer) {
  return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL vkCmdPipelineBarrier(
    VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags,
    VkDependencyFlags, uint32_t, const VkMemoryBarrier*, uint32_t,
    const VkBufferMemoryBarrier*, uint32_t, const VkImageMemoryBarrier*) {}

VKAPI_ATTR void VKAPI_CALL vkCmdBeginRenderPass(
    VkCommandBuffer c, const VkRenderPassBeginInfo* info, VkSubpassContents) {
  std::vector<VkClearValue> clear(info->pClearValues,
                                  info->pClearValues + info->clearValueCount);
  record(c, [pass = from<RenderPass>(info->renderPass),
             framebuffer = from<Framebuffer>(info->framebuffer),
             clear](Replay& r) {
    r.endCompute();
    const auto loadOp = [](VkAttachmentLoadOp op) {
      return op == VK_ATTACHMENT_LOAD_OP_LOAD ? WGPULoadOp_Load
                                              : WGPULoadOp_Clear;
    };
    std::vector<WGPURenderPassColorAttachment> colors;
    for (size_t i = 0; i < pass->colors.size(); i++) {
      const uint32_t index = pass->colors[i];
      WGPURenderPassColorAttachment a = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
      a.view = gpuView(*framebuffer->views[index]);
      a.loadOp = loadOp(pass->attachments[index].loadOp);
      a.storeOp = WGPUStoreOp_Store;
      if (!pass->resolves.empty() &&
          pass->resolves[i] != VK_ATTACHMENT_UNUSED) {
        a.resolveTarget = gpuView(*framebuffer->views[pass->resolves[i]]);
        if (pass->attachments[index].storeOp != VK_ATTACHMENT_STORE_OP_STORE)
          a.storeOp = WGPUStoreOp_Discard;
      }
      if (index < clear.size()) {
        const float* color = clear[index].color.float32;
        a.clearValue = {color[0], color[1], color[2], color[3]};
      }
      colors.push_back(a);
    }
    WGPURenderPassDescriptor d = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
    d.colorAttachmentCount = colors.size();
    d.colorAttachments = colors.data();
    WGPURenderPassDepthStencilAttachment depth =
        WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
    if (pass->depth != VK_ATTACHMENT_UNUSED) {
      const auto& attachment = pass->attachments[pass->depth];
      depth.view = gpuView(*framebuffer->views[pass->depth]);
      depth.depthLoadOp = loadOp(attachment.loadOp);
      depth.depthStoreOp = WGPUStoreOp_Store;
      depth.depthClearValue = pass->depth < clear.size()
                                  ? clear[pass->depth].depthStencil.depth
                                  : 1.f;
      if (hasStencil(attachment.format)) {
        depth.stencilLoadOp = loadOp(attachment.stencilLoadOp);
        depth.stencilStoreOp =
            attachment.stencilStoreOp == VK_ATTACHMENT_STORE_OP_STORE
                ? WGPUStoreOp_Store
                : WGPUStoreOp_Discard;
        if (pass->depth < clear.size())
          depth.stencilClearValue = clear[pass->depth].depthStencil.stencil;
      }
      d.depthStencilAttachment = &depth;
    }
    r.render = wgpuCommandEncoderBeginRenderPass(r.encoder, &d);
    r.indices = {};
    r.width = framebuffer->width;
    r.height = framebuffer->height;
    r.graphicsState.dirty = true;
    r.pushConstantsDirty = true;
  });
}
VKAPI_ATTR void VKAPI_CALL vkCmdEndRenderPass(VkCommandBuffer c) {
  record(c, [](Replay& r) {
    wgpuRenderPassEncoderEnd(r.render);
    wgpuRenderPassEncoderRelease(r.render);
    r.render = nullptr;
  });
}

VKAPI_ATTR void VKAPI_CALL vkCmdBindPipeline(VkCommandBuffer c,
                                             VkPipelineBindPoint point,
                                             VkPipeline pipeline) {
  record(c, [point, p = from<Pipeline>(pipeline)](Replay& r) {
    if (point == VK_PIPELINE_BIND_POINT_COMPUTE) {
      r.computeState.pipeline = p;
      r.computeState.dirty = true;
    } else {
      r.graphicsState.pipeline = p;
      r.graphicsState.dirty = true;
      wgpuRenderPassEncoderSetPipeline(r.render, p->render);
      if (p->viewport) r.setViewport(*p->viewport);
      if (p->scissor) r.setScissor(*p->scissor);
      if (p->stencilReference) {
        wgpuRenderPassEncoderSetStencilReference(r.render,
                                                 *p->stencilReference);
      }
    }
    r.pushConstantsDirty = true;
  });
}
VKAPI_ATTR void VKAPI_CALL vkCmdBindDescriptorSets(
    VkCommandBuffer c, VkPipelineBindPoint point, VkPipelineLayout,
    uint32_t first, uint32_t count, const VkDescriptorSet* sets,
    uint32_t offsetCount, const uint32_t* offsets) {
  std::vector<BindPoint::Set> bound;
  uint32_t next = 0;
  for (uint32_t i = 0; i < count; i++) {
    BindPoint::Set b{from<DescriptorSet>(sets[i]), {}};
    for (const auto& [binding, type] : b.set->layout->bindings) {
      if (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC ||
          type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC) {
        if (next == offsetCount) fail("too few dynamic offsets");
        b.offsets.push_back(offsets[next++]);
      }
    }
    for (const auto& [binding, descriptor] : b.set->descriptors)
      if (descriptor.buffer) usesFromHost(c, descriptor.buffer);
    bound.push_back(std::move(b));
  }
  record(c, [point, first, bound = std::move(bound)](Replay& r) {
    BindPoint& state = point == VK_PIPELINE_BIND_POINT_COMPUTE
                           ? r.computeState
                           : r.graphicsState;
    for (size_t i = 0; i < bound.size(); i++)
      state.sets.at(first + i) = bound[i];
    state.dirty = true;
  });
}
VKAPI_ATTR void VKAPI_CALL vkCmdPushConstants(VkCommandBuffer c,
                                              VkPipelineLayout,
                                              VkShaderStageFlags,
                                              uint32_t offset, uint32_t size,
                                              const void* values) {
  const auto* bytes = static_cast<const uint8_t*>(values);
  record(
      c, [offset, data = std::vector<uint8_t>(bytes, bytes + size)](Replay& r) {
        if (offset + data.size() > r.pushConstants.size())
          fail("push constants");
        std::copy(data.begin(), data.end(), r.pushConstants.begin() + offset);
        r.pushConstantsDirty = true;
      });
}
VKAPI_ATTR void VKAPI_CALL vkCmdBindVertexBuffers(VkCommandBuffer c,
                                                  uint32_t first,
                                                  uint32_t count,
                                                  const VkBuffer* buffers,
                                                  const VkDeviceSize* offsets) {
  for (uint32_t i = 0; i < count; i++) {
    auto* buffer = from<Buffer>(buffers[i]);
    usesFromHost(c, buffer);
    record(c, [slot = first + i, buffer, offset = offsets[i]](Replay& r) {
      wgpuRenderPassEncoderSetVertexBuffer(r.render, slot, buffer->gpu, offset,
                                           WGPU_WHOLE_SIZE);
    });
  }
}
VKAPI_ATTR void VKAPI_CALL vkCmdBindIndexBuffer(VkCommandBuffer c,
                                                VkBuffer buffer,
                                                VkDeviceSize offset,
                                                VkIndexType type) {
  auto* b = from<Buffer>(buffer);
  usesFromHost(c, b);
  record(c, [b, offset, type](Replay& r) {
    r.indices = {b, offset, type, nullptr};
  });
}
VKAPI_ATTR void VKAPI_CALL vkCmdSetViewport(VkCommandBuffer c, uint32_t,
                                            uint32_t count,
                                            const VkViewport* viewports) {
  if (count != 1) fail("several viewports");
  record(c, [v = viewports[0]](Replay& r) { r.setViewport(v); });
}
VKAPI_ATTR void VKAPI_CALL vkCmdSetScissor(VkCommandBuffer c, uint32_t,
                                           uint32_t count,
                                           const VkRect2D* scissors) {
  if (count != 1) fail("several scissors");
  record(c, [s = scissors[0]](Replay& r) { r.setScissor(s); });
}
VKAPI_ATTR void VKAPI_CALL vkCmdSetStencilReference(VkCommandBuffer c,
                                                    VkStencilFaceFlags faces,
                                                    uint32_t reference) {
  if (faces != VK_STENCIL_FACE_FRONT_AND_BACK) fail("stencil of one side");
  record(c, [reference](Replay& r) {
    wgpuRenderPassEncoderSetStencilReference(r.render, reference);
  });
}
VKAPI_ATTR void VKAPI_CALL vkCmdSetLineWidth(VkCommandBuffer, float) {
  // WebGPU lines are always one pixel wide.
}
VKAPI_ATTR void VKAPI_CALL vkCmdDraw(VkCommandBuffer c, uint32_t vertices,
                                     uint32_t instances, uint32_t firstVertex,
                                     uint32_t firstInstance) {
  record(c, [=](Replay& r) {
    r.prepareDraw();
    const Pipeline& p = *r.graphicsState.pipeline;
    if (p.wireframe) {
      WGPUBuffer lines = wireframeSequence(vertices);
      r.indices.bound = lines;
      wgpuRenderPassEncoderSetIndexBuffer(
          r.render, lines, WGPUIndexFormat_Uint32, 0, WGPU_WHOLE_SIZE);
      wgpuRenderPassEncoderDrawIndexed(r.render, vertices / 3 * 6, instances, 0,
                                       static_cast<int32_t>(firstVertex),
                                       firstInstance);
      return;
    }
    if (p.expand) {
      if (instances != 1) fail("instances of points");
      wgpuRenderPassEncoderDraw(r.render, p.expand, vertices, 0, firstVertex);
      return;
    }
    wgpuRenderPassEncoderDraw(r.render, vertices, instances, firstVertex,
                              firstInstance);
  });
}
VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndexed(VkCommandBuffer c, uint32_t indices,
                                            uint32_t instances,
                                            uint32_t firstIndex,
                                            int32_t vertexOffset,
                                            uint32_t firstInstance) {
  record(c, [=](Replay& r) {
    r.prepareDraw();
    const Pipeline& p = *r.graphicsState.pipeline;
    if (p.expand) fail("points with indices");
    r.useIndices(p.wireframe);
    const uint32_t scale = p.wireframe ? 2 : 1;
    if (p.wireframe && firstIndex % 3 != 0) fail("wireframe index range");
    wgpuRenderPassEncoderDrawIndexed(r.render, indices * scale, instances,
                                     firstIndex * scale, vertexOffset,
                                     firstInstance);
  });
}
VKAPI_ATTR void VKAPI_CALL vkCmdDrawIndirect(VkCommandBuffer c, VkBuffer buffer,
                                             VkDeviceSize offset,
                                             uint32_t count, uint32_t) {
  if (count != 1) fail("several indirect draws");
  auto* b = from<Buffer>(buffer);
  usesFromHost(c, b);
  record(c, [b, offset](Replay& r) {
    r.prepareDraw();
    const Pipeline& p = *r.graphicsState.pipeline;
    if (p.wireframe || p.expand) fail("indirect draws of lines or points");
    wgpuRenderPassEncoderDrawIndirect(r.render, b->gpu, offset);
  });
}
VKAPI_ATTR void VKAPI_CALL vkCmdDispatch(VkCommandBuffer c, uint32_t x,
                                         uint32_t y, uint32_t z) {
  record(c, [=](Replay& r) {
    wgpuComputePassEncoderDispatchWorkgroups(r.prepareDispatch(), x, y, z);
  });
}

// -- copies
VKAPI_ATTR void VKAPI_CALL vkCmdCopyBuffer(VkCommandBuffer c, VkBuffer src,
                                           VkBuffer dst, uint32_t count,
                                           const VkBufferCopy* regions) {
  auto* s = from<Buffer>(src);
  auto* d = from<Buffer>(dst);
  usesFromHost(c, s);
  for (uint32_t i = 0; i < count; i++) {
    record(c, [s, d, region = regions[i]](Replay& r) {
      if (const uint8_t* host = s->host(); host && d->isIndexBuffer) {
        d->indices.resize(static_cast<size_t>(d->size));
        std::memcpy(d->indices.data() + region.dstOffset,
                    host + region.srcOffset, static_cast<size_t>(region.size));
        d->dropWireframe();
      }
      if (const uint8_t* host = s->host(); host && d->host()) {
        // Keep the host's copy equal, or the next upload would undo this.
        std::memcpy(d->host() + region.dstOffset, host + region.srcOffset,
                    static_cast<size_t>(region.size));
        d->uploaded.clear();
      }
      wgpuCommandEncoderCopyBufferToBuffer(
          r.transfer(), s->gpu, region.srcOffset, d->gpu, region.dstOffset,
          alignUp(region.size, 4));
      if (d->host() && !s->host()) r.readBack(d, region.dstOffset, region.size);
    });
  }
}
static std::vector<uint16_t> toHalfFloats(const uint8_t* unorms, size_t size) {
  static const std::vector<uint16_t> table = [] {
    std::vector<uint16_t> t(65536);
    for (size_t i = 0; i < t.size(); i++) {
      // Multiplying moves the exponent to where that of a half float is. The
      // rounding of the lowest bits does not matter here.
      const float value = static_cast<float>(i) / 65535.f * 0x1p-112f;
      uint32_t bits;
      std::memcpy(&bits, &value, 4);
      t[i] = static_cast<uint16_t>((bits + 0x1000) >> 13);
    }
    return t;
  }();
  std::vector<uint16_t> result(size / 2);
  const auto* source = reinterpret_cast<const uint16_t*>(unorms);
  for (size_t i = 0; i < result.size(); i++) result[i] = table[source[i]];
  return result;
}
static void fill(Replay& r, WGPUBuffer buffer, uint64_t offset, uint64_t size,
                 uint32_t value) {
  if (value == 0) {
    wgpuCommandEncoderClearBuffer(r.transfer(), buffer, offset, size);
    return;
  }
  WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
  d.size = size;
  d.usage = WGPUBufferUsage_CopySrc;
  d.mappedAtCreation = true;
  WGPUBuffer source = wgpuDeviceCreateBuffer(device().gpu, &d);
  auto* words = static_cast<uint32_t*>(
      wgpuBufferGetMappedRange(source, 0, static_cast<size_t>(size)));
  std::fill_n(words, size / 4, value);
  wgpuBufferUnmap(source);
  wgpuCommandEncoderCopyBufferToBuffer(r.transfer(), source, 0, buffer, offset,
                                       size);
  wgpuBufferRelease(source);
}
VKAPI_ATTR void VKAPI_CALL vkCmdFillBuffer(VkCommandBuffer c, VkBuffer dst,
                                           VkDeviceSize offset,
                                           VkDeviceSize size, uint32_t value) {
  auto* b = from<Buffer>(dst);
  if (b->host()) fail("filling a host visible buffer");
  if (size == VK_WHOLE_SIZE) size = (b->size - offset) / 4 * 4;
  record(c, [=](Replay& r) { fill(r, b->gpu, offset, size, value); });
}
VKAPI_ATTR void VKAPI_CALL vkCmdUpdateBuffer(VkCommandBuffer c, VkBuffer dst,
                                             VkDeviceSize offset,
                                             VkDeviceSize size,
                                             const void* values) {
  auto* b = from<Buffer>(dst);
  const auto* bytes = static_cast<const uint8_t*>(values);
  record(c, [b, offset,
             data = std::vector<uint8_t>(bytes, bytes + size)](Replay& r) {
    WGPUBufferDescriptor d = WGPU_BUFFER_DESCRIPTOR_INIT;
    d.size = data.size();
    d.usage = WGPUBufferUsage_CopySrc;
    d.mappedAtCreation = true;
    WGPUBuffer source = wgpuDeviceCreateBuffer(device().gpu, &d);
    std::memcpy(wgpuBufferGetMappedRange(source, 0, data.size()), data.data(),
                data.size());
    wgpuBufferUnmap(source);
    wgpuCommandEncoderCopyBufferToBuffer(r.transfer(), source, 0, b->gpu,
                                         offset, data.size());
    wgpuBufferRelease(source);
    if (b->host()) r.readBack(b, offset, data.size());
  });
}
VKAPI_ATTR void VKAPI_CALL vkCmdClearColorImage(
    VkCommandBuffer c, VkImage image, VkImageLayout,
    const VkClearColorValue* color, uint32_t, const VkImageSubresourceRange*) {
  auto* i = from<Image>(image);
  if (i->info.mipLevels != 1 || i->info.arrayLayers != 1)
    fail("clearing mip levels or layers");
  record(c, [i, color = *color](Replay& r) {
    if (i->texels) {
      uint32_t value = color.uint32[0];
      if (i->info.format == VK_FORMAT_R8G8B8A8_UNORM) {
        value = 0;
        for (int k = 0; k < 4; k++)
          value |= static_cast<uint32_t>(
                       std::clamp(color.float32[k], 0.f, 1.f) * 255.f + 0.5f)
                   << (8 * k);
      }
      fill(r, i->texels, 16, wgpuBufferGetSize(i->texels) - 16, value);
      return;
    }
    if (i->info.format == VK_FORMAT_R32_UINT) fail("clearing integer images");
    WGPURenderPassColorAttachment a = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
    a.view = wgpuTextureCreateView(i->gpu, nullptr);
    a.loadOp = WGPULoadOp_Clear;
    a.storeOp = WGPUStoreOp_Store;
    a.clearValue = {color.float32[0], color.float32[1], color.float32[2],
                    color.float32[3]};
    WGPURenderPassDescriptor d = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
    d.colorAttachmentCount = 1;
    d.colorAttachments = &a;
    WGPURenderPassEncoder pass =
        wgpuCommandEncoderBeginRenderPass(r.transfer(), &d);
    wgpuRenderPassEncoderEnd(pass);
    wgpuRenderPassEncoderRelease(pass);
    wgpuTextureViewRelease(a.view);
  });
}
VKAPI_ATTR void VKAPI_CALL vkCmdCopyImage(VkCommandBuffer c, VkImage src,
                                          VkImageLayout, VkImage dst,
                                          VkImageLayout, uint32_t count,
                                          const VkImageCopy* regions) {
  auto* s = from<Image>(src);
  auto* d = from<Image>(dst);
  if (!s->gpu || !d->gpu) fail("copying a storage image");
  for (uint32_t i = 0; i < count; i++) {
    record(c, [s, d, region = regions[i]](Replay& r) {
      const auto from =
          textureCopy(s, region.srcSubresource, region.srcOffset, 0);
      const auto to =
          textureCopy(d, region.dstSubresource, region.dstOffset, 0);
      const WGPUExtent3D extent{region.extent.width, region.extent.height,
                                region.srcSubresource.layerCount};
      wgpuCommandEncoderCopyTextureToTexture(r.transfer(), &from, &to, &extent);
    });
  }
}
VKAPI_ATTR void VKAPI_CALL vkCmdCopyImageToBuffer(
    VkCommandBuffer c, VkImage src, VkImageLayout, VkBuffer dst, uint32_t count,
    const VkBufferImageCopy* regions) {
  auto* s = from<Image>(src);
  auto* d = from<Buffer>(dst);
  if (!s->gpu || !d->host()) fail("this copy from an image to a buffer");
  for (uint32_t i = 0; i < count; i++) {
    if (regions[i].bufferRowLength || regions[i].bufferImageHeight ||
        regions[i].imageSubresource.layerCount != 1)
      fail("layout of the copied image");
    record(c, [s, d, region = regions[i]](Replay& r) {
      const uint32_t rowSize =
          region.imageExtent.width * requireFormat(s->info.format).texelSize;
      const uint32_t rows = region.imageExtent.height;
      const auto stride = static_cast<uint32_t>(alignUp(rowSize, 256));
      const uint64_t size = uint64_t{stride} * rows;
      const auto source =
          textureCopy(s, region.imageSubresource, region.imageOffset, 0);
      WGPUBuffer staging = createStaging(size);
      const WGPUTexelCopyBufferInfo target{{0, stride, rows}, staging};
      const WGPUExtent3D extent{region.imageExtent.width, rows, 1};
      wgpuCommandEncoderCopyTextureToBuffer(r.transfer(), &source, &target,
                                            &extent);
      r.readbacks.push_back(
          {staging, static_cast<size_t>(size),
           [=, offset = region.bufferOffset](const uint8_t* data) {
             if (!liveBuffers().count(d) || !d->host()) return;
             for (uint32_t y = 0; y < rows; y++)
               std::memcpy(d->host() + offset + size_t{y} * rowSize,
                           data + size_t{y} * stride, rowSize);
           }});
    });
  }
}

// Draws the source into the target, one layer after the other.
static void blit(Replay& r, Image* s, Image* d, const VkImageBlit& region,
                 VkFilter filter) {
  struct Blitter {
    WGPUShaderModule module;
    WGPUSampler samplers[2];
    std::map<WGPUTextureFormat, WGPURenderPipeline> pipelines;
  };
  static Blitter blitter = [] {
    static const char* code = R"(
      @group(0) @binding(0) var image : texture_2d<f32>;
      @group(0) @binding(1) var image_sampler : sampler;
      struct Out { @builtin(position) position : vec4f, @location(0) uv : vec2f }
      @vertex fn vertex(@builtin(vertex_index) i : u32) -> Out {
        let uv = vec2f(f32((i << 1) & 2), f32(i & 2));
        return Out(vec4f(uv.x * 2 - 1, 1 - uv.y * 2, 0, 1), uv);
      }
      @fragment fn fragment(in : Out) -> @location(0) vec4f {
        return textureSampleLevel(image, image_sampler, in.uv, 0);
      })";
    Blitter b{};
    WGPUShaderSourceWGSL source = WGPU_SHADER_SOURCE_WGSL_INIT;
    source.code = {code, WGPU_STRLEN};
    WGPUShaderModuleDescriptor m = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
    m.nextInChain = &source.chain;
    b.module = wgpuDeviceCreateShaderModule(device().gpu, &m);
    for (int i = 0; i < 2; i++) {
      WGPUSamplerDescriptor sampler = WGPU_SAMPLER_DESCRIPTOR_INIT;
      sampler.minFilter = sampler.magFilter =
          i ? WGPUFilterMode_Linear : WGPUFilterMode_Nearest;
      b.samplers[i] = wgpuDeviceCreateSampler(device().gpu, &sampler);
    }
    return b;
  }();
  const auto levelSize = [](const Image* image, uint32_t level) {
    return VkOffset3D{
        std::max(1, static_cast<int32_t>(image->info.extent.width >> level)),
        std::max(1, static_cast<int32_t>(image->info.extent.height >> level)),
        1};
  };
  const auto isWhole = [&](const VkOffset3D* o, const Image* image,
                           uint32_t level) {
    const VkOffset3D size = levelSize(image, level);
    return o[0].x == 0 && o[0].y == 0 && o[1].x == size.x && o[1].y == size.y;
  };
  if (!isWhole(region.srcOffsets, s, region.srcSubresource.mipLevel) ||
      !isWhole(region.dstOffsets, d, region.dstSubresource.mipLevel)) {
    fail("blit of a part of an image");
  }

  const WGPUTextureFormat format = requireFormat(d->info.format).gpu;
  WGPURenderPipeline& pipeline = blitter.pipelines[format];
  if (!pipeline) {
    WGPUColorTargetState target = WGPU_COLOR_TARGET_STATE_INIT;
    target.format = format;
    WGPUFragmentState fragment = WGPU_FRAGMENT_STATE_INIT;
    fragment.module = blitter.module;
    fragment.targetCount = 1;
    fragment.targets = &target;
    WGPURenderPipelineDescriptor p = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
    p.vertex.module = blitter.module;
    p.fragment = &fragment;
    pipeline = wgpuDeviceCreateRenderPipeline(device().gpu, &p);
  }
  WGPUBindGroupLayout layout =
      wgpuRenderPipelineGetBindGroupLayout(pipeline, 0);
  const auto view = [](Image* image, const VkImageSubresourceLayers& layers,
                       uint32_t layer) {
    WGPUTextureViewDescriptor v = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
    v.dimension = WGPUTextureViewDimension_2D;
    v.baseMipLevel = layers.mipLevel;
    v.mipLevelCount = 1;
    v.baseArrayLayer = layers.baseArrayLayer + layer;
    v.arrayLayerCount = 1;
    return wgpuTextureCreateView(image->gpu, &v);
  };
  for (uint32_t layer = 0; layer < region.dstSubresource.layerCount; layer++) {
    WGPUTextureView source = view(s, region.srcSubresource, layer);
    WGPUTextureView target = view(d, region.dstSubresource, layer);
    WGPUBindGroupEntry entries[2] = {WGPU_BIND_GROUP_ENTRY_INIT,
                                     WGPU_BIND_GROUP_ENTRY_INIT};
    entries[0].textureView = source;
    entries[1].binding = 1;
    entries[1].sampler = blitter.samplers[filter == VK_FILTER_LINEAR];
    WGPUBindGroupDescriptor g = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    g.layout = layout;
    g.entryCount = 2;
    g.entries = entries;
    WGPUBindGroup group = wgpuDeviceCreateBindGroup(device().gpu, &g);
    WGPURenderPassColorAttachment a = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
    a.view = target;
    a.loadOp = WGPULoadOp_Clear;
    a.storeOp = WGPUStoreOp_Store;
    WGPURenderPassDescriptor p = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
    p.colorAttachmentCount = 1;
    p.colorAttachments = &a;
    WGPURenderPassEncoder pass =
        wgpuCommandEncoderBeginRenderPass(r.transfer(), &p);
    wgpuRenderPassEncoderSetPipeline(pass, pipeline);
    wgpuRenderPassEncoderSetBindGroup(pass, 0, group, 0, nullptr);
    wgpuRenderPassEncoderDraw(pass, 3, 1, 0, 0);
    wgpuRenderPassEncoderEnd(pass);
    wgpuRenderPassEncoderRelease(pass);
    wgpuBindGroupRelease(group);
    wgpuTextureViewRelease(source);
    wgpuTextureViewRelease(target);
  }
  wgpuBindGroupLayoutRelease(layout);
}
VKAPI_ATTR void VKAPI_CALL vkCmdBlitImage(VkCommandBuffer c, VkImage src,
                                          VkImageLayout, VkImage dst,
                                          VkImageLayout, uint32_t count,
                                          const VkImageBlit* regions,
                                          VkFilter filter) {
  for (uint32_t i = 0; i < count; i++)
    record(c, [s = from<Image>(src), d = from<Image>(dst), region = regions[i],
               filter](Replay& r) { blit(r, s, d, region, filter); });
}

// -- queries: timers never have a result
VKAPI_ATTR VkResult VKAPI_CALL vkCreateQueryPool(VkDevice,
                                                 const VkQueryPoolCreateInfo*,
                                                 const VkAllocationCallbacks*,
                                                 VkQueryPool* pool) {
  *pool = to<VkQueryPool>(&device());
  return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroyQueryPool(VkDevice, VkQueryPool,
                                              const VkAllocationCallbacks*) {}
VKAPI_ATTR VkResult VKAPI_CALL vkGetQueryPoolResults(VkDevice, VkQueryPool,
                                                     uint32_t, uint32_t, size_t,
                                                     void*, VkDeviceSize,
                                                     VkQueryResultFlags) {
  return VK_NOT_READY;
}
VKAPI_ATTR void VKAPI_CALL vkCmdResetQueryPool(VkCommandBuffer, VkQueryPool,
                                               uint32_t, uint32_t) {}
VKAPI_ATTR void VKAPI_CALL vkCmdWriteTimestamp(VkCommandBuffer,
                                               VkPipelineStageFlagBits,
                                               VkQueryPool, uint32_t) {}
VKAPI_ATTR void VKAPI_CALL vkCmdCopyBufferToImage(
    VkCommandBuffer c, VkBuffer src, VkImage dst, VkImageLayout, uint32_t count,
    const VkBufferImageCopy* regions) {
  auto* s = from<Buffer>(src);
  auto* d = from<Image>(dst);
  if (!s->host()) fail("copying a device buffer to an image");
  for (uint32_t i = 0; i < count; i++) {
    record(c, [s, d, region = regions[i]](Replay&) {
      // Straight from the host: a copy command would need rows of 256 bytes.
      // This runs before the commands of this submit, which is no problem as
      // long as nothing in the same submit writes to the image before.
      const uint32_t texel = requireFormat(d->info.format).texelSize;
      const uint32_t rowLength = region.bufferRowLength
                                     ? region.bufferRowLength
                                     : region.imageExtent.width;
      const uint32_t rows = region.bufferImageHeight
                                ? region.bufferImageHeight
                                : region.imageExtent.height;
      const uint32_t layers = region.imageSubresource.layerCount;
      WGPUTexelCopyTextureInfo target =
          textureCopy(d, region.imageSubresource, region.imageOffset, 0);
      const WGPUTexelCopyBufferLayout layout{0, rowLength * texel, rows};
      const WGPUExtent3D extent{region.imageExtent.width,
                                region.imageExtent.height, layers};
      const size_t size = size_t{rowLength} * texel * rows * layers;
      const uint8_t* data = s->host() + region.bufferOffset;
      std::vector<uint16_t> converted;
      if (d->info.format == VK_FORMAT_R16G16B16A16_UNORM) {
        converted = toHalfFloats(data, size);
        data = reinterpret_cast<const uint8_t*>(converted.data());
      }
      wgpuQueueWriteTexture(device().queue, &target, data, size, &layout,
                            &extent);
    });
  }
}

// -- surface and swapchain
VKAPI_ATTR void VKAPI_CALL vkDestroySurfaceKHR(VkInstance, VkSurfaceKHR surface,
                                               const VkAllocationCallbacks*) {
  auto* s = from<Surface>(surface);
  if (!s) return;
  wgpuSurfaceUnconfigure(s->gpu);
  wgpuSurfaceRelease(s->gpu);
  delete s;
}
VKAPI_ATTR VkResult VKAPI_CALL vkGetPhysicalDeviceSurfaceSupportKHR(
    VkPhysicalDevice, uint32_t, VkSurfaceKHR, VkBool32* supported) {
  *supported = VK_TRUE;
  return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL vkGetPhysicalDeviceSurfaceCapabilitiesKHR(
    VkPhysicalDevice, VkSurfaceKHR, VkSurfaceCapabilitiesKHR* c) {
  *c = {};
  c->minImageCount = 2;
  c->maxImageCount = 3;
  c->currentExtent = {UINT32_MAX, UINT32_MAX};  // the swapchain decides
  c->minImageExtent = {1, 1};
  c->maxImageExtent = {device().limits.maxTextureDimension2D,
                       device().limits.maxTextureDimension2D};
  c->maxImageArrayLayers = 1;
  c->supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
  c->currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
  c->supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
  c->supportedUsageFlags =
      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL vkGetPhysicalDeviceSurfaceFormatsKHR(
    VkPhysicalDevice, VkSurfaceKHR, uint32_t* count, VkSurfaceFormatKHR* f) {
  *count = 1;
  if (f) f[0] = {VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
  return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL vkGetPhysicalDeviceSurfacePresentModesKHR(
    VkPhysicalDevice, VkSurfaceKHR, uint32_t* count, VkPresentModeKHR* modes) {
  *count = 1;
  if (modes) modes[0] = VK_PRESENT_MODE_FIFO_KHR;
  return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL
vkCreateSwapchainKHR(VkDevice, const VkSwapchainCreateInfoKHR* info,
                     const VkAllocationCallbacks*, VkSwapchainKHR* swapchain) {
  auto* s = new Swapchain{from<Surface>(info->surface)};
  WGPUSurfaceConfiguration d = WGPU_SURFACE_CONFIGURATION_INIT;
  d.device = device().gpu;
  d.format = requireFormat(info->imageFormat).gpu;
  d.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc;
  d.width = info->imageExtent.width;
  d.height = info->imageExtent.height;
  d.alphaMode = WGPUCompositeAlphaMode_Opaque;
  wgpuSurfaceConfigure(s->surface->gpu, &d);
  for (uint32_t i = 0; i < info->minImageCount; i++) {
    auto* image = new Image;
    image->presentable = true;
    image->info.format = info->imageFormat;
    image->info.extent = {d.width, d.height, 1};
    image->info.mipLevels = image->info.arrayLayers = 1;
    image->info.usage = info->imageUsage;
    s->images.push_back(image);
  }
  *swapchain = to<VkSwapchainKHR>(s);
  return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroySwapchainKHR(VkDevice,
                                                 VkSwapchainKHR swapchain,
                                                 const VkAllocationCallbacks*) {
  auto* s = from<Swapchain>(swapchain);
  if (!s) return;
  for (Image* image : s->images) {
    if (image->gpu) wgpuTextureRelease(image->gpu);
    delete image;
  }
  delete s;
}
VKAPI_ATTR VkResult VKAPI_CALL vkGetSwapchainImagesKHR(VkDevice,
                                                       VkSwapchainKHR swapchain,
                                                       uint32_t* count,
                                                       VkImage* images) {
  const auto& all = from<Swapchain>(swapchain)->images;
  *count = all.size();
  if (images)
    for (size_t i = 0; i < all.size(); i++) images[i] = to<VkImage>(all[i]);
  return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL vkAcquireNextImageKHR(VkDevice,
                                                     VkSwapchainKHR swapchain,
                                                     uint64_t, VkSemaphore,
                                                     VkFence, uint32_t* index) {
  auto* s = from<Swapchain>(swapchain);
  WGPUSurfaceTexture current = WGPU_SURFACE_TEXTURE_INIT;
  wgpuSurfaceGetCurrentTexture(s->surface->gpu, &current);
  if (!current.texture) return VK_ERROR_OUT_OF_DATE_KHR;
  *index = s->next;
  s->next = (s->next + 1) % s->images.size();
  Image* image = s->images[*index];
  if (image->gpu) wgpuTextureRelease(image->gpu);
  image->gpu = current.texture;
  image->generation++;
  return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL vkQueuePresentKHR(VkQueue,
                                                 const VkPresentInfoKHR*) {
  return VK_SUCCESS;  // the browser presents after the frame's callback
}

// -- looking up functions
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vkGetInstanceProcAddr(VkInstance, const char* name);
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice,
                                                             const char* name) {
  return vkGetInstanceProcAddr(nullptr, name);
}
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vkGetInstanceProcAddr(VkInstance, const char* name) {
#define F(function) {#function, reinterpret_cast<PFN_vkVoidFunction>(function)}
#define F2(function)                                                \
  F(function), {                                                    \
    #function "KHR", reinterpret_cast<PFN_vkVoidFunction>(function) \
  }
  static const std::map<std::string, PFN_vkVoidFunction> functions{
      F(vkGetInstanceProcAddr),
      F(vkGetDeviceProcAddr),
      F(vkCreateInstance),
      F(vkDestroyInstance),
      F(vkEnumerateInstanceVersion),
      F(vkEnumerateInstanceLayerProperties),
      F(vkEnumerateInstanceExtensionProperties),
      F(vkEnumeratePhysicalDevices),
      F(vkEnumerateDeviceExtensionProperties),
      F(vkGetPhysicalDeviceProperties),
      F(vkGetPhysicalDeviceFeatures),
      F2(vkGetPhysicalDeviceFeatures2),
      F(vkGetPhysicalDeviceQueueFamilyProperties),
      F(vkGetPhysicalDeviceMemoryProperties),
      F2(vkGetPhysicalDeviceMemoryProperties2),
      F(vkGetPhysicalDeviceFormatProperties),
      F(vkCreateDevice),
      F(vkDestroyDevice),
      F(vkGetDeviceQueue),
      F(vkDeviceWaitIdle),
      F(vkQueueWaitIdle),
      F(vkQueueSubmit),
      F(vkCreateSemaphore),
      F(vkDestroySemaphore),
      F(vkCreateFence),
      F(vkDestroyFence),
      F(vkWaitForFences),
      F(vkResetFences),
      F(vkGetFenceStatus),
      F(vkAllocateMemory),
      F(vkFreeMemory),
      F(vkMapMemory),
      F(vkUnmapMemory),
      F(vkFlushMappedMemoryRanges),
      F(vkInvalidateMappedMemoryRanges),
      F(vkCreateBuffer),
      F(vkDestroyBuffer),
      F(vkGetBufferMemoryRequirements),
      F2(vkGetBufferMemoryRequirements2),
      F2(vkGetDeviceBufferMemoryRequirements),
      F(vkBindBufferMemory),
      F2(vkBindBufferMemory2),
      F(vkCreateImage),
      F(vkDestroyImage),
      F(vkGetImageMemoryRequirements),
      F2(vkGetImageMemoryRequirements2),
      F2(vkGetDeviceImageMemoryRequirements),
      F(vkBindImageMemory),
      F2(vkBindImageMemory2),
      F(vkCreateImageView),
      F(vkDestroyImageView),
      F(vkCreateSampler),
      F(vkDestroySampler),
      F(vkCreateDescriptorSetLayout),
      F(vkDestroyDescriptorSetLayout),
      F(vkCreatePipelineLayout),
      F(vkDestroyPipelineLayout),
      F(vkCreateDescriptorPool),
      F(vkDestroyDescriptorPool),
      F(vkAllocateDescriptorSets),
      F(vkFreeDescriptorSets),
      F(vkUpdateDescriptorSets),
      F(vkCreateShaderModule),
      F(vkDestroyShaderModule),
      F(vkCreatePipelineCache),
      F(vkDestroyPipelineCache),
      F(vkCreateGraphicsPipelines),
      F(vkCreateComputePipelines),
      F(vkDestroyPipeline),
      F(vkCreateRenderPass),
      F(vkDestroyRenderPass),
      F(vkCreateFramebuffer),
      F(vkDestroyFramebuffer),
      F(vkCreateCommandPool),
      F(vkDestroyCommandPool),
      F(vkAllocateCommandBuffers),
      F(vkFreeCommandBuffers),
      F(vkResetCommandBuffer),
      F(vkBeginCommandBuffer),
      F(vkEndCommandBuffer),
      F(vkCmdPipelineBarrier),
      F(vkCmdBeginRenderPass),
      F(vkCmdEndRenderPass),
      F(vkCmdBindPipeline),
      F(vkCmdBindDescriptorSets),
      F(vkCmdPushConstants),
      F(vkCmdBindVertexBuffers),
      F(vkCmdBindIndexBuffer),
      F(vkCmdSetViewport),
      F(vkCmdSetScissor),
      F(vkCmdSetStencilReference),
      F(vkCmdSetLineWidth),
      F(vkCmdDraw),
      F(vkCmdDrawIndexed),
      F(vkCmdDrawIndirect),
      F(vkCmdDispatch),
      F(vkCmdCopyBuffer),
      F(vkCmdCopyBufferToImage),
      F(vkCmdFillBuffer),
      F(vkCmdUpdateBuffer),
      F(vkCmdClearColorImage),
      F(vkCmdCopyImage),
      F(vkCmdCopyImageToBuffer),
      F(vkCmdBlitImage),
      F(vkCreateQueryPool),
      F(vkDestroyQueryPool),
      F(vkGetQueryPoolResults),
      F(vkCmdResetQueryPool),
      F(vkCmdWriteTimestamp),
      F(vkDestroySurfaceKHR),
      F(vkGetPhysicalDeviceSurfaceSupportKHR),
      F(vkGetPhysicalDeviceSurfaceCapabilitiesKHR),
      F(vkGetPhysicalDeviceSurfaceFormatsKHR),
      F(vkGetPhysicalDeviceSurfacePresentModesKHR),
      F(vkCreateSwapchainKHR),
      F(vkDestroySwapchainKHR),
      F(vkGetSwapchainImagesKHR),
      F(vkAcquireNextImageKHR),
      F(vkQueuePresentKHR),
  };
#undef F2
#undef F
  const auto found = functions.find(name);
  return found == functions.end() ? nullptr : found->second;
}

// -- GLFW: the browser version has no Vulkan part
VkResult glfwCreateWindowSurface(VkInstance, GLFWwindow*,
                                 const VkAllocationCallbacks*,
                                 VkSurfaceKHR* surface) {
  WGPUEmscriptenSurfaceSourceCanvasHTMLSelector canvas =
      WGPU_EMSCRIPTEN_SURFACE_SOURCE_CANVAS_HTML_SELECTOR_INIT;
  canvas.selector = {"#canvas", WGPU_STRLEN};
  WGPUSurfaceDescriptor d = WGPU_SURFACE_DESCRIPTOR_INIT;
  d.nextInChain = &canvas.chain;
  *surface = to<VkSurfaceKHR>(
      new Surface{wgpuInstanceCreateSurface(device().instance, &d)});
  return VK_SUCCESS;
}

}  // extern "C"
