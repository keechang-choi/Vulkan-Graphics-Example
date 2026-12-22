# Screen-Space Fluid Rendering Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Render the airborne PBF droplets in `paint_splatter` as a realistic
liquid surface (opaque/glossy paint) using screen-space fluid rendering, replacing
the current flat point-sprites.

**Architecture:** Offscreen passes render particles as sphere imposters into a
linear-depth + color MRT (plus an additive thickness target), a separable
bilateral blur smooths the depth, and a fullscreen composite in the main render
pass reconstructs normals and shades a lit surface, writing `gl_FragDepth` so it
occludes the canvas and depth-sorts with the 3D markers. Mirrors the offscreen MRT
plumbing in `src/examples/deferred/deferred.cpp`.

**Tech Stack:** C++ / Vulkan-Hpp RAII, GLSL (glslangValidator, auto-compiled by
CMake GLOB over `shaders/**`), VMA, the repo's `vgeu::VgeuImage` helper.

---

## Verification Method (read first — this repo has no unit-test harness)

Per `docs/paint_splatter_debug_log.md` and the project memory, "tests" here are:

1. **Build clean:** the feature compiles, including shaders.
2. **Validation-layer clean (VL-clean):** run the app, confirm **zero** Vulkan
   validation / STDERR output.
3. **Readback sanity** where applicable (a quick GPU→host copy assertion).
4. **User visual GATE** at the end of each slice — the human confirms on screen.

**Build note (important):** new shader files and new `.cpp` are picked up by
`file(GLOB ...)` in `CMakeLists.txt`, which only re-scans on **reconfigure**. After
*adding* any new file, run the configure step before building:

```
cmake -S . -B build
cmake --build build --target paint_splatter
```

Run the app from the build dir so shaders resolve relative to cwd (see memory):

```
cd build && ./src/examples/paint_splatter/paint_splatter   # path per your generator
```

**Formatting:** run `clang-format -i` on every edited `.cpp`/`.hpp` before each
commit (project rule).

**Commits:** end each commit message body with
`Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>`.

---

## File Structure

**New shaders** (`shaders/paint_splatter/`):

| File | Responsibility |
|------|----------------|
| `fluid_depth.vert` | imposter vertex: project particle center, set `gl_PointSize`, pass eye-space center z + world radius |
| `fluid_depth.frag` | imposter fragment: sphere normal from `gl_PointCoord`, write linear eye depth (attach 0) + per-particle color (attach 1), write `gl_FragDepth` |
| `fluid_thickness.frag` | imposter fragment: additive thickness contribution (chord length), depth test off (reuses `fluid_depth.vert`) |
| `fluid_blur.comp` | separable bilateral blur of the linear-depth image (one axis per dispatch via push constant) |
| `fluid_composite.vert` | fullscreen-triangle vertex (no vertex buffer) |
| `fluid_composite.frag` | reconstruct view pos + normal, light the surface, apply thickness, write color + `gl_FragDepth` |

**Modified C++:**

| File | Change |
|------|--------|
| `src/examples/paint_splatter/paint_splatter.hpp` | `SsfUbo` struct + `static_assert`; offscreen `FluidFrameBuf` struct; pipelines/layouts/descriptor handles; `RenderMode` enum; method decls |
| `src/examples/paint_splatter/paint_splatter.cpp` | `createAttachment`, `prepareFluidFramebuffer`, descriptor + pipeline creation, `buildCommandBuffers` wiring, `updateSsfUbo`, ImGui |

No files are split; `paint_splatter.cpp` is already the example's single unit and we
follow that pattern.

---

# SLICE 1 — Fluid depth pass + debug grayscale composite (skeleton)

Goal of the slice: establish the **entire offscreen→composite skeleton** with a
trivial composite that outputs normalized depth as grayscale. No blur, no
lighting, no thickness yet. This is the "render the skeleton first" gate.

---

### Task 1.1: Add the `RenderMode` enum + a passthrough toggle (no behavior change yet)

**Files:**
- Modify: `src/examples/paint_splatter/paint_splatter.hpp`
- Modify: `src/examples/paint_splatter/paint_splatter.cpp` (ImGui block in `onUpdateUIOverlay` / `drawUI`)

- [ ] **Step 1: Declare the enum + member**

In `paint_splatter.hpp`, near the other render-state members (where
`bool showParticles` lives), add:

```cpp
enum class RenderMode : int {
  Sprite = 0,       // legacy flat point sprites (debug)
  FluidDepthDebug,  // grayscale of the screen-space fluid depth (slice 1)
  Fluid,            // lit screen-space fluid surface (slice 2+)
};
RenderMode renderMode = RenderMode::Sprite;
```

- [ ] **Step 2: Add the ImGui selector**

In the ImGui panel (next to the existing `showParticles` checkbox), add:

```cpp
const char* kRenderModeNames[] = {"Sprite (debug)", "Fluid depth (debug)",
                                  "Fluid"};
int rm = static_cast<int>(renderMode);
if (ImGui::Combo("Render mode", &rm, kRenderModeNames,
                 IM_ARRAYSIZE(kRenderModeNames))) {
  renderMode = static_cast<RenderMode>(rm);
}
```

- [ ] **Step 3: Gate the legacy sprite draw on the mode**

In `buildCommandBuffers`, change the existing particle-sprite guard
(`if (showParticles && numParticles > 0)`, around `paint_splatter.cpp:2565`) to:

```cpp
if (renderMode == RenderMode::Sprite && showParticles && numParticles > 0) {
```

- [ ] **Step 4: Build + run, confirm VL-clean and no visual change**

```
cmake --build build --target paint_splatter
```
Run; selecting "Sprite (debug)" must look exactly like today; other modes draw no
droplets yet (canvas only). Confirm zero validation output.

- [ ] **Step 5: clang-format + commit**

```bash
clang-format -i src/examples/paint_splatter/paint_splatter.cpp src/examples/paint_splatter/paint_splatter.hpp
git add src/examples/paint_splatter/paint_splatter.cpp src/examples/paint_splatter/paint_splatter.hpp
git commit -m "feat(paint_splatter): add RenderMode enum + selector (no-op skeleton)"
```

---

### Task 1.2: Add the `SsfUbo` struct (camera inverse-projection + lighting params)

**Files:**
- Modify: `src/examples/paint_splatter/paint_splatter.hpp`

- [ ] **Step 1: Define the struct after `GlobalUbo`**

Add below the `GlobalUbo` `static_assert` (`paint_splatter.hpp:39`):

```cpp
// SsfUbo: std140, screen-space-fluid composite parameters.
//   invProjection mat4 -- 0
//   lightDir      vec4 -- 64  -- xyz view-space light dir, w unused
//   params0       vec4 -- 80  -- x=specPower y=specStrength z=thicknessScale
//                                w=mode (0=paint,1=water; slice 4)
//   params1       vec4 -- 96  -- x=ambient y=zNear z=zFar w=blurDepthSigma
//   texel         vec4 -- 112 -- xy = 1/width,1/height of the fluid targets
//                                112+16 = 128
struct SsfUbo {
  glm::mat4 invProjection{1.f};
  glm::vec4 lightDir{0.f, -1.f, -0.3f, 0.f};
  glm::vec4 params0{32.f, 0.6f, 4.f, 0.f};
  glm::vec4 params1{0.25f, 0.1f, 100.f, 2.f};
  glm::vec4 texel{0.f};
};
static_assert(sizeof(SsfUbo) == 128, "SsfUbo std140 size");
```

- [ ] **Step 2: Build (header-only change compiles via the .cpp)**

```
cmake --build build --target paint_splatter
```
Expected: compiles; `static_assert` passes (proves the 128-byte layout).

- [ ] **Step 3: Commit**

```bash
git add src/examples/paint_splatter/paint_splatter.hpp
git commit -m "feat(paint_splatter): SsfUbo struct for fluid composite params"
```

---

### Task 1.3: `createAttachment` helper + offscreen framebuffer for the depth pass

**Files:**
- Modify: `src/examples/paint_splatter/paint_splatter.hpp` (struct + decls)
- Modify: `src/examples/paint_splatter/paint_splatter.cpp` (implementations)

This mirrors `deferred.cpp:141` (`createAttachment`) and
`deferred.cpp:212-322` (`prepareOffScreenFrameBuffer`).

- [ ] **Step 1: Declare the framebuffer struct + methods (hpp)**

```cpp
// Screen-space fluid offscreen targets, replicated per in-flight frame.
struct FluidFrameBuf {
  uint32_t width = 0, height = 0;
  // attachment 0 = linear eye depth (R32F), 1 = color (RGBA8),
  // 2 = scene depth used only for the nearest-particle test (D32).
  std::vector<std::unique_ptr<vgeu::VgeuImage>> linearDepth, color, depth;
  std::vector<vk::raii::Framebuffer> frameBuffers;
  vk::raii::RenderPass renderPass = nullptr;
} fluidFB;

std::unique_ptr<vgeu::VgeuImage> createAttachment(vk::Format format,
                                                  vk::ImageUsageFlags usage,
                                                  uint32_t w, uint32_t h);
void prepareFluidFramebuffer();
```

- [ ] **Step 2: Implement `createAttachment` (cpp)**

Copy the pattern from `deferred.cpp:141`. Use the swapchain-sized w/h passed in:

```cpp
std::unique_ptr<vgeu::VgeuImage> VgeExample::createAttachment(
    vk::Format format, vk::ImageUsageFlags usage, uint32_t w, uint32_t h) {
  vk::ImageAspectFlags aspect =
      (usage & vk::ImageUsageFlagBits::eDepthStencilAttachment)
          ? vk::ImageAspectFlagBits::eDepth
          : vk::ImageAspectFlagBits::eColor;
  return std::make_unique<vgeu::VgeuImage>(
      device, globalAllocator->getAllocator(), format, vk::Extent2D{w, h},
      vk::ImageTiling::eOptimal,
      usage | vk::ImageUsageFlagBits::eSampled, vk::ImageLayout::eUndefined,
      VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT, aspect,
      1);
}
```

- [ ] **Step 3: Implement `prepareFluidFramebuffer` (cpp)**

```cpp
void VgeExample::prepareFluidFramebuffer() {
  fluidFB.width = swapChainData->swapChainExtent.width;
  fluidFB.height = swapChainData->swapChainExtent.height;
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    fluidFB.linearDepth.push_back(createAttachment(
        vk::Format::eR32Sfloat, vk::ImageUsageFlagBits::eColorAttachment,
        fluidFB.width, fluidFB.height));
    fluidFB.color.push_back(createAttachment(
        vk::Format::eR8G8B8A8Unorm, vk::ImageUsageFlagBits::eColorAttachment,
        fluidFB.width, fluidFB.height));
    fluidFB.depth.push_back(createAttachment(
        depthFormat, vk::ImageUsageFlagBits::eDepthStencilAttachment,
        fluidFB.width, fluidFB.height));
  }
  // Render pass: 2 color + 1 depth, cleared on load, stored, ending in
  // ShaderReadOnlyOptimal so the composite can sample.
  std::vector<vk::AttachmentDescription> ad(3);
  ad[0] = vk::AttachmentDescription(
      {}, vk::Format::eR32Sfloat, vk::SampleCountFlagBits::e1,
      vk::AttachmentLoadOp::eClear, vk::AttachmentStoreOp::eStore,
      vk::AttachmentLoadOp::eDontCare, vk::AttachmentStoreOp::eDontCare,
      vk::ImageLayout::eUndefined, vk::ImageLayout::eShaderReadOnlyOptimal);
  ad[1] = ad[0];
  ad[1].format = vk::Format::eR8G8B8A8Unorm;
  ad[2] = vk::AttachmentDescription(
      {}, depthFormat, vk::SampleCountFlagBits::e1,
      vk::AttachmentLoadOp::eClear, vk::AttachmentStoreOp::eDontCare,
      vk::AttachmentLoadOp::eDontCare, vk::AttachmentStoreOp::eDontCare,
      vk::ImageLayout::eUndefined,
      vk::ImageLayout::eDepthStencilAttachmentOptimal);
  std::array<vk::AttachmentReference, 2> colorRefs{
      vk::AttachmentReference(0, vk::ImageLayout::eColorAttachmentOptimal),
      vk::AttachmentReference(1, vk::ImageLayout::eColorAttachmentOptimal)};
  vk::AttachmentReference depthRef(
      2, vk::ImageLayout::eDepthStencilAttachmentOptimal);
  vk::SubpassDescription subpass({}, vk::PipelineBindPoint::eGraphics, {},
                                 colorRefs, {}, &depthRef);
  // Two dependencies to transition load/store across external scopes (copy the
  // two-entry std::array form from deferred.cpp:274-302).
  std::array<vk::SubpassDependency, 2> deps;
  deps[0] = vk::SubpassDependency(
      VK_SUBPASS_EXTERNAL, 0, vk::PipelineStageFlagBits::eFragmentShader,
      vk::PipelineStageFlagBits::eColorAttachmentOutput,
      vk::AccessFlagBits::eShaderRead,
      vk::AccessFlagBits::eColorAttachmentWrite,
      vk::DependencyFlagBits::eByRegion);
  deps[1] = vk::SubpassDependency(
      0, VK_SUBPASS_EXTERNAL, vk::PipelineStageFlagBits::eColorAttachmentOutput,
      vk::PipelineStageFlagBits::eFragmentShader,
      vk::AccessFlagBits::eColorAttachmentWrite,
      vk::AccessFlagBits::eShaderRead, vk::DependencyFlagBits::eByRegion);
  vk::RenderPassCreateInfo rpci({}, ad, subpass, deps);
  fluidFB.renderPass = vk::raii::RenderPass(device, rpci);

  fluidFB.frameBuffers.reserve(MAX_CONCURRENT_FRAMES);
  for (uint32_t i = 0; i < MAX_CONCURRENT_FRAMES; i++) {
    std::array<vk::ImageView, 3> views{*fluidFB.linearDepth[i]->getImageView(),
                                       *fluidFB.color[i]->getImageView(),
                                       *fluidFB.depth[i]->getImageView()};
    vk::FramebufferCreateInfo fbci({}, *fluidFB.renderPass, views,
                                   fluidFB.width, fluidFB.height, 1);
    fluidFB.frameBuffers.push_back(vk::raii::Framebuffer(device, fbci));
  }
}
```

Note: `depthFormat` is the base-class member used by `deferred.cpp:233`; confirm it
is accessible (it is in `deferred`). If not present in scope, use
`vk::Format::eD32Sfloat`.

- [ ] **Step 4: Call it during setup**

In the constructor/`prepare` sequence (where `createCanvasImage()` etc. are
called, around `paint_splatter.cpp:110-120`), add `prepareFluidFramebuffer();`
**after** the swapchain extent is known.

- [ ] **Step 5: Build + run; confirm VL-clean (targets allocated, not yet used)**

```
cmake -S . -B build && cmake --build build --target paint_splatter
```
Run; nothing renders differently yet, but allocation + render-pass creation must be
validation-clean.

- [ ] **Step 6: clang-format + commit**

```bash
clang-format -i src/examples/paint_splatter/paint_splatter.cpp src/examples/paint_splatter/paint_splatter.hpp
git add src/examples/paint_splatter/paint_splatter.cpp src/examples/paint_splatter/paint_splatter.hpp
git commit -m "feat(paint_splatter): offscreen fluid framebuffer (linearDepth+color+depth)"
```

---

### Task 1.4: Imposter shaders `fluid_depth.vert` / `fluid_depth.frag`

**Files:**
- Create: `shaders/paint_splatter/fluid_depth.vert`
- Create: `shaders/paint_splatter/fluid_depth.frag`

- [ ] **Step 1: Write `fluid_depth.vert`**

```glsl
#version 450
layout(location = 0) in vec4 inPos;
layout(location = 1) in vec4 inVel;
layout(location = 2) in vec4 inPredict;
layout(location = 3) in vec4 inColor;

layout(set = 0, binding = 0) uniform GlobalUbo {
  mat4 projection;
  mat4 view;
  mat4 inverseView;
  vec4 canvasInfo;
  vec4 renderParams;  // x = point-size scale
} ubo;

layout(location = 0) out vec3 vColor;
layout(location = 1) out float vEyeZ;     // eye-space z of the particle center
layout(location = 2) out float vRadius;   // world radius

void main() {
  vec4 eye = ubo.view * vec4(inPos.xyz, 1.0);
  vEyeZ = eye.z;
  vColor = inColor.rgb;
  // World radius tied to point-size scale; 0.05 is the rest-spacing baseline.
  vRadius = 0.05 * ubo.renderParams.x;
  gl_Position = ubo.projection * eye;
  // Project the sphere radius to a pixel size: size ~ focal * r / z.
  // renderParams.x * 16 / clip.w matches the legacy particle.vert scaling.
  gl_PointSize = clamp(ubo.renderParams.x * 32.0 / max(gl_Position.w, 0.001),
                       2.0, 64.0);
}
```

- [ ] **Step 2: Write `fluid_depth.frag` (MRT: linear depth + color)**

```glsl
#version 450
layout(location = 0) in vec3 vColor;
layout(location = 1) in float vEyeZ;
layout(location = 2) in float vRadius;

layout(set = 0, binding = 0) uniform GlobalUbo {
  mat4 projection;
  mat4 view;
  mat4 inverseView;
  vec4 canvasInfo;
  vec4 renderParams;
} ubo;

layout(location = 0) out float outLinearDepth;  // eye-space z (negative-ish)
layout(location = 1) out vec4 outColor;

void main() {
  // Reconstruct the sphere normal from the point-sprite coord.
  vec2 c = gl_PointCoord * 2.0 - 1.0;  // [-1,1]
  c.y = -c.y;                          // point coord y is top-down
  float r2 = dot(c, c);
  if (r2 > 1.0) discard;               // outside the disk
  float nz = sqrt(1.0 - r2);
  vec3 N = vec3(c, nz);
  // Eye-space surface point: center + radius * N (camera looks down -z in LH?
  // This engine is LH; the surface nearer the camera has larger z magnitude.
  // We push the surface toward the camera by radius along +N.z.
  float surfEyeZ = vEyeZ - vRadius * nz;  // tune sign in the visual gate
  // Write linear eye depth (store the raw eye z; composite linearizes via UBO).
  outLinearDepth = surfEyeZ;
  outColor = vec4(vColor, 1.0);
  // Write hardware depth so the nearest sphere wins the depth test.
  vec4 clip = ubo.projection * vec4(0.0, 0.0, surfEyeZ, 1.0);
  gl_FragDepth = clip.z / clip.w;
}
```

> Implementation note for the executor: the LH/`-Y`-up convention of this engine
> (see the debug log header) means the *sign* of the `vRadius * nz` push and the
> `gl_FragDepth` mapping must be confirmed at the slice-1 visual gate. If depth
> reads inverted (far particles occlude near), flip the `surfEyeZ` sign term and/or
> use `clip.z` without the perspective sphere offset. This is expected tuning, not
> a redesign.

- [ ] **Step 3: Reconfigure (new files) + build**

```
cmake -S . -B build && cmake --build build --target paint_splatter
```
Expected: `fluid_depth.vert.spv` / `fluid_depth.frag.spv` produced under
`shaders/paint_splatter/`.

- [ ] **Step 4: Commit**

```bash
git add shaders/paint_splatter/fluid_depth.vert shaders/paint_splatter/fluid_depth.frag
git commit -m "feat(paint_splatter): sphere-imposter depth+color shaders"
```

---

### Task 1.5: Depth-pass pipeline

**Files:**
- Modify: `src/examples/paint_splatter/paint_splatter.hpp` (pipeline handle + decl)
- Modify: `src/examples/paint_splatter/paint_splatter.cpp`

- [ ] **Step 1: Add handle + decl (hpp)**

```cpp
vk::raii::Pipeline fluidDepthPipeline = nullptr;
void createFluidDepthPipeline();
```

- [ ] **Step 2: Implement `createFluidDepthPipeline` (cpp)**

Copy `createParticlePipeline` (`paint_splatter.cpp:787`) and change:
- shaders → `fluid_depth.vert.spv` / `fluid_depth.frag.spv`.
- topology → `ePointList` (unchanged).
- depth: test ON, write ON, `eLessOrEqual` (unchanged).
- **color blend: TWO attachments** (linearDepth + color), both `blendEnable=false`
  (nearest wins by depth, no blend). Provide a 2-element array of
  `vk::PipelineColorBlendAttachmentState` to `colorBlendSCI`.
- **render pass → `*fluidFB.renderPass`** (not the main `*renderPass`).
- reuse `*pipelineLayout` (set=0 = GlobalUbo) — the imposter shaders only use
  binding 0.

```cpp
std::array<vk::PipelineColorBlendAttachmentState, 2> cba;
cba[0] = vk::PipelineColorBlendAttachmentState(
    false, vk::BlendFactor::eOne, vk::BlendFactor::eZero, vk::BlendOp::eAdd,
    vk::BlendFactor::eOne, vk::BlendFactor::eZero, vk::BlendOp::eAdd,
    vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eG |
        vk::ColorComponentFlagBits::eB | vk::ColorComponentFlagBits::eA);
cba[1] = cba[0];
vk::PipelineColorBlendStateCreateInfo colorBlendSCI(
    {}, false, vk::LogicOp::eNoOp, cba, {{0.f, 0.f, 0.f, 0.f}});
```

- [ ] **Step 3: Call it in `createPipelines()`** (after the particle pipeline is
created, `paint_splatter.cpp:698`+): add `createFluidDepthPipeline();`.

- [ ] **Step 4: Build + run; VL-clean (pipeline created, not yet recorded)**

```
cmake --build build --target paint_splatter
```

- [ ] **Step 5: clang-format + commit**

```bash
clang-format -i src/examples/paint_splatter/paint_splatter.cpp src/examples/paint_splatter/paint_splatter.hpp
git add src/examples/paint_splatter/paint_splatter.cpp src/examples/paint_splatter/paint_splatter.hpp
git commit -m "feat(paint_splatter): fluid depth-pass pipeline"
```

---

### Task 1.6: Composite descriptor set + UBO + debug composite shaders

**Files:**
- Create: `shaders/paint_splatter/fluid_composite.vert`
- Create: `shaders/paint_splatter/fluid_composite.frag`
- Modify: `paint_splatter.hpp` / `.cpp` (SsfUbo buffers, descriptor layout/sets,
  sampler)

- [ ] **Step 1: Write `fluid_composite.vert` (fullscreen triangle, no VB)**

```glsl
#version 450
layout(location = 0) out vec2 vUv;
void main() {
  vUv = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
  gl_Position = vec4(vUv * 2.0 - 1.0, 0.0, 1.0);
}
```

- [ ] **Step 2: Write `fluid_composite.frag` (SLICE 1 = grayscale depth)**

```glsl
#version 450
layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D fluidLinearDepth;
layout(set = 0, binding = 1) uniform sampler2D fluidColor;
layout(set = 0, binding = 2) uniform SsfUbo {
  mat4 invProjection;
  vec4 lightDir;
  vec4 params0;   // x specPower y specStrength z thicknessScale w mode
  vec4 params1;   // x ambient y zNear z zFar w blurDepthSigma
  vec4 texel;     // xy = 1/w,1/h
} ssf;

void main() {
  float z = texture(fluidLinearDepth, vUv).r;
  // Background (no particle) was cleared to 0; skip it.
  if (z == 0.0) discard;
  // Normalize eye z into [0,1] for a debug grayscale view.
  float g = clamp(abs(z) / ssf.params1.z, 0.0, 1.0);  // /zFar
  outColor = vec4(vec3(1.0 - g), 1.0);
}
```

- [ ] **Step 3: Composite descriptor set layout + sets (cpp/hpp)**

Add to `paint_splatter.hpp`:

```cpp
vk::raii::DescriptorSetLayout ssfDescriptorSetLayout = nullptr;
std::vector<vk::raii::DescriptorSet> ssfDescriptorSets;  // per frame
std::vector<std::unique_ptr<vgeu::VgeuBuffer>> ssfUboBuffers;  // per frame
vk::raii::Sampler fluidSampler = nullptr;
void createFluidComposite();   // layout + sets + ubo + pipeline
void updateSsfUbo();
```

Implement `createFluidComposite` (in `.cpp`): build a layout with
- binding 0: `eCombinedImageSampler` (fluidLinearDepth), fragment stage
- binding 1: `eCombinedImageSampler` (fluidColor), fragment stage
- binding 2: `eUniformBuffer` (SsfUbo), fragment stage

Create `fluidSampler` (nearest filter, clamp-to-edge — copy `canvasSampler`
options from `paint_splatter.cpp:425` but `eNearest`). Allocate per-frame
`ssfUboBuffers` (`sizeof(SsfUbo)`, host-visible mapped — copy the `uniformBuffers`
creation at `paint_splatter.cpp:609`). Allocate per-frame `ssfDescriptorSets` from
the existing pool and write bindings 0/1 = `fluidFB.linearDepth[i]`/`color[i]`
imageView + `fluidSampler` (imageLayout `eShaderReadOnlyOptimal`), binding 2 =
`ssfUboBuffers[i]`.

**Pool sizes:** bump the `eCombinedImageSampler` count in `createDescriptors`
(`paint_splatter.cpp:653`) by `MAX_CONCURRENT_FRAMES * 2`, the `eUniformBuffer`
count by `MAX_CONCURRENT_FRAMES`, and `maxSets` by `MAX_CONCURRENT_FRAMES`.

- [ ] **Step 4: Implement `updateSsfUbo` (cpp)**

```cpp
void VgeExample::updateSsfUbo() {
  SsfUbo u{};
  u.invProjection = glm::inverse(camera.getProjection());
  glm::vec3 ld = glm::normalize(glm::vec3(0.3f, -1.0f, -0.4f));
  u.lightDir = glm::vec4(glm::mat3(camera.getView()) * ld, 0.f);  // to view space
  u.params0 = glm::vec4(fluidSpecPower, fluidSpecStrength, fluidThicknessScale,
                        static_cast<float>(fluidWaterMode ? 1 : 0));
  u.params1 = glm::vec4(fluidAmbient, 0.1f, 100.f, fluidBlurDepthSigma);
  u.texel = glm::vec4(1.f / fluidFB.width, 1.f / fluidFB.height, 0.f, 0.f);
  std::memcpy(ssfUboBuffers[currentFrameIndex]->getMappedData(), &u,
              sizeof(u));
}
```

Add the referenced float members to `paint_splatter.hpp` with defaults:
`fluidSpecPower=32.f, fluidSpecStrength=0.6f, fluidThicknessScale=4.f,
fluidAmbient=0.25f, fluidBlurDepthSigma=2.f; bool fluidWaterMode=false;`
Call `updateSsfUbo();` next to `updateGlobalUbo();` (`paint_splatter.cpp:1881`).

> `camera.getProjection()` / `getView()` — confirm these accessors exist on
> `VgeuCamera` (they are used elsewhere; if named differently, use the same
> accessor `updateGlobalUbo` uses to fill `globalUbo.projection`).

- [ ] **Step 5: Composite pipeline**

Add handle `vk::raii::Pipeline fluidCompositePipeline = nullptr;` and create it in
`createFluidComposite`: fullscreen triangle, **no vertex input** (empty
`vertexInputSCI`), topology `eTriangleList`, draw 3 verts. Depth: for slice 1 set
test OFF / write OFF (debug overlay). Color blend: single attachment, **blend
enabled** src=`eSrcAlpha` dst=`eOneMinusSrcAlpha` (alpha-over). Layout = a new
`vk::raii::PipelineLayout` over `ssfDescriptorSetLayout`. Render pass =
`*renderPass` (the MAIN pass — composite draws into the swapchain).

- [ ] **Step 6: Reconfigure + build**

```
cmake -S . -B build && cmake --build build --target paint_splatter
```

- [ ] **Step 7: Commit**

```bash
clang-format -i src/examples/paint_splatter/paint_splatter.cpp src/examples/paint_splatter/paint_splatter.hpp
git add shaders/paint_splatter/fluid_composite.vert shaders/paint_splatter/fluid_composite.frag src/examples/paint_splatter/paint_splatter.cpp src/examples/paint_splatter/paint_splatter.hpp
git commit -m "feat(paint_splatter): fluid composite descriptor set + debug grayscale shader"
```

---

### Task 1.7: Wire the offscreen depth pass + composite into `buildCommandBuffers`

**Files:**
- Modify: `src/examples/paint_splatter/paint_splatter.cpp` (`buildCommandBuffers`)

- [ ] **Step 1: Record the offscreen depth pass BEFORE the main render pass**

Immediately after the deposit/resolve block and the compute→graphics acquire
barrier (`paint_splatter.cpp:2528`, before the main `beginRenderPass`), add:

```cpp
if (renderMode != RenderMode::Sprite && numParticles > 0) {
  std::array<vk::ClearValue, 3> fclears;
  fclears[0].color = vk::ClearColorValue(0.f, 0.f, 0.f, 0.f);  // linear depth
  fclears[1].color = vk::ClearColorValue(0.f, 0.f, 0.f, 0.f);  // color
  fclears[2].depthStencil = vk::ClearDepthStencilValue(1.0f, 0);
  vk::RenderPassBeginInfo fbi(
      *fluidFB.renderPass, *fluidFB.frameBuffers[currentFrameIndex],
      vk::Rect2D({0, 0}, {fluidFB.width, fluidFB.height}), fclears);
  auto& cb = drawCmdBuffers[currentFrameIndex];
  cb.beginRenderPass(fbi, vk::SubpassContents::eInline);
  cb.setViewport(0, vk::Viewport(0.f, 0.f, (float)fluidFB.width,
                                 (float)fluidFB.height, 0.f, 1.f));
  cb.setScissor(0, vk::Rect2D({0, 0}, {fluidFB.width, fluidFB.height}));
  cb.bindPipeline(vk::PipelineBindPoint::eGraphics, *fluidDepthPipeline);
  cb.bindDescriptorSets(vk::PipelineBindPoint::eGraphics, *pipelineLayout, 0,
                        {*descriptorSets[currentFrameIndex]}, nullptr);
  cb.bindVertexBuffers(0, particleBuffers[currentFrameIndex]->getBuffer(),
                       {0});
  cb.draw(numParticles, 1, 0, 0);
  cb.endRenderPass();
}
```

The render pass's final-layout transition (`eShaderReadOnlyOptimal`) + the
subpass dependency make the targets sampleable in the main pass; no extra barrier
needed.

- [ ] **Step 2: Draw the composite inside the main render pass**

After the canvas quad draw (`paint_splatter.cpp:2562`) and before the legacy
particle block, add:

```cpp
if (renderMode != RenderMode::Sprite && numParticles > 0) {
  updateSsfUbo_alreadyCalledInRender();  // (no-op marker; UBO updated in render())
  auto& cb = drawCmdBuffers[currentFrameIndex];
  cb.bindPipeline(vk::PipelineBindPoint::eGraphics, *fluidCompositePipeline);
  cb.bindDescriptorSets(vk::PipelineBindPoint::eGraphics,
                        *fluidCompositePipelineLayout, 0,
                        {*ssfDescriptorSets[currentFrameIndex]}, nullptr);
  cb.draw(3, 1, 0, 0);
}
```

(Delete the `updateSsfUbo_alreadyCalledInRender();` placeholder line — it only
documents that the UBO write happens in `render()`/`updateSsfUbo`, not here. Add
the `fluidCompositePipelineLayout` handle to the hpp and assign it in
`createFluidComposite`.)

- [ ] **Step 3: Reconfigure (none) + build + RUN — SLICE 1 GATE**

```
cmake --build build --target paint_splatter
cd build && ./src/examples/paint_splatter/paint_splatter
```
Switch render mode to **"Fluid depth (debug)"**. Expected on screen: droplets
appear as **grayscale blobs whose shade tracks distance** (nearer = brighter, or
the inverse — note which). Confirm **zero validation output**.

- [ ] **Step 4: Readback sanity (optional but recommended)**

If unsure depth is populated, temporarily copy `fluidFB.linearDepth[frame]` to a
host buffer (reuse the in-graphics-cmd readback pattern from the debug log) and
assert some texels are non-zero where droplets are. Remove after confirming.

- [ ] **Step 5: USER VISUAL GATE** — stop here, show the user, get confirmation
that depth blobs look spatially correct before proceeding. Note any sign flips
needed in `fluid_depth.frag` (see the implementation note in Task 1.4).

- [ ] **Step 6: Commit**

```bash
clang-format -i src/examples/paint_splatter/paint_splatter.cpp
git add src/examples/paint_splatter/paint_splatter.cpp src/examples/paint_splatter/paint_splatter.hpp
git commit -m "feat(paint_splatter): wire offscreen depth pass + debug composite (slice 1)"
```

---

# SLICE 2 — Bilateral blur + normal reconstruction + lighting

Goal: the depth blobs become a **merged, lit, glossy surface**. Adds the blur
compute pass, the `depthSmooth`/`depthBlurTmp` storage images, and a real lighting
composite.

---

### Task 2.1: Smoothed-depth storage images + blur descriptor layout

**Files:** `paint_splatter.hpp` / `.cpp`

- [ ] **Step 1: Add per-frame storage images (hpp + cpp)**

```cpp
std::vector<std::unique_ptr<vgeu::VgeuImage>> fluidDepthSmooth, fluidDepthTmp;
```
Create them in `prepareFluidFramebuffer` (same w/h) with usage
`eStorage | eSampled`, format `eR32Sfloat`, and transition them to
`vk::ImageLayout::eGeneral` once at creation (reuse the layout-transition helper
used for `canvasImage`; or a one-time barrier). `depthSmooth` must be **sampled**
by the composite, `depthTmp` is compute-internal.

- [ ] **Step 2: Blur descriptor set layout (compute)**

Add `vk::raii::DescriptorSetLayout fluidBlurSetLayout` with two
`eStorageImage` bindings (0 = input, 1 = output), compute stage. Plus a push
constant range for the blur direction + params (see Task 2.2). Allocate **two**
descriptor sets per frame:
- set "X": input = `fluidFB.linearDepth[i]` (as storage; add `eStorage` usage to
  it in `createAttachment` for the linearDepth target — update Task 1.3's usage to
  include `eStorage`), output = `fluidDepthTmp[i]`.
- set "Y": input = `fluidDepthTmp[i]`, output = `fluidDepthSmooth[i]`.

> Reading `linearDepth` as a storage image requires it to be in `eGeneral` layout
> during the blur. Simplest: render the depth pass with final layout `eGeneral`
> instead of `eShaderReadOnlyOptimal` (change Task 1.3 `ad[0]` finalLayout to
> `eGeneral` and sample it via the composite from `eGeneral` — combined-image
> sampler from a GENERAL-layout image is valid). Keep `color` final layout
> `eShaderReadOnlyOptimal`.

- [ ] **Step 3: Bump pool `eStorageImage` count** by
`MAX_CONCURRENT_FRAMES * 4` (2 sets × 2 bindings) and `maxSets` by
`MAX_CONCURRENT_FRAMES * 2`.

- [ ] **Step 4: Build; VL-clean.** Commit.

```bash
git commit -am "feat(paint_splatter): smoothed-depth images + blur descriptors"
```

---

### Task 2.2: `fluid_blur.comp` (separable bilateral)

**Files:** Create `shaders/paint_splatter/fluid_blur.comp`

- [ ] **Step 1: Write the shader**

```glsl
#version 450
layout(local_size_x = 16, local_size_y = 16) in;
layout(set = 0, binding = 0, r32f) uniform readonly image2D inDepth;
layout(set = 0, binding = 1, r32f) uniform writeonly image2D outDepth;

layout(push_constant) uniform Push {
  ivec2 dir;        // (1,0) for x pass, (0,1) for y pass
  int   radius;     // taps each side
  float depthSigma; // bilateral depth falloff
} pc;

void main() {
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  ivec2 sz = imageSize(inDepth);
  if (p.x >= sz.x || p.y >= sz.y) return;
  float c = imageLoad(inDepth, p).r;
  if (c == 0.0) { imageStore(outDepth, p, vec4(0.0)); return; }  // background
  float sum = 0.0, wsum = 0.0;
  for (int i = -pc.radius; i <= pc.radius; ++i) {
    ivec2 q = p + pc.dir * i;
    if (q.x < 0 || q.y < 0 || q.x >= sz.x || q.y >= sz.y) continue;
    float s = imageLoad(inDepth, q).r;
    if (s == 0.0) continue;
    float ws = exp(-float(i * i) / (2.0 * 9.0));               // spatial
    float wd = exp(-((s - c) * (s - c)) /
                   (2.0 * pc.depthSigma * pc.depthSigma));     // range
    float w = ws * wd;
    sum += s * w; wsum += w;
  }
  imageStore(outDepth, p, vec4(wsum > 0.0 ? sum / wsum : c, 0, 0, 0));
}
```

- [ ] **Step 2: Reconfigure + build** (produces `fluid_blur.comp.spv`).
- [ ] **Step 3: Commit.**

```bash
git add shaders/paint_splatter/fluid_blur.comp
git commit -m "feat(paint_splatter): separable bilateral depth-blur compute"
```

---

### Task 2.3: Blur pipeline + dispatch wiring

**Files:** `paint_splatter.hpp` / `.cpp` (`buildCommandBuffers`)

- [ ] **Step 1: Pipeline + layout**

Add `vk::raii::Pipeline fluidBlurPipeline` and a `vk::raii::PipelineLayout
fluidBlurPipelineLayout` over `fluidBlurSetLayout` with the push-constant range
(`sizeof(BlurPush)`, compute stage). Define `struct BlurPush { glm::ivec2 dir;
int radius; float depthSigma; };` in the hpp. Create the compute pipeline from
`fluid_blur.comp.spv` (copy the compute-pipeline creation used for `compute.deposit`).

- [ ] **Step 2: Dispatch X then Y between the depth pass and the main pass**

After the offscreen depth `endRenderPass()` (Task 1.7 step 1) and before the main
`beginRenderPass`, add (graphics queue):

```cpp
if (renderMode != RenderMode::Sprite && numParticles > 0) {
  auto& cb = drawCmdBuffers[currentFrameIndex];
  const uint32_t gx = (fluidFB.width + 15u) / 16u;
  const uint32_t gy = (fluidFB.height + 15u) / 16u;
  cb.bindPipeline(vk::PipelineBindPoint::eCompute, *fluidBlurPipeline);
  // Pass X: linearDepth -> tmp
  BlurPush px{{1, 0}, 8, fluidBlurDepthSigma};
  cb.pushConstants<BlurPush>(*fluidBlurPipelineLayout,
                             vk::ShaderStageFlagBits::eCompute, 0, px);
  cb.bindDescriptorSets(vk::PipelineBindPoint::eCompute,
                        *fluidBlurPipelineLayout, 0,
                        {*fluidBlurSetsX[currentFrameIndex]}, nullptr);
  cb.dispatch(gx, gy, 1);
  // barrier tmp: write -> read
  imageBarrierGeneral(cb, *fluidDepthTmp[currentFrameIndex]);  // helper below
  // Pass Y: tmp -> smooth
  BlurPush py{{0, 1}, 8, fluidBlurDepthSigma};
  cb.pushConstants<BlurPush>(*fluidBlurPipelineLayout,
                             vk::ShaderStageFlagBits::eCompute, 0, py);
  cb.bindDescriptorSets(vk::PipelineBindPoint::eCompute,
                        *fluidBlurPipelineLayout, 0,
                        {*fluidBlurSetsY[currentFrameIndex]}, nullptr);
  cb.dispatch(gx, gy, 1);
  imageBarrierGeneral(cb, *fluidDepthSmooth[currentFrameIndex]);
}
```

Also add a barrier after the depth render pass so its `linearDepth` writes (color
attachment output) are visible to the blur's image read (compute), and one after
pass Y making `fluidDepthSmooth` visible to the composite's fragment sample. Use a
small helper:

```cpp
void VgeExample::imageBarrierGeneral(vk::raii::CommandBuffer& cb,
                                     vk::Image img) {
  vk::ImageMemoryBarrier b(
      vk::AccessFlagBits::eShaderWrite,
      vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite,
      vk::ImageLayout::eGeneral, vk::ImageLayout::eGeneral,
      VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img,
      vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1));
  cb.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                     vk::PipelineStageFlagBits::eComputeShader |
                         vk::PipelineStageFlagBits::eFragmentShader,
                     {}, nullptr, nullptr, b);
}
```

Add `fluidBlurSetsX` / `fluidBlurSetsY` vectors (the two per-frame sets from Task
2.1). Declare `imageBarrierGeneral` in the hpp.

- [ ] **Step 3: Build + run; VL-clean.** The grayscale debug view should now look
**smoother** (blurred). Commit.

```bash
clang-format -i src/examples/paint_splatter/paint_splatter.cpp src/examples/paint_splatter/paint_splatter.hpp
git add -A
git commit -m "feat(paint_splatter): wire bilateral blur dispatches (x,y)"
```

---

### Task 2.4: Lit composite (normal reconstruction + Blinn-Phong)

**Files:** Modify `shaders/paint_splatter/fluid_composite.frag`; bind `depthSmooth`.

- [ ] **Step 1: Add the smoothed-depth sampler binding (binding 3)**

Update `createFluidComposite`'s layout to add binding 3 = `eCombinedImageSampler`
(fluidDepthSmooth) and write it per-frame. Bump the `eCombinedImageSampler` pool
count by `MAX_CONCURRENT_FRAMES`.

- [ ] **Step 2: Replace `fluid_composite.frag` with the lit version**

```glsl
#version 450
layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D fluidLinearDepth;  // unblurred
layout(set = 0, binding = 1) uniform sampler2D fluidColor;
layout(set = 0, binding = 2) uniform SsfUbo {
  mat4 invProjection;
  vec4 lightDir;
  vec4 params0;   // x specPower y specStrength z thicknessScale w mode
  vec4 params1;   // x ambient y zNear z zFar w blurDepthSigma
  vec4 texel;     // xy = 1/w,1/h
} ssf;
layout(set = 0, binding = 3) uniform sampler2D fluidDepthSmooth;

// Reconstruct view-space position from a stored eye-z + screen uv.
vec3 viewPos(vec2 uv, float eyeZ) {
  vec2 ndc = uv * 2.0 - 1.0;
  vec4 clip = vec4(ndc, 0.0, 1.0);
  vec4 vp = ssf.invProjection * clip;
  vp /= vp.w;
  // Scale the ray so its z equals the measured eyeZ.
  vec3 dir = vp.xyz / vp.z;
  return dir * eyeZ;
}

void main() {
  float z = texture(fluidDepthSmooth, vUv).r;
  if (z == 0.0) discard;
  vec2 t = ssf.texel.xy;
  float zx = texture(fluidDepthSmooth, vUv + vec2(t.x, 0)).r;
  float zy = texture(fluidDepthSmooth, vUv + vec2(0, t.y)).r;
  // one-sided fallback at silhouettes
  if (zx == 0.0) zx = texture(fluidDepthSmooth, vUv - vec2(t.x, 0)).r;
  if (zy == 0.0) zy = texture(fluidDepthSmooth, vUv - vec2(0, t.y)).r;
  vec3 P  = viewPos(vUv, z);
  vec3 Px = viewPos(vUv + vec2(t.x, 0), zx);
  vec3 Py = viewPos(vUv + vec2(0, t.y), zy);
  vec3 N = normalize(cross(Px - P, Py - P));

  vec3 base = texture(fluidColor, vUv).rgb;
  vec3 L = normalize(-ssf.lightDir.xyz);
  vec3 V = normalize(-P);
  vec3 H = normalize(L + V);
  float diff = max(dot(N, L), 0.0);
  float spec = pow(max(dot(N, H), 0.0), ssf.params0.x) * ssf.params0.y;
  vec3 col = base * (ssf.params1.x + diff) + vec3(spec);
  outColor = vec4(col, 1.0);
}
```

> The `cross` order / `N` sign depends on the LH convention; if the surface lights
> from the wrong side, negate `N`. Tune at the visual gate.

- [ ] **Step 3: Composite pipeline depth**

Now that the composite represents real geometry, change its pipeline to write
`gl_FragDepth`. Add to `fluid_composite.frag`:
```glsl
// after computing z:
vec4 clip = ssf.invProjection;  // (do NOT reuse; compute proper clip instead)
```
Actually compute hardware depth from `z` using the projection. Simplest robust
path: pass `projection` too (add it to `SsfUbo` is overkill — instead reuse
`GlobalUbo`). **Decision:** bind `GlobalUbo` to the composite as binding 4 and
compute `gl_FragDepth = (proj * vec4(0,0,z,1)).z / (proj*vec4(0,0,z,1)).w;`. Add
binding 4 = `eUniformBuffer` (GlobalUbo) and write the existing
`uniformBuffers[i]`. Keep the composite-pipeline depth test ON, write ON so it
occludes the canvas and depth-sorts with markers.

- [ ] **Step 4: Reconfigure + build + run — SLICE 2 GATE**

Mode "Fluid": droplets should now look like a **smooth, glossy, lit liquid
surface** with a specular highlight, not flat circles. VL-clean.

- [ ] **Step 5: USER VISUAL GATE** — confirm the lit surface; tune light dir /
gloss / normal sign live via ImGui.

- [ ] **Step 6: Commit.**

```bash
clang-format -i src/examples/paint_splatter/paint_splatter.cpp src/examples/paint_splatter/paint_splatter.hpp
git add -A
git commit -m "feat(paint_splatter): lit fluid composite (normal recon + Blinn-Phong) [slice 2]"
```

---

# SLICE 3 — Thickness + per-particle color + translucency

Goal: accumulate view-ray thickness and use it for Beer-Lambert darkening / richer
color → the finished opaque-paint look. Per-particle color is already carried in
`fluidColor` (nearest), so this slice is about depth-of-paint shading.

---

### Task 3.1: Thickness target + additive pipeline

**Files:** `paint_splatter.hpp`/`.cpp`; Create `shaders/paint_splatter/fluid_thickness.frag`

- [ ] **Step 1: Add thickness attachment**

In `prepareFluidFramebuffer`, add a third color attachment `thickness`
(`vk::Format::eR16Sfloat`, usage `eColorAttachment | eSampled`) per frame, OR a
**separate single-attachment offscreen pass**. Recommended (simpler blend state):
a separate `fluidThicknessFB` (one R16F color attachment, **no depth**), its own
render pass (loadOp clear, finalLayout `eShaderReadOnlyOptimal`).

- [ ] **Step 2: Write `fluid_thickness.frag` (reuse `fluid_depth.vert`)**

```glsl
#version 450
layout(location = 0) in vec3 vColor;
layout(location = 1) in float vEyeZ;
layout(location = 2) in float vRadius;
layout(location = 0) out float outThickness;
void main() {
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(c, c);
  if (r2 > 1.0) discard;
  // Chord length through the sphere at this offset ~ 2*r*sqrt(1-r2).
  outThickness = 2.0 * vRadius * sqrt(max(0.0, 1.0 - r2));
}
```

- [ ] **Step 3: Thickness pipeline**

Copy `createFluidDepthPipeline` → `createFluidThicknessPipeline`: same
`fluid_depth.vert`, frag = `fluid_thickness.frag`, **depth test OFF, depth write
OFF**, **single color attachment, additive blend** (`src=eOne dst=eOne
op=eAdd`), render pass = the thickness pass's render pass.

- [ ] **Step 4: Record the thickness pass** right after the depth pass in
`buildCommandBuffers` (same particle draw, different FB/pipeline). Reconfigure +
build; VL-clean. Commit.

```bash
git add -A && git commit -m "feat(paint_splatter): additive thickness pass [slice 3]"
```

---

### Task 3.2: Use thickness in the composite

**Files:** Modify `fluid_composite.frag`; bind thickness (binding 5).

- [ ] **Step 1: Add thickness sampler binding (5)** to the composite layout +
per-frame write; bump pool sampler count by `MAX_CONCURRENT_FRAMES`.

- [ ] **Step 2: Apply Beer-Lambert darkening + fake SSS**

In `fluid_composite.frag`, after computing `base`:

```glsl
float thick = texture(fluidThickness, vUv).r * ssf.params0.z;  // thicknessScale
// Beer-Lambert: thicker paint = more saturated / darker toward its own hue.
vec3 absorb = exp(-(1.0 - base) * thick);   // per-channel absorption
vec3 paint = base * absorb;
// weak translucency: thin edges let a touch of light through (fake SSS).
float sss = exp(-thick) * max(dot(N, L), 0.0) * 0.3;
vec3 col = paint * (ssf.params1.x + diff) + vec3(spec) + base * sss;
outColor = vec4(col, 1.0);
```

- [ ] **Step 3: Reconfigure + build + run — SLICE 3 GATE.** Thick droplet cores
read as deep, saturated paint; thin edges lighter. VL-clean.

- [ ] **Step 4: USER VISUAL GATE** — tune `fluidThicknessScale` via ImGui.

- [ ] **Step 5: Commit.**

```bash
clang-format -i src/examples/paint_splatter/paint_splatter.cpp src/examples/paint_splatter/paint_splatter.hpp
git add -A
git commit -m "feat(paint_splatter): thickness-based paint shading [slice 3]"
```

---

### Task 3.3: ImGui slider surface + docs

**Files:** `paint_splatter.cpp` (ImGui), `docs/paint_splatter_debug_log.md`

- [ ] **Step 1: Add sliders** under the "Render mode" combo:
`fluidSpecPower`, `fluidSpecStrength`, `fluidThicknessScale`, `fluidAmbient`,
`fluidBlurDepthSigma`, and the light direction (or a single light-angle float).
Use `ImGui::DragFloat` (project convention, see post-M6 tuning note).

- [ ] **Step 2: Append a "Screen-Space Fluid Rendering" section** to
`docs/paint_splatter_debug_log.md` recording: the pipeline, the sign-tuning gotchas
(depth/normal LH convention), and final slider defaults.

- [ ] **Step 3: Commit.**

```bash
git add -A
git commit -m "feat(paint_splatter): SSF render ImGui sliders + debug-log notes"
```

---

# SLICE 4 — (OPTIONAL, LATER) Transparent-water mode

Only do this slice if/when the user wants option 2. The entire front end (depth,
blur, normal, thickness) is reused; only the composite gains a branch on
`params0.w` (mode).

---

### Task 4.1: Capture the scene color for refraction

**Files:** `paint_splatter.hpp`/`.cpp`

- [ ] **Step 1:** Before the composite, copy the current swapchain/scene color
(canvas already drawn) into a sampleable `sceneColor` image (blit or a prior
fullscreen copy), bound to the composite as binding 6. (The canvas is the only
thing behind the fluid, so an alternative is to re-sample the canvas texture
directly via its UV — cheaper; decide at implementation time.)

- [ ] **Step 2:** Build; VL-clean. Commit.

---

### Task 4.2: Fresnel + screen-space refraction branch

**Files:** `fluid_composite.frag`

- [ ] **Step 1:** Add, guarded by `if (ssf.params0.w > 0.5)`:

```glsl
// Fresnel (Schlick) + thickness-tinted refraction.
float F0 = 0.02;
float fres = F0 + (1.0 - F0) * pow(1.0 - max(dot(N, V), 0.0), 5.0);
vec2 refrUv = vUv + N.xy * ssf.texel.xy * (thick * 20.0);  // screen-space bend
vec3 behind = texture(sceneColor, refrUv).rgb;
vec3 tint = exp(-(1.0 - base) * thick);       // Beer-Lambert tint of water body
vec3 refracted = behind * tint;
vec3 water = mix(refracted, vec3(spec) + base * 0.0, fres) + vec3(spec);
col = water;
```

- [ ] **Step 2:** Add a "water / paint" toggle to ImGui driving `fluidWaterMode`.

- [ ] **Step 3:** Reconfigure + build + run — SLICE 4 GATE. Water mode shows
refraction + Fresnel rim; paint mode unchanged. VL-clean. USER VISUAL GATE.

- [ ] **Step 4:** Commit.

```bash
git add -A && git commit -m "feat(paint_splatter): optional water mode (Fresnel + SS refraction) [slice 4]"
```

---

## Self-Review (author checklist — already applied)

- **Spec coverage:** §1 problem → slices replace sprites; §2 material (paint
  primary, water optional) → slices 1-3 paint, slice 4 water; §3 data flow →
  Tasks 1.3/1.5/1.7 (depth), 2.x (blur/normal/light), 3.x (thickness), composite
  1.6/2.4/3.2; §4 targets → Task 1.3 + 2.1 + 3.1; §5 imposters → Task 1.4; §6
  blur/normal/lighting → Tasks 2.2-2.4; §7 composite/integration/toggle → 1.6/1.7
  + RenderMode (1.1); §8 slices → the 4 slice headers; §9 verification → the
  Verification Method block + per-task gates.
- **Placeholders:** the only intentional deferral is slice 4 step "decide at
  implementation time" for scene-color capture (genuinely a small impl choice),
  and the LH sign-tuning notes (expected on-screen tuning, not missing code).
- **Type consistency:** `SsfUbo` fields and `params0/params1/texel` packing match
  between the struct (Task 1.2) and every shader that declares the block; the
  `RenderMode` enum, pipeline/layout handle names, and `fluidFB`/`fluidDepthSmooth`
  members are used consistently across tasks.

---

## Execution Handoff

Two execution options:

1. **Subagent-Driven (recommended)** — a fresh subagent per task, review between
   tasks, fast iteration. **But note:** the visual GATES (1.7, 2.4, 3.2) require a
   human at the screen — those are hard stops regardless of execution style.
2. **Inline Execution** — execute in this session with checkpoints.

This plan is graphics-heavy with several on-screen tuning points (depth/normal
sign conventions), so expect to pause at each slice gate to tune live.
