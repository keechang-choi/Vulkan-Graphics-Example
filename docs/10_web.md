# Web build (WebAssembly + WebGPU)

The examples also run in a browser, from the same C++ and shader sources. All but
three, and some steps: see [what cannot run](#what-cannot-run-in-a-browser).

```
.\scripts\setup_web.ps1          # once: Emscripten 7.0.5, Tint, slangc, about 2 GB
.\dev web triangle               # build (Release), serve on localhost:8092, open
.\dev web particle --preset ship # arguments work as on the desktop
```

Without `dev.ps1`:

```
cmake --preset web
cmake --build --preset web-release
python scripts/serve_web.py build/web/bin/Release
```

A browser with WebGPU is needed, and `https://` or `localhost`: on a plain
`http://` address `navigator.gpu` does not exist.

`setup_web.ps1` writes the tool locations to `cmake/WebTools.local.cmake`. The
variables `VGE_EMSDK`, `VGE_TINT_DIR` and `VGE_PYTHON` (with pillow and numpy) do
the same. `VGE_SLANG_DIR` is optional, without slangc there are only the GLSL
shaders.

## How it works

| Part | Desktop | Web |
| --- | --- | --- |
| Vulkan functions | the driver | [src/webgpu/vk_webgpu.cpp](../src/webgpu/vk_webgpu.cpp), on top of `webgpu.h` |
| Shaders | GLSL → SPIR-V | GLSL → SPIR-V → WGSL ([scripts/glsl_to_wgsl.py](../scripts/glsl_to_wgsl.py)) |
| Window, input | GLFW | GLFW of Emscripten |
| Assets | files | packed into `<example>.data` |
| Start | `main()` | [web/vge.js](../web/vge.js) gets the WebGPU device, then calls `main()` |

`vk_webgpu.cpp` implements the part of Vulkan that the examples use, and stops
with a message for anything else. It is not a general Vulkan implementation.

Command buffers are recorded as lists of functions and replayed at
`vkQueueSubmit`. Memory visible to the host lives in the WebAssembly heap and is
uploaded at that moment.

### Numbers shared with the shader script

WebGPU has no combined image samplers, no push constants of this size and only 4
bind groups. Both `glsl_to_wgsl.py` and `vk_webgpu.cpp` therefore use:

- binding `b` → `2b`, its sampler → `2b + 1`
- descriptor sets `2n` and `2n + 1` → bind group `n`, the second one from binding 400
- binding 900 of group 0: viewport size, for points
- binding 902 of group 0: push constants, as a uniform buffer with dynamic offsets

`VGE_WEB` is defined while shaders are compiled for the web.

### What WebGPU does not have

| Vulkan | Here |
| --- | --- |
| points with a size | a quad per point |
| geometry shader (normals of cloth) | the vertex shader, drawn twice per vertex |
| wireframe | an index buffer of lines |
| atomic operations on images | storage buffers |
| atomic float addition | a compare and swap loop |
| 16-bit UNORM textures | 16-bit float |
| linear filtering of depth | four `texelFetch` |
| `gl_ClipDistance` | an extension that not every browser has: the distance goes to the fragment shader, which discards ([clip.glsl](../shaders/portals/clip.glsl)) |
| arrays of textures | the layers of one texture, all with the same size (`createSkinLayers()` of `fur`) |
| 2 or 8 samples per pixel | only 1 or 4 |
| depth test before a shader that writes to a buffer (`early_fragment_tests`) | the resolve pass of `oit` throws away what is behind a wall |
| blending 32-bit float | optional; `oit` uses 16-bit moments without it |
| `sample` only on the input of a fragment shader | also on the output of the vertex shader ([object_sample.vert](../shaders/antialiasing/object_sample.vert)) |
| blits, clears | render passes |
| waiting for the GPU | not possible, see below |

## Differences from the desktop

- Lines are always 1 pixel wide. Most visible in the trails of `particle`.
- Data read back from the GPU arrives a few frames later. `vkGetFenceStatus` is
  `VK_NOT_READY` until then, so code must poll a fence, not wait for one.
- A texture cannot be bound in the pass that draws into it, even if the shader
  never reads it. A shared `#include` with a `sampler2D` is enough for that.
- There are no GPU timestamps, so `oit` and `antialiasing` show no times, no error
  and no counts of shader runs there. There is no validation layer. WebGPU's own errors are
  shown on the page and in the console.
- The frame rate is limited by the display.
- Textures have at most 1024 pixels and the environment map 2048
  ([scripts/web_assets.py](../scripts/web_assets.py)). The files in `assets/` stay
  as they are.
- Optional features of WebGPU must not be required, many phones lack
  `float32-filterable` for example. Test with `web_shot.mjs --features 0`, which
  also lowers the limits to those that WebGPU guarantees: 128 MB per storage
  buffer, 8 storage buffers per shader stage, 32 bytes per pixel in all color
  attachments together. `deferred` (40) and `pbr` (48) need more than the last one.
- Constant array indices must be in range for every value of the specialization
  constants, also in branches that these constants switch off. Otherwise the
  pipeline is invalid, and only with those values: test every preset.

- A number divided by almost zero ends differently: the moments of `oit` had black
  pixels in the browser that the desktop did not show, until the bias against
  rounding was larger. Compare both pictures, not only the errors.

## What cannot run in a browser

| | Why | What it would take |
| --- | --- | --- |
| `path_tracer`, step 7 of `portals`, step 8 of `oit` | WebGPU has no acceleration structures, ray queries or ray tracing pipelines, so the hardware that finds the hits is out of reach | an own BVH, built by the CPU and traversed in a compute shader: another renderer, and many times slower |
| `multithreading` | A thread in a browser is a worker with its own JavaScript objects, and WebGPU objects cannot be used by two of them. There are no secondary command buffers either, only render bundles. Shared memory needs two HTTP headers (COOP, COEP) that many hosts do not set | threads for the simulation only, which is not what the example shows |
| `neural_image` | Many threads add to one float, and WGSL has atomics for integers only | sums without atomics or with fixed point numbers, for the training. Only drawing what was learned would work |
| `radiance_fields`, `inverse_rendering` | The same: the training adds floats from many threads | the same |

`VGE_DESKTOP_ONLY` in [src/examples/CMakeLists.txt](../src/examples/CMakeLists.txt)
lists these examples. Shaders with `_rt.` in their name are skipped.

## Checking a change

```
node scripts/web_shot.mjs cloth out.png -- --frames 120 --fixed-dt 0.0166667 --no-ui
```

runs the Debug build in a headless Chrome or Edge, saves the page and fails on any
error (`--config Release` for the other one). Node 22 or newer; emsdk contains
one. The same arguments with `--headless --screenshot` give the desktop image to
compare with.

## Adding an example

1. List its files from `assets/` as `VGE_ASSETS_<example>` in
   [cmake/Web.cmake](../cmake/Web.cmake), and shared shader directories as
   `VGE_SHADERS_<example>`.
2. Build and run it. `not supported: ...` names what `vk_webgpu.cpp` still lacks.

## Embedding in another page

Copy `<example>.js`, `.wasm`, `.data` (if there is one) and `vge.js`.
[web/controls.js](../web/controls.js) adds buttons for the keys, for touch screens,
and lists the scenes (presets) of each example. Where an example reads the mouse,
it also lets a touch act as the left, right or middle button:

```html
<div style="position: relative; width: fit-content">
  <canvas id="canvas" tabindex="0"></canvas>
</div>
<script type="module">
  import { start } from "./vge.js";
  import { addControls } from "./controls.js";
  const canvas = document.getElementById("canvas");
  await start("triangle", {
    canvas,
    args: ["--width", "1280", "--height", "720"],
  });
  addControls("triangle", canvas);
</script>
```

`--width` and `--height` are the size of the canvas. Do not scale it with CSS, the
mouse position would no longer match. One example per page: use an `<iframe>` for several, which also ends the old one.

## Slang shaders, to compare

`triangle` and `cloth` have all their shaders in Slang too, next to the GLSL files:

```
.\dev run cloth --shaders slang
.\dev web cloth --shaders slang
```

| | GLSL | Slang |
| --- | --- | --- |
| Desktop | glslang → SPIR-V | slangc → GLSL → glslang → SPIR-V |
| Web | glslang → SPIR-V → Tint → WGSL | slangc → WGSL |
| Limits of WebGPU are handled by | `glsl_to_wgsl.py` | the shaders, with [common/vge.slang](../shaders/common/vge.slang) |
| Entry points | one file each | functions `<name>_<stage>`, several per file |

slangc comes with recent Vulkan SDKs and with `setup_web.ps1`. CMake finds it through
`VGE_SLANG_DIR` or the SDK ([cmake/Slang.cmake](../cmake/Slang.cmake)).

Image and speed are the same (`cloth`: 0.80 ms on the desktop).

What the Slang shaders have to do themselves:

- `BIND(b, set)` gives the numbers above, `PUSH_CONSTANT` a uniform buffer.
- `GROUP_SIZE(x, y, z)`: Slang cannot size work groups with specialization
  constants in WGSL. [slang_to_wgsl.py](../scripts/slang_to_wgsl.py) puts them in.
- `AtomicFloat`: compare and swap on the web.
- `clipPosition()` flips the y axis.
- `#ifdef WEB` where the vertex shader replaces a geometry shader.
- Sample textures before a branch: `?:` and `&&` short-circuit in Slang.

On the desktop `-emit-spirv-via-glsl` is used. The SPIR-V that slangc writes directly
needs `maintenance4` (`LocalSizeId`) and `shaderBufferFloat32Atomics`, and
validation layers older than Slang reject it.

To add an example, write `shaders/<example>/*.slang` with every shader it loads, under
the same names.
