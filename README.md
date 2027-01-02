# Vulkan-Graphics-Example
To study and implement interesting examples in Computer Graphics using Vulkan API

## References
1. Existing Vulkan examples repo  
    https://github.com/SaschaWillems/Vulkan
2. https://github.com/blurrypiano/littleVulkanEngine
3. https://vulkan-tutorial.com/
4. Physically-based simulations (The Ten Minute Physics)  
    https://matthias-research.github.io/pages/tenMinutePhysics/index.html

# Environment & Setup

Mainly tested on Windows, Linux builds are supported as well.

## 1. Install the tools

| Preset | Platform | Compiler | Notes |
| --- | --- | --- | --- |
| `clang-windows` | Windows | LLVM Clang | default, also needs the Visual Studio C++ libraries |
| `msvc` | Windows | Visual Studio 2022 | does not need Ninja or LLVM |
| `mingw` | Windows | MinGW-w64 GCC | from `MINGW_PATH`, otherwise from `PATH` |
| `gcc` | Linux | GCC | |
| `clang` | Linux | Clang | |
| `web` | any | Emscripten | runs in a browser with WebGPU, see [docs/10_web.md](docs/10_web.md) |

Windows (default preset), then open a new terminal:
```
winget install Kitware.CMake Ninja-build.Ninja LLVM.LLVM KhronosGroup.VulkanSDK Microsoft.PowerShell
winget install Microsoft.VisualStudio.2022.BuildTools --override "--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```
Skip the second command if Visual Studio 2022 with "Desktop development with C++"
is installed.

Ubuntu 22.04 or newer:
```
sudo apt install g++ cmake ninja-build libvulkan-dev glslang-tools xorg-dev vulkan-validationlayers
```

Requirements in other environments: CMake 3.21+, a C++17 compiler, Ninja (except
for `msvc`), the Vulkan loader library and `glslangValidator`.

## 2. Fetch the [externals](external)

```
git submodule update --init
git -C external/Vulkan-Hpp submodule update --init Vulkan-Headers
```

The second command fetches the Vulkan headers matching the pinned Vulkan-Hpp,
so the build does not depend on the installed SDK version. Avoid `--recursive`,
it also downloads large repositories that are not needed.

License of the assets: [assets](assets)

## 3. Build and run

```
cmake --preset gcc
cmake --build --preset gcc-debug
./build/gcc/bin/Debug/<example>
```

On Windows, [dev.ps1](dev.ps1) (PowerShell 7) shortens these commands:
```
.\dev build                    # all examples with the default preset (clang-windows Debug)
.\dev run cloth                # build and run one example
.\dev run cloth -Toolchain msvc -Config Release --width 800
.\dev shot pbr                 # render without a window to screenshots/pbr.png
.\dev web cloth                # build for the browser and open it (docs/10_web.md)
.\dev list                     # examples and presets
.\dev clean                    # delete the build directory of a preset
```
Set `VGE_TOOLCHAIN` to change the default preset. Shaders are compiled to
`build/<preset>/shaders` as part of the build. `triangle` and `cloth` also have them
in [Slang](docs/10_web.md#slang-shaders-to-compare): `--shaders slang`, if CMake found
`slangc`.

## 4. Run without a window

Every example can render offscreen and write the last frame to a PNG file, for
example to check a change in a script:
```
<example> --headless --frames 120 --screenshot out.png
```
| Option | |
| --- | --- |
| `--headless` | no window; 60 frames, a fixed time step of 1/60 s and no UI by default |
| `--frames N` | exit after N frames (with a window as well) and print the average frame time |
| `--screenshot file.png` | write the last frame |
| `--fixed-dt s` | constant time step |
| `--ui`, `--no-ui` | show or hide the UI |

The exit code is 2 if the validation layer (Debug builds) reported errors. The
file only ever contains the image rendered by the example, not the desktop.
On Linux this also works without a display or a GPU, with the software driver from
`mesa-vulkan-drivers`.

`--help` lists the options of an example, e.g. `pbd --only 6 --soft-bodies 100`.

# [Examples](src/examples)

## [triangle](src/examples/triangle)
![image](https://github.com/keechang-choi/Vulkan-Graphics-Example/assets/49244613/184f2e34-0c22-4939-ae92-c2fc3c03a88e)

## [pipelines](src/examples/pipelines)
![image](https://github.com/keechang-choi/Vulkan-Graphics-Example/assets/49244613/cd856a55-5888-4852-bcea-a8c16b5c772e)

## [animation](src/examples/animation)
- animation, skinning, dynamic uniform buffers  
![image](https://github.com/keechang-choi/Vulkan-Graphics-Example/assets/49244613/3dbcdfbf-a977-4924-969f-3087a8875882)

## [particle](src/examples/particle)
- particle compute shader,
- scenes: `--preset default|orbit|rosette|euler-drift|burst|yin-yang|apple|fox|fox-trail|ship`
- references:
  - n body system: https://github.com/SaschaWillems/Vulkan/tree/master/examples/computenbody
  - model mesh attraction: https://github.com/byumjin/WebGL2-GPU-Particle
  - skinning in compute shader: https://github.com/KaminariOS/rustracer/tree/main
  - numerical integration: https://adamsturge.github.io/Engine-Blog/index.html

|     |     | 
| --- | --- | 
| ![image](https://github.com/keechang-choi/Vulkan-Graphics-Example/assets/49244613/c32eebec-0b68-4a3e-9f7c-75a768202c9f)  | ![image](https://github.com/keechang-choi/Vulkan-Graphics-Example/assets/49244613/1664e1c8-9f7a-486f-b01a-735522c0ed20) |
| ![image](https://github.com/keechang-choi/Vulkan-Graphics-Example/assets/49244613/6af233a0-eb81-4b06-83e1-d515195412ca) |![image](https://github.com/keechang-choi/Vulkan-Graphics-Example/assets/49244613/ff3554b7-35d3-4a3d-9752-133b70aa3d79) |
| ![image](https://github.com/keechang-choi/Vulkan-Graphics-Example/assets/49244613/6f3b388f-1311-4aac-b34e-e766fbd3fc7c) | ![image](https://github.com/keechang-choi/Vulkan-Graphics-Example/assets/49244613/9a2c6c61-2e4d-4740-baa4-b0373ff5f38d) |
| ![image](https://github.com/keechang-choi/Vulkan-Graphics-Example/assets/49244613/59a21bf7-9177-4c69-8053-e0ce0c56cd99) | ![image](https://github.com/keechang-choi/Vulkan-Graphics-Example/assets/49244613/95bd0fd0-a8e1-4cb4-8942-13331bf5f7f7) |



## [PBD](src/examples/pbd)
- Position Based Dynamics on CPU
- 2d simulation examples from [The Ten Minute Physics](https://matthias-research.github.io/pages/tenMinutePhysics/index.html)


|     |     |
| --- | --- |
| ![image](https://github.com/keechang-choi/Vulkan-Graphics-Example/assets/49244613/129e7a94-2e60-4199-a857-23accaf26a1b) | ![image](https://github.com/keechang-choi/Vulkan-Graphics-Example/assets/49244613/f6f369eb-5575-48f5-a821-6cd5e9815e3a) |
| ![image](https://github.com/keechang-choi/Vulkan-Graphics-Example/assets/49244613/df7958b3-45de-4bb1-8f2d-b8b43c3732f5) | ![image](https://github.com/keechang-choi/Vulkan-Graphics-Example/assets/49244613/e9966c9b-6272-4ef5-b1c0-d6c1a19ef509) |



## [cloth](src/examples/cloth)
- PBD cloth simulation on GPU (vulkan compute shader)
- geometry shader for debugging normals
- references:
  - [Vulkan/examples/computecloth/computecloth.cpp at master · SaschaWillems/Vulkan (github.com)](https://github.com/SaschaWillems/Vulkan/blob/master/examples/computecloth/computecloth.cpp)
  - [Vulkan/shaders/glsl/computecloth/cloth.comp at master · SaschaWillems/Vulkan (github.com)](https://github.com/SaschaWillems/Vulkan/blob/master/shaders/glsl/computecloth/cloth.comp)
  - lecture 14, 15, 16 from  [The Ten Minute Physics](https://matthias-research.github.io/pages/tenMinutePhysics/index.html)
  - [python with warp code in lec 16](https://github.com/matthias-research/pages/blob/master/tenMinutePhysics/16-GPUCloth.py)


|     |     |
| --- | --- |
| ![Untitled (25)](https://github.com/keechang-choi/Vulkan-Graphics-Example/assets/49244613/eb9abc95-140c-485a-b48b-b1f2095b1065) | ![Untitled (14)](https://github.com/keechang-choi/Vulkan-Graphics-Example/assets/49244613/4906d557-bef7-4fd1-9f68-a61591ef3672) |
| ![Untitled (21)](https://github.com/keechang-choi/Vulkan-Graphics-Example/assets/49244613/33c337d0-80e4-4f45-8aaa-09e2116b97bb) | ![Untitled (26)](https://github.com/keechang-choi/Vulkan-Graphics-Example/assets/49244613/428520ff-5fd9-4595-b88a-63adac9340a4) |


## [deferred shading](src/examples/deferred)
- multi render target offscreen rendering.
- references
  - code: https://github.com/SaschaWillems/Vulkan/blob/master/examples/deferred/deferred.cpp
  - assets: [assets/README.md](assets/README.md)
<img width="2240" height="1506" alt="image" src="https://github.com/user-attachments/assets/f1344597-bb64-435f-b1d9-dce419839038" />

## [PBR](src/examples/pbr)
- deferred physically based rendering with image-based lighting (IBL)
- docs: [IBL theory](docs/ibl_theory.md), [bugfix notes](docs/08_pbr_bugfixes.md)

## [soap bubble](src/examples/soap_bubble)
- thin-film interference with screen-space reflection of the background

## [paint splatter](src/examples/paint_splatter)
- GPU Position Based Fluids poured from a pendulum, drawn as a screen-space liquid that dries into a Kubelka-Munk canvas
- scenes: `--preset default|ribbon|rosette|lissajous|filled-box|overflow|crown`
- docs: [09_paint_splatter.md](docs/09_paint_splatter.md)

## Step by step examples
These three grow with `--step N`, or the "step" menu, one idea at a time. Desktop only.

### [multithreading](src/examples/multithreading)
- command buffers recorded on several threads, then separate simulation and render threads
- docs: [11_multithreading.md](docs/11_multithreading.md)

### [fur](src/examples/fur)
- shells and simulated strands on a sphere, a fox and an apple; comb, blow and trim with the mouse
- docs: [12_fur.md](docs/12_fur.md)

### [path tracer](src/examples/path_tracer)
- from one ray per pixel to an offline renderer: shadow rays, mirrors and glass, path tracing, importance sampling, HDR sky, depth of field
- the same in real time: one path per pixel, averaged over frames and neighbors (SVGF, TAA)
- click a pixel to see the paths of its rays
- needs a GPU with `VK_KHR_ray_tracing_pipeline`
- step 9 learns while it draws: a network that knows the indirect light, and one that chooses the filter (needs `slangc`)
- docs: [13_path_tracer.md](docs/13_path_tracer.md)

### [portals](src/examples/portals)
- mirrors, window glass and portals with the stencil buffer, mirrors in mirrors, walking through portals
- the same world with rays, to compare pixel by pixel
- docs: [14_portals.md](docs/14_portals.md)

### [oit](src/examples/oit)
- order-independent transparency, eight ways side by side: unsorted, sorted, depth peeling, per-pixel linked lists, weighted blended, moments, stochastic, rays
- glass that cuts through glass, smoke and hair; error, GPU time and memory of each method
- docs: [15_oit.md](docs/15_oit.md)

### [antialiasing](src/examples/antialiasing)
- SSAA, MSAA, alpha to coverage, FXAA, SMAA-like, TAA and filtering in the shader, compared with 64 samples per pixel
- magnifying glass, split view, error, flicker, GPU time and memory
- docs: [16_antialiasing.md](docs/16_antialiasing.md)

### [neural_image](src/examples/neural_image)
- one picture learned in four ways with the same number of bytes: a network of the coordinates, the same with waves, feature grids, 2D Gaussians
- trained in compute shaders with the automatic differentiation of Slang, without Python; needs `slangc` and float atomics
- docs: [17_neural_image.md](docs/17_neural_image.md)

### [gaussian_splatting](src/examples/gaussian_splatting)
- viewer for 3D Gaussians, from trained `.ply` files or made from the models of this repository
- the same scene in six ways: centers, solid ellipses, unsorted, sorted by the CPU, sorted by the GPU (radix sort), stochastic
- colors that depend on the direction (spherical harmonics), and what blur does to small Gaussians
- docs: [18_gaussian_splatting.md](docs/18_gaussian_splatting.md)

### [radiance_fields](src/examples/radiance_fields)
- a 3D scene learned from photos with known cameras, which `path_tracer --photos` takes: a network of position and direction (NeRF), a hash grid with a small network, and 3D Gaussians with a differentiable rasterizer
- measured on photos that were not used for the training
- the picture appears coarse while the camera moves and gets finer when it rests
- docs: [19_radiance_fields.md](docs/19_radiance_fields.md)

### [inverse_rendering](src/examples/inverse_rendering)
- material, light and shape found from pictures, so that the light can be changed
- derivatives of moving edges in three ways, light as spherical Gaussians, shape as a grid of distances
- compared with the hidden numbers, also for known light, noise and few photos
- docs: [20_inverse_rendering.md](docs/20_inverse_rendering.md)

### [sky](src/examples/sky)
- the whole sky with several kinds of clouds that drift, merge, dissolve and form again; weather and time of day change without cuts
- colors from scattering: air, ozone, droplets (Mie theory), ice crystals and rain, with halos, sundogs and rainbows
- right click names the cloud or the light at that place, in Latin or English and in Korean; the view follows the sun, and the moon at night
- lens clouds, streets, holes, fog in the valleys, lightning, and now and then an airplane with its trail
- docs: [22_sky.md](docs/22_sky.md)
