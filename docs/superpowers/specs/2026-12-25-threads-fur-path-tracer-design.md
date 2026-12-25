# Threads, fur and path tracing — three examples to learn from

Date: 2026-12-25
Branch: `fur-rt-threads`

## Intent

The repository is for learning. Each example is built in steps that can be run
on their own (`--step N`), so that the notes can go from theory to code to a
picture, one idea at a time. The reader knows rasterization and compute shaders
from the earlier examples, but nothing about ray or path tracing: that example
starts from "what is a ray".

## Goals

- `multithreading`, `fur`, `path_tracer` in `src/examples`, in that order.
- `--step N` and the same switch in the UI; every step has its own commit where
  it adds code.
- Works with `--headless --screenshot`, no validation errors.
- Learning notes with diagrams, measured numbers and exercises (outside of the
  repository); a short document per example in `docs/`.

## Non-goals

- Web versions. There is no ray tracing pipeline in WebGPU, and the others use
  threads and very many vertices. The web build leaves these examples out.
- Changing what the ten existing examples do.

## Approaches

| | Picked | Instead of | Why |
| --- | --- | --- | --- |
| threads | one example with parallel recording and thread separation | two examples | both can be compared on the same scene |
| fur | shells and compute strands, switchable | only one | shells are cheap but show layers from the side, strands are real curves |
| path tracing | ray tracing pipeline | ray queries, compute BVH | shader binding table and hit shaders are what is to be learned |
| steps | `--step N` in one program | finished code only, code with gaps | intermediate pictures stay reproducible |

## multithreading

A flock of birds, simulated on the CPU, one draw call per bird on purpose.

1. one thread does everything
2. secondary command buffers, still one thread
3. secondary command buffers recorded by N threads, a command pool per thread
   and frame in flight
4. the simulation has its own thread and fixed rate, the renderer interpolates
5. the renderer has its own thread too: the main thread keeps events and ImGui
   and hands over a copy of the draw data

The UI shows the work of every thread on a time line, and can add an artificial
load to each of them. With `--fixed-dt` (so also headless) the threads run in
lockstep and the pictures do not depend on the timing.

`VgeBase` gets hooks for this, which do nothing in the other examples.

## fur

Sphere, fox (animated) and apple.

1. shells
2. shells with shading, combing, gravity and wind
3. strands: roots scattered evenly over the surface, ribbons facing the camera
4. strand simulation in a compute shader; mouse: left combs, right blows, middle
   trims
5. strand lighting (Kajiya-Kay, Marschner) and shadows
6. clumps, curls, frizz, thin tips and antialiasing

## path_tracer

1. ray casting: a camera ray per pixel, what does it hit
2. direct light and shadow rays
3. Whitted ray tracing: mirror and glass
4. path tracing: random bounces, noise, accumulation
5. less noise: cosine sampling, light sampling, multiple importance sampling,
   Russian roulette
6. physically based materials, textures and an HDR environment
7. offline rendering: depth of field, tone mapping, a number of samples to
   reach, saving

A click on a pixel shows the path of its rays as lines in the scene.
