# Neural rendering, stage 1: fitting one image

Status: approved 2026-12-28. The other stages: `2026-12-28-neural-rendering-roadmap.md`.

## Why

This repository is for learning and experimenting. The reader knows graphics,
university mathematics and basic machine learning, but neither neural rendering
nor automatic differentiation in shaders. All five stages turn around two
questions: what holds the scene, and how is rendering differentiated? Stage 1
asks both with the smallest scene there is, one image.

Later stages: 2 viewer for 3D Gaussians, 3 NeRF and 3D Gaussians learned from
pictures of the path tracer, 4 inverse rendering, 5 networks inside the path
tracer. Each gets its own design.

## Goals

- Example `neural_image`: the target next to what has been learned, live.
- Four ways with the same number of bytes:
  1. MLP of the coordinates
  2. MLP of sines and cosines of the coordinates
  3. grid of learned features and a small MLP
  4. 2D Gaussians, without a network
- Quality (PSNR), size, time of a training step and of drawing, picture of the
  error, all from our own measurements.
- A lesson about automatic differentiation in Slang, for someone who knows
  `loss.backward()` in PyTorch.

Not goals: the best possible compression, Python, large networks, a web version
(float atomics are missing there), and following the chapters of a book.

## Approaches

| | For | Against |
|---|---|---|
| **A. Slang with automatic differentiation, trained in compute shaders (picked)** | One language for model and gradient, everything visible in this repository, needed again in stages 3 to 5 | Needs `slangc` |
| B. GLSL with gradients by hand | No new tool, shows every step | Every change of a model means new derivations; errors are easy |
| C. PyTorch trains, Vulkan draws | Known tools, fast matrix kernels | Hides what should be learned here; CUDA setup |

A small part of B stays in as a check of A.

## How it works

One loss function per pixel, `loss(pixel) = |model(position) - target|^2`, and
one generated derivative, `bwd_diff(loss)`. The models differ only in
`model()`. They share:

1. `clear`: gradients to zero
2. `train`: 8192 random pixels, one thread each. Reading a parameter goes
   through `load(i)`, whose hand-written derivative adds to `gradient[i]` with a
   float atomic.
3. `adam`: one thread per parameter
4. `evaluate`: all pixels, to the picture that is shown

Parameters, gradients and the two moments of Adam are plain storage buffers.
The window shows the target and all results side by side (changed while building:
`PictureCompare` only knows two pictures); the UI
has method, pause, steps per frame, learning rate and size.

## Checks

- `--check-gradients`: automatic differentiation against central differences for
  all four, and against a derivative by hand for the first. Exit code tells.
- No validation errors in Debug, for all methods.
- Same seed, same steps: PSNR agrees between runs within a small tolerance
  (the order of float atomics is not fixed).

## Notes outside the repository

New section "neural rendering": a map of the field; automatic differentiation in
Slang; fitting an image, with the frequency bias and why encodings help. Each
one ties formulas to lines of our shaders, separates papers from our own
simplifications and measurements, and lists its sources.

## Decided by the builder

- Budget about 36 KB, target 512 x 512, both changeable.
- Without `slangc`, or without float atomics, the example is not built or says
  why it cannot run; nothing else changes.
- No cooperative vectors yet; they come in stage 5 if they pay off.
