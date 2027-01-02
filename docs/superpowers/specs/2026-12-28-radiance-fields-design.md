# Neural rendering, stage 3: learning a scene from pictures

Part of `2026-12-28-neural-rendering-roadmap.md`. The first real 3D
reconstruction: pictures with known cameras go in, a scene that can be seen from
anywhere comes out. One example, `radiance_fields`, in two commits.

## Steps of the example

1. NeRF: a network of position and direction, with waves (Mildenhall 2020)
2. The same with learned numbers in a hash grid and a small network (Müller 2022)
3. 3D Gaussians, drawn by a differentiable rasterizer (Kerbl 2023)

All three see the same pictures, are drawn from the same views, and are measured
on views that were not used for training.

## Pictures

A new mode of `path_tracer`, `--photos <directory>`: about 64 views for training
and 8 for testing, 400 x 400, spread evenly over the upper half of a sphere, with
the exact cameras in a text file. Pixels that see only the sky become black, so
that the scene ends somewhere. The pictures are not committed: a command makes
them.

## Part A: volumes (steps 1 and 2)

- A ray is a sum of `transmittance * (1 - exp(-density * length)) * color`: the
  same formula as blending from front to back.
- Networks and Adam come from `neural_image` and move to `shaders/common`, since
  this is their second user. The batch of a layer is then rays times samples.
- Samples: evenly with a random shift, and with step 2 fewer in empty space. The
  second network of NeRF for finding better samples is explained, not built.

### Coarse first, then finer

Gaussians are drawn anew for every view in a few milliseconds (3.5 ms for 560,000
in `gaussian_splatting`). A network that is asked at many places of every ray is
not that fast, so the viewer of steps 1 and 2 works as an offline renderer does:

- while the camera moves: one ray for 8 x 8 or 4 x 4 pixels, chosen so that a
  frame stays within a budget (`--budget`, in ms)
- when it rests: the missing pixels, coarse to fine, then more samples for each
  ray, averaged over frames
- shown: time until the first picture, until all pixels, and the error over time

Training goes from coarse to fine too: small pictures first, then larger ones. It
is measured whether that helps. In step 3 the counterpart is the stochastic
method of `gaussian_splatting`: one frame is rough, a resting camera refines it.

## Part B: Gaussians (step 3)

- Pictures are drawn in tiles of 16 x 16 pixels by a compute shader, because the
  hardware blends but does not remember what it needs for derivatives.
- Key of the sort: tile and depth, 10 + 18 bits. `GpuSort` stays as it is.
- Backward goes over the same list again and recomputes instead of storing.
- Number of Gaussians: chosen between two ways.

| Way | For | Against |
|---|---|---|
| Splitting, cloning, pruning (Kerbl 2023) | the original, well known | several thresholds, buffers that grow |
| **Fixed number, dead ones move to where others are opaque, some noise (Kheradmand 2024, picked)** | short, no growing buffers | another paper to explain |

- What was learned is saved as `.ply` and opens in `gaussian_splatting`.

## Checks

- derivatives against differences, for the ray and for the rasterizer
- the rasterizer against the picture of `gaussian_splatting` for the same file
- error on the test views, over time, for all three

## Limits

- 8 GB, shared with other work: at most 2 GB. Pictures 64 x 400 x 400 x 4 bytes
  are 41 MB, 200,000 Gaussians with derivatives and moments about 200 MB.
- Training is interrupted and continued (`--save-state`, `--load-state`), so that
  no run keeps the GPU longer than about 20 minutes.

## May change

Size and number of the pictures, spherical harmonics in step 3 (degree 1 first),
the time each method gets.
