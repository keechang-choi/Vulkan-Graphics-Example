# Neural rendering, stage 2: viewer for 3D Gaussians

Part of `2026-12-28-neural-rendering-roadmap.md`. Learned Gaussians come in
stage 3; this one draws them, and shows why the order is the hard part.

## Steps of the example `gaussian_splatting`

1. points: only the centers
2. solid ellipses with a depth test: the shapes
3. soft ellipses, blended in the order of the file: wrong
4. the same, sorted by the CPU
5. sorted by the GPU (radix sort), otherwise as 4
6. stochastic: no order at all, as in `oit`, averaged over frames

Any two can be compared with `PictureCompare`.

## Parts

- `cloud.cpp`: Gaussians from a `.ply` file as 3DGS writes them, or made from
  the surfaces of our models (flat discs with the color of the texture, simple
  light and shadow, and a gold ball whose reflection is stored in spherical
  harmonics). Can also write such a file.
- `project.comp`: covariance to the screen, color for the direction of view, key
- `sort_count`, `sort_reduce`, `sort_scan`, `sort_scatter`: 4 bits a pass,
  stable, without subgroups, so that it could run in a browser too
- `splat.vert`, `splat.frag`: a quad for every Gaussian

| Sort | For | Against |
|---|---|---|
| **Radix sort, 4 bits a pass (picked)** | short, deterministic, fast enough | 7 passes for exact depths |
| Bitonic sort | shorter | log² passes over all data |
| Single sweep with 8 bits | fastest | needs forward progress of threads, long |

## Checks

- `--check-sort`: order of the GPU against `std::stable_sort`, for sizes around
  the borders of the blocks too
- picture of 5 equal to 4
- a real trained scene is drawn (not in the repository)
- written and read again: the same picture
