# Neural rendering: the whole road

Status: approved to start, 2026-12-28. Stage 1 has a design of its own
(`2026-12-28-neural-image-design.md`, approved with this one). Stages 2 to 5 are
coarse on purpose: each is worked out when it starts, with what the stage before
has shown, and **may change**. All of it happens on the branch
`neural-rendering`, which is merged when everything is done.

The thread through all stages: what holds the scene, and how is rendering
differentiated?

| Stage | Example | Shows | Uses | Done when |
|---|---|---|---|---|
| 1 | `neural_image` | One image in an MLP, with encoding, in a feature grid, in 2D Gaussians, all of one size | `PictureCompare`, Slang | Gradients checked, four methods measured |
| 2 | `gaussian_splatting` | Viewer: projection of 3D Gaussians, radix sort on the GPU, spherical harmonics | blending of `oit`, prefix sum of `paint_splatter` | A public trained scene and a scene made from our models run in real time; order checked against a CPU sort |
| 3 | `radiance_fields` | NeRF and 3D Gaussians learned from the same pictures | pictures and exact cameras of `path_tracer`, parts of 1 and 2 | Both compared on views that were not used for training |
| 4 | `inverse_rendering` | Material, light and shape (SDF) found from pictures | `pbr`, image based lighting | Known values are found again; ambiguous cases are shown as such |
| 5 | `neural_path_tracing` | Cache of indirect light and a denoiser, trained while running | realtime mode of `path_tracer` | Error at equal time against the existing filter |

## Status, 2026-12-29

Stages 1, 2 and 3 are done. Stage 4 has a design
(`2026-12-28-inverse-rendering-design.md`) and no code yet, stage 5 only the row
in the table above. The branch is merged when all five are done.

## Shared parts

Moved to `src/base` and `shaders/common` only when a second example needs them:
parameter buffers with gradients and Adam, check of gradients, radix sort,
reading and writing of Gaussians.

## Open questions, with the present guess

- Stage 2: which public scene? Its license has to allow it; it is downloaded by
  the user or a script, never committed.
- Stage 3: 8 GB of memory. Guess: 50 to 100 views of 400 x 400, up to about
  200,000 Gaussians, splitting and pruning simplified. Largest stage, in two
  parts (NeRF, then Gaussians).
- Stage 3: camera poses are known. Finding them (structure from motion) is
  explained in the notes only; refining slightly wrong ones is an option.
- Stage 4: edges of shapes have no derivative in rasterization. Guess: SDF with
  a soft edge, and the notes explain the alternatives.
- Stage 5: plain matrix products or cooperative vectors? Measured first. If the
  denoiser does not beat the existing filter, that is the result.

## Not planned as examples

Structure from motion and diffusion models: notes only. Web versions: looked at
again at the end, for the parts that only draw.

## Every stage ends with

An example that runs headless without validation errors, `docs/`, lessons in the
notes with sources, measurements, and a commit.
