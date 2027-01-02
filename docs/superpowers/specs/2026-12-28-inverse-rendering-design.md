# Neural rendering, stage 4: material, light and shape from pictures

Part of `2026-12-28-neural-rendering-roadmap.md`. Stage 3 learns colors with the
light already in them. Here the picture is taken apart: what is the surface, and
what is the light? One example, `inverse_rendering`.

## Steps of the example

1. **Edges.** A disc in 2D whose place and size are learned. The derivative of a
   pixel is zero almost everywhere when a hard edge moves, so automatic
   differentiation finds nothing. Three ways: hard (does not learn), soft edge,
   and the missing term added at the boundary (Li et al. 2018).
2. **Material and light, known shape.** Base color (a grid), roughness and
   metalness, and the light as spherical Gaussians. Photos from 24 views.
3. **Shape too.** A grid of signed distances that starts as a ball. Rays find the
   surface by sphere tracing; its derivative comes from the implicit function
   theorem, not from the iterations. Silhouettes use the soft edge of step 1.

## What it shows

- The targets come from the same renderer with hidden numbers, so the result can
  be compared with the truth. This is easier than real photos (same model on both
  sides), and the docs say so. `--noise` adds errors.
- **Ambiguity**: twice the light and half the color give the same picture. Only
  products are found; the example prints both, with and without fixing one of
  them. A light that has no sharp parts hides the roughness.
- New light on the result: the reason to take it apart.

## Parts

- Light: 16 spherical Gaussians. Diffuse and specular have closed approximations
  that can be differentiated (Wang et al. 2009; PhySG, Zhang et al. 2021).
- `common/learning.slang` for parameters, Adam as in the other two examples.
- Regularisation of the shape: length of the gradient 1 (eikonal), smoothness.

## Checks

- derivatives against differences, for shading, the hit point and the soft edge
- hidden numbers against the ones that were found, up to the known ambiguity
- error of pictures with a light that was not used

## Limits

No shadows and no light between surfaces: both need more rays for every pixel,
and stage 5 is about those. At most 1 GB of memory and a few minutes.

## What changed

- One resolution was not enough: the distance is a sum of four grids, learned
  from coarse to fine. This made the difference between failure and success.
- Rays walk in steps of one length instead of sphere tracing, as the learned field
  is no distance at first. The steps also find the place closest to the surface.
