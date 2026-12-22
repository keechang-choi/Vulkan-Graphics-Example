# Screen-Space Fluid Rendering — Design Spec

**Date:** 2026-06-07
**Example:** `paint_splatter`
**Scope:** Realistic rendering of the *airborne / falling* PBF droplets (the live
particles). The canvas deposition path (deposit/resolve → RGBA8 canvas) is **out
of scope** and unchanged.

Companion to the paint_splatter debug log
(`docs/paint_splatter_debug_log.md`, see lines ~394–441 where this direction was
first sketched).

---

## 1. Problem

Today the falling liquid is drawn by `particle.vert`/`particle.frag` as **flat
point sprites**: `gl_PointCoord` clips a disk and `inColor` is output directly —
no depth, no lighting, no surface. It reads as "flat colored circles", not
liquid.

We want the droplets to look like **real liquid**. The established real-time
technique for thousands–tens-of-thousands of particles is **screen-space fluid
rendering** (van der Laan / Green, "Screen Space Fluid Rendering"): render
particle surface depth, smooth it, reconstruct normals, shade. Offline VFX builds
a mesh (marching cubes) and ray-traces; real-time uses screen space because mesh
generation per frame is too expensive. Marching-cubes is therefore rejected.

## 2. Material target (decided)

**Primary = opaque / glossy paint** (option 1). Paint is opaque-to-translucent
and glossy, *not* transparent water, so the pipeline centers on a **lit surface +
thickness-based darkening/translucency**, and **skips refraction**.

**Secondary (later, optional) = transparent water** (option 2): adds Fresnel +
specular + screen-space refraction as a composite-stage branch behind a "water /
paint" toggle. Both modes share the entire depth → blur → normal → thickness
front end; only the final composite branch differs. This keeps option 2 a small
add-on, implemented last and gated separately.

## 3. Architecture / data flow

The current renderer is a **single render pass** to the swapchain (canvas quad →
particle sprites → spoid markers → pendulum chain → ImGui), with deposit/resolve
dispatched as compute on the graphics queue *before* the render pass. Screen-space
fluid inserts offscreen work in front and composites inside the main pass:

```
[graphics queue, before the main render pass]
 (1) deposit / resolve            ← unchanged (canvas accumulation)
 (2) Fluid Depth pass (offscreen MRT): particles as sphere imposters
        → fluidDepth (R32F, eye-space linear z; nearest via depth test)
        → fluidColor (RGBA8, nearest particle's color = per-particle color free)
 (3) Thickness pass (offscreen, additive blend, depth test OFF)
        → thickness (R16F, accumulated along the view ray)
 (4) Bilateral blur (compute, separable x→y, ping-pong)
        → depthSmooth (R32F)

[main render pass]
 canvas quad
 → Fluid Composite (fullscreen triangle):
       reconstruct view-pos from depthSmooth → normal via screen-space
       derivatives → Blinn-Phong lighting; thickness → darken / translucency;
       fluidColor → base color. Writes gl_FragDepth from the fluid eye-depth so
       the canvas is occluded correctly and markers depth-sort against it.
 → spoid markers → pendulum chain → ImGui   (unchanged)
```

Precedent for the offscreen MRT plumbing already exists in the repo:
`deferred.cpp`/`deferred.hpp` provide `createAttachment(format, ...)` and a
`FrameBuffer` struct (attachments + dedicated `renderPass` + `framebuffer`). Reuse
that pattern rather than inventing new helpers.

## 4. Render targets

Offscreen, swapchain-sized, replicated **×MAX_CONCURRENT_FRAMES** (to avoid
in-flight frames racing a shared transient target — same per-frame replication as
`uniformBuffers`). Full resolution for now; a half-res downscale is a later
optimization, not in this spec.

| Target       | Format           | Role                                   | Notes |
|--------------|------------------|----------------------------------------|-------|
| fluidDepth   | R32_SFLOAT       | eye-space linear depth (nearest)       | needs a D32 depth attachment for the nearest test |
| fluidColor   | R8G8B8A8_UNORM   | per-particle surface color (nearest)   | written only by the depth-test winner |
| thickness    | R16_SFLOAT       | accumulated thickness                  | additive blend, depth test OFF → separate pipeline |
| depthSmooth  | R32_SFLOAT       | blurred depth                          | compute output, storage image |

The Fluid Depth pass is one offscreen render pass with two color attachments
(fluidDepth, fluidColor) + a depth attachment. The Thickness pass needs depth
test OFF and additive blend, which conflicts with the depth pass's settings, so it
is a **separate pipeline** (it may share the offscreen framebuffer with its own
attachment, or be its own small pass — implementation detail for the plan).

## 5. Sphere imposters (shared by slices 1 & 2)

Keep the existing **point-list + `gl_PointSize`** draw of the particle SSBO; only
the shaders change. In the imposter fragment shader:

- `gl_PointCoord` → discard outside the unit disk; compute sphere normal `N`.
- Sphere surface eye-z = center eye-z − radius·N.z → write **linear eye depth to
  fluidDepth** and **clip depth to `gl_FragDepth`** so the nearest particle wins
  the depth test.
- Output `inColor` to fluidColor.

`gl_PointSize` projects the particle's **world radius** (tied to
`depositRadius` / the spoid `holeRadius`) to screen pixels; reuse the existing
`pointScale` slider (`GlobalUbo.renderParams.x`).

## 6. Blur / normal / lighting

- **Bilateral blur** (slice 2): separable two-pass compute (x then y). Weight
  falls off where the depth difference is large, preserving silhouette edges
  (prevents bleeding across droplet boundaries / the background). Dispatched on
  the graphics queue like deposit/resolve.
- **Normal reconstruction** (slice 2): in the composite shader, reconstruct
  view-space position from `depthSmooth`, then `normal = normalize(cross(ddx(P),
  ddy(P)))`. Use one-sided differences near large depth discontinuities so
  silhouettes stay crisp.
- **Lighting — opaque paint** (slices 2–3): base = fluidColor; Blinn-Phong
  diffuse + specular from the reconstructed normal; modulate by thickness for
  Beer-Lambert-style darkening / richer color and a weak fake-SSS term. Light
  direction, gloss/specular power, and thickness strength are ImGui sliders.

## 7. Composite & integration

- The composite is a single fullscreen triangle drawn in the **main render pass**,
  after the canvas quad and before the markers. It writes `gl_FragDepth` from the
  fluid eye-depth → the canvas behind is occluded and the 3D spoid markers
  depth-sort against the fluid automatically.
- `showParticles` toggle switches between the legacy flat sprites (debug) and the
  new fluid render. The slice-1 grayscale depth view is a sub-mode under this
  toggle.
- **Slice 4 (optional, later):** add a Fresnel + screen-space-refraction branch in
  the composite plus a "water / paint" mode toggle. The depth/blur/normal/
  thickness front end is reused unchanged.

## 8. Slices (each ends in a VL-clean build + on-screen user gate)

1. **Fluid Depth pass + debug depth view** — particles rendered as imposters into
   the offscreen fluidDepth target; a grayscale debug view confirms depth is
   sane. No lighting yet.
2. **Blur + normal + lighting** — bilateral blur, normal reconstruction, and
   Blinn-Phong over the nearest-particle color. First appearance of a merged,
   glossy liquid surface.
3. **Thickness + per-particle color + translucency** — additive thickness pass;
   composite uses thickness for darkening/translucency and fluidColor as the base
   → finished paint look.
4. **(Optional, later) Water mode** — Fresnel + screen-space refraction behind a
   mode toggle.

## 9. Verification

Per the project's established method (no unit-test harness in the repo):
validation-layer-clean (zero VL / STDERR), struct `static_assert`s where UBO/SSBO
layouts change, and a **user visual gate** at the end of each slice. Where useful,
a readback sanity check (e.g. fluidDepth non-empty where particles exist).

## 10. Out of scope

- Canvas deposition / pigment mixing (unchanged).
- The PBF simulation itself (resolution, crown splash, cohesion) — rendering only.
  Note: a sparser sim (current `kParticleSpacing` tuning) yields thinner surface
  coverage; if the rendered film looks patchy, that is a *sim density* tuning
  target tracked elsewhere, not a rendering bug.
- Half-resolution fluid targets / upscaling (future optimization).
- Marching-cubes / mesh surface (rejected: per-frame mesh cost).
```
