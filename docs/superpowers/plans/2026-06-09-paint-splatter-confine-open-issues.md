# Paint Splatter — Confine / Boundary / SSF Open Issues (TODO)

Status as of 2026-06-09. Branch `claude-test`. **Nothing in this batch is
committed** — all changes are uncommitted, awaiting on-screen visual gates.
This file tracks what was tried, what works, and what is still open, so we stop
guessing blind and pick items up deliberately.

**Update 2026-12-23:** slice 4b (canvas refraction) is done, by intersecting the
refracted ray with the canvas plane. For #1 (floor gap), the splats were drawn
about 3.5x smaller than the sphere whose depth they wrote; that mismatch is fixed,
but the confined-tub gap itself still needs an on-screen check. #2 and #3 are
unchanged.

Coordinate convention reminder: floor is the X-Z plane at `y = cmax.y = 0`;
"up" is **−y** (`cmin.y = −kDomainHeight`); camera sits above (−y) and behind
(−z). Fluid lives at `y < 0`. Smoothing radius `h = 0.1`, particle spacing
`0.03` (both unscaled); domain x/z/height scale with `worldScale`.

## DONE this session (built clean, awaiting visual confirmation)

- **SSF edge-aware normals** (`fluid_composite.frag`, `axisDiff`): per-axis
  forward/backward difference, keep smaller |Δz| (Green/van der Laan). User: "좀
  나아졌다". ✅ confirmed good.
- **Confine rim-spill + absolute wall height** (`pbf_delta.comp`,
  `updateComputeUbo`, hpp, UI): `confineWallHeight` is now an ABSOLUTE world
  height of the tub rim, clamped to `kDomainHeight*0.95`; x/z clamp applies only
  below the rim so fluid above it spills over. "wall height (world)" UI slider.
- **Rounded-corner tub** (`pbf_delta.comp`): xz projected onto a rounded
  rectangle (corner radius `0.2*min(width,depth)`) instead of independent x/z
  clamps, so particles don't funnel into sharp 90° corners. ⏳ awaiting gate.
  (Kept; independent of the reverted cohesion fade. Revert too if a clean
  baseline is wanted.)

## SSF reference improvements (Green GDC2010) — committed
- **Edge-aware normals** (p.17), **world-space-constant blur radius** (p.20),
  **wrapped diffuse** (p.37), **thickness blur** (p.45): all committed, tunable
  via the "Screen-space fluid" UI sliders (wrap/thickness-blur 0 = disabled).
- **Water mode slice 4a** (p.39-50, `fluid_composite.frag`, "water mode" UI
  toggle): Fresnel (Schlick, F0=0.02) mix of reflection + refraction sampling a
  PROCEDURAL sky (`skyColor`), Beer-Lambert tint through thickness, sun glint.
  A droplet reads as a glassy water bead. **Slice 4b DEFERRED**: true
  screen-space refraction of the SCENE behind the droplet (canvas/marks, Green
  p.49 `bg(uv + N.xy*thickness)`) needs the scene colour captured to a sampled
  target before the fluid composite runs (the composite can't read the swapchain
  it writes). That's a framebuffer restructure (render canvas+markers to an
  offscreen colour attachment, sample it in the composite, blit/redraw to the
  swapchain) — its own slice when wanted.

## OPEN — needs visual evidence before more code (stop guessing)

### 1. Floor gap — liquid floats above y=0  ⛔ UNRESOLVED (highest priority)
Symptom: a visible empty band between the canvas floor (y=0) and the bottom of
the rendered liquid; persists through every SIM change tried (boundary density,
cohesion fade) → **most likely a RENDER artifact, not the solver.**
Leading hypothesis: the SSF depth pass stores the camera-facing sphere surface
`surfEyeZ = vEyeZ − vRadius*nz` (`fluid_depth.frag`). For the bottom layer
(centres clamped to y=0) the reconstructed surface is offset toward the camera
by ~`vRadius` (= `0.05*pointScale` = 0.025 at default), i.e. up/forward → the
liquid's visible bottom sits ~vRadius above the floor plane.
Fix options to try (verify one at a time):
  - (a) Let particle centres sink below the visual floor by ~render radius
    (floor clamp at `cmax.y + vRadius`) so the sphere FRONTS meet y=0. Needs the
    render radius available to the compute UBO (not currently there).
  - (b) In the composite, pull the reconstructed bottom surface down to the
    floor plane near y=0.
  - (c) Reduce the depth-pass radius offset (trades against rounded-normal look).
First: confirm WHAT is in the gap on screen (canvas plane vs background).

### 2. Corner crowding  ⏳ MITIGATED, verify
Rounded-corner tub (done) should spread the jam. If corners still over-pack, the
proper fix is **boundary particles (Akinci-style)** that contribute both density
AND a pressure gradient, so geometrically over-packed corners get a real
repulsive force (a scalar density term alone can't, because corner particles
read under-dense even when packed — two walls cut the kernel support). Bigger
work; only if rounding is insufficient.

### 3. Overflow cull at y=0  ⛔ OPEN (recapture fix reverted — it broke confine)
Requested: spilled particles vanish only AFTER they land at y=0 outside the
canvas; were vanishing too early.
  - **Cull band**: tightened `pbf_finalize.comp` from `cmax.y − 0.2*h` to
    `cmax.y − 0.05*h`. User reports this had **no observable effect** ("의미
    없다"), and the too-early disappearance is STILL unfixed. Almost certainly
    because under confine the off-canvas clause (`|x|>cmax`) is essentially never
    true — particles are walled in (clamped below the rim, recaptured if they
    crest it), so the off-canvas cull never runs and the band value is MOOT.
    ⇒ The "vanishes too early" the user sees is likely a DIFFERENT removal path
    (or confine-OFF behaviour), not this cull. Needs on-screen evidence to
    localise: WHICH particles vanish, WHERE (above floor? at the edge?), and
    whether confine is on/off at the time. **User said: record only, do not keep
    fixing blind.** Left the 0.05*h band in place (harmless); the real fix waits
    on evidence + the per-particle "spilled" flag below.
  - **Recapture fix REVERTED**: tried an `insideFootprint` guard in
    `pbf_delta.comp` (skip the below-rim clamp for particles already outside the
    footprint). It BROKE confinement: the guard uses the POST-solve position, so
    a particle the solver pushed a hair past the wall reads "outside" → clamp
    skipped → it leaks through the wall → fluid no longer piles. A stateless
    position test cannot tell "spilled over the rim from above" from "leaking
    through the wall from inside". Reverted; confine piling restored.
  - **Proper fix (future)**: a PER-PARTICLE "spilled" flag set when a particle
    rises above the rim, then never re-clamped. No free struct slot right now
    (pos.w=wetness, vel.w=density-debug, predict.w=lambda, color.a=concentration);
    options: repurpose vel.w when colorByDensity is off, or a margin test (only
    recapture within ~1 spacing outside, treat far-outside as spilled).
Note: floor is a flat plane at y=0 everywhere (no cliff), so "pour down the
outside" really means "land just outside the footprint edge, then vanish".

### 4. Mounding — fluid fills floor then rises (not a bug)  ℹ️ USER TO TUNE
Near-inviscid Newtonian fluid seeks hydrostatic level → spreads floor-first
(water behaviour). XSPH only damps relative velocity, adds no shear resistance in
the position solve. User will tune `xsphC`/`cohesionFloor`/`velDamp` themselves.
If real paint-like mounding is wanted later: add floor friction (tangential
velocity damping near the floor) and/or a simple yield-stress in the solver;
`drySettle`/`dryRate>0` already freezes landed paint into a DRY set pile.

## Reverted (do not retry as-is)
- **Boundary cohesion fade** (`pbf_lambda`: ramp `cohesionFloor` 0→full over
  distance `h` from boundaries → compression-only near walls). It DID fix the
  side-wall float/clump on screen, but the user asked to revert it (cleaning the
  experimental boundary work back to baseline). `pbf_lambda.comp` is now back to
  its original state (UBO struct + `C = max(rho/rho0−1, −cohesionFloor)`).
  ⇒ **Side-wall + floor float/clump is OPEN again** (was the cohesion-on-
  under-dense-boundary artifact; see diagnosis in the 2026-06-09 history). The
  compression-only idea is sound if we want to revisit; it's the cohesion fade,
  just not wanted right now.
- **Boundary density compensation** (added ~0.5*rho0 at walls in `pbf_lambda`):
  fixed nothing the user could see and CAUSED the wall/floor gaps (raising
  near-wall density makes the solver push particles off the boundary). Fully
  reverted. The corner case it was meant to fix (#2) is better served by boundary
  particles or rounded corners.
