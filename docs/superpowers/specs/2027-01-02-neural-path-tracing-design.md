# Neural rendering, stage 5: networks inside the renderer

Part of `2026-12-28-neural-rendering-roadmap.md`. Until now the network was the
scene. Here the scene is known, and the network learns what is slow to compute,
while the program runs.

## Where

Step 9 of `path_tracer`, not an example of its own as the roadmap said: the
scenes, the rays and the filter to compare with are all there. The training is in
Slang, so without slangc steps 1 to 8 stay as they are and 9 is missing.

## Parts

1. **Cache of indirect light** (Müller et al. 2021). A hash grid and a small
   network, as in stage 3, answer: how much light leaves this point because other
   surfaces light it? A path asks at its second surface and ends there. Light
   that arrives directly is still sampled, the network only knows the rest.
   - Learns from a few thousand paths of every frame. What they find at their end
     comes from the cache itself, so one more bounce is learned with every round.
   - Mirrors, glass and smooth metal are not asked, the path goes on.
2. **Learned filter.** The filter of step 8 has constants that were chosen by
   hand: how different may brightness, normal and distance be? A small network
   chooses them for every pixel from what is known there. It learns while running
   without a clean picture: the other sample of the same pixel is as good on
   average (Lehtinen et al. 2018).

Each can be switched on alone: `--cache`, `--learned-filter`.

## What is measured

Error at equal time against step 8, standing and moving, for three scenes, as in
`docs/13_path_tracer.md`. The time of the training counts. Also how long the cache
needs after a start, and how wrong it is on average (it is biased, step 7 is not).
If step 8 stays better, that is the result.

## Checks

- derivatives against differences
- cache against indirect light from many paths, at chosen points
- with a cache that is never asked, the picture is the one of step 8

## What changed

- The learned filter does not choose tolerances but how to mix the light after 0 to
  5 passes. So the derivative does not have to go through the passes.
- The networks are only in Slang. Rays write down questions, a compute shader
  answers them.
- Step 9 allows 12 bounces: only glass and mirrors use them.
- Results are in `docs/13_path_tracer.md`: the cache pays off in closed rooms, the
  learned filter hardly helps, and could not have helped much.

## Limits

Only the camera moves, as in step 8. Cooperative vectors are not used: the driver
may not have them, and plain products are measured first.
