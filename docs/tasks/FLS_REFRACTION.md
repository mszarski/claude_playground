# Task: a sound-speed gradient in the water column for FLS and SAS

Written 2026-12-03 at the owner's request. Nothing here is built yet. Issue `sonar-xp9i`.

**The owner, 2026-12-03: go ahead, FLS first; SAS probably does not matter but is supported in the same
work ("might as well support it while we are at it"): the provider and the imaging correction are not
FLS-only, and SAS gets its scene, its tests and its measurement after the FLS ones.** Work order: (1) the Python reference provider, its oracles,
the FLS scenes and the measurement of what ignoring the profile costs; (2) the C++ engine, CUDA and Metal
synthesis, and the imaging correction.

## What is missing today (read first)

1. **The simulator's short-range tiers are isovelocity.** `free_field` and `image_source` use one sound
   speed; only the `eigenray` tier (Bellhop, a separate GPL-3 process) has water that changes with depth
   or range (`docs/handoff/SIMULATION.md`, the tiers row and "Range-dependent water"). No FLS or SAS
   scene uses the `eigenray` tier or carries a profile: all 42 scenes that name it are on `flank_32` or
   a `popoto_*` sonar (`configs/scenarios/`, counted 2026-12-03).
2. **The imaging kernel uses one sound speed per ping** (`libs/recon/include/sonar/recon/backproject_kernel.hpp`,
   `g.sound_speed`). Its only refraction is a flat water-to-sediment interface (`refracted_time`, D-23).
3. **So a thermocline's effect on FLS and SAS is neither simulated nor corrected, and has no oracle.**
   The FLS and SAS checks that exist are closed forms, our own independent backprojector
   (`tests/python/reference_bp.py`), the PICMUS ultrasound benchmark, and the image-source tier against
   Bellhop on a Pekeris waveguide (`docs/handoff/TESTS.md`): all isovelocity.

## Why it may matter (ours, a closed form, held by no test)

In a layer of constant gradient g a ray is an arc of radius c/g. Over a horizontal distance x a ray
launched level leaves the straight line by about x²g/(2c). With g = 1 s⁻¹ (5 m/s over 5 m, a strong
seasonal thermocline; an illustrative value, not a measured site) and c = 1500 m/s, that is 30 m at
x = 300 m (the far edge of `fls_120k`'s window, `configs/sonars/fls_120k.yaml`) and 3.3 m at 100 m.
The same bending moves the apparent elevation of a target, opens shadow zones at shallow grazing
angles, and puts a range-dependent error into SAS focusing when the survey speed of sound is taken at
the vehicle. How large these are on the shipped sonars is the first thing the package measures; the
figures above only say the question is worth asking.

## The package

Opt-in throughout: no shipped scene, record or default result changes.

1. **Simulation.** Let an FLS or SAS scene name the `eigenray` tier with a profile.
   - Find what stops it today (frequency 120 to 750 kHz, windows of 5 to 300 m, thousands of scatterers
     a ping, moving platform, wide vertical beams) and fix or state each. `BellhopProvider` reads
     arrivals from a (range, depth) grid and corrects the delay to first order from the node to the
     point (`python/gpusonar/sim/bellhop.py`): the grid steps that make that correction good to a small
     fraction of a wavelength at 120 kHz and above must be derived and tested, or the tier refused
     above a stated frequency.
   - A second, program-free route for short ranges: the layered ray code already in both engines
     (`libs/live/src/raytrace.cpp`, `python/gpusonar/raytrace.py`) as a provider for direct and
     single-bounce paths in a depth-only profile. Decide between the two on measured cost and accuracy;
     keep Bellhop as the oracle either way.
2. **Imaging.** An opt-in per-ping profile in the backprojection: travel time through a depth-only
   profile in place of range over one speed, in the one kernel, on host, CUDA and Metal. The delay
   precision rules of D-06 hold. The record schema is not changed without the owner (it is at 1.1.0):
   first try carrying the profile in the reconstruction options, as the sediment interface is.
3. **Scenes.** A small set, each with its isovelocity twin: an FLS transit under a thermocline with the
   target below it, one above it, one in a shadow zone; a SAS survey line across a gradient.
4. **Everything that works in isovelocity water keeps working** (the owner, 2026-12-03). In particular the
   opt-in 3-D mesh targets (`sim/mesh_targets.py`, D-301): planar-triangle Kirchhoff physical optics,
   shooting-and-bouncing rays, and `MeshBVH` shadows. Those trace straight rays today. Over the size of
   a target the bending is small (x²g/(2c) is 3 mm across 3 m at g = 1 s⁻¹: ours, the closed form
   above), so the plan is: the curved path sets each facet's arrival time, amplitude and incidence
   direction at the target; the bounces and shadow rays among the target's own facets stay straight in
   that local frame, through the same BVH.
   Likewise the point-scatterer scenes, reverberation, the moving
   platform, and the host, CUDA and Metal synthesis backends: each has an isovelocity-equals-today test.
5. **Full realism, not a first-order patch** (the owner, 2026-12-03: "max realism"; the surface and seabed
   models already in the tree are the important part and must all act along the curved paths).
   - **Boundaries see the true angles.** Every surface and seabed model takes its grazing angle, and its
     reflection or scattering strength, from the curved ray where it meets the boundary, not from the
     straight line: the rough-surface coherent loss and bubble laws, the fluid, elastic and layered
     bottom reflection, the perturbation, Kirchhoff, small-slope and composite bottom scattering, and
     penetration into the sediment for the buried scenes.
   - **Reverberation along curved paths.** Surface, bottom and volume reverberation are integrated over
     the patches the curved rays insonify, with their travel times and spreading; a shadow zone has no
     direct-path reverberation, and a duct concentrates it.
   - **Shadows and occlusion along curved paths**, including those cast far from the target (seabed
     relief, a quay, a hull): the visibility test walks the curved ray in segments through the scene's
     BVH and bed, so nothing is lit through a straight line the sound did not take.
   - **Multipath**: surface and bottom bounces, and their combinations to the order the image-source
     tier keeps today, each as a curved path with its own boundary interaction.
   - **Amplitude**: spreading from the ray tube (focusing and caustics near a turning depth handled as
     Bellhop's Gaussian beams do, and compared with it), absorption integrated along the path with the
     local temperature, salinity and depth.
   - **The moving platform and Doppler** use the launch and arrival directions of the curved path.
   - Each item has its isovelocity-equals-today test and, where Bellhop computes the same quantity, a
     comparison with it. Where the tree has no model today (range-dependent water, internal waves and
     horizontal refraction at these frequencies) the limit is stated, as under "Not in this package".
6. **Measurement.** For each scene: target position error and peak loss when the profile is ignored
   (today's chain) against corrected, worst first; the shadow-zone boundary against the ray code.

## Oracles and tests

- Closed forms: constant-gradient arcs (time, range, turning depth); a two-layer Snell path.
- Bellhop arrivals at the scenes' frequencies, run as a separate process (tests skip without it and fail
  under `GPUSONAR_REQUIRE_ORACLES=1`, as the others do).
- The independent backprojector extended with the same travel-time function, written separately from
  the kernel.
- Both simulator engines equal; host against CUDA; an isovelocity profile reproduces today's records
  and images bit for bit or to a stated tolerance.

## What needs the owner

- Whether to do it, and whether FLS or SAS first.
- The record schema, if the profile cannot be carried outside the record.
- Any default (a shipped scene gaining a profile, the chain correcting by default) is a separate
  decision with before and after numbers.
- A representative profile for the vehicle's waters. Until then profiles come from the public feeds
  already in the tree (D-299 to D-303) and are labelled climatology.

## Not in this package

Range-dependent water, internal waves and horizontal refraction for FLS and SAS; bubbles and wakes
(the wake curtain scene has its own model); real-data validation (`docs/tasks/REAL_DATA.md`).
