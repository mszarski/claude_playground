# Task: a sound-speed gradient in the water column for FLS and SAS

Written 2026-12-03 at the owner's request. Issue `sonar-xp9i`. Phase 1 (the Python reference, its oracles, the FLS and
SAS scenes and the measurement) was built 2026-12-04: section "Phase 1: what was built" below. Phase 2 (the C++
engine, CUDA and Metal synthesis, the imaging correction) is not built.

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

## Phase 1: what was built (2026-12-04)

### Not done, approximate, or worse (read first)

- **NumPy only.** The `refracted` tier runs in the NumPy engine; the C++ engine refuses it with
  `RefractedEngineUnavailable` (an `EngineUnavailable`, which the tests turn into a skip). A scenario with the tier must
  be run with `engine="numpy"` (or `GPUSONAR_SIM_ENGINE=numpy`); the default engine on a built module refuses.
  Pairing, synthesis and reverberation then run on NumPy too where they have a NumPy path (the analytic-pulse
  synthesis is C++ only, as for every tier).
- **The imaging correction is not built** (the backprojection kernel still uses one speed): phase 2.
- **Not carried over to curved paths** (refused or untouched, never silently straight): walls and `bottom_slope`
  (refused by the tier); the `sediment` tier's penetration into the bed for buried targets (a separate tier; a
  profile in the water above it is not combined with it); `eigenray3d` relief; water that changes with range
  (`profiles_by_range` keeps its warning: the tier uses the local profile); the 2-D scene pages' drawn ray polylines
  (the trace shows the eigenrays' delays and bounce counts; drawing the arcs is a follow-up); the ship-wake curtain's
  attenuation (`apply_wake_curtain`) and wake scatterers, which keep straight lines.
- **Caustics** are clipped (10 times spherical), not computed by beams; one caustic passage gets the +j phase, two are
  not detected; the phase is not yet compared with Bellhop's. No scene of this package sits at a caustic.
- **Absorption** along the arc uses the model at each layer's mid-depth but the site's one temperature: the environment
  has no temperature profile (an optional `propagation.temperature_profile` exists, used by no scene). In isovelocity
  water the depth term alone moves a 120 kHz record by 0.02 dB against the image-source tier (measured).
- **Cost.** About 1.8 s for 2000 field points per call on one CPU core (the routes study below); the point scenes take
  about 5 s a ping, the mesh scenes 35 to 45 s (10 s of which is the C++ synthesis of their facets). The C++ port is
  what makes it usable for long runs.
- **Profiles are illustrative** (ours): no measured site, no climatological profile from the tree's public feeds was
  used (they need network access to fetch; none was fetched).

### Item 1: Bellhop's `eigenray` tier or a program-free provider

Measured with `tools/fls_refraction_study.py routes` (docs/tasks/fls_refraction_measurement.json, "routes"; 120 kHz,
2000 random points in the 5 to 300 m window, sonar at 24 m in the scenes' thermocline):

- What stops an FLS scene from using the `eigenray` tier today: nothing refuses it, but (1) its first-order
  node-to-point delay correction at the default grid (range step max_range/200 = 1.65 m, depth step depth/50 = 1.2 m)
  errs on the direct path by a median of 0.086 and up to 1.39 wavelengths at 120 kHz (95th percentile 0.29);
  refining the grid to 0.5 m brings the worst case to 0.37 wavelength at 5.3 times the program's run time per source
  depth (9.0 s against 1.7 s), and 0.25 m does not improve it further (0.38, 34.8 s): Bellhop's own delays at its grid
  nodes differ from the closed form by a median of 0.035 and up to 0.48 wavelength (its interpolation along beams;
  direct amplitudes median 0.0 dB, 95th percentile 0.66 dB); (2) Bellhop runs once per source depth (the projector and
  the array's reference point are two; heave or a depth change between pings adds runs); (3) the FLS's 20-degree
  vertical beam and the steep paths to the bed near the sonar need its fan to reach 80 degrees (it does by default);
  (4) its arrivals are looked up per scatterer per call: fast (under 0.1 s for 2000 points).
- The fan-shooting ray code (python/gpusonar/raytrace.py, C++ twin libs/live/src/raytrace.cpp) costs 0.072 s a point
  pair: 144 s per call for 2000 points. Not usable as a provider; kept as an independent oracle (delays agree to
  1.5e-12 s, spreading to 0.034 dB).
- **Decision: a new program-free provider** (`sim/refraction.py`), closed form per layer, roots on a fixed launch
  angle fan: delays exact to rounding (1e-12 s against the image-source tier in isovelocity water, 1e-10 s against the
  constant-gradient closed form), no grid, no outside process, 1.8 s per call for 2000 points on one core: about one
  Bellhop run at the default grid, a fifth of one at the 0.5 m grid.
  Bellhop stays the oracle: arrivals at 120 and 330 kHz, the shadow boundary (tests/python/test_refraction.py).

### What was built

- `python/gpusonar/sim/refraction.py`: `RefractedProvider` (tier `refracted`, `make_provider`), and the pure functions
  phase 2 ports: `sin_at`, `make_ray`, `layer_terms`, `layer_x`, `leg_terms`, `channel`, `family_terms`,
  `_grid_brackets`, `_illinois`, `solve`, `ray_points`; the provider's `apparent_sensor` and `earliest_paths`.
  Formulas and their status: docs/PHYSICS_NOTES.md section 47.
- Boundaries: the image-source tier's surface coefficient and bottom models (constant, fluid, elastic, layered) at the
  curved ray's grazing angle at the boundary; the bounce order by that tier's rule. Time spreading
  (`sim/timespread.py`: coherent loss, bubble loss, tails) takes each bounce's curved grazing angle
  (`EigenraySet.surface_grazing`, `bottom_grazing`).
- Reverberation: the scattering-function method takes its paths from the provider, so patches are insonified by the
  curved paths, at their times, spreading and grazing angles, and patches no path reaches get nothing (tested on the
  monostatic geometry, surface and bed). The bistatic and relief geometries and volume sheets call the same provider
  but were not run with this tier in phase 1: untested.
- Scene models (`Scene.evaluate(..., apparent_sensor=)`): a rigid target (highlights, shapes, meshes) is given the
  projector and receiver as seen along the curved path at its centroid, so Kirchhoff PO, SBR and the mesh's own BVH
  shadows run straight in its frame with the curved incidence; a seabed scattering law gets them per scatterer.
- Shadows (`Scene.visible_along`): the earliest curved path to each scatterer is walked in 16 chords through every
  occluder (spheres, boxes, capsules, mesh BVHs); a scatterer no path reaches keeps today's straight-line test.
- The OBJ path (the owner's addition, 2026-12-03): `obj:` / `file:` in a scene resolve against the config roots
  (`meshes/<name>.obj`); a missing file raises FileNotFoundError naming where it looked. The loader reads `v` and `f`
  lines only: materials, normals and texture coordinates in a file are ignored, and a mesh has one reflection
  coefficient. Before this package no shipped scenario read an OBJ file.
- Scenes (each with an `_iso` twin differing only in the profile): `fls_120k_thermocline` (spheres below, above and in
  the shadow zone), `fls_120k_thermocline_mesh` (Manta mine and a box, PO + SBR + shadows on the bed),
  `fls_120k_thermocline_obj` (configs/meshes/finned_cylinder.obj), `sas_auv_thermocline`.
- Tests: tests/python/test_refraction.py (closed forms, Fermat, isovelocity, the fan code, Bellhop),
  tests/python/test_refraction_sim.py (the simulator's features, the scenes, the OBJ file path).

### Phase 2: the port list

Port one to one, holding the two engines equal by running both on the same inputs (the pattern of
`test_sim_cpp.py`):

1. The pure functions above into libs/sim (a `refraction.hpp/.cpp`), the provider into the C++ eigenray interface;
   remove the refusal in `RefractedProvider._check_engine`. Tests to hold them equal: every test of
   test_refraction.py run with `engine="cpp"` against `engine="numpy"` (delays to 1e-12 s, amplitudes to 1e-9), and
   test_refraction_sim.py's record tests on both engines (the REVERB_TOL of test_sim_cpp.py, 5e-6).
2. `ray_points`, `visible_along` and `apparent_sensor` (NumPy loops over occluders; the mesh BVH is already C++).
3. CUDA and Metal synthesis need nothing new: the provider hands the kernel apparent positions, as Bellhop's does.
4. The imaging correction: travel time through a depth-only profile in the one backprojection kernel (host, CUDA,
   Metal), carried in the reconstruction options as the sediment interface is (D-23), with D-06's delay precision;
   oracle: tests/python/reference_bp.py extended with `sim/refraction.py`'s `solve` written separately from the kernel.
   The measurement below says what it must recover.

### Measurement: what today's chain loses (item 7)

`tools/fls_refraction_study.py all`, results in docs/tasks/fls_refraction_measurement.json. **Simulated, at an
illustrative profile (ours), one ping, no noise**: these say how large the effects are on the shipped 120 kHz FLS and
the SAS geometry, not what any real water does. Each scene's objects as 0 dB points at their centres (the mesh scenes
keep their meshes, without seabed or reverberation), imaged by today's chain (recon.fan_image for FLS, recon.sas_image
for SAS: one sound speed, the record's, the speed at the sonar), against the isovelocity twin imaged the same way.
Errors are profile peak minus twin peak; range on a 2 cm grid, bearing on a 0.05 degree grid (the bearing errors are
quantised to it). The 120 kHz FLS is a horizontal line array: no elevation is measured, so none is reported.

FLS, worst first:

| Scene, target | Range error | Bearing error | Peak | -3 dB area | What happens |
| --- | --- | --- | --- | --- | --- |
| `fls_120k_thermocline`, shadow zone (24 m, 260 m) | no direct echo | | -93.8 dB at the twin's peak | | beyond the 183 m shadow edge nothing arrives directly; the strongest echo within 6 m is a bounce path 13.1 dB below the twin's direct echo and 2.44 m further out |
| `fls_120k_thermocline`, above the thermocline (8 m, 150 m) | +0.12 m | -0.10 deg | -4.35 dB | x1.96 | the path crosses the thermocline: weaker and smeared |
| `fls_120k_thermocline_obj`, finned cylinder (40 m, 120 m) | +0.56 m | +0.25 deg | +1.88 dB | x0.64 | the curved incidence turns the mesh's highlights |
| `fls_120k_thermocline`, below the thermocline (45 m, 200 m) | +0.30 m | 0.00 deg | +2.27 dB | x0.53 | |
| `fls_120k_thermocline_mesh`, drifting box (40 m, 110 m) | -0.24 m | +0.45 deg | -0.33 dB | x1.19 | |
| `fls_120k_thermocline_mesh`, Manta mine on the bed (150 m) | +0.24 m | 0.00 deg | +0.70 dB | x1.02 | |

Range errors of 0.1 to 0.6 m are 3 to 15 range cells of the 3.75 cm resolution of `fls_120k`; bearing errors stay
under the 0.83 degree beam. Peaks move by -4.4 to +2.3 dB and the -3 dB area by a factor 0.5 to 2; the causes were not
separated per target (the curved paths' spreading, the curved incidence on the meshes, and the surface and bed paths
interfering at other delays all change at once).

Shadow-zone boundary at the sonar's depth (24 m) and 2 m above it: the last range with a direct path is 183 m and
166 m in the refracted provider, in the fan-shooting code and in Bellhop at 120 kHz alike (1 m spacing).

SAS (`sas_auv_thermocline`, 90 pings, the point targets alone, 2 mm image grid):

| Target | Ground-range shift | Along-track shift | Focus loss | -3 dB area |
| --- | --- | --- | --- | --- |
| point 3 m above the bed (44 m ground range) | +0.18 m | 0.000 m | -3.07 dB | x1.27 |
| point 1 m above the bed (38 m ground range) | +0.18 m | 0.000 m | -1.67 dB | x1.23 |

The twin focuses both on the truth (within 2 mm). The thermocline pushes them 0.18 m out in ground range (the twin's
-3 dB peak is 3e-4 m^2, about 1.7 cm across: some ten peak widths) and costs 1.7 to 3.1 dB of focus. Not measured: a seabed's speckle and contrast, more than
one gradient, motion estimation on top.

What the imaging correction (phase 2) must recover: the range and ground-range shifts above (0.1 to 0.6 m FLS, 0.18 m
SAS) and the focus. It cannot restore the shadow-zone target's direct echo, which never arrives.
