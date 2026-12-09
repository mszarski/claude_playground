# Task: a sound-speed gradient in the water column for FLS and SAS

Written 2026-12-03 at the owner's request. Issue `sonar-xp9i`. Phase 1 (the Python reference, its oracles, the FLS and
SAS scenes and the measurement) was built 2026-12-04: section "Phase 1: what was built" below. Phase 2 (the C++
engine, CUDA synthesis, the imaging correction on host and CUDA, four of phase 1's limits) was built 2026-12-04:
section "Phase 2: what was built". The Metal kernel did not have the imaging correction (refused); since `sonar-cto5`
(2026-12-04) it has, and an FLS that measures elevation needs no assumed depth: section "Phase 3 (sonar-cto5)" at
the end.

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
   a `flank_*` sonar (`configs/scenarios/`, counted 2026-12-03).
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

## Phase 2: what was built (2026-12-04)

### Not done, approximate, or worse (read first)

- **The Metal kernel has no imaging correction.** `backproject_metal.metal` is a separate double-single port of the
  kernel and was not changed; the option is refused on the Metal backend (`backproject: ... not in the Metal kernel
  yet`), never ignored. Metal is never compiled or run here; its text checks (tests/python/test_metal_backend.py) pass.
  The Metal synthesis needed nothing new (as on CUDA it receives apparent positions) but has not been run on Apple
  hardware either.
- **The FLS correction needs a depth for each pixel.** A horizontal line array measures range and cone angle, not depth,
  and travel times through a profile depend on depth: `fan_image(..., image_depth=)` puts the fan on each bearing's
  cone at that depth. The measurement gives it the truth. A wrong depth gives a wrong correction; a bed-following or
  elevation-estimating depth is not built.
- **One path per leg.** The correction takes the earliest path without a surface or bottom contact. Bounce paths are
  not refocused (they were not before either), and where that path jumps (it ends on a boundary, or changes family)
  the pixels within a table cell get nothing from that leg: 0.8 % (FLS) and 0.7 % (SAS) of random points in the
  windows. In a shadow zone nothing is restored: `fls_120k_thermocline`'s shadow sphere has no direct echo to correct.
- **The target above the thermocline is put back but not refocused.** Its direct echo's peak is back on the twin's
  (0.00 m, 0.00 degree) but its -3 dB area stays 1.85 times the twin's (today 1.96) and its level 6.9 dB under it; a range
  cut through it matches the exact oracle and the twin's shape within 0.5 dB at every sample, so the difference is in
  bearing and in the record's own level (the direct path's spreading through the thermocline and the transmit beam at
  the curved launch angle). Not traced further.
- **Mesh targets are not put back.** The finned cylinder and the drifting box keep 0.40 m and -0.38 m (today 0.56 m and
  -0.24 m): the curved incidence lights other facets (the target's response changed, which no imaging correction
  undoes), and the image depth given is the mesh's origin, not its highlights'.
- **Caustics through more than one passage** are still not counted (a 0/1 index): against Bellhop in a deep channel
  (up to six turns, 0.5-6 km) 161 of 293 arrivals' phases agree, the rest by 90 or 180 degrees. The scenes of this
  package have one such arrival (thermocline: 70 of 71 agree).
- **SPARC confirms it with a wave solution, and finds one more fault** (sonar-1a0t, 2026-12-04; SPARC, the Acoustics
  Toolbox's time-marched FFP, a separate GPL-3 process, `tests/python/test_sparc_oracle.py`; frequencies scaled to 1 and
  1.5 kHz, which SPARC can afford here; profiles illustrative, ours). Worst first:
  - **Two caustic passages: the sign is wrong.** In a compact channel (1620 m/s at 0 and 60 m, 1500 m/s on the axis
    at 30 m; source and receiver 20 m) the 3-turn path at 600 m carries no phase in the tier and SPARC's arrival is
    178.9 deg from it (level +0.7 dB): the true phase is two quarter turns, the arrival's sign flipped. Held as
    `xfail(strict=True)`. One passage (the 2-turn pair at 500 m, +j): -6.3 deg, -0.33 dB, right.
  - **A near-grazing group in a gradient duct is 15.9 dB too loud** (1500 to 1530 m/s over 60 m, 10 m to 10 m, 500 m:
    two surface-reflected 1-turn paths launched at 0.93 deg and a 2-turn path at 0.09 deg, coincident within 0.05 ms;
    the window's peak 17.0 dB above SPARC's). Not traced; likely the ray-tube spreading near the grazing limit, which no
    caustic clip catches (no path there is flagged). Held as `xfail(strict=True)`.
  - Elsewhere the tier's single paths agree: duct phases within -21.5 to +13.4 deg and levels -2.0 to +0.9 dB (200-500
    m); the thermocline at its base (24 m to 24 m, 50-150 m) phases -2.1, -9.2, -16.3 deg and levels +0.6, +1.5,
    -3.2 dB (150 m is near the shadow boundary). No arrival there passes a caustic, so the thermocline's three +j arrivals
    of D-332 were not compared with SPARC (their geometry at 300 m puts them within 0.01 ms of a caustic-free path).
  - SPARC's traces carry energy the tier has no path for (the fit leaves 17-34 % of the window's energy in the duct, where the
    tier was asked for two bounces only, and 37-53 % in the channel); not separated further here.
- **Phase 1's caustic phase was wrong for turning paths** and is fixed (PHYSICS_NOTES 47.10): every path that turns in a
  constant gradient was given +j. This moves the `refracted` tier's records of such paths; the measured phase 1 numbers
  did not move (rerun: identical), no shipped default is on this tier.
- **Two phase 1 tests were changed** (said plainly): `test_cpp_engine_refuses_the_tier` and
  `test_default_engine_refuses_and_numpy_runs` checked the refusal phase 2 removes; they now check that both engines run
  the tier. `test_caustic_phase_and_clip` asserted +j on the duct's turning rays, which was the error above; it now
  asserts none there and +j on the thermocline's three caustic arrivals (where Bellhop agrees). Its tolerances are
  unchanged.
- **Cost.** The FLS table (300 m, 0-60 m, one sensor depth) takes 16 s to build on one core here (rows run on host
  threads) and 12 MB; one per distinct sensor depth (the FLS has two: the projector is 0.1 m below the array). A
  platform at more than 16 depths (heave, diving) gets nodes 0.02 m apart. The beam pre-tests are widened by the
  largest bend in the tables (0.18 rad for an FLS image 26-59 m deep), so culling keeps more. CUDA graphs are refused with
  the option (its tables are uploaded per call).
- **Not done of phase 1's limits:** two roots in one fan cell (b) is not built; walls and `bottom_slope`, the `sediment`
  tier's penetration, `profiles_by_range`, absorption with one site temperature, and the 2-D pages' drawn arcs stay as
  phase 1 stated them.

### What was built

1. **The C++ engine** (libs/sim `refraction.hpp/.cpp`): `solve` with its closed forms, its batch of Illinois roots and
   `ray_points`, one to one (`-ffp-contract=off`); bound as `sim_refracted_solve`, `sim_refracted_ray_points`. The
   provider's assembly of an eigenray set, `apparent_sensor` and `visible_along` stay shared Python (a few array
   operations on what the solver returns; the mesh BVH under `visible_along` was already C++). The refusal is gone.
   Equality (tests/python/test_refraction_cpp.py, five geometries, 600 points each, and the provider, the point and
   mesh scenes' records): the same rays in the same order with the same integer fields, delays within 3.3e-16 s,
   launch angles, amplitudes and arrival sines identical to the bit, absorption within 3.6e-15 dB, records within
   REVERB_TOL (5e-6 of the peak). test_refraction.py and test_refraction_sim.py run on both engines. Cost: 0.56 s
   against 1.46 s for 2000 points in the thermocline (one core).
2. **CUDA synthesis**: phase 1's claim that the kernels need nothing new holds. tests/python/test_refraction_device.py
   (runs in the GPU job, skips without a device), Hugging Face job 6b1254d8eac0109646ad5691 on an A10G, 2026-12-04,
   6 passed: records of `fls_120k_thermocline`, `fls_120k_thermocline_mesh` and `sas_auv_thermocline` synthesised on
   CUDA against the host within 2.3e-6, 2.2e-6 and 4.3e-7 of the peak (held under 1e-4); the imaging correction on
   CUDA against the host within 1.6e-7 (FLS fan) and 9.7e-8 (SAS with culling) of the peak; CUDA graphs refused with
   it. (The first job, 6b124fe6eac0109646ad4f6d, failed the two correction tests on a test's own KeyError, fixed;
   test_recon_profile.py, test_backproject.py and test_refraction_cpp.py passed on the device there.)
3. **The imaging correction** in the one kernel (`BpOptions::profile`, `BpProfileTable`; host and CUDA): each leg's
   travel time is hypot / c_ref in double plus a tabulated excess, the receive leg's direction the curved one, D-06's
   split unchanged (design and error bound: PHYSICS_NOTES Sec. 47.9). Oracle: tests/python/reference_bp.py with
   `profile` (the NumPy solver per element and pixel). Kernel delays against it: median 4.6e-10 s, worst 9.1e-9 s
   (0.39 degree at 120 kHz). Without the option every image is the pre-change module's bit for bit (nine images: fan
   sinc, linear with a beam limit, directivity, stop-and-hop; SAS default, linear without culling, directivity,
   spreading), and test_backproject.py, test_volume.py pass unchanged. An isovelocity profile reproduces today's image
   (test_recon_profile.py).
4. **Wired for use**: `recon.fan_image(..., sound_speed_profile=, image_depth=)`, `recon.sas_image(...,
   sound_speed_profile=)`, the chain steps' keys of the same names (docs/CONFIGURATION.md), `recon.profile`
   (`profile_table`, `table_for`), `core.backproject(..., refraction=<table dict>)`.
5. **Phase 1's limits**: (a) the caustic phase against Bellhop, and the rule fixed (above; PHYSICS_NOTES 47.10);
   (c) bistatic, relief and volume-sheet reverberation run with the tier (isovelocity equals the image-source tier's
   to 1e-6, the thermocline runs and differs; tests/python/test_refraction_limits.py); (d) the ship-wake curtain's loss
   along the curved paths (`apply_wake_curtain(tx_paths=, rx_paths=)`, used by the simulator with the tier: isovelocity
   equals the straight line to 5.6e-4 dB, a bending surface layer moves the loss behind the wake from 64.2 to 45.3 dB).
   (b) not built.

### Measurement: ignored against corrected (worst first)

`tools/fls_refraction_study.py measure` (docs/tasks/fls_refraction_measurement.json; the phase 1 set-up, one ping for FLS,
90 for SAS, no noise; simulated at the illustrative profile, ours). Errors against the isovelocity twin's peak.

| Scene, target | Ignored: range, bearing, peak, -3 dB area | Corrected: range, bearing, peak, -3 dB area |
| --- | --- | --- |
| `fls_120k_thermocline`, shadow zone | no direct echo | no direct echo (nothing to correct) |
| `fls_120k_thermocline`, above (8 m, 150 m) | +0.12 m, -0.10 deg, -4.35 dB, x1.96 | 0.00 m, 0.00 deg, -6.92 dB, x1.85 (the strongest echo in the window is another path, +1.20 m, -4.01 dB) |
| `fls_120k_thermocline_obj`, finned cylinder | +0.56 m, +0.25 deg, +1.88 dB, x0.64 | +0.40 m, +0.30 deg, +1.95 dB, x0.65 |
| `fls_120k_thermocline_mesh`, drifting box | -0.24 m, +0.45 deg, -0.33 dB, x1.19 | -0.38 m, +0.45 deg, +0.10 dB, x1.02 |
| `fls_120k_thermocline`, below (45 m, 200 m) | +0.30 m, 0.00 deg, +2.27 dB, x0.53 | +0.02 m, 0.00 deg, +1.69 dB, x1.00 |
| `fls_120k_thermocline_mesh`, Manta mine | +0.24 m, 0.00 deg, +0.70 dB, x1.02 | 0.00 m, 0.00 deg, +0.71 dB, x1.02 |
| `sas_auv_thermocline`, point 3 m above the bed | +0.18 m ground range, -3.07 dB, x1.27 | 0.000 m, -1.23 dB, x1.00 |
| `sas_auv_thermocline`, point 1 m above the bed | +0.18 m ground range, -1.67 dB, x1.23 | 0.000 m, +0.08 dB, x1.00 |

The point targets below the thermocline and the SAS points are back on the twin within one grid step (2 cm, 2 mm) with
the twin's -3 dB area. Their remaining level differences are the records' own (the direct paths' spreading through the
thermocline against the twin's, and the beam at the curved launch angle), not focus: tests/python/test_recon_profile.py
holds the SAS level to the two-way spreading difference within 0.3 dB. The twin's own FLS peaks sit 0.12-0.16 m short
of the straight-line truth (the same in today's chain); corrected peaks are compared with the twin's.

## Phase 3 (sonar-cto5, 2026-12-04): the correction on Metal, and an FLS that measures elevation

The owner, 2026-12-04: "Metal has no imaging correction - why not? cant we fix that" and "why isnt the fls scene a
mills cross?".

### Not done, approximate, or worse (read first)

- **Metal: written and host-checked, never compiled or run on Apple hardware.** The correction is in
  `backproject_metal.{metal,mm}` in double-single arithmetic; what is checked is that arithmetic compiled for x86
  against the double kernel, and the shader as text (`docs/METAL.md`, "The Sound-Speed Profile Correction", with the
  error bound, an address-space risk the text checks cannot see, and the commands to run first on a Mac).
- **The separable (Mills-cross-style) method of `image_fls3d` refuses the correction**: it steers each elevation slice
  with one plane wave at the slice's geometric elevation, but through a profile each voxel's echo arrives at its own
  curved angle (`docs/FLS_3D_DESIGN.md` Sec. 6). Only `method="backproject"` (the full volumetric backprojection)
  carries it.
- **Elevation is coarse on this array.** `fls_330k_3d`'s vertical aperture is 3.5 cm (an 8 degree beam with the default
  shading): the peak is 0.2 dB down one degree off, so elevations are read from the maximum over range and bearing of
  each elevation slice with a parabola, on a 2.5 mm range grid (a 1 cm grid moved the elevation peak by 0.4 degree
  through a profile, where the matched range changes with elevation: measured, `tests/python/test_fls3d_profile.py`).
  The corrected peaks are within 0.11 degree (0.21 m in depth) of the twin's, not on it.
- **One ping, no noise, points at the targets' centres, an illustrative profile (ours)**; the scene has no
  reverberation (1024 channels; as `fls_330k_3d_avoidance`).
- **The -3 dB volume counts every voxel of the window at or above half the peak, connected or not.** Through a profile
  the matched range moves with elevation by more than one range step per elevation step, so a connected-component count
  cut the corrected in-thermocline peak into one slice (0.04 of the twin's volume; measured, then the count changed).
  The corrected in-thermocline target keeps x1.26 of the twin's volume, and its image falls 20 dB within a degree above
  the peak, where the earliest boundary-free path ends (no table entry, no contribution: D-332's jump rule); not traced
  further.
- **New scenes move the scenario count from 120 to 122**; `docs/STATUS.md`'s first lines still say 120 (not this
  package's to edit), so `test_state_documents.py::test_status_and_the_generated_pages_state_the_tree_counts` fails
  until they are updated.

### The correction on Metal, and CUDA graphs

- Metal: `ds_reference_delay_profile_core` and its helpers in `ds_float.hpp`; measured against the double kernel on
  this package's FLS tables: sample position within 3.0e-8 samples and phase within 2.4e-7 cycles, the same pixels
  dropped; against the exact per-element solve worst 5.7e-9 s (the double kernel's D-332 bound is 9.1e-9 s).
- CUDA graphs now take the option (the tables are copied into the session's work slab before every replay; the capture
  key carries their device blocks and a hash of their scalars and knots). Held on an A10G (Sec. "Tests" below).

### An FLS that measures elevation: `fls_330k_3d_thermocline`

`fls3d.image_fls3d(..., sound_speed_profile=)` (opt-in; without it the volume is today's bit for bit) takes each
leg's travel time through the profile and the curved arrival direction at the 16 x 64 array. Every voxel has its own
depth, so **the FLS's "depth per pixel" limit (D-332) does not arise on an array that measures elevation**: the
correction needs no `image_depth`. The scene: `fls_120k_thermocline`'s profile, the sonar at 24 m, three spheres as
0 dB points (one ping, no noise), imaged on a window 2 m in range (2.5 mm steps), 2 degrees in bearing (0.1) and 12
degrees in elevation (0.2) around each; errors against the isovelocity twin's peak, worst first
(`tools/fls_refraction_study.py fls3d`, `docs/tasks/fls_refraction_measurement.json` key `fls3d`; ours, simulated).

| Target (depth, ahead; elevation) | Ignored: range, elevation, **depth**, ground range, peak, -3 dB volume | Corrected: range, elevation, **depth**, ground range, peak, -3 dB volume |
| --- | --- | --- |
| in the thermocline (21 m, 110 m; -1.6 deg) | -0.35 m, -4.67 deg, **-8.90 m**, -0.95 m, -0.99 dB, x0.84 | -0.03 m, +0.11 deg, **+0.21 m**, -0.03 m, -1.03 dB, x1.26 |
| above it (8 m, 80 m; -11.2 deg) | -0.57 m, -1.90 deg, **-2.54 m**, -1.13 m, -2.35 dB, x0.98 | +0.00 m, -0.11 deg, **-0.16 m**, -0.03 m, -2.35 dB, x1.16 |
| below it (45 m, 100 m; +11.8 deg) | +0.15 m, -0.31 deg, **-0.52 m**, +0.26 m, +0.50 dB, x1.01 | -0.00 m, +0.10 deg, **+0.18 m**, -0.04 m, +0.49 dB, x0.97 |

What it establishes (ours, on this illustrative profile): **ignoring the profile, the apparent depth of a target is
wrong by metres**: 8.9 m for the target in the thermocline (the echo leaves and arrives along paths that bend 4.7
degrees in the gradient around the sonar), 2.5 m above it, 0.5 m below it; the range errors are decimetres, as on the
line array. **Corrected, every target is back within 3 cm in range and 0.21 m in depth of the twin's peak**, which is
within the elevation precision this 3.5 cm vertical aperture gives (above). The peak levels are the records' own
(the curved paths' spreading against the twin's), unchanged by the correction, as on `fls_120k`. The twin's own peaks
sit 0.01 to 0.15 m in depth and 0.14 to 0.18 m in range from the straight-line truth (the same with and without the
option).

### A true Mills cross

Not built; at the owner's direction a proposal: `docs/FLS_3D_DESIGN.md` Sec. 7 (what the tree has and lacks, line
lengths per sonar, wide/narrow/coded modes, a proposed `fls_120k` cross configuration as text). Its narrow mode would
give a line-array FLS a coarse measured elevation, and with it the depth per pixel this correction needs.

### Tests

- `tests/cpp/test_metal.cpp` `MetalDsFloat.ProfileCorrectionParityWithDoubleKernel`; `tests/python/test_recon_profile.py`
  `test_metal_arithmetic_delays_against_the_double_kernel`, `test_metal_arithmetic_refuses_an_unknown_name`,
  `test_profile_correction_metal_equals_host` (Apple hardware only; skips here, never run); `test_refusals` changed
  (it expected the Metal refusal); `tests/python/test_metal_backend.py` `test_metal_backproject_profile_correction_text`.
- `tests/python/test_fls3d_profile.py`: the volume without the option bit for bit; the separable method's refusal;
  the kernel's delays on the planar array against the exact per-element solve; the isovelocity limit; the corrected
  3-D peaks of the targets below and above against the twin.
- On an A10G (`tests/python/test_refraction_device.py`): the 3-D volume with the profile on CUDA against the host,
  3.4e-7 of the peak (without it 3.8e-7); the correction under a CUDA graph against the host, 1.6e-7 to 3.4e-7, with
  a replay that reads new table contents and a recapture for a new profile. Hugging Face jobs 6b127aab9a452457e1872586
  (test_recon_profile.py, test_backproject.py, ctest Metal and Backproject, test_refraction_device.py: all passed but
  two tests of this package that were wrong, fixed: the graph test assumed a capture on the first call, the runner warms
  up first; the 3-D test read the elevation on a 1 cm range grid) and 6b1289099a452457e18755a6 (test_refraction_device.py
  and test_fls3d_profile.py, 13 passed), A10G, 2026-12-04.

## SIM-3 (sonar-zbnm, 2026-12-08): the target above the thermocline is focused; the mesh aspect per path

### Not done, approximate, or worse (read first)

- **The per-element horizontal range lookup in `BpProfileTable` was not built**, and no kernel (host, CUDA, Metal)
  changed. The defocus it was to cure is the measurement grid's, not the image's (below); the kernel's delays to
  points about the target above the thermocline are within 5.0e-9 s of the exact solve per element (median 1.4e-9 s;
  0.22 degree of phase at 120 kHz), so there is no residual phase across the 0.76 m aperture to remove.
- **The target above the thermocline stays 6.4 dB under its isovelocity twin.** That is the record's level, not focus:
  the kernel's image equals the exact backprojection (reference_bp, the profile solved per element and pixel) at the
  peak within 0.00004 dB. Each leg of its direct path is 1.7 dB under spherical spreading through the thermocline and
  leaves the array 11.5 degrees up where the straight line is 6.1 (the vertical beam). The playbook's "peak within
  0.5 dB of the twin" cannot hold for this record and is not held.
- **The refracted tier's per-path mesh aspect and curved shadows are in `sim/perpath.py` but the simulator does not
  call them yet**: `simulator.py` (another package's file in this wave) keeps its gate `curved is None`; wiring an
  opt-in key there is a follow-up. So no shipped `refracted` scene moved, and none was measured end to end.
  Since wave 9 (2026-12-08) it is wired as the opt-in key `synthesis.per_path_refracted` (default false, records
  bit-identical; docs/CONFIGURATION.md). Measured, one ping of each shipped `refracted` scene, key off -> on (total
  record energy, C++ engine): the two mesh scenes `fls_120k_thermocline_mesh` -0.184 dB and its `_iso` twin -0.138 dB
  (the difference record 14.8 and 15.9 dB under the record); the OBJ scenes, the point/occluder scenes and the 3-D
  scenes within 0.004 dB (the difference 33 to 54 dB under); the two SAS scenes (no rigid target, no occluder)
  bit-identical. No default moved; switching it on by default is the owner's call.
- **Since `sonar-rwcl` (2026-12-08, the owner's decision of that day) `synthesis.per_path_refracted` is the refracted
  tier's default** (code default and `run_scenario`); `per_path_refracted: false` gives the earliest-path records of
  before, bit for bit (checked on `fls_120k_thermocline_mesh`, `_iso` and `fls_120k_thermocline_obj`: same SHA-256 as
  the old default). Measured, each scene's full ping count, C++ engine, total record energy before -> after, worst
  first (ours): `fls_120k_thermocline_mesh` -4.0711 -> -4.2638 dB (-0.193 dB, 2 pings), `fls_120k_thermocline_mesh_iso`
  -4.3060 -> -4.4534 dB (-0.147 dB), `fls_330k_3d_thermocline` +0.0029 dB, `fls_330k_3d_thermocline_iso` +0.0007 dB,
  `fls_120k_thermocline`, `_iso`, `_line`, `_obj`, `_obj_iso`, `fls_120k_cross_narrow_thermocline` and `_iso` within
  0.0002 dB; `sas_auv_thermocline` and `_iso` (90 pings, no rigid target, no occluder) bit-identical. D-382's one-ping
  figures (-0.184, -0.138 dB) were for the first ping only. In the same package the per-path treatment was made to
  work with `synthesis.exact_ray_doppler` and target pose ticks (before, both switched it off; on this tier
  `exact_ray_doppler` raised a `TypeError` in `_target_sound_speed` whatever the per-path keys, now fixed), and the
  cross-ping ghosts take it too under the ping's own keys (`tests/python/test_per_path_targets.py`).

### What was found and built

1. **The x1.85 was the grid's.** `fls_120k` resolves 3.75 cm; on the 2 cm x 0.05 degree grid of the phase 2
   measurement the -3 dB region is one range pixel deep or two depending on where the peak falls between samples (the
   twin's second-highest range sample -3.2 dB, the corrected image's -0.8 dB). On a 2 mm x 0.01 degree grid: the
   corrected -3 dB area is 1.016 times the twin's, the peak 6 mm and 0.00 degree from the twin's
   (tests/python/test_recon_profile.py `test_fls_above_the_thermocline_is_focused_on_a_fine_grid`; the target below:
   0.998). The phase 2 table above stands for what it measured on its grid.
2. **`perpath` takes the refracted tier, opt-in** (`applies(..., refracted=True)`): each leg's virtual sensor back
   along that ray's own Snell-refracted arrival vector at its travel-time distance, and shadows along each ray's own
   curved polyline (`refracted_ray_paths`, every bounce family, not only the earliest). A 0.6 m PO plate at 100 m
   turned to face a leg's arrival: the pair's glint equals the rotated free-field glint within 0.0001 dB (direct leg,
   0.57 degree off the straight line; surface leg 26.6 degrees off), where the straight-line aspect gives -19.9 and
   -53.5 dB (tests/python/test_refraction_rays.py).

## A sloping bed and real bathymetry (sonar-mrjd, 2026-12-09)

The owner, 2026-12-08: "add a sloping bed (or real bathymetry) to the refracted tier". Before, the tier's paths
reflected from a level bed at the water depth (phase 1 refused `bottom_slope`), so the `_realenv` twins' relief reached
the reverberation only.

### Not done, approximate, or worse (read first)

- **N x 2-D, the out-of-plane turn ignored.** Each field point is reached in the vertical plane of its bearing from the
  source, over that bearing's section of the bed (as the `eigenray` tier carries `propagation.bathymetry`, D-308/D-355).
  A reflection from a bed that slopes across the bearing turns a real ray out of that plane by
  atan(tan g sin 2 alpha) (`sim/bathymetry.py` `out_of_plane_turn`); here it stays in the plane. The spreading across the
  plane is the cylindrical one about the source (R), as for the flat bed and Bellhop's 2-D point source: over a plane
  slope along the dip the amplitude differs from the 3-D image construction's 1 / D' by sqrt(D' cos(a_s) / R) (measured:
  5 % at 30 m over a 5 % slope, 0.15 % at 400 m).
- **Paths are found from the flat tier's roots.** Every root of the flat solver (the same profile, the bed level at the
  deepest depth of the call) seeds one path; a path of one family that only the relief creates (the face of a ridge
  AND the bed beyond it for the same contact counts) is found only where a seed lies near it. A path that touches no
  bed and that the relief leaves alone is the flat solver's row, verbatim.
- **Multiple hits inside one "contact" are separate contacts**: rough relief that a ray grazes twice in quick succession
  uses up two of the bounce order; the order kept is the image-source tier's, unchanged.
- A ray turned back towards the source by a steep face (cos(theta') <= 0) is dropped; diffraction into the shadow of
  relief, horizontal refraction and a profile that changes with range are not carried.
- **Shadowing by relief IS carried on the paths**: a path whose leg meets the relief before its point does not exist
  (a crest hides the point behind it from the direct path; `test_a_crest_blocks_the_direct_path_to_a_point_behind_it`).
- A bed other than a plane is sampled along each bearing every `bathymetry_step` m (default 2.0) from the source and
  its collinear runs merged within `bathymetry_tolerance` m (default 1e-3): a smooth bed (the Gaussian ridge) is a chord
  polyline, within step^2 |h''| / 8 of it (1.4 cm for the 4 m, sigma 12 m ridge). A field point below its section's bed
  is moved onto it (1 um above).
- **Cost**: see "Cost" below. The bed-bounce paths are closed again on the bed (about 20 traces each); the paths
  without a bed contact cost one trace each. The reverberation over relief (`geometry: bistatic`) asks only for the
  latter (its default leaves bottom-bounce paths out, `sim/reverb_relief.py`).
- Ray points (curved shadows, per-path aspect) over a bed are shared NumPy on both engines (the rays are each engine's).

### Design

What changes when the bed is not level: at a bottom contact with local slope beta (dD/dx along the section) the
reflected ray's grazing angle against the horizontal changes by 2 beta (theta' = 2 beta - theta), so the ray parameter
is no longer one constant along a path and the flat tier's "family" bookkeeping (whole channel legs added m times) no
longer holds. A path is still a family (first direction, number of contacts with surface, bed or a turning depth), but
each leg is traced in turn from the previous contact with its own p and its own channel (`refraction_bed.trace`).

Choice: (a) and (b) are one code path. Within a layer a ray is the tier's exact circle arc, written explicitly in the
horizontal distance (PHYSICS_NOTES 47.11); the bed is a polyline per bearing (a plane: one exact segment; anything else:
sampled and merged). The crossing of an arc with a segment is bracketed exactly (the gap G between bed and ray has one
extremum per segment) and closed by the Illinois method to 1e-12 m; no crossing can fall between samples. The launch
angle of each path is found by shooting: a Newton-sized bracket around the flat tier's root, widened by doubling, then
the Illinois method on x(a) - R as the flat tier closes its roots. Amplitude, caustic count and phase, absorption and
the wave-caustic regularisation are the flat tier's rules on the bed's family; each bed contact takes the bottom's
reflection coefficient at its own local grazing angle (theta - beta).

Keys: the scenario's one bed, `bathymetry` (any `sim/bathymetry.py` description: `plane`, `ridge`, `seamount`, a grid or
a polar table), reaches `propagation.bathymetry` on this tier; `propagation.bathymetry_step`,
`propagation.bathymetry_tolerance`. A level bed at the water depth is the flat tier itself (the code of before, to the
bit). No refracted scene shipped before wave 10 has `bathymetry`, so none moves.

### Validation (`tests/python/test_refraction_bed.py`)

| check | expected value, source | tolerance | measured |
|---|---|---|---|
| level bed at the water depth | the flat tier (same code) | bit-identical | bit-identical |
| slope 1e-300 through the bed solver | the flat tier | delay 1e-11 s, amplitude 1e-9 rel. | 1.0e-12 s, 1.4e-11 |
| isovelocity over a plane slope (+4 %, -5 %), b / sb / bs | wedge images (mirror in the sloping plane), computed in the test | delay 1e-12 s, sine 1e-12, amplitude 1e-8 rel. | 1.8e-15 s, 1.4e-15, 6.6e-11 |
| thermocline over a 3 % slope | `own_rays` (the eigenray tier's tracer), same section | delay 1e-7 s; no-bed paths 1 dB | 3.7e-8 s; 0.46 dB |
| the same | Bellhop, black box (oracle gate) | delay 3e-6 s; no-bed paths 2 dB | 1.5e-6 s; 1.37 dB (direct at 300 m), others 0.04 dB |
| reciprocity over a plane slope (thermocline, 2 %) | source and point exchanged; amplitude ratio^2 = p_fwd / p_back (N x 2-D is reciprocal in the plane only: the cylindrical spreading across is about the source) | delay 1e-11 s, ratio 1e-6 | 2e-13 s, 1e-10 |
| slope 1e-6 and 1e-8 | flat tier; the change linear in the slope | 2e-7 s at 1e-6; 1.02 % of it at 1e-8 | 1.1e-7 s |
| point moved 2e-6 m through a bed vertex | itself (a straight move changes a delay by at most 1.34e-9 s) | delay 1.4e-9 s, amplitude 1e-5 rel. | 1.32e-9 s, 1.3e-7 |
| NumPy against C++ trace (20000 rays, plane and ridge) | each other | x 1e-9 m, t 1e-13 s, sine 1e-8 | 5.4e-11 m, 3.6e-14 s, 1.6e-9 |

### Before -> after on the twins, and cost (one ping, C++ engine, one core of the shared machine, 2026-12-09)

"Before" is the same scene with the tier's bed made level (the provider's `bathymetry` dropped; the bistatic
reverberation still lies on the relief, as the twins had it). Record change: total power, and the rms of the
difference over the rms of before.

| scene | s/ping before -> after | power | rms of the difference |
|---|---|---|---|
| `sas_auv_multipath_realenv` (1 degree cross-track plane) | 7.2 -> 11.0 | +0.018 dB | 78.7 % (every seabed scatterer's bed-bounce path moves) |
| `fls_120k_thermocline_terrace` (new) | 151.3 -> 176.8 | +0.017 dB | 7.6 % (the spheres alone: above 10 %, the test) |
| `fls_120k_transit_realenv` (4 m ridge) | 222.4 -> 259.4 | +0.005 dB | 2.1 % |
| `fls_170k_traffic_realenv` (1 % plane) | 316.1 -> 307.3 (load) | +0.002 dB | 1.05 % |
| `sas_auv_mesh_multipath_realenv` | no relief: unchanged | | |

Without bathymetry the code path is the flat tier's (`fls_120k_thermocline`: 3.6 s a ping here, 4.1 s on the base
build under heavier load; its tests pass unchanged). The FLS twins' ping time is the bistatic reverberation over relief
(262 000 cells a call), as before; the bed adds one trace per cell path (+17 % on the transit twin), and the bed-bounce
paths to the targets and seabed scatterers about 20 traces each (+53 % on the SAS twin).
