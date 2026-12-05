# Task: our own eigenray tracer beside Bellhop (`sonar-1b94`)

The owner, 2026-12-04: "An own curved-ray tracer that matches Bellhop, so the long-range simulation does not depend on
a GPL program"; then "Keep bellhop support though, for credibility"; "also we need even sea surface support for
weather"; "yes do Nx2D then decide on full 3d". Opt-in throughout: no scenario's `fidelity` or `propagation` changed,
no default result moved, the record schema is unchanged (1.1.0), no dependency was added. The decision entry is
proposed in the package's report (D-350); the per-scene table is `docs/own_rays_vs_bellhop.json` and its summary is in
`docs/RESULTS.md`, "The own eigenray tracer against Bellhop". The physics is `docs/PHYSICS_NOTES.md` Sec. 51.

## 0. Answer first

See section 4 (the comparison, worst first), section 5 (the recommendation per scene) and section 6 (N x 2-D and
3-D). What is built:

- `propagation.paths: own` on the `eigenray` tier (`python/gpusonar/sim/own_rays.py`, `libs/sim/src/own_rays.cpp`,
  the C++ engine held equal to NumPy by `tests/python/test_own_rays.py`). The default stays `paths: bellhop`: the
  Bellhop program, unchanged, with every Bellhop oracle test.
- Only the program that makes the arrivals on the tier's range-depth grid is swapped. Everything after it is the
  Bellhop provider's own code, inherited: the grid lookup and its first-order delay correction, `max_arrivals` or the
  20 dB floor and cap (D-105), the wind-speed surface loss, time spreading, the per-bearing sections of D-308 (N x 2-D),
  reverberation over relief (`along_profile`).
- Clean room: no Bellhop, Bellhop3D or bellhopcxx source was read. Bellhop is run as a program; its `.env` / `.arr`
  formats are what the tier already wrote and read.

## 1. The two faults SPARC found in the `refracted` tier (D-343)

| Fault | Cause | State |
| --- | --- | --- |
| The 3-turn path at 600 m in the compact channel had the wrong sign (178.9 deg from SPARC) | the tier took the number of caustic passages from the sign of the ray tube at the END of the path only (0 or 1), so two passages read as none | **fixed**: `refraction.caustic_passages` counts the tube's sign changes along the path (Sec. 51.4); the arrival gets (+j)^n. The strict xfail is removed and the test asserts n = 2 and the phase within 30 deg of SPARC (see the package report for the run) |
| A near-grazing group at 500 m in the gradient duct 15.9 dB too loud | a cusp: three rays coalesce within 0.5 us at 5 to 7 times spherical amplitude. The closed form, the own tracer and Bellhop (geometric beams) give the same three rays within 1.3 dB: geometric ray theory fails there, not the tier's arithmetic | **not fixed**; the strict xfail stays with the cause in its reason. A fix needs a uniform caustic correction or Gaussian beams (section 7) |

## 2. Gap list: what the 34 `eigenray` scenes use, and the own tracer

Counted from the scenes as `sim/simulator.py` resolves them (`tools/own_rays_vs_bellhop.py` `build`), 2026-12-04.

| Feature | Scenes using it | Own tracer |
| --- | --- | --- |
| One depth profile, level bed, fluid half-space | 25 (`popoto_12km` family 7, `flank_patrol` family 4, `flank_target_*` 3, `flank_level_nx2d`, `flank_canyon_nx2d`, `popoto_env_*` 4, `popoto_far_mover*` 2, `popoto_trial_*` 3) | built |
| Range-dependent rings (D-110: Bellhop's 'Q' field, bilinear) | 3 (`ssp_front_*` 2, `ssp_thermocline_static_trial_3row`) | built |
| Piecewise-linear bathymetry, held flat beyond its points (the fjord beds; ridge; seamount) | 5 (`fjord_*` 3, `flank_ridge_nx2d`, `flank_seamount_3d_opening_nx2d`) | built |
| Per-bearing sections of an ocean front and internal waves (D-308) | 1 (`popoto_12km_ocean_front`) | inherited (the Bellhop provider's `sector_provider_for`, which copies the provider: each section runs the own tracer) |
| Receiver grid, per-element arrivals | all | the tier's grid and lookup, inherited |
| Arrival count limits (`max_arrivals`, floor and cap) | all | inherited |
| Long ranges, many bounces (to 14 km) | 15 beyond 5 km | built; time in section 5 |
| Layered sediment (`layers`, `brc`) | 0 | built (the suite's `layered_reflection`, tabulated) |
| Elastic half-space | 0 | built (`rayleigh_reflection` with shear) |
| Altimetry | 0 | built |
| `wind_speed` > 0 | 0 shipped (all 0 or absent) | inherited: the same key, the same code (tested) |
| `ssp_interpolation` N, P or S | 0 | **refused** (OwnRaysError) |
| `geoacoustics_by_range` | 0 | **refused** |
| A surface other than pressure release | 0 (and Bellhop's `.env` is written vacuum whatever `surface` says) | **refused** |
| Beam type | Bellhop: its default for run type 'A' (geometric beams, by the public manual) | ray pairs with dynamic ray tracing; Gaussian beams not built |
| Amplitude at caustics | Bellhop: finite beams | capped at 10 x spherical spreading (`own_caustic_clip`), as `refracted` |
| Shadow zones | Bellhop's beams leak a little energy in | none (ray theory) |

## 3. The sea surface (weather): every option, per tier

| Option | `eigenray`, Bellhop | `eigenray`, own | `image_source` |
| --- | --- | --- | --- |
| `wind_speed` (or `sea_state`, resolved to it): coherent loss per surface bounce, `acoustics.surface_coherent_reflection`, grazing angle from the launch angle by Snell's law | honoured | honoured (the same code; `test_wind_speed_acts_on_surface_bounces_as_on_the_bellhop_tier`) | not a key of this tier: the surface is `surface_coefficient`; roughness through `time_spread` |
| `time_spread` (surface and bottom spreading, `sim/timespread.py`) | honoured (reads the provider's `env` and `wind_speed`) | honoured (the same attributes) | honoured |
| `altimetry` (a surface shape, `OceanEnvironment`, written as Bellhop's `.ati`) | honoured | honoured (traced: straight segments, held flat beyond) | refused by construction (no such key) |
| Bubble-layer surface scattering (`reverberation` item `bubble_layer_surface`) | a reverberation model, independent of the tier | the same | the same |
| `surface` other than vacuum | silently written as vacuum (Bellhop provider, `write_env`: found here, not changed) | **refused** | `surface_coefficient` (any complex number) |
| `surface_z` | 0 only | 0 only | any |

## 4. Parity with converged Bellhop: the gate and the cause of every gap

The owner, 2026-12-05: "why doesnt our tracer match bellhop always (to some tolerance)? It should. I think that should
be the gate, not just switching some scenarios, we are trying to make a general backend." The gate, its reference and
the per-scene numbers are in `docs/RESULTS.md`, "The own eigenray tracer against converged Bellhop: the parity gate",
and `docs/own_rays_vs_bellhop.json`; the test is `tests/python/test_own_rays_vs_bellhop.py::test_gate_against_converged_bellhop`
(every eigenray scene; a scene outside the gate is a strict xfail naming its cause).

**The reference.** Bellhop is run at its shipped beam count and at 4 and 10 times it (the ocean front: 10, 40, 100
times). It is converged at a count when four times as many beams move its target level by at most 0.2 dB and its grid
by at most 0.1 dB at the median and 0.5 dB at the 90th percentile (ours). The gate compares with the largest count.

**The arrival comparison, proposed.** Arrival by arrival within 1 dB failed on scenes whose fields agree (grid p90
0.02 dB): the two programs join beams into "arrivals" differently. The gate compares clusters instead: all arrivals of
one bounce history within a tenth of a period of a Bellhop arrival, summed coherently, on each side. The arrival by
arrival share is kept in the table (`single_arrival_share`).

| Scene | Outside the gate by | Cause, with the evidence | Who is right |
| --- | --- | --- | --- |
| `popoto_env_deep_silt_1000m` | clusters 75.1 % | Bellhop's delays 4 to 23 us off the exact closed form of the depth-only profile (`refraction.solve`): median 10.5, p90 18.1 us; ours median 0.03, p90 0.19 us. The tolerance at 5 kHz is 20 us | **ours** (closed form) |
| `popoto_env_summer_mud_60m` | clusters 84.8 % | against the closed form: ours level median 0.08 / p90 2.53 dB, delay p90 2.2 us; Bellhop 0.67 / 8.48 dB, 11.0 us | **ours nearer** (closed form) |
| `popoto_12km_ocean_front` | clusters 73.9 % (target -0.02 dB, grid p90 0.09 dB against 20100 beams) | shipped 201 beams 3.70 dB from converged Bellhop; the cluster misses suspected to be Bellhop's delays in 400 m of water as in deep silt; not arbitrated | not arbitrated |
| `fjord_static_trial_2row` | grid p90 1.36 dB, clusters 64.4 % | multi-bounce paths at the bed's 31 vertices; Bellhop's treatment of a vertex is unknown (its source is not read) | neither (PyRAM over the ridge: both about 1.7 dB too loud) |
| `flank_ridge_nx2d` | target -0.61 dB, clusters 75.9 % | the same; in range windows ours and Bellhop within 0.2 dB of each other, 1.5 to 1.9 dB louder than PyRAM | neither |
| `flank_seamount_3d_opening_nx2d` | clusters 87.2 % | the same (multi-bounce over relief) | not arbitrated |
| `popoto_env_winter_sand_200m` | target -0.74 dB (grid p90 0.02 dB) | the target is 2 m deep: receivers within a beam's width of the surface; the arrival listing at the target (sonar-1b94 report) shows the near-surface bounce histories as the difference | Bellhop assumed |
| `ssp_thermocline_static_trial_3row` | clusters 90.8 % | misses at receivers within a beam width of the surface or the bed (z = 0.5, 97.5 m in the listing) | not arbitrated |
| `popoto_env_gravel_30m` | clusters 94.9 % | **a fault in ours, not found**: against the closed form ours is 1.66 dB off at the 90th percentile on arrivals with many bottom bounces, Bellhop 0.15 dB | **Bellhop** |

**Found and fixed in ours.** Pair bracketing lost arrivals at receivers near a boundary; the default is now geometric hat
beams, the construction Bellhop's own print file names ("Geometric hat beams in Cartesian coordinates"). Before -> after
in `docs/RESULTS.md`. Dynamic ray tracing agrees with the ray spacing on smooth problems and with the image off a
sloping plane (tests), so its 5 dB over the ridge was the vertices, not a fault in the p jumps. Bottom coefficients
agree with BOUNCE within 0.025 dB (gravel, mud, sand), and with Bellhop to 0.003 dB a bounce on a level isovelocity bed.

## 5. Recommendation (the owner decides)

No scene switches in this package. 26 of 35 meet the gate against converged Bellhop. Of the 9 that do not, 2 are
Bellhop's error by a third reference (deep silt, summer mud), 1 is Bellhop's beam count and probably its delays
(ocean front), 3 are relief where neither code follows the PE, 2 are receivers near a boundary, 1 is a fault in ours
(gravel). The tracer is not yet a general backend at the gate everywhere.

## 6. N x 2-D and full 3-D: where N x 2-D is not enough, and by how much

**State of N x 2-D in the own tier.** The Bellhop provider's per-bearing sections (D-308: `ocean_3d`, fronts and
internal waves, `sector_provider_for`; reverberation over relief, `along_profile`) copy the provider, so with
`paths: own` every section runs the own tracer: no new code, held by `popoto_12km_ocean_front` in the table. **Not
built:** echo paths that take each bearing's bed profile from a 3-D `bathymetry` (the `eigenray3d` scenes' beds). The
`*_nx2d` scenes are 2-D tiers over one profile used on every bearing (a level bed, or the 3-D scene's profile along
the look), so they run as they are.

**What N x 2-D misses, measured with Bellhop3D before this package** (its 3-D mode minus its own N x 2-D mode, which
isolates horizontal refraction by the bed; D-149, D-197, D-202, `docs/tasks/PROPAGATION_3D.md` section 0; the six
`eigenray3d` scenes are illustrative relief). Not rerun here: the CPU lock queue made each Bellhop3D run (18 to 90 s
alone) cost hours of waiting. The own tracer matches Bellhop 2-D on the `*_nx2d` twins of these scenes (section 4:
level bed 0.00 dB, ridge and seamount opening within the bathymetry row's spread), so its N x 2-D would miss the same:

| Scene, geometry | 3-D minus N x 2-D | N x 2-D enough? |
| --- | --- | --- |
| `flank_canyon_3d`: down a canyon along the look | **+6.16 dB**, arrivals up to **13.9 deg** off the bearing; the echo spread over wall paths, peak 2.8 dB lower | **no** |
| `flank_seamount_3d_opening`: behind a seamount's flank | **-3.98 dB at 4.5 km, -2.33 dB at 6 km** (two-way -6.2 and -6.8 dB); about 3.5 dB over the flanks at 3.5 to 6.5 km | **no** |
| `flank_ridge_3d`: a sill crossing the bearing at 45 deg (flanks to 6.9 deg) | -0.20 dB | yes |
| `flank_bank_3d`: bed sloping 1 deg across the look | within 0.02 dB; arrivals 0.4 to 0.5 deg up-slope against a 3.6 deg beam | yes |
| `flank_level_3d`: level bed | +0.002 dB; 0.0006 deg | yes |
| `flank_seamount_3d`: a few water depths from the sonar | within 0.07 dB to 1.8 km | yes |

**The answer:** N x 2-D is not enough where the target lies beyond a few water depths AND the bed slopes by several
degrees ACROSS the bearing beside or between: a seamount's flank (2.3 to 4.0 dB one way) and a canyon along the look
(6.2 dB, 13.9 deg of bearing). Everywhere else measured it is within 0.2 dB. Every one of the 34 shipped `eigenray`
scenes is axisymmetric about the sonar (one profile on every bearing), where N x 2-D is exact. An own 3-D tracer would
need: 3-D ray equations and a 3-D dynamic ray tracing (two q, p pairs), a bed as a triangulated or gridded surface with
3-D reflection, eigenray search in two launch angles (a 2-D fan, ray quadrilaterals for the interpolation), and its
own oracle runs against Bellhop3D; the owner decides after these numbers.

## 7. Open

- A caustic correction or Gaussian beams (the duct's cusp; the own tracer's caustic cap).
- N x 2-D from a 3-D bathymetry for the echo paths.
- `ssp_interpolation` N / P / S; `geoacoustics_by_range`.
- CUDA: the tracer is host C++ only; nothing of it runs on a device.
