# Task: our own eigenray tracer beside Bellhop (`sonar-1b94`)

The owner, 2026-12-04: "An own curved-ray tracer that matches Bellhop, so the long-range simulation does not depend on
a GPL program"; then "Keep bellhop support though, for credibility"; "also we need even sea surface support for
weather"; "yes do Nx2D then decide on full 3d". Opt-in throughout: no scenario's `fidelity` or `propagation` changed,
no default result moved, the record schema is unchanged (1.1.0), no dependency was added. The decision entry is
proposed in the package's report (D-350); the per-scene table is `docs/own_rays_vs_bellhop.json` and its summary is in
`docs/RESULTS.md`, "The own eigenray tracer against Bellhop". The physics is `docs/PHYSICS_NOTES.md` Sec. 51.

## 0. Answer first

See section 4 (the measured table, worst first) and section 6 (the recommendation per scene). What is built:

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

## 4. The comparison (filled from the run)

See `docs/RESULTS.md`, "The own eigenray tracer against Bellhop" and `docs/own_rays_vs_bellhop.json`.

## 5. Time

See `docs/RESULTS.md`.

## 6. N x 2-D and full 3-D

The per-bearing option of D-308 runs the own tracer on each bearing's section (`popoto_12km_ocean_front` in the
table). An N x 2-D run built from a 3-D `bathymetry` (a profile along each bearing for the eigenray tier's own echo
paths, not only reverberation) is not built in this package. Bellhop3D against N x 2-D on the six `eigenray3d` scenes was
measured before this package (D-149, D-197, D-202; `docs/tasks/PROPAGATION_3D.md` section 0): level bed +0.002 dB;
a bed sloping 1 deg across the look within 0.02 dB and 0.4 to 0.5 deg of bearing; a sill at 45 deg -0.20 dB; behind a
seamount's flank -3.98 and -2.33 dB at 4.5 and 6 km; down a canyon +6.16 dB with arrivals up to 13.9 deg off the
bearing. Since the own tracer matches Bellhop 2-D along a section (section 4), its N x 2-D would miss what Bellhop's
N x 2-D misses: those numbers.

## 7. Open

- A caustic correction or Gaussian beams (the duct's cusp; the own tracer's caustic cap).
- N x 2-D from a 3-D bathymetry for the echo paths.
- `ssp_interpolation` N / P / S; `geoacoustics_by_range`.
- CUDA: the tracer is host C++ only; nothing of it runs on a device.
