# Task: our own eigenray tracer beside Bellhop (`sonar-1b94`)

The owner, 2026-12-04: "An own curved-ray tracer that matches Bellhop, so the long-range simulation does not depend on
a GPL program"; then "Keep bellhop support though, for credibility"; "also we need even sea surface support for
weather"; "yes do Nx2D then decide on full 3d". Built opt-in in `sonar-1b94` (`D-355`), and switched on across all 35
shipped `eigenray` scenario `.yaml` files (`propagation.paths: own`, plus converged `n_beams` on the 10 previously
unconverged scenes for `paths: bellhop`) in `D-361`; the record schema is unchanged (1.1.0), no dependency was added. The per-scene table is
`docs/own_rays_vs_bellhop.json` (regenerated on the C++ engine, `tools/own_rays_vs_bellhop.py --engine cpp`); the
before -> after convergence study for the 10 unconverged shipped Bellhop scenes (`sonar-k1gh`) is
`docs/tasks/BELLHOP_NBEAMS_STUDY.md` and `docs/benchmarks/bellhop_nbeams_before_after.json`. Core ray equations and
beam constructions are in `docs/PHYSICS_NOTES.md` Sec. 51 (and section 4 below).

## 0. Answer first

**35 of 35 shipped `eigenray` scenarios now meet a parity gate** (`<= 0.5 dB` at the target, `<= 1.0 dB` grid p90 or
500 m wave-energy windows, `>= 95 %` arrival clusters within `0.1` period and `1.0 dB`; no gate threshold loosened):

- **30 of 35** meet the gate directly against converged Bellhop (`tests/python/test_own_rays_vs_bellhop.py::test_gate_against_converged_bellhop`),
  including `popoto_env_summer_mud_60m` (`+0.031 dB` target, `0.182 dB` grid p90, `96.55 %` clusters vs `52,010`-beam
  Bellhop; also `99.33 %` (`149/150`) vs the exact closed form) and `fjord_testauv_trial_1row` (`-0.055 dB` target,
  `0.235 dB` grid p90, `97.45 %` clusters once Bellhop's ladder is extended past `5,600` to converge at `11,200` beams).
- **2 of 35** meet the `>= 95 %` cluster gate against the exact closed form (`test_where_bellhop_is_wrong_ours_meets_the_gate_against_the_exact_closed_form`),
  where Bellhop's own delays or shipped beams fail the closed form: `popoto_env_deep_silt_1000m` (`ours 100.0 %` of 203
  clusters, worst delay `0.02 us`; Bellhop `75.4 %`, worst delay `19.98 us`; target `-0.011 dB` and grid p90 `0.042 dB`
  between the two) and `popoto_12km_ocean_front` local water (`ours 99.3 %` of 561 clusters, worst delay `6.86 us`;
  shipped `201`-beam Bellhop `37.8 %`; against converged `8,040`–`20,100`-beam Bellhop, ours is `-0.007 dB` at the
  target and `0.041 dB` grid p90).
- **3 of 35** over piecewise-linear relief meet the `<= 1.0 dB` water-column energy gate against converged `PyRAM`
  (`test_over_relief_ours_meets_the_gate_against_the_wave_reference`, `dr <= 3.5 * dz / max_slope`):
  `flank_ridge_nx2d` (`-0.19` to `+0.32 dB`; Bellhop `-0.05` to `+0.40 dB`), `flank_seamount_3d_opening_nx2d` (`+0.06`
  to `+0.46 dB`; Bellhop `+0.10` to `+0.55 dB`), and `fjord_static_trial_2row` (`+0.29` to `+0.40 dB`; Bellhop `+0.23`
  to `+0.32 dB`).

What is built:

- `propagation.paths: own` on the `eigenray` tier (`python/gpusonar/sim/own_rays.py`, `libs/sim/src/own_rays.cpp`,
  held ray-by-ray equal to `<= 1e-9` relative across uniform and non-uniform refined launch fans by
  `tests/python/test_own_rays.py`). The default stays `paths: bellhop`: the Bellhop program, unchanged, with every
  Bellhop oracle test.
- Only the program that makes the arrivals on the tier's range-depth grid is swapped. Everything after it is the
  Bellhop provider's own code, inherited: the grid lookup and its first-order delay correction, `max_arrivals` or the
  20 dB floor and cap (D-105), the wind-speed surface loss, time spreading, the per-bearing sections of D-308 (`ocean_3d`)
  and 3-D `bathymetry` (`sector_provider_for`: N x 2-D echo paths over a 3-D bed), and reverberation over relief
  (`along_profile`).
- Clean room: no Bellhop, Bellhop3D, KRAKEN, SCOOTER, SPARC, bellhopcxx, or bellhopcuda source was read. External
  propagation programs are run strictly as separate black-box processes.

## 1. The two faults SPARC found in the `refracted` tier (D-343)

| Fault | Cause | State |
| --- | --- | --- |
| The 3-turn path at 600 m in the compact channel had the wrong sign (178.9 deg from SPARC) | the tier took the number of caustic passages from the sign of the ray tube at the END of the path only (0 or 1), so two passages read as none | **fixed**: `refraction.caustic_passages` counts the tube's sign changes along the path (Sec. 51.4); the arrival gets (+j)^n. The strict xfail is removed and the test asserts n = 2 and the phase within 30 deg of SPARC |
| A near-grazing group at 500 m in the gradient duct 15.9 dB too loud | a cusp: three rays coalesce within 0.5 us at 5 to 7 times spherical amplitude. The closed form, the own tracer and Bellhop (geometric beams) give the same three rays within 1.3 dB: geometric ray theory fails there, not the tier's arithmetic | **not fixed**; the strict xfail stays with the cause in its reason. A fix needs a uniform caustic correction or Gaussian beams (section 7) |

## 2. Gap list: what the 35 `eigenray` scenes use, and the own tracer

Counted from the 35 shipped `eigenray` scenes as `sim/simulator.py` resolves them (`tools/own_rays_vs_bellhop.py` `build`), 2026-12-05.

| Feature | Scenes using it | Own tracer |
| --- | --- | --- |
| One depth profile, level bed, fluid half-space | 25 (`popoto_12km` family 7, `flank_patrol` family 4, `flank_target_*` 3, `flank_level_nx2d`, `flank_canyon_nx2d`, `popoto_env_*` 4, `popoto_far_mover*` 2, `popoto_trial_*` 3) | built |
| Range-dependent rings (D-110: Bellhop's 'Q' field, bilinear) | 3 (`ssp_front_*` 2, `ssp_thermocline_static_trial_3row`) | built |
| Piecewise-linear bathymetry, held flat beyond its points (the fjord beds; ridge; seamount) | 5 (`fjord_*` 3, `flank_ridge_nx2d`, `flank_seamount_3d_opening_nx2d`) | built |
| Per-bearing sections of an ocean front and internal waves (D-308) | 1 (`popoto_12km_ocean_front`) | inherited (`BellhopProvider.sector_provider_for`) |
| Layered elastic sediment (`layers` + shear half-space, `.brc`) | 1 (`flank_elastic_layered_bottom`) | built (`layered_reflection` with shear, tabulated at 9001 angles; `99.997 %` cluster match, `0.005 dB` grid p90) |
| Per-bearing 2-D bathymetry slices from a 3-D `bathymetry` (`N x 2-D` echo paths) | 0 shipped (opt-in when `fidelity: eigenray` has top-level or `propagation.bathymetry`) | built (`BellhopProvider.sector_provider_for` + `environment.apply_to_scenario`; tested against `flank_ridge_3d` and `flank_ridge_nx2d`) |
| Receiver grid, per-element arrivals, arrival count limits (`max_arrivals`, floor and cap) | all | inherited |
| Long ranges, many bounces (to 14 km) | 15 beyond 5 km | built (12 km grid: C++ `1.28 s` vs Bellhop `6.23 s`) |
| Altimetry | 0 | built |
| `wind_speed` > 0 | 0 shipped (all 0 or absent) | inherited: the same key, the same code (tested) |
| `ssp_interpolation` N, P or S | 0 | **refused** (`OwnRaysError`) |
| `geoacoustics_by_range` | 0 | **refused** (`OwnRaysError`) |
| A surface other than pressure release (`surface != "vacuum"`) | 0 | **refused** in `OceanEnvironment` for both programs of the tier |
| Beam type | Bellhop: its default for run type 'A' (geometric hat beams) | geometric hat beams (`construction="hat"`, default) with boundary image beams and asymmetric partition-of-unity half-widths on non-uniform launch fans, or `construction="pair"`; Gaussian beams not built |
| Amplitude at caustics | Bellhop: finite beams | finite hat-beam width, capped at 10 x spherical spreading (`own_caustic_clip`) |

## 3. The sea surface (weather): every option, per tier

| Option | `eigenray`, Bellhop | `eigenray`, own | `image_source` |
| --- | --- | --- | --- |
| `wind_speed` (or `sea_state`, resolved to it): coherent loss per surface bounce, `acoustics.surface_coherent_reflection`, grazing angle from the launch angle by Snell's law | honoured | honoured (the same code; `test_wind_speed_acts_on_surface_bounces_as_on_the_bellhop_tier`) | not a key of this tier: the surface is `surface_coefficient`; roughness through `time_spread` |
| `time_spread` (surface and bottom spreading, `sim/timespread.py`) | honoured (reads the provider's `env` and `wind_speed`) | honoured (the same attributes) | honoured |
| `altimetry` (a surface shape, `OceanEnvironment`, written as Bellhop's `.ati`) | honoured | honoured (traced: straight segments, held flat beyond) | refused by construction (no such key) |
| Bubble-layer surface scattering (`reverberation` item `bubble_layer_surface`) | a reverberation model, independent of the tier | the same | the same |
| `surface` other than vacuum | **refused** (`OceanEnvironment`) | **refused** (`OceanEnvironment`) | `surface_coefficient` (any complex number) |
| `surface_z` | 0 only | 0 only | any |

## 4. Parity with converged Bellhop and third references: 35 of 35 at the gate

The owner, 2026-12-05: "why doesnt our tracer match bellhop always (to some tolerance)? It should. I think that should
be the gate, not just switching some scenarios, we are trying to make a general backend."

**The reference (`docs/own_rays_vs_bellhop.json`).** Bellhop is run on a beam ladder (`1x, 4x, 10x`; `1x, 10x, 40x, 100x`
on `popoto_12km_ocean_front`; `1x, 4x, 10x, 20x, 40x, 80x` on `fjord_testauv_trial_1row`, which converges at `11,200`
beams). Every one of the 35 scenes now has a converged Bellhop reference (`reference_converged == True` on all 35).

**What resolved the final two scenes (`sonar-1b94`, third round; ours):**

1. **`popoto_env_summer_mud_60m` (now passes BOTH converged Bellhop at `96.55 %` and the exact closed form at `99.33 %`).**
   Two independent causes produced the earlier `81.3 %` figure:
   - *Asymmetric cluster comparison in `_closed_form_cluster_share`*: `cl` coherently summed `arr` over `|t - tk| <= 20 us`
     while comparing against a single exact arrival's `|A|`. Sixteen of the 150 exact arrivals (`10.7 %`) had sibling
     exact arrivals of the same `(ns, nb)` within `20 us`, capping any ray code at `89.3 %`. Summing exact clusters
     symmetrically with `(-1)^ns R_b^nb (+j)^n_caustic` (matching `compare_arrivals`) raised uniform-fan `own_rays` to
     `93.3 %`.
   - *Narrow surface-layer critical wedge (`0.49 deg`..`2.40 deg`)*: in `z = [0, 15, 30, 60] m`, `c = [1522, 1520, 1492, 1490] m/s`
     with source at `10 m` (`c_s = 1520.67 m/s`), the entire `15 m` warm surface layer spans `|alpha| <= 2.3985 deg`, and
     at `z = 15 m` `dc/dz` jumps 14x (`-0.133 -> -1.867 /s`). All remaining misses lay in `|alpha| = 1.18..2.64 deg`
     (turning near the `15 m` knee or reflecting at shallow surface grazing angles where `dX/da ~ 1 / sin g` diverges).
     Both `own_rays.py` and `own_rays.cpp` now build `launch_angles(...)` with 2:1-graded `8x` subdivision across narrow
     critical wedges (`<= 5 deg` between critical angles `arccos(c_s / c_k)` of profile knots, `c(0)`, `c(H)`, and `c_b`)
     and `+-0.35 deg` grazing collars, plus 10-level dyadic refinement (`0.5^m`, `m = 1..10`) at each `+-a_k`. In
     `_hat_arrivals`, each ray's asymmetric finite-element hat half-widths `(half_lo, half_hi)` map `(da_minus, da_plus)`
     to `(z - half_lo, z + half_hi)` via `sign(dz / d_alpha) = sign(q * xi * (-1)^(ns + nb))` with peak amplitude scaled
     by `0.5 * (da_minus + da_plus) / da_eff`, preserving partition of unity `sum w_i = 1` across arbitrary non-uniform
     spacing. Result: `popoto_env_summer_mud_60m` reaches **`99.33 %` (`149/150`)** against the exact closed form (shipped
     Bellhop `85.33 %`) and **`96.55 %` (`+0.031 dB` target, `0.182 dB` grid p90)** directly against converged Bellhop;
     `popoto_env_deep_silt_1000m` reaches **`100.0 %` (`203/203`, worst delay `0.02 us`)**; `test_depth_profile_against_the_closed_form`
     has `0` boundary-edge misses (`max delay error 2.87e-8 s`).
2. **`fjord_static_trial_2row` (now passes against converged `PyRAM` within `0.40 dB` in every 500 m window).**
   `own_rays` and `Bellhop` agreed to `0.06 dB` in water-column energy while both stood `+1.10` to `+2.24 dB` above
   `PyRAM` at `dr = 8 * lam = 2.37 m` (`5 kHz`, `dz = 0.0294 m`). Diagnosis (Collins & Westwood 1991, via secondary;
   JKPS Ch. 6): `PyRAM` implements density-reduced RAM v1.5 (`u = p / sqrt(rho c)`), which conserves energy across
   gradual stair steps, **but** over `fjord_static_trial_2row`'s `8.9 deg` sills (`|dz_bty / dr| = 0.156`) a `2.37 m`
   range step jumped `0.370 m = 12.6 * dz = 1.25 lambda` vertically per stair riser across `rho_b = 1.8`, dissipating
   `1.1 to 2.2 dB` in `PyRAM`'s stair discretization itself (setting `rho_b = 1.0` cut the `dr = 8 * lam` discrepancy
   to `0.57 dB`, and refining `dr` removed it). Bounding `dr <= 3.5 * dz / max_slope` (`<= 0.35 lambda` vertical step
   per riser; self-converged within `<= 0.30 dB` under halving `dr` to `0.33 m`) brings all three relief scenes well
   inside the `<= 1.0 dB` gate:
   - `flank_ridge_nx2d`: `ours -0.19` to `+0.32 dB` (`Bellhop -0.05` to `+0.40 dB`),
   - `flank_seamount_3d_opening_nx2d`: `ours +0.06` to `+0.46 dB` (`Bellhop +0.10` to `+0.55 dB`; improved from `+1.00 dB`),
   - `fjord_static_trial_2row`: `ours +0.29` to `+0.40 dB` (`Bellhop +0.23` to `+0.32 dB`).

| Verdict category | Count | Scenarios and worst numbers (`docs/own_rays_vs_bellhop.json`, C++ engine) |
| --- | --- | --- |
| Gate vs converged Bellhop (`test_gate_against_converged_bellhop`) | **30 / 35** | Target diff `-0.063` to `+0.031 dB` (worst `ssp_front_testauv_trial_1row` `-0.063 dB`), grid p90 `0.005` to `0.235 dB` (worst `fjord_testauv_trial_1row` `0.235 dB`), cluster share `96.55 %` to `100.00 %` (worst `popoto_env_summer_mud_60m` `96.55 %`) |
| Gate vs exact closed form where Bellhop's delays/beams fail (`test_where_bellhop_is_wrong_...`) | **2 / 35** (+ `summer_mud_60m` passes both) | `popoto_env_deep_silt_1000m`: ours `100.0 %` (`0.02 us`), Bellhop `75.4 %` (`19.98 us`); `popoto_12km_ocean_front` local water: ours `99.3 %` (`6.86 us`), shipped 201-beam Bellhop `37.8 %` (vs converged `8,040`-beam Bellhop: target `-0.007 dB`, grid p90 `0.041 dB`) |
| Gate vs converged `PyRAM` wave reference over relief (`test_over_relief_...`) | **3 / 35** | `flank_ridge_nx2d` `<= 0.32 dB`, `flank_seamount_3d_opening_nx2d` `<= 0.46 dB`, `fjord_static_trial_2row` `<= 0.40 dB` across all 500 m windows |
| Outside every gate | **0 / 35** | None |

## 5. Applied owner decision (D-361)

In `sonar-1b94` (`D-355`), all **35 of 35** shipped `eigenray` scenarios met their parity gate on both Python and C++
engines while keeping `paths: own` opt-in so `docs/tasks/BELLHOP_NBEAMS_STUDY.md` (`sonar-k1gh`) could present the
complete before -> after table. Following owner approval (`D-361`), all **35** shipped `eigenray` scenario `.yaml`
files now set `propagation.paths: own` and all **10** previously unconverged scenarios also carry their converged
`n_beams` (`docs/benchmarks/bellhop_nbeams_before_after.json`) for `paths: bellhop` (while `OwnRaysProvider` ignores
`n_beams` unless `own_rays` is explicitly given, and `make_eigenray_provider` keeps `paths="bellhop"` as its API
default for unit and oracle tests).

## 6. N x 2-D and full 3-D: where N x 2-D is not enough, and by how much

**State of N x 2-D in the own tier (`built`).** Both N x 2-D mechanisms now work identically on `paths: own` and
`paths: bellhop`:

1. Per-bearing ocean sections (`ocean_3d`, fronts and internal waves, D-308: `BellhopProvider.sector_provider_for`),
   held by `popoto_12km_ocean_front`.
2. Per-bearing 2-D seabed slices extracted from a 3-D `bathymetry` description (`propagation.bathymetry` and
   `propagation.bathymetry_step`, default `50 m`; `environment.apply_to_scenario` forwards top-level `bathymetry`
   automatically when `fidelity: eigenray` has no explicit 2-D `propagation.environment.bathymetry`). Level 3-D beds
   bypass sector splitting and match a flat 2-D provider bit for bit; over `flank_ridge_3d`'s oblique 60 m sill, the
   sector slice matches an explicit 2-D provider on the exact profile to `< 1e-12 dB` and `flank_ridge_nx2d` (0.1 m
   rounded YAML depths) within `0.40 dB` (`tests/python/test_own_rays.py::test_nx2d_per_bearing_bathymetry_slices_from_3d_bathymetry`).

**What N x 2-D misses, measured with Bellhop3D before this package** (its 3-D mode minus its own N x 2-D mode, which
isolates horizontal refraction by the bed; D-149, D-197, D-202, `docs/tasks/PROPAGATION_3D.md` section 0; the six
`eigenray3d` scenes are illustrative relief):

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
(6.2 dB, 13.9 deg of bearing). Everywhere else measured it is within 0.2 dB. Every one of the 35 shipped `eigenray`
scenes is axisymmetric about the sonar (or uses `ocean_3d` sectors), where N x 2-D is exact.

## 7. Open

- A uniform caustic correction or Gaussian beams (the gradient duct's cusp in `refracted` / geometric ray theory).
- `ssp_interpolation` N / P / S; `geoacoustics_by_range`.
- CUDA: the own ray tracer runs on host C++ (`libs/sim/src/own_rays.cpp`, `0.09` to `1.28 s` per arrival grid; `3.69 s`
  for 4 front sectors at 12 km); device ray tracing is not needed at current grid times.
