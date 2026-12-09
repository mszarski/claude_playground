# Our own 2-D tracer against Bellhop's options (sonar-pygu)

What the 2-D program Bellhop offers, option by option, and what our clean-room tracer (`python/gpusonar/sim/own_rays.py`,
the `eigenray` tier's default `paths: own`) does with each. The option list is taken from Bellhop's public
documentation only: the Acoustics Toolbox pages `doc/bellhop.htm`, `doc/EnvironmentalFile.htm`, `doc/ATI_BTY_File.htm`,
the BELLHOP manual (Porter, "The BELLHOP Manual and User's Guide: preliminary draft", HLS Research, 2019 revision) and
Peterson and Porter, HLS-2021-01 (the PCHIP report). No Bellhop, Bellhop3D, bellhopcxx or arlpy source was read; Bellhop
is run only as a separate program on the same input, as a black box (`bellhop.run_bellhop`, `bellhop.run_bellhop_tl`).
3-D (horizontal refraction) is out of scope (the owner, 2026-12-05); the 3-D tracer is agent `rays3d`'s
(`own_rays3d.py`), which imports the shared helpers listed at the end.

Count (this wave, the rows of the matrix below, after the second batch): 51 rows; **built 39** (24 before this
package, 15 new), **different mechanism 8**, **refused loudly 1** (the analytic profile 'A': it cannot be expressed as
data), **not built 2** (beam shift; the precalculated internal coefficient 'P', which the documentation gives to
KRAKENC and SCOOTER, not Bellhop), **out of scope 1** (3-D). Every new option is opt-in; the default arrivals and the
default `.env` bytes are unchanged (checked by hash against the base commit's writer). Status words for sources:
confirmed (read in the source), via secondary, ours, unconfirmed (docs/REFERENCES.md).

Sources read for this page (owner-supplied copies are cited, never committed): the Acoustics Toolbox documentation pages
`doc/bellhop.htm`, `doc/EnvironmentalFile.htm`, `doc/ATI_BTY_File.htm`; the BELLHOP manual (Porter, preliminary draft,
HLS Research; the 2011 and 2019 revisions); Porter and Bucker, JASA 82, 1349-1359 (1987); Porter, JASA 146, 2016-2029
(2019); Peterson and Porter, HLS-2021-01 (2021). Reading note: `docs/references/porter_beams.md`. The page-by-page
re-check of the 2011 manual was done for the sections named in the rows (4.1, 5, 6, 9), not for every page.

## What is not built, weak or found only as a black box, first

| Bellhop option | Ours | Why / what would be needed |
| --- | --- | --- |
| Beam shift (the print file's "No beam shift in effect") | not built | no formula in the documentation or the two papers read; Brekhovskikh's beam displacement would ground it |
| Precalculated internal reflection coefficient (bottom 'P') | not built | the documentation gives it to KRAKENC and SCOOTER only |
| Analytic profile ('A') | refused loudly: cannot be expressed as data | Bellhop's 'A' is a function compiled into the program by the user; a tabulated profile through 'S' or 'P' is the substitute (the refusal says so) |
| Bellhop's own convergence on curved profiles ('S', 'P'; sonar-nye6) | its automatic STEP and beam count are not converged on the summer-mud cubics; at STEP 0.5 m Bellhop's 4x -> 10x beams still moves its target 0.53 dB and grid 0.81 dB (p90) on the spline twin | the curved rows of `tools/own_rays_vs_bellhop.py` give Bellhop STEP 0.5 m (`propagation.environment.bellhop_step`) and a beam ladder to 40x; that ladder is owed as a GPU job; the arrival share (0.80 spline, 0.79 PCHIP) is below the 0.95 gate against the 10x reference |
| Geometric Gaussian beams | built; 0.19 dB below the exact waveguide (Bellhop 'CB' 0.22 dB) | the stent (Porter 2019's lower width limit) is ours: the Fresnel zone sqrt(lambda r / pi), with the energy conserved when it acts |
| Paraxial (Cerveny) beams | built from Porter and Bucker (1987); Bellhop's paraxial run ('CR' with the manual example's 'MS' line) is 0.56 dB off the exact image sum, ours 0.03 dB | the meaning of Bellhop's 'MS', epmult and Rloop is not documented, so the Bellhop comparison is loose (1 dB) |
| Rigid / vacuum bottom | built; -0.24 dB median (p90 0.45 dB) against Bellhop at the default +-80 deg fan | traced against the exact image sum: every angle is trapped, both codes lose the paths beyond the fan; at +-89 deg ours is within 0.03 dB (coherent median) of the exact field, Bellhop 0.48 to 0.85 dB too quiet: Bellhop is the one off |
| Volume attenuation ('T' Thorp) | built in the TL tool (`absorption_db_per_m`, `--absorption`); the simulator's kernel applies the run's absorption to paths as before | with the suite's two-term Thorp ours is 0.966 of Bellhop's 'T' loss at every range (its Thorp form is not documented); 'F' Francois-Garrison is not compared (Bellhop wants a water line we do not write); 'B' biological layers not built |
| Found against Bellhop as a black box (the documentation is silent) | the semicoherent factor 2 sin^2(k z_s sin a); the spline's not-a-knot ends; range-dependent geoacoustics take the left point's half-space; the loss parameter 'L' acts as delta; the line source's K = 16 pi | each with its evidence in the rows below |

## The matrix

Columns: Bellhop option (where documented) → ours (yes / different mechanism / refused loudly / not built) → where →
validated against what → agreement (the measuring test). "Black box" = Fortran Bellhop run as a separate program on the
same input.

### Run types (`doc/bellhop.htm`, OPTION(1:1))

| Bellhop | Ours | Where | Validated against | Agreement |
| --- | --- | --- | --- | --- |
| 'R' ray trace | yes | `own_rays.trace_polylines` | Bellhop rays (viz) | `viz/trace.py` draws both (D-361) |
| 'E' eigenrays | yes (the rays of the arrivals, traced again) | `arrivals` + `trace_polylines`; `examples/own_tracer_walkthrough.py` | Bellhop arrivals | the arrivals gate below |
| 'A' / 'a' arrivals (ascii / binary file) | different mechanism: an `Arrivals` object, no file | `own_rays.arrivals` | image method, closed form, Bellhop 'A' | `test_own_rays.py`; 35 of 35 scenes meet the parity gate (D-361) |
| 'C' coherent TL | **yes (new)** | `own_rays.transmission_loss`, `tools/own_rays_tl.py` | image sum; Lloyd mirror; Bellhop 'C'; KRAKEN | image node p90 0.004 dB; Lloyd p90 0.001 dB; Bellhop range-averaged median +0.000 / -0.014 dB, p90 0.17 / 0.23 dB (isovelocity / two-layer); KRAKEN 500 m windows within 0.34 dB (KRAKEN's own departure from the image sum) — `test_own_rays_tl.py` |
| 'I' incoherent TL | **yes (new)** | same | image sum; two-path closed form; Bellhop 'I' | image max 0.002 dB; Bellhop range-averaged p90 0.07 dB, node p90 0.003 / 0.11 dB |
| 'S' semicoherent TL (Lloyd-mirror source pattern, phases dropped: the manual Sec. 4.1) | **yes (new)** | `lloyd_mirror_factor`, `tl_from_arrivals` | coherent Lloyd mirror (far field); Bellhop 'S' | Lloyd range-averaged within 0.32 dB from 1 km; Bellhop median -0.009 / -0.018 dB, p90 0.06 / 0.08 dB; the factor 2 sin^2(k z_s sin a) (not 4) is ours, fixed against Bellhop as a black box |
| Single beam ('I' in TOPOPT(6:6)) | yes (`trace_polylines` with one angle) | | | |
| Irregular receiver grid ('I' in OPTION(5:5)) | different mechanism: `provider.eigenrays(source, points)` at any points (the grid lookup with a delay correction) | `BellhopProvider.eigenrays` | Bellhop (same lookup) | as the tier |
| Rectilinear receiver grid, several depths and ranges | yes | `arrivals`, `transmission_loss` | | |
| Several source depths | yes (one trace each, cached per depth) | `OwnRaysProvider.arrivals_for` | | |

### Beam types (OPTION(2:2))

| Bellhop | Ours | Where | Validated against | Agreement |
| --- | --- | --- | --- | --- |
| 'G' / '^' geometric hat beams, Cartesian (default) | yes (default `own_construction: hat`, with image beams at the boundaries) | `_hat_arrivals` | Bellhop 'A'; image method; Lloyd mirror | the parity gate, 35 of 35 (D-361) |
| 'g' geometric hat beams, ray-centred | different mechanism: ours measure the beam width vertically (Cartesian) only | | | not compared |
| 'B' geometric Gaussian beams, Cartesian | **yes (new)**: `own_construction: gaussian` | `_gauss_arrivals` | image sum; hat beams; Bellhop 'CB' / 'IB'; PyRAM in a shadow zone | +0.19 dB median off the exact waveguide (Bellhop 'CB' +0.22 dB); against Bellhop 'CB' -0.02 dB median, p90 0.22 dB (19 x 193 nodes); shadow zone below |
| 'b' geometric Gaussian, ray-centred | different mechanism (vertical widths) | | | |
| Paraxial (Cerveny) Gaussian beams ('R' / 'C' beam letters, the 'MS' beam-type line of the manual's Dickins example) | **yes (new)**: `own_construction: cerveny` | `_cerveny_arrivals`; `trace(plane_wave=True)` (both engines) | image sum; Lloyd mirror; Bellhop 'CR' | Porter and Bucker (1987) Eqs. 2, 5, 7, 9, 10, 14, 18-19 (confirmed); space-filling eps, initially flat; waveguide range-averaged within 0.30 dB (601 rays); Lloyd node p90 0.013 dB; Bellhop 'CR' -0.52 dB median |
| Beam shift (named only by the print file, "No beam shift in effect") | not built | | | no formula in the documentation or the two papers read |
| Pair construction (no Bellhop option) | ours, kept for comparison: `own_construction: pair` | `arrivals(construction="pair")` | | |

### Source (OPTION(3:4))

| Bellhop | Ours | Where | Validated against | Agreement |
| --- | --- | --- | --- | --- |
| '*' source beam pattern file `.sbp` (angle deg, level dB) | **yes (new)**: `own_source_pattern: [[deg, dB], ...]`; arrivals and TL | `check_source_pattern`, `pattern_gain` | exact per-arrival scaling; Bellhop with the same `.sbp` | exact to 1e-12 relative; Bellhop incoherent range-averaged +0.23 dB median, p90 0.27 dB (how Bellhop interpolates between rows is not documented; ours is linear in dB) |
| 'O' omnidirectional (default) | yes (default) | | | |
| 'R' point source (cylindrical) | yes (default) | | | |
| 'X' line source (Cartesian) | **yes (new)**: `source_type="line"` in `arrivals` / `transmission_loss` | `line_source_k` | Bellhop 'X' (black box) | |A|^2 = 16 pi c / (c_s |q|), Bellhop's normalisation found as a black box (the 2-D Green's function's 1 / (8 pi k) was 10 log10(128 pi^2 k) dB lower to 0.002 dB at 0.5, 1, 2 kHz); coherent median 0.000 dB, p90 0.17 dB |

The simulator applies a transmitter's own directivity to every path by its launch direction (`sim/waveform.py`
`tx_pattern`, the direction to the path's apparent position, `sim/propagation.py` `pair_eigenrays`): checked for this
package. A source pattern on the eigenrays beside a transmitter that has a beamwidth, an aperture or a transmit beam plan
would apply a pattern twice; the run is refused (`sim/simulator.py` `transmitter_has_pattern`;
`test_the_source_pattern_is_refused_beside_a_transmitter_with_its_own_pattern`). The flank projector is omnidirectional in
the record, so `flank_12km_txpattern` applies its (illustrative) pattern once.

### Sound-speed profile (TOPOPT(1:1), `doc/EnvironmentalFile.htm`)

| Bellhop | Ours | Where | Validated against | Agreement |
| --- | --- | --- | --- | --- |
| 'C' c-linear | yes (default) | `Medium` | closed form (`refracted`), Bellhop | `test_own_rays.py` |
| 'N' n2-linear | **yes (new)** | `profile_curve`, `resample_profile` (32 c-linear layers a knot interval, `SSP_SUBDIVIDE`; N only since sonar-nye6) | the exact parabolas of 1 / c^2 linear in z (ours, derived); Bellhop 'N' | 0.48 m and 5.4e-5 s at 20 km (0.062 m, 6.8e-6 s at 128 layers); Bellhop incoherent median -0.007 dB, p90 0.16 dB |
| 'S' cubic spline | **yes (new)**, not-a-knot ends (found against Bellhop as a black box: the manual says only "SPLINE approximation to SSP" and that a spline fit "produces smoother looking ray trace plots", HLS-2010-1 pp. 10-12, confirmed; no end condition named); since sonar-nye6 traced as the cubic itself | `spline_second_derivatives`, `cubic_profile_coefficients`, `curved_step` | the curve's own ray integrals (summer mud: bottom-to-bottom cycles; Munk: loops, turning depths); Bellhop 'S' at STEP 0.5 m | summer-mud cycles within 0.003 m (were 1.4 m, 20 m at the grazing ray, as 32 c-linear layers a knot interval); Munk loops 0.16 m (were 0.85 m), turning depths 0.008 m; Bellhop at STEP 0.5 m, 80000 beams, depth-averaged: +0.02 dB median, p90 0.51 dB (before +0.67 / 1.83 dB); the twin row below |
| 'P' PCHIP | **yes (new)**, Peterson and Porter (HLS-2021-01) Sec. IV (confirmed, read); since sonar-nye6 traced as the cubic itself, and no longer warns | `pchip_slopes`, `cubic_profile_coefficients` | monotone data stay monotone; the curve's own cycles; Bellhop 'P' | 3-knot profile: -0.012 dB, p90 0.12 dB; summer mud against Bellhop at STEP 0.5 m, 80000 beams: +0.02 dB, p90 0.26 dB (the -0.68 / 2.80 dB before was against Bellhop's automatic step; ours as layers was already +0.01 / 0.35 dB against the converged Bellhop) |
| 'Q' quadrilateral (range-dependent) | yes | `Medium` (bilinear sections) | Bellhop | the parity gate |
| 'A' analytic | refused loudly: cannot be expressed as data (a user-compiled function) | `OceanEnvironment` | | |
| 'H' hexahedral (3-D) | out of scope here (`rays3d`) | | | |

### Boundaries

| Bellhop | Ours | Where | Validated against | Agreement |
| --- | --- | --- | --- | --- |
| Top 'V' vacuum | yes (the only one) | `_events` (coefficient -1) | Lloyd mirror | `test_lloyd_mirror_at_shallow_receivers_with_hat_beams` |
| Top 'R' rigid, 'A' acousto-elastic half-space, 'F' `.trc` table | **yes (new)**: `surface: rigid / halfspace / table` with `surface_halfspace`, `surface_table` | `TopTable`; C++ `top_at` | the +1 image (rigid); Bellhop 'R', 'A', 'F' | rigid image p90 < 0.05 dB; Bellhop median +0.000 / +0.001 / +0.000 dB, p90 0.070 / 0.066 / 0.067 dB. Found: Bellhop's '/' in a profile line takes the half-space's density and attenuation into the water, so under an 'A' top `write_env` writes the profile lines in full |
| Bottom 'V' vacuum, 'R' rigid | **yes (new)**: `bottom_boundary: vacuum / rigid` | `BottomTable` | exact image sum; Bellhop 'V', 'R' | at +-89 deg ours 0.012 / 0.025 dB (coherent median) off the exact sum, Bellhop 0.85 / 0.48 dB; at +-80 deg ours -0.24 dB against Bellhop |
| Bottom 'A' acousto-elastic half-space (fluid or with shear) | yes | `BottomTable` (`rayleigh_reflection`) | image method; Bellhop | `test_own_rays.py`; `flank_elastic_layered_bottom` meets the gate |
| Bottom 'F' `.brc` reflection-coefficient file | different mechanism: `layers` / `brc` tabulate `layered_reflection` into the same table | `BottomTable` | Bellhop with the `.brc` the tier writes | the parity gate |
| Bottom 'P' precalculated internal coefficient | not built (KRAKENC / SCOOTER only per the documentation) | | | |
| Bottom 'G' grain size | different mechanism (`sediment` names) | | | |
| Interfacial roughness SIGMA | different mechanism: the eigenray tier's wind-speed coherent loss per surface bounce (`wind_speed`) | `BellhopProvider.eigenrays` | | `test_wind_speed_acts_on_surface_bounces_as_on_the_bellhop_tier`; the documentation says Bellhop ignores SIGMA |
| Bathymetry `.bty` 'L' piecewise linear | yes | `Medium` | image of a sloping plane; Bellhop; PyRAM | `test_one_reflection_off_a_sloping_bed_against_its_image`; relief gate against PyRAM (D-361) |
| Altimetry `.ati` 'L' | yes | `Medium` | Bellhop | the parity gate; the swell case of the walkthrough |
| 'C' curvilinear | different mechanism (`own_bed: smooth`, bed only) | `smooth_profile` | PyRAM | docs/tasks/OWN_RAYS.md |
| 'LL' range-dependent geoacoustics | **yes (new)**: `geoacoustics_by_range` with `geoacoustics_rule: left` (default) or `linear` | `BottomTable`; C++ `bottom_at` | Bellhop 'LL' (black box) | the left point's half-space on each segment: +0.001 dB median, p90 0.047 dB; the coefficient linear in range was +1.33 dB (the rule found, not documented) |

### Attenuation (TOPOPT(3:4))

| Bellhop | Ours | Where | Validated against | Agreement |
| --- | --- | --- | --- | --- |
| 'W' dB / wavelength (bottom) | yes | `BottomTable` | | |
| 'N', 'F', 'M', 'Q', 'L' units ('m' power law: not built) | **yes (new)**: `attenuation_units` (+ `attenuation_frequency` for N, M), converted to dB/wavelength | `bellhop.attenuation_db_per_wavelength` | Bellhop given its own letter (black box) | F, Q, N, M +0.000 dB median, p90 0.070 dB; 'L' acts as delta (0.00002 dB), not a loss tangent (0.72 dB) |
| 'T' Thorp, 'F' Francois-Garrison, 'B' biological added volume attenuation | **yes (new) in the TL tool** (`absorption_db_per_m`, `--absorption`); in the simulator the kernel applies the run's absorption model to every path, as before; 'B' not built | `transmission_loss` | alpha times the path (closed form); Bellhop 'T' | closed form exact; 0.966 of Bellhop's 'T' loss (Thorp forms differ) |

### Fan, step, box (blocks 9, 10)

| Bellhop | Ours | Where | Validated against | Agreement |
| --- | --- | --- | --- | --- |
| NBEAMS, ALPHA1..2 | yes: `own_rays`, the tier's `angles` | `launch_angles` (graded near critical and turning angles) | Bellhop convergence ladder | D-361 |
| NBEAMS = 0 (automatic count) | yes: `default_ray_count` | | | |
| STEP (0: automatic) | yes: `own_step` (default box / 300 within 1 to 50 m); steps also land on every profile, range and boundary edge, as the documentation says Bellhop's do | `_step_limit`, `_land` | | |
| ZBOX, RBOX | yes (`r_box`; rays end at the bed or the box) | | | |
| Arrival joining by a wavelength tolerance (the manual, Sec. 9) | yes (a tenth of a period) | `_hat_arrivals`, `_gauss_block` | | |

### Outputs and tools (the Acoustics Toolbox plot programs)

| Bellhop / Toolbox | Ours | Where |
| --- | --- | --- |
| plotshd (TL field) | `tools/own_rays_tl.py --out` (field with the bed and the surface drawn, TL against range at one depth) | |
| plotray, plotarr, stackarr (impulse response) | `viz/trace.py`; `examples/own_tracer_walkthrough.py` (impulse response at 96 kHz) | |
| N x 2-D on radials (Bellhop3D's 2-D mode) | yes: per-bearing sections of a 3-D bathymetry (D-308; `sector_provider_for`) | `test_nx2d_per_bearing_bathymetry_slices_from_3d_bathymetry`; the walkthrough's Munk seamount fan |

## Gaussian beams: where they differ from the hat beams

The beam is the ray tube's energy spread as a unit-area Gaussian of width sigma = max(tube width, sqrt(lambda r / pi)):
with sigma the tube width this is Porter (2019)'s geometric Gaussian beam (Eqs. 21-23, confirmed); his "stent", a lower
limit on the width at caustics, has no stated value, and ours is the Fresnel zone at the receiver with the beam's
energy kept when it acts (ours; `_gauss_arrivals`). The paraxial (Cerveny) beams of Porter and Bucker (1987) are the
separate `cerveny` construction. Measured
(`test_own_rays_options.py`):

- Smooth waveguide (isovelocity 100 m, 1 kHz): +0.19 dB median, max 0.39 dB quieter than the exact image sum; the hat
  beams 0.001 dB. Bellhop's own 'CB' is +0.22 dB on the same grid.
- Shadow zone (downward refraction, 1 kHz, 0.5 to 6 km): the hat beams give no field on 1717 of 6549 nodes; the Gaussian
  beams give a field on 1474 of them, -4.7 dB median against PyRAM (the wave reference; p90 |.| 16 dB). Bellhop 'CB' on
  1550 nodes at +11.7 dB median (too quiet); a first trial of ours with sigma >= lambda reached only 363 nodes at +29 dB.
  In the lit zone ours -0.00 / +0.08 dB median (hat / Gaussian), p90 4.1 / 2.9 dB against PyRAM; Bellhop 5.8 dB.
- Caustic (D-343's channel): finite without the hat construction's cap; the loudest node 11.0 dB above spherical
  spreading (bound 15 dB).
- `flank_12km` target: -0.16 dB against the hat beams (twin below). Cost: about ten times the hat beams' (43 s against
  3.9 s for the 12 km grid on the C++ trace).

## Transmission loss of the 12 km scene

![flank_12km transmission loss, coherent and incoherent](../figures/own_tracer/flank_12km_tl.png)

`tools/own_rays_tl.py --scenario flank_12km --max-range 13000 --range-step 25 --depth-step 1 --engine cpp --out
docs/figures/own_tracer/flank_12km_tl.png`: 5 kHz (the band centre), source at the array depth 10 m, 100 m of isovelocity
water over sand, target 4 m deep at 12.03 km (the star). At the target node (3.5 m deep): incoherent 67.17 dB, coherent
71.62 dB (66.86 dB averaged over +-250 m). 17 s.

## The tutorial's sequence with our tracer

`examples/own_tracer_walkthrough.py` (figures here, under `docs/figures/own_tracer/`):

- `eigenrays_1km_10m.png`, arrival table at 1 km, 10 m (25 kHz): nine arrivals within 40 dB of the strongest; the two
  direct paths at 0.65342 s and 0.65344 s, -56.4 dB re 1 m; the strongest bottom path -60.8 dB; the last listed
  (2 surface, 3 bottom bounces) -81.4 dB.
- `impulse_1km_10m.png`: that receiver's impulse response at 96 kHz (each arrival a band-limited impulse).
- `tl_shallow.png`: coherent and incoherent TL over 0 to 1 km x 0 to 30 m; at 10 m, 0.5 to 1 km, mean incoherent 51.36 dB,
  coherent 50.31 dB.
- `tl_shallow_pattern.png`, `source_pattern.png`: an illustrative directional source (0 dB on the horizontal, -3 dB at
  +-10 deg, -40 dB beyond 40 deg): 52.01 dB, 0.65 dB more loss.
- `tl_shallow_swell.png`, `eigenrays_swell_800m_15m.png`: the swell surface z = 0.5 + 0.5 sin(2 pi 0.005 r): 51.26 dB;
  at 800 m, 15 m the strongest arrival -50.8 dB at 0.52272 s.
- `nx2d_munk_seamount.png`: N x 2-D over a 3-D bed: Munk profile 5000 m, 50 Hz, source 1000 m, 12 radials to 100 km
  (the full length: no reduction needed, 188 s on one core with the C++ trace), a seamount (ours: 3500 m high, 10 km
  wide, 40 km east): incoherent TL at 1000 m at 100 km 85.5 dB on the seamount's bearing, 84.3 to 84.4 dB on the others.
  Horizontal refraction is not modelled (out of scope).
- Shallow part 26 s on one core. Not reproduced from the tutorial: its own figures and numbers (we print ours only).

## New-physics twins of shipped scenes

| Scenario | Base | The one option | Target level, twin minus base (one-way, incoherent) |
| --- | --- | --- | --- |
| `flank_12km_gaussbeam` | `flank_12km` | `own_construction: gaussian` | -0.16 dB |
| `flank_12km_txpattern` | `flank_12km` | `own_source_pattern` (illustrative) | -1.22 dB |
| `flank_env_summer_mud_60m_spline` | `flank_env_summer_mud_60m` | `environment.ssp_interpolation: S` | -11.63 dB (-11.82 dB with the layers before sonar-nye6) |

Held by `tests/python/test_own_rays_twins.py`. They are not in the Bellhop parity gate (a twin's option is judged by its
own tests; `test_own_rays_vs_bellhop.py` `_new_physics_twin`).

Detection SNR on a reduced run (2 pings, one row, `tools/flank_12km_study.py`'s `measure`, the C++ chain; ours,
sonar-pygu): `flank_12km` 26.53 dB median (27.03, 26.03), `flank_12km_gaussbeam` 26.42 dB (-0.11 dB), `flank_12km_txpattern`
25.90 dB (-0.62 dB); all detected on 2 of 2 pings. Seven minutes a scene on one core.

## own_delay: full (opt-in, for the owner's decision)

`propagation.own_delay: full` adds to a hat beam's delay at a receiver off its axis the tangential second-order terms of
the travel time's Hessian (`own_rays._tangential_second_order`; ours). The default `normal` is unchanged. With `full` the
joining of beams into arrivals can change, so the two settings were compared node by node, never arrival by arrival
(`tools/own_delay_full_compare.py`, the C++ engine, 2026-12-09; ours): coherent and incoherent TL per wet grid node,
the first-arrival delay per node (the earliest arrival within 20 dB of the node's strongest), and the one-way level and
first-arrival delay at each scene's target. 27 of the 41 `eigenray` scenes the harness lists do not change at all
(no change on any node: the terms need a sound-speed gradient). The other 14, worst first by the 90th percentile of |coherent change|:

| Scene | coherent TL p90 / median / max (dB) | incoherent p90 / max (dB) | first arrival median / max (s) | nodes whose arrival count changed | target incoherent / coherent (dB), first arrival (s) |
| --- | --- | --- | --- | --- | --- |
| `flank_env_summer_mud_60m_spline` | 6.77 / 1.29 / 30.5 | 0.079 / 1.38 | 6.4e-05 / 1.9e-02 | 1401 of 5077 | -0.0003 / -1.00, -1.2e-03 |
| `fjord_static_trial_2row` | 0.59 / 0.085 / 4.76 | 0.0007 / 0.14 | 4.9e-08 / 1.8e-04 | 50 of 1846 | -0.000002 / -0.0003, -5e-12 |
| `flank_deep_chen_millero` | 0.043 / 0.0043 / 2.82 | 0.0003 / 0.0025 | 1.9e-09 / 6.9e-08 | 3236 of 9519 | +0.00002 / -0.070, +2.5e-10 |
| `ssp_thermocline_static_trial_3row` | 0.038 / 0.0017 / 0.86 | 0.0003 / 0.0087 | 6.6e-09 / 1.1e-02 | 20 of 2475 | -0.000004 / -0.024, -4.5e-10 |
| `flank_env_summer_mud_60m` | 0.037 / 0.0014 / 2.64 | 0.0006 / 0.12 | 8.7e-10 / 7.1e-06 | 112 of 5077 | -0.0000 / +0.00001, +7e-12 |
| `flank_12km_ocean_front` | 0.024 / 0.0004 / 1.14 | 0.000003 / 0.0049 | 7.9e-11 / 5.1e-06 | 18 of 5052 | -0.0000 / -0.0024, -1.7e-10 |
| `flank_passive_moving_ships_realenv` | 0.019 / 0.0004 / 1.19 | 0.00003 / 0.022 | 2.7e-10 / 1.5e-02 | 254 of 8824 | (no target) |
| `fjord_testauv_trial_1row` | 0.0054 / 0.0005 / 0.19 | 0.00002 / 0.0006 | 1.3e-10 / 5.1e-07 | 0 of 1786 | -0.00002 / -0.015, +5e-10 |
| `ssp_front_static_trial_2row` | 0.0044 / 0.0013 / 0.059 | 0.00001 / 0.0003 | 2.7e-09 / 4.6e-08 | 1 of 2475 | -0.000005 / +0.0007, -6e-11 |
| `asiaex_dahl_2004_realenv` | 0.0043 / 0.0004 / 0.32 | 0.000003 / 0.00003 | 2e-12 / 1.1e-08 | 3684 of 12458 | (no target) |
| `flank_env_deep_silt_1000m` | 0.0035 / 0.0005 / 0.42 | 0.000001 / 0.0034 | 8.8e-10 / 4.3e-08 | 1415 of 13651 | +0.0000001 / +0.00003, -6e-10 |
| `flank_env_winter_sand_200m` | 0.0012 / 0.0002 / 0.033 | 0.000001 / 0.000004 | 3.3e-11 / 2.8e-09 | 0 of 11273 | +0.0000006 / +0.0004, +5e-11 |
| `fjord_static_trial_3row` | 0.0011 / 0.0001 / 0.015 | 0.0000002 / 0.000002 | 1.1e-10 / 7.3e-10 | 0 of 1592 | +0.000000001 / -0.00002, -3e-12 |
| `ssp_front_testauv_trial_1row` | 0.0004 / 0.0001 / 0.014 | 0.000001 / 0.000002 | 8.5e-12 / 1.6e-09 | 0 of 725 | -0.000001 / -0.0005, -5e-12 |

Reading it: the incoherent level moves by thousandths of a dB except on the spline twin (p90 0.08 dB); the coherent
level moves where arrivals interfere (a node next to a null swings by tens of dB for a small phase change). The
first-arrival changes of milliseconds (spline twin, thermocline, passing ships) are most likely a weak early arrival
crossing the 20 dB floor on one setting and not the other rather than one arrival moving that far (the medians are 1e-12
to 6e-05 s); this was not checked arrival by arrival.
`flank_env_summer_mud_60m_spline` was the only scene where `full` mattered: its 32 fine c-linear layers a knot interval
carried the spline's curvature as kinks, which the tangential terms saw. Its row above is from before sonar-nye6; with the
cubic traced itself `full` and `normal` agree with Bellhop alike (grid incoherent p90 0.79 / 0.76 dB, target -0.17 dB
both; next section). Bellhop parity of the other scenes with and without `full` (`tools/own_rays_vs_bellhop.py
--constructions hat --own-delay both`, the GPU job box, 2026-12-09): the same gate results with either setting.

## Curved profiles: the spline twin's disagreement with Bellhop (sonar-nye6)

What was wrong, worst first. `flank_env_summer_mud_60m_spline` disagreed with Bellhop 'S' (GPU job log, before: own minus
Bellhop at the target -1.63 dB, grid incoherent p90 3.22 dB, coherent p90 9.98 dB; the same with `own_delay: full`).
Two causes, both measured; neither was the spline's definition (ours is the not-a-knot cubic, and the `.env` our
provider writes gives Bellhop 'SVW' with the same four knots):

1. Ours: the 'S' and 'P' curves were traced as 32 c-linear layers a knot interval. That medium is a different medium: a
   ray's bottom-to-bottom cycle against the curve's own ray integral (quadrature of xi c / sqrt(1 - xi^2 c^2) with the
   spline's c) was off by up to 1.42 m at 2 deg and 20.0 m for the ray that grazes the spline's 1526.4 m/s maximum at
   6.3 m (launch -2.33 deg from 10 m); 0.26 m and 2.3 m at 128 layers. The twin's own TL was not converged in the layer
   count: 32 -> 128 layers moved incoherent TL by 2.66 dB (p90 node by node; 2.06 dB over 480 m range windows), and
   4x the rays moved it 2.10 dB. The curve itself was right (the layers within 0.035 m/s of the spline; largest
   spline-minus-linear difference 20.4 m/s at 47.0 m, the dip below every knot).
2. Bellhop: its automatic step is not converged on these cubics. On the twin's grid at the shipped 20804 beams, STEP
   0.5 m moved Bellhop's own incoherent TL by 1.14 dB (p90) against STEP 0; its 1x -> 4x -> 10x beam ladder moved it
   2.25 and 1.70 dB (p90) with the automatic step (`reference_converged` false in the GPU log), 1.13 and 0.41 dB at
   0.5 m.

The fix (both engines, opt-in options only): 'S' and 'P' are traced as the cubic they are in each knot interval
(`cubic_profile_coefficients`: c, c_z and c_zz of one curve; c_nn = c_zz (c xi)^2 in the dynamic ray equations; no kick
at a knot, where c_z is continuous), with the automatic step at most a 16th of the profile's length scale
sqrt(c_min / max |c_zz|) (`curved_step`: 4.2 m on the spline, 3.0 m on the PCHIP; ours). The fan refines about the
curve's interior extremes as about its knots. 'N' stays as layers (its parity was not in question). The C++ engine
equals NumPy to 3e-16 on the crossings (`test_own_rays_spline.py`). The twin's run takes 6 s for the grid (was about 8
minutes on one core with the layers, every layer edge a landing).

Measured after (ours; this machine; Bellhop as a separate program):

| Check | Before | After |
| --- | --- | --- |
| Summer-mud cycle vs the curve's ray integral, worst over -3 to 9 deg (grazing ray) | 1.42 m (20.0 m) | 0.0008 m (0.0025 m) |
| Own twin TL, rays x4 / step halved (incoherent p90) | 2.10 dB / (32 -> 128 layers) 2.66 dB | 0.39 dB / 0.006 dB |
| Twin vs Bellhop 'S' (harness, hat): target / grid incoherent p90 / coherent p90 / arrival share | -1.63 dB / 3.22 / 9.98 / 0.18 (Bellhop automatic step) | -0.17 dB / 0.76 / 6.64 / 0.80 (Bellhop STEP 0.5 m) |
| Same with `own_delay: full` | -1.63 / 3.23 / 9.90 / 0.18 | -0.17 / 0.79 / 6.84 / 0.80 |
| PCHIP row (`flank_env_summer_mud_60m_pchip`, harness variant, Bellhop STEP 0.5 m) | not run | +0.02 dB / 0.67 / 5.48 / 0.79 |
| Summer mud depth-averaged vs Bellhop STEP 0.5 m, 80000 beams: S / P | +0.67 / 1.83 dB; +0.01 / 0.35 dB | +0.02 / 0.51 dB; +0.02 / 0.26 dB |

Still off: the arrival share (0.80 and 0.79 against the gate's 0.95) and the coherent TL; the reference is Bellhop at
10x beams, which at STEP 0.5 m still moves its target 0.53 dB and grid 0.81 dB (p90) from 4x, so the reference is not
converged by the harness's own rule. The harness now runs these rows to 40x (`LADDER_BY_SCENE`); that run is a GPU job.

## The arrival share in refracting scenes: Bellhop's automatic step (sonar-nye6)

`flank_12km_summer_profile` (clusters 0.215), `flank_12km_ocean_front_wind` (0.743), `flank_12km_ocean_front` (0.742)
and `flank_env_deep_silt_1000m` (0.751) met the target and grid gates but not the 95 % arrival share. Cause, measured
(this machine, 2026-12-09; 40 random wet nodes; the exact reference is the closed form of the water, sim/refraction.py
`solve`, via tests/python/test_own_rays_vs_bellhop.py `_closed_form_cluster_share`): Bellhop's arrival DELAYS with its
automatic step are tens of microseconds off (own minus Bellhop median 35 us, p95 57 us on the summer profile) while
its levels agree (p50 0.05 dB); the gate's delay tolerance is a tenth of a period, 20 us at 5 kHz. Not the matching
rule and not our tracer: ours matches the exact arrivals as well as Bellhop at a fixed step does.

| Scene (Bellhop beams) | ours vs exact | Bellhop automatic vs exact | Bellhop fixed STEP vs exact | own vs Bellhop clusters, automatic -> fixed |
| --- | --- | --- | --- | --- |
| `flank_12km_summer_profile` (26402) | 98.6 % | 27.1 % | 98.8 % (2 m; 0.5 m: 98.6 %) | 0.215 -> 0.989 (delay p50 34.7 -> 1.0 us) |
| `flank_env_deep_silt_1000m` (automatic count) | 100.0 % | 75.4 % | 100.0 % (5 m) | 0.751 -> 0.998 |
| `flank_12km_ocean_front_wind` (8040), the four bearing sections | 99.3 % (local water) | 99.1 % (local water) | 99.3 % | 0 and 90 deg 0.744 / 0.745 -> 0.997 / 0.997; 180 and 270 deg 0.983 / 0.992 -> 0.994 / 0.996 |

The fix is in the reference settings, not in the gate: `tools/own_rays_vs_bellhop.py` `BELLHOP_STEP_BY_SCENE` gives
Bellhop a fixed STEP on these scenes (2 m; 5 m for the 1000 m deep silt), applied by `build` to every Bellhop provider
of the scene, so the gate test (`test_gate_against_converged_bellhop`) uses it too. The gate's definition is unchanged.
The committed table (`docs/own_rays_vs_bellhop.json`) still holds the automatic-step rows until the harness is run
again (a GPU job).

## Shared with own_rays3d

Signatures kept stable for the 3-D tracer (`own_rays3d.py`, agent `rays3d`), all in `python/gpusonar/sim/own_rays.py`:

- `profile_curve(z, c, kind, zq)`: c at depths for kind 'C', 'N', 'S', 'P'; `resample_profile(z, c, kind, subdivide=None)`;
  `spline_second_derivatives(z, c)`; `pchip_slopes(z, c)`; `SSP_SUBDIVIDE`; since sonar-nye6
  `cubic_profile_coefficients(z, c, kind)` (the S / P cubic's slope, second and third derivative per knot interval and
  its interior extremes), `curved_step(med)`, `Medium.curved`, `Medium.czz(z, j)`.
- `check_source_pattern(pattern, angles=None)`, `pattern_gain(pattern, launch_rad)`.
- `lloyd_mirror_factor(launch_rad, frequency, source_depth, c_source)`, `tl_from_arrivals(arr, mode, c_source)`,
  `TL_MODES`.
- `BottomTable(env, frequency)` (now with `__call__(grazing, r=None)` for range-dependent geoacoustics and `.top`),
  `TopTable(env, frequency)` (None for a vacuum surface), `CONSTRUCTIONS` (pair, hat, gaussian, cerveny),
  `line_source_k(frequency, c_source)`, `trace(..., plane_wave=False)` (the second p-q solution `q1`, `p1`, `n_branch`).
- `bellhop.attenuation_db_per_wavelength(value, units, speed, frequency=None)`, `bellhop.SURFACES`,
  `bellhop.BOTTOM_BOUNDARIES`, `bellhop.ATTENUATION_UNITS`.
- `bellhop.run_bellhop_tl(env, frequency, source_depth, rd, rr, run_type, n_beams, angles, executable, source_pattern)`
  (with `volume_attenuation` and `env_edit`) and `bellhop.read_shade_2d(path)` for the oracle.

## What runs on which engine

The trace (all options, including the surface tables, range-dependent geoacoustics, the n2-linear profile as fine
layers, the spline and PCHIP profiles as cubics (sonar-nye6: the tables carry `am`, `bm`; C++ `Medium::curved`) and the
plane-wave p-q solution) runs on both engines, held equal to 1e-9 relative
(`test_own_rays_boundaries.py::test_the_cpp_engine_equals_numpy_on_the_new_options`). Since wave 10 (sonar-pygu, the owner, 2026-12-09: "make it all faster and equivalent between cpp and
python") the whole arrival assembly of a C++ trace runs in C++ (`libs/sim/src/own_rays.cpp` `assemble`): the image beams
at the surface and the bed, the hat, Gaussian and paraxial (Cerveny) sums with OpenMP over ranges, the pair
construction, the opt-in `own_delay: full` term and `_pack`'s node ordering. NumPy stays the reference; held by
`tests/python/test_own_rays_cpp_assembly.py` at 1e-9 relative in amplitude and 1e-10 s in delay, node by node and
arrival by arrival (measured: hat and Gaussian 5.6e-12, paraxial 2.5e-11, pair bit for bit, 3.1e-16 with a source
pattern). On the 41 `eigenray` scenes the tool list finds, the C++ assembly against the NumPy assembly of the same C++
trace: the same arrival counts and bounce counts on every node, largest relative amplitude difference 2.23e-10
(`flank_env_deep_silt_1000m`), largest delay difference 7.1e-15 s (the previous C++ hat sums: 2.2e-10 on the 35 scenes).
`GPUSONAR_OWN_HAT_NUMPY=1` selects the NumPy assembly for every construction.

One bearing sector is one C++ call (`sim_own_rays_sectors`: trace and assembly, `OwnRaysProvider.arrivals_for`), and many
sectors are one call with OpenMP over the sectors (`own_rays.prefetch_arrivals`, `sector_arrivals_batch`; the loops
inside a sector then run on its thread): the eigenray tier's sector loop over a 3-D bathymetry or ocean
(`BellhopProvider.eigenrays` calls `prefetch_sectors` with every sector it needs) and reverberation over relief
(`reverb_relief.directional_power`, `PREFETCH_SECTORS` = 8 bearings a call). Batched and one by one give the same
arrivals, eigenrays and reverberation power bit for bit (the same code runs each sector alone; tests in the same file).
Still NumPy: the medium and bottom tables (`Medium`, `BottomTable`), the profile resampling, the cut of the packed
columns into the `Arrivals` lists (plain slicing, a third of `np.split`'s time) and the TL accumulation. A CUDA version
would pay only for the beam sums of very large grids; not built.

Timing, one ping, `tools/sim_stage_timing.py --pings 1 --engine cpp`, the host backend, before (the merge of the
previous package with `pkg/w10-int`, bf343ed) and after on this shared 4-core machine (other agents running; ours,
2026-12-09). The record of every scene is the same bit for bit before and after (the same SHA-256 of the samples).

| Scene | threads | wall before -> after (s) | the tracer's part before -> after (s) |
| --- | --- | --- | --- |
| `flank_target_1km_realenv` (relief twin, 394 sectors) | 1 | 244.8 -> 179.6 | reverberation set-up 227.2 -> 162.3 (of which trace and assembly 120.6, the `Arrivals` cut 1.2) |
| `flank_target_1km_realenv` | 4 | 144.5 -> 112.6 | 139.4 -> 107.2 (trace and assembly 60.1) |
| `flank_seamount_3d_opening_nx2d` | 1 | 6.86 -> 6.18 | paths 4.17 -> 2.42 |
| `flank_seamount_3d_opening_nx2d` | 4 | 6.60 -> 7.61 | paths 2.65 -> 2.18 (the wall rose in the receiver-noise stage, 3.39 -> 4.46 s, not touched here: machine load) |
| `flank_12km` | 1 | 151.7 -> 143.5 | paths 5.04 -> 4.88 (the ping is echo synthesis, 138 -> 132 s, not the tracer) |
| `flank_12km` | 4 | 80.7 -> 75.5 | paths 4.21 -> 3.87 |

What remains in the relief twin's reverberation set-up after this (one core): the C++ traces themselves, 120.6 s
(394 sectors, about 0.3 s each); `reverb_bistatic.ComponentSum.add` and the rest of the `directional_power` loop, about
37 s (agent `cpp`'s); the eigenray lookups 3.0 s.
