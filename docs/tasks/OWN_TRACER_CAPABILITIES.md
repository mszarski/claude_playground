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
| PCHIP ('P') | built (HLS-2021-01 Sec. IV, confirmed), NOT at parity on a sharp 4-knot profile, and it warns when selected | -0.01 dB / 0.12 dB p90 against Bellhop 'P' on a 3-knot profile, but -0.68 dB / 2.80 dB on the summer-mud profile (scipy's Fritsch-Butland PCHIP: -0.07 / 1.22 dB); cause not found |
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
| 'N' n2-linear | **yes (new)** | `profile_curve`, `resample_profile` (32 c-linear layers a knot interval, `SSP_SUBDIVIDE`) | the exact parabolas of 1 / c^2 linear in z (ours, derived); Bellhop 'N' | 0.48 m and 5.4e-5 s at 20 km (0.062 m, 6.8e-6 s at 128 layers); Bellhop incoherent median -0.007 dB, p90 0.16 dB |
| 'S' cubic spline | **yes (new)**, not-a-knot ends | `spline_second_derivatives` | the analytic Munk profile's ray integrals (quadrature); Bellhop 'S' | loops within 0.85 m and turning depths 0.006 m over 3 to 12 deg (c-linear: 100.5 m, 3.8 m); Bellhop median -0.07 dB, p90 0.71 dB (the natural spline was -3.60 dB: the end condition was chosen against Bellhop as a black box) |
| 'P' PCHIP | **yes (new)**, Peterson and Porter (HLS-2021-01) Sec. IV (confirmed, read); warns when selected | `pchip_slopes` | monotone data stay monotone; Bellhop 'P' | 3-knot profile: -0.012 dB, p90 0.12 dB; summer mud: NOT at parity (above) |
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
| `flank_env_summer_mud_60m_spline` | `flank_env_summer_mud_60m` | `environment.ssp_interpolation: S` | -11.82 dB |

Held by `tests/python/test_own_rays_twins.py`. They are not in the Bellhop parity gate (a twin's option is judged by its
own tests; `test_own_rays_vs_bellhop.py` `_new_physics_twin`).

Detection SNR on a reduced run (2 pings, one row, `tools/flank_12km_study.py`'s `measure`, the C++ chain; ours,
sonar-pygu): `flank_12km` 26.53 dB median (27.03, 26.03), `flank_12km_gaussbeam` 26.42 dB (-0.11 dB), `flank_12km_txpattern`
25.90 dB (-0.62 dB); all detected on 2 of 2 pings. Seven minutes a scene on one core.

## Shared with own_rays3d

Signatures kept stable for the 3-D tracer (`own_rays3d.py`, agent `rays3d`), all in `python/gpusonar/sim/own_rays.py`:

- `profile_curve(z, c, kind, zq)`: c at depths for kind 'C', 'N', 'S', 'P'; `resample_profile(z, c, kind, subdivide=None)`;
  `spline_second_derivatives(z, c)`; `pchip_slopes(z, c)`; `SSP_SUBDIVIDE`.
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

The trace (all options, including the surface tables, range-dependent geoacoustics, the n2-linear / spline / PCHIP
profiles as fine layers and the plane-wave p-q solution) runs on both engines, held equal to 1e-9 relative
(`test_own_rays_boundaries.py::test_the_cpp_engine_equals_numpy_on_the_new_options`). The Gaussian-beam sums run in C++
with OpenMP over ranges when the trace came from the C++ engine (`gauss_beams`), equal to NumPy to 1e-9. The default hat construction's sums also run in C++ (the same function, hat
mode), the default on the C++ engine since the owner's decision of 2026-12-09 (bit for bit not required): equal to
NumPy, the reference, to 5.6e-12 relative (held at 1e-9); `GPUSONAR_OWN_HAT_NUMPY=1` selects the NumPy sums. Still NumPy on both engines: the pair and paraxial
(Cerveny) constructions, the image-beam set-up, `_pack`, the TL accumulation (vectorised with bincounts), the profile
resampling and the table set-up. Not built: a batched entry point tracing many bearing sectors in one call. A CUDA version would pay only for
the beam sums of very large grids; not built.
