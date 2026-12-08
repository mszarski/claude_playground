# Our own 2-D tracer against Bellhop's options (sonar-pygu)

What the 2-D program Bellhop offers, option by option, and what our clean-room tracer (`python/gpusonar/sim/own_rays.py`,
the `eigenray` tier's default `paths: own`) does with each. The option list is taken from Bellhop's public
documentation only: the Acoustics Toolbox pages `doc/bellhop.htm`, `doc/EnvironmentalFile.htm`, `doc/ATI_BTY_File.htm`,
the BELLHOP manual (Porter, "The BELLHOP Manual and User's Guide: preliminary draft", HLS Research, 2019 revision) and
Peterson and Porter, HLS-2021-01 (the PCHIP report). No Bellhop, Bellhop3D, bellhopcxx or arlpy source was read; Bellhop
is run only as a separate program on the same input, as a black box (`bellhop.run_bellhop`, `bellhop.run_bellhop_tl`).
3-D (horizontal refraction) is out of scope (the owner, 2026-12-05); the 3-D tracer is agent `rays3d`'s
(`own_rays3d.py`), which imports the shared helpers listed at the end.

Count (this wave, the rows of the matrix below): 50 rows; **built 32** (24 before this package, 8 new: coherent,
incoherent and semicoherent TL, geometric Gaussian beams, the source pattern, n2-linear, spline and PCHIP profiles),
**different mechanism 9**, **refused loudly 3** (with a named error: a surface other than vacuum, the analytic profile,
range-dependent geoacoustics), **not built 5** (no user option exists in ours, so nothing can be silently ignored: line
source, Cerveny beams, other attenuation units, rigid / vacuum bottom options, the precalculated coefficient), **out of
scope 1** (3-D). Status words for sources: confirmed (read in the source),
via secondary, ours, unconfirmed (docs/REFERENCES.md).

## What is not built or weak, first

| Bellhop option | Ours | Why / what would be needed |
| --- | --- | --- |
| Line source ('X', Cartesian spreading) | not built | the 2-D line-source normalisation Bellhop uses is not documented; a black-box fit against `RunType(4:4)='X'` would fix it. No shipped scene needs it |
| Cerveny / paraxial Gaussian beams ('R', 'C', 'S' beam letters named in the manual as other beam types) | not built | the manual names them but describes neither the complex initial conditions nor the width choice; Cerveny (2001) would ground them |
| Beam shift (RunType beam-shift letter) | not built | the documentation names no formula; the Goos-Haenchen beam displacement in Brekhovskikh's form would ground it |
| Rigid surface ('R' top), acousto-elastic top ('A'), top reflection file ('.trc') | refused loudly (`OceanEnvironment` refuses any surface other than vacuum) | the image of a beam in a rigid surface is the coefficient +1 (trivial); a `.trc` table as the bottom's `BottomTable`. No shipped scene has anything but a pressure-release surface |
| Range-dependent geoacoustics ('LL' long-format `.bty`) | refused loudly (`geoacoustics_by_range`) | one `BottomTable` per bed segment in NumPy and the C++ tracer (whose bottom table is one table today); how Bellhop treats a coefficient between two points is not documented (a black-box test would decide) |
| Curvilinear boundaries ('C' in `.bty` / `.ati`) | different mechanism: `own_bed: smooth` (a Catmull-Rom curve through the points held as short segments) | Bellhop's documented behaviour (linear steps, the reflected angle from a higher-order fit) is not reproduced; ours is smooth in both |
| PCHIP ('P') on a sharp 4-knot profile | built, NOT at parity there | Bellhop 'P' agrees with ours to -0.01 dB median / 0.12 dB p90 on a 3-knot profile, but on the summer-mud profile ours is -0.68 / 2.80 dB off (scipy's Fritsch-Butland variant -0.07 / 1.22 dB): Bellhop's PCHIP differs from the report's algorithm as we read it; cause not found |
| Analytic profile ('A') | refused loudly (`OceanEnvironment`) | Bellhop's 'A' is a user-recompiled subroutine; a tabulated profile through `S` / `P` is the substitute |
| Volume attenuation added to the field ('T' Thorp, 'F' Francois-Garrison, 'B' biological layers) | different mechanism: the simulator's kernel applies the run's absorption model to every path (as for Bellhop's arrivals, whose `.env` the tier writes without it); `transmission_loss` does not add it | a `volume_attenuation` option on the TL tool (path length about c times the delay) checked against Bellhop's 'T' |
| Attenuation units other than dB/wavelength ('N', 'F', 'M', 'm', 'Q', 'L') | not built (bottoms are dB/wavelength: `OceanEnvironment`) | unit conversions only (JKPS ch. 1); no shipped bottom uses another unit |
| Grain-size bottom ('G') | different mechanism: `sediment` names in configs/sediments.yaml | |
| Gaussian beams: shadow-zone and caustic accuracy | built; 0.2 dB quieter than the exact waveguide (Bellhop's 'CB' 0.22 dB) | see "Gaussian beams" below |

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
| Cerveny / paraxial ('R', 'C', 'S' beam letters) | not built | | | |
| Pair construction (no Bellhop option) | ours, kept for comparison: `own_construction: pair` | `arrivals(construction="pair")` | | |

### Source (OPTION(3:4))

| Bellhop | Ours | Where | Validated against | Agreement |
| --- | --- | --- | --- | --- |
| '*' source beam pattern file `.sbp` (angle deg, level dB) | **yes (new)**: `own_source_pattern: [[deg, dB], ...]`; arrivals and TL | `check_source_pattern`, `pattern_gain` | exact per-arrival scaling; Bellhop with the same `.sbp` | exact to 1e-12 relative; Bellhop incoherent range-averaged +0.23 dB median, p90 0.27 dB (how Bellhop interpolates between rows is not documented; ours is linear in dB) |
| 'O' omnidirectional (default) | yes (default) | | | |
| 'R' point source (cylindrical) | yes (the only one) | | | |
| 'X' line source (Cartesian) | not built | | | |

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
| 'P' PCHIP | **yes (new)**, Peterson and Porter (HLS-2021-01) Sec. IV (confirmed, read) | `pchip_slopes` | monotone data stay monotone; Bellhop 'P' | 3-knot profile: -0.012 dB, p90 0.12 dB; summer mud: NOT at parity (above) |
| 'Q' quadrilateral (range-dependent) | yes | `Medium` (bilinear sections) | Bellhop | the parity gate |
| 'A' analytic | refused loudly | `OceanEnvironment` | | |
| 'H' hexahedral (3-D) | out of scope here (`rays3d`) | | | |

### Boundaries

| Bellhop | Ours | Where | Validated against | Agreement |
| --- | --- | --- | --- | --- |
| Top 'V' vacuum | yes (the only one) | `_events` (coefficient -1) | Lloyd mirror | `test_lloyd_mirror_at_shallow_receivers_with_hat_beams` |
| Top 'R' rigid, 'A' acousto-elastic, 'F' `.trc` file | refused loudly | `OceanEnvironment.__post_init__` | | |
| Bottom 'V' vacuum, 'R' rigid | not built as options (a half-space of the right impedance approximates them) | | | |
| Bottom 'A' acousto-elastic half-space (fluid or with shear) | yes | `BottomTable` (`rayleigh_reflection`) | image method; Bellhop | `test_own_rays.py`; `flank_elastic_layered_bottom` meets the gate |
| Bottom 'F' `.brc` reflection-coefficient file | different mechanism: `layers` / `brc` tabulate `layered_reflection` into the same table | `BottomTable` | Bellhop with the `.brc` the tier writes | the parity gate |
| Bottom 'P' precalculated internal coefficient | not built (KRAKENC / SCOOTER only per the documentation) | | | |
| Bottom 'G' grain size | different mechanism (`sediment` names) | | | |
| Interfacial roughness SIGMA | different mechanism: the eigenray tier's wind-speed coherent loss per surface bounce (`wind_speed`) | `BellhopProvider.eigenrays` | | `test_wind_speed_acts_on_surface_bounces_as_on_the_bellhop_tier`; the documentation says Bellhop ignores SIGMA |
| Bathymetry `.bty` 'L' piecewise linear | yes | `Medium` | image of a sloping plane; Bellhop; PyRAM | `test_one_reflection_off_a_sloping_bed_against_its_image`; relief gate against PyRAM (D-361) |
| Altimetry `.ati` 'L' | yes | `Medium` | Bellhop | the parity gate; the swell case of the walkthrough |
| 'C' curvilinear | different mechanism (`own_bed: smooth`, bed only) | `smooth_profile` | PyRAM | docs/tasks/OWN_RAYS.md |
| 'LL' range-dependent geoacoustics | refused loudly | `Medium` | | |

### Attenuation (TOPOPT(3:4))

| Bellhop | Ours | Where | Validated against | Agreement |
| --- | --- | --- | --- | --- |
| 'W' dB / wavelength (bottom) | yes | `BottomTable` | | |
| 'N', 'F', 'M', 'm', 'Q', 'L' units | not built | | | |
| 'T' Thorp, 'F' Francois-Garrison, 'B' biological added volume attenuation | different mechanism: the simulator's kernel applies the run's absorption model to every path; the TL tool leaves it out | `sim/waveform.py` `_absorption` | | |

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

The beam is the ray tube's energy spread as a unit-area Gaussian of width sigma = max(tube width, sqrt(lambda r / pi)) (the
Fresnel zone at the receiver; ours, after Porter and Bucker 1987 via secondary; `_gauss_arrivals`). Measured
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

WALKTHROUGH_NUMBERS

## New-physics twins of shipped scenes

| Scenario | Base | The one option | Target level, twin minus base (one-way, incoherent) |
| --- | --- | --- | --- |
| `flank_12km_gaussbeam` | `flank_12km` | `own_construction: gaussian` | -0.16 dB |
| `flank_12km_txpattern` | `flank_12km` | `own_source_pattern` (illustrative) | -1.22 dB |
| `flank_env_summer_mud_60m_spline` | `flank_env_summer_mud_60m` | `environment.ssp_interpolation: S` | -11.82 dB |

Held by `tests/python/test_own_rays_twins.py`. They are not in the Bellhop parity gate (a twin's option is judged by its
own tests; `test_own_rays_vs_bellhop.py` `_new_physics_twin`).

SNR_NUMBERS

## Shared with own_rays3d

Signatures kept stable for the 3-D tracer (`own_rays3d.py`, agent `rays3d`), all in `python/gpusonar/sim/own_rays.py`:

- `profile_curve(z, c, kind, zq)`: c at depths for kind 'C', 'N', 'S', 'P'; `resample_profile(z, c, kind, subdivide=None)`;
  `spline_second_derivatives(z, c)`; `pchip_slopes(z, c)`; `SSP_SUBDIVIDE`.
- `check_source_pattern(pattern, angles=None)`, `pattern_gain(pattern, launch_rad)`.
- `lloyd_mirror_factor(launch_rad, frequency, source_depth, c_source)`, `tl_from_arrivals(arr, mode, c_source)`,
  `TL_MODES`.
- `BottomTable(env, frequency)` (unchanged), `CONSTRUCTIONS`.
- `bellhop.run_bellhop_tl(env, frequency, source_depth, rd, rr, run_type, n_beams, angles, executable, source_pattern)`
  and `bellhop.read_shade_2d(path)` for the oracle.
