# Task: our own 3-D ray tracer for the `eigenray3d` tier (`sonar-0r95`)

The owner deferred full 3-D on 2026-12-05 "unless a concrete scene requires it", asked for it to be built in parallel on
2026-12-08, then: "make sure 3d and 2d support all the features of bellhop at least" and "make sure everything that is in
python is in cpp, and make sure everything is accelerated where possible". This is the step D-350 / D-361 took in 2-D: a
clean-room tracer so that the `eigenray3d` tier no longer needs the GPL program. It is **opt-in**
(`propagation.paths: own3d`); Bellhop3D stays the tier's default and the credibility oracle until the owner switches it.
No shipped record moves. Status words are those of `docs/REFERENCES.md` (confirmed, via secondary, ours, unconfirmed).

Clean room: no Bellhop, Bellhop3D, bellhopcxx, Acoustics Toolbox or arlpy source was read. Bellhop3D is run only as a
separate program through our wrapper `python/gpusonar/sim/bellhop3d.py`, which writes its public input files and reads
its printed outputs. Documentation prose read: Porter, *BELLHOP3D User Guide* (HLS, 2024) and *The BELLHOP Manual and
User's Guide: Preliminary Draft* (HLS, 2011); papers read: Porter (2019) and Buckingham (1987) (reading notes
`docs/references/porter_2019_beam_tracing.md`, `docs/references/buckingham_1987_wedge.md`; the owner's copies, not in
the repository).

## 0. Answer first

**Not built or weak (read first).**

- **Cerveny (paraxial, complex) beams in 3-D are not built**: they need two more paraxial rays (source-position
  perturbations), complex P, Q with the branch of det Q tracked, and a 3-D point-source normalisation that Porter (2019)
  does not print; not done in this package (the 2-D tracer has them, sonar-pygu). No key: nothing to refuse.
- **No CUDA version.** The C++ engine (`libs/sim/src/own_rays3d.cpp`, OpenMP over the fan) traces; the eigenray
  constructions stay in NumPy (about 1 s). Measured (flank_seamount_3d's geometry, 129,000 rays to 4 km): NumPy 47.7 s,
  C++ one thread 7.9 s; four threads 8.2 s on this shared machine at a load average of 4.4 to 5.4 on 4 cores (the
  OpenMP speed-up was not measurable here).
- **Not compared with Bellhop3D**: the 3-D altimetry, the bottom type per (x, y) and the 3-D sound-speed grid (our
  wrapper writes neither Bellhop3D's `.ati` nor its long `.bty` nor its `.ssp`, and the guide does not state the
  matrix orders); each is validated analytically (section 4). `ssp_interpolation` S and P come with the 2-D tracer's
  `resample_profile` (sonar-pygu) once both branches are merged; until then they are refused here. Water that changes
  with range as `ssp_range` stays refused (use the 3-D grid). Point caustics are counted as none (section 2.4).
- **Gaussian beams near boundaries at short range**: 0.75 dB off the exact field three water depths out (0.06 dB beyond
  seven); the triangle and hat constructions are within 0.011 dB there.
- **Against Bellhop3D, levels agree to 0.01 to 0.16 dB except the canyon (+2.76 dB) and the sill (−0.67 dB)**, the two
  scenes where Bellhop3D's own arrivals miss its TL run by 10.4 and 3.3 dB (its provider rescales them); our levels need no
  rescaling. Coherent sums differ by up to 3.1 dB on the 1° bank: there our delays are within 2.3e-8 s of the exact
  image delays and Bellhop3D's arrivals are 28 to 41 µs off (median), so the difference is Bellhop3D's (section 5).
- The semi-coherent weight (2 sin² of the Lloyd-mirror phase) is ours: against Bellhop3D's `'S'` run on the wedge it is
  within ±0.6 dB, not closer (section 5.2); Bellhop3D's form is not printed in its documentation.
- Reverberation over relief through this provider was not measured. The 3-D sound-speed grid was not compared with
  Bellhop3D's `'H'` option: the guide does not state the order of the speed matrix in its `.ssp` file.

**Built** (`python/gpusonar/sim/own_rays3d.py`, NumPy, and `libs/sim/src/own_rays3d.cpp`, C++ with OpenMP, held equal
crossing by crossing within 1e-9): Cartesian ray equations in c(x, y, z) (a c-linear profile, an
opt-in constant horizontal gradient, or an opt-in trilinear 3-D grid); reflection off a 3-D bed (normal from the
bathymetry's gradient, curvature from its Hessian) and the flat pressure-release surface; Cartesian paraxial rays for the
tube, the caustic count and the wavefront curvature; three constructions of the field from one fan (triangles of
neighbouring rays, geometric hat beams, geometric Gaussian beams); N × 2-D through the same machinery; TL on a
bearing × depth × range grid (coherent, incoherent, semi-coherent); a source beam pattern; a shaped sea surface
(3-D altimetry), a surface reflection table, a bottom type per (x, y); n2-linear profiles; `OwnRays3DProvider`, the
tier's provider with `paths: own3d`; `tools/own_rays3d_vs_bellhop3d.py`.

**Validated without any external program** (section 4): it reduces to the 2-D own tracer where nothing varies across the
bearing (0.0000 dB, 0.000 deg), and its N × 2-D mode equals the 2-D tracer on every bearing of a sloping bed (the same
arrival set, 0.02 dB); it reproduces the exact image solution of an ideal wedge (234 paths, 3e-7 s, 0.07 dB), the
along-apex invariant and the one-bounce out-of-plane turn exactly, the circular rays of a horizontal sound-speed gradient
(through the profile medium and through the 3-D grid), and Buckingham's (1987) perfect-wedge mode coefficient (eq. (30))
within 0.2 to 4 % from 1 km along the apex, with each mode falling into its across-slope shadow.

## 1. Where it sits

`propagation.paths` on `fidelity: eigenray3d` picks the eigenray maker: `bellhop3d` (default) or `own3d`
(`make_eigenray3d_provider`). `OwnRays3DProvider` subclasses `Bellhop3DProvider` and replaces only its `_trace` (the run on
the nodes asked for). Everything after the eigenrays at the nodes is the Bellhop3D provider's own code: the nodes
(`bearing_step`, `range_step`, `depth_step`), the arrival floor and cap (D-105), the wind's loss per surface bounce, the
first-order delay correction from a node to its point, `batched_eigenrays`. There is no second (TL) run and no
per-receiver rescaling. The record names the maker (`own3d_numpy` in place of `bellhop3d`). `transmission_loss(source,
bearings, depths, ranges, kind, mode)` gives TL fields, in 3-D or N × 2-D from one provider. Keys: section 7.

## 2. Physics (sources and status)

### 2.1 Ray equations

Cartesian x north, y east, z down; arclength s; slowness vector p with |p| = 1 / c:

dx/ds = c p,  dp/ds = −∇c / c²,  dτ/ds = 1 / c,

with p(0) = (cos α cos β, cos α sin β, sin α) / c(0): Porter (2019) eqs. (24)–(29), **confirmed** (p. 2021); Jensen et al.
ch. 3 (via secondary). Integrated by RK4 with |p| renormalised; exact single steps in homogeneous water. Media (ours as
models): a c-linear profile plus an opt-in constant horizontal gradient; or a 3-D grid, trilinear in each brick, which is
the hexahedral interpolation the Bellhop3D user guide describes for its `'H'` option (section III.C, **confirmed**: c
linear in depth at the corners, then bilinear in x and y). Steps land on every interface (profile layers, grid faces), on
the surface and on the bed (Illinois on the step length, as `own_rays.py`).

### 2.2 Amplitude: the ray tube

Energy in a ray tube is conserved (ours; the 3-D form of `own_rays.py`'s rule):
|A|² = (c_r / c_s) cos α_s dα dβ / dA⊥. In free space |A| = 1 / s, as Porter (2019) eq. (60) ff. for his A(s) (eq. (59);
**confirmed**; his b(m, n) carries the same |cos α| factor, eq. (58)).

- **Paraxial rays (`drt`)**: the ray equations differentiated with respect to the launch angles, in Cartesian form,
  d(δx)/ds = (∇c · δx) p + c δp, d(δp)/ds = −H δx / c² + 2 (∇c · δx) ∇c / c³ (ours, by differentiation). They are the
  Cartesian form of the dynamic ray equations dq/ds = c p, dp/ds = −C q / c² of Porter (2019) eq. (33) with the geometric
  initial conditions of his eq. (55) (q = 0, p = the unit perturbations in declination and azimuth; **confirmed**, p.
  2022 and 2024); the ray-centred 2 × 2 Q is the projection of (δx_α, δx_β) normal to the ray. J = t · (δx_β × δx_α) is
  det Q per dα dβ; in free space s² cos α.
- **Triangles (`fd`, the default of the triangle construction)**: dA⊥ from the triangle of the three neighbouring rays
  on the receiver screen times the obliquity |t · r̂|; energy is conserved triangle by triangle, whatever the bed.

### 2.3 Boundaries and interfaces for the paraxial rays (ours)

The neighbouring ray meets the surface a parameter δs = −(n · δx) / (n · t) later, at δx_h = δx + t δs; it is reflected
by the normal at its own point, n + δn, δn = (∂n/∂x) δx_h:
δp_h' = δp_i − 2 (δp_i · n) n − 2 (p · δn) n − 2 (p · n) δn, δp_i = δp + ∇u δs (u = 1 / c), then carried back by δs:
δx' = δx_h − t' δs, δp' = δp_h' − ∇u δs. For the bed z = D(x, y), n = (D_x, D_y, −1) / L and δn = (δm − n (n · δm)) / L,
δm = (D_xx δx + D_xy δy, D_xy δx + D_yy δy, 0). Across an interface where ∇c jumps: δx continuous,
δp' = δp + (∇u_old − ∇u_new) δs. This is our Cartesian form of the curvature-jump conditions that Porter (2019) states in
ray-centred coordinates, eqs. (48)–(54) (after Popov and Pšenčík (1978), Červený and Pšenčík (1979): **confirmed** as
printed there, not opened at their sources); checked against the finite difference of neighbouring rays over a curved
bed to 4.4e-5 relative (section 4). A reflection is a mirror, so J changes sign at each; only sign changes between events
are caustics.

### 2.4 Caustic phase

Each sign change of J between events multiplies the arrival by +j (the −π/2 per caustic, the KMAH index of Porter (2019)
p. 2019 and 2022, **confirmed** as a concept; conjugated into the suite's exp(+iωt) as `own_rays.py` does). A point
caustic (both principal radii through zero in one step, non-generic) is counted as none instead of two.

### 2.5 Three constructions of the field (`construction`)

- **`triangle`** (default; ours): each ray's crossings of each receiver range's cylinder (outward and back, up to
  `own3d_crossings`) form, with their launch-grid neighbours of the same bounce history, triangles on the screen; a
  receiver inside one gives one arrival, interpolated barycentrically, its delay each corner's second-order delay
  τ_v + p · d + ½ dᵀ M d, M = [δp_α δp_β ∇u][δx_α δx_β t]⁻¹ (ours: the wavefront curvature; the second-order term matters:
  a corner is up to 44 m from the receiver at 5 km). Boundary images: a corner within its declination neighbours' depth
  spacing of the surface or the bed lends its mirror image across the boundary's tangent plane to the next or previous
  bounce history (own_rays.py's images in 3-D; the tangent-plane mirror is needed on a slope: a vertical mirror left
  delays 3e-4 s off at a receiver 18 m above a 6° bed).
- **`hat`**: geometric hat beams, the pyramid (1 − |a|)(1 − |b|) over the launch-angle offsets a, b (Porter (2019) eqs.
  (56)–(58), **confirmed**), the offsets found by projecting the receiver's offset along the ray onto the screen through
  the paraxial rays; our spacing on each side is the distance to that side's neighbour, so the weights sum to one on a
  refined fan.
- **`gaussian`**: geometric Gaussian beams, exp(−(a² + b²)/2) normalised by 2π (Porter (2019) eqs. (61)–(62),
  **confirmed**; we also divide by the mass inside the 4σ cut-off), with a minimum width of a wavelength (the guide's
  "stent", section II.C, **confirmed** as a rule; held here as a wavelength squared on the tube's cross-section, ours).
  Beams of one bounce history within a tenth of a period are joined into one arrival.

### 2.6 Boundaries

The bed's coefficient is `own_rays.BottomTable` (the suite's `rayleigh_reflection` / `layered_reflection`: fluid,
elastic or layered) at the grazing angle against the local normal; the surface is pressure-release (−1); the wind's loss
is the provider's. Volume absorption is applied by the kernel along the delay, as for every tier.

### 2.7 N × 2-D (`mode: nx2d`)

Each ray stays in the vertical plane of its launch azimuth: it turns by the in-plane part of ∇c (P ∇c, P = I − e eᵀ, e the
plane's normal) and reflects off the in-plane part of the bed's normal (the bed of that bearing's profile). The azimuthal
paraxial ray sees the turn of its own plane (de/dβ). The fan is traced on the receiver bearings and the arrivals are the
2-D "pair" construction in each plane (azimuthal tube R dβ). Ours; the same option as Bellhop3D's `'2'` (user guide
section III.A, **confirmed** as an option).

### 2.8 TL and source pattern

`field` / `transmission_loss`: "C" |Σ a e^(−jωτ)|, "I" (Σ |a|²)^½, "S" the incoherent sum with each arrival's intensity
weighted by the Lloyd-mirror pattern 2 sin²(k z_s sin α_s) (the semi-coherent option of the BELLHOP manual section 4.1:
"putting a Lloyd mirror pattern in for the source beam pattern, but throwing away the phase", **confirmed** as an option;
the weight is ours). `own3d_source_pattern`: a beam pattern in launch declination (angle, level dB) pairs, linear between
them (the manual's `.sbp`, section 4.2, **confirmed** as an option; interpolation ours).

## 3. Bellhop3D's features and ours (the owner, 2026-12-08: "all the features of bellhop at least")

From the BELLHOP3D user guide (2024), Porter (2019) and the BELLHOP manual (2011), documentation only.

| Bellhop3D option (source) | Ours | Where | Validated against, agreement |
| --- | --- | --- | --- |
| Full 3-D mode `'3'` (guide III.A) | yes | `trace3d(mode="3d")` | 2-D tracer, wedge images, gradient circles, Buckingham (1987): section 4 |
| N × 2-D mode `'2'` (guide III.A, III.E) | yes, the same machinery | `mode="nx2d"`, `own3d_mode`, `transmission_loss(mode=)` | 2-D tracer on every bearing of a 6° slope: the same arrival set, 0.02 dB, 1e-8 s |
| Ray trace `'R'` (guide III.E) | yes, polylines (no `.ray` file) | `trace3d(keep_paths=)` | used by the example's plan view |
| Eigenrays `'E'`, arrivals `'A'`/`'a'` (manual) | yes, per receiver (no file) | `arrivals3d` | images, Bellhop3D: section 5 |
| Coherent / incoherent / semi-coherent TL `'C'`/`'I'`/`'S'` on bearing × depth × range (guide III.G, IV.H) | yes | `field`, `transmission_loss`, provider `transmission_loss` | images (C, I: 0.003 / 0.011 dB); Bellhop3D wedge (I, S, C): section 5.2 |
| Cerveny (paraxial, complex) beams (guide II.A; Porter 2019 eqs. (35)-(38)) | **no** (no key) | | not built in this package: two more paraxial rays, complex P, Q with the branch of det Q, and a 3-D source normalisation not printed in Porter (2019); the 2-D tracer has them (sonar-pygu) |
| Geometric hat beams, ray-centred and Cartesian (guide II.A; Porter 2019 eqs. (56)–(58)) | yes (one coordinate-free form) | `construction="hat"` | images: 0.011 dB, 0.003 coherent |
| Geometric Gaussian beams with minimum width (guide II.C; Porter 2019 eqs. (61)–(62)) | yes | `construction="gaussian"` | free space 0.002 dB; images 0.06 dB beyond 7 water depths, 0.75 dB at 3 |
| Bathymetry `'R'` rectilinear grid, two triangles per rectangle (guide III.B) | different mechanism: the `bathymetry` description itself (analytic forms smooth; grids bilinear) | `Bed3D` | axisymmetric cone vs 2-D tracer: 0.05 dB |
| Bottom type per (x, y), long `.bty` `'RL'` (guide III.D) | yes: the type of the nearest node (ours; Bellhop3D's between-node rule is not stated) | `bottom_patches`, `own3d_bottom_patches`; C++ | all nodes of one type = that bottom (1e-12); a split bed: each one-bounce arrival has its bounce point's coefficient (0.029 dB); not against Bellhop3D (our wrapper writes no long `.bty`) |
| Altimetry in 3-D (guide III.B) | yes: a sim/bathymetry.py description of the surface's depth, reflection off the local facet with its curvature | `altimetry`, `own3d_altimetry`; C++ | a 6° surface over a level bed = the wedge's images (delay 1e-6 s, 0.25 dB bounds); C++ = NumPy over a surface ridge (1e-9); not against Bellhop3D (our wrapper writes no `.ati`) |
| SSP c-linear (guide III.C) | yes | `Medium3D` | 2-D tracer: 0.0000 dB |
| SSP n2-linear (guide III.C) | yes (0.5 m c-linear layers) | `ssp_interpolation: N` | parabolic rays in 1 / c² linear: 0.05 m, 2e-6 s |
| SSP cubic spline, PCHIP (guide III.C) | when merged with the 2-D tracer's `resample_profile` (one definition for both); refused until then | `resample` | the 2-D tracer's checks against Bellhop (sonar-pygu) |
| Hexahedral 3-D SSP `'H'` + `.ssp` (guide III.C) | yes, trilinear grid | `own3d_ssp_grid`, `GridMedium3D` | grid holding the profile = profile (4e-13); grid holding a linear gradient = circle arcs (1e-7 s); not against Bellhop3D (its matrix order unstated) |
| Source x, y, z arrays (guide III.D example) | one source a call; the provider caches per source position | `trace3d(source=)` | |
| Declination and azimuth fans (guide III.A) | yes | `angles`, `own3d_alpha`, `azimuth_span`, `own3d_beta` | |
| Source beam pattern `.sbp`, RunType third letter `'*'` (manual 4.2) | yes | `own3d_source_pattern` | −6 dB pattern scales every arrival exactly |
| Bottom half-space: fluid, acousto-elastic; reflection-coefficient file `.brc` (manual) | yes (`BottomTable`: fluid, elastic, layered `env.layers` / `brc`) | `own_rays.BottomTable` | as the 2-D tracer |
| Top reflection-coefficient file `.trc` | yes: (grazing, |R|, phase) rows, linear in the angle | `surface_reflection`, `own3d_surface_reflection`; C++ | |R| = 0.5, 180°: every arrival × 0.5^ns exactly (1e-12) |
| Step size, box (guide III.A) | yes | `own3d_step`, the box from the ranges | |
| Volume attenuation | as the tier: the kernel applies it along the delay | | |

## 4. Validation (no external program)

`tests/python/test_own_rays3d.py`. Expected values computed independently in the test unless a paper is named.

### 4.1 Table

| Check | Expected (source) | Got (ours) | Bound |
| --- | --- | --- | --- |
| level bed, 3-layer profile, `drt` vs 2-D `drt` | equal (N × 2-D exact; `own_rays.py`) | 0.0000 dB, 0.000 deg, all arrivals; delay 2.1e-6 s (the 2-D tracer's second-order delay term; ours 9e-8 s against 20× rays) | 0.001 dB, 0.1 deg, 3e-6 s |
| same, `fd` vs 2-D `pair` | equal | 0.0102 dB | 0.05 dB |
| radial cone-and-sill bed, `fd` vs 2-D `pair` | equal (axisymmetric) | median 0.0004 dB, max 0.05 dB, sums 0.07 dB, 7.5e-6 s | 0.01 / 0.2 / 0.15 dB, 1e-5 s |
| N × 2-D over a 6° slope, 3 bearings, vs the 2-D tracer on each bearing's profile | equal | same arrival set; 0.02 dB; 1e-8 s; in plane to 4e-10 rad | 0.05 dB, 3e-6 s |
| paraxial J vs neighbouring rays over a seamount (2–8 bounces, 68° out of plane) | equal (finite difference) | 4.4e-5 relative | 2e-4 |
| ideal 6° wedge, pressure release, ≤ 4 reflections | the image solution (exact for π/N) | 234 paths, 0 missed, 3e-7 s, 0.07 dB, 0.00 deg | 1e-6 s, 0.25 dB, 0.5 deg |
| p_y along the apex, refracting water | invariant | 1e-9 relative through 10+ bed bounces | 1e-9 |
| one bounce off the slope | atan(tan g sin 2α) (`bathymetry.out_of_plane_turn`, ours) | 1e-9 rad | 1e-9 rad |
| c = 1500 + 0.05 x: crossings | circle arcs (closed form in the test) | 2e-10 m, 4e-13 s, J 4e-7 | 1e-6 m, 1e-9 s, 1e-5 |
| same: eigenray delays | (1/|g|) acosh(1 + |g|² r² / (2 c_s c_r)) (Červený 2001, via secondary; held to 1e-12 s against the arc quadrature) | 3e-9 s | 1e-7 s |
| 3-D grid holding the profile; holding the linear gradient | the profile tracer; the acosh delays | 4e-13 relative; 1e-7 s | 1e-9; 1e-7 s |
| TL, pressure-release waveguide, 4 × 4 × 5 nodes, within 60° | image sum | I 0.011 dB, C 0.003 of p_inc (triangle) | 0.1 dB, 0.05 |
| hat / Gaussian on the same | image sum | hat 0.011 dB / 0.003; Gaussian 0.75 dB / 0.27 at 300 m, ≤ 0.06 dB / 0.03 from 700 m | 0.03 / 0.01; 1.0 / 0.35 |
| perfect wedge π/6, mode coefficients at z = 2 km | Buckingham (1987) eq. (30), **confirmed** p. 202 (the image sum projected the same way equals it to 2e-9) | mode 1 within 0.2 %; mode 2 past its shadow edge (eq. (37b): 1342 m) under a tenth of its peak | 2 %; 0.1 × peak |
| provider, level bed, points on nodes | image delays; 1 / R | 1.1e-6 s (coarse 121 × 31 fan); 0.1 dB | 5e-6 s; 0.1 dB |
| C++ engine vs NumPy, 6 cases (level, seamount, ridge, 3-D grid, N × 2-D wedge, shaped surface + table + patches) | equal | every crossing; counts exact; floats 1e-9 relative; fields 1e-8 | 1e-9 / 1e-8 |
| n2-linear profile | parabolic rays (closed form in the test) | within the bounds | 0.05 m, 2e-6 s |

### 4.2 Buckingham's perfect wedge, a sweep (ours, scratch script, not a test: 15 minutes)

Wedge angle π/6 with pressure-release surface and bed, k = 0.1 m⁻¹, source at r' = 600 m from the apex at angular depth
θ₀/3, receivers on the arc r = 300 m at 16 angular depths, 181 × 181 rays (declination ±70°). |I_μ| from our field
(projected by Buckingham's eq. (5a) and (28)) against his eq. (30); the image sum projected the same way equals eq. (30)
to all printed digits at every z. Mode 1's shadow edge (eq. (37b)) is at 2924 m, mode 2's at 1342 m.

| z (m) | mode 1 ours / eq. (30) | mode 2 ours / eq. (30) |
| --- | --- | --- |
| 500 | 1.36e-4 / 2.07e-4 (the ±70° fan misses the steepest images; ±89° in the test) | 1.48e-4 / 2.26e-4 |
| 1000 | 1.761e-4 / 1.760e-4 | 1.93e-4 / 1.94e-4 |
| 1500 | 1.211e-4 / 1.216e-4 | 7.36e-5 / 7.35e-5 |
| 2000 | 1.332e-4 / 1.335e-4 | 8.8e-6 / 8.3e-6 |
| 2500 | 1.288e-4 / 1.301e-4 | 3.4e-6 / 9.7e-7 |
| 3000 | 7.15e-5 / 7.45e-5 | 5.5e-6 / 1.4e-7 |
| 3500 | 3.77e-5 / 3.83e-5 | 8.5e-7 / 2.4e-8 |

Mode 1 is held within 4 % from 1 km out; mode 2 falls into its across-slope shadow as the paper's modal picture has it;
the tracer's floor in a mode's shadow is 2 to 3 % of that mode's peak (the triangles' interpolation error), where the
exact coefficient goes on falling.

A finding for the 2-D tracer (not changed here: `own_rays.py` belongs to another package this wave): its
`_paraxial_delay` keeps only the normal second-order term p n² / 2q, which leaves delays up to 2e-6 s off at 3 km with
121 rays in a refracting profile, where the full second-order term (section 2.5) gives 9e-8 s.

## 5. Against Bellhop3D (black box)

### 5.1 The six scenes

`tools/own_rays3d_vs_bellhop3d.py`, `docs/own_rays3d_vs_bellhop3d.json`; worst first. One-way level from the platform to
each target, own minus Bellhop3D (both as the tier keeps them: floor and cap); Bellhop3D as shipped (hat beams 241 × 181,
its arrivals merged and scaled to its own TL run); ours at the defaults (241 × 241 base fan, 129,000 rays). "Matched":
Bellhop3D's arrivals within 10 dB of its strongest against ours of the same bounce counts and nearest delay.

| Scene, target | Incoherent (dB) | Coherent (dB) | Strongest delay (s) | Arrivals ours / B3D | Matched within T/10 and 1 dB | Matched delay p50 (µs) | Matched level p50 (dB) | Seconds ours / B3D | B3D's own rescaling (dB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `flank_canyon_3d` target | +2.76 | +4.83 | 1.6e-04 | 23 / 10 | 0 % | 143.1 | 1.34 | 83 / 158 | 10.40 |
| `flank_ridge_3d` target | −0.67 | −1.14 | 5.0e-06 | 24 / 17 | 0 % | 45.6 | 7.91 | 68 / 163 | 3.28 |
| `flank_seamount_3d` target | −0.16 | +0.90 | 1.5e-06 | 12 / 5 | 67 % | 6.0 | 0.66 | 102 / 189 | 0.66 |
| `flank_seamount_3d_opening` target (first ping) | +0.05 | +0.25 | 2.2e-08 | 9 / 9 | 100 % | 1.3 | 0.08 | 79 / 71 | 0.11 |
| `flank_level_3d` north, broadside, south | −0.01 | −0.36 | 5.6e-07 | 37 / 37 | 100 % | 3.8 | 0.02 | 52 / 46 | 0.00 |
| `flank_bank_3d` north | −0.01 | +2.63 | 5.6e-07 | 40 / 40 | 40 % | 23.7 | 0.02 | 57 / 161 | 0.00 |
| `flank_bank_3d` broadside | −0.01 | −3.12 | 5.6e-07 | 40 / 40 | 41 % | 28.8 | 0.02 | 57 / 161 | 0.00 |
| `flank_bank_3d` south | −0.01 | −2.24 | 5.6e-07 | 40 / 40 | 26 % | 35.8 | 0.02 | 57 / 161 | 0.00 |

Reading it (ours):

- **Incoherent levels agree to 0.01 to 0.16 dB on four scenes** (level, bank, seamount, opening). On the canyon and the
  sill they differ by +2.76 and −0.67 dB; those are the two scenes where Bellhop3D's merged arrivals miss its own TL run by
  10.4 and 3.3 dB and its provider rescales them to it (`energy_correction_db`). Which is right there is open: no referee
  exists for the canyon's levels (a 3-D wave solution is not available here).
- **Delays: the bank is an exact wedge** (a 1° plane, π/180), so its image delays are exact. Ours are within 2.3e-8 s of
  them (max over 40 arrivals a target); Bellhop3D's merged arrivals are 28 to 41 µs off at the median and 84 µs at most
  (measured here with a scratch script). At 8 kHz that is a third of a period, which is why the coherent sums differ by
  2 to 3 dB on the bank while the incoherent ones agree to 0.01 dB. Bellhop3D's merge (`merge_arrivals`) averages the
  delays of the beam contributions it joins.
- Times: ours 52 to 102 s (NumPy, one core) against Bellhop3D's 46 to 189 s for its two runs.

### 5.2 The wedge, Bellhop3D's 3-D and N × 2-D modes

`tools/own_rays3d_vs_bellhop3d.py --wedge`, `docs/own_rays3d_vs_bellhop3d_wedge.json` (ours, illustrative: slope 0.05
shoaling to the north, 200 m deep at the source, source 100 m deep, sand 1600 m/s, 1.8, 0.5 dB/λ, 1 kHz; receivers 30 m
deep on bearings 80, 90 and 100° (along the slope and 10° either side), 1 to 6 km; Bellhop3D hat beams 481 × 241; ours
241 × 241). Own minus Bellhop3D, dB, 18 receivers:

| Quantity | Worst | Spread |
| --- | --- | --- |
| Incoherent, 3-D mode (`'I'` run) | −0.02 | −0.02 to +0.01 |
| Incoherent, N × 2-D mode (ours: the 2-D tracer on each bearing's profile) | 0.00 | within 0.005 |
| Horizontal refraction, 3-D minus N × 2-D | ours +0.05 at 6 km; Bellhop3D's +0.06 | both 0.00 to 0.06, the same trend |
| Semi-coherent (`'S'`) | +0.59 / −0.59 | −0.59 to +0.56 (our Lloyd-mirror weight is ours; Bellhop3D's form is not printed in its documentation) |
| Coherent (`'C'`) | −1.51 (in an interference null) | −0.89 to +0.76 elsewhere |

Times: ours 81 s (NumPy); Bellhop3D 158 s (`'I'`, 3-D), 2.6 s (N × 2-D), 154 s (`'S'`), 191 s (`'C'`). On this gentle
slope (2.9°, 1 kHz, 6 km) the horizontal refraction is only 0.05 dB, and both programs say so; the scenes where it matters
are the canyon and the seamount (`docs/tasks/PROPAGATION_3D.md` section 0).

## 6. Not built, and follow-ups

- **CUDA**: the C++ tracer is a per-ray state machine (22 doubles a ray, no allocation but the crossing records), so a
  CUDA kernel is one thread a ray with the medium, bed and tables in device memory and the crossings written to a
  pre-sized buffer (count pass, then fill); the constructions would need a sort by bounce history on the device. Not
  built: the CPU port was the owner's first ask and no GPU is on this machine.
- Cerveny beams in 3-D (section 0).
- Making `own3d` the tier's default: the owner's decision, with before → after on the six scenes (section 5.1).
- Black-box comparisons with Bellhop3D of the altimetry, the per-(x, y) bottom and the 3-D grid need the wrapper to
  write `.ati`, the long `.bty` and `.ssp`, whose layouts the guide gives only partly.
- The `'H'` comparison with Bellhop3D needs the `.ssp` matrix order, which the guide does not state.
- Reverberation over relief through this provider (`reverb_relief.py`) was not measured.
- Porter (2019)'s benchmarks: the perfect wedge of section IV.A (1.2°, 10 Hz, source at 19.1 km from the apex, 8 m
  deep) has unambiguous inputs and an exact image solution (π/150); with |R| = 1 all 300 images are about equally strong,
  so the fan must find hundreds of arrivals a receiver (a job for the C++ port). The truncated wedge and the double
  seamount give their geometry but are compared there with PE solutions, which we do not have.

## 7. Keys (`propagation`, `fidelity: eigenray3d`, `paths: own3d`)

`paths` (`bellhop3d` default, `own3d`), `own3d_alpha` (241), `own3d_beta` (241), `own3d_step`, `own3d_tube` (fd, drt),
`own3d_caustic_clip` (10), `own3d_crossings` (2), `own3d_ssp_gradient` ([dc/dx, dc/dy]), `own3d_ssp_grid`
({x, y, z, c}), `own3d_mode` (3d, nx2d), `own3d_construction` (triangle, hat, gaussian), `own3d_source_pattern`
({angles_deg, levels_db}), `own3d_altimetry` (a bathymetry-form description of the surface's depth), `own3d_surface_reflection`
({grazing_deg, magnitude, phase_deg}), `own3d_bottom_patches` ({x, y, index, bottoms}); and `propagation.environment.ssp_interpolation: N`.
The engine follows `sim/engine.py` (C++ when built). Bellhop3D-only keys (`n_alpha`, `n_beta`, `grid_step`, `max_file_mb`, `timeout`,
`tl_run_type`) are refused under `own3d`, and own3d keys under `bellhop3d`. `docs/CONFIGURATION.md`.
