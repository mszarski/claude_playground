# Task: our own 3-D ray tracer for the `eigenray3d` tier (`sonar-0r95`)

The owner deferred full 3-D on 2026-12-05 "unless a concrete scene requires it", and on 2026-12-08 asked for it to be
built in parallel. This is the same step D-350 / D-361 took in 2-D: a clean-room tracer so that the `eigenray3d` tier
no longer needs the GPL program. It is **opt-in** (`propagation.paths: own3d`); Bellhop3D stays the tier's default and
the credibility oracle until the owner switches it. No shipped record moves. Status words are those of
`docs/REFERENCES.md` (confirmed, via secondary, ours, unconfirmed).

Clean room: no Bellhop, Bellhop3D, bellhopcxx, Acoustics Toolbox or arlpy source was read. Bellhop3D is run only as
a separate program through our wrapper `python/gpusonar/sim/bellhop3d.py`, which writes its public input files and
reads its printed outputs.

## 0. Answer first

- **Built:** `python/gpusonar/sim/own_rays3d.py` (NumPy): Cartesian ray equations in c(x, y, z) (a c-linear profile
  plus an opt-in constant horizontal gradient), reflection off a 3-D bed (normal from the bathymetry's gradient,
  curvature from its Hessian) and the flat pressure-release surface, a ray-tube amplitude two independent ways
  (triangles of neighbouring rays, the default; and Cartesian paraxial rays), caustic phase from the sign of the
  paraxial tube, eigenrays by triangle interpolation on a cylindrical receiver screen with second-order delays and
  boundary images, and `OwnRays3DProvider`, the tier's provider with `paths: own3d`.
- **Validated without any external program** (section 4, `tests/python/test_own_rays3d.py`): it reduces to the 2-D
  own tracer where nothing varies across the bearing (level bed: 0.0000 dB, phase 0.000 deg; radial bed: median
  0.0004 dB), it reproduces the exact image solution of an ideal 6-degree wedge (234 paths, delay within 3e-7 s,
  level within 0.07 dB), the along-apex invariant and the one-bounce out-of-plane turn exactly, and the circular rays
  of a horizontal sound-speed gradient (position 2e-10 m, J 4e-7 relative).
- **Against Bellhop3D** (black box): `tools/own_rays3d_vs_bellhop3d.py`, section 5.
- **Not built:** a C++/CUDA port; hat or Gaussian beams in 3-D; a 3-D sound-speed grid (only a profile plus a
  constant horizontal gradient); altimetry; water that changes with range (`ssp_range`); reverberation over relief
  with this provider was not measured. Section 6.

## 1. Where it sits

`propagation.paths` on `fidelity: eigenray3d` picks the eigenray maker: `bellhop3d` (default) or `own3d`.
`OwnRays3DProvider` subclasses `Bellhop3DProvider` and replaces only its `_trace` (the run of the program on the
nodes asked for). Everything after the eigenrays at the nodes is the Bellhop3D provider's own code: the nodes
(`bearing_step`, `range_step`, `depth_step`), the arrival floor and cap (D-105), the wind's loss per surface bounce,
the first-order delay correction from a node to its point, `batched_eigenrays`. There is no second (TL) run and no
per-receiver scaling: the triangle construction conserves the fan's energy itself. The record names the maker
(`own3d_numpy` in place of `bellhop3d`).

## 2. Physics (sources and status)

### 2.1 Ray equations

Cartesian x north, y east, z down; arclength s; slowness vector p with |p| = 1 / c:

dx/ds = c p,  dp/ds = −∇c / c²,  dτ/ds = 1 / c.

Jensen, Kuperman, Porter, Schmidt, *Computational Ocean Acoustics* (2nd ed.), ch. 3: **via secondary** (the standard
form; the 2-D tracer's equations in Cartesian form). Integrated by RK4 with |p| renormalised to 1 / c; exact single
steps in homogeneous water (straight lines). The medium is c(x, y, z) = c_p(z) + g_x x + g_y y (a c-linear profile and
an opt-in constant horizontal gradient: **ours** as a model). Inside a depth layer every second derivative of c is
zero; layer edges are interfaces where c_z jumps. Steps land on layer edges, the surface and the bed (Illinois on the
step length, as `own_rays.py`).

### 2.2 Amplitude: two ray tubes

Energy in a ray tube is conserved (**ours**, the 3-D form of `own_rays.py`'s rule):

|A|² = (c_r / c_s) cos α_s dα dβ / dA⊥,

α_s, β_s the launch declination and azimuth, dA⊥ the tube's cross-section at the receiver. In free space dA⊥ =
s² cos α dα dβ and |A| = 1 / s (pressure re 1 m).

- **`fd`** (default): dA⊥ is the area, on the receiver screen (the cylinder r = R about the source), of the triangle of
  three neighbouring rays of one bounce history, times |t · r̂| (the ray's obliquity to the screen); dα dβ is the
  triangle's area in launch angles. Energy is conserved triangle by triangle, whatever the bed: a smooth bed, a
  piecewise-linear one, or a gridded one (**ours**, the 3-D form of the 2-D "pair" tube).
- **`drt`**: dA⊥ / (dα dβ) = |J|, J = t · (∂x/∂β × ∂x/∂α), from **Cartesian paraxial rays**: the ray equations
  differentiated with respect to the launch angle γ (α or β),
  d(δx)/ds = (∇c · δx) p + c δp,  d(δp)/ds = −H δx / c² + 2 (∇c · δx) ∇c / c³
  (H the Hessian of c, zero here inside a layer); δx(0) = 0, δp(0) = ∂p₀/∂γ. **Ours** by differentiation; the
  dynamic ray system of Červený, *Seismic Ray Theory* (2001), ch. 4, in Cartesian form: **via secondary**. The triple
  product with t removes any along-ray part of δx, so δx at equal arclength serves (**ours**).

Why two: they are independent (the paraxial tube needs the reflection's curvature terms of 2.3 right; the triangle
does not), so their agreement over a curved bed is a test of 2.3 (`test_the_paraxial_tube_and_the_triangle_tube_agree_over_a_curved_bed`).
`fd` is the default because it is the one that conserves energy over beds the paraxial rays cannot follow (the kinks
of a piecewise-linear or gridded bed), as "pair" is in 2-D. At a caustic either area goes to zero; the amplitude is
capped at `own3d_caustic_clip` times spherical spreading, as in 2-D.

### 2.3 Boundaries and interfaces for the paraxial rays (ours)

The neighbouring ray (state x + δx, p + δp at the central ray's parameter s*) meets the surface F = 0 that the central
ray meets at s* a parameter δs = −(n · δx) / (n · t) later, at δx_h = δx + t δs. Off a reflecting boundary of unit
normal n, it is reflected by the normal at its own point, n + δn, δn = (∂n/∂x) δx_h:

δp_h' = δp_i − 2 (δp_i · n) n − 2 (p · δn) n − 2 (p · n) δn,  δp_i = δp + ∇u δs  (u = 1 / c),

and is carried back by δs along the reflected ray: δx' = δx_h − t' δs, δp' = δp_h' − ∇u δs. For the bed z = D(x, y),
n = (D_x, D_y, −1) / L, L = √(1 + D_x² + D_y²), and δn = (δm − n (n · δm)) / L with δm = (D_xx δx + D_xy δy,
D_xy δx + D_yy δy, 0) (the bed's Hessian, a central difference of the bathymetry's gradient over 1 m). The surface is
flat: δn = 0. Across a horizontal interface where ∇c jumps (c continuous): δx is continuous and
δp' = δp + (∇u_old − ∇u_new) δs. All **ours**, derived here as the first-order limit of the neighbouring ray's own
event; Červený (2001) gives the ray-centred equivalent (**via secondary**, not opened). A reflection is a mirror, so
J changes sign at each one (shown: J' = −J for a plane in uniform water); only sign changes of J between events are
caustics.

### 2.4 Caustic phase

Each sign change of J between events multiplies the arrival by +j: the −π/2 per caustic of the ray literature
(Jensen et al. ch. 3, **via secondary**) conjugated into the suite's exp(+iωt), as `own_rays.py` does. A point
caustic (both principal radii through zero in one step) leaves J's sign unchanged and is counted as none instead of
two: **not carried** (non-generic in 3-D).

### 2.5 Eigenrays

A fan of rays on a grid of declinations (`own_rays.launch_angles`: the 2-D tracer's fan, refined about critical
angles) and azimuths. Each ray's crossings of each receiver range's cylinder are kept (outward and back, up to
`own3d_crossings`, so a ray that turns back up a slope still counts). On the screen (bearing × range, depth) the two
triangles of each launch-grid quad whose three corners have the same crossing number and bounce counts are the
candidate eigenrays; a receiver inside one gives one arrival (**ours**: the 3-D form of the 2-D "pair" construction,
the ray-pair interpolation standard in ray codes). Within it:

- the launch angles, arrival direction, sound speed and boundary coefficient are interpolated barycentrically;
- each corner's delay is carried to the receiver to second order, τ_v + p · d + ½ dᵀ M d, M = ∂p/∂x =
  [δp_α δp_β ∇u][δx_α δx_β t]⁻¹ (**ours**; the wavefront curvature from the paraxial rays), then interpolated. The
  second-order term matters: at 5 km with 0.5-degree azimuth steps a corner is up to 44 m from the receiver along the
  screen, and the first-order delay would be off by up to 1e-4 s, a period at 8 kHz;
- the caustic count is the nearest corner's;
- **images** (`own_rays.py`'s, in 3-D): a corner within its declination neighbours' depth spacing of the surface or
  the bed also lends its mirror image across the boundary's tangent plane under it (moved back onto the screen along
  the mirrored ray) to the next bounce history when it heads for the boundary (times the coefficient), or to the
  history before when it has just come off it. Without them a receiver near a boundary loses the arrivals whose
  neighbouring rays differ in bounce count. A first version mirrored vertically (as the 2-D tracer does); over the
  6-degree wedge that left delays 3e-4 s off at a receiver 18 m above the bed; the tangent-plane mirror brought it to
  3e-7 s (measured, ours).

### 2.6 Boundaries

The bed's coefficient is `own_rays.BottomTable` (the suite's `rayleigh_reflection` / `layered_reflection`, fluid,
elastic or layered) at the grazing angle against the bed's local normal; the surface is pressure-release (−1); the
wind's loss is the provider's (as Bellhop3D's). Volume absorption is applied by the kernel along the delay, as for
every tier.

## 3. Design choices (ours)

| Choice | Why |
| --- | --- |
| Triangle ("fd") tube as default, paraxial ("drt") kept | the triangle conserves energy over any bed; the paraxial tube is the independent check, and gives the caustic count and the wavefront curvature for the delays |
| Cylindrical screen per receiver range | the tier's nodes are bearing × depth × range about the source; a cylinder holds a whole range's nodes |
| One fan per source position and node set | as the Bellhop3D provider: the fan is centred on the mean bearing of the nodes asked, ±`azimuth_span` / 2 plus their spread |
| Smooth analytic bed (the `bathymetry` description itself) | Bellhop3D needs the bed written as a grid (12.5 m, bilinear); ours reads depth, gradient and curvature from the description, so a Gaussian seamount is smooth |
| NumPy only | validate first; a C++ port is the follow-up |

## 4. Validation (no external program)

`tests/python/test_own_rays3d.py`. Each check, the expected value's source, what was measured and the bound:

| Check | Expected (source) | Got (ours) | Bound |
| --- | --- | --- | --- |
| (a) level bed, 3-layer profile, `drt` vs 2-D `drt` | equal (N × 2-D exact; `own_rays.py`) | 0.0000 dB, 0.000 deg, all arrivals; delay 2.1e-6 s (the 2-D tracer's second-order term; ours: 9e-8 s against 20× rays) | 0.001 dB, 0.1 deg, 3e-6 s |
| (a) same, `fd` vs 2-D `pair` | equal | 0.0102 dB (obliquity from the interpolated vs the first ray) | 0.05 dB |
| (a) radial cone-and-sill bed, `fd` vs 2-D `pair` | equal (axisymmetric) | median 0.0004 dB, max 0.05 dB, sums 0.07 dB, delay 7.5e-6 s | 0.01 / 0.2 / 0.15 dB, 1e-5 s |
| (a) out of plane, level or radial | 0 | < 1e-9 rad | 1e-9 rad |
| paraxial vs triangle tube over a seamount beside the bearing | equal (independent constructions) | see the test's docstring | 0.3 dB sums, 0.1 dB median |
| (b) ideal 6° wedge, pressure-release both sides, ≤ 4 reflections | the image solution (exact for π/N; images computed in the test) | 234 paths, 0 missed, delay 3e-7 s, level 0.07 dB, phase 0.00 deg | 1e-6 s, 0.25 dB, 0.5 deg |
| (b) p_y along the apex over the slope, refracting water | invariant (translation symmetry) | within 1e-9 relative at every crossing, up to 10+ bed bounces | 1e-9 |
| (b) one bounce off the slope, ray along the contour | atan(tan g sin 2α) (`bathymetry.out_of_plane_turn`, ours, PROPAGATION_3D §3) | 1e-9 rad | 1e-9 rad |
| (c) c = 1500 + 0.05 y: crossings | circle arcs of radius c₀ / (|g| cos θ₀) (via secondary; closed form in the test) | position 2e-10 m, delay 4e-13 s, J 4e-7 | 1e-6 m, 1e-9 s, 1e-5 |
| (c) eigenray delays | (1/|g|) acosh(1 + |g|² r² / (2 c_s c_r)) (Červený 2001, via secondary; checked against the arc quadrature to 1e-12 s) | 3e-9 s | 1e-7 s |

A finding for the 2-D tracer (not changed here: `own_rays.py` belongs to another package this wave): its
`_paraxial_delay` keeps only the normal second-order term p n² / 2q, which leaves delays up to 2e-6 s off at 3 km with
121 rays in a refracting profile, where the full second-order term (section 2.5) gives 9e-8 s.

## 5. Against Bellhop3D

`tools/own_rays3d_vs_bellhop3d.py` (black box; `--help`). Per scene: the one-way level from the platform to each
target through each provider (incoherent and coherent sums of the eigenrays the tier keeps), the delay of the
strongest arrival, the run times; worst first. Results: see the tool's JSON and the package report (oracle runs are
slow; the test `tests/python/test_own_rays3d_vs_bellhop3d.py` runs them only with `GPUSONAR_SLOW_ORACLES=1`).

## 6. Not carried, and follow-ups

- A C++ (and CUDA) port of the tracer (the 2-D one has both).
- Making `own3d` the tier's default: the owner's decision, with before → after on the six scenes.
- A 3-D sound-speed grid (fronts; `sonar-pup`): the medium class takes a profile and a constant horizontal gradient.
- Altimetry, `ssp_range`, `ssp_interpolation` other than c-linear: refused.
- Point caustics (2.4); grazing passes through a bump within one step (the step is limited near the bed, 1 m floor).
- Reverberation over relief through this provider (`reverb_relief.py`, `relief_aware`) was not measured.
