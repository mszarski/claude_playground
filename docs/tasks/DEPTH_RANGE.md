# Depth against range on the three-row face (package `depthrange`, issue sonar-9035; 2026-11-28)

The owner, told that the depth estimate fails at 1.7 km and was never measured at 12 km: "do all 3"; this is the first of
the three. Depth is what tells a submerged target from a ship, and the main target is the large submerged class at 12 km,
30 to 300 m deep. Every number here is **ours** (a simulation through the chain, or a closed form), with the command that
made it. No default, chain behaviour, record or committed figure was changed by this package.

Tool: `tools/depth_range_sweep.py` (opt-in; `--physics` for the closed forms, a sweep for the measurement, `--table` for the
tables below); test `tests/python/test_depth_range_sweep.py`; GPU job `GPUSONAR_JOB=depthrange`. Measurements:
`docs/tasks/depth_range_sweep.json` (all CPU sweeps, merged).

## DR.1 What failed, is dishonest, uncertain or not run (read first)

**Superseded in part by DR.10 (sonar-gjtk, 2026-12-03):** the deployed face's profile is now labelled a climatology and
carries a climatological spread; the deployed chain is measured in three waters there.

### What the 12 km pre-mission profile figure assumed (added 2026-12-03)

The figure quoted for the face builds' anchored `pre_mission` profile (12 km median `|dz|` `148.8 -> 16.4 m`, sigma `±2479 ->
±70 m`, `9/24` submerged targets separated; D-281, D-293) was reproduced on 2026-12-03 by `tools/refraction_depth_study.py`
(`q72_study`, without Bellhop: 40 cases at 12 km, 4 waters x own depths 50 and 225 m x targets at 4, 30, 60, 150, 300 m in
1000 m of water). It is a best case, for three reasons read in the tool:

1. **The "true" ocean is the climatology lightly perturbed** (`q72_perturbed_profiles`): +3 m/s surface warming decaying
   over 80 m; the thermocline 15 m deeper with a 25 % steeper gradient, or 15 m shallower with a 25 % weaker one; a 2.2 m/s
   mode-1 anomaly. The profile handed to the chain is that climatology, so it is close to the truth by construction.
2. **The depth is computed from the true ray's own launch angle** (`ray_depth_arcs(z_own, angle, ...)` with the angle of the
   true path): no stacked-row angle is measured, and the angle's noise enters only the sigma, not the estimate.
3. **The uncertainty studied is not the one shipped.** Studied: `sigma_profile_m_s` 2.0 / 2.5 / 2.5 / 0.4 / 0.4 / 0.4 m/s at
   0 / 50 / 200 / 250 / 600 / 1000 m, `sample_sigma_m_s` 0.1. Shipped in `popoto_face_3x32` and `_ss5`
   (`configs/builds/profiles/temperate_climatology.yaml`): 2.0 / 2.5 / 1.5 / 0.8 / 0.5 m/s at 0 / 50 / 200 / 600 / 1000 m,
   `sample_sigma_m_s` 0.2.

**Where the supplied profile is wrong: the builds' own coverage site.** The face builds' `operation.coverage` site is
`shelf_100m_sand`, 100 m of uniform water. The climatology handed to the chain has a gradient of (1492 − 1509) / 150 =
−0.113 /s between 50 and 200 m where that water has none. Straight arithmetic for a ray bent by a wrong gradient g over
range r: Δz = |g| r² / (2c) = 0.113 × 1700² / (2 × 1500) = **109 m at 1.7 km** (the audit's estimate). Through the anchored
profile as shipped (anchoring flattens it near the vehicle) the chain's own ray-arc depth (`core.ray_depth_arcs`, own depth
30 m, true depth from the straight ray in 1500 m/s water, 100 m of water) is off by **+28.6 / +11.2 / +15.7 / −6.6 m** for
targets at 10 / 30 / 60 / 90 m at 1.7 km, with reported refraction sigmas of 34 / 43 / 49 / 25 m (unanchored, scalar 2.5 m/s:
+19.1 / +19.1 / +39.1 / −26.3 m). So the audit's 109 m is a straight-arithmetic bound that
assumes the thermocline gradient along the whole path; the chain's own ray arcs give 7 to 29 m here, each inside the sigma the
chain reports. The error is real either way. The profile choice in the configs is unchanged; the configs say this beside it.


F1. **The face's stacked-row depth is dishonest in 100 m of water from 1 to 2 km.** With the attitude known at the echo (as
   navigation will send it) the deployed chain, told the water, states a wrong depth with a small sigma on 22 of the 28
   depths it gave at 1, 1.7 and 2 km (own depth 30 m): 70.4 +- 3.5 m for a 60 m target at 1 km; 83.9 +- 11.6 m for 30 m at
   1.7 km; 7.1 +- 12.3 m for 60 m at 2 km (one ping called "surface"); **a ship 4 m deep at 1.7 km reads the sea bed,
   95.7 +- 27.4 m, and is called submerged on 4 of 4 pings** (the 2 s hyperbolic sweep the same: 99.8 +- 30.4 m), again at
   8 km on 2 of 4. Not noise: two seeds give the same depths to 0.1 m. The rows read a mixture of the direct echo with the
   direct-surface and direct-bottom pairs a few range cells behind it (DR.3), and the multipath term of the sigma (D-133,
   `libs/live` `multipath_depth_limit`, on in every stacked-row deployment file) either finds no echo that explains the
   reading and adds nothing (`depth_unresolved_sigma_m: null`; its stated design: "nothing is claimed") or finds a band
   that leaves the truth out (the ship: 23.6 and 25.7 m of term about the sea bed). In deep water at own depth 30 m it
   happens once: **a 30 m target at 1.7 km reads 3.4 +- 10.2 m and is called a surface target on 4 of 4 pings.**
   Held by `test_stacked_row_depth_is_honest_in_shallow_water` (3 cases, expected to fail, strict). Not fixed: any remedy
   moves a default result (the owner's).
F2. **The multipath-timing stage (opt-in; no shipped build enables it) gives a target shallower than its search's floor
   the floor's depth with a small sigma:** a ship at 4 m reads 5.1 +- 0.2 m at 1.7 km, 8.0 +- 0.3 m at 3 km (own depth
   225 m; at 3 km that is called submerged); a 30 m target from 30 m reads 38.3 +- 1.2 m at 1.7 km, 59.4 +- 2.2 m at 3 km.
   Held by `test_multipath_timing_is_honest_above_its_search_floor` (expected to fail, strict).
F3. **The same stage pairs the wrong arrivals in 100 m of water and slips fringes with sub-fringe sigma** (reported, no
   test yet): a ship at 2 km reads 67.0 +- 1.5 m (called submerged); 30 m at 1.7 km reads 77.6 and 37.5 +- 1.3 m; in deep
   water 300 m reads 304.5 +- 0.7 m at 1 km and 297.7 +- 0.2 m at 2 km, 150 m reads 148.8 +- 0.2 m at 2 km (errors of 1 to
   5 m, 2 to 10 sigma: harmless to the call, not to the sigma). Of the timing depths given, 16 of 28, 22 of 84 and 23 of 108
   are dishonest (100 m of water; deep at 30 m; deep at 225 m).
F4. **Ghost detections are dishonest.** A deep target's surface pair, 30 m behind it at 1 to 2 km from 225 m, is reported
   as a detection of its own with a folded depth and the angle's sigma (180.7 +- 3.3 m for a 150 m target; 374.5 +- 6.8 m
   for 300 m): 16 such pings.
F5. **As deployed, the stated sigma ends depth by 2 km.** The deployment file's gradient prior (0.05 / s, unconfirmed)
   adds r^2 sigma_g / 2c: 48 m at 1.7 km, 150 m at 3 km, 2400 m at 12 km. With it no target of the class is told from the
   surface beyond 2 km by the rows nor beyond 3 km by timing: honest, and uninformative. The measurements are with the
   water known (as the self-test runs); the deployed call is the same depth with that term added.

Not run: the 2 s hyperbolic sweep on the whole grid (a 2 s sampled pulse simulates 5 to 17 times slower here; 8 spot
cases, DR.4), the `eigenray` tier, a rough surface (every case reflects -1 from a flat surface, the worst case for the
surface pair), a target with extent or aspect, a profile, sea states. GPU-job lines in DR.7. Uncertain: at 12 km in deep
water 3 of 12 submerged pings lie 2.2 to 2.6 sigma from the truth (a quarter, where a Gaussian gives a twentieth), so the
angle's sigma there may be some 25 % small; four pings a case.

## DR.2 What estimates depth, and what the physics says before measuring

`PYTHONPATH=python python3 tools/depth_range_sweep.py --physics` (the build `popoto_face_3x32`; 4-6 kHz, c = 1500 m/s).

**(a) The stacked rows** (the only depth the deployed face reports; `chain.elevation`, both engines, the fold of
`elevation.fold_depth`). Rows at -0.75, -0.20, +0.75 m: an aperture of 1.5 m = 5.0 wavelengths at 5 kHz, a resolution
lambda / L = 11.5 deg. The direct and surface paths arrive 2 z_t / R apart in angle; the aperture separates them only for
z_t > R lambda / 2L = R / 10 (100 m at 1 km, 1200 m at 12 km): never for the class beyond 3 km. The build's own sigma budget
(`buildspec.performance`, a +25 dB point, free field):

| Range (km) | 1 | 1.7 | 2 | 3 | 5 | 8 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Depth sigma, water known (noise, roll 0.2 deg), m | 3.5 | 6.0 | 7.0 | 10.5 | 17.6 | 29.9 | 64.6 |
| Depth sigma, deployed gradient prior 0.05 / s, m | 17.0 | 48.5 | 67.0 | 150.4 | 417 | 1067 | 2401 |

What the rows read when the direct and surface echoes share a range cell: the receive field across the rows is
e^{ikh theta_d} + mu e^{i phi} e^{ikh theta_s}; with mu = -1 the phase slope gives Re[(theta_d - e^{i phi} theta_s) /
(1 - e^{i phi})] = (theta_d + theta_s) / 2 = z_own / R **for every phase phi**: the straight line at that angle reaches the
sea surface. A submerged target whose direct echo is not clear of its surface echo reads as a surface target (held by
`test_the_rows_read_the_surface_when_direct_and_surface_share_the_cell`). The direct echo leads the direct-surface pair by
z_own z_t / R; the range cell is c / 2B = 0.375 m. In shallow water the direct-bottom pair (reading the sea bed) is
(H - z_own)(H - z_t) / R behind it.

**(b) Multipath timing** (`chain.multipath_depth`, opt-in, one C++ stage for both engines; on in no shipped deployment
file). The surface echo's two-way delay tau = 4 z_own z_t / (R c); a depth is searched where tau B >= 3 (1.5 ms):
z_own z_t / R >= 0.5625 m. Two-way delay, ms (R = range resolved: lead of the direct echo >= one cell; M = searched):

| Own depth | Target | 1 km | 1.7 km | 2 km | 3 km | 5 km | 8 km | 12 km |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 m | 30 m | 0.40 | 0.24 | 0.20 | 0.13 | 0.08 | 0.05 | 0.03 |
| 5 m | 300 m | 4.0 RM | 2.35 RM | 2.0 RM | 1.33 R | 0.80 | 0.50 | 0.33 |
| 30 m | 30 m | 2.4 RM | 1.41 R | 1.20 R | 0.80 | 0.48 | 0.30 | 0.20 |
| 30 m | 60 m | 4.8 RM | 2.82 RM | 2.40 RM | 1.60 RM | 0.96 | 0.60 | 0.40 |
| 30 m | 150 m | 12 RM | 7.1 RM | 6.0 RM | 4.0 RM | 2.4 RM | 1.5 RM | 1.0 R |
| 30 m | 300 m | 24 RM | 14 RM | 12 RM | 8.0 RM | 4.8 RM | 3.0 RM | 2.0 RM |
| 100 m | 30 m | 8.0 RM | 4.7 RM | 4.0 RM | 2.7 RM | 1.6 RM | 1.0 R | 0.67 |
| 100 m | 60 m | 16 RM | 9.4 RM | 8.0 RM | 5.3 RM | 3.2 RM | 2.0 RM | 1.33 R |
| 225 m | 30 m | 18 RM | 10.6 RM | 9.0 RM | 6.0 RM | 3.6 RM | 2.25 RM | 1.50 RM |
| 225 m | 60 m | 36 RM | 21 RM | 18 RM | 12 RM | 7.2 RM | 4.5 RM | 3.0 RM |

(All own depths 5, 30, 100, 225 m and targets 30, 60, 150, 300 m are in the JSON.) Own depth is the lever: 225 m (the
planner's own depth at the deep site) keeps every target of the class searchable to 12 km; 30 m loses 30 m targets beyond
1 km and 60 m beyond 3 km. The unknown gradient adds z_t r^2 sigma_g / (2 c (z_own + z_t)) (RESULTS, "Depth from multipath
timing").

**(c) Anything else.** No stage uses a bottom-bounce pair or a Lloyd-mirror pattern along the track for depth; the timing
stage puts the bottom into its pattern when the water depth and bottom are given (`bottom_order` 2).

**Predicted, before measuring:** with the water known, the rows tell a submerged target from a ship only where the direct
echo is a few cells clear (z_own z_t / R well above 0.375 m) and the angle's sigma is small: with own depth 225 m in deep
water to about 3 km for 30 m and about 8 to 12 km for 150 to 300 m; at own depth 30 m not at 1.7 km for 30 m (lead 0.53 m);
in 100 m of water the bottom pairs add a second error. As deployed, nowhere past 2 km. Timing: wherever M holds, to 12 km at
225 m. When the chain cannot tell it should say so: a wide sigma or no depth; a wrong depth with a small sigma is the
dangerous case.

## DR.3 The 1.7 km failure of the rehearsal self-test, exactly

`tools/build_from_spec.py popoto_face_3x32 --out DIR --self-test --only rehearsal` (22 min on this CPU; C++ and Python
equal): free field passes; the rehearsal (100 m of water over sand, own depth 30 m, the target 60 m deep at 1.7 km, 3 deg of
roll at 1.5 deg/s, raw boards with their clocks) gives:

| Ping | Elevation read (level) | Depth +- sigma | Multipath term | Judged |
| --- | --- | --- | --- | --- |
| 1 | +1.94 deg | 28.0 +- 27.8 m (fold at the surface) | 27.1 m, multipath-limited | honest (1.15 sigma) |
| 2 | +6.53 deg | 35.4 +- 11.7 m (folded twice) | null: no echo explains it | **not honest (2.11 sigma)** |
| 3 | none (the rows' coherence under `min_quality`) | no depth | - | counted as not honest |

The stage is the stacked rows' elevation (the first-arrival rule, then the fold); multipath timing is not on. The arrivals
(flat surface, sand at 1650 m/s): direct at -1.01 deg; 2.8 range cells behind it the direct-surface pair, twice its
pressure, reading +1.01 deg (the surface); 4.4 cells behind the direct-bottom pair (|R| 0.58 at 3.7 deg grazing), reading
-2.36 deg (the sea bed); then the surface-surface echo (+3.03 deg), the surface-bottom pairs and more within 3.3 m
(`tools/depth_range_sweep.py --physics`: `rehearsal_echoes`, from `echoes()`). The rows read +1.9 and +6.5 deg, which is none of these: a phase mixture of the direct echo with
the pairs in the compressed pulse's skirt. At 1.0 km the same pairs are 4.8 and 7.4 cells behind and the bottom's
reflection is weaker (|R| 0.39 at 6.3 deg), and the rehearsal read 59, 60 and 63 m (D-256, HB.1 item 4). So: **a resolution limit of the
geometry the blind range forces, not a defect of the pairing and not the sweep** (both sweeps have the same band; with the
1 s linear sweep at 1.7 km the rehearsal gives no depth on any ping, D-256 HB.1 item 4).

Where the sigma came from: ping 2's 11.7 m is the roll's 0.2 deg (5.9 m at 1.7 km) and the fold through the sea bed (the
water depth's 5 m sigma, twice), in quadrature; the multipath term would have said more, but it found no echo that explains
+6.5 deg and added nothing (F1). The attitude is known at the echo (the record's navigation history covers the receive
window, which runs a pulse length past its last range). The cheap form (`tools/depth_range_sweep.py`, baseband, the same
geometry with the vehicle rolled 3 deg and not turning, an attitude history given) on two seeds: 1 s linear sweep at
1.0 km 68.5 to 72.7 +- 3.5 m, at 1.7 km 19.4 to 40.0 +- 11.7 m, all for 60 m (dishonest on 11 of 12 pings); without an
attitude history the chain charges 0.5 deg/s for every second since the transmit and states 43 to 51 m instead (1 s and
2 s sweeps: 19.4 to 44.6 m read), which is what made those runs look honest. What the self-test means by "depth honesty" and
what it should check: DR.6.

## DR.4 Measured: depth against range

`PYTHONPATH=python python3 tools/depth_range_sweep.py --ranges 1000,1700,2000,3000,5000,8000,12000 --depths 4,30,60,150,300
--own OWN --water WATER --waveform lfm1 --pings 2 --seeds 1,2 --multipath --json OUT`, then `--table OUT...`: image source,
a +25 dB point (the class's low end, assumed), flat surface, ambient noise at 5 m/s wind, the vehicle level and moving at
1.5 m/s, an attitude history to the echo's end, the face's deployed chain told the water (isovelocity, its depth); both
engines (equal to 0.003 m in depth on every ping: single-precision maps). "Told": "submerged" when depth - 2 sigma > 6 m
(the ship class's deepest), "surface" when depth + 2 sigma < 30 m; honest: the truth within 2 sigma. Four pings a case.
The 1 s linear sweep carries the grid (the depth physics is the band's, which both sweeps share; the 2 s hyperbolic sweep
is spot-checked below).

Worst first: where a wrong call or a dishonest depth was given (rows: stacked rows; timing: multipath timing).

| Water, own depth, pulse | Range (m) | Target (m) | Detected | Rows: depth +- sigma (median) | Honest / dishonest | Call (wrong) | Call, deployed sigma (wrong) | Ghosts dishonest | Timing: depth +- sigma | Timing honest / dishonest; no depth | Timing call (wrong) | Timing call, deployed sigma (wrong) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 m, 30 m, lfm1 | 1700 | 4 | 4/4 | 95.7 +- 27.4 | 0 / 4 | submerged 4 (4) | undecided 4 (0) | 0 | - +- - | 0 / 0; single_arrival 4 | none 4 (0) | none 4 (0) |
| deep, 30 m, lfm1 | 1700 | 30 | 4/4 | 3.4 +- 10.2 | 0 / 4 | surface 4 (4) | undecided 4 (0) | 0 | 38.3 +- 1.2 | 0 / 4; - | submerged 4 (0) | undecided 4 (0) |
| 100 m, 30 m, lfm1 | 2000 | 60 | 4/4 | 7.1 +- 12.3 | 0 / 4 | surface 1, undecided 3 (1) | undecided 4 (0) | 0 | 60.1 +- 1.5 | 4 / 0; - | submerged 4 (0) | undecided 4 (0) |
| 100 m, 30 m, lfm1 | 1000 | 30 | 4/4 | 99.2 +- 21.3 | 0 / 4 | submerged 4 (0) | submerged 4 (0) | 0 | - +- - | 0 / 0; single_arrival 4 | none 4 (0) | none 4 (0) |
| 100 m, 30 m, lfm1 | 1000 | 60 | 4/4 | 70.4 +- 3.5 | 0 / 4 | submerged 4 (0) | submerged 4 (0) | 0 | - +- - | 0 / 0; single_arrival 4 | none 4 (0) | none 4 (0) |
| deep, 225 m, lfm1 | 1000 | 150 | 4/4 | 150.0 +- 3.5 | 4 / 0 | submerged 4 (0) | submerged 4 (0) | 4 | - +- - | 0 / 0; window 4 | none 4 (0) | none 4 (0) |
| deep, 225 m, lfm1 | 1000 | 300 | 4/4 | 300.0 +- 3.6 | 4 / 0 | submerged 4 (0) | submerged 4 (0) | 4 | - +- - | 0 / 0; window 4 | none 4 (0) | none 4 (0) |
| 100 m, 30 m, lfm1 | 1700 | 30 | 4/4 | 83.9 +- 11.6 | 0 / 4 | submerged 4 (0) | undecided 4 (0) | 0 | 57.6 +- 1.3 | 0 / 4; - | submerged 4 (0) | submerged 2, undecided 2 (0) |
| deep, 225 m, lfm1 | 1700 | 300 | 4/4 | 299.9 +- 5.9 | 4 / 0 | submerged 4 (0) | submerged 4 (0) | 4 | 300.1 +- 0.2 | 4 / 0; - | submerged 4 (0) | submerged 4 (0) |
| deep, 225 m, lfm1 | 2000 | 300 | 4/4 | 300.0 +- 7.0 | 4 / 0 | submerged 4 (0) | submerged 4 (0) | 4 | 297.7 +- 0.2 | 2 / 2; - | submerged 4 (0) | submerged 4 (0) |
| 100 m, 30 m, lfm1 | 8000 | 4 | 4/4 | 95.3 +- 45.9 | 2 / 2 | submerged 2, undecided 2 (2) | undecided 4 (0) | 0 | - +- - | 0 / 0; merged 4 | none 4 (0) | none 4 (0) |
| 100 m, 30 m, hfm2 | 1700 | 4 | 2/2 | 99.8 +- 30.4 | 0 / 2 | submerged 2 (2) | undecided 2 (0) | 0 | - +- - | 0 / 0; single_arrival 2 | none 2 (0) | none 2 (0) |
| 100 m, 30 m, lfm1 | 1700 | 60 | 4/4 | 35.9 +- 11.7 | 2 / 2 | submerged 4 (0) | undecided 4 (0) | 0 | 59.9 +- 1.3 | 4 / 0; - | submerged 4 (0) | undecided 4 (0) |
| deep, 30 m, lfm1 | 1700 | 60 | 4/4 | 74.0 +- 8.2 | 2 / 2 | submerged 4 (0) | undecided 4 (0) | 0 | 60.1 +- 1.2 | 4 / 0; - | submerged 4 (0) | undecided 4 (0) |
| deep, 225 m, hfm2 | 1700 | 300 | 2/2 | 299.9 +- 5.9 | 2 / 0 | submerged 2 (0) | submerged 2 (0) | 2 | 300.0 +- 0.2 | 2 / 0; - | submerged 2 (0) | submerged 2 (0) |
| deep, 225 m, lfm1 | 12000 | 60 | 4/4 | 52.3 +- 80.3 | 3 / 1 | submerged 1, undecided 3 (0) | undecided 4 (0) | 0 | 60.0 +- 1.2 | 4 / 0; - | submerged 4 (0) | undecided 4 (0) |
| deep, 225 m, lfm1 | 12000 | 150 | 4/4 | 144.6 +- 85.8 | 3 / 1 | submerged 2, undecided 2 (0) | undecided 4 (0) | 0 | 150.0 +- 1.2 | 4 / 0; - | submerged 4 (0) | undecided 4 (0) |
| deep, 225 m, hfm2 | 1700 | 60 | 2/2 | 60.8 +- 6.0 | 2 / 0 | submerged 2 (0) | undecided 2 (0) | 1 | 60.2 +- 0.2 | 2 / 0; - | submerged 2 (0) | submerged 2 (0) |
| 100 m, 30 m, hfm2 | 1700 | 60 | 2/2 | 37.1 +- 11.7 | 1 / 1 | submerged 2 (0) | undecided 2 (0) | 0 | 60.0 +- 1.3 | 2 / 0; - | submerged 2 (0) | undecided 2 (0) |
| deep, 225 m, lfm1 | 12000 | 300 | 4/4 | 287.9 +- 86.1 | 3 / 1 | submerged 4 (0) | undecided 4 (0) | 0 | 300.1 +- 1.2 | 4 / 0; - | submerged 4 (0) | undecided 4 (0) |
| 100 m, 30 m, lfm1 | 2000 | 4 | 4/4 | - +- - | 0 / 0 | none 4 (0) | none 4 (0) | 0 | 67.0 +- 1.5 | 0 / 4; - | submerged 4 (4) | undecided 4 (0) |
| 100 m, 30 m, lfm1 | 2000 | 30 | 4/4 | 19.5 +- 12.2 | 4 / 0 | undecided 4 (0) | undecided 4 (0) | 0 | 40.8 +- 1.5 | 0 / 4; - | submerged 4 (0) | undecided 4 (0) |
| deep, 30 m, lfm1 | 2000 | 30 | 4/4 | 15.9 +- 9.7 | 4 / 0 | undecided 4 (0) | undecided 4 (0) | 0 | 39.7 +- 1.4 | 0 / 4; - | submerged 4 (0) | undecided 4 (0) |
| deep, 30 m, lfm1 | 3000 | 30 | 4/4 | 27.5 +- 14.7 | 4 / 0 | undecided 4 (0) | undecided 4 (0) | 0 | 59.4 +- 2.2 | 0 / 4; - | submerged 4 (0) | undecided 4 (0) |
| deep, 225 m, lfm1 | 8000 | 30 | 4/4 | 19.3 +- 31.8 | 4 / 0 | undecided 4 (0) | undecided 4 (0) | 0 | 30.2 +- 0.8 | 3 / 1; - | submerged 4 (0) | undecided 4 (0) |
| deep, 30 m, lfm1 | 1000 | 150 | 4/4 | 149.9 +- 3.6 | 4 / 0 | submerged 4 (0) | submerged 4 (0) | 0 | 152.7 +- 0.7 | 2 / 2; - | submerged 4 (0) | submerged 4 (0) |
| deep, 30 m, lfm1 | 1000 | 300 | 4/4 | 299.9 +- 3.4 | 4 / 0 | submerged 4 (0) | submerged 4 (0) | 0 | 304.5 +- 0.7 | 0 / 4; - | submerged 4 (0) | submerged 4 (0) |
| deep, 225 m, lfm1 | 1700 | 4 | 4/4 | 0.5 +- 6.0 | 4 / 0 | surface 4 (0) | undecided 4 (0) | 0 | 5.1 +- 0.2 | 0 / 4; - | surface 4 (0) | surface 4 (0) |
| deep, 225 m, hfm2 | 1700 | 4 | 2/2 | 0.1 +- 5.9 | 2 / 0 | surface 2 (0) | undecided 2 (0) | 0 | 5.1 +- 0.2 | 0 / 2; - | surface 2 (0) | surface 2 (0) |
| deep, 30 m, lfm1 | 2000 | 300 | 4/4 | 300.7 +- 7.1 | 4 / 0 | submerged 4 (0) | submerged 4 (0) | 0 | 308.3 +- 1.4 | 0 / 4; - | submerged 4 (0) | submerged 4 (0) |
| deep, 225 m, lfm1 | 2000 | 4 | 4/4 | 2.1 +- 7.0 | 4 / 0 | surface 4 (0) | undecided 4 (0) | 0 | 5.4 +- 0.2 | 0 / 4; - | surface 4 (0) | surface 4 (0) |
| deep, 225 m, lfm1 | 2000 | 150 | 4/4 | 149.9 +- 7.0 | 4 / 0 | submerged 4 (0) | submerged 4 (0) | 0 | 148.8 +- 0.2 | 0 / 4; - | submerged 4 (0) | submerged 4 (0) |
| 100 m, 30 m, lfm1 | 3000 | 30 | 4/4 | 60.3 +- 21.3 | 4 / 0 | submerged 4 (0) | undecided 4 (0) | 0 | 62.7 +- 2.2 | 0 / 4; - | submerged 4 (0) | undecided 4 (0) |
| deep, 225 m, lfm1 | 3000 | 4 | 4/4 | 3.9 +- 10.6 | 4 / 0 | surface 4 (0) | undecided 4 (0) | 0 | 8.0 +- 0.3 | 0 / 4; - | submerged 4 (4) | surface 4 (0) |
| deep, 225 m, lfm1 | 3000 | 300 | 4/4 | 300.3 +- 10.5 | 4 / 0 | submerged 4 (0) | undecided 4 (0) | 0 | 297.9 +- 0.3 | 0 / 4; - | submerged 4 (0) | submerged 4 (0) |

Where each target is told from a ship, with the water known and with the deployed gradient prior (ranges in km at which
every ping was told right):

| Water, own depth, pulse | Target (m) | Rows tell it at (km) | Rows, deployed sigma | Timing tells it at | Timing, deployed sigma | Rows dishonest at (m) | Timing dishonest at (m) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 m, 30 m, hfm2 | 4 | none | none | none | none | 1700 | none |
| 100 m, 30 m, hfm2 | 60 | 1.7 | none | 1.7 | none | 1700 | none |
| 100 m, 30 m, lfm1 | 4 | none | none | none | none | 1700, 8000 | 2000 |
| 100 m, 30 m, lfm1 | 30 | 1 1.7 3 | 1 | 1.7 2 3 | none | 1000, 1700 | 1700, 2000, 3000 |
| 100 m, 30 m, lfm1 | 60 | 1 1.7 | 1 | 1.7 2 3 | none | 1000, 1700, 2000 | none |
| deep, 30 m, lfm1 | 4 | 1 1.7 2 | none | none | none | none | none |
| deep, 30 m, lfm1 | 30 | 1 | none | 1 1.7 2 3 | 1 | 1700 | 1700, 2000, 3000 |
| deep, 30 m, lfm1 | 60 | 1 1.7 2 3 | 1 | 1 1.7 2 3 | 1 | 1700 | none |
| deep, 30 m, lfm1 | 150 | 1 1.7 2 3 5 8 | 1 1.7 2 | 1 1.7 2 3 5 8 | 1 1.7 2 | none | 1000 |
| deep, 30 m, lfm1 | 300 | 1 1.7 2 3 5 8 12 | 1 1.7 2 | 1 1.7 2 3 5 8 12 | 1 1.7 2 3 | none | 1000, 2000 |
| deep, 225 m, hfm2 | 4 | 1.7 | none | 1.7 | 1.7 | none | 1700 |
| deep, 225 m, hfm2 | 60 | 1.7 | none | 1.7 12 | 1.7 | none | none |
| deep, 225 m, hfm2 | 300 | 1.7 12 | 1.7 | 1.7 12 | 1.7 | none | none |
| deep, 225 m, lfm1 | 4 | 1 1.7 2 3 | none | 1.7 2 | 1.7 2 3 | none | 1700, 2000, 3000 |
| deep, 225 m, lfm1 | 30 | 1 1.7 2 | none | 1.7 2 3 5 8 12 | 1.7 2 | none | 8000 |
| deep, 225 m, lfm1 | 60 | 1 1.7 2 3 5 | 1 | 1.7 2 3 5 8 12 | 1.7 2 | 12000 | none |
| deep, 225 m, lfm1 | 150 | 1 1.7 2 3 5 8 | 1 1.7 2 | 1.7 2 3 5 8 12 | 1.7 2 3 | 12000 | 2000 |
| deep, 225 m, lfm1 | 300 | 1 1.7 2 3 5 8 12 | 1 1.7 2 | 1.7 2 3 5 8 12 | 1.7 2 3 | 12000 | 2000, 3000 |

The 2 s hyperbolic sweep (the baseline): the rows marked hfm2 above (one seed, two pings: `--waveform hfm2 --seeds 1` at
1.7 and 12 km in deep water at own depth 225 m, 1.7 km in 100 m of water). They read as the 1 s linear sweep does: the ship
in 100 m of water at 1.7 km 99.8 +- 30.4 m (called submerged), the 60 m target 35.2 and 39.1 +- 11.7 m; in deep water 0.1 +-
5.9 m for the ship and 60.8 +- 6.0 m for 60 m at 1.7 km, at 12 km 17.8 to 39.2 +- 62 to 68 m for 60 m and 240.9 to 297.9 +-
66 to 73 m for 300 m (the 1 s sweep: 46 to 95 m of sigma; the 2 s sweep's 3 dB more energy).

Totals (1 s sweep): in 100 m of water at own depth 30 m the rows gave a depth on 68 of 84 pings, **24 dishonest, 22 of them
at 1 to 2 km (of 28 depths there), 7 wrong calls**; in deep water at 30 m, 6 dishonest of 132 (all at 1.7 km), 4 wrong
calls (the 30 m target called surface); at 225 m, 3 dishonest of 140 (all at 12 km), no wrong call, and 16 dishonest ghost
detections at 1 to 2 km. Timing gave a depth on 28, 84 and 108 pings, of which 16, 22 and 23 dishonest; its wrong calls: a
ship called submerged at 2 km in 100 m of water (67.0 +- 1.5 m) and at 3 km in deep water (8.0 +- 0.3 m).

Not detected: at own depth 30 m in deep water the 4 m and 60 m targets at 12 km on no ping (the 30, 150 and 300 m ones on all):
the one-way phase 2 k z_own z_t / R is 2 pi at 60 m, a Lloyd-mirror null (and 0.4 rad at 4 m); the planner's own-depth
choice (225 m at the deep site) is about this.

## DR.5 Where depth stops being usable, and what would extend it

**Where it stops** (the operational question: is the target 30 m or more down, or at the surface?), measured, the water
known; the physics' prediction (DR.2) beside it:

| Case | Stacked rows (deployed stage) | Prediction | Multipath timing (opt-in, not deployed) | Prediction |
| --- | --- | --- | --- | --- |
| deep water, own depth 225 m | 30 m to 2 km (3 of 4 pings at 3 km), 60 m to 5 km, 150 m to 8 km, 300 m to 12 km; ship "surface" to 3 km | sigma-limited: 3 / 5 / 8 / 12 km | every depth 1.7 to 12 km (sigma 0.2 to 1.2 m; at 1 km no depth: `window`) | to 12 km (M at every range) |
| deep water, own depth 30 m | **30 m only at 1 km, called surface at 1.7 km**; 60 m to 3 km, 150 m to 8 km, 300 m to 12 km | 30 m lost at 1.7 km (lead 0.53 m, 1.4 cells) | 30 and 60 m to 3 km (30 m by the floor, F2), 150 m to 8 km, 300 m to 12 km | 30 m: 1 km; 60 m: 3 km; 150 m: 8 km |
| 100 m of water, own depth 30 m | **nowhere honestly**: right calls at 1 to 1.7 km with dishonest depths; a ship called submerged at 1.7 km | the bottom pairs 4 to 7 cells behind: mixed readings to about 2 km | 60 m to 3 km; 30 m and the ship mis-paired (F3); `unresolvable` / `merged` beyond 3 km | 60 m: 3 km; 30 m: 1 km |
| any, as deployed (gradient prior 0.05 / s) | no target past 2 km (150 and 300 m to 2 km, 60 m to 1 km, 30 m nowhere) | sigma 48 m at 1.7 km, 150 m at 3 km | to 2 or 3 km | z_t r^2 sigma_g / (2c (z_own + z_t)) |

So **for the main target at 12 km, as the face is deployed, depth cannot tell a submerged target from a ship**: the
stacked rows' own stated sigma is 2.4 km there (the gradient prior), and with the water known it still tells only the
deepest (300 m) from the surface; multipath timing would tell 30 to 300 m at 12 km in deep water from an own depth of
225 m, if the water is known and its own defects (F2, F3) are fixed. Inside 2 km in shallow water the deployed depth is
worse than uninformative: it is confidently wrong (F1).

**What would extend it**, each with its evidence or marked model:

1. **Knowing the water's sound speed through the column** (a cast or a dive; the owner: a dive must never be needed). The
   deployed sigma is the gradient prior's beyond 1 km (16.7 of 17.0 m at 1 km, 2400 of 2401 m at 12 km; `--physics`); the
   measured columns "water known" against "deployed sigma" show it is the term that ends depth at 2 km. With the profile
   known the measured reach is the table's (evidence: this sweep; the profile ladder's own study, RESULTS "Depth by rung").
2. **Multipath timing on the face, from a deep own depth** (the stage exists, opt-in; `chain.multipath_depth`). Measured
   0.2 to 1.2 m of sigma at 1.7 to 12 km in deep water at 225 m for 30 to 300 m targets. Before it can be deployed: the
   search floor (F2), the shallow-water pairing (F3) and fringe slips with sub-fringe sigma (F3) must be fixed, and its own
   gradient term (at 12 km, 0.05 / s: 282 m for 30 m, 1371 m for 300 m; 0.005 / s: a tenth) still needs the water known.
3. **Own depth.** Model and measured: the direct echo's lead over the surface pair is z_own z_t / R, so 225 m against 30 m
   is a factor 7.5 (deep water at 30 m loses the 30 m target at 1.7 km; at 225 m it holds to 2 to 3 km). The planner
   already chooses 225 m at the deep site for detection.
4. **More bandwidth** (model). Five cells of lead for the rows need B >= 5 R c / (2 z_own z_t): at 12 km, own 30 m,
   target 30 m, 50 kHz; the timing stage's floor B >= 3 R c / (4 z_own z_t): 15 kHz. Not from a 4-6 kHz transducer; from
   225 m the 2 kHz band already suffices for timing to 12 km.
5. **More vertical aperture** (model). Separating direct and surface by angle needs L >= lambda R / (2 z_t): 60 m at 12 km
   for 30 m: not from this face (2 m high). The noise part of the rows' sigma at 12 km (49 m of 65 m with the water known)
   halves with twice the aperture, but the roll term (0.2 deg: 42 m) needs a better attitude, not aperture.
6. **The bottom bounce in shallow water** (model). The direct-bottom pair carries (H - z_own)(H - z_t) / R; the timing
   stage already puts the bottom in its pattern (`bottom_order` 2) and in 100 m of water it mis-paired (F3): not usable
   until that is understood.
7. **Depth from the track (the Lloyd-mirror fading against range)** (model, not measured). The one-way factor |1 - e^{i phi}|,
   phi = 2 k z_own z_t / R, fades with a period in range of 2 pi R / phi. At 12 km from 30 m a 60 m target is in a null
   (phi = 2 pi: measured above, not detected on any ping) and the period is the whole track; from 225 m the period is 1.6 km
   but phi varies by +-20 % across the band (+-9 rad), which washes the fades out. With the target strength's own
   scintillation of several dB and a hull's extent, the pattern is not a usable depth estimator here.
8. **A short-range mode** (a short pulse for the first kilometres). It restores the 1 km behaviour (deep water: right at
   1 km for every depth here), not the shallow-water one (F1 holds at 1 km), and nothing at 12 km.

## DR.6 The build self-test: what the 3x32 rehearsal's depth check should check at 1.7 km

**What the check means now** (`tools/build_from_spec.py` `_check_depth`, D-133, D-143): on every ping with a detection of
the target, (i) a depth and a sigma are given, (ii) the truth lies within 2 stated sigma (for an ambiguous elevation, of one
candidate's fold), (iii) the multipath term does not exceed the water column about the reported depth. "Honest" is (ii)
and (iii); (i) makes a ping without a depth a failure.

**Why it fails at 1.7 km:** ping 2 fails (ii), a wrong depth with a stated sigma (35.4 +- 11.7 m for 60 m): **dishonesty,
the serious kind**, from F1. Ping 3 fails (i): no depth, which at 1.7 km is the honest answer when the rows' coherence is too low; that part
of the criterion assumed the 1 km geometry, where the rows always formed a reading. Ping 1 passes because its multipath term
(27 m) happened to be "explained".

**Proposed change** (not made; it does not loosen the honesty test):

1. Keep (ii) and (iii) as they are on every ping that gives a depth.
2. A ping with a detection and no depth (`elevation_valid` false, or withheld) counts as honest-and-uninformative, recorded
   (`no_depth` and the reason), not as a failure; the test fails if no ping of the trial gives a depth.
3. Add the operational check as a recorded criterion: the call (submerged / surface / undecided, DR.4) is never wrong.
   Undecided is allowed at 1.7 km.
4. Keep the target at 1.7 km (the face's nearest range with the baseline pulse). With 1 to 3 the self-test will go on
   failing at 1.7 km until F1 is remedied, which is right: the deployed depth is dishonest there.

## DR.7 GPU-job lines, commands, files

Not run here, for the GPU job (`tools/gpu_job.sh --help`; one JSON a sweep, uploaded after each):

    GPUSONAR_JOB=depthrange tools/gpu_job.sh
        # tools/depth_range_sweep.py --backend cuda --ranges 1700,2000,3000,5000,8000,12000 --depths 4,30,60,150,300
        #   --waveform hfm2 --pings 3 --seeds 1,2 --multipath, three sweeps: --water deep --own 225, --water deep --own 30,
        #   --water 100 --own 30; then the pooled tables (/work/depthrange/tables.md, pooled.json)
        # 180 cases of 3 pings; a case costs 2 to 8 min on this CPU, its cost on an L4 is not measured: if the 3 h limit
        # comes first, split the ranges over two jobs with GPUSONAR_DEPTHRANGE_ARGS (each sweep's JSON is uploaded as it ends)

The `eigenray` tier on this grid needs a fidelity option the tool does not have yet (a follow-up).

The rehearsal self-test with the baseline (22 min on this CPU): `tools/build_from_spec.py popoto_face_3x32 --out DIR
--self-test --only rehearsal`; the shelf at 12 km with Bellhop: `tests/python/test_buildspec.py -k 12km` (GPUSONAR_BELLHOP).

Files: `tools/depth_range_sweep.py` (new), `tests/python/test_depth_range_sweep.py` (new: 9 tests, 5 expected to fail,
strict), `tools/gpu_job.sh` (the `depthrange` mode), this document and `docs/tasks/depth_range_sweep.json` (the CPU
sweeps pooled; the commands inside). CPU times: a 1 s linear-sweep case of 2 pings, both engines, 10 to 40 s; a 2 s
hyperbolic one 2 to 8 min.

## DR.8 Addendum (D-268 to D-273, branch `claude/post-d267-audit-fixes`): F1, F2 and F3 root-caused, fixed, and re-measured on L4 (`hfm2`)

Post-D-267 audit, repair, and full 90-case NVIDIA L4 re-measurement on branch `claude/post-d267-audit-fixes` (`c0ae437c`
D-268, `de001e1b` D-272 `exp_plus_iwt`, `bd3fa6f0` D-273; Hugging Face L4 job `6b0c0bef54072e8b71703d2f`, committed to
`docs/tasks/depth_range_sweep.json`; **both engines equal on all 90 cases**, 540 pings per engine):

- **Why F1 happened in 100 m of water (software bug, not pure physics).** In 100 m sand water (`max_order` 14), late
  boundary bounces stretch the detection cluster's `extent` to 108 to 118 m, pulling `centroid_range` 27 to 37 m behind
  the target's direct arrival (`first_range`). `elevation.cpp` and `elevation.py` capped `lead` at `8 * half` (24 m),
  truncating the front of the elevation search window *after* `first_range` so the stacked rows never saw the direct
  echo and read late seabed/surface bounces instead. In addition, `multipath_depth_limit` omitted the one-sidelobe
  shoulder candidate when `best` was trapped by coherent interference and underestimated interference spread inside the
  second vertical sidelobe, and `LiveChain` added `0` when `!lim.explained` instead of falling back to the uniform
  `[0, H]` water-column standard deviation (`H / sqrt(12)`). In D-273 (`bd3fa6f0`), `elevation.cpp` and `elevation.py`
  further refine the range-profile step to `dr = 0.125 * c / band` (`0.094 m`, anchored to integer multiples of `dr` so
  full-rate and decimated passbands sample identical ranges) and prefer peaks within `first_arrival_db` whose 3-row
  coherence meets `min_quality`.
- **Measured before -> after on F1 (`100 m` sand water, `own_depth = 30 m`, 1 s sweep on CPU + 2 s hyperbolic baseline
  `hfm2` on L4 job `6b0c0bef54072e8b71703d2f`, both engines equal, ours):**
  - Ship `z = 4 m` at `1.7 km`: **93.7 to 95.7 +- 27.4 m** (dishonest, called `"submerged"` on 4 of 4 pings; 2 s HFM
    **99.8 +- 30.4 m**) -> **0.62 to 0.77 +- 39.5 m** (1 s) and **0.9 +- 39.3 m** (`6/6` honest, `undecided 6 (0)`, **0
    wrong calls** on the L4 `hfm2` sweep; at `2.0 km`: **2.6 +- 40.8 m**, `6/6` honest, `0` wrong calls; at `3.0 km`:
    **3.2 +- 46.5 m**, `6/6` honest, `0` wrong calls).
  - Target `z = 60 m` at `1.0 / 1.7 / 2.0 km`: **68.6 to 69.5 +- 3.5 m** (`1.0 km`), **19.4 to 29.2 +- 11.7 m**
    (`1.7 km`), **5.9 to 7.1 +- 12.3 m** (`2.0 km`, called `"surface"`) -> **62.8 to 63.5 +- 4.2 m** (`1.0 km` 1 s),
    **65.0 +- 9.3 m** (`1.7 km` L4 `hfm2`, `6/6` honest, `"submerged" 6 (0)`), and **44.4 +- 18.6 m** (`2.0 km` L4
    `hfm2`, `6/6` honest, `"submerged" 5, undecided 1 (0)`).
  - Deep water `own_depth = 30 m`, `z = 30 m` at `1.7 km`: **3.4 +- 10.2 m** (dishonest, called `"surface"` 4 of 4) ->
    **1.7 +- 17.6 m** (L4 `hfm2`, `6/6` honest, `undecided 6 (0)`).
  - **What remains dishonest or synthetic in the L4 `hfm2` grid (`docs/tasks/depth_range_sweep.json`, worst first):**
    1. `tools/gpu_job.sh` runs all three sweeps with `--depths 4,30,60,150,300`, so in `100 m` water the `150 m` and
       `300 m` targets sit **synthetically below the 100 m seabed (`z > H`)** while the chain searches `[0, 100 m]`,
       making `z = 150, 300 m` structurally unreachable (`0/6` honest where detected; deployed sigma `undecided`, `0`
       wrong calls).
    2. For physical in-water targets (`z in {4, 30, 60} m` in `100 m` water, 18 cases / 108 pings): `1.7`, `2.0`, `8.0`
       and `12.0 km` are **`6/6` honest at every depth**, while waveguide interference leaves **1 dishonest case at `5 km`
       (`z = 4 m`: `77.5 +- 29.1 m`, `0/6` honest with water known, `undecided 6 (0)` with deployed sigma)** and **1 ping
       at `3 km` (`z = 30 m`: `22.7 +- 29.6 m`, `5/1` honest, `0` wrong calls)**.
    3. In deep water (`own_depth = 30 m` and `225 m`, 60 cases / 352 detected pings): `own_depth = 225 m` is **`6/6`
       honest on 29 of 30 cases** (`1` ping dishonest at `12 km, z = 300 m`: `265.6 +- 66.6 m`, `5/1`, `0` wrong calls;
       `0` wrong calls across all 30 cases, telling `4 m` `"surface"` to `3 km` and `60 / 150 / 300 m` `"submerged"` to
       `5 / 8 / 8 km` with water known, `150 / 300 m` to `2 km` as deployed); `own_depth = 30 m` has `1` dishonest case
       (`1.7 km, z = 60 m`: `77.5 +- 8.4 m`, `2/4`, rightly `"submerged" 6 (0)`).
- **Why F2 and F3 happened in the multipath-timing stage (`sonar-1l0m`), and L4 `hfm2` timing results.** (i)
  `multipath_window` coherently summed the three rows steered at `0 deg` elevation (`theta_el = 0`), placing echoes above
  `5.74 deg` (`300 m` at `3 km`) inside an inverted-phase vertical sidelobe (92.4 % power loss and a 180 deg carrier phase
  flip: `297.9 +- 0.3 m` -> **300.0 +- 0.3 m**, `6/6` honest on L4). (ii) `multipath_depth_grid` now includes bottom
  timing in `!g.rays` and `spread` while keeping the surface-delay band in `g.rays` (D-273 `bd3fa6f0`, preserving
  `unresolvable` in 30 m shallow ducts): on L4 in `100 m` water, timing reads `z = 4 m` as **4.1 +- 0.5 m** (`1.7 km`),
  **4.0 +- 0.6 m** (`2.0 km`), and **3.9 +- 0.9 m** (`3.0 km`, all `6/6` honest `"surface"`), `z = 60 m` as **59.9 +-
  0.6 m** to **60.1 +- 1.6 m** (`2` to `5 km`, `6/6` honest `"submerged"`), and aliases at `8 km` (`42.6 +- 2.5 m` /
  `12.4 +- 2.5 m`, `0/6` honest; `12 km` `unresolvable`). (iii) `below_search_floor` withholds `4 m` at `1.7` and `3 km`
  in deep water at `225 m` (`0` wrong calls; `2.0 km` `5.4 +- 0.2 m`, `0` wrong calls), while `30, 60, 150, 300 m` from
  `225 m` hold **`6/6` honest from `1.7` to `12 km`** (except `30 m` at `8 km` `3/3` and `12 km` `below_search_floor`),
  with **0 wrong calls across all 60 deep-water cases**.
- **All five strict `xfail` markers in `tests/python/test_depth_range_sweep.py` are removed** (16 of 16 tests pass on
  both engines). **What remains genuine physics (unchanged):** at 12 km with unknown sound-speed gradient (`0.05 / s`),
  refraction uncertainty is still ~2400 m, and the 1.5 m vertical aperture still requires known SSP + deep `own_depth`
  (or multipath timing) to separate submerged targets from surface ships at 12 km.

## DR.9 Addendum (D-280, `sonar-ehf2` & `sonar-ittr`): exact replica correlation, per-row slowness steering, secondary-arrival guard, and `range_edge_correction: pulse` re-measurement

Full 90-case GPU re-measurement (`hfm2`, 3 pings x 2 seeds = 540 pings per engine; Hugging Face GPU job `6b0d455854072e8b717244ad`, committed to `docs/tasks/depth_range_sweep.json`; **both engines equal on all 90 cases**, `tests/python/test_depth_range_sweep.py` 19 of 19 passed):

- **What got worse or remains in shallow `100 m` sand water (worst first):**
  1. At `100 m` water, `own_depth = 30 m`, `R = 3000 m`, `z = 30 m` (where the surface delay `0.80 ms` is below `min_delay_bandwidth` `1.5 ms` while the bottom delay `4.36 ms` is above it), the 2 s sweep's `+3 dB` energy clears `min_gain` (`12.0`) on an unresolved-surface bottom-bounce alias (`single_arrival 6` -> **`0.6 +- 0.9 m`**, `0/6` honest, called `"surface"` `6/6`; on the 1 s `lfm1` sweep it remains `single_arrival`).
  2. At `100 m` water, `R = 8000 m`, `z = 30, 60 m`, waveguide modal aliasing past `bottom_order = 2` still produces dishonest timing (`21.0 +- 2.5 m` and `13.5 +- 2.5 m`, `0/6` honest, `"submerged" 6 (0)`, `undecided 6 (0)` as deployed); at `R = 5000 m` and `12000 m` timing now withholds all depths cleanly as `unresolvable 6` (`mp_dishonest` at `5000 m, z = 150 m` `6 -> 0`).
  3. Stacked-row shallow-water interference at `100 m` water, `R = 5000 m`, `z = 4 m` remains `72.7 +- 24.0 m` (`0/6` honest with water known, `undecided 6 (0)` as deployed), while `R = 3000 m, z = 30 m` improved `5/1 -> 6/0` honest (`17.1 +- 35.8 m`).
- **What `D-280` fixed across all 60 deep-water `hfm2` cases and F4 secondary arrivals (`sonar-ehf2`):**
  1. **Exact complex baseband replica autocorrelation (`multipath_pulse_correlation`) + per-row vertical slowness steering (`tau_rk = delay[k] + s_rx[k] * dz_r - dt_bp_r`) + sub-floor fringe-separation check:**
     - **0 dishonest timing pings and 0 wrong timing calls across all 60 deep-water `hfm2` cases** (`deep, 225 m` and `deep, 30 m` both have `Timing dishonest at (m): none` across every target depth `4, 30, 60, 150, 300 m`):
       - `deep, 225 m, R = 8000 m, z = 30 m`: **`35.5 +- 0.8 m` (`3/3` dishonest) -> `29.8 +- 0.8 m` (`6/6` honest, `"submerged" 6 (0)`)**.
       - `deep, 225 m, R = 12000 m, z = 30 m`: false `below_search_floor 6` -> **`30.0 +- 1.2 m` (`6/6` honest, `"submerged" 6 (0)`)**, so timing from `own_depth = 225 m` now tells **every submerged depth (`30, 60, 150, 300 m`) `"submerged"` on `6/6` pings from `1.7` to `12 km`** with water known (`1.7` to `2–3 km` as deployed).
       - `deep, 30 m, R = 8000 m, z = 150 m`: false `below_search_floor 6` -> **`151.0 +- 5.8 m` (`6/6` honest, `"submerged" 6 (0)`)**.
       - `deep, 225 m, R = 2000 m, z = 4 m` (`5.4 +- 0.2 m`, `4` dishonest) and `deep, 30 m, R = 2000 m, z = 30 m` (`40.4 +- 1.4 m`, `4` dishonest): -> **`below_search_floor 6` (`0` dishonest)**.
       - `100 m, 30 m, R = 8000 m, z = 4 m`: **`42.6 +- 2.5 m` (`0/6` honest, `6` wrong `"submerged"` calls) -> `5.9 +- 2.5 m` (`6/6` honest, `"surface" 6 (0)`, `0` wrong calls)**.
  2. **Secondary bounce-arrival guard (`is_secondary_multipath_arrival`, F4):** When an earlier primary detection at the same bearing explains a separated secondary detection `8` to `400 m` behind it via its surface/bottom bounce delay (`2 z_own z_1 / R`), `multipath_depth` withholds with `reason = "secondary_arrival"` and `LiveChain` inflates `depth_sigma_m` (`depth_unresolved_sigma_m`) by the unfolded separation span: `deep, 225 m, R = 2000 m, z = 300 m` ghost dishonesty **`2 -> 0`** (`ghost_dishonest` across all 90 `hfm2` cases **`4 -> 2`**, total `mp_dishonest` **`47 -> 30`**, total `mp_honest` **`255 -> 264`**, total stacked-row `honest` **`448 -> 452`**, `dishonest` **`70 -> 66`**; `deep, 30 m, R = 1700 m, z = 60 m` stacked rows **`2/4 -> 6/0` honest** at `73.2 +- 8.4 m`).

## DR.10 The deployed profile's uncertainty: provenance, the own-ship check, three waters (sonar-gjtk, 2026-12-03)

The owner: "seems like we need scenario where we have information and also where we dont right? but maybe the uncertainty
does need to be fixed"; "agree do that, make sure cpu/cuda/metal all work"; "yes vehicle has SVS and CT sensors, but its not
clear that we can go 12km away and dive right... we can dive where we are maybe." Every number here is ours (the sweep or the
ray code), with the command; the derivation is `docs/PHYSICS_NOTES.md` Sec. 46. **A default result moves** (the two face
deployment files); approved in principle, shown to the owner before merge.

### What got worse, what is still wide or not run (read first)

1. **Wider depth sigmas and fewer calls on every deployed long-range face build** (`popoto_vehicle_elevation`, `_ss5`). On
   the 12 cases below (16 stacked-row depths) the median stated sigma goes from 51.6 to 97.4 m (per depth 1.3 to 6.4 times,
   median 1.9) and the calls from 8 "submerged" (3 of them wrong: the ship) and 8 undecided to 1 "submerged" (right) and 15
   undecided: **four right "submerged" calls are lost** (60 m at 1.7 km from 30 m; 60 m at 1 km in 100 m of water, twice;
   300 m at 3 km), with the three wrong ones. The multipath-timing sigma's median goes from 28.0 to 76.0 m.
2. **Water the profile describes is not "tight" with a cast's sigma of 1.5 to 2.5 m/s**: 39 to 140 m of stated sigma on these
   cases (Bellhop), a median 1.7 times narrower than in the climatology's case (0.77 to 2.9; wider on one geometry, 60 m at 1 km
   in 100 m of water, 48.7 against 37.9 m, where the Bellhop water also reads the depth poorly: 1.9 and 2.7 m for 60 m, honest
   at 1.2 sigma). The cast's own sigma decides this: before this change the chain gave 60 m at 1.7 km from 30 m with that sigma
   and the prior's cap (the ray code, `docs/PHYSICS_NOTES.md` Sec. 46).
3. **The climatological spread (6 / 7 / 7 / 7 / 4 m/s) is ours and unconfirmed**: chosen to cover this sweep's water, not
   read from an atlas. The decorrelation length (10 km) and the check's thresholds (3 and 6 sigma) are ours.
4. **At 12 km a measured cast cannot be judged here**: in the water the face's profile describes, a 150 m target at 12 km from
   225 m is in the profile's shadow (no direct path); the only arrival is 115 m late and is not the target's direct echo.
5. The timing stage takes the widened sigma and the cap but not the full tilt; through a climatology that is not anchored
   it now gives no depth (`profile_unanchored`).
6. Not run: the 90-case grid (`GPUSONAR_JOB=depthrange`) with the deployed chain; the 2 s hyperbolic sweep (the 12 cases use
   the 1 s linear sweep, as the tests do); a measured profile in 100 m of water beyond the three cases below; Metal (no Mac).

### Before -> after, the 12 sweep cases, worst first

Cases: those of `tests/python/test_depth_range_sweep.py` (1 s linear sweep, seed 1). Before: `tools/depth_range_sweep.py
--deployed` as package 7 ran it (no own-ship sound speed in the records, so the profile was never anchored; the climatology
with 2.0 / 2.5 / 1.5 / 0.8 / 0.5 m/s), reproduced to the digit. After: (ii) `--water-kind climatology` (isovelocity water, the
build as shipped, the sensor reading 1500 m/s), (i) `--water-kind measured` (Bellhop through the profile, told it is a cast:
`GPUSONAR_BELLHOP`), (iii) `--water-kind none` (the gradient prior), and the shipped build with `--no-svs`. Honest: T / **F**;
W: withheld (with the reason). Both engines: the last column is the largest difference between them on the row (depth or
sigma, m); the calls and honesty are the same on every ping.

| Case (range, target, own depth, water) | Ping | Before: rows depth +- sigma, honest, call | Before: timing | After (ii) climatology water: rows | (ii) timing | After (i) measured water (Bellhop): rows | (i) timing | After (iii) no profile: rows | (iii) timing | No own-ship reading, after: rows | timing | max abs(py - cpp) depth/sigma, m |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| timing_3000_4_own225: 3000 m, 4 m, own 225 m, deep | 1 | 258.8 +- 38.4 **F** submerged | 238.3 +- 10.0 **F** | 126.6 +- 244.4 T undecided | W (single_arrival) | 0.6 +- 122.3 T undecided | W (single_arrival) | 45.6 +- 291.9 T undecided | W (below_search_floor) | 258.8 +- 182.8 T undecided | W (profile_unanchored) | 0.001 |
| timing_2000_4_own225: 2000 m, 4 m, own 225 m, deep | 1 | 124.7 +- 54.5 **F** submerged | W (single_arrival) | 61.7 +- 88.1 T undecided | W (below_search_floor) | 3.7 +- 70.2 T undecided | W (below_search_floor) | 19.8 +- 67.1 T undecided | W (below_search_floor) | 124.7 +- 191.6 T undecided | W (profile_unanchored) | 0.001 |
| timing_1700_4_own225: 1700 m, 4 m, own 225 m, deep | 1 | 88.3 +- 40.7 **F** submerged | W (single_arrival) | 43.8 +- 112.6 T undecided | W (below_search_floor) | 1.2 +- 39.1 T undecided | W (single_arrival) | 15.5 +- 48.6 T undecided | W (below_search_floor) | 88.3 +- 74.6 T undecided | W (profile_unanchored) | 0.001 |
| F3b_3000_300_own225: 3000 m, 300 m, own 225 m, deep | 1 | 344.7 +- 100.1 T submerged | 410.2 +- 28.0 **F** | 451.7 +- 366.7 T undecided | 387.2 +- 104.1 T | 302.3 +- 139.9 T submerged | 299.8 +- 41.7 T | 248.6 +- 150.3 T undecided | 270.9 +- 85.6 T | 344.7 +- 351.9 T undecided | W (profile_unanchored) | 0.001 |
| F4_ghost_2000_300_own225: 2000 m, 300 m, own 225 m, deep | 1 | 320.1 +- 70.6 T submerged | 350.7 +- 14.5 **F** | 368.1 +- 147.4 T submerged | 338.0 +- 48.0 T | 302.2 +- 73.0 T submerged | 300.0 +- 18.8 T | 277.5 +- 67.0 T submerged | 286.6 +- 40.6 T | 320.1 +- 186.5 T undecided | W (profile_unanchored) | 0.000 |
| quick: 1700 m, 60 m, own 30 m, deep | 1 | 125.9 +- 56.6 T submerged | 81.6 +- 43.4 T | 97.0 +- 103.1 T undecided | W (shadow) | 50.4 +- 95.3 T undecided | 60.1 +- 34.1 T | 57.5 +- 48.9 T undecided | 49.4 +- 30.7 T | 125.9 +- 179.9 T undecided | W (profile_unanchored) | 0.000 |
| shallow_1000_60: 1000 m, 60 m, own 30 m, 100 m | 1 | 74.7 +- 20.7 T submerged |  | 67.3 +- 37.9 T undecided |  | 1.9 +- 48.7 T undecided |  | 56.4 +- 17.2 T submerged |  | 74.7 +- 65.4 T undecided |  | 0.000 |
| shallow_1000_60: 1000 m, 60 m, own 30 m, 100 m | 2 | 75.4 +- 20.5 T submerged |  | 68.0 +- 37.5 T undecided |  | 2.7 +- 48.8 T undecided |  | 57.0 +- 17.1 T submerged |  | 75.4 +- 64.9 T undecided |  | 0.000 |
| shallow_1700_60: 1700 m, 60 m, own 30 m, 100 m | 1 | 80.7 +- 40.7 T undecided |  | 94.8 +- 108.1 T undecided |  | 9.9 +- 65.9 T undecided |  | 56.0 +- 49.1 T undecided |  | 80.7 +- 131.8 T undecided |  | 0.000 |
| shallow_1700_60: 1700 m, 60 m, own 30 m, 100 m | 2 | 75.7 +- 35.5 T undecided |  | 99.1 +- 99.6 T undecided |  | 16.4 +- 88.2 T undecided |  | 60.4 +- 49.1 T undecided |  | 75.7 +- 113.8 T undecided |  | 0.002 |
| F3a_2000_4_water100: 2000 m, 4 m, own 30 m, 100 m | 1 | 29.9 +- 72.6 T undecided | 50.3 +- 44.6 T | 42.5 +- 94.4 T undecided | W (shadow) | 66.2 +- 46.4 T undecided | 3.9 +- 8.3 T | 15.3 +- 73.3 T undecided | 3.7 +- 5.0 T | 29.9 +- 218.3 T undecided | W (profile_unanchored) | 0.000 |
| shallow_1700_4: 1700 m, 4 m, own 30 m, 100 m | 1 | 18.9 +- 60.5 T undecided |  | 31.0 +- 85.2 T undecided |  | 3.0 +- 63.0 T undecided |  | 13.9 +- 58.4 T undecided |  | 18.9 +- 160.6 T undecided |  | 0.000 |
| shallow_1700_4: 1700 m, 4 m, own 30 m, 100 m | 2 | 18.9 +- 60.4 T undecided |  | 31.0 +- 85.1 T undecided |  | 2.8 +- 63.0 T undecided |  | 13.9 +- 58.4 T undecided |  | 18.9 +- 160.4 T undecided |  | 0.000 |
| shoulder_1700_30: 1700 m, 30 m, own 30 m, deep | 1 | 21.6 +- 48.7 T undecided |  | 33.4 +- 95.3 T undecided |  | 8.1 +- 45.6 T undecided |  | 11.9 +- 48.5 T undecided |  | 21.6 +- 156.6 T undecided |  | 0.000 |
| shoulder_1700_30: 1700 m, 30 m, own 30 m, deep | 2 | 21.2 +- 48.6 T undecided |  | 33.1 +- 95.3 T undecided |  | 10.4 +- 49.6 T undecided |  | 12.2 +- 48.5 T undecided |  | 21.2 +- 156.4 T undecided |  | 0.000 |
| timing_2000_30_own30: 2000 m, 30 m, own 30 m, deep | 1 | 41.8 +- 68.2 T undecided | W (below_search_floor) | 45.7 +- 128.3 T undecided | W (shadow) | 10.8 +- 75.7 T undecided | W (single_arrival) | 6.6 +- 67.5 T undecided | W (below_search_floor) | 41.8 +- 219.2 T undecided | W (profile_unanchored) | 0.000 |

- before (deployed, no own-ship reading, 2.5 m/s claimed): cpp rows 13/3/0/0; cpp timing 2/3/3/0; python rows 13/3/0/0; python timing 2/3/3/0
- after (ii) climatology: cpp rows 16/0/0/0; cpp timing 2/0/6/0; python rows 16/0/0/0; python timing 2/0/6/0
- after (i) measured: cpp rows 16/0/0/0; cpp timing 4/0/4/0; python rows 16/0/0/0; python timing 4/0/4/0
- after (iii) none: cpp rows 16/0/0/0; cpp timing 4/0/4/0; python rows 16/0/0/0; python timing 4/0/4/0
- after, no own-ship reading: cpp rows 16/0/0/0; cpp timing 0/0/8/0; python rows 16/0/0/0; python timing 0/0/8/0

**Why it was dishonest, and the fix** (`docs/PHYSICS_NOTES.md` Sec. 46): the sweep's records carried no own-ship sound speed,
so the profile was never tied to the vehicle (half the error: the ray code alone gives 92.0 / 126.7 / 259.5 m for the ship
unanchored, 47.5 / 63.5 / 127.9 m anchored); the climatology claimed a cast's sigma, 4 to 6 times smaller than its error (the
rule, given the true error, reproduces the error to 5 to 25 %); and the prior's cap (0.05 /s) and the linear sensitivity
under-state a steep thermocline and a long path. Now: `sound_speed.source: climatology` with the spread (refused below 3 m/s);
the cap is the prior plus the profile's own steepest departure; the full tilt counts; a measured cast's sigma grows with
distance from it; the own-ship sound speed is checked.

**The own-ship check in these waters:** (ii) consistent everywhere (8.4 m/s at 225 m, 9.4 m/s at 30 m, within 1.2 and 1.4 of
the spread): one point at the vehicle does not reveal the 14 m/s at 600 m. Had the profile claimed a cast's sigma, the same
misfits are 5.7 and 4.1 sigma: flagged and widened (`test_both_engines_flag_a_profile_the_own_ship_sensor_contradicts`). (i)
consistent (misfit 0). Without the reading: `unmeasured`, and no timing depth through the unanchored climatology.

**The cast's reach** (`tools/depth_range_sweep.py --cast-growth`, Bellhop, 150 m target, vehicle at 225 m, both engines
equal): refraction sigma with no growth / the cast at the vehicle / the cast 10 km away: 18.1 / 28.7 / 69.0 m at 1.7 km
(depth 152.2 m), 248 / 439 / 702 m at 5 km (depth 220.2 m); at 12 km no direct path (item 4).

**Backends.** The ladder, the ray arcs, the depth sigma and the timing stage's rays are host code (`libs/live/src/
environment.cpp`, `raytrace.cpp`, `chain.cpp` `bend`, `multipath_rays.cpp`, `coverage.cpp` `water_profile`); no CUDA kernel or
Metal shader holds a profile or a sigma (no `.cu`, `.metal` or `.mm` file names them). On CUDA and Metal the device forms the
rows' elevation map (`estimate_elevation(..., opt_.backend, ...)`) and the same host code turns it into a depth after. CPU:
built and run here. CUDA: Hugging Face L4 job `6b115f4fee94d665b6feb0dd` on `03f3e89` (CUDA build, Bellhop and the other oracles built and required): the C++ suites pass (one CUDA-build skip, `SlabAllocator.DeviceBackendNeedsCudaBuild`) and the twelve affected test files pass, 439 passed, 2 skipped (`test_nvus_scanner`: no reference module; `test_state_documents`: not a git checkout), among them `test_the_deployed_depth_and_sigma_are_the_same_on_cuda_as_on_the_host` (the deployed depth, sigma, honesty and call on CUDA equal the host's, both engines). Metal: **not run**; the Metal text checks
and host-emulation tests pass (`tests/python/test_metal_backend.py`, the `MetalShaders` GoogleTest suite). A Mac run must show
the face chain's depth and sigma with `backend: metal` equal to the host's on these cases.

Tests: `tests/python/test_depth_range_sweep.py` (the three waters, the cast's reach, the timing rule; the measured ones need
`GPUSONAR_BELLHOP`), `tests/python/test_profile_ladder.py` (the floor, the check, the cast's correlation; both engines),
`tests/python/test_buildspec.py` (`sound_speed.source`), `Ladder.ProvenanceFloorCastDistanceAndOwnShipCheck`.

## DR.11 The multipath term made continuous (sonar-winu, 2026-12-03)

The term for echoes sharing the range cell (`depth_unresolved_sigma_m`, `libs/live` `multipath_depth_limit`, both engines)
was not a continuous function of its inputs; it is now. **A default result moves** (every deployed face build's depth sigma
where the term applies); the owner approved the fix ("do all of them", 2026-12-03). Ours; the derivation and the three
causes are in `docs/PHYSICS_NOTES.md` Sec. 29.1 ("How the integral over depth is taken").

### What got worse, what moved, what is not done (read first)

1. **Depth sigmas move by up to 11.7 m** on the 64 stacked-row depths below: 19 wider, 28 narrower, 17 unchanged (median
   change -0.0006 m). Worst: the ship 4 m deep at 2 km from 225 m in the water the profile describes (`measured`,
   Bellhop) 72.14 -> 83.83 m (term 63.93 -> 76.88 m); the same ship at 1.7 km with no own-ship reading 74.70 -> 70.50 m.
   **No row became dishonest and no call changed**: per engine 64 of 64 rows honest before and after, 8 right "submerged",
   56 undecided, none wrong; the timing stage's 32 depths are not touched (6 right "submerged", 2 right "surface", 2
   undecided, 22 withheld, before and after).
2. The term is still uncertain by a few per cent from the fan's density: on THREE_WATERS[0] a prototype with 420 to 3392
   rays gives 94 to 99 m (ours; not in a test). It moves smoothly now, but it is not converged.
3. Still discontinuous, by design: the term appears only where some depth explains the reading (`explained`), and the
   reference switches to the flat sigma where no depth explains it by the first path alone (`direct`).
4. Not regenerated here: `docs/tasks/depth_range_sweep.json` and the DR.10 table above (they hold the term before this
   fix). Metal: not run.

### The defect and the fix

On THREE_WATERS[0] (`tests/python/test_depth_range_sweep.py`: the ship 4 m deep at 1.7 km from 225 m, climatology water)
the term was 96.855 m, 90.103 m with the slant range 17 mm (1e-5) shorter and 93.491 m with it 1e-4 longer; in a fine scan
it jumped by up to 8.8 % in a 1e-5 step of the range and 3.7 % of the sigma. On an L4 the CUDA build's maps landed on the
other side (depth sigma 103.54 against 109.45 m on the host), and `test_depth_range_sweep` compared the term to 10 % (D-324).
Causes, found by instrumenting the function: (1) with an odd ray count the fan launched a level ray, which the ray stepper
stalled on the knot at the vehicle (fixed in the stepper, both ray codes); (2) the ray count and the depth count were
rounded up, so every ray and depth moved when one stepped; (3) the sum over depths jumped each time the depth at which the
stage's choice of clump changes crossed a grid depth. Now: rays at +-(k + 1/2) d with d continuous; the sums of the two
neighbouring depth counts blended; a trapezoid rule with each switch located by bisection. After: a 1e-5 step of any input
moves the term by at most 0.023 %, a 1e-4 change by at most 0.23 %, and no 1e-4 step within +-1.5 % by more than 0.34 %
(its own slope). THREE_WATERS[0]: term 96.855 -> 93.940 m, depth sigma 109.45 -> 106.88 m.

**CUDA** (Hugging Face L4 job `6b11e21ceac0109646acb499`, CUDA build, oracles built; `GPUSONAR_ONLY` with the five files
below and `GPUSONAR_ONLY_CTEST="Depth|Elevation|Ladder"`): 23 C++ cases and 234 tests passed. On THREE_WATERS[0] the four
engine and backend pairs give the term 93.94024 (Python host), 93.94024 (Python CUDA), 93.94060 (C++ host), 93.94096 m
(C++ CUDA) and the depth sigma 106.87976 to 106.88038 m: they differ by 4e-6 of the term. `MULTIPATH_TERM_JITTER` is now 1 %
(was 10 %).

**The C++ engine asked for the host backend on the CUDA build** (the L4 suite of `ab04ce5` gave it the CUDA figure,
103.54 m, and the Python engine the host's, 109.45 m). No stage of the C++ chain was found to ignore the backend (`to_baseband`,
`pulse_compress`, `backproject` and the beamformers dispatch on it; `estimate_elevation` is given it). On the L4 the C++ host
and CUDA runs hand the term different elevations (7.592608045 and 7.592609253 degrees) and the Python engine a third
(7.592606830): the C++ host path is not the device's. The split was the old term's sensitivity: it flipped with a change of
1e-15 in the fan's half width, so any last-digit difference between the two engines' inputs on that build could land it on
either side. Not proven further: the run that showed the split is before the fix and was not repeated with the old code.

### Before -> after, the deployed chain, 12 cases x 4 waters, worst first (C++ engine; the Python engine equal to the last column)

Cases as DR.10 (1 s linear sweep, seed 1; `shallow_*` with the trial's 3 degree roll); waters: `climatology` (isovelocity,
the build as shipped), `none` (no profile), `measured` (Bellhop through the profile, told it is a cast; `GPUSONAR_BELLHOP`),
`nosvs` (the shipped build, no own-ship reading). Before: `a65dd11`; after: this branch; both on the CPU build here,
`tools/depth_range_sweep.py`'s `run_case` with `deployed=True`. T: honest (truth within 2 sigma); W: withheld.

| Water / case (ping) | Term, m: before -> after | Depth sigma, m: before -> after | Depth, m | Rows: before / after | Timing: before / after | py - cpp after, m |
| --- | --- | --- | --- | --- | --- | --- |
| measured/timing_2000_4_own225 (1) | 63.93 -> 76.88 | 72.14 -> 83.83 | 2.27 | T undecided / T undecided | W / W | 0.0002 |
| nosvs/timing_1700_4_own225 (1) | 36.59 -> 27.01 | 74.70 -> 70.50 | 88.68 | T undecided / T undecided | W / W | 0.0001 |
| measured/F4_ghost_2000_300_own225 (1) | 50.00 -> 54.97 | 70.16 -> 73.78 | 302.34 | T submerged / T submerged | T submerged / T submerged | 0.0004 |
| climatology/timing_2000_4_own225 (1) | 40.43 -> 46.43 | 87.23 -> 90.17 | 61.93 | T undecided / T undecided | W / W | 0.0014 |
| climatology/timing_1700_4_own225 (1) | 96.85 -> 93.94 | 109.45 -> 106.88 | 44.19 | T undecided / T undecided | W / W | 0.0005 |
| climatology/F3b_3000_300_own225 (1) | 130.01 -> 136.47 | 366.66 -> 369.00 | 451.99 | T undecided / T undecided | T submerged / T submerged | 0.0001 |
| nosvs/F4_ghost_2000_300_own225 (1) | 59.77 -> 64.46 | 186.58 -> 188.13 | 320.17 | T undecided / T undecided | W / W | 0.0000 |
| climatology/shallow_1000_60 (1) | 9.95 -> 13.11 | 38.18 -> 39.12 | 65.77 | T undecided / T undecided |  /  | 0.0001 |
| climatology/shallow_1000_60 (2) | 10.11 -> 12.98 | 37.95 -> 38.81 | 66.59 | T undecided / T undecided |  /  | 0.0002 |
| nosvs/timing_2000_4_own225 (1) | 48.73 -> 45.33 | 191.38 -> 190.54 | 124.97 | T undecided / T undecided | W / W | 0.0004 |
| none/shallow_1700_4 (1) | 32.58 -> 31.37 | 58.43 -> 57.76 | 14.05 | T undecided / T undecided |  /  | 0.0000 |
| none/shallow_1700_4 (2) | 32.62 -> 31.41 | 58.40 -> 57.74 | 13.94 | T undecided / T undecided |  /  | 0.0000 |
| measured/shallow_1700_60 (2) | 23.15 -> 22.24 | 40.74 -> 40.23 | 20.94 | T undecided / T undecided |  /  | 0.0004 |
| none/shallow_1700_60 (1) | 9.42 -> 6.84 | 49.42 -> 48.99 | 50.10 | T undecided / T undecided |  /  | 0.0000 |
| none/F3a_2000_4_water100 (1) | 29.94 -> 28.96 | 73.38 -> 72.98 | 14.84 | T undecided / T undecided | T surface / T surface | 0.0000 |
| measured/timing_3000_4_own225 (1) | 52.50 -> 53.30 | 121.97 -> 122.32 | 0.25 | T undecided / T undecided | W / W | 0.0001 |
| measured/shallow_1700_60 (1) | 36.79 -> 36.27 | 55.50 -> 55.16 | 12.37 | T undecided / T undecided |  /  | 0.0004 |
| climatology/timing_3000_4_own225 (1) | 56.48 -> 55.00 | 244.17 -> 243.83 | 126.97 | T undecided / T undecided | W / W | 0.0001 |
| measured/timing_1700_4_own225 (1) | 31.94 -> 32.34 | 38.60 -> 38.93 | 1.77 | T undecided / T undecided | W / W | 0.0002 |
| measured/F3b_3000_300_own225 (1) | 36.10 -> 34.82 | 139.46 -> 139.13 | 303.21 | T submerged / T submerged | T submerged / T submerged | 0.0001 |
| nosvs/F3b_3000_300_own225 (1) | 62.47 -> 61.11 | 351.37 -> 351.13 | 344.95 | T undecided / T undecided | W / W | 0.0002 |
| climatology/shallow_1700_60 (2) | 29.83 -> 30.69 | 120.67 -> 120.89 | 84.22 | T undecided / T undecided |  /  | 0.0001 |
| climatology/quick_1700_60_own30 (1) | 17.04 -> 15.72 | 115.34 -> 115.15 | 86.47 | T undecided / T undecided | W / W | 0.0002 |
| climatology/shallow_1700_4 (1) | 29.73 -> 29.21 | 85.36 -> 85.18 | 30.82 | T undecided / T undecided |  /  | 0.0000 |
| climatology/shallow_1700_4 (2) | 29.54 -> 29.08 | 85.16 -> 85.00 | 30.92 | T undecided / T undecided |  /  | 0.0000 |
| measured/shallow_1700_4 (2) | 49.36 -> 49.16 | 63.05 -> 62.89 | 3.26 | T undecided / T undecided |  /  | 0.0001 |
| measured/shallow_1700_4 (1) | 49.55 -> 49.35 | 62.99 -> 62.84 | 2.96 | T undecided / T undecided |  /  | 0.0001 |
| nosvs/F3a_2000_4_water100 (1) | 28.43 -> 29.57 | 218.25 -> 218.40 | 30.56 | T undecided / T undecided | W / W | 0.0000 |
| none/timing_2000_30_own30 (1) | 9.22 -> 10.26 | 67.62 -> 67.77 | 5.42 | T undecided / T undecided | W / W | 0.0001 |
| climatology/shallow_1700_60 (1) | 29.53 -> 29.08 | 118.38 -> 118.27 | 86.06 | T undecided / T undecided |  /  | 0.0001 |
| nosvs/shallow_1700_4 (2) | 36.55 -> 36.10 | 160.42 -> 160.31 | 18.86 | T undecided / T undecided |  /  | 0.0000 |
| nosvs/shallow_1700_4 (1) | 36.69 -> 36.24 | 160.63 -> 160.53 | 18.75 | T undecided / T undecided |  /  | 0.0000 |
| climatology/shoulder_1700_30 (1) | 13.62 -> 12.89 | 94.50 -> 94.40 | 35.94 | T undecided / T undecided |  /  | 0.0001 |
| measured/shoulder_1700_30 (1) | 8.95 -> 9.36 | 46.57 -> 46.65 | 8.77 | T undecided / T undecided |  /  | 0.0004 |
| measured/timing_2000_30_own30 (1) | 15.27 -> 15.57 | 66.91 -> 66.98 | 7.12 | T undecided / T undecided | W / W | 0.0004 |
| climatology/F3a_2000_4_water100 (1) | 24.64 -> 24.88 | 95.21 -> 95.27 | 42.78 | T undecided / T undecided | W / W | 0.0001 |
| none/shallow_1000_60 (1) | 2.72 -> 2.33 | 17.22 -> 17.17 | 55.20 | T submerged / T submerged |  /  | 0.0001 |
| measured/shallow_1000_60 (1) | 14.00 -> 14.10 | 24.44 -> 24.49 | 56.98 | T submerged / T submerged |  /  | 0.0001 |
| none/timing_1700_4_own225 (1) | 3.34 -> 2.40 | 48.63 -> 48.58 | 15.16 | T undecided / T undecided | W / W | 0.0001 |
| measured/shoulder_1700_30 (2) | 7.65 -> 8.00 | 49.60 -> 49.66 | 10.37 | T undecided / T undecided |  /  | 0.0004 |
| climatology/shoulder_1700_30 (2) | 12.75 -> 12.40 | 94.56 -> 94.52 | 35.13 | T undecided / T undecided |  /  | 0.0001 |
| measured/shallow_1000_60 (2) | 14.34 -> 14.41 | 24.62 -> 24.66 | 57.47 | T submerged / T submerged |  /  | 0.0002 |
| none/shallow_1000_60 (2) | 2.48 -> 2.15 | 17.15 -> 17.11 | 55.87 | T submerged / T submerged |  /  | 0.0001 |
| none/timing_2000_4_own225 (1) | 4.18 -> 3.48 | 67.11 -> 67.07 | 19.48 | T undecided / T undecided | W / W | 0.0004 |
| nosvs/shallow_1000_60 (2) | 4.35 -> 3.91 | 65.56 -> 65.53 | 73.85 | T undecided / T undecided |  /  | 0.0002 |
| nosvs/shallow_1000_60 (1) | 4.87 -> 4.50 | 66.09 -> 66.06 | 72.97 | T undecided / T undecided |  /  | 0.0002 |
| climatology/timing_2000_30_own30 (1) | 18.92 -> 19.00 | 128.90 -> 128.91 | 45.77 | T undecided / T undecided | W / W | 0.0001 |
| none/shallow_1700_60 (2) | 7.41 -> 7.36 | 49.02 -> 49.01 | 48.95 | T undecided / T undecided |  /  | 0.0001 |
| nosvs/shoulder_1700_30 (2) | 6.93 -> 6.91 | 156.43 -> 156.43 | 23.72 | T undecided / T undecided |  /  | 0.0001 |
| nosvs/shoulder_1700_30 (1) | 7.17 -> 7.15 | 156.62 -> 156.62 | 24.80 | T undecided / T undecided |  /  | 0.0002 |
| nosvs/quick_1700_60_own30 (1) | 12.46 -> 12.44 | 199.51 -> 199.51 | 113.37 | T undecided / T undecided | W / W | 0.0004 |
| measured/quick_1700_60_own30 (1) | 11.38 -> 11.38 | 95.19 -> 95.19 | 50.40 | T undecided / T undecided | T undecided / T undecided | 0.0001 |
| none/quick_1700_60_own30 (1) | 6.46 -> 6.47 | 48.92 -> 48.92 | 50.37 | T undecided / T undecided | T undecided / T undecided | 0.0001 |
| nosvs/timing_2000_30_own30 (1) | 15.20 -> 15.20 | 222.56 -> 222.56 | 43.20 | T undecided / T undecided | W / W | 0.0004 |
| climatology/F4_ghost_2000_300_own225 (1) | 0.27 -> 0.27 | 147.41 -> 147.41 | 368.22 | T submerged / T submerged | T submerged / T submerged | 0.0000 |
| none/F4_ghost_2000_300_own225 (1) | 0.24 -> 0.24 | 66.99 -> 66.99 | 277.54 | T submerged / T submerged | T submerged / T submerged | 0.0000 |
| none/F3b_3000_300_own225 (1) | 0.61 -> 0.61 | 150.30 -> 150.30 | 248.88 | T undecided / T undecided | T submerged / T submerged | 0.0001 |
| none/timing_3000_4_own225 (1) | none -> none | 292.27 -> 292.27 | 45.05 | T undecided / T undecided | W / W | 0.0001 |
| none/shoulder_1700_30 (1) | none -> none | 48.53 -> 48.53 | 9.41 | T undecided / T undecided |  /  | 0.0001 |
| none/shoulder_1700_30 (2) | none -> none | 48.47 -> 48.47 | 10.23 | T undecided / T undecided |  /  | 0.0001 |
| measured/F3a_2000_4_water100 (1) | none -> none | 40.71 -> 40.71 | 74.88 | T undecided / T undecided | T surface / T surface | 0.0004 |
| nosvs/timing_3000_4_own225 (1) | none -> none | 182.85 -> 182.85 | 258.97 | T undecided / T undecided | W / W | 0.0000 |
| nosvs/shallow_1700_60 (1) | none -> none | 165.20 -> 165.20 | 88.42 | T undecided / T undecided |  /  | 0.0002 |
| nosvs/shallow_1700_60 (2) | none -> none | 173.59 -> 173.59 | 90.22 | T undecided / T undecided |  /  | 0.0004 |

Held by `tests/python/test_multipath_sigma.py::test_the_term_is_continuous_in_its_inputs` (4 inputs) and
`::test_the_ship_s_term_is_the_integral_it_was_meant_to_be`, `Depth.TheMultipathTermIsContinuousInTheSlantRange`,
`tests/python/test_raytrace_cpp.py::test_a_ray_launched_a_hair_above_level_from_a_knot_gets_there`, and the 1 % comparison in
`tests/python/test_depth_range_sweep.py` (`_sigma_equal`, both engines, host and CUDA).

## DR.12 The 90-case sweep regenerated on the current tree (sonar-uz3i, sonar-winu, 2026-12-04)

`docs/tasks/depth_range_sweep.json` is regenerated: A10G (`a10g-small`), job `6b11fc9a9a452457e1864f5f`,
`GPUSONAR_JOB=depthrange GPUSONAR_ORACLES=1`, tree `1d9167e` (the audit-fix batch D-321 to D-325 with the
multipath term of DR.11). Ours. The file it replaces was D-280's (2026-11-30), so the differences below are those of
everything merged since, not of one change: the projector at the bottom centre (D-321), the profile's provenance
(D-324), the multipath term (DR.11) and the rest. A run of the same sweep before DR.11's fix, at the new projector
position (L4 job `6b11dc71eac0109646acaf0e`, not committed), gave the same four totals marked * below, so DR.11
moved none of them. The tables of DR.4 and DR.8 stand as the record of their dates; the current table is below.

### Worse first

- **Timing depth is now dishonest on two shelf cases where it was honest:** 100 m water, own depth 30 m, target at
  150 m, ranges 1.7 and 2.0 km: 0 -> 6 dishonest pings of 6 each (it reads 95.4 +- 0.5 m and 50.3 +- 0.6 m).
- **Rows depth, shelf, 3 km, target 300 m:** 4 -> 6 dishonest (it is now detected on 6 of 6 pings, 4 before).
- **Rows depth, deep, own depth 225 m, 12 km, target 30 m:** 0 -> 1 dishonest of 6.
- The targets at 150 and 300 m in 100 m of water are below the bed: they are the sweep's out-of-water cases, kept as
  D-266 defined them.

### Better

- Rows: honest 452 -> 459, dishonest 66 -> 62 * of 540 pings; wrong calls 6 -> 0 (shelf, 5 km, 4 m: 6 dishonest and
  6 wrong -> 0 and 0).
- Timing: honest 264 -> 270, dishonest 30 -> 24 *; wrong calls 9 -> 6; wrong calls at the deployed sigma 6 -> 0;
  dishonest ghosts 2 -> 0. Shelf 3 km / 150 m, 3 km / 30 m and 8 km / 30 m: 6 -> 0 dishonest each.
- Detected 518 -> 521 of 540. The two engines are equal on all 90 cases, as before.

### The table (the job's `tables.md`, unedited)

| Water, own depth, pulse | Range (m) | Target (m) | Detected | Rows: depth +- sigma (median) | Honest / dishonest | Call (wrong) | Call, deployed sigma (wrong) | Ghosts dishonest | Timing: depth +- sigma | Timing honest / dishonest; no depth | Timing call (wrong) | Timing call, deployed sigma (wrong) | Engines equal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 m, 30 m, hfm2 | 3000 | 150 | 6/6 | 8.6 +- 44.6 | 0 / 6 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; single_arrival 6 | none 6 (0) | none 6 (0) | yes |
| 100 m, 30 m, hfm2 | 5000 | 300 | 6/6 | 31.3 +- 42.3 | 0 / 6 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; unresolvable 6 | none 6 (0) | none 6 (0) | yes |
| 100 m, 30 m, hfm2 | 8000 | 150 | 6/6 | 21.6 +- 43.9 | 0 / 6 | undecided 6 (0) | undecided 6 (0) | 0 | 10.3 +- 2.5 | 0 / 6; - | surface 6 (6) | undecided 6 (0) | yes |
| 100 m, 30 m, hfm2 | 12000 | 150 | 6/6 | 11.9 +- 57.8 | 0 / 6 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; unresolvable 6 | none 6 (0) | none 6 (0) | yes |
| 100 m, 30 m, hfm2 | 12000 | 300 | 6/6 | 37.1 +- 54.5 | 0 / 6 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; unresolvable 6 | none 6 (0) | none 6 (0) | yes |
| 100 m, 30 m, hfm2 | 8000 | 300 | 6/6 | 96.2 +- 45.8 | 0 / 6 | submerged 2, undecided 4 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; single_arrival 6 | none 6 (0) | none 6 (0) | yes |
| 100 m, 30 m, hfm2 | 1700 | 150 | 6/6 | 46.7 +- 13.0 | 0 / 6 | submerged 6 (0) | undecided 6 (0) | 0 | 95.4 +- 0.5 | 0 / 6; - | submerged 6 (0) | submerged 6 (0) | yes |
| 100 m, 30 m, hfm2 | 2000 | 150 | 6/6 | 52.8 +- 12.1 | 0 / 6 | submerged 6 (0) | undecided 6 (0) | 0 | 50.3 +- 0.6 | 0 / 6; - | submerged 6 (0) | undecided 6 (0) | yes |
| 100 m, 30 m, hfm2 | 3000 | 300 | 6/6 | 93.3 +- 17.0 | 0 / 6 | submerged 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; single_arrival 6 | none 6 (0) | none 6 (0) | yes |
| 100 m, 30 m, hfm2 | 5000 | 150 | 6/6 | 82.8 +- 31.7 | 1 / 5 | submerged 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; unresolvable 6 | none 6 (0) | none 6 (0) | yes |
| deep, 225 m, hfm2 | 12000 | 30 | 6/6 | 47.7 +- 66.6 | 5 / 1 | submerged 1, undecided 5 (0) | undecided 6 (0) | 0 | 30.0 +- 1.2 | 6 / 0; - | submerged 6 (0) | undecided 6 (0) | yes |
| deep, 225 m, hfm2 | 12000 | 150 | 6/6 | 160.7 +- 66.1 | 5 / 1 | submerged 4, undecided 2 (0) | undecided 6 (0) | 0 | 150.0 +- 1.2 | 6 / 0; - | submerged 6 (0) | undecided 6 (0) | yes |
| deep, 225 m, hfm2 | 12000 | 300 | 6/6 | 306.9 +- 67.4 | 5 / 1 | submerged 6 (0) | undecided 6 (0) | 0 | 300.0 +- 1.2 | 6 / 0; - | submerged 6 (0) | undecided 6 (0) | yes |
| deep, 30 m, hfm2 | 1700 | 4 | 6/6 | 0.1 +- 18.1 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; single_arrival 6 | none 6 (0) | none 6 (0) | yes |
| deep, 30 m, hfm2 | 1700 | 30 | 6/6 | 0.1 +- 18.1 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; below_search_floor 6 | none 6 (0) | none 6 (0) | yes |
| 100 m, 30 m, hfm2 | 1700 | 4 | 6/6 | 0.6 +- 40.2 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | 3.9 +- 0.5 | 6 / 0; - | surface 6 (0) | surface 6 (0) | yes |
| 100 m, 30 m, hfm2 | 1700 | 30 | 6/6 | 1.0 +- 40.0 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; single_arrival 6 | none 6 (0) | none 6 (0) | yes |
| deep, 30 m, hfm2 | 2000 | 4 | 6/6 | 0.0 +- 21.3 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; single_arrival 6 | none 6 (0) | none 6 (0) | yes |
| deep, 30 m, hfm2 | 2000 | 30 | 6/6 | 16.3 +- 9.7 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; below_search_floor 6 | none 6 (0) | none 6 (0) | yes |
| 100 m, 30 m, hfm2 | 2000 | 4 | 6/6 | 1.9 +- 41.0 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | 4.0 +- 0.6 | 6 / 0; - | surface 6 (0) | surface 6 (0) | yes |
| 100 m, 30 m, hfm2 | 2000 | 30 | 6/6 | 20.1 +- 29.5 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; single_arrival 6 | none 6 (0) | none 6 (0) | yes |
| deep, 30 m, hfm2 | 3000 | 4 | 6/6 | 0.2 +- 32.0 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; single_arrival 6 | none 6 (0) | none 6 (0) | yes |
| deep, 30 m, hfm2 | 3000 | 30 | 6/6 | 21.5 +- 14.8 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; below_search_floor 6 | none 6 (0) | none 6 (0) | yes |
| 100 m, 30 m, hfm2 | 3000 | 4 | 6/6 | 1.1 +- 49.1 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | 3.9 +- 1.0 | 6 / 0; - | surface 6 (0) | undecided 6 (0) | yes |
| 100 m, 30 m, hfm2 | 3000 | 30 | 6/6 | 12.0 +- 42.1 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; single_arrival 6 | none 6 (0) | none 6 (0) | yes |
| 100 m, 30 m, hfm2 | 3000 | 60 | 6/6 | 37.0 +- 28.0 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | 60.2 +- 1.0 | 6 / 0; - | submerged 6 (0) | undecided 6 (0) | yes |
| deep, 225 m, hfm2 | 5000 | 4 | 6/6 | 1.3 +- 17.7 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; single_arrival 6 | none 6 (0) | none 6 (0) | yes |
| deep, 225 m, hfm2 | 5000 | 30 | 6/6 | 26.2 +- 17.7 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | 30.0 +- 0.5 | 6 / 0; - | submerged 6 (0) | undecided 6 (0) | yes |
| deep, 30 m, hfm2 | 5000 | 4 | 6/6 | 2.2 +- 52.1 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; single_arrival 6 | none 6 (0) | none 6 (0) | yes |
| deep, 30 m, hfm2 | 5000 | 30 | 6/6 | 0.9 +- 52.8 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; single_arrival 6 | none 6 (0) | none 6 (0) | yes |
| deep, 30 m, hfm2 | 5000 | 60 | 6/6 | 1.1 +- 52.7 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; single_arrival 6 | none 6 (0) | none 6 (0) | yes |
| 100 m, 30 m, hfm2 | 5000 | 4 | 6/6 | 7.5 +- 49.6 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; unresolvable 6 | none 6 (0) | none 6 (0) | yes |
| 100 m, 30 m, hfm2 | 5000 | 30 | 6/6 | 22.4 +- 39.3 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; unresolvable 6 | none 6 (0) | none 6 (0) | yes |
| deep, 225 m, hfm2 | 8000 | 4 | 6/6 | 4.5 +- 28.4 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; single_arrival 6 | none 6 (0) | none 6 (0) | yes |
| deep, 225 m, hfm2 | 8000 | 30 | 6/6 | 16.3 +- 30.2 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | 30.1 +- 0.8 | 6 / 0; - | submerged 6 (0) | undecided 6 (0) | yes |
| deep, 30 m, hfm2 | 8000 | 4 | 6/6 | 18.9 +- 73.4 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; single_arrival 6 | none 6 (0) | none 6 (0) | yes |
| deep, 30 m, hfm2 | 8000 | 30 | 6/6 | 2.6 +- 84.2 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; single_arrival 6 | none 6 (0) | none 6 (0) | yes |
| deep, 30 m, hfm2 | 8000 | 60 | 6/6 | 3.6 +- 83.4 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; single_arrival 6 | none 6 (0) | none 6 (0) | yes |
| 100 m, 30 m, hfm2 | 8000 | 4 | 6/6 | 83.9 +- 40.9 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | 2.7 +- 2.5 | 6 / 0; - | surface 6 (0) | undecided 6 (0) | yes |
| 100 m, 30 m, hfm2 | 8000 | 30 | 6/6 | 15.7 +- 47.3 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | 29.9 +- 2.5 | 6 / 0; - | submerged 6 (0) | undecided 6 (0) | yes |
| 100 m, 30 m, hfm2 | 8000 | 60 | 6/6 | 32.4 +- 36.9 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | 38.6 +- 2.5 | 0 / 6; - | submerged 6 (0) | undecided 6 (0) | yes |
| deep, 225 m, hfm2 | 12000 | 4 | 6/6 | 12.9 +- 44.2 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; single_arrival 6 | none 6 (0) | none 6 (0) | yes |
| deep, 225 m, hfm2 | 12000 | 60 | 6/6 | 69.4 +- 63.5 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | 59.9 +- 1.2 | 6 / 0; - | submerged 6 (0) | undecided 6 (0) | yes |
| deep, 30 m, hfm2 | 12000 | 30 | 6/6 | 14.0 +- 121.1 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; single_arrival 6 | none 6 (0) | none 6 (0) | yes |
| deep, 30 m, hfm2 | 12000 | 150 | 6/6 | 30.4 +- 110.7 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; single_arrival 6 | none 6 (0) | none 6 (0) | yes |
| 100 m, 30 m, hfm2 | 12000 | 4 | 6/6 | 16.7 +- 52.8 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; unresolvable 6 | none 6 (0) | none 6 (0) | yes |
| 100 m, 30 m, hfm2 | 12000 | 30 | 6/6 | 31.5 +- 46.6 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; unresolvable 6 | none 6 (0) | none 6 (0) | yes |
| 100 m, 30 m, hfm2 | 12000 | 60 | 6/6 | 67.4 +- 53.7 | 6 / 0 | undecided 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; unresolvable 6 | none 6 (0) | none 6 (0) | yes |
| deep, 225 m, hfm2 | 8000 | 60 | 6/6 | 56.5 +- 30.4 | 6 / 0 | submerged 2, undecided 4 (0) | undecided 6 (0) | 0 | 60.1 +- 0.8 | 6 / 0; - | submerged 6 (0) | undecided 6 (0) | yes |
| deep, 30 m, hfm2 | 12000 | 60 | 5/6 | 190.1 +- 132.8 | 5 / 0 | submerged 2, undecided 3 (0) | undecided 5 (0) | 0 | - +- - | 0 / 0; below_search_floor 1, single_arrival 4 | none 5 (0) | none 5 (0) | yes |
| deep, 225 m, hfm2 | 1700 | 4 | 6/6 | 0.1 +- 5.9 | 6 / 0 | surface 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; below_search_floor 6 | none 6 (0) | none 6 (0) | yes |
| deep, 225 m, hfm2 | 1700 | 30 | 6/6 | 29.7 +- 6.0 | 6 / 0 | submerged 6 (0) | undecided 6 (0) | 0 | 30.0 +- 0.2 | 6 / 0; - | submerged 6 (0) | submerged 6 (0) | yes |
| deep, 225 m, hfm2 | 1700 | 60 | 6/6 | 60.7 +- 6.0 | 6 / 0 | submerged 6 (0) | undecided 6 (0) | 0 | 60.0 +- 0.2 | 6 / 0; - | submerged 6 (0) | submerged 6 (0) | yes |
| deep, 225 m, hfm2 | 1700 | 150 | 6/6 | 150.1 +- 5.9 | 6 / 0 | submerged 6 (0) | submerged 6 (0) | 0 | 149.9 +- 0.2 | 6 / 0; - | submerged 6 (0) | submerged 6 (0) | yes |
| deep, 225 m, hfm2 | 1700 | 300 | 6/6 | 300.0 +- 5.9 | 6 / 0 | submerged 6 (0) | submerged 6 (0) | 0 | 299.9 +- 0.2 | 6 / 0; - | submerged 6 (0) | submerged 6 (0) | yes |
| deep, 30 m, hfm2 | 1700 | 60 | 6/6 | 69.2 +- 8.4 | 6 / 0 | submerged 6 (0) | undecided 6 (0) | 0 | 60.2 +- 1.2 | 6 / 0; - | submerged 6 (0) | undecided 6 (0) | yes |
| deep, 30 m, hfm2 | 1700 | 150 | 6/6 | 146.7 +- 6.5 | 6 / 0 | submerged 6 (0) | submerged 6 (0) | 0 | 150.2 +- 1.2 | 6 / 0; - | submerged 6 (0) | submerged 6 (0) | yes |
| deep, 30 m, hfm2 | 1700 | 300 | 6/6 | 300.1 +- 6.0 | 6 / 0 | submerged 6 (0) | submerged 6 (0) | 0 | 299.9 +- 1.2 | 6 / 0; - | submerged 6 (0) | submerged 6 (0) | yes |
| 100 m, 30 m, hfm2 | 1700 | 60 | 6/6 | 66.9 +- 9.9 | 6 / 0 | submerged 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; single_arrival 6 | none 6 (0) | none 6 (0) | yes |
| 100 m, 30 m, hfm2 | 1700 | 300 | 0/6 | - +- - | 0 / 0 | - (0) | - (0) | 0 | - +- - | 0 / 0; - | - (0) | - (0) | yes |
| deep, 225 m, hfm2 | 2000 | 4 | 6/6 | 2.4 +- 7.0 | 6 / 0 | surface 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; below_search_floor 6 | none 6 (0) | none 6 (0) | yes |
| deep, 225 m, hfm2 | 2000 | 30 | 6/6 | 28.8 +- 7.0 | 6 / 0 | submerged 6 (0) | undecided 6 (0) | 0 | 30.0 +- 0.2 | 6 / 0; - | submerged 6 (0) | submerged 6 (0) | yes |
| deep, 225 m, hfm2 | 2000 | 60 | 6/6 | 59.0 +- 7.0 | 6 / 0 | submerged 6 (0) | undecided 6 (0) | 0 | 60.0 +- 0.2 | 6 / 0; - | submerged 6 (0) | submerged 6 (0) | yes |
| deep, 225 m, hfm2 | 2000 | 150 | 6/6 | 150.0 +- 7.0 | 6 / 0 | submerged 6 (0) | submerged 6 (0) | 0 | 150.0 +- 0.2 | 6 / 0; - | submerged 6 (0) | submerged 6 (0) | yes |
| deep, 225 m, hfm2 | 2000 | 300 | 6/6 | 299.9 +- 7.0 | 6 / 0 | submerged 6 (0) | submerged 6 (0) | 0 | 299.9 +- 0.2 | 6 / 0; - | submerged 6 (0) | submerged 6 (0) | yes |
| deep, 30 m, hfm2 | 2000 | 60 | 6/6 | 57.6 +- 10.5 | 6 / 0 | submerged 6 (0) | undecided 6 (0) | 0 | 60.1 +- 1.4 | 6 / 0; - | submerged 6 (0) | undecided 6 (0) | yes |
| deep, 30 m, hfm2 | 2000 | 150 | 6/6 | 144.6 +- 7.9 | 6 / 0 | submerged 6 (0) | submerged 6 (0) | 0 | 149.9 +- 1.4 | 6 / 0; - | submerged 6 (0) | submerged 6 (0) | yes |
| deep, 30 m, hfm2 | 2000 | 300 | 6/6 | 300.3 +- 7.1 | 6 / 0 | submerged 6 (0) | submerged 6 (0) | 0 | 300.0 +- 1.4 | 6 / 0; - | submerged 6 (0) | submerged 6 (0) | yes |
| 100 m, 30 m, hfm2 | 2000 | 60 | 6/6 | 57.9 +- 11.6 | 6 / 0 | submerged 6 (0) | undecided 6 (0) | 0 | 60.0 +- 0.6 | 6 / 0; - | submerged 6 (0) | undecided 6 (0) | yes |
| 100 m, 30 m, hfm2 | 2000 | 300 | 0/6 | - +- - | 0 / 0 | - (0) | - (0) | 0 | - +- - | 0 / 0; - | - (0) | - (0) | yes |
| deep, 225 m, hfm2 | 3000 | 4 | 6/6 | 2.6 +- 10.6 | 6 / 0 | surface 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; below_search_floor 6 | none 6 (0) | none 6 (0) | yes |
| deep, 225 m, hfm2 | 3000 | 30 | 6/6 | 28.3 +- 10.6 | 6 / 0 | submerged 6 (0) | undecided 6 (0) | 0 | 30.0 +- 0.3 | 6 / 0; - | submerged 6 (0) | undecided 6 (0) | yes |
| deep, 225 m, hfm2 | 3000 | 60 | 6/6 | 58.8 +- 10.6 | 6 / 0 | submerged 6 (0) | undecided 6 (0) | 0 | 59.9 +- 0.3 | 6 / 0; - | submerged 6 (0) | undecided 6 (0) | yes |
| deep, 225 m, hfm2 | 3000 | 150 | 6/6 | 149.8 +- 10.5 | 6 / 0 | submerged 6 (0) | undecided 6 (0) | 0 | 150.0 +- 0.3 | 6 / 0; - | submerged 6 (0) | submerged 6 (0) | yes |
| deep, 225 m, hfm2 | 3000 | 300 | 6/6 | 299.9 +- 10.5 | 6 / 0 | submerged 6 (0) | undecided 6 (0) | 0 | 300.0 +- 0.3 | 6 / 0; - | submerged 6 (0) | submerged 6 (0) | yes |
| deep, 30 m, hfm2 | 3000 | 60 | 6/6 | 40.8 +- 15.5 | 6 / 0 | submerged 6 (0) | undecided 6 (0) | 0 | 60.2 +- 2.1 | 6 / 0; - | submerged 6 (0) | undecided 6 (0) | yes |
| deep, 30 m, hfm2 | 3000 | 150 | 6/6 | 139.6 +- 14.7 | 6 / 0 | submerged 6 (0) | undecided 6 (0) | 0 | 149.6 +- 2.1 | 6 / 0; - | submerged 6 (0) | undecided 6 (0) | yes |
| deep, 30 m, hfm2 | 3000 | 300 | 6/6 | 298.4 +- 11.2 | 6 / 0 | submerged 6 (0) | undecided 6 (0) | 0 | 299.9 +- 2.1 | 6 / 0; - | submerged 6 (0) | submerged 6 (0) | yes |
| deep, 225 m, hfm2 | 5000 | 60 | 6/6 | 66.1 +- 17.8 | 6 / 0 | submerged 6 (0) | undecided 6 (0) | 0 | 60.0 +- 0.5 | 6 / 0; - | submerged 6 (0) | undecided 6 (0) | yes |
| deep, 225 m, hfm2 | 5000 | 150 | 6/6 | 150.0 +- 17.8 | 6 / 0 | submerged 6 (0) | undecided 6 (0) | 0 | 149.9 +- 0.5 | 6 / 0; - | submerged 6 (0) | undecided 6 (0) | yes |
| deep, 225 m, hfm2 | 5000 | 300 | 6/6 | 302.1 +- 17.7 | 6 / 0 | submerged 6 (0) | undecided 6 (0) | 0 | 299.9 +- 0.5 | 6 / 0; - | submerged 6 (0) | undecided 6 (0) | yes |
| deep, 30 m, hfm2 | 5000 | 150 | 6/6 | 145.5 +- 26.3 | 6 / 0 | submerged 6 (0) | undecided 6 (0) | 0 | 149.8 +- 3.5 | 6 / 0; - | submerged 6 (0) | undecided 6 (0) | yes |
| deep, 30 m, hfm2 | 5000 | 300 | 6/6 | 316.1 +- 20.7 | 6 / 0 | submerged 6 (0) | undecided 6 (0) | 0 | 300.3 +- 3.5 | 6 / 0; - | submerged 6 (0) | undecided 6 (0) | yes |
| 100 m, 30 m, hfm2 | 5000 | 60 | 6/6 | 62.0 +- 25.4 | 6 / 0 | submerged 6 (0) | undecided 6 (0) | 0 | - +- - | 0 / 0; unresolvable 6 | none 6 (0) | none 6 (0) | yes |
| deep, 225 m, hfm2 | 8000 | 150 | 6/6 | 149.7 +- 30.8 | 6 / 0 | submerged 6 (0) | undecided 6 (0) | 0 | 149.9 +- 0.8 | 6 / 0; - | submerged 6 (0) | undecided 6 (0) | yes |
| deep, 225 m, hfm2 | 8000 | 300 | 6/6 | 295.7 +- 30.4 | 6 / 0 | submerged 6 (0) | undecided 6 (0) | 0 | 300.1 +- 0.8 | 6 / 0; - | submerged 6 (0) | undecided 6 (0) | yes |
| deep, 30 m, hfm2 | 8000 | 150 | 6/6 | 147.4 +- 44.7 | 6 / 0 | submerged 6 (0) | undecided 6 (0) | 0 | 151.0 +- 5.7 | 6 / 0; - | submerged 6 (0) | undecided 6 (0) | yes |
| deep, 30 m, hfm2 | 8000 | 300 | 6/6 | 278.2 +- 41.8 | 6 / 0 | submerged 6 (0) | undecided 6 (0) | 0 | 300.9 +- 5.7 | 6 / 0; - | submerged 6 (0) | undecided 6 (0) | yes |
| deep, 30 m, hfm2 | 12000 | 4 | 0/6 | - +- - | 0 / 0 | - (0) | - (0) | 0 | - +- - | 0 / 0; - | - (0) | - (0) | yes |
| deep, 30 m, hfm2 | 12000 | 300 | 6/6 | 274.1 +- 77.6 | 6 / 0 | submerged 6 (0) | undecided 6 (0) | 0 | 300.2 +- 8.5 | 6 / 0; - | submerged 6 (0) | undecided 6 (0) | yes |

| Water, own depth, pulse | Target (m) | Rows tell it at (km) | Rows, deployed sigma | Timing tells it at | Timing, deployed sigma | Rows dishonest at (m) | Timing dishonest at (m) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 m, 30 m, hfm2 | 4 | none | none | 1.7 2 3 8 | 1.7 2 | none | none |
| 100 m, 30 m, hfm2 | 30 | none | none | 8 | none | none | none |
| 100 m, 30 m, hfm2 | 60 | 1.7 2 5 | none | 2 3 8 | none | none | 8000 |
| 100 m, 30 m, hfm2 | 150 | 1.7 2 5 | none | 1.7 2 | 1.7 | 1700, 2000, 3000, 5000, 8000, 12000 | 1700, 2000, 8000 |
| 100 m, 30 m, hfm2 | 300 | 3 | none | none | none | 3000, 5000, 8000, 12000 | none |
| deep, 30 m, hfm2 | 4 | none | none | none | none | none | none |
| deep, 30 m, hfm2 | 30 | none | none | none | none | none | none |
| deep, 30 m, hfm2 | 60 | 1.7 2 3 | none | 1.7 2 3 | none | none | none |
| deep, 30 m, hfm2 | 150 | 1.7 2 3 5 8 | 1.7 2 | 1.7 2 3 5 8 | 1.7 2 | none | none |
| deep, 30 m, hfm2 | 300 | 1.7 2 3 5 8 12 | 1.7 2 | 1.7 2 3 5 8 12 | 1.7 2 3 | none | none |
| deep, 225 m, hfm2 | 4 | 1.7 2 3 | none | none | none | none | none |
| deep, 225 m, hfm2 | 30 | 1.7 2 3 | none | 1.7 2 3 5 8 12 | 1.7 2 | 12000 | none |
| deep, 225 m, hfm2 | 60 | 1.7 2 3 5 | none | 1.7 2 3 5 8 12 | 1.7 2 | none | none |
| deep, 225 m, hfm2 | 150 | 1.7 2 3 5 8 | 1.7 2 | 1.7 2 3 5 8 12 | 1.7 2 3 | 12000 | none |
| deep, 225 m, hfm2 | 300 | 1.7 2 3 5 8 12 | 1.7 2 | 1.7 2 3 5 8 12 | 1.7 2 3 | 12000 | none |
