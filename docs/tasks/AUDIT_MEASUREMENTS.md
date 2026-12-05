# The measurements behind POP-3's headline claims (sonar-esy9, 2026-12-03)

> **Note, 2026-12-05 (D-349):** "as deployed" here means the long-range chain before D-349. See the note at the end, and the
> proof of D-349 after it: 9 and 6 false detections in 10 000 pings, POP-3 not shown.

The audit of 2026-12-03 (D-314 to D-319) found that several headline claims rest on thin evidence; the corrections so far
said so beside each claim. This package makes the missing measurements it could within its budget (about 12 L4-hours, two
jobs at a time). Every number here is ours: the simulator and the live chain on an NVIDIA L4 (Hugging Face Jobs), at the
illustrative deep site at 12 km (`popoto_12km_deep_sea_state_5`; no bottom return, isovelocity water, the apl_1994 bubble
law; assumed target strengths), with the builds as shipped at `a65dd11` (the projector at the bottom centre of the face,
`[0, 0, 1.0]` m, D-321; the profile's provenance, D-324). The tables between the markers are written by
`tools/audit_measurements.py --markdown --write` from `docs/tasks/audit_measurements.json`, and
`tests/python/test_audit_measurements.py` holds the document to the JSON.

## What failed, contradicts a claim, or was not run (read first)

1. **The false-alarm requirement is not held at the deep site by either deployed build.** POP-3 asks for
   `false_alarms_per_ping <= 0.001`. On the scene's target-free pings through the deployed chain (hull scale on, the 9 dB
   floor), pooled over two runs of 3000 new pings each: `popoto_face_3x32` at sea state 3, 49 false detections in 6000
   pings (8.2e-3 a ping, exact 95 % interval 6.0e-3 to 1.1e-2); `popoto_face_3x32_ss5` at sea state 5, 45 in 6000 (7.5e-3,
   5.5e-3 to 1.0e-2): seven to eight times the budget, each interval wholly above it (every single run's too). This
   contradicts POP-3's "met" at this site; the status word is the owner's and is not changed here. (Since changed by the owner, 2026-12-04, D-329: POP-3 reads "partly met", not met for false alarms at this site.) The detector's own count
   (0 dB floor) is 4.2e-2 and 3.8e-2 a ping, about forty times the budget; the 9 dB floor removes most of it.
   **Where they come from** (`--attribute`: the same pings through the same chain without the hull scale): 31 and 22 with
   it, 12 and 7 without (4.0e-3, interval 2.1e-3 to 7.0e-3; 2.3e-3, 9.4e-4 to 4.8e-3). The hull scale's own detections
   (range extent over 10 m) are 31 of the baseline's 49 and 36 of the alternate's 45. So the hull scale adds about two
   thirds of the excess, and without it the baseline is still over the budget (interval wholly above 1e-3), the
   alternate's interval just reaches it. **Not the reverberation:** with the boundary reverberation removed from the scene
   (`reverberation=[]`, Wenz noise alone) the baseline gives 27 with and 9 without the hull scale in 3000 pings, as with
   it. The detector's constants were measured on white, independent noise on every hydrophone (`--at-default`: 0.80 of
   the budget for three rows without the hull scale); what in this noise field (its spectrum, its coherence between
   hydrophones) or in this map (the 1.4 km window at 12 km, the deployed elevation settings) raises the rate is not
   established here. The earlier record (0 in 4 target-free pings a case, D-260; 0 in 20 a build, D-322) is not in
   conflict: at 8e-3 a ping, 20 pings show none with probability 0.85.
2. **The 12 km depth on the deployed chain is about 1 km wrong, honestly stated.** Over five seeds, every target at 50 m
   and the ship at 4 m read about 950 to 1070 m deep (median absolute error 918 to 1023 m), with stated sigmas of 0.9 to
   3.1 km: 26 to 30 of 30 pings honest at 2 sigma, no wrong call, nearly every call undecided. The `148.8 -> 16.4 m` figure
   (a best case, D-315) is not what the deployed chain gives at 12 km in this water. The cause is the case: the scene's
   water is isovelocity and the chain is handed the builds' climatology (1510 to 1486 m/s), the profile that does not
   describe the water (DR.10's case ii); at 12 km that refraction error grows to the order of |g| r^2 / 2c = 0.113 x
   12000^2 / 3000 = 5.4 km for a gradient held along the whole path (straight arithmetic, ours). A water the profile
   describes was not measured at 12 km (DR.10 item 4). The sigma may move with the multipath-term fix (`sonar-winu`).
3. **Not made:** the four shallower illustrative sites through the chain (the per-site table stays the planner's); Metal
   (no Mac); a water the climatology describes at 12 km; the 3 x 40 builds on the deployed chain.

What the measurements support:

4. **The sea-state-5 alternate as shipped holds every target on every seed** (seeds 61 to 65: `closing` 30 of 30,
   `oblique` 30 of 30, the acceptance at every seed), where D-322's five seeds failed at seed 62. The difference is the
   chain and the projector: D-322 ran the chain's defaults (no hull scale, bearings -40 to 40 degrees) with the projector at
   `[4, 0, 0]`; here the deployed chain with the projector at the bottom centre. Without the hull scale, on the same
   records, `closing` 21 and `oblique` 22 of 30 (every seed still at half or more).
5. **The hull scale is what holds the resolved hulls at sea state 5, not at sea state 3.** Baseline, sea state 3: with
   30 / 30 and 30 / 30, without 28 / 30 and 30 / 30 (closing / oblique); the acceptance holds at every seed either way.
   Alternate, sea state 5: with 30 / 30 and 30 / 30, without 21 / 30 and 22 / 30. No false detection on the 20 target-free
   pings of any of these arms (but see item 1: 20 pings cannot show the rate).
6. **One own depth for both classes holds at the deep site.** The planner's depth for both classes together (the largest
   margin of the weaker class) is 225 m at sea state 3, the depth already measured, and 190 m for the alternate at sea
   state 5. Every target is held at every seed at 225 m and at `large_submerged`'s own 325 m (baseline), and at 190, 225
   and 395 m (alternate); the ship at 395 m drops to 26 of 30 (mean margin +0.88 dB against +6.39 dB at 225 m).

## The claims and what each was missing

| # | Claim (where) | What it rested on | Missing measurement | Made here |
| --- | --- | --- | --- | --- |
| 1 | POP-3 "met" at `false_alarms_per_ping <= 1e-3` (`docs/DESIGN.md` POP-3; D-293) | 0 false detections in 4 target-free pings a case, one seed (D-260); 20 a build over five seeds (D-322); on chains without the deployed hull scale | About 3000 target-free pings a build through the deployed chain: with none seen the 95 % upper bound is about 3 / N | A |
| 2 | One own depth serves both classes (`docs/DESIGN.md` POP-3 evidence: "one depth for both classes: not run") | The measured scenes hold the array at 225 m for every target; the planner recommends 325 m for `large_submerged` and 225 m for `ship` at the deep site at sea state 3 (the alternate at sea state 5: 395 and 225 m) | The acceptance at the planner's common depth and at the per-class depth, over seeds | B |
| 3 | The hull scale `cfar.hull_span_m: 100.0` holds the resolved hulls (D-288, D-293: +2.1 to +3.4 dB; D-319: +2.68 / +2.37 dB on the same echo) | One echo per hull; every acceptance run (D-260, D-322) ran the chain's defaults with `elevation: {}`, so WITHOUT the hull scale and with bearings -40 to 40 degrees | Five seeds with and without the hull scale on the deployed chain: hits on the resolved hulls and false detections | C |
| 4 | The 12 km depth `148.8 -> 16.4 m` (D-276, D-293) | A ray study with the true launch angle and time and a profile built from the truth's base (D-315, D-316); DR.10 measures the deployed chain at 1.7 to 3 km, one seed; the 90-case grid was not run on the deployed chain | The deployed chain's depth at 12 km over five seeds: median and spread | D |
| 5 | The sea-state-5 alternate "met" (D-293) | One seed (D-260); five seeds fail at seed 62 (D-322) with the projector at `[4, 0, 0]` and without the hull scale | Five seeds of the alternate as shipped (projector at the bottom centre, deployed chain) | E (in C's job) |
| 6 | The planner's per-site table (four shallower sites) | The planner only | Any site but the deep one through the chain | not made (no budget; say so beside the claim, as before) |
| 7 | Metal | Host emulation and text checks (D-314) | A native run | not made (no Mac) |

## How each was measured

**A. False alarms at the default budget.** The existing count, `tools/detector_search_factor.py --at-default`
(`GPUSONAR_JOB=falsealarm`), does NOT measure the deployed builds: its pings are white Gaussian noise on every hydrophone
(no ambient spectrum, no surface or bubble reverberation, no sea state), over a 0.8 km window at 0.9 to 1.7 km, through
the chain's defaults with `elevation: {}` and bearings -60 to 60 degrees, without the build's `cfar` (the hull scale, a
third test of the detector), its elevation settings or its profile, and it counts below the chain's 9 dB floor. It
measures the detector's constants. It was extended (opt-in `--scene SCENE --builds BUILD`, not a second tool): the scene's
target-free pings (its targets removed, as `tools/doppler_bank_eval.py`'s background), simulated 25 at a time with a new
seed each batch, through the build's deployed chain (`buildspec.chain_config`, less `sync` and `coverage`), C++ engine,
simulator and chain on the L4. Two counts: as deployed (the 9 dB floor) and the detector's own (a 0 dB floor). The budget
is per ping of the window the record holds, the scene's 1.4 km (11.3 to 12.7 km): the plan sets the thresholds for that
extent, not for the build's deployed window.
Five runs of 3000 pings, each on new seeds (the table's): one a build as above (`l4x1`), one a build again with
`--attribute` (the same pings also without the hull scale; the baseline's on `l4x1`, the alternate's on `a10g-small`),
and the baseline once more with the scene's boundary reverberation removed (`a10g-small`). Tree `e6c8208` for the first
two jobs, `e11160d` for the attribution runs, `c638462` for the last (tool changes only; the builds and configs are
`a65dd11`'s throughout). The rows "pooled" add the runs on the scene as it is.

<!-- audit_measurements.py: begin false_alarm -->
| Build | Sea state | Background | Target-free pings | False detections as deployed (9 dB floor) | Rate a ping | 95 % interval | 95 % upper bound (one-sided) | Of them hull-scale detections (extent > 10 m) | Without the hull scale, same pings | Detector's own (0 dB floor) | Seeds | Job |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `popoto_face_3x32` | 3 | as the scene has it | 3000 | 18 | 6.0e-03 | 3.6e-03 to 9.5e-03 | 8.9e-03 | 9 | not run | 131 (4.4e-02) | 30000 to 30119 | `6b11e2429a452457e1863519` |
| `popoto_face_3x32_ss5` | 5 | as the scene has it | 3000 | 23 | 7.7e-03 | 4.9e-03 to 1.2e-02 | 1.1e-02 | 19 | not run | 116 (3.9e-02) | 40000 to 40119 | `6b11e9709a452457e1863cb3` |
| `popoto_face_3x32` | 3 | as the scene has it | 3000 | 31 | 1.0e-02 | 7.0e-03 to 1.5e-02 | 1.4e-02 | 22 | 12 (4.0e-03; 2.1e-03 to 7.0e-03) | 123 (4.1e-02) | 31000 to 31119 | `6b11f5599a452457e186482a` |
| `popoto_face_3x32_ss5` | 5 | as the scene has it | 3000 | 22 | 7.3e-03 | 4.6e-03 to 1.1e-02 | 1.0e-02 | 17 | 7 (2.3e-03; 9.4e-04 to 4.8e-03) | 112 (3.7e-02) | 41000 to 41119 | `6b11fce8eac0109646acd376` |
| `popoto_face_3x32` | 3 | no boundary reverberation (`reverberation=[]`) | 3000 | 27 | 9.0e-03 | 5.9e-03 to 1.3e-02 | 1.2e-02 | 22 | 9 (3.0e-03; 1.4e-03 to 5.7e-03) | 111 (3.7e-02) | 32000 to 32119 | `6b12030feac0109646acdaa0` |
| `popoto_face_3x32`, pooled | 3 | as the scene has it | 6000 | 49 | 8.2e-03 | 6.0e-03 to 1.1e-02 | 1.0e-02 | 31 | | 254 (4.2e-02) | | `6b11e2429a452457e1863519`, `6b11f5599a452457e186482a` |
| `popoto_face_3x32_ss5`, pooled | 5 | as the scene has it | 6000 | 45 | 7.5e-03 | 5.5e-03 to 1.0e-02 | 9.6e-03 | 36 | | 228 (3.8e-02) | | `6b11e9709a452457e1863cb3`, `6b11fce8eac0109646acd376` |
<!-- audit_measurements.py: end false_alarm -->

**B to E. The 12 km acceptance on the deployed chain, five seeds.** `GPUSONAR_JOB=doppler GPUSONAR_DOPPLER_RUNS=deep12`
with the builds (`popoto_face_3x32` at sea state 3, case `ss3_baseline`; `popoto_face_3x32_ss5` at sea state 5,
`ss5_baseline`), seeds 61 to 65, the new opt-in `GPUSONAR_DOPPLER_DEEP12_CHAIN=build` (`tools/doppler_bank_eval.py
--chain-build`: the deployed chain; the records given an attitude history and the own-ship sound-speed reading, as the
vehicle's navigation sends them) and `GPUSONAR_DOPPLER_DEEP12_ARMS` (each run once an arm): `hull` (as deployed, own depth
225 m), `nohull` (the same chain with `cfar.hull_span_m: 0.0`, on the same records), and own depths `z325` (baseline) and
`z190`, `z395` (alternate). 6 pings a target and 4 target-free pings a run. Held: a target on half its pings or more;
the acceptance: every target held.

Job `6b11e23b9a452457e1863512` (L4, tree `e6c8208`: `a65dd11`'s builds and configs with this package's opt-in tool
switches; 35 runs, all exit 0; about 15 minutes of running after the build). Both engines ran the baseline's `hull` arm:
margins equal to 7.1e-7 dB, the same pings detected; depths and sigmas within 2.7 m (on depths near 1 km).

The baseline `popoto_face_3x32`, sea state 3 (arms `hull` and `nohull` on the same records; `z325` the per-class depth of
`large_submerged`):

<!-- audit_measurements.py: begin baseline_arms -->
| Arm | Own depth (m) | Seeds | `closing` hits / pings (margin dB) | `oblique` hits / pings (margin dB) | `crossing` hits / pings (margin dB) | `ship` hits / pings (margin dB) | `point` hits / pings (margin dB) | Seeds failing the acceptance | False detections / target-free pings |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hull | 225 | 5 | 30 / 30 (+2.73) | 30 / 30 (+2.44) | 27 / 30 (+5.88) | 30 / 30 (+8.31) | 30 / 30 (+5.74) | none | 0 / 20 |
| nohull | 225 | 5 | 28 / 30 (+1.32) | 30 / 30 (+0.94) | 27 / 30 (+5.95) | 30 / 30 (+6.07) | 30 / 30 (+5.81) | none | 0 / 20 |
| z325 | 325 | 5 | 30 / 30 (+2.43) | 30 / 30 (+2.60) | 30 / 30 (+5.78) | 30 / 30 (+4.44) | 30 / 30 (+6.50) | none | 1 / 20 |
<!-- audit_measurements.py: end baseline_arms -->

The sea-state-5 alternate `popoto_face_3x32_ss5`, sea state 5 (`z190` the planner's depth for both classes, `z395`
`large_submerged`'s own):

<!-- audit_measurements.py: begin alternate_arms -->
| Arm | Own depth (m) | Seeds | `closing` hits / pings (margin dB) | `oblique` hits / pings (margin dB) | `crossing` hits / pings (margin dB) | `ship` hits / pings (margin dB) | `point` hits / pings (margin dB) | Seeds failing the acceptance | False detections / target-free pings |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hull | 225 | 5 | 30 / 30 (+1.99) | 30 / 30 (+1.60) | 29 / 30 (+4.88) | 30 / 30 (+6.39) | 29 / 30 (+4.90) | none | 0 / 20 |
| nohull | 225 | 5 | 21 / 30 (+1.03) | 22 / 30 (+0.57) | 29 / 30 (+4.95) | 30 / 30 (+4.44) | 30 / 30 (+4.95) | none | 0 / 20 |
| z190 | 190 | 5 | 30 / 30 (+2.01) | 30 / 30 (+2.25) | 27 / 30 (+5.60) | 30 / 30 (+6.14) | 29 / 30 (+5.41) | none | 0 / 20 |
| z395 | 395 | 5 | 30 / 30 (+1.57) | 30 / 30 (+1.29) | 29 / 30 (+4.55) | 26 / 30 (+0.88) | 29 / 30 (+5.02) | none | 0 / 20 |
<!-- audit_measurements.py: end alternate_arms -->

**C. The hull scale, seed by seed** (with = `hull`, without = `nohull`; 6 pings a seed; the margin is the C++ engine's mean
over the detected pings of snr_db less the single-sample test's threshold: with the hull scale a detection's snr_db is the
larger of its strongest sample's and the hull test's value mapped onto the single-sample test's scale,
`gpusonar.detect.multiscale`, so the margins with and without are not the same quantity):

<!-- audit_measurements.py: begin hull_by_seed_baseline -->
| Seed | `closing` with / without (hits of 6) | `oblique` with / without (hits of 6) | `closing` margin with / without (dB) | `oblique` margin with / without (dB) |
| --- | --- | --- | --- | --- |
| 61 | 6 / 6 | 6 / 6 | +2.86 / +1.15 | +2.06 / +0.48 |
| 62 | 6 / 6 | 6 / 6 | +2.95 / +1.39 | +2.41 / +1.07 |
| 63 | 6 / 5 | 6 / 6 | +2.51 / +1.24 | +2.67 / +0.93 |
| 64 | 6 / 5 | 6 / 6 | +2.62 / +1.53 | +2.60 / +1.27 |
| 65 | 6 / 6 | 6 / 6 | +2.73 / +1.29 | +2.45 / +0.97 |
<!-- audit_measurements.py: end hull_by_seed_baseline -->

<!-- audit_measurements.py: begin hull_by_seed_alternate -->
| Seed | `closing` with / without (hits of 6) | `oblique` with / without (hits of 6) | `closing` margin with / without (dB) | `oblique` margin with / without (dB) |
| --- | --- | --- | --- | --- |
| 61 | 6 / 5 | 6 / 5 | +2.25 / +0.99 | +1.52 / +0.49 |
| 62 | 6 / 3 | 6 / 4 | +1.86 / +1.06 | +1.62 / +0.88 |
| 63 | 6 / 4 | 6 / 4 | +1.87 / +0.87 | +1.66 / +0.28 |
| 64 | 6 / 5 | 6 / 4 | +2.18 / +1.27 | +1.44 / +0.53 |
| 65 | 6 / 4 | 6 / 5 | +1.79 / +0.92 | +1.76 / +0.67 |
<!-- audit_measurements.py: end hull_by_seed_alternate -->

**D. The depth at 12 km on the deployed chain** (arm `hull`, own depth 225 m, five seeds, the C++ engine; every detected
ping of each target; honest: the truth within 2 stated sigma; the call as `tools/depth_range_sweep.py` judges it:
submerged when depth - 2 sigma > 6 m, surface when depth + 2 sigma < 30 m, else undecided). The scene's water is
isovelocity; the deployed chain is handed the builds' climatology profile (1510 m/s at the surface to 1486 m/s at 600 m,
D-324: `source: climatology`, 6 / 7 / 7 / 7 / 4 m/s of spread), anchored at the vehicle by the own-ship reading. This is
DR.10's case (ii), the profile that does not describe the water, at 12 km; the water the profile describes is not measured
at 12 km (DR.10 item 4: no direct path there). The sigma may move with the fix of the sigma's multipath term (`sonar-winu`,
another package of this batch).

<!-- audit_measurements.py: begin depth -->
| Build | Target | True depth (m) | Pings with a depth | Median depth (m) | Median abs error (m) | Quartiles of abs error (m) | Range (m) | Median sigma (m) | Honest (2 sigma) | Calls: submerged / surface / undecided (wrong) | Median abs error by seed (m) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `popoto_face_3x32` | `closing` | 50 | 30 | 1073.2 | 1023.2 | 892.5 to 1049.3 | 681.2 to 5296.8 | 1444.9 | 28 of 30 | 2 / 0 / 28 (0) | 61: 980.3, 62: 1024.0, 63: 1026.0, 64: 1021.8, 65: 982.4 |
| `popoto_face_3x32` | `oblique` | 50 | 30 | 1017.8 | 967.8 | 876.2 to 1049.8 | 562.4 to 3757.6 | 1063.0 | 29 of 30 | 1 / 0 / 29 (0) | 61: 928.9, 62: 825.6, 63: 946.5, 64: 1059.2, 65: 983.4 |
| `popoto_face_3x32` | `crossing` | 50 | 27 | 979.7 | 929.7 | 859.5 to 958.2 | 480.0 to 1116.8 | 1470.3 | 27 of 27 | 0 / 0 / 27 (0) | 61: 884.3, 62: 877.9, 63: 956.4, 64: 960.6, 65: 933.6 |
| `popoto_face_3x32` | `ship` | 4 | 30 | 948.7 | 944.7 | 883.7 to 980.5 | 588.1 to 1050.5 | 1001.6 | 30 of 30 | 0 / 0 / 30 (0) | 61: 1000.1, 62: 934.0, 63: 780.6, 64: 925.6, 65: 958.1 |
| `popoto_face_3x32` | `point` | 50 | 30 | 968.1 | 918.1 | 833.8 to 974.4 | 365.1 to 1143.5 | 3123.1 | 30 of 30 | 0 / 0 / 30 (0) | 61: 830.7, 62: 873.0, 63: 918.1, 64: 965.3, 65: 964.6 |
| `popoto_face_3x32_ss5` | `closing` | 50 | 30 | 975.1 | 925.1 | 836.5 to 1072.6 | 348.0 to 1150.4 | 2414.4 | 30 of 30 | 0 / 0 / 30 (0) | 61: 939.7, 62: 884.7, 63: 969.4, 64: 998.9, 65: 880.4 |
| `popoto_face_3x32_ss5` | `oblique` | 50 | 30 | 1049.2 | 999.2 | 961.8 to 1097.6 | 815.9 to 5870.8 | 1051.9 | 26 of 30 | 4 / 0 / 26 (0) | 61: 1093.2, 62: 979.0, 63: 1044.9, 64: 1012.4, 65: 988.9 |
| `popoto_face_3x32_ss5` | `crossing` | 50 | 29 | 953.8 | 903.8 | 855.1 to 979.2 | 360.4 to 1154.3 | 2388.6 | 29 of 29 | 0 / 0 / 29 (0) | 61: 881.0, 62: 921.3, 63: 963.2, 64: 871.5, 65: 919.2 |
| `popoto_face_3x32_ss5` | `ship` | 4 | 30 | 967.7 | 963.7 | 902.9 to 1030.8 | 686.2 to 1104.9 | 937.0 | 30 of 30 | 0 / 0 / 30 (0) | 61: 1037.1, 62: 908.6, 63: 1004.1, 64: 942.7, 65: 962.7 |
| `popoto_face_3x32_ss5` | `point` | 50 | 29 | 975.8 | 925.8 | 803.8 to 981.3 | 267.8 to 1119.3 | 1768.1 | 29 of 29 | 0 / 0 / 29 (0) | 61: 949.9, 62: 886.4, 63: 950.1, 64: 868.0, 65: 974.6 |
<!-- audit_measurements.py: end depth -->

## GPU time a ping of the 12 km scenes (a by-product; ours, measured)

From the jobs above, no extra run. The false-alarm jobs print "S s a ping": the job's wall seconds since the first batch
over the pings done, which holds the simulation of the target-free pings (25 a call to the simulator, on the device) and
the C++ chain run two times on every ping (as deployed, and with a 0 dB floor), four times with `--attribute` (both again
without the hull scale). The jobs from `c638462` on record the simulator's and the chains' seconds apart; the earlier ones
do not (said "not separated"). The deep12 job's log gives the parts apart for the scene with its five targets: the
simulator's seconds for 6 pings (whole seconds, the run's setup included) and each engine's chain seconds a ping.
L4 is `l4x1`, A10G `a10g-small` (the owner approved A10G on 2026-12-03 because the L4 queue was slow).

<!-- audit_measurements.py: begin timing -->
| Job | Flavor | Scene, build (channels) | Pings | Seconds a ping, as the log prints it | What it includes | Simulator alone | Chain alone |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `6b11e2429a452457e1863519` | l4x1 | `popoto_12km_deep_sea_state_5`, target-free, `popoto_face_3x32` (96) | 3000 | 0.60 | simulation (25 pings a call) and 2 C++ chains on every ping (as deployed and with a 0 dB floor) | not separated | not separated |
| `6b11e9709a452457e1863cb3` | l4x1 | `popoto_12km_deep_sea_state_5`, target-free, `popoto_face_3x32_ss5` (96) | 3000 | 0.96 | simulation (25 pings a call) and 2 C++ chains on every ping (as deployed and with a 0 dB floor) | not separated | not separated |
| `6b11f5599a452457e186482a` | l4x1 | `popoto_12km_deep_sea_state_5`, target-free, `popoto_face_3x32` (96) | 3000 | 0.70 | simulation (25 pings a call) and 4 C++ chains on every ping (as deployed and with a 0 dB floor; and both again without the hull scale (--attribute)) | not separated | not separated |
| `6b11fce8eac0109646acd376` | a10g-small | `popoto_12km_deep_sea_state_5`, target-free, `popoto_face_3x32_ss5` (96) | 3000 | 1.59 | simulation (25 pings a call) and 4 C++ chains on every ping (as deployed and with a 0 dB floor; and both again without the hull scale (--attribute)) | not separated | not separated |
| `6b12030feac0109646acdaa0` | a10g-small | `popoto_12km_deep_sea_state_5` without boundary reverberation, target-free, `popoto_face_3x32` (96) | 3000 | 0.77 | simulation (25 pings a call) and 4 C++ chains on every ping (as deployed and with a 0 dB floor; and both again without the hull scale (--attribute)) | 0.63 | 0.13 (4 chains) |
| `6b11e23b9a452457e1863512` | l4x1 | `popoto_12km_deep_sea_state_5` with its five targets, `popoto_face_3x32` (96) | 6 a run, 10 runs | - | the parts apart | 1.83 (whole seconds over 6 pings, the run's setup included) | cpp 0.07, python 0.41 (one chain, median over a run's pings after the first) |
| `6b11e23b9a452457e1863512` | l4x1 | `popoto_12km_deep_sea_state_5` with its five targets, `popoto_face_3x32_ss5` (96) | 6 a run, 15 runs | - | the parts apart | 3.33 (whole seconds over 6 pings, the run's setup included) | cpp 0.11 (one chain, median over a run's pings after the first) |
<!-- audit_measurements.py: end timing -->

## Jobs and credit

| Job | Flavor | What | Running time (s) |
| --- | --- | --- | --- |
| `6b11e23b9a452457e1863512` | l4x1 | deep12 arms, B to E (tree `e6c8208`) | 869 |
| `6b11e2429a452457e1863519` | l4x1 | A, baseline, 3000 pings (`e6c8208`) | 1961 |
| `6b11e9709a452457e1863cb3` | l4x1 | A, alternate, 3000 pings (`e6c8208`) | 3022 |
| `6b11f5599a452457e186482a` | l4x1 | A, baseline, 3000 pings, `--attribute` (`e11160d`) | 2251 |
| `6b11fce8eac0109646acd376` | a10g-small | A, alternate, 3000 pings, `--attribute` (`e11160d`) | 5092 |
| `6b12030feac0109646acdaa0` | a10g-small | A, baseline without boundary reverberation, `--attribute` (`c638462`) | 2612 |
| `6b11f6a39a452457e18649d0` | l4x1 | the alternate's attribution run, cancelled while still scheduling (L4 queue); relaunched as `6b11fce8...` | 0 |

In all 2.25 L4-hours and 2.14 A10G-hours (the jobs' running time, setup included), within the budget of about 12.

## The false alarms at the deep site: the cause, the budget arithmetic and an opt-in fix (sonar-cl0q, 2026-12-04)

The owner ruled POP-3 "partly met" (not met for false alarms at this site) and asked to look at the false alarms. Everything
in this section is ours and simulated: the deep scene `popoto_12km_deep_sea_state_5` with its targets removed (the scene's
window 11.3 to 12.7 km), the deployed chain of each build (`doppler_bank_eval.build_chain`), the C++ engine, simulator and
chain on the device; the tables between the markers are `tools/audit_measurements.py`'s, from `noise_model` in
`docs/tasks/audit_measurements.json`. The derivation is `docs/PHYSICS_NOTES.md` Sec. 49. No default, shipped configuration,
deployment file or committed result is changed; the fix is the opt-in chain key `cfar.noise_model: map`
(`docs/CONFIGURATION.md`).

### What failed, is uncertain or was not done (read first)

1. **No configuration measured here is shown to hold `false_alarms_per_ping <= 0.001` at 95 % on either build.** The
   fix alone (`cfar.noise_model: map`) takes the deployed rate from 7.3e-3 to 3.2e-3 a ping (`popoto_face_3x32`, 6000 new
   pings, 44 to 19 false detections) and from 1.2e-2 to 4.3e-3 and 7.4e-3 to 2.6e-3 (`popoto_face_3x32_ss5`, 3000 and 3500
   new pings: 37 to 13, 26 to 9): about three times the budget, every interval above it. With the budget lowered as well
   (an existing key): at 2e-4, 4 in 6000 (6.7e-4 a ping, exact 95 % interval 1.8e-4 to 1.7e-3) for the baseline, 4 in 3000
   and 5 in 3500 for the alternate (pooled 9 in 6500, 1.4e-3, 6.3e-4 to 2.6e-3); at 1e-4, 4 in 3500 for the alternate
   (1.1e-3, 3.1e-4 to 2.9e-3; not run on the baseline). The point estimates are at or near the requirement; the counts
   cannot tell 5e-4 from 1.5e-3. Showing 1e-3 at 95 % one-sided needs, at a true 5e-4 a ping, about 10 000 pings a build
   (5 expected, upper bound 1.05e-3).
2. **The hull scale's remaining excess on this noise field is not explained.** With the fix, the hull scale gives 12 of the
   baseline's 19 and 9 of the alternate's 13 (6 of 9 on the second seed set) false detections: it runs about 6 to 9 times
   its share (3.3e-4 a ping). On white noise at the scene's level, with the fix, it gives none beyond the other tests
   (1 false detection in 2000 pings with and without it). What in the scene's noise makes its five highlights exceed
   together is not found (`PHYSICS_NOTES.md` Sec. 49 lists what was looked for).
3. **The alternate's rate on new seeds is higher than D-328's**: 37 in 3000 (seeds 60000 on) and 26 in 3500 (62000 on)
   against D-328's 45 in 6000; all three pooled, 108 in 12 500 (8.6e-3 a ping). It is not the code: this tree gives D-328's
   own detections again, every one at the same range and bearing, on D-328's first 675 alternate pings (30 at 0 dB, 5 at
   9 dB; on an A10G, where D-328 ran on an L4; and on the host CPU for its first 25 pings). Whether the seed sets differ by
   more than chance (37 against an expected 22 in 3000, p about 0.003 for a Poisson count) is not settled; the pooled rate
   is the one to quote.
4. **What the fix costs on the deep 12 km evaluation** (five seeds, the deployed chain; table below): the alternate's
   `oblique` hull drops from 30 to 28 of 30 (seeds 61 and 64: 5 of 6 each), every seed still accepted; margins fall by 0.15
   dB (`closing`, sea state 5) with the fix and by 0.34 dB with the fix and a budget of 1e-4; the baseline holds every
   target as before, margins 0.16 to 0.34 dB lower. Thresholds on this map: the cell mean from 4.94 to about 5.3 to 5.4 dB
   (it follows each ping's measured looks, 4.25 to 4.94 a row), the hull 6.88 to 7.00 dB, the single sample unchanged
   (9.58 dB); with the budget
   at 1e-4, 9.97, 5.69 and 7.18 dB. On white noise the measured looks (5.26 a row) are also under the replica's (5.54), so
   the cell-mean threshold rises there too (to 4.98 dB).
5. **Not done:** recorded noise; the four shallower sites; the 3 x 40 builds; Metal; the baseline at the fix with a budget
   of 1e-4; a derivation of the hull's null on correlated, reverberant noise. Three replay runs stopped at their time limit
   (spectrum flat: 1175 of 2000 pings; the map variants: 775 of 1000; D-328's seeds: 675 of 1000). The first two jobs on
   `a10g-small` simulated at 4.4 and 7.0 s a ping (about 0.8 A10G-hours spent, nothing kept) and were cancelled; three L4
   jobs were cancelled while the L4 queue held them; later A10G jobs simulated at 1.3 to 2.1 s a ping, the L4 at 0.53 to
   0.85.

### The cause, by controlled replay

Same build, map, window and chain; the scene changed one thing at a time with the simulator's own keys, on the SAME seeds
(the same random draws, shaped otherwise): batches 50000 on, `popoto_face_3x32` at sea state 3. Counts at the 9 dB floor /
at 0 dB (the detector's own); the scene's column is the baseline job's first pings (`6b1248399a452457e186bb6c`, counted
from its detection lists), the others are the replay job's (`6b126537eac0109646ad7c4f`).

| Chain | the scene (Wenz spectrum, isotropic coherence, surface reverberation), first 2000 | white: flat spectrum, independent hydrophones, 2000 | Wenz shape kept, independent hydrophones, 2000 | the scene, first 1175 | flat spectrum, coherence kept, 1175 |
| --- | --- | --- | --- | --- | --- |
| as deployed (replica, hull on) | 16 / 81 | 5 / 6 | 8 / 17 | 8 / 44 | 5 / 14 |
| without the hull scale | (13 / 290 in all 6000) | 1 / 2 | 3 / 17 | | 1 / 14 |
| `noise_model: map` | 5 / 10 | 1 / 1 | 3 / 4 | 3 / 5 | 2 / 2 |
| `noise_model: map`, without the hull | 2 / 10 | 1 / 2 | 2 / 4 | 1 / 5 | 1 / 1 |
| measured looks a row (mean) | 4.56 | 5.26 | 4.90 | 4.56 | 4.98 |

What this finds (cheapest experiment first; the map statistics behind it, two pings a variant on the CPU, are
`PHYSICS_NOTES.md` Sec. 49's first table):

- **Found: the cell mean's null.** White noise at the scene's level takes the detector's own count from 81 to 6 in 2000
  pings (4.1e-2 to 3.0e-3 a ping, 13 times); removing the spectrum's shape alone takes it from 44 to 14 in 1175 pings,
  removing the coherence between hydrophones alone from 81 to 17 in 2000. The reverse, on the scene's own noise: planning the cell statistics on the looks
  each map measures takes it from 81 to 10 (in 6000 pings, 258 to 35 for the baseline and 132 to 19, 128 to 17 for the
  alternate), close to the white-noise figure. The cause: the beams' noise is not white across 4 to 6 kHz (the Wenz shape
  and the array's frequency-dependent rejection of isotropic noise), so a 2 m cell mean holds 4.56 looks a row, not the
  replica's 5.54, and the detector's own count, nearly all of it the cell-mean test planned for 5.54, ran about forty
  times the whole budget. Not the reverberation (D-328: 27
  and 9 without it, against 31 and 12 with it, on other pings).
- **Found: the hull scale's draws and count, on any noise.** On white noise the deployed hull scale adds 4 false
  detections to 1 in 2000 pings (2e-3 a ping, six times its share): its top-K model drew its highlights from 283
  variance-equivalent looks where the sub-blocks' maxima have about 400 chances, and its count was the cell mean's,
  never measured (alone at loosened budgets it ran 1.2 to 1.9 times what was asked, rising as the budget tightens; Sec.
  47). Counting every sample as a draw removes it on white noise (1 with and without the hull).
- **Not found: the rest of the hull scale's excess on the scene's noise** (item 2 above): 12 of 19 with the fix in
  6000 pings; 3 of 5 on these 2000.
- **Not the cause:** the deployed elevation settings (`elevation: {}` gives the same 5 / 26 in 775 pings, every detection
  the same); the number of cells and tests (the plan is made for the map the record holds: 699 cells, 28.7 beams; the
  1.4 km window has 1.75 times the 0.8 km check's tests, about 0.1 dB of threshold); the bearing span (-40 to 40 degrees:
  2 / 24 against 5 / 26 in 775 pings, fewer beams searched, as the count says); the floor and the grouping (the 9 dB count
  is the 0 dB run's detections above 9 dB in every run: `floor_check` in the JSON; the floor removes most cell-mean
  detections, whose strongest sample is under 9 dB, and none of the hull's, whose reported value is mapped to the sample
  test's threshold or above).

### The budget arithmetic for the deployed map

As the code computes it (replica) and as it should be on this noise field, for `popoto_face_3x32` and `_ss5` at the scene's
window (the two builds' maps are the same: 699 cells of 2 m x 241 bearings, 8 samples a cell, three rows added, 28.7
independent beams; `live.detector_plan`; `PHYSICS_NOTES.md` Sec. 49):

| Test | Share of 1e-3 a ping | Independent tests on this map (replica / map) | Probability a test (replica / map) | Threshold, dB (replica / map) | What its null assumes (replica) | What this noise field gives (measured on the map) |
| --- | --- | --- | --- | --- | --- | --- |
| single sample | 3.3e-4 | 559 636 / 559 636 | 5.96e-10 / 5.96e-10 | 9.58 / 9.58 | Erlang(3) a sample, 0.192 tests a resolution and beam x u | the marginal holds (3 rows: 2.95 to 3.00 looks); its tail 1.2 to 1.6 times the model at 1e-3 to 1e-5 a sample on the scene (8 pings), 1.0 on white noise |
| cell mean (2 m) | 3.3e-4 | 58 796 / 57 705 | 5.67e-9 / 5.78e-9 | 4.94 / 5.34 | 5.54 looks a row (the replica's autocorrelation: white noise after compression) | 4.25 to 4.94 looks a row, mean 4.56 (12 500 pings, the two builds); 5.26 on white noise at the scene's level |
| hull (100 m, 5 of 51) | 3.3e-4 | 6 949 / 7 075 | 4.80e-8 / 4.71e-8 | 6.88 / 7.00 | top 5 of 283 Gamma(3) draws (51 x 5.54 looks); the cell mean's search constant 0.598 and growth law | 400 draws fit its tail on white noise at 1e-2 and 1e-3 a window, 400 to 600 on the scene's; alone on white noise it runs 1.17 to 1.89 times its share at 3 to 0.1 a ping, rising as the budget tightens (350 pings) |

The number of tests is the map's own (the plan is made for the cells the record holds; the elevation settings do not change
the map, the bearing span is in the beam count): the count is not what is wrong. Two of the three nulls are: the cell mean's
looks on noise that is not white across the band, and the hull's draws and its own count, which was borrowed from the cell
mean's (D-288) and never measured.

### The fix (opt-in) and the trade

`cfar: {noise_model: map}` (opt-in; default `replica`, the plan as it always was; both engines, the same arithmetic,
`tests/python/test_live_cpp.py`): each ping's map measures the equivalent looks of one row's cell mean over its background
(cells with a whole training window and no echo within it), and when they are fewer than the replica's the replica's
correlation is stretched along range to them (the cell-mean test, the hull's sub-blocks, the training looks); the hull's
top-K model counts every map sample of its window as a draw. The plan carries `noise_looks`, `dilation` and `hull_draws`;
plans are kept by measured looks (rounded to 0.01), so a value seen before is not planned again. Every chain below ran on
the same pings as the deployed chain of its row (`--variant`, at a 0 dB floor, counted above 9 dB):

The owner's options, if the requirement and the sea-state-5 hulls are both to be held (none picked here; costs as measured
above or estimated where said):

- **`noise_model: map` with the budget at 2e-4 or 1e-4** (`cfar.false_alarms_per_ping`): measured 6.7e-4 (baseline, 2e-4)
  and 1.1e-3 to 1.4e-3 (alternate) a ping, at the requirement within the counts' resolution; every target held on every
  seed, the alternate's `oblique` 28 of 30; thresholds 0.4 dB higher on the single sample, 0.75 dB on the cell mean, 0.3 dB
  on the hull at 1e-4. Proving it needs about 10 000 pings a build if the rate is 5e-4, more if it is nearer 1e-3 (2.5 to
  3.5 L4-hours a build for 10 000).
- **`noise_model: map` without the hull scale**: 1.2e-3 (7 in 6000) and 1.3e-3 (4 in 3000), the same question of proof;
  the sea-state-5 hulls drop to 21 and 22 of 30 (D-328's `nohull` arm), the acceptance still held at every seed.
- **Count false tracks, not false detections**: at a few false detections in a thousand pings, scattered in range and
  bearing (`docs/tasks/audit_measurements.json` lists them), three in one tracker gate within a track's life are rare; a
  requirement stated per hour of confirmed false tracks would likely be met by the deployed chain as it is. Not measured;
  it is the owner's requirement to restate.
- **More margin to spend on the threshold**: a decade of budget costs about 0.45 dB of the sample test's threshold
  (D-94); the alternate's hulls hold +1.4 to +1.7 dB at 1e-4, so a further 1 dB of source level or of hull integration
  (a longer `hull_span_m`, more highlights) would let the budget go lower again. Not measured.
- **Find the hull's null on correlated, reverberant noise** (follow-up): its count measured on the field's own noise, as
  D-134's constants were measured on white noise, or a model of the dependence between its highlights.

<!-- audit_measurements.py: begin noise_runs -->
| Build | Background | Pings (seeds) | Chain | False detections at 9 dB | Rate a ping (95 % interval) | 95 % upper bound | At 0 dB (rate) | Measured looks a row (mean, min to max) | Job |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `popoto_face_3x32` | as the scene has it | 6000 (50000 to 50239) | as deployed (`replica`, hull scale on) | 44 | 7.3e-03 (5.3e-03 to 9.8e-03) | 9.4e-03 | 258 (4.3e-02) | - | `6b1248399a452457e186bb6c` |
| `popoto_face_3x32` | as the scene has it | 6000 (50000 to 50239) | without the hull scale | 13 | 2.2e-03 (1.2e-03 to 3.7e-03) | 3.4e-03 | 290 (4.8e-02) | - | `6b1248399a452457e186bb6c` |
| `popoto_face_3x32` | as the scene has it | 6000 (50000 to 50239) | `cfar.noise_model: map` | 19 | 3.2e-03 (1.9e-03 to 4.9e-03) | 4.6e-03 | 35 (5.8e-03) | 4.56 (4.26 to 4.94) | `6b1248399a452457e186bb6c` |
| `popoto_face_3x32` | as the scene has it | 6000 (50000 to 50239) | `noise_model: map`, without the hull scale | 7 | 1.2e-03 (4.7e-04 to 2.4e-03) | 2.2e-03 | 36 (6.0e-03) | 4.56 (4.26 to 4.94) | `6b1248399a452457e186bb6c` |
| `popoto_face_3x32` | as the scene has it | 6000 (50000 to 50239) | `noise_model: map`, budget 5e-4 | 9 | 1.5e-03 (6.9e-04 to 2.8e-03) | 2.6e-03 | 20 (3.3e-03) | 4.56 (4.26 to 4.94) | `6b1248399a452457e186bb6c` |
| `popoto_face_3x32` | as the scene has it | 6000 (50000 to 50239) | `noise_model: map`, budget 2e-4 | 4 | 6.7e-04 (1.8e-04 to 1.7e-03) | 1.5e-03 | 10 (1.7e-03) | 4.56 (4.26 to 4.94) | `6b1248399a452457e186bb6c` |
| `popoto_face_3x32` | as the scene has it | 6000 (50000 to 50239) | `replica`, budget 1e-4 | 10 | 1.7e-03 (8.0e-04 to 3.1e-03) | 2.8e-03 | 70 (1.2e-02) | - | `6b1248399a452457e186bb6c` |
| `popoto_face_3x32_ss5` | as the scene has it | 3000 (60000 to 60119) | as deployed (`replica`, hull scale on) | 37 | 1.2e-02 (8.7e-03 to 1.7e-02) | 1.6e-02 | 132 (4.4e-02) | - | `6b124379eac0109646ad43d8` |
| `popoto_face_3x32_ss5` | as the scene has it | 3000 (60000 to 60119) | without the hull scale | 13 | 4.3e-03 (2.3e-03 to 7.4e-03) | 6.9e-03 | 128 (4.3e-02) | - | `6b124379eac0109646ad43d8` |
| `popoto_face_3x32_ss5` | as the scene has it | 3000 (60000 to 60119) | `cfar.noise_model: map` | 13 | 4.3e-03 (2.3e-03 to 7.4e-03) | 6.9e-03 | 19 (6.3e-03) | 4.56 (4.27 to 4.88) | `6b124379eac0109646ad43d8` |
| `popoto_face_3x32_ss5` | as the scene has it | 3000 (60000 to 60119) | `noise_model: map`, without the hull scale | 4 | 1.3e-03 (3.6e-04 to 3.4e-03) | 3.1e-03 | 12 (4.0e-03) | 4.56 (4.27 to 4.88) | `6b124379eac0109646ad43d8` |
| `popoto_face_3x32_ss5` | as the scene has it | 3000 (60000 to 60119) | `noise_model: map`, budget 5e-4 | 8 | 2.7e-03 (1.2e-03 to 5.3e-03) | 4.8e-03 | 12 (4.0e-03) | 4.56 (4.27 to 4.88) | `6b124379eac0109646ad43d8` |
| `popoto_face_3x32_ss5` | as the scene has it | 3000 (60000 to 60119) | `noise_model: map`, budget 2e-4 | 4 | 1.3e-03 (3.6e-04 to 3.4e-03) | 3.1e-03 | 6 (2.0e-03) | 4.56 (4.27 to 4.88) | `6b124379eac0109646ad43d8` |
| `popoto_face_3x32_ss5` | as the scene has it | 3000 (60000 to 60119) | `replica`, budget 1e-4 | 9 | 3.0e-03 (1.4e-03 to 5.7e-03) | 5.2e-03 | 24 (8.0e-03) | - | `6b124379eac0109646ad43d8` |
| `popoto_face_3x32_ss5` | as the scene has it | 3500 (62000 to 62139) | as deployed (`replica`, hull scale on) | 26 | 7.4e-03 (4.9e-03 to 1.1e-02) | 1.0e-02 | 128 (3.7e-02) | - | `6b126ccc9a452457e18701c0` |
| `popoto_face_3x32_ss5` | as the scene has it | 3500 (62000 to 62139) | `cfar.noise_model: map` | 9 | 2.6e-03 (1.2e-03 to 4.9e-03) | 4.5e-03 | 17 (4.9e-03) | 4.56 (4.25 to 4.86) | `6b126ccc9a452457e18701c0` |
| `popoto_face_3x32_ss5` | as the scene has it | 3500 (62000 to 62139) | `noise_model: map`, budget 2e-4 | 5 | 1.4e-03 (4.6e-04 to 3.3e-03) | 3.0e-03 | 7 (2.0e-03) | 4.56 (4.25 to 4.86) | `6b126ccc9a452457e18701c0` |
| `popoto_face_3x32_ss5` | as the scene has it | 3500 (62000 to 62139) | `noise_model: map`, budget 1e-4 | 4 | 1.1e-03 (3.1e-04 to 2.9e-03) | 2.6e-03 | 5 (1.4e-03) | 4.56 (4.25 to 4.86) | `6b126ccc9a452457e18701c0` |
| `popoto_face_3x32` | white: flat spectrum, independent hydrophones (reverberation kept) | 2000 (50000 to 50079) | as deployed (`replica`, hull scale on) | 5 | 2.5e-03 (8.1e-04 to 5.8e-03) | 5.3e-03 | 6 (3.0e-03) | - | `6b126537eac0109646ad7c4f` |
| `popoto_face_3x32` | white: flat spectrum, independent hydrophones (reverberation kept) | 2000 (50000 to 50079) | without the hull scale | 1 | 5.0e-04 (1.3e-05 to 2.8e-03) | 2.4e-03 | 2 (1.0e-03) | - | `6b126537eac0109646ad7c4f` |
| `popoto_face_3x32` | white: flat spectrum, independent hydrophones (reverberation kept) | 2000 (50000 to 50079) | `cfar.noise_model: map` | 1 | 5.0e-04 (1.3e-05 to 2.8e-03) | 2.4e-03 | 1 (5.0e-04) | 5.26 (4.89 to 5.56) | `6b126537eac0109646ad7c4f` |
| `popoto_face_3x32` | white: flat spectrum, independent hydrophones (reverberation kept) | 2000 (50000 to 50079) | `noise_model: map`, without the hull scale | 1 | 5.0e-04 (1.3e-05 to 2.8e-03) | 2.4e-03 | 2 (1.0e-03) | 5.26 (4.89 to 5.56) | `6b126537eac0109646ad7c4f` |
| `popoto_face_3x32` | flat spectrum (coherence between hydrophones kept) | 1175 (stopped early) (50000 to 50046) | as deployed (`replica`, hull scale on) | 5 | 4.3e-03 (1.4e-03 to 9.9e-03) | 8.9e-03 | 14 (1.2e-02) | - | `6b126537eac0109646ad7c4f` |
| `popoto_face_3x32` | flat spectrum (coherence between hydrophones kept) | 1175 (stopped early) (50000 to 50046) | without the hull scale | 1 | 8.5e-04 (2.2e-05 to 4.7e-03) | 4.0e-03 | 14 (1.2e-02) | - | `6b126537eac0109646ad7c4f` |
| `popoto_face_3x32` | flat spectrum (coherence between hydrophones kept) | 1175 (stopped early) (50000 to 50046) | `cfar.noise_model: map` | 2 | 1.7e-03 (2.1e-04 to 6.1e-03) | 5.4e-03 | 2 (1.7e-03) | 4.98 (4.66 to 5.30) | `6b126537eac0109646ad7c4f` |
| `popoto_face_3x32` | flat spectrum (coherence between hydrophones kept) | 1175 (stopped early) (50000 to 50046) | `noise_model: map`, without the hull scale | 1 | 8.5e-04 (2.2e-05 to 4.7e-03) | 4.0e-03 | 1 (8.5e-04) | 4.98 (4.66 to 5.30) | `6b126537eac0109646ad7c4f` |
| `popoto_face_3x32` | independent hydrophones (Wenz shape kept) | 2000 (50000 to 50079) | as deployed (`replica`, hull scale on) | 8 | 4.0e-03 (1.7e-03 to 7.9e-03) | 7.2e-03 | 17 (8.5e-03) | - | `6b126537eac0109646ad7c4f` |
| `popoto_face_3x32` | independent hydrophones (Wenz shape kept) | 2000 (50000 to 50079) | without the hull scale | 3 | 1.5e-03 (3.1e-04 to 4.4e-03) | 3.9e-03 | 17 (8.5e-03) | - | `6b126537eac0109646ad7c4f` |
| `popoto_face_3x32` | independent hydrophones (Wenz shape kept) | 2000 (50000 to 50079) | `cfar.noise_model: map` | 3 | 1.5e-03 (3.1e-04 to 4.4e-03) | 3.9e-03 | 4 (2.0e-03) | 4.90 (4.65 to 5.32) | `6b126537eac0109646ad7c4f` |
| `popoto_face_3x32` | independent hydrophones (Wenz shape kept) | 2000 (50000 to 50079) | `noise_model: map`, without the hull scale | 2 | 1.0e-03 (1.2e-04 to 3.6e-03) | 3.1e-03 | 4 (2.0e-03) | 4.90 (4.65 to 5.32) | `6b126537eac0109646ad7c4f` |
| `popoto_face_3x32` | as the scene has it (map variants) | 775 (stopped early) (50000 to 50030) | as deployed (`replica`, hull scale on) | 5 | 6.5e-03 (2.1e-03 to 1.5e-02) | 1.4e-02 | 26 (3.4e-02) | - | `6b126537eac0109646ad7c4f` |
| `popoto_face_3x32` | as the scene has it (map variants) | 775 (stopped early) (50000 to 50030) | `elevation: {}` (rows added, no elevation settings) | 5 | 6.5e-03 (2.1e-03 to 1.5e-02) | 1.4e-02 | 26 (3.4e-02) | - | `6b126537eac0109646ad7c4f` |
| `popoto_face_3x32` | as the scene has it (map variants) | 775 (stopped early) (50000 to 50030) | bearings -40 to 40 degrees | 2 | 2.6e-03 (3.1e-04 to 9.3e-03) | 8.1e-03 | 24 (3.1e-02) | - | `6b126537eac0109646ad7c4f` |
| `popoto_face_3x32_ss5` | as the scene has it, D-328's seeds | 675 (stopped early) (40000 to 40026) | as deployed (`replica`, hull scale on) | 5 | 7.4e-03 (2.4e-03 to 1.7e-02) | 1.6e-02 | 30 (4.4e-02) | - | `6b126537eac0109646ad7c4f` |
| `popoto_face_3x32_ss5` | as the scene has it, D-328's seeds | 675 (stopped early) (40000 to 40026) | `cfar.noise_model: map` | 3 | 4.4e-03 (9.2e-04 to 1.3e-02) | 1.1e-02 | 6 (8.9e-03) | 4.55 (4.21 to 4.82) | `6b126537eac0109646ad7c4f` |
<!-- audit_measurements.py: end noise_runs -->

The 12 km evaluation on the deployed chain, five seeds 61 to 65, as D-328's table (`GPUSONAR_DOPPLER_DEEP12_CHAIN=build`,
arms on the same records; `hull` is D-328's arm again: the same hits on every ping, margins within 1e-6 dB (an A10G here,
an L4 there); `fix` is
`--chain-set cfar.noise_model=map`, `fix_b2e4` and `fix_b1e4` add `cfar.false_alarms_per_ping` 2e-4 and 1e-4; the margin is
against each arm's own single-sample threshold; job `6b1263a49a452457e186e6a6`, a10g-small; both engines on the baseline's
arms, margins equal to 1.0e-6 dB). The baseline `popoto_face_3x32`, sea state 3:

<!-- audit_measurements.py: begin noise_deep12_baseline -->
| Arm | Own depth (m) | Seeds | `closing` hits / pings (margin dB) | `oblique` hits / pings (margin dB) | `crossing` hits / pings (margin dB) | `ship` hits / pings (margin dB) | `point` hits / pings (margin dB) | Seeds failing the acceptance | False detections / target-free pings |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hull | 225 | 5 | 30 / 30 (+2.73) | 30 / 30 (+2.44) | 27 / 30 (+5.88) | 30 / 30 (+8.31) | 30 / 30 (+5.74) | none | 0 / 20 |
| fix | 225 | 5 | 30 / 30 (+2.57) | 30 / 30 (+2.29) | 27 / 30 (+5.87) | 30 / 30 (+8.15) | 30 / 30 (+5.74) | none | 0 / 20 |
| fix_b2e4 | 225 | 5 | 30 / 30 (+2.44) | 30 / 30 (+2.15) | 27 / 30 (+5.60) | 30 / 30 (+8.02) | 30 / 30 (+5.46) | none | 0 / 20 |
| fix_b1e4 | 225 | 5 | 30 / 30 (+2.39) | 30 / 30 (+2.10) | 27 / 30 (+5.48) | 30 / 30 (+7.97) | 30 / 30 (+5.35) | none | 0 / 20 |
<!-- audit_measurements.py: end noise_deep12_baseline -->

The sea-state-5 alternate `popoto_face_3x32_ss5`, sea state 5:

<!-- audit_measurements.py: begin noise_deep12_alternate -->
| Arm | Own depth (m) | Seeds | `closing` hits / pings (margin dB) | `oblique` hits / pings (margin dB) | `crossing` hits / pings (margin dB) | `ship` hits / pings (margin dB) | `point` hits / pings (margin dB) | Seeds failing the acceptance | False detections / target-free pings |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hull | 225 | 5 | 30 / 30 (+1.99) | 30 / 30 (+1.60) | 29 / 30 (+4.88) | 30 / 30 (+6.39) | 29 / 30 (+4.90) | none | 0 / 20 |
| fix | 225 | 5 | 30 / 30 (+1.84) | 28 / 30 (+1.56) | 29 / 30 (+4.88) | 30 / 30 (+6.23) | 30 / 30 (+4.87) | none | 0 / 20 |
| fix_b2e4 | 225 | 5 | 30 / 30 (+1.71) | 28 / 30 (+1.42) | 29 / 30 (+4.60) | 30 / 30 (+6.10) | 30 / 30 (+4.60) | none | 0 / 20 |
| fix_b1e4 | 225 | 5 | 30 / 30 (+1.65) | 28 / 30 (+1.37) | 29 / 30 (+4.49) | 30 / 30 (+6.05) | 30 / 30 (+4.48) | none | 0 / 20 |
<!-- audit_measurements.py: end noise_deep12_alternate -->

### Jobs

| Job | Flavor | What | Running time (s) |
| --- | --- | --- | --- |
| `6b123d4deac0109646ad3d07` | a10g-small | baseline, 6000 pings with variants (tree `4403eb3`); 4.4 s a ping of simulation, cancelled, nothing kept | about 2000 (the session's clock) |
| `6b123d4deac0109646ad3d09` | a10g-small | alternate, 3000 pings (`4403eb3`); 7.0 s a ping, cancelled, nothing kept | about 900 |
| `6b124379eac0109646ad43d8` | l4x1 | alternate, 3000 pings, seeds 60000 on, `--attribute` and five variants (`4403eb3`) | 7434 |
| `6b1248399a452457e186bb6c` | l4x1 | baseline, 6000 pings, seeds 50000 on, `--attribute` and five variants (`a3fd4af`) | 5152 |
| `6b125ca2eac0109646ad6941`, `6b1260feeac0109646ad71d9`, `6b1267d6eac0109646ad8545` | l4x1 | replays, deep12, alternate's last count: cancelled while the L4 queue held them; relaunched on a10g-small | 0 |
| `6b1263a49a452457e186e6a6` | a10g-small | deep12, both builds, seeds 61 to 65, arms `hull`, `fix`, `fix_b2e4`, `fix_b1e4` (`a3fd4af`) | 948 |
| `6b126537eac0109646ad7c4f` | a10g-small | replays: D-328's seeds; white, flat spectrum, independent hydrophones; map variants (`a3fd4af`) | 7802 |
| `6b126ccc9a452457e18701c0` | a10g-small | alternate, 3500 pings, seeds 62000 on, the fix with budgets 2e-4 and 1e-4 (`a3fd4af`) | 6244 |

In all 3.50 L4-hours and about 4.97 A10G-hours, within the package's budget of about 14. Trees `4403eb3` and `a3fd4af`
differ only in keeping plans by measured looks (the same plans, made once).

## Note, 2026-12-05: "as deployed" is the chain before D-349

Every "as deployed", "the deployed chain" and arm `hull` in this document and in `docs/tasks/audit_measurements.json` (its
`notes`) describes the long-range chain as it was before D-349: `cfar.noise_model: replica`, `false_alarms_per_ping: 1.0e-3`,
the hull scale on. Since D-349 the long-range deployment files plan each ping on its own measured noise
(`noise_model: map`) at `false_alarms_per_ping: 2.0e-4`: the chain the noise-model tables above call `fix_b2e4`. The
measurements are unchanged; only what the label names has moved. The 10 000-ping proof of the new default is the next
section.

## The proof of D-349: 10 000 target-free pings a build (appended 2026-12-05)

**It does not show POP-3.** With the long-range default since D-349 (`cfar.noise_model: map`, `false_alarms_per_ping: 2.0e-4`,
the hull scale on), the deep site at 12 km gave 9 false detections in 10 000 target-free pings on `popoto_face_3x32` at sea state 3
and 6 in 10 000 on `popoto_face_3x32_ss5` at sea state 5. Neither one-sided 95 % upper bound (1.6e-3 and 1.2e-3) is at or under
POP-3's 1e-3 a ping, so POP-3 stays partly met. The measured rate is 3 to 4.5 times the detector's own budget of 2e-4, and both
pooled 95 % intervals lie wholly above it: the budget is the detector's setting, not the rate it achieves here. The detector
before D-349 on the same pings gave 82 and 71 (8.2e-3 and 7.1e-3 a ping): about nine and twelve times as many.

One part alone (`alt_a`, 1 in 5000) has its upper bound under 1e-3; the other part of the same build has 5 in 5000. A part is
not the proof: the proof is the pool of each build's two parts, planned before the jobs ran. Every number here is ours
(simulated, the illustrative deep site, assumed target strengths).

How it was run: `tools/detector_search_factor.py --at-default --scene popoto_12km_deep_sea_state_5 --builds <build> --set
environment.sea_state=<3 or 5> --pings 5000 --batch 25 --seed <seed> --variant before=cfar.noise_model=replica;cfar.false_alarms_per_ping=1.0e-3`
in `GPUSONAR_JOB=falsealarm` on an NVIDIA L4, one job a part, on tree `2150208` (simulator 0.53 s and two chains 0.12 s a ping on
the baseline, 0.82 to 0.85 s and 0.19 s on the alternate); then `--pool` on each build's two parts. The parts, the pools and the jobs
are under `docs/tasks/falsealarm_d349/` (`base_a.json`, `base_b.json`, `alt_a.json`, `alt_b.json`, `pooled_base.json`,
`pooled_alt.json`, `jobs.json`). The table is written by `tools/audit_measurements.py` from those files.

<!-- audit_measurements.py: begin proof_d349 -->
| Build | Sea state | Part | Pings (seeds) | False detections at 9 dB | Rate a ping (95 % interval) | 95 % upper bound (one-sided) | POP-3, 1e-3 | Budget, 2e-4 | At 0 dB | Before D-349 at 9 dB (rate) | Job |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `popoto_face_3x32` | 3 | base_a | 5000 (70000 to 70199) | 5 | 1.0e-03 (3.2e-04 to 2.3e-03) | 2.1e-03 | not shown | over (interval wholly above) | 6 | 44 (8.8e-03) | `6b13748bdccc34da9450791d` |
| `popoto_face_3x32` | 3 | base_b | 5000 (71000 to 71199) | 4 | 8.0e-04 (2.2e-04 to 2.0e-03) | 1.8e-03 | not shown | over (interval wholly above) | 10 | 38 (7.6e-03) | `6b13748bdccc34da9450791f` |
| `popoto_face_3x32` | 3 | **pooled** | 10000 (70000 to 70199 and 71000 to 71199) | 9 | 9.0e-04 (4.1e-04 to 1.7e-03) | 1.6e-03 | not shown | over (interval wholly above) | 16 | 82 (8.2e-03) | both |
| `popoto_face_3x32_ss5` | 5 | alt_a | 5000 (72000 to 72199) | 1 | 2.0e-04 (5.1e-06 to 1.1e-03) | 9.5e-04 | shown | not shown | 5 | 31 (6.2e-03) | `6b13748c5f905d9800585936` |
| `popoto_face_3x32_ss5` | 5 | alt_b | 5000 (73000 to 73199) | 5 | 1.0e-03 (3.2e-04 to 2.3e-03) | 2.1e-03 | not shown | over (interval wholly above) | 9 | 40 (8.0e-03) | `6b13748cdccc34da94507927` |
| `popoto_face_3x32_ss5` | 5 | **pooled** | 10000 (72000 to 72199 and 73000 to 73199) | 6 | 6.0e-04 (2.2e-04 to 1.3e-03) | 1.2e-03 | not shown | over (interval wholly above) | 14 | 71 (7.1e-03) | both |
<!-- audit_measurements.py: end proof_d349 -->
