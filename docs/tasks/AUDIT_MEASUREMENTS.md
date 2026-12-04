# The measurements behind POP-3's headline claims (sonar-esy9, 2026-12-03)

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
   contradicts POP-3's "met" at this site; the status word is the owner's and is not changed here. The detector's own count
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
`docs/tasks/audit_measurements.json`. The derivation is `docs/PHYSICS_NOTES.md` Sec. 47. No default, shipped configuration,
deployment file or committed result is changed; the fix is the opt-in chain key `cfar.noise_model: map`
(`docs/CONFIGURATION.md`).

### What failed, is uncertain or was not done (read first)

FA_FIRST_PLACEHOLDER

### The cause, by controlled replay

FA_CAUSE_PLACEHOLDER

### The budget arithmetic for the deployed map

As the code computes it (replica) and as it should be on this noise field, for `popoto_face_3x32` and `_ss5` at the scene's
window (the two builds' maps are the same: 699 cells of 2 m x 241 bearings, 8 samples a cell, three rows added, 28.7
independent beams; `live.detector_plan`; `PHYSICS_NOTES.md` Sec. 47):

| Test | Share of 1e-3 a ping | Independent tests on this map (replica / map) | Probability a test (replica / map) | Threshold, dB (replica / map) | What its null assumes (replica) | What this noise field gives (measured on the map) |
| --- | --- | --- | --- | --- | --- | --- |
| single sample | 3.3e-4 | 559 636 / 559 636 | 5.96e-10 / 5.96e-10 | 9.58 / 9.58 | Erlang(3) a sample, 0.192 tests a resolution and beam x u | the marginal holds (3 rows: 2.95 to 3.00 looks); its tail 1.2 to 1.6 times the model at 1e-3 to 1e-5 a sample on the scene (8 pings), 1.0 on white noise |
| cell mean (2 m) | 3.3e-4 | 58 796 / 57 705 | 5.67e-9 / 5.78e-9 | 4.94 / 5.34 | 5.54 looks a row (the replica's autocorrelation: white noise after compression) | 4.26 to 4.94 looks a row, mean 4.56 (12 000 pings, the two builds); 5.26 on white noise at the scene's level |
| hull (100 m, 5 of 51) | 3.3e-4 | 6 949 / 7 075 | 4.80e-8 / 4.71e-8 | 6.88 / 7.00 | top 5 of 283 Gamma(3) draws (51 x 5.54 looks); the cell mean's search constant 0.598 and growth law | 400 draws fit its tail on white noise at 1e-2 and 1e-3 a window, 400 to 600 on the scene's; alone on white noise it runs 1.17 to 1.89 times its share at 3 to 0.1 a ping, rising as the budget tightens (350 pings) |

The number of tests is the map's own (the plan is made for the cells the record holds; the elevation settings do not change
the map, the bearing span is in the beam count): the count is not what is wrong. Two of the three nulls are: the cell mean's
looks on noise that is not white across the band, and the hull's draws and its own count, which was borrowed from the cell
mean's (D-288) and never measured.

### The fix (opt-in) and the trade

FA_FIX_PLACEHOLDER

<!-- audit_measurements.py: begin noise_runs -->
<!-- audit_measurements.py: end noise_runs -->

The 12 km evaluation on the deployed chain, five seeds 61 to 65, as D-328's table (`GPUSONAR_DOPPLER_DEEP12_CHAIN=build`,
arms on the same records; `hull` is D-328's arm again and gives its numbers to the last digit; `fix` is
`--chain-set cfar.noise_model=map`, `fix_b2e4` and `fix_b1e4` add `cfar.false_alarms_per_ping` 2e-4 and 1e-4; the margin is
against each arm's own single-sample threshold; job `6b1263a49a452457e186e6a6`, a10g-small; both engines on the baseline's
arms, margins equal to 1.0e-6 dB). The baseline `popoto_face_3x32`, sea state 3:

<!-- audit_measurements.py: begin noise_deep12_baseline -->
<!-- audit_measurements.py: end noise_deep12_baseline -->

The sea-state-5 alternate `popoto_face_3x32_ss5`, sea state 5:

<!-- audit_measurements.py: begin noise_deep12_alternate -->
<!-- audit_measurements.py: end noise_deep12_alternate -->

### Jobs

FA_JOBS_PLACEHOLDER
