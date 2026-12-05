# The 3 x 40 face (3.6 m rows) beside the 3 x 32 face (4.8 m rows): both options, measured at 12 km

Issue sonar-qr88, 2026-12-03. Every number here is ours (simulation and arithmetic on the build specs; one scene, an illustrative
deep site, assumed target strengths) unless it says otherwise, and names the file it comes from. The tables at the end are generated
from the committed JSONs (`tools/face3x40_study.py --doc`) and a test holds them equal (`tests/python/test_face3x40_study_doc.py`).
**The default build stays `popoto_face_3x32`.** The 3 x 40 family is a named alternate (the owner, 2026-12-03: "leave both options
documented and tested so we dont have to run again").

The owner's words: on the array, "i think we can only do 3.6 basically"; "ventral projector at the bttom of the 2m face and then the
3 arrays something liek 40 elements at 9cm, for a 2.6deg beamwidth at 8khz"; "120 channels is fine, rows stay where they are"; on
the projector, "keep the current design and use that projector [Neptune T170], lets do a one ring baseline and a 2 ring option";
"lets do 4 ring stack 210db 5-8khz"; "projector is at the bottom centre of the face".

## Results

Measured: `docs/tasks/face3x40_deep12_eval.json` (Table 4; 5 seeds, 6 pings and 4 target-free pings a seed, sea state 3 unless
named). Planner and engineering numbers: `docs/tasks/face3x40_study.json` (Tables 1-3, 5). Worse first.

1. **At the same source the 3 x 40 is worse than the 3 x 32, by about 1 dB, and at the baseline's 197 dB it does not hold the two
   resolved hulls.** One T170 ring at 197 dB, 4-6 kHz: closing 19/30 and oblique 20/30 pings against 27/30 and 30/30 on the 3 x 32;
   at the scene's own seed (61) the oblique hull is detected on 2 of 6 pings and the acceptance (every target on half its pings) fails.
   Where detected, the point is +4.84 dB against +5.91 dB and the ship +5.28 against +6.31 dB. At 203 dB (two rings) both hold
   everything, the 3 x 40 still 0.9 dB below (hulls +5.17 / +4.93 dB against +6.10 / +5.83 dB). Cause: the row's gain against
   isotropic sea noise, 13.83 dB at 5 kHz for 40 at 0.09 m against 15.05 dB for 32 at 0.15 m (the length, not the 40 hydrophones,
   sets it); the planner's free-field 12 km margin is +4.35 against +5.53 dB (D-349's budget of 2e-4 a ping; +4.63 against +5.81 dB before it). The beam is wider: 4.23 deg against 3.17 deg at 5 kHz
   (unshaded; 6.87 / 5.15 deg with the chain's Hann window).
2. **The 8 kHz mode with one ring at 197 dB fails**: closing 1/30, oblique 0/30, ship 0/30, crossing 6/30, the point 25/30 at +0.83
   dB. Absorption at 8 kHz is 0.623 dB/km against 0.314 at 5 kHz (Francois-Garrison, 12 C, 35 psu, 50 m): 7.4 dB more over the 24 km
   two-way path, which the narrower beam (2.64 deg) does not repay. With two rings (203 dB) every target is held on every seed but
   the crossing hull is detected on 20/30 pings, hulls at +1.84 / +0.85 dB. The T170's level above 6 kHz is on no record and 8-9 kHz is
   outside its band: both 8 kHz results rest on a level nobody has.
3. **The sea-state-5 waveform on the 3 x 40 (4 s, 203 dB, two rings) fails at sea state 5** on every seed (closing 10/30, oblique
   7/30). **The shipped 3 x 32 sea-state-5 alternate is thinner than its one-seed record**: it reproduces D-260's seed exactly (closing
   5/6 +1.22 dB, oblique 4/6 +0.56 dB) but over five seeds holds closing on 21/30 and oblique on 19/30, and fails the acceptance at
   seed 62 (oblique 2 of 6).
4. **Direct sound** with the projector at the bottom centre of the face (Table 5): 208.9 / 214.9 / 221.9 dB at the nearest
   hydrophone 0.254 m away for one / two / four rings, 38.6 / 44.6 / 51.6 dB over the inputs' full scale, all 120 inputs overloaded
   (the 3 x 32, at the same place since D-321: 208.7 dB, +38.3 dB; at the placeholder [4, 0, 0] its 12 km runs used: 192.5 dB, +22.1 dB). A point-source figure: it overstates a vertical-axis ring stack
   below the rows by an amount not recorded.
5. **The source levels are the owner's, flat across each sweep; the T170 sheet does not back them** at the low end of 4-6 kHz (one
   ring 192.5 dB at 4 kHz) nor anything above 6 kHz; 210 dB is 0.5 dB above four rings' resonance figure (209.5 dB). Every result
   at 197 / 203 / 210 dB is conditional on that.
6. **The planner ranks the options the same way and is optimistic for the hulls, as it was for the 3 x 32 (D-260)**: its margins
   are for an unresolved, non-moving target (Tables 2, 3). At the deep site at sea state 3 it gives `large_submerged` +3.1 dB on the
   one-ring 3 x 40 (+5.3 dB on the 3 x 32), where the measured resolved hulls fail on 10 to 11 of 30 pings. At sea state 4 the
   one-ring 3 x 40 is -2.2 dB (3 x 32: -1.0); at sea state 5 the two-ring 4-6 kHz 2 s 3 x 40 is +0.7 dB. Every option leaves the
   summer-mud near-surface ship in its shadow (-82.1 dB at best, four rings; -81.9 dB before D-349).
7. **Better.** Four rings at 210 dB over 5-8 kHz hold everything on every seed with the largest margins measured: hulls +10.43 /
   +10.76 dB, ship +15.17 dB, point +17.11 dB (30/30 each); free field +16.88 dB (+17.15 dB before D-349). Two rings at 203 dB over 4-6 kHz hold everything
   (hulls +5.17 / +4.93 dB). No false detection on any target-free ping of any variant (0 in 20 a variant at the default budget then, 1e-3 a ping; the measured hulls here are of the chain before D-349).
8. **Control.** The 3 x 32 at the scene's seed reproduces the committed evaluation (`docs/tasks/doppler_deep12_eval.json`
   `ss3_baseline`, D-262): the same detected pings, margins within 0.0012 dB; the 3 x 32 sea-state-5 alternate reproduces D-260's
   `ss5_hfm4p203` within 0.0012 dB. Moving the 3 x 40 projector from [4, 0, 0] (job 1) to the bottom centre (job 2) moved the
   3 x 40 margins per seed by up to 1.1 dB (mean +0.1 to +0.2 dB) and the detections by 1 or 2 of 90 pings, and changed one
   verdict: the one-ring 3 x 40 at seed 61 passes with [4, 0, 0] (oblique 3 of 6) and fails at the bottom centre (2 of 6); that case
   sits on the threshold (`face3x40_deep12_eval_job1.json` against `face3x40_deep12_eval.json`, seeds 61-63).
9. **Choosing.** At the source the owner chose for the baseline (one ring, 197 dB) the 3 x 32 is the only array that holds the
   12 km sea-state-3 acceptance. The 3 x 40 holds it with two rings (203 dB, 4-6 kHz) or four (210 dB, 5-8 kHz). Per decibel of
   source the 3 x 32 stays about 1 dB ahead; the 3 x 40 is 1.2 m shorter, needs 15 boards for 12 (120 channels for 96: 25 % more
   data, 295 Mbit/s for 236) and has no grating lobe up to 8 kHz anywhere (the 3 x 32's 0.15 m pitch is 0.80 of a wavelength at
   8 kHz, so it cannot use the 5-8 kHz band without grating lobes inside the +-60 deg sector).

## What was done

- Row module `long_3p6m` (40 at 0.09 m; count and pitch the owner's stated values) and five builds on it, each generating its sonar,
  `_clocks` and deployment file through `tools/build_from_spec.py` (nothing hand-edited): `popoto_face_3x40` (4-6 kHz 2 s hyperbolic
  sweep, one T170 ring, 197.0 dB), `popoto_face_3x40_2ring` (same sweep, two stacked rings, 203.0 dB), `popoto_face_3x40_4ring`
  (5-8 kHz 2 s, four stacked rings, 210.0 dB, the owner's values), `popoto_face_3x40_8k` (7-9 kHz 2 s, one ring, 197.0 dB; opt-in),
  `popoto_face_3x40_ss5` (4-6 kHz 4 s, two rings, 203.0 dB: the sea-state-5 waveform, cheap to add). Rows at the 3 x 32's heights
  (-0.75, -0.20, +0.75 m). Projector at the bottom centre of the face, `position_m` [0, 0, 1.0] (owner's statement; exact offset
  unconfirmed). The wider bands needed no hand edit: the sonar's centre frequency, the deployment file's coverage budget and
  absorption, the simulator's noise, absorption, bubble loss and reverberation all follow the waveform (`tests/python/test_face3x40.py`).
- The measurement: `tools/doppler_gpu_runs.sh` `deep12` gained an opt-in `GPUSONAR_DOPPLER_DEEP12_BUILDS` (the scene's sonar replaced by a
  build's generated sonar; `<build>:<case>+<case>` for a build's own cases) and `GPUSONAR_DOPPLER_DEEP12_SEEDS`; without them the
  sub-run is as before (its existing test, and a new one for the builds). The scene is the one the baseline was judged on
  (`popoto_12km_deep_sea_state_5` at sea state 3; D-260, D-262): `large_submerged` closing, oblique, crossing, the `ship`, the point
  target; 6 pings and 4 target-free pings a seed; C++ chain (both engines on `ss3_baseline`); rows added in power (`elevation={}`).
  Reduced by `tools/face3x40_study.py --measured` into `docs/tasks/face3x40_deep12_eval.json` (job 6b114560cffacbec9ab4168b, tree
  859334f, projector at the bottom centre) and `docs/tasks/face3x40_deep12_eval_job1.json` (job 6b1141d3ee94d665b6fe3fa1, tree
  57325b6, projector at the 3 x 32 placeholder [4, 0, 0] on every build).
- The planner: `tools/face3x40_study.py` computes for every build the free-field 12 km margin (`buildspec.performance`, as
  `docs/design/derived.json` and DESIGN.md do) and each illustrative site's depth plan (`depthplan.plan`, as
  `docs/design/popoto_depth_planner.json`), into `docs/tasks/face3x40_study.json`. DESIGN.md prints both families
  (`reference_plan.array_alternates`).

## Limits of these numbers

- One scene, one site (illustrative), assumed target strengths; 6 pings a seed. A hull's margin of under 1 dB moves by a few tenths
  between seeds (Table 4).
- **The simulated source is a point of the stated level in every direction and across the whole sweep.** The T170 sheet as read
  (via secondary; `tools/projector_candidates.py`, `docs/design/projector_selection.md` Sec. 7): 135 / 139 / 140 dB re 1 uPa/V at
  4 / 5 / 6 kHz (read off the plot, +-1 dB), so one ring at 750 V rms gives 192.5 / 196.5 / 197.5 dB, and **no level at 6.5-8 kHz is
  on record** (and 8-9 kHz is outside the ring's 4-8 kHz band). Two rings: +6.0 dB; four: +12.0 dB (ours; in phase on the
  horizontal; `SOURCE_ARRAYS`, `stack_array_factor_db`). So the sheet does not back 197 / 203 / 210 dB at the low end of 4-6 kHz, nor
  anything above 6 kHz; 210 dB is 0.5 dB above the four-ring resonance figure (209.5 dB). The 2 s pulse every 18.9 s is a 10.6 % duty
  against the ring's 10 % rating (4 s every 20.9 s: 19.1 %). Cavitation at 210 dB is not checked; the sheet's 10 m minimum depth is
  for one ring at 750 V.
- **The ambient noise between hydrophones is simulated with the isotropic coherence** (`receiver.ambient_noise` default `coherence:
  isotropic`, `gpusonar/sim/noise.py` `baseband_gaussian_noise`: sinc(2 d / lambda) per sub-band), so the simulated row gain is the
  true directivity index (13.8 dB at 5 kHz for 40 at 0.09 m), not 10 log10(40) = 16.0 dB. Had the noise been drawn independently per
  hydrophone the simulation would have been 2.2 dB optimistic at 5 kHz (1.1 dB at 6.5 kHz, 0.2 dB at 8 kHz; `simulation_optimism_if_independent_db`
  in `face3x40_study.json`). The planner (`buildspec.budget`) uses the same isotropic figure.
- Surface reverberation by Chapman-Harris is an extrapolation above 6.4 kHz (its fitted band; `python/gpusonar/coverage.py` warns):
  the 5-8 kHz and 7-9 kHz cases rest on it there.
- **Direct sound** (`buildspec.describe`, a point source; Table 5): with the projector 0.25 m under the lowest row the nearest
  hydrophone is 0.254 m away and every one of the 120 inputs is overloaded for the whole pulse. The point source overstates it for a
  vertical-axis ring stack below the rows (a ring's pattern has nulls on its axis) by an amount not recorded. The 12 km window opens at
  11.3 km, so no run here contains the direct sound; the receive side near the projector (blanking, recovery) is not measured.
- The chain in these runs is `LiveChain`'s defaults with the rows added in power, as the committed evaluation used
  (`tools/doppler_bank_eval.py`); it is not the deployment file's chain (which adds `cfar.hull_span_m: 100.0`).

## Proposed decision entry (for the orchestrator; not in DECISIONS.md)

**D-xxx The 3 x 40 face (3.6 m rows) is a documented alternate beside the default 3 x 32; measured at 12 km with one, two and four
Neptune T170 rings (issue sonar-qr88; branch auditfix-9-face3x40; no default moved).** 2026-12-03. Ours (NVIDIA L4, jobs
6b1141d3ee94d665b6fe3fa1 and 6b114560cffacbec9ab4168b; 5 seeds, 6 pings and 4 target-free pings a seed; the illustrative deep site;
assumed target strengths; `docs/tasks/face3x40_deep12_eval.json`, `docs/tasks/FACE_3X40_STUDY.md`).

- **Worse, first.** At the baseline's source (one ring, 197 dB, 4-6 kHz) the 3 x 40 does not hold the resolved hulls at sea state 3
  (closing 19/30, oblique 20/30; seed 61 fails: oblique 2 of 6); at equal source it is about 1 dB below the 3 x 32 (row gain against
  isotropic noise 13.83 against 15.05 dB at 5 kHz). The 7-9 kHz mode at 197 dB fails (hulls and ship 0 or 1 of 30; 7.4 dB more
  two-way absorption at 12 km than at 5 kHz). The 3 x 40 with the 4 s 203 dB sea-state-5 waveform fails at sea state 5 on every
  seed. The shipped 3 x 32 sea-state-5 alternate, measured on one seed in D-260, holds closing 21/30 and oblique 19/30 over five
  seeds and fails at seed 62. The projector at the bottom centre puts 208.9 / 214.9 / 221.9 dB (one / two / four rings; point
  source) on the nearest hydrophone, 38.6 / 44.6 / 51.6 dB over full scale. The T170 sheet as read (via secondary) gives 192.5 /
  196.5 / 197.5 dB a ring at 4 / 5 / 6 kHz and nothing above 6 kHz: the 197 / 203 / 210 dB used are the owner's, flat across the
  sweep, and the sheet does not back them at the low end of 4-6 kHz nor above 6 kHz; 210 dB is 0.5 dB above four rings' 209.5 dB.
- **Measured better.** Two rings (203 dB, 4-6 kHz): every target on every seed, hulls +5.17 / +4.93 dB (the 3 x 32 at 203 dB:
  +6.10 / +5.83). Four rings (210 dB, 5-8 kHz): every target on every seed, hulls +10.43 / +10.76 dB. No false detection in any
  target-free ping. The control reproduces `doppler_deep12_eval.json` ss3_baseline within 0.0012 dB.
- The owner's words: "i think we can only do 3.6 basically"; "ventral projector at the bttom of the 2m face and then the 3 arrays
  something liek 40 elements at 9cm, for a 2.6deg beamwidth at 8khz"; "120 channels is fine, rows stay where they are"; "keep the
  current design and use that projector [Neptune T170], lets do a one ring baseline and a 2 ring option"; "lets do 4 ring stack 210db
  5-8khz"; "projector is at the bottom centre of the face"; "leave both options documented and tested so we dont have to run again".
- What changed: row module `long_3p6m`; builds `popoto_face_3x40`, `_2ring`, `_4ring`, `_8k`, `_ss5` with their generated sonar,
  `_clocks` and deployment files; `tools/doppler_gpu_runs.sh` `deep12` names builds and seeds (opt-in; default unchanged, held by its
  test); `tools/face3x40_study.py`; DESIGN.md prints the 3 x 40 family as an array alternate. The default build, every existing
  build's files and the record schema are unchanged.

## Tables

<!-- generated by tools/face3x40_study.py --doc from the committed JSON: do not edit -->

#### Table 1. The two array options side by side (ours; `docs/tasks/face3x40_study.json`)

| | 3 x 32 (default) | 3 x 40 (alternate) |
| --- | --- | --- |
| Row: hydrophones x pitch, length | 32 x 0.15 m, 4.80 m | 40 x 0.09 m, 3.60 m |
| Channels, boards | 96, 12 | 120, 15 |
| Data rate, all channels | 235.9 Mbit/s | 294.9 Mbit/s |
| Beam -3 dB at 5 kHz, unshaded / Hann | 3.17 / 5.15 deg | 4.23 / 6.87 deg |
| Beam -3 dB at 8 kHz, unshaded / Hann | 1.98 / 3.22 deg | 2.64 / 4.29 deg |
| pitch / lambda at 6 / 8 / 9 kHz | 0.60 / 0.80 / 0.90 | 0.36 / 0.48 / 0.54 |
| Grating-lobe-free steering at 6 / 8 / 9 kHz | 41.8 / 14.5 / 6.4 deg | 90.0 / 90.0 / 58.4 deg |
| Row gain vs isotropic noise at 5 kHz (10 log10 N) | 15.05 (15.05) dB | 13.83 (16.02) dB |
| Free-field margin at 12 km, 4-6 kHz 197 dB, +25 dB target | +5.53 dB | +4.35 dB |

#### Table 2. Every build: band, source, planner (ours; `docs/tasks/face3x40_study.json`)

| Build | Family | Band, pulse | Source (rms, model) | Beam at centre, unshaded | Grating-free at top of band | Absorption at centre | Free-field margin 12 km | Deep site ss3 / ss4 / ss5, `large_submerged` | Same, `ship` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `popoto_face_3x32` | 3 x 32 | 4-6 kHz, 2 s | 197 dB, Neptune T170 | 3.17 deg | 41.8 deg | 0.314 dB/km | +5.53 dB | +4.0 / -1.3 / -4.4 dB | +5.9 / +0.8 / -3.5 dB |
| `popoto_face_3x32_ss5` | 3 x 32 | 4-6 kHz, 4 s | 203 dB, 2 x Neptune T170 (vertical stack) | 3.17 deg | 41.8 deg | 0.314 dB/km | +14.56 dB | +13.1 / +7.7 / +4.6 dB | +15.0 / +9.8 / +5.6 dB |
| `popoto_face_3x40` | 3 x 40 | 4-6 kHz, 2 s | 197 dB, Neptune T170 | 4.23 deg | 90.0 deg | 0.314 dB/km | +4.35 dB | +2.9 / -2.5 / -5.6 dB | +4.8 / -0.4 / -4.6 dB |
| `popoto_face_3x40_2ring` | 3 x 40 | 4-6 kHz, 2 s | 203 dB, 2 x Neptune T170 (vertical stack) | 4.23 deg | 90.0 deg | 0.314 dB/km | +10.35 dB | +8.9 / +3.5 / +0.4 dB | +10.8 / +5.6 / +1.4 dB |
| `popoto_face_3x40_4ring` | 3 x 40 | 5-8 kHz, 2 s | 210 dB, 4 x Neptune T170 (vertical stack) | 3.25 deg | 90.0 deg | 0.452 dB/km | +16.88 dB | +14.1 / +10.0 / +6.9 dB | +16.7 / +11.5 / +7.5 dB |
| `popoto_face_3x40_8k` | 3 x 40 | 7-9 kHz, 2 s | 197 dB, Neptune T170 | 2.64 deg | 58.4 deg | 0.623 dB/km | +2.32 dB | -0.7 / -4.5 / -7.5 dB | +2.0 / -3.2 / -7.2 dB |
| `popoto_face_3x40_ss5` | 3 x 40 | 4-6 kHz, 4 s | 203 dB, 2 x Neptune T170 (vertical stack) | 4.23 deg | 90.0 deg | 0.314 dB/km | +13.39 dB | +11.9 / +6.6 / +3.5 dB | +13.8 / +8.7 / +4.4 dB |

#### Table 3. The planner at each illustrative site: the best margin at 12 km over own depth, `large_submerged` / `ship` (ours; `depthplan.plan`, its margin-planned own depth)

| Site | `popoto_face_3x32` | `popoto_face_3x32_ss5` | `popoto_face_3x40` | `popoto_face_3x40_2ring` | `popoto_face_3x40_4ring` | `popoto_face_3x40_8k` | `popoto_face_3x40_ss5` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `deep_no_bottom_return` | +10.1 / +11.4 | +19.1 / +20.4 | +8.9 / +10.2 | +14.9 / +16.2 | +20.8 / +22.6 | +4.6 / +8.2 | +18.0 / +19.3 |
| `deep_no_bottom_return_sea_state_5` | -4.4 / -3.5 | +4.6 / +5.6 | -5.6 / -4.6 | +0.4 / +1.4 | +6.9 / +7.5 | -7.5 / -7.2 | +3.5 / +4.4 |
| `shelf_100m_sand` | +16.4 / +22.1 | +19.4 / +25.1 | +15.2 / +20.9 | +17.6 / +23.3 | +20.4 / +22.3 | +13.9 / +17.2 | +18.2 / +23.9 |
| `slope_1000m_silt_profile` | +13.0 / +12.7 | +20.6 / +20.1 | +11.8 / +11.5 | +17.2 / +16.7 | +22.5 / +25.6 | +9.8 / +14.6 | +19.5 / +18.9 |
| `summer_60m_mud_profile` | +0.4 / -93.5 | +9.5 / -84.4 | -0.8 / -94.6 | +5.2 / -88.6 | +9.5 / -82.1 | -6.0 / -96.7 | +8.3 / -85.6 |
| `winter_200m_sand_profile` | +12.1 / +33.8 | +14.1 / +35.9 | +10.9 / +32.7 | +12.6 / +34.4 | +13.8 / +42.7 | +7.1 / +38.1 | +12.9 / +34.7 |

#### Table 5. The projector's direct sound at the hydrophones (`buildspec.describe`: a point source, which overstates it for a vertical-axis ring stack below the rows by an amount not recorded; ours)

| Build | Projector (body m: along, out, down) | Nearest hydrophone | Level there (rms) | Over full scale, nearest / farthest | Inputs overloaded |
| --- | --- | --- | --- | --- | --- |
| `popoto_face_3x32` | [0.0, 0.0, 1.0] | 0.261 m | 208.7 dB | +38.3 / +17.4 dB | 96 of 96 |
| `popoto_face_3x32_ss5` | [0.0, 0.0, 1.0] | 0.261 m | 214.7 dB | +44.3 / +23.4 dB | 96 of 96 |
| `popoto_face_3x40` | [0.0, 0.0, 1.0] | 0.254 m | 208.9 dB | +38.6 / +18.8 dB | 120 of 120 |
| `popoto_face_3x40_2ring` | [0.0, 0.0, 1.0] | 0.254 m | 214.9 dB | +44.6 / +24.8 dB | 120 of 120 |
| `popoto_face_3x40_4ring` | [0.0, 0.0, 1.0] | 0.254 m | 221.9 dB | +51.6 / +31.8 dB | 120 of 120 |
| `popoto_face_3x40_8k` | [0.0, 0.0, 1.0] | 0.254 m | 208.9 dB | +38.6 / +18.8 dB | 120 of 120 |
| `popoto_face_3x40_ss5` | [0.0, 0.0, 1.0] | 0.254 m | 214.9 dB | +44.6 / +24.8 dB | 120 of 120 |

#### Table 4. Measured at the deep site at 12 km through the simulator and the live chain (ours; `docs/tasks/face3x40_deep12_eval.json`, job `6b114560cffacbec9ab4168b`, tree `859334f`, seeds 61, 62, 63, 64, 65, 6 pings and 4 target-free pings a seed)

Hits are detected pings out of pings over all seeds; the margin is the mean over the detected pings (dB over the chain's threshold); false: false detections on the target-free pings at the default budget (1e-3 a ping), over all seeds.

| Variant | Build, case | Seeds | closing | oblique | crossing | ship | point | False | Every target on half its pings, every seed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `3x32_1ring_197` | `popoto_face_3x32`, `ss3_baseline` | 5 | 27/30, +1.15 | 30/30, +0.88 | 30/30, +5.56 | 30/30, +6.31 | 30/30, +5.91 | 0 in 20 | yes |
| `3x40_1ring_197` | `popoto_face_3x40`, `ss3_baseline` | 5 | 19/30, +0.97 | 20/30, +0.69 | 24/30, +5.48 | 30/30, +5.28 | 30/30, +4.84 | 0 in 20 | no |
| `3x40_4ring_210` | `popoto_face_3x40_4ring`, `ss3_baseline` | 5 | 30/30, +10.43 | 30/30, +10.76 | 30/30, +14.68 | 30/30, +15.17 | 30/30, +17.11 | 0 in 20 | yes |
| `3x40_2ring_203` | `popoto_face_3x40_2ring`, `ss3_baseline` | 5 | 30/30, +5.17 | 30/30, +4.93 | 29/30, +10.21 | 30/30, +10.72 | 30/30, +10.66 | 0 in 20 | yes |
| `3x40_8k_1ring_197` | `popoto_face_3x40_8k`, `ss3_baseline` | 5 | 1/30, +0.11 | 0/30, — | 6/30, +4.27 | 0/30, — | 25/30, +0.83 | 0 in 20 | no |
| `3x40_8k_2ring_203` | `popoto_face_3x40_8k`, `ss3_hfm2p203` | 5 | 30/30, +1.84 | 30/30, +0.85 | 20/30, +4.83 | 30/30, +1.14 | 30/30, +5.83 | 0 in 20 | yes |
| `3x32_2ring_203` | `popoto_face_3x32`, `ss3_hfm2p203` | 5 | 30/30, +6.10 | 30/30, +5.83 | 30/30, +11.35 | 30/30, +11.84 | 30/30, +11.76 | 0 in 20 | yes |
| `3x32_ss5_4s_203` | `popoto_face_3x32_ss5`, `ss5_baseline` | 5 | 21/30, +0.97 | 19/30, +0.71 | 30/30, +4.70 | 30/30, +4.32 | 30/30, +5.27 | 0 in 20 | no |
| `3x40_ss5_4s_203` | `popoto_face_3x40_ss5`, `ss5_baseline` | 5 | 10/30, +0.47 | 7/30, +0.53 | 26/30, +4.32 | 30/30, +3.47 | 29/30, +4.11 | 0 in 20 | no |

Control: the 3 x 32 at the scene's seed against the committed `docs/tasks/doppler_deep12_eval.json` ss3_baseline: reproduced (same detected pings; largest margin difference 0.0011 dB, tolerance 0.2 dB).

<!-- end of generated -->

