# Handoff: start here

The entry point for whoever continues this work: a hardware engineer, a software engineer,
or a coding model with no conversation history. Written 2026-11-24 at commit `933972b`
(decisions to D-181), brought to decisions D-203 (the opt-in 3-D propagation tier is D-202)
(`88e9b56`), then to D-225 (`b88c458`), D-229 (`61cfb66`), D-234 (`4057d65`), D-240 (`8581533`), D-245 (`f40d4c3`), D-250 (`bda7c7d`), D-254 (`e06fac8`), D-261 (`08ddfab`), D-263 (`e16e214`), D-267 (`cd620b4`), D-274 (`a8d0544`), D-278 (`e8d8383`), D-282 (`7fede84`), D-283 (`15cacec`), and D-289 / D-290 (2026-12-01: GPU Doppler `sweep_bank` `1.7–2.3x` faster `D-287`, opt-in `cfar.hull_span_m` `D-288`, Holoscan/HSB whole-array clock & `--listen` parity `D-285`, `< 3`-cell window parity & `fls_{300k,750k}` `D-286`, 3-shard CUDA suite at `b965256` **`3771 passed, 47 skipped, 4 xfailed, none failed`** `D-289`, plus `docs/FUTURE_WORK.md`, `docs/HYDROPHONE_LAYOUTS.md`, `docs/SCENARIO_ATLAS.md` and `docs/ASSUMPTIONS_AND_REFERENCES.md`). Everything said here was checked against the repository then;
where two documents disagree, trust in this order: code and configs, `docs/DECISIONS.md`
(later entries amend earlier ones), `docs/STATUS.md`, `docs/RESULTS.md`, the rest.

## What the project is

1. One GPU software suite for three sonars: a forward-looking sonar (FLS), a synthetic
   aperture sonar (SAS) and a long-range flank line array on "Popoto" capture boards.
2. A C++20/CUDA core (`libs/`), a Python package (`python/gpusonar/`), tools (`tools/`),
   YAML configuration (`configs/`) and tests (`tests/cpp`, `tests/python`); one record
   format, one backprojection kernel, one simulator for all modes.
3. A live chain for the long-range array (beamform, detect, track, classify, elevation and
   depth) in two engines, C++ and Python, held equal by tests, with a path through
   Holoscan and Holoscan Sensor Bridge.
4. A design for a 12 km array (32 hydrophones a row, 4 to 6 kHz, 197 dB, one to three
   rows) with its link budget, builds, parts and deployment files generated from specs.
5. **All of it is simulation and analysis. No sonar described here is built; nothing has
   run on a vehicle, the boards, a DGX Spark, a Jetson, Sensor Bridge hardware or real
   data.** Hardware facts are design values or placeholders, flagged `unconfirmed`.

## Start here

**A hardware engineer**

1. [HARDWARE.md](HARDWARE.md) and [`docs/HYDROPHONE_LAYOUTS.md`](../HYDROPHONE_LAYOUTS.md):
   the arrays, element coordinates, board wiring, grating-lobe cones, 3-D beam patterns
   (`docs/layouts/beams_3d_viewer.html`), projector, navigation unit, what is assumed and
   what is unconfirmed (consolidated in [`docs/ASSUMPTIONS_AND_REFERENCES.md`](../ASSUMPTIONS_AND_REFERENCES.md)).
2. [`docs/STATUS.md`](../STATUS.md), "Open questions for the project owner", questions 1
   to 12 (and [`docs/FUTURE_WORK.md`](../FUTURE_WORK.md), sections 2, 5 and 6): what the
   design is waiting for.
3. [`docs/REFERENCE_DESIGN.md`](../REFERENCE_DESIGN.md): from a spec sheet to a simulated
   and then a real system; the six builds in `configs/builds/` (plus the sea-state-5 placeholder
   `popoto_face_3x32_ss5`).
4. [`docs/DESIGN.md`](../DESIGN.md) (generated; link budgets, data rates, the 12 km design
   point) and the diagrams and parts lists in `docs/design/`; the 12 km trade study per site and
   target class is `docs/design/popoto_trade_study.md` (D-233: read its "answer, worst first" and its
   owner questions).
5. [`docs/DEPLOYMENT.md`](../DEPLOYMENT.md): what the vehicle has to provide, first time on
   the real hardware, the staged build, navigation and the sound-speed ladder.
6. [`docs/tasks/VEHICLE_ADAPTERS.md`](../tasks/VEHICLE_ADAPTERS.md): the 17 questions about
   the boards' output and the navigation interface. Since D-184 to D-200 each board may send its
   own stream (every receiver merges them); the boards' capture starts must agree with true time
   to about 0.8 ms, and a board must stream 0.25 s before the first transmit that matters.
7. [OUTPUTS.md](OUTPUTS.md), sections 1.8, 1.9, 1.11 and 2.1, and
   [`docs/SCENARIO_ATLAS.md`](../SCENARIO_ATLAS.md): what the design does in simulation
   and where it fails.
8. [SIMULATION.md](SIMULATION.md): what the simulator behind those numbers models and what
   it leaves out, before trusting any of them for hardware.

**A software engineer**

1. [`docs/HANDOFF.md`](../HANDOFF.md) and [`docs/FUTURE_WORK.md`](../FUTURE_WORK.md): the
   rules in force, how to build and test here, GPU jobs, how the work has been done, the
   false failures, and the open-work roadmap.
2. [SOFTWARE.md](SOFTWARE.md) and [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md): the
   architecture, simulation vs real chains (`docs/architecture/*.png`), and where each thing lives.
3. [TESTS.md](TESTS.md): what is tested, how, and what is not. Then
   [EXAMPLES.md](EXAMPLES.md), twelve worked examples to run on the CPU, with what failed
   first, and [SIMULATION.md](SIMULATION.md) (with [`docs/SCENARIO_ATLAS.md`](../SCENARIO_ATLAS.md))
   for the simulator's models, scenarios and limits.
4. [`docs/STATUS.md`](../STATUS.md), "Open and known wrong", then
   [`docs/DECISIONS.md`](../DECISIONS.md) from D-156 on (the live chain as it is now).
5. [OUTPUTS.md](OUTPUTS.md): what the system produces today and how to regenerate it.
6. [`docs/CONFIGURATION.md`](../CONFIGURATION.md) for keys;
   [`docs/DEPLOYMENT.md`](../DEPLOYMENT.md), "The report line", for the output contract;
   [`docs/RECORD_FORMAT.md`](../RECORD_FORMAT.md) for the input contract (`schema 1.1.0`, reads `1.0.0` and `1.1.0`).
7. [`docs/RESULTS.md`](../RESULTS.md) (`docs/benchmarks/README.md`) for a number,
   [`docs/PHYSICS_NOTES.md`](../PHYSICS_NOTES.md) for a derivation,
   [`docs/ASSUMPTIONS_AND_REFERENCES.md`](../ASSUMPTIONS_AND_REFERENCES.md) and
   [`docs/REFERENCES.md`](../REFERENCES.md) for a source and how far it is confirmed.

**A coding model**

1. `CLAUDE.md` and `AGENTS.md` at the repository root (issue tracking with `bd`; the
   conservative git policy).
2. [`docs/HANDOFF.md`](../HANDOFF.md), all of it. Sections 2 (rules), 3 (build and test on
   this machine) and 11 (how to work here) are binding.
3. [`docs/FUTURE_WORK.md`](../FUTURE_WORK.md), this page's state table and risks, then
   `.beads/issues.jsonl` (or `bd ready --json`) for the open work.
4. For the task at hand: the task file if there is one
   ([`docs/tasks/VEHICLE_ADAPTERS.md`](../tasks/VEHICLE_ADAPTERS.md),
   [`docs/tasks/REAL_DATA.md`](../tasks/REAL_DATA.md); both say to ask the owner their
   questions before any code; [`docs/tasks/PROPAGATION_3D.md`](../tasks/PROPAGATION_3D.md) for 3-D
   propagation, its packages done and its open questions; [`docs/tasks/SST_GAPS_JACKSON.md`](../tasks/SST_GAPS_JACKSON.md) for acoustic/boundary extensions; [`docs/tasks/DOPPLER.md`](../tasks/DOPPLER.md) for
   Doppler, its packages D2, D4, D3, D8, D5 and `sonar-j1f9` done, and "Deep site at 12 km"), else the `DECISIONS.md` entries that touch the files you
   will change (`grep -n "<file or key>" docs/DECISIONS.md`).
5. [SOFTWARE.md](SOFTWARE.md), [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md) and [TESTS.md](TESTS.md) for where things are and which
   tests hold them; [SIMULATION.md](SIMULATION.md), [`docs/SCENARIO_ATLAS.md`](../SCENARIO_ATLAS.md) and [`docs/HYDROPHONE_LAYOUTS.md`](../HYDROPHONE_LAYOUTS.md) for the simulator, scenes and arrays; [EXAMPLES.md](EXAMPLES.md)
   for commands that are known to run on the CPU and what their output looks like.
6. Before quoting any number: find it in [`docs/RESULTS.md`](../RESULTS.md) or a JSON under
   `docs/`, and check the decision that last moved it. Do not quote from memory, and do not
   trust the main checkout's built module without rebuilding it (`docs/HANDOFF.md`,
   section 3).

## Current state

| Item | State | Source |
| --- | --- | --- |
| Branch | `claude/gpu-sonar-suite-u289p5` (D-268 to D-290 merged; CUDA suite verified across 3 shards at `b965256`, 102-scenario 2-D/3-D atlas rendered on CUDA in `6b0f349b54072e8b717582fd`) | `git log`, `git branch` |
| Latest decision | D-290 (`sonar-lkga`, `sonar-u2fu`, `sonar-sd7u`, `sonar-x4r7`, `sonar-rhr1` closed: `ARCHITECTURE.md` + 9 system/chain/physics PNGs, `HYDROPHONE_LAYOUTS.md` + 7 layout/3-D beam PNGs + offline `beams_3d_viewer.html` + Stage 7 SS5 build diagram, `ASSUMPTIONS_AND_REFERENCES.md` + `PHYSICS_NOTES.md` Secs. 35–36, all `102 × 4` 2-D/3-D/GPU/WebGL scenario views in `SCENARIO_ATLAS.md`, and `FUTURE_WORK.md` + handoff refresh) and D-284..D-289 (`sonar-bbqr`, `sonar-8fzu`, `sonar-pnyv`, `sonar-r8nr`, `sonar-j1f9` closed; `sonar-w3fq`, `sonar-2bjq` narrowed to owner default/tuning questions). Worst first: **as deployed at 12 km (`gradient_prior`) depth still cannot tell a submerged target from a ship** (`0.05 / s`: 2400 m sigma; `buildspec.py` `sound_speed.rung: "pre_mission"` defaults `anchor_local: true` in D-281, cutting 12 km median `\|dz\|` `148.8 -> 16.4 m` and `sigma` `±2479 -> ±70 m`, while shipped `popoto_face_3x32.yaml` stays on `rung: local` awaiting Q71/Q72, `sonar-971n`), **schema `1.0.0` binaries reject `waveform_type = 4` (`1.1.0` reads both `1.0.0` and `1.1.0`), `range_doppler: full` multiplies tracker velocity scatter by `6 s` on 2 s HFM, opt-in `cfar.hull_span_m` (`D-288`) stays off by default (`+0.09 dB` point budget-split cost and wider radial gate when enabled), and Sensor Bridge `LinuxReceiverOp` caps `pages <= 4096` at 8/12 per-board streams (`D-285`)**. **Better in D-284..D-288:** L4 GPU `sweep_bank` speeds up `1.7–2.3x` via `BankBpRowKernel` + filter cache + stacked-row batching + resident detector (`flank_patrol` `0.393/0.418 -> 0.213/0.250 s`, `popoto_far_mover` `0.349/0.374 -> 0.152/0.188 s`, `6b0e96446c5d61fff192f809`), opt-in `cfar.hull_span_m: 100.0` gains `+3.43/+3.41 dB` on 100 m hulls and at 12 km (`popoto_12km_deep`, `6b0ea55a6c5d61fff19305f5`) boosts `oblique` `+6.85 -> +9.48 dB` while collapsing `[9..9] -> [5..5]` detections/ping and fixing `closing` `multipath -> mover`, Holoscan and `sonar_live_hsb.py receive` honour whole-array `clock_ppm`/`clock` and match `sonar_live --listen`, Python `LiveChain` refuses `< 3`-cell windows identically to C++, `fls_{300k,750k}.yaml` are added, and `software_diagrams.py`, `SIMULATION.md`, `REFERENCE_DESIGN.md`, and `DESIGN.md` are reconciled. Earlier: D-283 (`15cacec`, `3695 passed`), D-282 (`7fede84`, `3692 passed`), D-278 (`e8d8383`, `3684 passed`), D-274 (`a8d0544`, `3680 passed`) | `docs/DECISIONS.md` |
| Scenario files | 102 in `configs/scenarios/` (counted at D-267, `c431dbd`, as D-267 states; all 102 carry `docs/scenarios/<name>.png`, `docs/figures/scenes/<name>_3d.png`, `docs/figures/scenes/<name>.png`, and `docs/figures/scenes/<name>.html` since D-290): 76 before D-201, its 4 multipath scenes, `flank_seamount_3d`, the nine 3-D scenes and twins of D-204, `asiaex_dahl_2004` (D-217), the four Doppler scenes of D-231 (`flank_patrol_doppler`, `flank_patrol_doppler_underway`, `popoto_far_mover_doppler`, `popoto_12km_doppler`), `flank_patrol_doppler_tone` (D-237), `popoto_12km_large_submerged` and `popoto_12km_large_submerged_tone` (D-243), `popoto_12km_deep` and `popoto_12km_deep_sea_state_5` (D-260), `popoto_short_range_mode` and `popoto_elevation_short_range` (D-265) | `docs/SCENARIOS.md`, `docs/SCENARIO_ATLAS.md` |
| Last full GPU suite | **3771 passed, 47 skipped, 4 xfailed, none failed**, as three CUDA shards at `b965256` (`l4x1` `6b0ea1de54072e8b7174743a`, `a10g-large` `6b0e90796c5d61fff192f358` and `6b0e907a6c5d61fff192f35a`; `232` C++ GoogleTests, `231` passed + `1` CPU-only skip on CUDA in `32.17 s`, `0` failed; `187` Python test files / `2231` `def test_` functions at D-290; D-289; an earlier `a10g-large` Shard 1 run `6b0e93896c5d61fff192f603` hit `sonar-4zx` cgroup-throttled `6.64–9.16 ms` loopback jitter with `0` lost frames and passed `1189/1189` on `l4x1`). Before: 3695 passed, 45 skipped, 4 xfailed at D-283; 3692 passed at D-282; 3684 passed at D-278; 3680 passed at D-273; 3567 passed at D-267 | D-290, D-289, D-283, D-282, D-278 |
| Last whole CPU suite in one run | the tree of D-157, `605a4e1` (2026-11-22; 157 of 157 ctest entries); not rerun in one go since. From D-158 to D-201 and the 3-D work each package ran its affected files only | `docs/STATUS.md`, "State of verification of this tree" |
| Gallery (`docs/figures/`, `gallery.json`) | **regenerated whole on an NVIDIA L4 under D-279 (`FLANK_MULTIPATH = True`, `RANGE_DOPPLER = "full"`, `LEADING_BEARING = "cluster"`, 2 s HFM baseline, and D-272 `exp(+i omega t)` reflection phase)** (job `6b0d19b56c5d61fff190b8fd`, `627.6 s`, committed in `7e96c83`; 57 files; D-279). **Worse against D-273's gallery (`bd3fa6f0`), first:** `popoto_12km` ship `0.31 -> 2.32 m` from its outline (`centroid` `2.61 -> 3.48 m`, `mover`), FLS still mooring buoys up to `+0.16 m`, `fls_170k_traffic` `boat_closing` centroid `4.51 -> 5.85 m` (`0.00 m` from outline); **better:** `flank_patrol` wreck **`14.13 -> 5.57 m`** (`static`), submarine **`0.94 -> 0.27 m`** (`mover`, tracks `5 -> 3`), `popoto_env_gravel_30m` ship **`15.02 -> 8.42 m`** (`1` track), `popoto_env_winter_sand_200m` **`4.44 -> 3.64 m`**, `popoto_far_mover` **`1.16 -> 0.49 m`**, FLS moving boats' centroids `0.59 -> 0.45 m`, `1.26 -> 0.84 m`, `0.84 -> 0.57 m`. **All other generated outputs are fresh:** `docs/architecture/*.png`, `docs/layouts/*`, `docs/design/build_*`, `docs/design/popoto_parts.*`, `docs/scenarios/*.png` (`102`), `docs/figures/scenes/*.{png,_3d.png,html}` (`102 × 3`, job `6b0f349b54072e8b717582fd`) (D-290), `docs/DESIGN.md`, `docs/REFERENCE_DESIGN.md`, `docs/handoff/img/backends_head.png` (D-284 `6e1c97d`), `docs/design/popoto_depth_planner.json` and `docs/handoff/examples/live_popoto_12km_*` (D-283 `5e8c65a`, L4 job `6b0e04e354072e8b7173bdea`), `docs/tasks/depth_range_sweep.json` (D-280 `job 6b0d455854072e8b717244ad`), `docs/handoff/examples/gallery_quick_fls_120k_transit.*` (D-279), `docs/tasks/doppler_deep12_eval.json`, `docs/handoff/hardware_builds.json`, `docs/figures/sst_validation.*` and `sst_pursuit.png` (D-275 `10d0c5b`), and `docs/tasks/doppler_{bank_eval,d3_eval,large_submerged_eval,baseline}.json`, `docs/design/popoto_12km.json`, `docs/design/popoto_trade_study.*` (D-273 `bd3fa6f0`). **Nothing committed is stale** | D-290, D-284, D-283, D-280, D-279, D-275, D-273 |
| Milestones | 1 to 10 of 13 done; 12 (propagation and reverberation) done as far as open literature allows (audited and closed 2026-11-25: `sonar-dzu`, `sonar-k7m`; `M-1` reflection phase fixed in D-272); 11 (Holoscan) and 13 (performance model, Jetson) open | `docs/STATUS.md`, "Where things stand"; `bd` |
| Open `bd` issues | 103 not closed of 256 in the export at D-290 (`5` closed in D-290: `sonar-lkga`, `sonar-u2fu`, `sonar-sd7u`, `sonar-x4r7`, `sonar-rhr1`; `5` closed in D-289: `sonar-bbqr`, `sonar-8fzu`, `sonar-pnyv`, `sonar-r8nr`, `sonar-j1f9`; `1` P3 follow-up `sonar-sjvq` opened for `HsbLiveApp` `pages <= 4096`): **P1 9** (5 in progress, 4 open), **P2 12** (12 open), **P3 51**, **P4 31** (1 in progress, 30 open). Before: 103 of 251 at D-289; 107 of 250 at D-283 | `.beads/issues.jsonl`, 2026-12-01 |
| Run on hardware or real data | nothing | `docs/STATUS.md`, first paragraph |

The open issues by theme, with ids, are in [`docs/HANDOFF.md`](../HANDOFF.md), section 8.

## Top risks and unknowns

**Worst first (`claude/gpu-sonar-suite-u289p5`, D-268 to D-289, CUDA verified across 3 shards at `b965256`): as deployed (`gradient_prior`), depth still cannot
tell a submerged target from a ship at 12 km** (the sound-speed gradient prior, 2400 m of sigma there; `buildspec.py` `sound_speed.rung: "pre_mission"` defaults `anchor_local: true` in D-281, cutting 12 km median `|dz|` `148.8 -> 16.4 m` and `sigma` `±2479 -> ±70 m`, while shipped `popoto_face_3x32.yaml` remains on `rung: local` until an operational SSP source is named, `sonar-971n`), schema `1.0.0` readers reject `waveform_type = 4` (`WaveformType::Hfm` in schema `1.1.0`, D-283), and `range_doppler: full` (default in gallery since D-279 and in `LiveChain` since D-283, with `range_doppler: off` opt-out) multiplies tracker radial-velocity scatter by `6 s` on the 2 s HFM (`popoto_12km` gallery outline `0.31 -> 2.32 m`) while removing closing bias (`flank_patrol` wreck **`14.13 -> 5.57 m`**, submarine **`0.94 -> 0.27 m`**, `popoto_env_gravel_30m` **`15.02 -> 8.42 m`**, `popoto_env_winter_sand_200m` **`4.44 -> 3.64 m`**, `popoto_far_mover` **`1.16 -> 0.49 m`**). All 6 Popoto builds (`42/42` trials including `stream`) pass `--self-test` directly against true range (`predicted_range_bias_m: None`, L4 job `6b0e04e354072e8b7173bdea`), all 60 deep-water 2 s HFM `multipath_depth` cases have `0` dishonest pings (`job 6b0d455854072e8b717244ad`), `short_range` is wired into `buildspec.py` (`D-281`, `sonar-ybfw`), opt-in `cfar.hull_span_m: 100.0` (`D-288`) gains `+3.43/+3.41 dB` on resolved 100 m hulls (`oblique` `+6.85 -> +9.48 dB`, `closing` `multipath -> mover` at 12 km), L4 GPU `sweep_bank` runs `1.7–2.3x` faster (`D-287`), and all 3 CUDA shards pass (`3771 passed, 47 skipped, 4 xfailed, none failed`).

**Then, new at D-263 and amended by D-283 and D-288: the 12 km baseline in the tree is a 2 s hyperbolic sweep at 197 dB (D-262, analytic `WaveformType::Hfm = 4` in schema `1.1.0` since D-283), and what
it cost** (item 13): nothing is seen inside 1.5 km (the opt-in short-range mode of D-265 sees inside it at 82 % or 93 % of
the long update rate); all 6 builds' self-checks pass directly against true range (D-268, D-280, D-283); single-ping detections carry no range rate, while `range_doppler: full` corrects ownship and fitted-track closing speed (`f_stop T / B = 6 m` per m/s). It holds every target
at the deep site at sea state 3 on one seed, the resolved hulls by +1.28 / +0.73 dB by default (`+9.48 dB` on `oblique` with opt-in `cfar.hull_span_m: 100.0`, D-288), and not at sea state 4;
sea state 5 needs a larger transmitter not yet identified. Nothing is on a side branch.

1. **Nothing has met hardware, water or recorded data.** Every result is simulated
   (`sonar-sul`, P1).
2. **The hardware facts are unconfirmed**: converter (102.4 kHz, 24 bit, simultaneous),
   board synchronisation to about 1 microsecond, the projector and its 197 dB, boards used
   at 4 to 6 kHz against a 10 to 100 kHz specification (STATUS questions 2 to 4). Per-board
   streams need the boards' capture starts true to about 0.8 ms and their clock rates known
   (`sonar-9a2`); a grating lobe is in view beyond ±42° at 6 kHz on five of six builds
   (`sonar-68e`); the synchronisation reference, input protection, power and mechanics are not
   designed (`sonar-mu3`).
3. **Reverberation cuts the small targets' reach to a few kilometres, on illustrative site values.**
   Since D-227 the sites state their boundary scattering and the depth plan and the coverage pictures
   include it: the +5 dB class over the 100 m shelf reaches 2.56 km in the plan (8.02 to 9.58 km
   before) and 1.24 to 1.37 km in the face deployment files' coverage (6.37 to 8.10 km before); the
   +25 dB classes stay noise-limited at 12 km. Every site value is ours (Lambert −27 dB on the shelf);
   real values per site are wanted (STATUS question 40). The free-field link budgets have no site and
   stay noise-only. With the term `flank_patrol`'s −3 dB small vehicle is predicted at 10.3 dB over the
   background against 6.9 dB measured (the noise-only budget gave 34.3 dB); worst margin error 3.4 dB,
   the rest the targets' motion and extent (D-227). The term still leaves out element patterns and a
   baffle, K-distributed reverberation in the threshold and Doppler (STATUS item 58). **The trade study
   (D-233) finds the +5 dB class short of 12 km at all 6 illustrative sites** with the shipped 3 x 32, and
   at three of them no variant in the grid (up to 3 x 96, 200 dB) reaches it; one sea state of wind or 3 dB of
   bottom scattering changes the answer (STATUS item 66, questions 51 to 55). Since D-235 the requirement is
   for `large_submerged` first and `ship` second, and since D-238 POP-3 reads **"partly met"**: free field
   yes with three rows, not at `deep_no_bottom_return_sea_state_5` or `summer_60m_mud_profile` (STATUS item
   69). These are the planner's figures for an unresolved, non-moving target; measured at the deep site the
   resolved hull is not held (item 13).
4. **One row is 1.1 dB short at 12 km** (detection probability 0.22 a ping), on a +25 dB
   target strength that is a placeholder (the free-field budget; with the sites' reverberation the trade
   study's model meets the +25 dB `ship` with one row of 32 at four of six sites, not at sea state 5 or over
   summer mud, D-233; the model's figures are for a point target, item 13).
5. **The water decides more than the margin**: the same ship is not detected at 4 km in
   summer over mud, nor tracked at its true place in deep water over silt. Over relief that
   slopes across the look the shipped propagation is N × 2-D, 3 to 4 dB too loud over a
   seamount's flanks; the opt-in `eigenray3d` tier has no reverberation over relief.
6. **Depth at long range is an indication only, and as deployed not even that beyond about 2 km**: at 12 km the
   ship reads 8 to 35 m for a true 4 m (D-160); two rows at 3 km in 100 m read the surface or the bed; three rows
   in 100 m at 1 to 2 km are honest since D-268/D-280 (`0.9 +- 39.3 m` on a 4 m ship at 1.7 km, item 15); with the deployed gradient prior the rows' sigma is
   2400 m at 12 km (D-266).
7. **Track association among many multipath arrivals in one gate** is fragile at 12 km
   (seed 60: 65 m off; issue `sonar-tlc`). The gallery shows one good seed. **The FLS chain
   tracks multipath ghosts as objects** off walls and a sloping bed (`sonar-izys`, D-201).
8. **False movers from a rough surface** (78 over ten seeds in one FLS scene) **and from a boat's wake**
   (`fls_170k_traffic`: a wake track a mover in 5 of 8 full-size seeds, 3 of 8 under the old reverberation law;
   D-259; a wake or hop rule would move a default, `sonar-ya9s`) and **small
   targets missed** (the kayak; `flank_patrol`'s small vehicle, which is below the scene's
   reverberation by design, D-198) are known limits with no fix. **SAS results are the
   free-field case**: every shipped SAS scene but `sas_auv_multipath` has no multipath, and with
   bed multipath the image's sharpness falls to about a third (`sonar-ya2c`).
9. **The Sensor Bridge path has only run against the board emulator** with a UDP patch. Its
   real-time margin is one socket buffer (about 20 ms of `flank_32`'s stream, 4 to 13 ms at a
   Popoto build's rate). At Popoto rates the first 12 to 20 ms of a stream are lost at start-up,
   so a board must stream 0.25 s before the first transmit that matters, and nothing enforces it
   (`sonar-a75`). A host with Sensor Bridge's own socket setup has never been tried
   (`sonar-02c`); per-board frames at Popoto rate (`1024 frames/s`, 4 boards) pass `4/4` pings (`0.089 ms` median delay, D-285, `sonar-pnyv` closed), while 8 and 12 boards hit Sensor Bridge `LinuxReceiverOp`'s `pages <= 4096` cap when `queue_frames` is `8192` / `12288`.
10. **Navigation**: the lever arm is zero until surveyed, the array's velocity is not
    corrected for it, and a source without timestamps yields speed 0 for every track.
11. **Remaining unregenerated files** (map below): `fjord_depth_plan.md` and `fjord_rehearsal.md` predate D-156 and D-272
    (the depth planner JSON/PNG, gallery, depth-range sweep, Doppler evaluations, `doppler_deep12_eval.json` with
    `ss3_baseline`, `hardware_builds.json` outside `blind_range_m`, `sst_validation.*` + `sst_pursuit.png` with
    `CONFORMANCE.md` A11, and `live_popoto_12km_*` are all current through D-283, `sonar-n8ho` and `sonar-tmvu` closed);
    `channel_validation_*` await the licensed UACR and Smart Ocean data; the benchmark files are of pings with ideal
    clocks (no board synchronisation; still right for what they measure).
12. **The simulator's boundary reverberation got Doppler wrong on a moving platform until D-251; the outputs
    made before the fix are regenerated (D-260).** The reverberation's Doppler was one shift at the record's centre
    frequency, not a shift per frequency (D-249); fixed, and the per-frequency law the default, since D-251
    (the owner: "FIx it"). What moved with it: on the regenerated gallery `fls_170k_traffic` has one
    mover not on a moving object and `popoto_env_gravel_30m` one confirmed track fewer (3 -> 2); D-259 found
    the first a rate over seeds not shown to be D-251's and the second a track on no object. The regeneration of
    the stale outputs (D-260) made two things worse: the closing hull untracked at the last alternating ping of
    `popoto_12km_large_submerged`, and `popoto_12km_doppler`'s default chain 4 false detections on 4
    target-free pings. The 22 false tone detections on 4 target-free pings at
    12 km (D-243) were mostly that artefact (D-246); counted again with the fixed simulator (D-252): 0 with
    the lobe notch and 17 without it at the default budget, on 4 pings only; far-sidelobe false detections
    remain on strong synthetic fields (`sonar-wntj`; not shown to be needed on that scene). By the owner's
    decision the tone path stays off by default (D-244, D-252); the grating-lobe
    and endfire notch is merged as its opt-in companion (D-246). With it off the default chain is blind on the train scenes
    (`flank_patrol_doppler_tone`: 0 of 6 pings for all three targets, D-241; `popoto_12km_doppler` 0 of 6,
    D-237). The sweep's bank with its default combiner (D-232) lowers every target's margin by 3.4 to 5.3
    dB; the CFAR combiner (D-237, opt-in) gives the movers back their mismatch, costs the still wreck 0.48
    dB and holds the configured false-alarm rate at the default budget within what the count resolves
    (D-241). Since D-287 (`sonar-j1f9` closed: `BankBpRowKernel`, host/device filter cache, stacked-row batching, resident detector handoff), on NVIDIA L4 (`6b0e96446c5d61fff192f809`) the bank costs `0.213 / 0.250 s` on `flank_patrol` (`1.9 / 2.2x` plain `0.113 s`, down from `0.393 / 0.418 s`) and `0.152 / 0.188 s` on `popoto_far_mover` (`2.6 / 3.2x` plain `0.059 s`, down from `0.349 / 0.374 s`); tracks take the measured rate since D-258, opt-in.
    Simulated surface reverberation has no Doppler spread at long range, so any surface-limited Doppler
    gain measured here is an upper bound (STATUS items 59, 64, 65, 68, 73 to 81, 87, 92, 93).
13. **The 12 km baseline is a 2 s hyperbolic sweep at 197 dB since D-262 (analytic `WaveformType::Hfm = 4` in schema `1.1.0` and `range_doppler: full` default since D-283).** Worse
    first: nothing is seen inside 1.5 km (c T / 2; 0.75 km with the former 1 s pulse); the three elevation scenes
    (targets at about 1 km) keep the 1 s linear sweep, so the stacked rows' elevation is shown with the short pulse
    only (depth against range measured since: item 15); all 6 Popoto builds (`42/42` trials) pass `--self-test` directly against true range (`predicted_range_bias_m: None`, D-280, D-283); single-ping detections carry no range rate while `range_doppler: full` removes ownship and fitted-track closing bias at `f_stop T / B = 6 s` velocity-scatter amplification; the projector (via secondary): no sheet states the longest pulse at that drive, the TR-1075A has
    0.1 dB to spare at 6 kHz, the T335 drops out; analytic `WaveformType::Hfm = 4` removes the 5x–17x CPU slowdown of `type: sampled`. Measured with the
    baseline's own configuration (D-262; L4, one seed, 6 pings; illustrative site, assumed class values): at the deep
    site at sea state 3 every target 6 of 6 (the resolved hulls +1.28 dB closing and +0.73 dB oblique by default: thin; **with D-288's opt-in `cfar.hull_span_m: 100.0` (`sonar-2bjq`), 5-highlight 100 m hulls gain `+3.43 / +3.41 dB`, and on `popoto_12km_deep` (`6b0ea55a6c5d61fff19305f5`) `oblique` rises `+6.85 -> +9.48 dB`, split detections collapse `[9..9] -> [5..5]`, and `closing` fixes from `multipath -> mover` at `-0.09 dB` point-target budget-split cost**); sea state 4 not held; sea state 5 needs a larger
    transmitter not yet identified (the alternate build a placeholder); the summer mud's shadow held by neither design.
14. **The visualization has not been listened to** (D-248, D-253): four scenes have no rays or sound and six no
    sound on a CPU; time stretch is the default for records under 0.5 s since D-253, but only the rail scenes'
    sound was remade with it (STATUS item 84). **The FLS has all seven deployment files (`fls_120k`, `170k`, `300k`, `330k`, `750k`, `l12_5d`, `p4_2v`) since D-257 and D-286** (opt-in `look:
    boresight`; both engines refuse `< 3`-cell windows on `pool_fls_*` under `DEFAULTS` and short CW without `doppler.tone`, `sonar-r8nr` closed): FLS tracker/classifier tuning still awaits owner approval (`sonar-w3fq`, STATUS item 94); `popoto_env_summer_mud_60m`
    gives no detection (STATUS item 88).
15. **The deployed stacked-row depth (`gradient_prior`): honest in shallow water since D-268/D-280, still uninformative beyond about 2 km without a pre-mission SSP** (`docs/tasks/DEPTH_RANGE.md`; `sonar-4e2h`, `sonar-1l0m`, `sonar-ehf2`, `sonar-hygi` closed). As deployed the gradient prior adds 48 m of sigma at 1.7 km and 2400 m at 12 km (`buildspec.py` `sound_speed.rung: "pre_mission"` defaults `anchor_local: true` in D-281, cutting 12 km `|dz|` `148.8 -> 16.4 m` and `sigma` `±2479 -> ±70 m`, while shipped `popoto_face_3x32.yaml` stays on `rung: local` awaiting Q71/Q72, `sonar-971n`), and `multipath_depth` has `0/60` deep-water dishonest cases on the 2 s HFM sweep (D-280).

## Waiting on the owner

| List | Where | Count | Blocks |
| --- | --- | --- | --- |
| Open questions for the project owner | [`docs/STATUS.md`](../STATUS.md), section of that name | 75 numbered; 1 to 12 are the Popoto array; 30 to 34 raised since D-182; 36 to 42 answered (D-229) with rock shear (38) and real site scattering (40) still wanted; 43 to 49 Doppler; 51 to 55 the 12 km requirement, operating area, 32/row, `--check` on "partly met" (`sonar-bh5c`); 57 far-sidelobe tone remedy (`sonar-wntj`); 61 projector 4-6 kHz response; 62 POP-3 wording; 64 FLS wake/hop rule (`sonar-ya9s`); 65 FLS tracker tuning (`sonar-w3fq`; `fls_300k`/`750k` files and `< 3`-cell parity done in D-286); 67 whether opt-in `cfar.hull_span_m` becomes default (`sonar-2bjq`; opt-in built in D-288); 68 larger sea-state-5 transmitter; 69 and 70 answered and done (`D-280`, `D-268`); 71 and 72 operational bathymetry/SSP source (`sonar-971n`, code done in D-276/D-280/D-281); 73 to 75 and Q13 `short_range` vendor hardware facts (`sonar-ybfw`, code done in D-265/D-269/D-271/D-281) | the hardware design and its defaults |
| Vehicle adapters | [`docs/tasks/VEHICLE_ADAPTERS.md`](../tasks/VEHICLE_ADAPTERS.md), section 3 | 17 | issue `sonar-o7m` (P1): board samples and navigation into the live chain |
| Real data | [`docs/tasks/REAL_DATA.md`](../tasks/REAL_DATA.md), section 3 | 11 | issue `sonar-sul` (P1): simulator calibration and the live chain on real data |
| Doppler | [`docs/tasks/DOPPLER.md`](../tasks/DOPPLER.md), section 5 | 7 (the same as `STATUS.md` questions 43 to 49); question 1 (43) answered 2026-11-26 (D-231) | issue `sonar-u1fu`: D2, D4, D3, D8, D5 and `sonar-j1f9` (`BankBpRowKernel` + filter cache + resident detector, D-287) are merged; far-sidelobe choice (`sonar-wntj`), D6 (budget Doppler credit), and any default wait on the owner |
| 3-D propagation | [`docs/tasks/PROPAGATION_3D.md`](../tasks/PROPAGATION_3D.md), section 6 | 9; question 1 answered (Bellhop3D as an opt-in provider, a separate process, 2026-11-26); 5 answered by `sonar-6c8`; 6 done; 8 settled as built; 9 narrowed by D-199 | open: relief across the look in the owner's waters (2), ranges and slopes (3), run time and disk (4), walls and banks in the FLS and SAS use (7), the 2-row fjord scenario's 12-arrival limit (9, `sonar-2e9e`) |

Open P1 and P2 issues and what each waits on:

| Issue | Priority | Waits on |
| --- | --- | --- |
| `sonar-o7m` vehicle adapters | P1 | the owner's answers (VEHICLE_ADAPTERS section 3) |
| `sonar-sul` real data | P1 | data from the owner (REAL_DATA section 3) |
| `sonar-bh5c` what the 12 km requirement is for | P1 | the owner (`STATUS.md` questions 51 to 56, 62 and 68: probabilities, operating area, slowest radial speed, `--check` on "partly met", POP-3 wording, larger sea-state-5 transmitter) |
| `sonar-u1fu` Doppler, `sonar-3983` the trade study | P1, in progress | work & owner (`sonar-j1f9` closed in D-287; trade study follow-ups `sonar-b1p0` P2) |
| `sonar-6k79` visualization of rays, bounces and the signal at each hydrophone | P1 | work: page clutter, short scenes' sound remade with stretch default, full-ping GPU chain runs, four scenes without rays |
| `sonar-ya9s` a wake or hop rule for the FLS classifier | P2 | the owner (`STATUS.md` question 64; moves a default) |
| `sonar-wntj` the tone path's far-sidelobe false detections | P2 | the owner (`STATUS.md` question 57; 0 false detections with notch on 12 km train scene, D-252) |
| `sonar-b1p0` the trade study's follow-ups | P2 | work only (plan depth by reach; more sites and pings) |
| `sonar-l59` M11 Holoscan, `sonar-3s7` M13 performance and Jetson, `sonar-k29` stacked rows | P1, in progress | hardware (a rig, a Jetson or DGX Spark) and the reference's SDK build |
| `sonar-9a2` board timing | P2 | the owner: how capture starts are stamped, the boards' rates, the channel map |
| `sonar-68e` grating lobe | P2 | the owner: limit the sector, change the pitch, or accept |
| `sonar-mu3` hardware design gaps | P2 | hardware design work and choices |
| `sonar-02c` Sensor Bridge on a real host, RoCE | P2 | a host with Sensor Bridge's socket setup; a RoCE build and a ConnectX card |
| `sonar-izys` FLS ghosts tracked | P2 | work; any chain default change goes to the owner |
| `sonar-cu1g` the cross-slope warning looks only on the bearing | P2 | work only |
| `sonar-ya2c` SAS with bed multipath | P2 | the owner: should SAS scenes carry bed multipath |

Standing rule: the owner approves each work package, and any change that moves a default
result, before it is merged (`docs/HANDOFF.md`, section 2).

## Document map

"Last commit" is `git log -1` of the file at `933972b` (2026-11-24); every file marked "swept
2026-11-26" in the last column was brought to D-201 and the 3-D work in one documentation sweep
that day (issue `sonar-tadd`). "Past D-160" says whether the file mentions any decision from
D-160 on. A file can be old and still right; the last column says what is known to be stale. The stale statements this map first listed in `STATUS.md`,
`RESULTS.md`, `DEPLOYMENT.md`, `SCENARIOS.md`, `REFERENCES.md`, `REFERENCE_DESIGN.md`,
`ARCHITECTURE.md`, `API_AUDIT.md`, the diagrams and the root `README.md` were corrected on
2026-11-24, after the map was made; the last column says so where it applies, and the "Last
commit" dates of those files are a day or less older than their present state.

| File | What it is | Last commit | Past D-160? | How current |
| --- | --- | --- | --- | --- |
| `handoff/README.md` | this page | 2026-12-01 | yes | current to D-289 / D-290 (`b965256`, `3771 passed, 47 skipped, 4 xfailed, none failed`): reading orders, current state, risks, and document map |
| `FUTURE_WORK.md` | takeover roadmap for incoming agents and engineers: executive summary, owner decisions blocking default flips, ready pure-software packages, physics extensions, hardware & real-data bring-up | 2026-12-01 | yes (D-289 / D-290) | current: exact commit hashes, HF job IDs, `bd` issue IDs, worst-first trade-offs, and file pointers |
| `handoff/HARDWARE.md` | the hardware side: what is unknown or at risk, the system block diagram, a register of every assumption with its status (confirmed, via secondary, ours, unconfirmed), the six Popoto builds with their numbers (`hardware_builds.json`, `tools/handoff_hardware.py`), the link budget and the 12 km design point, the interfaces the hardware must meet (ping record, UDP block, WAV sidecar, timing, navigation datagram), a bring-up plan, open hardware decisions | 2026-12-01 | written with this set | current to D-289 / D-290: `42/42` Popoto self-tests passing directly against true range (`D-283`), shallow-water depth honesty (`D-268`/`D-280`), `pre_mission` `anchor_local` (`D-276`/`D-281`), per-board Popoto 4-board Sensor Bridge (`0.089 ms`) and 8/12-board `pages <= 4096` cap (`D-285`, `sonar-sjvq`), opt-in `cfar.hull_span_m` (`D-288`), and `popoto_face_3x32_ss5` placeholder diagrams |
| `handoff/SOFTWARE.md` | the software side: what is fragile or wrong, the layers and data flow, the repository map, the two live-chain engines, the live chain stage by stage with every default, its key and its decision, SAS, FLS and the simulator, configuration, tools and programs, how to add things without breaking the rules | 2026-12-01 | written with this set | current to D-289 / D-290: schema `1.1.0` analytic `WaveformType::Hfm = 4` + `range_doppler: full` (`D-283`), `range_edge_correction: pulse` (`D-280`), `1.7–2.3x` faster L4 `sweep_bank` (`D-287`), opt-in `cfar.hull_span_m` (`D-288`), `< 3`-cell window parity + `fls_{300k,750k}` (`D-286`), Holoscan/HSB clock & `--listen` parity (`D-285`), and ten CUDA translation units (`D-284`) |
| `handoff/TESTS.md` | how to run the tests (CPU, GPU job and its shards, oracles), a map of what each test file protects, the tests that pin decisions, known false failures and how to recognise them, what is not tested or only on simulated input | 2026-12-01 | written with this set | current to D-290: 3-shard CUDA counts at `b965256` (`3771 passed, 47 skipped, 4 xfailed, 0 failed`), `187` Python test files (`2231` `def test_`), `230` GoogleTest definitions (`232` `ctest -E pytest` cases), and updated gaps |
| `handoff/SIMULATION.md` | the simulator: what it does not model, its pipeline and a table of its models with their sources and validation, all 102 scenarios by family, calibration to real data, determinism | 2026-12-01 | written with this set | current to D-290: analytic `WaveformType::Hfm = 4` (`D-283`), regenerated gallery/Bellhop outputs (`D-273`, `D-279`, `D-280`), `short_range.cross_ping` (`D-271`), `reflection_phase: exp_plus_iwt` (`D-272`), and all 102 scenario rows verified by `test_scene_views.py` and `test_software_diagrams.py` |
| `handoff/EXAMPLES.md` (with `handoff/examples/`: scripts, pictures, saved outputs) | twelve worked examples run on the CPU with their commands, run times, real outputs and pictures, led by what failed (`--emulate` on multi-board scenarios) | 2026-11-30 | written with this set | current (`gallery_quick_fls_120k_transit.*` regenerated in D-279; `live_popoto_12km_*` regenerated on L4 in D-283 job `6b0e04e354072e8b7173bdea`) |
| `handoff/OUTPUTS.md` | pictures, headline numbers, a report line, how to regenerate | 2026-12-01 | yes | current to D-290: D-279 L4 gallery (`628 s`, `6b0d19b56c5d61fff190b8fd`), **102 of 102** `scenarios/*.png` and `figures/scenes/{*.png,*_3d.png,*.html}`, 3-D beam layouts (`layouts/*`), D-280 `depth_range_sweep.json`, D-285 per-board HSB, D-287 `sweep_bank` timings, and D-288 `cfar.hull_span_m` |
| `HANDOFF.md` | rules, build and test, GPU jobs, open work, how to work here | 2026-12-01 | yes | current to D-290 (banner, rules, GPU job workflow, reading order, verification history through `3771 passed`, `103` open issues of `256`, and `D-284..D-290` summary) |
| `STATUS.md` | what works, how it was checked, what is wrong, owner questions | 2026-12-01 | yes (to D-290: lead, `3771 passed` suite, items 1 to 112, questions 1 to 75, "What is next") | current to D-290 (`b965256` + D-290 docs/views) |
| `DECISIONS.md` | every decision D-1 to D-290 with what got worse | 2026-12-01 | yes | current; the authority after code and configs. Append and amend only |
| `RESULTS.md` | every measured number and its source | 2026-12-01 | yes (to D-289) | current to D-289: executive benchmark summary table, D-287 GPU `sweep_bank` column, D-275..D-289 measured table, and updated "Not yet measured" |
| `HYDROPHONE_LAYOUTS.md` (with `layouts/*.png`, `layouts/beams_3d_viewer.html`) | array coordinates, board channel wiring, grating lobes, Vernier elevation, and 3-D beam patterns across all 25 base sonars (and 7 `_clocks` variants) | 2026-12-01 | yes (D-290) | current: drawn by `tools/hydrophone_layout_diagrams.py`, including `beams_3d_gallery.png`, `beams_3d_steered_and_vernier.png` and offline interactive WebGL `beams_3d_viewer.html` |
| `SCENARIO_ATLAS.md` | visual index of all 102 scenarios across geometry, 2-D eigenray/signal, 3-D perspective, and interactive WebGL views | 2026-12-01 | yes (D-290) | current: links `102 of 102` `scenarios/<name>.png` and `figures/scenes/<name>{.png,_3d.png,.html}` |
| `ASSUMPTIONS_AND_REFERENCES.md` | consolidated register of `confirmed`, `via secondary`, `ours` and `unconfirmed` values across configs, hardware and physics | 2026-12-01 | yes (D-290) | current: cross-linked to `REFERENCES.md`, `references/CONFORMANCE.md` and `PHYSICS_NOTES.md` |
| `SCENARIOS.md` | every scene with figures and per-scene results | 2026-12-01 | yes (to D-290) | current with the D-279 L4 gallery (`628 s`, `7e96c83`) and all 102 scenarios |
| `CONFIGURATION.md` | every config key | 2026-11-30 | yes (to D-288) | current: includes `WaveformType::Hfm` (`type: hfm`, D-283), `range_doppler: full \| off` (D-283), `cfar.hull_span_m` / `hull_highlights` (D-288), `short_range.cross_ping` (D-271), and `propagation.reflection_phase` (D-272) |
| `DEPLOYMENT.md` | running the live chain: what the vehicle provides, the report line, staged build, Sensor Bridge, the host check | 2026-11-26 | yes (to D-257) | swept 2026-11-26 and extended in D-257; checked by `tests/python/test_architecture.py` |
| `DESIGN.md` | generated design report: requirements against configs, link budgets | 2026-11-30 | no | held to the configs by `tests/python/test_design.py`; regenerated in D-284 (`6e1c97d`, carrying `reach_limited_by`, `sonar-8fzu` closed) |
| `REFERENCE_DESIGN.md` | from a spec sheet to a build: the build-spec fields and steps | 2026-11-30 | yes (D-284) | current: documents `operation.coverage.reverberation_rows_gain` (added in D-284, `sonar-8fzu` closed), `sound_speed.rung: pre_mission` (D-281), and `short_range` (D-281) |
| `ARCHITECTURE.md` | system architecture, simulation vs real chains, data flow, backends, propagation tiers | 2026-12-01 | yes (D-290) | current: checked by `tests/python/test_architecture.py`; accompanied by `architecture/{how_it_works,simulation_chain,real_chains,backends,dataflow,live_chain}.png` |
| `PHYSICS_NOTES.md` | derivations, Secs. 1 to 36 (31 sediment penetration, 32 link-budget reverberation, 33 bottom scattering, 34 `exp(+i omega t)` reflection and Bellhop phase conjugation of D-272, 35 analytic `WaveformType::Hfm = 4` of D-283, 36 `detect::topk_gamma_tail` of D-288) | 2026-12-01 | yes (D-290) | current through Sec. 36 |
| `PAPER_NOTES.md` | reading of the ASASIN paper | 2026-11-23 | yes (D-164) | current |
| `REFERENCES.md` | register of sources with status (confirmed, via secondary, ours, unconfirmed) | 2026-12-01 | yes | current (`docs/references/CONFORMANCE.md` brought through A11 in D-275 and D-290) |
| `RECORD_FORMAT.md` | the HDF5 record, schema 1.1.0 | 2026-11-30 | yes (D-283) | current: bumped `1.0.0 -> 1.1.0` in D-283 with owner approval to add `WaveformType::Hfm = 4` (`1.1.0` reads `1.0.0` and `1.1.0`) |
| `OPEN_SOURCE.md` | every open-source dependency and decision | 2026-11-26 | yes | current (vendored `third_party/three/` MIT in D-248; Bellhop3D GPL-3 separate process in D-202) |
| `HOLOSCAN_NOTES.md` | source-reading notes on Holoscan and Sensor Bridge | 2026-11-22 | no | reading notes; what was then built and measured is in `DECISIONS.md` D-151 to D-173, D-285 and `DEPLOYMENT.md` |
| `API_AUDIT.md`, `HARDCODED_AUDIT.md`, `ORG_ARL_SURVEY.md` | historical audits (`2c5bb8a`, `3113327`) and org-arl survey | 2026-11-21 | no | historical; do not read a finding as open without checking the code |
| `SIM_CALIBRATION.md` | calibrating the simulator to real data | 2026-11-16 | no | method only; never run on real data (issue `sonar-sul`; checked by `test_architecture.py`) |
| `JETSON.md` | build steps for Jetson and DGX Spark | 2026-11-26 | no | **untested**, as its first line says; names `hsb_host_check.py` (D-189) and L4 chain times |
| `tasks/VEHICLE_ADAPTERS.md`, `tasks/REAL_DATA.md`, `tasks/PROPAGATION_3D.md`, `tasks/SST_GAPS_JACKSON.md` | task briefs and open owner questions (`sonar-o7m`, `sonar-sul`, `sonar-rcq`, acoustic/boundary gaps) | 2026-11-26..30 | yes | current |
| `tasks/DOPPLER.md` (with `doppler_*.json`) | the Doppler workstream (`sonar-u1fu`): packages D1 to D9, 12 km large-submerged & deep-site studies (`doppler_deep12_eval.json` merged in D-275), 2 s HFM baseline, D-287 `sweep_bank`, D-288 `cfar.hull_span_m` | 2026-11-30 | yes | current |
| `tasks/DEPTH_RANGE.md` (with `depth_range_sweep.json`) | depth against range on the three-row face (`sonar-9035`, `sonar-4e2h`, `sonar-1l0m`, `sonar-ehf2`, `sonar-q5o4`) | 2026-11-30 | yes | current: D-280 L4 90-case 2 s HFM sweep (`job 6b0d455854072e8b717244ad`, `0/60` deep-water dishonest) and D-276/D-281 `pre_mission` anchored SSP |
| `benchmarks/README.md` | exact scripts, `GPUSONAR_JOB` modes and reproduction commands for every benchmark and evaluation group | 2026-12-01 | yes (D-289 / D-290) | current: covers all 8 benchmark/evaluation script families |
| `benchmarks/*.json`, `*.md` (35 files) | raw benchmark, ablation and ten-seed evaluation output | newest 2026-11-22 | n/a | measurements at the commits in their names; post-D-186 Sensor Bridge, Doppler `sweep_bank` (`D-287`) and HFM (`D-283`) timings are summarised with job IDs in `RESULTS.md` |
| `figures/` | the D-279 L4 gallery (57 files), fresh `sst_validation.{md,json}` + `sst_pursuit.png` (D-275), **102 of 102** `scenes/<name>{.png,_3d.png,.html}`, and 2 `scenes/chain/` pages | newest 2026-12-01 | n/a | current (`fjord_depth_plan.md` and `fjord_rehearsal.md` predate D-156, noted in `RESULTS.md`) |
| `scenarios/` | geometry + SSP/TL diagram `<name>.png` for **all 102 of 102** scenarios, plus `transmission_loss.json` | newest 2026-12-01 | n/a | current: 102 of 102 drawn by `tools/scenario_diagrams.py` |
| `layouts/` | `overview_all_sonars.png`, `popoto_and_flank_arrays.png`, `beams_3d_gallery.png`, `beams_3d_steered_and_vernier.png`, and `beams_3d_viewer.html` | newest 2026-12-01 | n/a | current: drawn by `tools/hydrophone_layout_diagrams.py` |
| `design/` | `derived.json`, study JSON, build diagrams (including `build_face_3x32_ss5_{hardware,timing}.png`), parts, `popoto_trade_study.*`, `short_range_mode.*`, `popoto_depth_planner.*` | newest 2026-12-01 | n/a | current through D-284 / D-290 |
| `architecture/` | `how_it_works.png`, `simulation_chain.png`, `real_chains.png`, `backends.png`, `dataflow.png`, `live_chain.png` | newest 2026-12-01 | n/a | current: drawn by `tools/architecture_diagrams.py`; checked by `tests/python/test_architecture.py` |
| `examples/reference_design/example_static_2x24.yaml` | the worked example of `REFERENCE_DESIGN.md` | 2026-11-24 | n/a | current (touched by D-180's YAML numbers) |
| `plan/GPU-FLS-Phased-Plan.pdf` | the owner's phased plan | 2026-11-16 | n/a | input document, unchanged |

Outside `docs/`: the repository `README.md` is current to D-289 / D-290 (3-shard CUDA verification at `b965256`, D-279 L4 gallery in `628 s`, 102/102 scenario atlas & 3-D beam viewers, L4 benchmark highlights, and full document table), and points here. The root `CLAUDE.md` and `AGENTS.md` are synchronized instruction files pointing to `docs/handoff/README.md`, `docs/HANDOFF.md`, `docs/FUTURE_WORK.md`, `docs/ARCHITECTURE.md`, `docs/HYDROPHONE_LAYOUTS.md`, `docs/SCENARIO_ATLAS.md`, and `docs/ASSUMPTIONS_AND_REFERENCES.md`.
