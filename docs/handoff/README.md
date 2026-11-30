# Handoff: start here

The entry point for whoever continues this work: a hardware engineer, a software engineer,
or a coding model with no conversation history. Written 2026-11-24 at commit `933972b`
(decisions to D-181), brought to decisions D-203 (the opt-in 3-D propagation tier is D-202)
(`88e9b56`), then to D-225 (`b88c458`), D-229 (`61cfb66`), D-234 (`4057d65`), D-240 (`8581533`), D-245 (`f40d4c3`), D-250 (`bda7c7d`), D-254 (`e06fac8`), D-261 (`08ddfab`), D-263 (`e16e214`), D-267 (`cd620b4`), D-274 (`a8d0544`), D-278 (`e8d8383`), and D-282 (`7fede84`, 2026-11-30: 3-shard CUDA suite `3692 passed, 45 skipped, 4 xfailed, none failed` at `8e906c2`; `sonar-ittr`, `sonar-82nx`, `sonar-ehf2` and `sonar-2fm5` completed). Everything said here was checked against the repository then;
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

1. [HARDWARE.md](HARDWARE.md): the arrays, boards, projector, navigation unit, what is
   assumed and what is unconfirmed.
2. [`docs/STATUS.md`](../STATUS.md), "Open questions for the project owner", questions 1
   to 12: what the design is waiting for.
3. [`docs/REFERENCE_DESIGN.md`](../REFERENCE_DESIGN.md): from a spec sheet to a simulated
   and then a real system; the six builds in `configs/builds/`.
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
7. [OUTPUTS.md](OUTPUTS.md), sections 1.8, 1.9 and 2.1: what the design does in simulation
   and where it fails.
8. [SIMULATION.md](SIMULATION.md): what the simulator behind those numbers models and what
   it leaves out, before trusting any of them for hardware.

**A software engineer**

1. [`docs/HANDOFF.md`](../HANDOFF.md): the rules in force, how to build and test here, GPU
   jobs, how the work has been done, the false failures.
2. [SOFTWARE.md](SOFTWARE.md): the architecture and where each thing lives.
3. [TESTS.md](TESTS.md): what is tested, how, and what is not. Then
   [EXAMPLES.md](EXAMPLES.md), twelve worked examples to run on the CPU, with what failed
   first, and [SIMULATION.md](SIMULATION.md) for the simulator's models, scenarios and limits.
4. [`docs/STATUS.md`](../STATUS.md), "Open and known wrong", then
   [`docs/DECISIONS.md`](../DECISIONS.md) from D-156 on (the live chain as it is now).
5. [OUTPUTS.md](OUTPUTS.md): what the system produces today and how to regenerate it.
6. [`docs/CONFIGURATION.md`](../CONFIGURATION.md) for keys;
   [`docs/DEPLOYMENT.md`](../DEPLOYMENT.md), "The report line", for the output contract;
   [`docs/RECORD_FORMAT.md`](../RECORD_FORMAT.md) for the input contract (frozen).
7. [`docs/RESULTS.md`](../RESULTS.md) for a number,
   [`docs/PHYSICS_NOTES.md`](../PHYSICS_NOTES.md) for a derivation,
   [`docs/REFERENCES.md`](../REFERENCES.md) for a source and how far it is confirmed.

**A coding model**

1. `CLAUDE.md` and `AGENTS.md` at the repository root (issue tracking with `bd`; the
   conservative git policy).
2. [`docs/HANDOFF.md`](../HANDOFF.md), all of it. Sections 2 (rules), 3 (build and test on
   this machine) and 11 (how to work here) are binding.
3. This page's state table and risks, then `.beads/issues.jsonl` (or `bd ready --json`)
   for the open work.
4. For the task at hand: the task file if there is one
   ([`docs/tasks/VEHICLE_ADAPTERS.md`](../tasks/VEHICLE_ADAPTERS.md),
   [`docs/tasks/REAL_DATA.md`](../tasks/REAL_DATA.md); both say to ask the owner their
   questions before any code; [`docs/tasks/PROPAGATION_3D.md`](../tasks/PROPAGATION_3D.md) for 3-D
   propagation, its packages done and its open questions; [`docs/tasks/DOPPLER.md`](../tasks/DOPPLER.md) for
   Doppler, its packages D2, D4, D3, D8 and D5 done, and "Deep site at 12 km", the measurement that fails the shipped baseline for the resolved hull), else the `DECISIONS.md` entries that touch the files you
   will change (`grep -n "<file or key>" docs/DECISIONS.md`).
5. [SOFTWARE.md](SOFTWARE.md) and [TESTS.md](TESTS.md) for where things are and which
   tests hold them; [SIMULATION.md](SIMULATION.md) for the simulator; [EXAMPLES.md](EXAMPLES.md)
   for commands that are known to run on the CPU and what their output looks like.
6. Before quoting any number: find it in [`docs/RESULTS.md`](../RESULTS.md) or a JSON under
   `docs/`, and check the decision that last moved it. Do not quote from memory, and do not
   trust the main checkout's built module without rebuilding it (`docs/HANDOFF.md`,
   section 3).

## Current state

| Item | State | Source |
| --- | --- | --- |
| Branch | `claude/gpu-sonar-suite-u289p5` (D-268 to D-282 merged as `a8d0544`, `e8d8383`, and `7fede84`, CUDA verified across 3 shards at `8e906c2`) | `git log`, `git branch` |
| Latest decision | D-282 (the merge `7fede84` of D-279 to D-281, CUDA verified at `8e906c2`). Worst first: **as deployed at 12 km (`gradient_prior`), depth still cannot tell a submerged target from a ship** (`0.05 / s`: 2400 m sigma; `buildspec.py` `sound_speed.rung: "pre_mission"` now defaults `anchor_local: true` in D-281, cutting 12 km median `\|dz\|` `148.8 -> 16.4 m` and `sigma` `±2479 -> ±70 m`, while shipped `popoto_face_3x32.yaml` stays on `rung: local` until an operational SSP source is named, `sonar-971n`), on the **D-279 regenerated L4 gallery (`job 6b0d19b56c5d61fff190b8fd`, `627.6 s`, `FLANK_MULTIPATH = True` and `RANGE_DOPPLER = "full"`)** `popoto_12km` moves `0.31 -> 2.32 m` off its ship outline (`centroid` `2.61 -> 3.48 m`) and FLS still mooring buoys shift up to `+0.16 m` while **improving `flank_patrol` wreck `14.13 -> 5.57 m` and submarine `0.94 -> 0.27 m` (`5 -> 3` tracks), `popoto_env_gravel_30m` `15.02 -> 8.42 m`, `popoto_env_winter_sand_200m` `4.44 -> 3.64 m`, and `popoto_far_mover` `1.16 -> 0.49 m`**, and on the **D-280 90-case 2 s HFM depth-range sweep (`job 6b0d455854072e8b717244ad`)** `100 m` water at `3 km, z = 30 m` clears `min_gain` on a bottom-bounce alias (`single_arrival 6 -> 0.6 +- 0.9 m`) while **eliminating all deep-water timing dishonesty (`0/60` cases, telling `30..300 m` `"submerged"` on `6/6` pings from `1.7` to `12 km` at `225 m`, `ghost_dishonest` `4 -> 2`, `mp_dishonest` `47 -> 30`)**; **`LiveChain` now defaults `cfar.range_edge_correction` to `pulse` on modulated leading-edge pings (`D-280`, `sonar-82nx` closed), so all 6 standard Popoto builds (`42/42` trials) pass `--self-test` out of the box** (`job 6b0d4ade54072e8b71724a3d` + host `popoto_testauv_1x32`); and **`short_range` is wired into `buildspec.py` (`D-281`, `sonar-2fm5` closed; vendor hardware inputs `sonar-ybfw`)**. Earlier: D-278 (`e8d8383`, merging D-275..D-277, `3684 passed` at `c7a4783`), D-274 (`a8d0544`, merging D-268..D-273, `3680 passed` at `1c9399c0`), D-267 (`cd620b4`, tenth batch, `3567 passed`), D-263 (`e16e214`, ninth batch, 2 s HFM baseline, `3507 passed`) | `docs/DECISIONS.md` |
| Scenario files | 102 in `configs/scenarios/` (counted at D-267, `c431dbd`, as D-267 states): 76 before D-201, its 4 multipath scenes, `flank_seamount_3d`, the nine 3-D scenes and twins of D-204, `asiaex_dahl_2004` (D-217), the four Doppler scenes of D-231 (`flank_patrol_doppler`, `flank_patrol_doppler_underway`, `popoto_far_mover_doppler`, `popoto_12km_doppler`), `flank_patrol_doppler_tone` (D-237), `popoto_12km_large_submerged` and `popoto_12km_large_submerged_tone` (D-243), `popoto_12km_deep` and `popoto_12km_deep_sea_state_5` (D-260), `popoto_short_range_mode` and `popoto_elevation_short_range` (D-265) | `docs/SCENARIOS.md`, "Every scenario file" |
| Last full GPU suite | **3692 passed, 45 skipped, 4 xfailed, none failed**, as three CUDA shards (`l4x1` `6b0d6c5354072e8b717297f6`, `a10g-large` `6b0d62de6c5d61fff1913c6e`, `a10g-large` `6b0d62df54072e8b71728391`; `228` C++ GoogleTests, `0` failed), on `8e906c2` (D-282; first `l4x1` Shard 1 run `6b0d62dd54072e8b71728388` hit cold-start UDP jitter on `1` `test_hsb.py` test and passed `1153/1153` on rerun). Before: 3684 passed, 45 skipped, 4 xfailed, none failed on `c7a4783` (`l4x1` jobs `6b0cf3c754072e8b7171b724`, `6b0cf3c76c5d61fff1907fa3`, `6b0cf3c854072e8b7171b728`; D-278); 3680 passed, 40 skipped, 4 xfailed, none failed on `1c9399c0` (with `GPUSONAR_NVUS=1`; D-273); 3567 passed, 126 skipped, 9 xfailed on `904c744` (D-267); 3507 passed, 124 skipped, 4 xfailed on `dfe9733` (D-263); 3494 passed on `3fb6bf4` (D-261); 3392 passed on `81364e0` (D-254) | D-282, D-278, D-273, D-267, D-263, D-261 |
| Last whole CPU suite in one run | the tree of D-157, `605a4e1` (2026-11-22; 157 of 157 ctest entries); not rerun in one go since. From D-158 to D-201 and the 3-D work each package ran its affected files only | `docs/STATUS.md`, "State of verification of this tree" |
| Gallery (`docs/figures/`, `gallery.json`) | **regenerated whole on an NVIDIA L4 under D-279 (`FLANK_MULTIPATH = True`, `RANGE_DOPPLER = "full"`, `LEADING_BEARING = "cluster"`, 2 s HFM baseline, and D-272 `exp(+i omega t)` reflection phase)** (job `6b0d19b56c5d61fff190b8fd`, `627.6 s`, committed in `7e96c83`; 57 files; D-279). **Worse against D-273's gallery (`bd3fa6f0`), first:** `popoto_12km` ship `0.31 -> 2.32 m` from its outline (`centroid` `2.61 -> 3.48 m`, `mover`), FLS still mooring buoys up to `+0.16 m`, `fls_170k_traffic` `boat_closing` centroid `4.51 -> 5.85 m` (`0.00 m` from outline); **better:** `flank_patrol` wreck **`14.13 -> 5.57 m`** (`static`), submarine **`0.94 -> 0.27 m`** (`mover`, tracks `5 -> 3`), `popoto_env_gravel_30m` ship **`15.02 -> 8.42 m`** (`1` track), `popoto_env_winter_sand_200m` **`4.44 -> 3.64 m`**, `popoto_far_mover` **`1.16 -> 0.49 m`**, FLS moving boats' centroids `0.59 -> 0.45 m`, `1.26 -> 0.84 m`, `0.84 -> 0.57 m`. **All other generated outputs are fresh:** `docs/tasks/depth_range_sweep.json` (D-280 `job 6b0d455854072e8b717244ad`), `docs/handoff/examples/live_popoto_12km_*` (D-280 `job 6b0d63d954072e8b71728695`), `docs/handoff/examples/gallery_quick_fls_120k_transit.*` (D-279), `docs/tasks/doppler_deep12_eval.json`, `docs/handoff/hardware_builds.json`, `docs/figures/sst_validation.*` and `sst_pursuit.png` (D-275 `10d0c5b`), and `docs/tasks/doppler_{bank_eval,d3_eval,large_submerged_eval,baseline}.json`, `docs/design/popoto_12km.json`, `docs/design/popoto_trade_study.*`, `docs/DESIGN.md` (D-273 `bd3fa6f0`). **Nothing committed is stale** | D-279, D-280, D-275, D-273 |
| Milestones | 1 to 10 of 13 done; 12 (propagation and reverberation) done as far as open literature allows (audited and closed 2026-11-25: `sonar-dzu`, `sonar-k7m`; `M-1` reflection phase fixed in D-272); 11 (Holoscan) and 13 (performance model, Jetson) open | `docs/STATUS.md`, "Where things stand"; `bd` |
| Open `bd` issues | 107 not closed of 249 in the export at D-282 (`sonar-ittr`, `sonar-82nx`, `sonar-ehf2` and `sonar-2fm5` closed on merge `7fede84`, with P4 operational/hardware input follow-ups `sonar-971n` and `sonar-ybfw` opened): **P1 9** (5 in progress, 4 open), **P2 15** (15 open), **P3 52**, **P4 31** (1 in progress, 30 open). Before: 109 of 247 at `6d88fb7` (D-278); 110 of 244 at `13cf4bc` (D-274); 110 of 240 at `c431dbd` (D-267); 108 of 235 at `050b568` (D-263) | `.beads/issues.jsonl`, 2026-11-30 |
| Run on hardware or real data | nothing | `docs/STATUS.md`, first paragraph |

The open issues by theme, with ids, are in [`docs/HANDOFF.md`](../HANDOFF.md), section 8.

## Top risks and unknowns

**Worst first (`claude/gpu-sonar-suite-u289p5`, D-268 to D-282, CUDA verified at `8e906c2`): as deployed (`gradient_prior`), depth still cannot
tell a submerged target from a ship at 12 km** (the sound-speed gradient prior, 2400 m of sigma there; `buildspec.py` `sound_speed.rung: "pre_mission"` now defaults `anchor_local: true` in D-281, cutting 12 km median `|dz|` `148.8 -> 16.4 m` and `sigma` `±2479 -> ±70 m`, while shipped `popoto_face_3x32.yaml` remains on `rung: local` until an operational SSP source is named, `sonar-971n`), and on the D-279 regenerated L4 gallery (`FLANK_MULTIPATH = True`, `RANGE_DOPPLER = "full"`, `job 6b0d19b56c5d61fff190b8fd`) `popoto_12km` outline moves `0.31 -> 2.32 m` while `flank_patrol` wreck improves **`14.13 -> 5.57 m`**, submarine **`0.94 -> 0.27 m`** (`5 -> 3` tracks), `popoto_env_gravel_30m` **`15.02 -> 8.42 m`**, `popoto_env_winter_sand_200m` **`4.44 -> 3.64 m`**, and `popoto_far_mover` **`1.16 -> 0.49 m`**. All 6 Popoto builds (`42/42` trials) pass `--self-test` out of the box under D-280's `cfar.range_edge_correction: pulse` default, all 60 deep-water 2 s HFM `multipath_depth` cases have `0` dishonest pings (`job 6b0d455854072e8b717244ad`), `short_range` is wired into `buildspec.py` (`D-281`, `sonar-ybfw`), and all 3 CUDA shards pass (`3692 passed, 45 skipped, 4 xfailed, none failed`).

**Then, new at D-263: the 12 km baseline in the tree is a 2 s hyperbolic sweep at 197 dB (D-262), and what
it cost** (item 13): nothing is seen inside 1.5 km (the opt-in short-range mode of D-265 sees inside it at 82 % or 93 % of
the long update rate); both face self-checks that failed at D-267 now pass again out of the box (D-268, D-280); a mover's range reads 6 m per m/s off, with no range rate. It holds every target
at the deep site at sea state 3 on one seed, the resolved hulls by +1.28 / +0.73 dB (thin), and not at sea state 4;
sea state 5 needs a larger transmitter not yet identified. The fixes the owner asked for ("do all 3" and "lets do all of that") are merged
(D-264 to D-282); nothing is on a side branch.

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
   in 100 m at 1 to 2 km give dishonest depths (item 15); with the deployed gradient prior the rows' sigma is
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
   (`sonar-02c`); per-board frames have run only at `flank_32`'s rate (`sonar-pnyv`).
10. **Navigation**: the lever arm is zero until surveyed, the array's velocity is not
    corrected for it, and a source without timestamps yields speed 0 for every track.
11. **Remaining unregenerated files** (map below): `fjord_depth_plan.md` and `fjord_rehearsal.md` predate D-156 and D-272
    (the depth planner JSON/PNG, gallery, depth-range sweep, Doppler evaluations, `doppler_deep12_eval.json` with
    `ss3_baseline`, `hardware_builds.json` outside `blind_range_m`, `sst_validation.*` + `sst_pursuit.png` with
    `CONFORMANCE.md` A11, and `live_popoto_12km_*` are all current at D-275, `sonar-n8ho` and `sonar-tmvu` closed);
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
    (D-241). On the device the bank still costs 3.4 to 6.0 times the chain a ping (D-242, D-245;
    `sonar-j1f9`); tracks take the measured rate since D-258, opt-in (the small vehicle a mover from ping 3 on
    the device; the 12 km oblique target's class flickers on alternating pings). D-242's first device code broke the
    default chain on cuda through a kernel instantiated in two `.cu` files; fixed and guarded by a test.
    Simulated surface reverberation has no Doppler spread at long range, so any surface-limited Doppler
    gain measured here is an upper bound (STATUS items 59, 64, 65, 68, 73 to 81, 87, 92, 93).
13. **The 12 km baseline is a 2 s hyperbolic sweep at 197 dB since D-262, with thin margins and new costs.** Worse
    first: nothing is seen inside 1.5 km (c T / 2; 0.75 km with the former 1 s pulse); the three elevation scenes
    (targets at about 1 km) keep the 1 s linear sweep, so the stacked rows' elevation is shown with the short pulse
    only (depth against range measured since: item 15); the face builds' trials moved their near target to 1700 m
    (`popoto_face_3x32 --self-test` now passes `7/7` on L4 after D-268, `job 6b0cf93a6c5d61fff19087ee`, while the one- and
    two-row 3 m range check still fails by default at `-3.06 / -3.31 m` by D-264 and passes within `0.06 m` with the opt-in
    range correction), one check's criterion changed; a mover's range reads 6 m per m/s of range rate off and the plain filter cannot correct it, no
    range rate; the projector (via secondary): no sheet states the longest pulse at that drive, the TR-1075A has
    0.1 dB to spare at 6 kHz, the T335 drops out; the simulator 5 to 17 times slower on a CPU. Measured with the
    baseline's own configuration (D-262; L4, one seed, 6 pings; illustrative site, assumed class values): at the deep
    site at sea state 3 every target 6 of 6 (the resolved hulls +1.28 dB closing and +0.73 dB oblique: thin; the
    oblique hull detected but not tracked in D-260's run); sea state 4 not held; sea state 5 needs a larger
    transmitter not yet identified (the alternate build a placeholder); the summer mud's shadow held by neither design.
    On the 12 km shelf 9.84 / 10.0 / 12.61 dB, all tracked as movers. The planner's figures (free field +1.9 / +4.4 /
    +5.9 dB for one / two / three rows) are the model's, **for an unresolved, non-moving target**: the class's hull,
    whose highlights resolve in range against a detector testing 0.375 m and 2 m cells, came 3.8 to 6.0 dB under the
    point (D-260). The 1 s linear sweep it replaced held neither the closing nor the oblique hull nor the ship at
    the deep site (0 of 6). The owner's "do all 3" is merged (D-264 to D-267; item 15). The resolved hull in the detector is open (`sonar-2bjq`), as is the proposed POP-3 sentence (STATUS
    items 91, 96 to 100, questions 62, 66 to 69).
14. **The visualization has not been listened to** (D-248, D-253): four scenes have no rays or sound and six no
    sound on a CPU; time stretch is the default for records under 0.5 s since D-253, but only the rail scenes'
    sound was remade with it (STATUS item 84). **The FLS has its deployment files since D-257** (opt-in `look:
    boresight`; the chain's default stays `look: starboard`, which puts an FLS's echoes astern and mirrored
    without a file): no 300k or 750k files, the engines still disagree on the pool scenes with the defaults,
    the FLS tracker untuned, one test narrowed (`sonar-w3fq`, STATUS item 94); `popoto_env_summer_mud_60m`
    gives no detection (STATUS item 88).
15. **The deployed stacked-row depth: dishonest in shallow water, uninformative beyond about 2 km** (D-266; STATUS
    items 101, 102; `docs/tasks/DEPTH_RANGE.md`; ours, simulation through both engines). F1, in every stacked-row
    deployment file: in 100 m of water from own depth 30 m dishonest on 22 of the 28 depths at 1 to 2 km (70.4 +-
    3.5 m for 60 m at 1 km; a ship 4 m deep at 1.7 km 95.7 +- 27.4 m, called submerged on 4 of 4 pings, and at 8 km
    on 2 of 4); in deep water from 30 m a 30 m target at 1.7 km 3.4 +- 10.2 m, called surface on 4 of 4. The direct
    echo leads its surface and bottom pairs by 2.8 and 4.4 range cells at 1.7 km; the multipath term adds nothing
    when no echo explains the reading. Not fixed (`sonar-4e2h`; STATUS question 70). As deployed the gradient prior
    adds 48 m of sigma at 1.7 km and 2400 m at 12 km. With the water known, from own depth 225 m the rows tell 30 m
    from the surface to 2 km, 300 m to 12 km. The opt-in timing stage (no shipped build) would tell 30 to 300 m at
    12 km from 225 m with 0.2 to 1.2 m of sigma, and has its own dishonest cases (F2 to F4, `sonar-1l0m`; question
    71). A source for the sound speed through the column that needs no dive: question 72. For the hardware: three
    rows are recommended for one elevation angle instead of a list and 1.5 dB of detection (`docs/DESIGN.md`); a case
    for them from depth at 12 km is not shown. Also new at D-267, opt-in: the range correction (D-264; the default
    is question 69, `sonar-82nx`), the short-range mode (D-265; its hardware questions 73 to 75, `sonar-qsna`). Found,
    not fixed: the engines disagree on `popoto_face_2row_shallow` without `elevation` (`sonar-hygi`, P1).

## Waiting on the owner

| List | Where | Count | Blocks |
| --- | --- | --- | --- |
| Open questions for the project owner | [`docs/STATUS.md`](../STATUS.md), section of that name | 75 numbered; 1 to 12 are the Popoto array (rows, band, converter, projector, static frame, navigation unit, target classes, waters, dive, recording, receive windows, coverage site); 30 to 34 were raised since D-182 (board timing, the grating lobe, the fjord beds, SAS with bed multipath, 3-D propagation); 36 to 42 were raised by the first 2026-11-26 merge and answered (D-229), with a measured rock shear speed (38) and real scattering values per site (40) still wanted; 43 to 49 are Doppler (from `docs/tasks/DOPPLER.md` section 5; 43, the transmitter, answered by the owner on 2026-11-26: free to choose along with the Popoto, D-231); 50, the default roughness model against the published bistatic join, is answered (D-229: small-slope stays); 51 to 54 come from the trade study (what the 12 km requirement is for, the operating area's wind and bottom backscatter, whether 32 a row is fixed, the "sea state 5" label; `sonar-bh5c`; 51 answered in part, D-235: `large_submerged` first and `ship` second; 54 answered, the labels corrected); 55, whether `tools/design_report.py --check` should fail on "partly met" (D-238); 56, the owner's decisions of 2026-11-27 (D-244: the baseline is the plain sweep, the requirement worded with its conditions, the transmitter by energy with a table of transmit options by sea state, the tone path off by default with the notch); 57, whether to build the far-sidelobe remedy for the tone path (`sonar-wntj`); 58, vendoring three.js from the npm registry (answered, D-248: yes); 59, time stretch as the default sound of short records (answered, D-248: agreed; done, D-253); 60, the simulator's reverberation Doppler (answered, D-249: "FIx it"; done, D-251); 61, the projector's response across 4-6 kHz for a hyperbolic sweep; 62, the POP-3 wording the transmit study supports (D-247; not yet in `tools/design_report.py`); 63, a deployment block for the FLS (answered, D-255: "yes"; done, D-257); answered by D-255 and D-256: the worst sea state (the baseline sea state 3, an alternate sea state 5), the baseline's waveform (a 2 s hyperbolic sweep at 197 dB, not merged) and sea state 5 as needing a larger transmitter not yet identified; 64 to 68 raised by the eighth merge: a wake or hop rule for the FLS classifier (64, `sonar-ya9s`; moves a default), FLS tracker tuning and the 300k and 750k cell (65, `sonar-w3fq`), a short-range mode for the long-range sonar and the projector's longest pulse at full drive (66, `sonar-9ed5`), the resolved hull in the detector (67, `sonar-2bjq`), a larger transmitter for sea state 5 (68); 69 whether the leading-edge range correction becomes the default (`sonar-82nx`; built opt-in, D-264); raised by the tenth merge: fix the shallow-water depth dishonesty (70, `sonar-4e2h`; moves a default; recommended), fix and deploy the multipath timing stage (71, `sonar-1l0m`), a source for the sound speed through the column that needs no dive (72), the short-range mode's hardware: 2 s and 0.25 s pulses in turn, the receiver's recovery time, 82 % of the long update rate (73 to 75, `sonar-qsna`); 66's short-range mode answered and done (built, opt-in, D-265); still open with 51, 52 and 55: the detection and false-alarm probabilities, the operating area, the slowest radial speed, whether `--check` fails on "partly met"; 57 (the far-sidelobe remedy, not shown to be needed on the 12 km scene, D-252); 61 (the projector's response across 4-6 kHz, needed now for the decided hyperbolic sweep); 17, 19, 22, 28, 29, 35 to 43, 50, 54, 56, 58 to 60 and 63 are marked applied or answered | the hardware design and its defaults |
| Vehicle adapters | [`docs/tasks/VEHICLE_ADAPTERS.md`](../tasks/VEHICLE_ADAPTERS.md), section 3 | 17 | issue `sonar-o7m` (P1): board samples and navigation into the live chain |
| Real data | [`docs/tasks/REAL_DATA.md`](../tasks/REAL_DATA.md), section 3 | 11 | issue `sonar-sul` (P1): simulator calibration and the live chain on real data |
| Doppler | [`docs/tasks/DOPPLER.md`](../tasks/DOPPLER.md), section 5 | 7 (the same as `STATUS.md` questions 43 to 49); question 1 (43) answered 2026-11-26 (D-231) | issue `sonar-u1fu`: D2, D4, D3, D8 and D5 are merged (D-231, D-232, D-237, D-242, D-258: the tracker takes the rate, opt-in; `sonar-evd4` closed) and the GPU runs made (D-241, D-243, D-258); the notch is merged (`sonar-bc5r` closed, D-246, D-250); the far-sidelobe choice (`sonar-wntj`) is open, and the tone path's false-alarm count on the 12 km train scene is measured with the simulator fixed (D-251, D-252: 0 with the notch, 17 without, on 4 target-free pings); D6 (the budget's Doppler credit) and any default wait on the owner (the tone path stays off, D-244) |
| 3-D propagation | [`docs/tasks/PROPAGATION_3D.md`](../tasks/PROPAGATION_3D.md), section 6 | 9; question 1 answered (Bellhop3D as an opt-in provider, a separate process, 2026-11-26); 5 answered by `sonar-6c8`; 6 done; 8 settled as built; 9 narrowed by D-199 | open: relief across the look in the owner's waters (2), ranges and slopes (3), run time and disk (4), walls and banks in the FLS and SAS use (7), the 2-row fjord scenario's 12-arrival limit (9, `sonar-2e9e`) |

Open P1 and P2 issues and what each waits on:

| Issue | Priority | Waits on |
| --- | --- | --- |
| `sonar-o7m` vehicle adapters | P1 | the owner's answers (VEHICLE_ADAPTERS section 3) |
| `sonar-sul` real data | P1 | data from the owner (REAL_DATA section 3) |
| `sonar-4e2h` the stacked-row depth dishonest in shallow water (D-266 F1): widen or withhold when no echo explains the reading | P1 | the owner (moves a default in every stacked-row deployment file; the orchestrator recommends it; `STATUS.md` question 70, item 101) |
| `sonar-hygi` the engines disagree on `popoto_face_2row_shallow` without `elevation` (C++ 2 detections, Python 1) | P1 | work only (found by D-264, also on its base; `STATUS.md` item 105) |
| `sonar-1l0m` the multipath timing stage's floor, pairing and fringe slips, the surface echo as its own detection (D-266 F2 to F4); commit the GPU depth grid's tables (job 6b0aaa826c5d61fff18c3ee2) | P2 | work, then the owner on deploying it (`STATUS.md` question 71, item 102) |
| `sonar-82nx` the leading-edge range correction: a device run on all scenes with several seeds, then the default | P2 | work, then the owner (`STATUS.md` question 69, item 103) |
| `sonar-qsna` the short-range mode's follow-ups: the inter-ping leakage on a reverberating site, window-aware miss counting, a build-spec key | P2 | work, and the owner for the hardware facts (`STATUS.md` questions 73 to 75, item 104) |
| `sonar-n8ho` the baseline's own deep-site and shelf cases into `doppler_deep12_eval.json`; the 12 km examples regenerated | P2 | work (the tool needs the built module; `STATUS.md` item 99) |
| `sonar-bh5c` what the 12 km requirement is for | P1 | the owner (`STATUS.md` questions 51 to 56 and 68; 51 answered in part, 54 answered, 56 answered by D-244: worded with its conditions; the worst sea state answered by D-255; still open: the probabilities, the operating area, the slowest radial speed, `--check` on "partly met", the POP-3 wording of question 62, a larger transmitter for sea state 5) |
| `sonar-u1fu` Doppler, `sonar-3983` the trade study | P1, in progress | work: D3 and D8 are merged and the GPU runs made (`sonar-iu67`, `sonar-ca0o`, `sonar-qbrg` closed, D-245); the trade study's follow-ups are `sonar-b1p0` (P2) |
| `sonar-6k79` visualization of rays, bounces and the signal at each hydrophone | P1 | work: the 2-D pages, the 3-D viewer, sound and the chain view with its taps merged (D-248, D-250, D-253, D-254; the viewer takes an FLS's look from its deployment file since D-257); left: page clutter, the short scenes' sound remade with the stretch default, full-ping chain runs on the GPU, the four scenes without rays |
| `sonar-2bjq` the resolved hull in the detector (a test summed over highlights or pings); the oblique hull detected and not tracked; several seeds; the closing hull untracked at the last alternating ping | P2 | work, then the owner (`STATUS.md` question 67; any remedy moves a default) |
| `sonar-ya9s` a wake or hop rule for the FLS classifier | P2 | the owner (`STATUS.md` question 64; moves a default; measured first on the six FLS transit scenes) |
| `sonar-w3fq` the Python chain refusing sub-three-cell windows as C++ does; FLS 300k and 750k files; FLS tracker tuning | P2 | work, and the owner for the tuning (question 65) |
| `sonar-wntj` the tone path's far-sidelobe false detections | P2 | the owner (`STATUS.md` question 57); with the simulator fixed the 12 km tone scene gives 0 false detections with the notch on 4 target-free pings, so the remedy is not shown to be needed there (D-252) |
| `sonar-j1f9` batch the backprojection across hypotheses on the device | P2 | work only |
| `sonar-r8nr` the Python chain's nonsense on a short CW record | P2 | work only |
| `sonar-tmvu` stale generated outputs | P2 | a GPU regeneration job |
| `sonar-b1p0` the trade study's follow-ups | P2 | work only (more sites and pings) |
| `sonar-l59` M11 Holoscan, `sonar-3s7` M13 performance and Jetson, `sonar-k29` stacked rows | P1, in progress | hardware (a rig, a Jetson or DGX Spark) and the reference's SDK build |
| `sonar-9a2` board timing | P2 | the owner: how capture starts are stamped, the boards' rates, the channel map |
| `sonar-68e` grating lobe | P2 | the owner: limit the sector, change the pitch, or accept |
| `sonar-mu3` hardware design gaps | P2 | hardware design work and choices |
| `sonar-02c` Sensor Bridge on a real host, RoCE | P2 | a host with Sensor Bridge's socket setup; a RoCE build and a ConnectX card |
| `sonar-pnyv` clock-rate keys ignored for a whole-array stream | P2 | work only |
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
| `handoff/README.md` | this page | 2026-11-29 | yes | current to D-273 (`claude/post-d267-audit-fixes`, `1c9399c0`): 3-shard L4 verification, regenerated gallery / depth-range / Doppler / design outputs, worst-first gallery & depth-range movements, `M-1` reflection phase (`D-272`), cross-ping reverberation (`D-271`), `short_range` (`D-269`), depth/multipath timing (`D-268`), parity & hardening (`D-270`, `D-273`) |
| `handoff/HARDWARE.md` | the hardware side: what is unknown or at risk, the system block diagram, a register of every assumption with its status (confirmed, via secondary, ours, unconfirmed), the six Popoto builds with their numbers (`hardware_builds.json`, `tools/handoff_hardware.py`), the link budget and the 12 km design point, the interfaces the hardware must meet (ping record, UDP block, WAV sidecar, timing, navigation datagram), a bring-up plan, open hardware decisions | 2026-11-24 | written with this set | swept 2026-11-26 to D-201 (Sensor Bridge start-up loss, per-board streams, chain times with board synchronisation, the budget's missing reverberation term, issue ids); since D-227 its budget section says the free-field budget is noise-only and the plan and coverage at the builds' site include the boundaries' reverberation. Nothing in it is built or measured on hardware, as its first paragraph says; since D-261 the sea-state-5 alternate's rows, marked a placeholder that measured does not meet sea state 5, and section 5 says the 12 km figures are the model's for a point target (D-260); brought to D-263 on 2026-11-28 by hand outside the generated face tables (sections 1, 3 B2, D2, D4, E1, E2, 4's self-tests and the builds' risks, 5: the 2 s baseline, what it cost, what it holds) |
| `handoff/SOFTWARE.md` | the software side: what is fragile or wrong, the layers and data flow, the repository map, the two live-chain engines, the live chain stage by stage with every default, its key and its decision, SAS, FLS and the simulator, configuration, tools and programs, how to add things without breaking the rules | 2026-11-29 | written with this set | swept 2026-11-26 to D-201, D-225, D-229, D-234, D-240, D-245, D-250, D-254, D-261, D-263, and brought to D-272 on `claude/post-d267-audit-fixes` (`elevation` / `multipath_depth` D-268, `short_range` observable window / overlap gating / A2 guards / cross-ping D-269 & D-271, 2-row parity / multi-row notch / C++/CUDA hardening D-270, `propagation.reflection_phase` D-272) |
| `handoff/TESTS.md` | how to run the tests (CPU, GPU job and its shards, oracles), a map of what each test file protects, the tests that pin decisions D-155 to D-273, known false failures and how to recognise them, what is not tested or only on simulated input | 2026-11-29 | written with this set | swept 2026-11-26 to D-267 and brought to D-273 on 2026-11-29: L4 3-shard counts at `1c9399c0` (plus `169a7e5f`'s 8 failures and `bd3fa6f0`'s 4 cases and their fixes), `180` Python test files (`2163` `def test_`), `222` GoogleTest definitions (`224` `ctest -E pytest` cases), `86` `test_tools_help.py` checks unskipped via gitless `_tree_state()`, `test_depth_range_sweep.py` all `16` passing (`0` xfails), D-268 to D-273 in section 3 |
| `handoff/SIMULATION.md` | the simulator: what it does not model, its pipeline and a table of its models with their sources and validation, all 102 scenarios by family, calibration to real data, determinism | 2026-11-29 | written with this set | swept 2026-11-26 to D-263 and brought to D-272 on 2026-11-29 (`short_range.cross_ping` / `pings.cross_ping` D-271, `propagation.reflection_phase: exp_plus_iwt` D-272) |
| `handoff/EXAMPLES.md` (with `handoff/examples/`: scripts, pictures, saved outputs) | twelve worked examples run on the CPU with their commands, run times, real outputs and pictures, led by what failed (`--emulate` on multi-board scenarios) | written with this set | written with this set | the same |
| `handoff/OUTPUTS.md` | pictures, headline numbers, a report line, how to regenerate | 2026-11-29 | yes | brought to D-273 (`bd3fa6f0`, `1c9399c0`): the regenerated gallery (job `6b0c0bef54072e8b71703d2d`, `625 s`), L4 2 s HFM `depth_range_sweep.json` (job `6b0c0bef54072e8b71703d2f`, 90 cases), regenerated Doppler & `popoto_12km.json` (job `6b0c0bef6c5d61fff18f23ba`), L4 `popoto_trade_study.{json,md}` (job `6b0c63cf6c5d61fff18f9556`), and regenerated `popoto_depth_planner.{json,png}`, `derived.json`, `DESIGN.md` |
| `HANDOFF.md` | rules, build and test, GPU jobs, open work, how to work here | 2026-11-29 | yes | brought to D-273 on 2026-11-29 (header, sections 4 to 7 and 10: L4 3-shard verification, regenerated gallery/depthrange/Doppler/design outputs, D-268 to D-273 table row) |
| `STATUS.md` | what works, how it was checked, what is wrong, owner questions | 2026-11-29 | yes (to D-273: the lead, the last suite, items 96 to 108, questions 55 to 75) | brought to D-273 on 2026-11-29 (`1c9399c0`: lead, state of verification, stale-files list narrowed, milestones 12/14/15, items 101 to 108) |
| `DECISIONS.md` | every decision D-1 to D-273 with what got worse | 2026-11-29 | yes | current; the authority after code and configs. Append and amend only; D-36 carries an explicit D-272 amendment note |
| `RESULTS.md` | every measured number and its source | 2026-11-29 | yes (to D-273) | brought to D-273 on 2026-11-29: "Gallery regenerated with the exp(+i omega t) reflection phase (D-272, D-273)", track classification table re-read from `gallery.json`, "Measured in D-268 to D-273", "Not yet measured" |
| `SCENARIOS.md` | every scene with figures and per-scene results | 2026-11-29 | yes (to D-273) | current with the gallery of D-273 (job `6b0c0bef54072e8b71703d2d`, `625 s`, committed in `bd3fa6f0`; worse first: `gravel_30m` `8.37 -> 15.02 m`, `flank_patrol` wreck `3.41 -> 14.13 m`; better: `winter_sand_200m` `9.29 -> 4.44 m` `+13.4 dB`, `popoto_12km` `1.14 -> 0.31 m`, `buried_objects` `20.32 -> 20.35 dB`), plus D-271 `cross_ping` and D-272 `reflection_phase` |
| `CONFIGURATION.md` | every config key | 2026-11-29 | yes (to D-272) | current: includes `short_range.cross_ping` / `pings.cross_ping` (D-271) and `propagation.reflection_phase: exp_plus_iwt \| legacy_d36` (D-272) alongside all keys through D-267 |
| `DEPLOYMENT.md` | running the live chain: what the vehicle provides, the report line, staged build, Sensor Bridge, the host check | 2026-11-24 | yes (to D-200) | swept 2026-11-26: chain times with board synchronisation beside the ideal-clock benchmark figures; the Popoto-rate section's superseded statements marked; "What `snr_db` is" says the budget has no reverberation term; since D-227 it says the table is noise-only and the coverage picture has the site's reverberation; since D-257 "A forward-looking sonar" (the FLS files, `look: boresight`, what is not done) |
| `DESIGN.md` | generated design report: requirements against configs, link budgets | 2026-11-29 | no | held to the configs by `tests/python/test_design.py`; regenerated in D-273 (`bd3fa6f0`) from the L4 `popoto_12km.json` (job `6b0c0bef6c5d61fff18f23ba`) and regenerated `popoto_depth_planner.json` under D-272 |
| `REFERENCE_DESIGN.md` | from a spec sheet to a build: the build-spec fields and steps | 2026-11-18 | no | the method holds; since 2026-11-24 it points to the lever-arm keys of D-167 (not a spec field: generated deploy files do not carry them, issue `sonar-vjq`). **Missing:** the optional build-spec field `operation.coverage.reverberation_rows_gain` (D-236) |
| `ARCHITECTURE.md` | data flow, backends, where each stage runs, the propagation tiers | 2026-11-26 | yes | structure holds; predates the Sensor Bridge receive work (D-161 to D-163, D-173) and the option-key refusals (D-166, D-177), and says so; since 2026-11-26 it names the five propagation tiers. Prefer `handoff/SOFTWARE.md` for the live chain |
| `PHYSICS_NOTES.md` | derivations, Secs. 1 to 34 (31 the sediment tier's penetration, 32 the link budget's reverberation, 33 bottom scattering, 34 the `exp(-i omega t)` to `exp(+i omega t)` reflection and Bellhop phase conjugation of D-272) | 2026-11-29 | yes | current through Sec. 34 (D-272 / D-273, including `SonarEquation` coherent reflection conjugation) |
| `PAPER_NOTES.md` | reading of the ASASIN paper | 2026-11-23 | yes (D-164) | current |
| `REFERENCES.md` | register of sources with status (confirmed, via secondary, ours, unconfirmed) | 2026-11-29 | yes | registered through D-272 (`docs/references/CONFORMANCE.md` brought to D-273) |
| `RECORD_FORMAT.md` | the HDF5 record, schema 1.0.0 | 2026-11-18 | no | current: the schema is frozen and no decision since has changed it |
| `OPEN_SOURCE.md` | every open-source dependency and decision | 2026-11-26 | yes | current as far as checked: no dependency was added from D-158 to D-201; Bellhop3D's new role (the opt-in `eigenray3d` tier's program, a separate process, the owner's approval) is recorded in section 3.13 and the Acoustics Toolbox row |
| `HOLOSCAN_NOTES.md` | source-reading notes on Holoscan and Sensor Bridge | 2026-11-22 | no | reading notes; what was then built and measured is in `DECISIONS.md` D-151 to D-173 and `DEPLOYMENT.md` |
| `API_AUDIT.md` | audit of the API at `2c5bb8a` (2026-11-20), findings A1 to G5 | 2026-11-21 | no | historical: the findings are kept as found at `2c5bb8a`; the fixes followed (D-145 to D-147 and later packages) and its header says so since 2026-11-24. Do not read a finding as open without checking the code |
| `HARDCODED_AUDIT.md` | audit of hard-coded assumptions at `3113327` | 2026-11-18 | no | historical; not re-checked here |
| `ORG_ARL_SURVEY.md` | survey of the org-arl repositories | 2026-11-20 | no | historical reading survey, dated 2026-11-17 |
| `SIM_CALIBRATION.md` | calibrating the simulator to real data | 2026-11-16 | no | method only; never run on real data (issue `sonar-sul`) |
| `JETSON.md` | build steps for Jetson and DGX Spark | 2026-11-26 | no | **untested**, as its first line says; since 2026-11-26 it names the host check (D-189) and the L4 chain times to compare with |
| `tasks/VEHICLE_ADAPTERS.md` | brief for the vehicle adapters, with 17 owner questions | 2026-11-26 | yes | current; its "current state" was checked at `6600df8` and brought to D-201 on 2026-11-26 (per-board streams in every receiver, the 0.25 s lead, `source.sound_speed`, `sonar-57w`, `sonar-9a2`) |
| `tasks/DOPPLER.md` (with `tasks/doppler_baseline.json`, `doppler_bank_eval.json`, `doppler_bank_threshold.json`, `doppler_d3_eval.json`) | the Doppler workstream (`sonar-u1fu`): baseline, packages D1 to D9, 12 km large-submerged & deep-site studies, 2 s hyperbolic baseline, and regenerated evaluations | 2026-11-29 | yes | brought to D-273: `short_range` D-269/D-271 amendment and "The outputs D-272 made stale, regenerated" (L4 job `6b0c0bef6c5d61fff18f23ba` + planner/trade study) |
| `tasks/DEPTH_RANGE.md` (with `tasks/depth_range_sweep.json`) | depth against range on the three-row face (`sonar-9035`, `sonar-4e2h`, `sonar-1l0m`) | 2026-11-29 | yes | brought to D-273 (`DR.8`): D-268 fixes and L4 90-case 2 s HFM sweep (job `6b0c0bef54072e8b71703d2f`, `Engines equal: yes` on all 90 cases) |
| `tasks/PROPAGATION_3D.md` | the scope of 3-D propagation (`sonar-rcq`): what is wrong, the `sonar-6c8` investigation, options, packages P0 to P6 (done 2026-11-26, with what differed from the plan), the cost of the `eigenray3d` tier, 9 owner questions | 2026-11-26 | yes | current; a state paragraph opens section 0; owner questions 6 to 9 annotated (question 9 corrected by D-199) |
| `tasks/REAL_DATA.md` | brief for real data, with 11 owner questions | 2026-11-26 | no | current; checked at `6600df8`, its self-check numbers corrected 2026-11-26 |
| `benchmarks/README.md` | which command wrote which benchmark file | 2026-11-20 | no | current for `bench_*`, `session_*`, `conditioning_*`; later files name their command in `RESULTS.md` |
| `benchmarks/*.json`, `*.md` (35 files) | raw benchmark, ablation and ten-seed evaluation output | newest 2026-11-22 | n/a | measurements at the commits in their names; none rerun at HEAD. The live-chain cases are of pings with ideal clocks (no board synchronisation stage), so D-190 to D-195 do not apply to them; the trials' chain times with board synchronisation are in the decisions only (D-191, D-192, D-195). No file for the ten-seed runs of D-172 to D-181 |
| `figures/` (88 files) | the gallery (57 files), validation tables and figures, study output | newest 2026-11-29 | n/a | gallery regenerated whole on `claude/post-d267-audit-fixes` (D-273, job `6b0c0bef54072e8b71703d2d`, `625 s`, `bd3fa6f0`); since D-253 also `scenes/chain/`. **Stale** (`sonar-tmvu`): `sst_validation.{md,json}`, `sst_pursuit.png`; the other tables and figures date from 2026-11-18 to 20 |
| `scenarios/` (56 files) | geometry diagram per scenario, `transmission_loss.json` | newest 2026-11-24 | n/a | 55 of the 102 scenario files have a diagram (`SCENARIOS.md` names the 47 without, the two short-range scenes of D-265 among them; the two deep-site scenes among them; the five Doppler scenes share their base scenes' geometry, the two 12 km large-submerged scenes `popoto_12km`'s water and array). The diagrams of `wreck_sas` and `minefield_sas` were redrawn on 2026-11-24 with the wider seabed of D-171; the others date from 2026-11-20 or before |
| `design/` (40+ files) | `derived.json`, study JSON, build and system diagrams, parts, `popoto_trade_study.md` and `.json`, `short_range_mode.md` and `.json` | newest 2026-11-29 | n/a | `popoto_12km.json` (`6b0c0bef6c5d61fff18f23ba`) and `popoto_trade_study.{json,md}` (`6b0c63cf6c5d61fff18f9556`) regenerated on L4, and `popoto_depth_planner.{json,png}` (now carrying `reach_limited_by`), `derived.json` and `*.png` regenerated in D-273 (`bd3fa6f0`, `1c9399c0`) |
| `architecture/` (6 files) | diagrams for `ARCHITECTURE.md`, `DEPLOYMENT.md`, `SIM_CALIBRATION.md` | 2026-11-19 | n/a | drawn by `tools/architecture_diagrams.py`; its backend table is checked by `tests/python/test_architecture.py`. `backends.png`, `dataflow.png` and `live_chain.png` redrawn 2026-11-24 (ten stages with a device build, not seven; the Sensor Bridge path; the multiscale detector and echo grouping) |
| `examples/reference_design/example_static_2x24.yaml` | the worked example of `REFERENCE_DESIGN.md` | 2026-11-24 | n/a | current (touched by D-180's YAML numbers) |
| `plan/GPU-FLS-Phased-Plan.pdf` | the owner's phased plan | 2026-11-16 | n/a | input document, unchanged |

Outside `docs/`: the repository `README.md` was brought to D-273 on 2026-11-29 (L4 3-shard verification, regenerated gallery in `625 s`, L4 2 s HFM depth-range sweep, regenerated Doppler & design outputs, 102 scenarios), and it points here. The root `CLAUDE.md` and `AGENTS.md` are the sonar suite's own instruction files since D-203
(what the repository is, what to read first, the owner's rules, build and test, how work is done). Their variable tables are identical and carry `GPUSONAR_SHARD` (D-239) and `GPUSONAR_DOPPLER_CHAIN` (D-237) since D-240, and `GPUSONAR_DOPPLER_JOB_QUICK` (D-241) since D-245; their job-mode list names `doppler`, and `depthrange` since D-267.
