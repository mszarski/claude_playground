# Handoff: start here

The entry point for whoever continues this work: a hardware engineer, a software engineer,
or a coding model with no conversation history. Written 2026-11-24 at commit `933972b`
(decisions to D-181), brought to decisions D-203 (the opt-in 3-D propagation tier is D-202)
(`88e9b56`), then to D-225 (`b88c458`), D-229 (`61cfb66`), D-234 (`4057d65`), D-240 (`8581533`), D-245 (`f40d4c3`), D-250 (`bda7c7d`), D-254 (`e06fac8`), D-261 (`08ddfab`), D-263 (`e16e214`), D-267 (`cd620b4`), D-274 (`a8d0544`), D-278 (`e8d8383`), D-282 (`7fede84`), D-283 (`15cacec`), D-289 / D-290 (`b965256` / `0ec56ef`), D-291 to D-298 (`2026-12-01`), and **D-299 to D-312** (`2026-12-03`: clean-room `WOA23`/`Argo`/`GEBCO`/`CRUST1.0`/`TEOS-10` feeds & `cast_anchor_local`, `(U, W)` `layered_reflection` + `.brc` + elastic `W_pp/W_ps` + `bounce.exe`/`krakenc.exe`/`scooter.exe` wave oracles, 30-bit Morton `MeshBVH` Kirchhoff `PO+SBR` + `sas_uhf_600k` / `fls_400k` & 6 mesh scenarios, zero-copy `DLPack` v1.0 + `cuda_graph`, steerable 3-D FLS `fls_330k_3d` [`28` base sonars, `9` FLS deploy files, `112` scenarios], `Wales–Heitmeyer`/`DEMON` passive ship C++ stream, opt-in `JPDA` + `6 kHz` `grating_veto`, multi-arch `flake.nix` [`docs/NIX.md`], `OceanFront` + `ShipWake`, caustics/shadows & [`docs/RAYS_VS_WAVES_ENGINEERING.md`](../RAYS_VS_WAVES_ENGINEERING.md), sparse `1..4`-hydrophone + `.oculus`/`.aris` real-data calibration [`docs/REAL_DATA_CALIBRATION_PLAYBOOK.md`](../REAL_DATA_CALIBRATION_PLAYBOOK.md) + [`docs/OPEN_DATASETS_FOR_CALIBRATION.md`](../OPEN_DATASETS_FOR_CALIBRATION.md), and opt-in airborne linear `imSAR` & `ISAR` [`docs/AIRBORNE_SAR_ISAR.md`](../AIRBORNE_SAR_ISAR.md)). Everything said here was checked against the repository then;
where two documents disagree, trust in this order: code and configs, `docs/DECISIONS.md`
(later entries amend earlier ones), `docs/STATUS.md`, `docs/RESULTS.md`, the rest.

## What the project is

1. One GPU software suite for three sonars: a forward-looking sonar (FLS), a synthetic
   aperture sonar (SAS) and a long-range flank line array on "Popoto" capture boards.
2. A C++20/CUDA/Metal core (`libs/`), a Python package (`python/gpusonar/`), tools (`tools/`),
   YAML configuration (`configs/`) and tests (`tests/cpp`, `tests/python`); one record
   format (with zero-copy `DLPack` v1.0 views), one backprojection kernel, one simulator for all modes across OpenMP host, NVIDIA CUDA (with opt-in `cuda_graph`), and Apple Silicon Metal 3 (`docs/METAL.md`).
3. A live chain for the long-range array (beamform, detect, track, classify, elevation and
   depth) in two engines, C++ and Python, held equal by tests, with a path through
   Holoscan and Holoscan Sensor Bridge.
4. A design for a 12 km array (32 hydrophones a row at 0.15 m, 4 to 6 kHz, 197 dB baseline and 203 dB Sea State 5 alternate, one to three
   rows; the default face is `popoto_face_3x32`, 96 channels; a documented alternate, `popoto_face_3x40`, has 40 a row at 0.09 m,
   120 channels, D-322; the projector is the Neptune T170 ring at the bottom centre of the face, D-320, D-321) with its link budget,
   builds, parts and deployment files generated from specs.
5. **All of it is simulation and analysis, and calibration against public open data sets (D-313, `docs/calibration/*.json`). No sonar described here is built; nothing has
   run on a vehicle, the boards, a DGX Spark, a Jetson, native Apple Silicon macOS hardware, Sensor Bridge hardware or the owner's own
   data.** Hardware facts are design values or placeholders, flagged `unconfirmed`.

## Start here

**A hardware engineer**

1. [`docs/POPOTO_PHYSICS_PRIMER.md`](../POPOTO_PHYSICS_PRIMER.md) (`docs/primer/*.png`), [HARDWARE.md](HARDWARE.md) and [`docs/HYDROPHONE_LAYOUTS.md`](../HYDROPHONE_LAYOUTS.md):
   underwater acoustic & beamforming fundamentals, the arrays, element coordinates, board wiring, grating-lobe cones, formed sector beam banks (`docs/layouts/formed_beams_3d.png`), 3-D beam patterns
   (`docs/layouts/beams_3d_viewer.html`), projector, navigation unit, analog front-end `4–6 kHz` filter RC-tolerance sensitivity (`popoto_hfm_filter_sensitivity`), what is assumed and
   what is unconfirmed (consolidated in [`docs/ASSUMPTIONS_AND_REFERENCES.md`](../ASSUMPTIONS_AND_REFERENCES.md)).
2. [`docs/STATUS.md`](../STATUS.md), "Open questions for the project owner", questions 1
   to 12 (and [`docs/FUTURE_WORK.md`](../FUTURE_WORK.md), sections 2, 5 and 6): what the
   design is waiting for.
3. [`docs/REFERENCE_DESIGN.md`](../REFERENCE_DESIGN.md): from a spec sheet to a simulated
   and then a real system; the six standard builds plus the Sea State 5 alternate `popoto_face_3x32_ss5` (`4 s` `203 dB` HFM) in `configs/builds/`.
4. [`docs/DESIGN.md`](../DESIGN.md) (generated; link budgets, data rates, the 12 km design
   point) and the diagrams and parts lists in `docs/design/`; the 12 km trade study per site and
   target class is `docs/design/popoto_trade_study.md` (D-233: read its "answer, worst first" and its
   owner questions).
5. [`docs/DEPLOYMENT.md`](../DEPLOYMENT.md): what the vehicle has to provide, first time on
   the real hardware, the staged build, navigation and the sound-speed ladder.
6. [`docs/tasks/VEHICLE_ADAPTERS.md`](../tasks/VEHICLE_ADAPTERS.md): the 17 questions about
   the boards' output and the navigation interface. Since D-184 to D-291 each board may send its
   own stream (every receiver merges them, with opt-in `tx_mark` alignment and `clock_scale_range`).
7. [OUTPUTS.md](OUTPUTS.md), sections 1.8, 1.9, 1.11 and 2.1, and
   [`docs/SCENARIO_ATLAS.md`](../SCENARIO_ATLAS.md): what the design does in simulation
   and where it fails.
8. [SIMULATION.md](SIMULATION.md): what the simulator behind those numbers models and what
   it leaves out, before trusting any of them for hardware.

**A software engineer**

1. [`docs/HANDOFF.md`](../HANDOFF.md) and [`docs/FUTURE_WORK.md`](../FUTURE_WORK.md): the
   rules in force, how to build and test here, GPU jobs, how the work has been done, the
   false failures, and the open-work roadmap.
2. [SOFTWARE.md](SOFTWARE.md), [`docs/METAL.md`](../METAL.md), and [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md): the
   architecture, simulation vs real chains (`docs/architecture/*.png`), CUDA (`DLPack` + `cuda_graph`) and Apple Metal GPU backends, and where each thing lives.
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
   [`docs/PHYSICS_NOTES.md`](../PHYSICS_NOTES.md) (Secs. 1–47) for a derivation,
   [`docs/ASSUMPTIONS_AND_REFERENCES.md`](../ASSUMPTIONS_AND_REFERENCES.md) (including Section 7 open acoustic/3-D specifications) and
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
   questions before any code; [`docs/tasks/PROPAGATION_3D.md`](../tasks/PROPAGATION_3D.md) and [`docs/tasks/SST_GAPS_JACKSON.md`](../tasks/SST_GAPS_JACKSON.md) with [`docs/ASSUMPTIONS_AND_REFERENCES.md`](../ASSUMPTIONS_AND_REFERENCES.md) Section 7 for the 10 remaining open acoustic & 3-D extensions of 13; [`docs/tasks/DOPPLER.md`](../tasks/DOPPLER.md) for
   Doppler), else the `DECISIONS.md` entries that touch the files you
   will change (`grep -n "<file or key>" docs/DECISIONS.md`).
5. [SOFTWARE.md](SOFTWARE.md), [`docs/METAL.md`](../METAL.md), [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md) and [TESTS.md](TESTS.md) for where things are and which
   tests hold them; [SIMULATION.md](SIMULATION.md), [`docs/SCENARIO_ATLAS.md`](../SCENARIO_ATLAS.md) and [`docs/HYDROPHONE_LAYOUTS.md`](../HYDROPHONE_LAYOUTS.md) for the simulator, scenes and arrays; [EXAMPLES.md](EXAMPLES.md)
   for commands that are known to run on the CPU and what their output looks like.
6. Before quoting any number: find it in [`docs/RESULTS.md`](../RESULTS.md) or a JSON under
   `docs/`, and check the decision that last moved it. Do not quote from memory, and do not
   trust the main checkout's built module without rebuilding it (`docs/HANDOFF.md`,
   section 3).

## Current state

| Item | State | Source |
| --- | --- | --- |
| Branch | `claude/gpu-sonar-suite-u289p5` (D-268 to D-332 merged, 2026-12-04: the audit batches D-314 to D-329 and the packages D-330 to D-332). Work in progress lives on `auditfix-*` branches until its full GPU suite is clean | `git log`, `git branch` |
| Latest decision | D-332 (the `refracted` tier and the opt-in imaging correction for a depth-only profile, FLS and SAS), D-331 (bellhopcuda opt-in; Fortran Bellhop stays the default), D-330 (simulator stage timers and speed-ups), D-329 (POP-3 partly met: false alarms not met at the deep 12 km site), D-328 (the measurements behind it), D-327 (results regenerated at the bottom-centre projector), D-326 (the multipath depth term), D-323 to D-325 (the first audit-fix batch). Before them, D-322 (the 3 x 40 face a documented alternate beside the default 3 x 32), D-321 (projector at the bottom centre of the face), D-320 (Neptune T170 rings), D-314 to D-319 (audit corrections). Before them, D-291 to D-303: Sensor Bridge `pages <= 4096` clamp (`sonar-sjvq`), `tx_mark` alignment & `clock_scale_range` (`sonar-9a2`), `warm_chain` / `min_lead_s` / cgroup `nr_throttled` (`sonar-4zx`, `sonar-6rs`), `omega x L` lever-arm velocity (`sonar-0ca`, `sonar-vjq`), `GSFB` `FLAG_TEMPLATE` `short_range` streaming (`sonar-ybfw`), default `classify.max_step_fraction: 0.65` wake-hop guard (`sonar-ya9s`), FLS deploy tuning of the 8 files then shipped (`sonar-w3fq`), planar-wall & bed multipath ghosts (`sonar-izys`), plain `LiveChain` CUDA resident fine map (`sonar-1m4`), default long-range `cfar.hull_span_m: 100.0` (`sonar-2bjq`), scoped `POP-3` `"met"` + strict `--check` + `4 s` `203 dB` HFM SS5 alternate (`sonar-bh5c`), anchored `pre_mission` SSP on 3-row face builds (`sonar-971n`), C++ `Coverage` volume reverberation + K-tail threshold inflation + `--plan-by reach` (`sonar-6jca`, `sonar-b1p0`), swath cross-slope warning (`sonar-cu1g`), `_Loader` YAML AST gate (`sonar-1yq`), CUDA Doppler audio + Section 7 open acoustic/3-D specs (`D-295`), Apple Silicon `Backend::Metal` (`sonar-azds`, `D-296`), formed-beam 3-D diagrams (`sonar-08sh`, `D-297`), Popoto physics primer (`sonar-668r`, `D-298`), clean-room `WOA23`/`Argo`/`GEBCO`/`CRUST1.0`/`TEOS-10` feeds & `cast_anchor_local` live CTD blending (`sonar-cbu9`, `sonar-mhu8`, `D-299`), N-layer `(U, W)` `layered_reflection` + `.brc` + elastic `W_pp/W_ps` + `bounce.exe`/`krakenc.exe`/`scooter.exe` wave oracles (`sonar-3k1`, `sonar-hpzg`, `D-300`), 3-D `TriangleMesh` Kirchhoff `PO` + 2/3-bounce `SBR` + `MeshBVH` shadows + `receive.analog_filter` & `impairments` + `sas_uhf_600k` / `fls_400k` & 6 mesh scenarios (`sonar-vfxf`, `D-301`/`D-303`), and zero-copy DMLC `DLPack` v1.0 + opt-in `cuda_graph` (`sonar-gmlv`, `D-302`) | `docs/DECISIONS.md` |
| Scenario & sonar files | 33 base sonars in `configs/sonars/` (45 files, 12 of them `_clocks` variants; `sas_uhf_600k`, `fls_400k` D-303, `fls_330k_3d` D-304; the five `popoto_long_range_3x40*` candidates of the 3 x 40 face study, not the default), 12 build specs in `configs/builds/`, 23 deployment files in `configs/deploy/` (9 of them FLS), and 120 scenarios in `configs/scenarios/` (all 120 carry `docs/scenarios/<name>.png`, `docs/figures/scenes/<name>_3d.png`, `docs/figures/scenes/<name>.png`, and `docs/figures/scenes/<name>.html`) | `docs/SCENARIOS.md`, `docs/SCENARIO_ATLAS.md`, `docs/HYDROPHONE_LAYOUTS.md` |
| Last full GPU suite | **Latest full GPU suite (2026-12-04; the second audit-fix batch D-326 to D-329): 4325 passed, 48 skipped, 5 xfailed, but not on one tree and not in one pass.** What failed first: shard 1 on `a10g-small` (`6b1223789a452457e18689db`, tree `be72c2b`) failed one test, `test_hsb.py`'s loopback bound (worst receive delay 9.59 ms against 5.0 ms, median 0.30 ms, `nr_throttled_delta=4`; the known cgroup throttling on A10G hosts, `sonar-4zx`; the bound was not loosened), with 1483 passed, 12 skipped, 2 xfailed. Shard 1 was run again on `l40sx1` on the final tree `9a5bc1a` (`6b123c2d9a452457e186af9e`): `1485/11/2`, nothing failed. Shards 2 and 3 ran on `a10g-small` on `be72c2b` (`6b1223789a452457e18689e3` `1394/9/1`, `6b122379eac0109646ad1264` `1446/28/2`), nothing failed. `9a5bc1a` differs from `be72c2b` by D-329 (`tools/design_report.py`, `tools/reference_plan.py`, `tests/python/test_design.py`, `tests/python/test_pop3_evidence.py` and six documents); the nine test files outside shard 1 that use those tools were run on `9a5bc1a` in one `l40sx1` job (`6b124b299a452457e186be32`, without the Holoscan and Sensor Bridge switches): 164 passed, 1 skipped, nothing failed. The total counts shard 1 from the `l40sx1` run and shards 2 and 3 from `be72c2b`. Same switches as the run before. Of the expected failures, five are markers in the tests; a sixth, in `test_hsb.py`, is raised only when the host loses frames, which is why earlier totals read 6 on some runs. The one before, nothing failed, on one tree: 4307 passed, 48 skipped, 5 xfailed on `a65dd11` (2026-12-03; the audit-fix batch D-321 to D-325; three `l4x1` CUDA shards `6b11d6aceac0109646aca968` `1356/17/3`, `6b11d6aceac0109646aca96a` `1613/7/1`, `6b11d6ad9a452457e1862b73` `1338/24/1`; the same switches as the run before; a second copy of shard 3 on `a10g-small` was cancelled at 95 % with nothing failed, not counted). The one before that: 4199 passed, 48 skipped, 6 xfailed on `1892cc2` (2026-12-03; the audit corrections D-314 to D-320; three `l4x1` CUDA shards `6b1149dbee94d665b6fe58fd` `1304/17/3`, `6b1149dbcffacbec9ab42243` `1586/7/2`, `6b1149dcee94d665b6fe5901` `1309/24/1`; `GPUSONAR_ORACLES=1 GPUSONAR_CERES=1 GPUSONAR_HOLOSCAN_CPP=1 GPUSONAR_HSB=1 GPUSONAR_REQUIRE_ORACLES=1 GPUSONAR_SLOW_ORACLES=1`; the C++ suites ran in shard 1 and the job ended without error, but the log does not print the GoogleTest case count). The tree before the corrections, `f3fa3bd`, ran the same way with nothing failed: **4045 passed, 47 skipped, 4 xfailed** (`6b112511219d723235d62ae3` `1272` passed, `6b112511219d723235d62ae5` `1552`, `6b1125122568543f63def945` `1221`; D-314). Commits after `1892cc2` ran no full suite until the `f3fa3bd` run (4045 passed) and the `1892cc2` run (4199 passed, 48 skipped, 6 xfailed, nothing failed; `docs/STATUS.md`) unless a later line says so. The history before these two runs: **Last full GPU suite with nothing failed, on one tree: 3842 passed, 47 skipped, 4 xfailed** at D-297 (`b60f4b5`; three CUDA shards, `l4x1` `6b0fe346ae6e90e29ff9fa1c` `1379/15/2`, `a10g-large` `6b0fe347ae6e90e29ff9fa20` `1253/9/1`, `a10g-large` `6b0fe347219d723235d371a0` `1210/23/1`; `GPUSONAR_ORACLES=1 GPUSONAR_CERES=1 GPUSONAR_HOLOSCAN_CPP=1 GPUSONAR_HSB=1 GPUSONAR_REQUIRE_ORACLES=1`; `DECISIONS.md` D-297). **No full suite with nothing failed between D-297 and `f3fa3bd`.** The Wave 1–4 tree `a799976` (D-299 to D-308) ran three `a10g-large` shards (`6b10e41c219d723235d5ac99`, `6b10e41d219d723235d5ac9e`, `6b10e41d2568543f63de84be`) and **failed**: two shipped-catalogue count tests (fixed in `c95d1aa`) and Sensor Bridge loopback jitter in `test_hsb.py` (`sonar-4zx`); of its totals only one shard's is recorded (`1497` passed, `7` skipped). A partial `l4x1` job on `1a83dae` (`6b1101c92568543f63dec411`) re-ran `ctest` (`243` GoogleTest cases) and eight test files (`test_hsb.py`, `test_sim.py`, `test_scene_trace.py`, `test_shards.py` and the four Wave 4 files): `196` passed, `5` skipped, none failed. The figure "4016 passed, 52 skipped, 5 xfailed, none failed" given for D-299 to D-312 before 2026-12-03 is those two runs, on two trees, added together; it is not one suite and the first of them failed. The commits after `1a83dae` (`2cf116a` to `f3fa3bd`: 7 commits and one merge, 31 files, +15,581 lines; Wave 5 and D-313) had no full suite until the `f3fa3bd` run above. The last suite the orchestrating session vouches for from its own runs: **3567 passed, 126 skipped, 9 xfailed, none failed** (D-267; tree `904c744`, merged as `cd620b4`; state documents `d120c44`). | `docs/DECISIONS.md` D-297, D-267; `docs/STATUS.md` |
| Last whole CPU suite in one run | the tree of D-157, `605a4e1` (2026-11-22; 157 of 157 ctest entries); not rerun in one go since. Each package runs its affected files on CPU plus the full 3-shard GPU suite | `docs/STATUS.md`, "State of verification of this tree" |
| Gallery (`docs/figures/`, `gallery.json`) | regenerated whole on NVIDIA `a10g-large` (`job 6b0fcd1c54072e8b7177212e`, `3fd9d7a`, `714.4 s`) under `D-291`–`D-297` (`FLANK_MULTIPATH = True`, `RANGE_DOPPLER = "full"`, 2 s HFM baseline, `cfar.hull_span_m: 100.0` on long-range Popoto, `classify.max_step_fraction: 0.65` wake-hop guard, and tuned FLS deploy configs; 57 files). All `docs/architecture/*.png`, `docs/layouts/*` (including `formed_beams_3d.png`), `docs/primer/*.png`, `docs/design/*` (`POP-3` `"met"`, `popoto_face_3x32_ss5` `4 s` `203 dB` HFM), `docs/handoff/hardware_builds.json`, and `112 × 4` scenario views are fresh | D-303, D-297, D-293, D-290 |
| Milestones | 1 to 10 of 13 done; 12 (propagation and reverberation) done in open-literature form (`sonar-rcq`, `sonar-hpzg`, `sonar-3k1` closed; 10 remaining extensions specified in `ASSUMPTIONS_AND_REFERENCES.md` Sec. 7); 11 (bare-metal Holoscan/HSB host) and 13 (Jetson/Spark + native macOS Metal hardware profiling) open | `docs/STATUS.md`, `docs/FUTURE_WORK.md` |
| Open `bd` issues | 25 software/physics/design issues closed in D-291–D-303 (`sonar-2bjq`, `sonar-w3fq`, `sonar-ya9s`, `sonar-bh5c`, `sonar-sjvq`, `sonar-9a2`, `sonar-4zx`, `sonar-6rs`, `sonar-izys`, `sonar-1m4`, `sonar-b1p0`, `sonar-6jca`, `sonar-0ca`, `sonar-vjq`, `sonar-cu1g`, `sonar-1yq`, `sonar-azds`, `sonar-08sh`, `sonar-668r`, `sonar-cbu9`, `sonar-mhu8`, `sonar-3k1`, `sonar-hpzg`, `sonar-vfxf`, `sonar-gmlv`); remaining open items are hardware/real-data/site bring-up and the 10 open acoustic & 3-D extensions (`docs/FUTURE_WORK.md`) | `.beads/issues.jsonl`, 2026-12-02 |
| Run on hardware or real data | on hardware and on the owner's own data: nothing (no vehicle, no boards, no native Apple Silicon macOS hardware for `Backend::Metal`). Public open data sets were processed and calibrated against (D-313, `docs/calibration/*.json`) | `docs/STATUS.md`, first paragraph; `docs/DECISIONS.md` D-313 |

The open issues by theme, with ids, are in [`docs/HANDOFF.md`](../HANDOFF.md), section 8.

## Top risks and unknowns

**Worst first (`claude/gpu-sonar-suite-u289p5`, D-268 to D-303; the 2026-12-03 items first):**
- **Two array options for the vehicle face, and the projector (D-320 to D-322, 2026-12-03; ours unless named):** the **default** build stays `popoto_face_3x32` (three rows of 32 at 0.15 m, 4.8 m rows, 96 channels, 12 boards, 235.9 Mbit/s); the **alternate** `popoto_face_3x40` family (`_2ring`, `_4ring`, `_8k`, `_ss5`: three rows of 40 at 0.09 m, 3.6 m rows, 120 channels, 15 boards, 294.9 Mbit/s; `docs/tasks/face3x40_study.json`) is documented and tested beside it (the owner: "leave both options documented and tested so we dont have to run again"). Worse first, measured at 12 km at the deep site, sea state 3, five seeds (`docs/tasks/face3x40_deep12_eval.json`, `docs/tasks/FACE_3X40_STUDY.md`): with one T170 ring at 197 dB the 3 x 40 does not hold the resolved hulls (closing 19/30, oblique 20/30 pings; the 3 x 32: 27/30, 30/30); the 7-9 kHz mode at 197 dB fails; and the shipped 3 x 32 sea-state-5 alternate, "met" on one seed since D-293, fails the acceptance at seed 62 over five seeds (closing 21/30, oblique 19/30). Two rings (203 dB, 4-6 kHz) hold every target on every seed on the 3 x 40 (hulls +5.17 / +4.93 dB), four rings (210 dB, 5-8 kHz) too (+10.43 / +10.76 dB). The projector is the Neptune T170 free-flooded ring (D-320; its sheet via secondary): one ring at 197 dB on the baseline, a vertical stack of two at 203 dB on the sea-state-5 alternate, four at 210 dB on `popoto_face_3x40_4ring`. By the sheet one ring gives 192.5 / 196.5 / 197.5 dB at 4 / 5 / 6 kHz and no level above 6 kHz is on record: the levels used are the owner's and unconfirmed; the baseline's 10.6 % duty is over the ring's 10 % rating. It sits at the bottom centre of the face, `[0, 0, 1.0]` m (D-321; the owner's statement, the exact offset unconfirmed): the simulated direct sound at the nearest hydrophone of the 3 x 32 is 208.7 dB re 1 uPa, +38.3 dB over full scale (`docs/design/direct_sound_study.json`), a point-source figure that overstates a vertical-axis ring by an amount not on record; overload recovery and preamp protection are open hardware questions. The superseded `2 x Massa TR-1075D` pair and the placeholder position `[4, 0, 0]` m are history.
- **A supplied sound-speed profile states where it came from (`sonar-gjtk`; merged on branch `auditfix-batch`, not yet on the main branch: a default result moves and the owner decides):** `sound_speed.source: measured | climatology | none`; the face builds' climatology carries a climatological spread (6 / 7 / 7 / 7 / 4 m/s, ours, unconfirmed, not read from an atlas; refused under 3 m/s); the own-ship sound speed is checked against the profile (`svs_check`); a cast's sigma grows with range and with distance from the cast. Worse first: on the 12 sweep cases the median stated depth sigma goes 51.6 -> 97.4 m and four right "submerged" calls are lost with the three wrong ones (`docs/tasks/DEPTH_RANGE.md` DR.10, `docs/PHYSICS_NOTES.md` Sec. 46, `docs/CONFIGURATION.md`). Metal was not run; the 90-case depth grid was not run on the deployed chain; the 3 x 40 builds still carry the old cast sigma with no `source`.
1. **Nothing has met physical hardware, water, recorded sea trials, bare-metal Sensor Bridge/RoCE, Jetson/Spark, or native Apple Silicon macOS hardware (`sonar-sul`, `sonar-l59`, `sonar-3s7`, `docs/METAL.md`).**
2. **12 km no-dive depth relies on an `unconfirmed` climatological SSP until an operational forecast/CTD feed is connected (`D-293`, `D-299`, `sonar-971n`):** `popoto_face_3x32` and `_ss5` ship with `sound_speed: {rung: pre_mission, profile_file: temperate_climatology.yaml, anchor_local: true}`, cutting 12 km median `|dz|` `148.8 -> 16.4 m` and `sigma` `±2479 -> ±70 m` (a best case: the true launch angle and travel time given and the profile built from the truth's own base, D-315, D-316; the profile's sigma superseded in part on the branch, see the provenance item above) (with `environment_feeds.py` / `tools/fetch_environment.py` `WOA23`/`Argo`/`GEBCO` + `cast_anchor_local` live CTD blending ready), while unmeasured deep eddies (`> z_own + 75 m`) still bound worst single-ping `|dz|` to `564 m` and single-thread Ping-1 `coverage` ray-fan tracing across all 11 own depths takes `~20.6 s` (`1.49 s` per depth after `RayStepper` periodic-cycle acceleration in `D-297`, down from `~125 s`; `~0.00 s` cached thereafter).
3. **Default trade-offs (`D-283`, `D-292`, `D-293`):** long-range `cfar.hull_span_m: 100.0` raises point-target thresholds by `+0.073..+0.082 dB` and merges same-beam contacts `< 100 m` (while gaining `+2.1..+3.4 dB` on resolved 100 m hulls); `classify.max_step_fraction: 0.65` demotes single-ping jumps `> 65 %` of net track displacement without missed pings (measured: the single-step `fls_170k_traffic` wake hop, `2.54 m/s` on an `11 m` jump, -> `uncertain`; D-297's gallery keeps `1` false mover there, `seed=42`, D-316); `range_doppler: full` multiplies radial-velocity scatter by `6.0 s` on 2 s HFM while removing closing bias; and a schema `1.0.0` reader does not reject `waveform_type = 4` (it checks the major version only, D-316).
4. **2 s baseline (`197 dB` rms) & 4 s Sea State 5 alternate (`203 dB` rms, `D-293`):** blind inside `1.5 km` (`3.0 km` on `_ss5`), `short_range.enabled` stays `false` until vendor `2 s`/`0.25 s` switching and `blanking_after_s` (`0.05 s` placeholder) are bench-verified (`sonar-ybfw`), `_ss5` relies on an `unconfirmed` vertical stack of two Neptune T170 rings (D-320; the superseded `2 x Massa TR-1075D` pair is history) and its sea-state-5 "met" rests on one seed (five seeds: fails at seed 62, D-322), `PMM6081` `4–6 kHz` analog high-pass RC phase tolerance across stacked rows awaits bench measurement (`popoto_hfm_filter_sensitivity`), ±42° grating lobes at `6 kHz` remain open (`sonar-68e`), and downward-refracting thermocline shadows (`summer_60m_mud_profile` near-surface ship) lie outside no-dive surface-layer reach.

## Waiting on the owner

| List | Where | Count | Blocks |
| --- | --- | --- | --- |
| Open questions for the project owner | [`docs/STATUS.md`](../STATUS.md), section of that name | 79 numbered (76 to 79 added 2026-12-03: the sea-state-5 "met", the 3 x 40 profile labelling, the T170 supplier, the profile package); Q51/Q52/Q55/Q62, Q64, Q65, Q67, Q68, Q71–Q75 & Q13 accepted and applied in D-291–D-293 | Physical Popoto hardware/site survey facts (1–12), ±42° grating-lobe choice (31, `sonar-68e`), confirmed rock shear & site scattering (38, 40), Doppler operational scope (44–49, 57 `sonar-wntj`), 32-per-row custom ADC board (53), vendor projector `4–6 kHz` TVR, burst length & `2 s`/`0.25 s` switching (61, 66, 68, 73, 74, `sonar-ybfw`), and operational forecast/CTD SSP feed (71–72, `sonar-971n`) |
| Vehicle adapters | [`docs/tasks/VEHICLE_ADAPTERS.md`](../tasks/VEHICLE_ADAPTERS.md), section 3 | 17 | issue `sonar-o7m` (P1): board samples and navigation into the live chain |
| Real data | [`docs/tasks/REAL_DATA.md`](../tasks/REAL_DATA.md), section 3 | 11 | issue `sonar-sul` (P1): simulator calibration and the live chain on real data |
| Doppler | [`docs/tasks/DOPPLER.md`](../tasks/DOPPLER.md), section 5 | 7; question 1 (43) answered 2026-11-26 (D-231) | issue `sonar-u1fu`: D2, D4, D3, D8, D5 and `sonar-j1f9` merged; far-sidelobe choice (`sonar-wntj`), D6 (budget Doppler credit), and any default wait on the owner |
| 3-D propagation & SST acoustics | [`docs/ASSUMPTIONS_AND_REFERENCES.md`](../ASSUMPTIONS_AND_REFERENCES.md) Sec. 7, [`docs/FUTURE_WORK.md`](../FUTURE_WORK.md) Sec. 4 | 10 open of 13 extensions (`sonar-rcq`, `sonar-hpzg`, `sonar-3k1` closed) | `sonar-zl0i`, `sonar-uc2c`, `sonar-cct8`, `sonar-xtqu`, `sonar-64sm`, `sonar-9le`, `sonar-3rnh`, `sonar-7iy`, `sonar-pup`, `sonar-ya2c` |

Open P1 and P2 issues and what each waits on:

| Issue | Priority | Waits on |
| --- | --- | --- |
| `sonar-o7m` vehicle adapters | P1 | the owner's answers (VEHICLE_ADAPTERS section 3) |
| `sonar-sul` real data | P1 | data from the owner (REAL_DATA section 3) |
| `sonar-u1fu` Doppler, `sonar-3983` the trade study | P1, in progress | parent milestones (`sonar-j1f9`, `sonar-2bjq`, `sonar-bh5c`, `sonar-b1p0` closed) |
| `sonar-6k79` visualization & scene audio | P1 | human listening review only (all `112 × 4` visuals + 4 CUDA Doppler audio runs complete, D-290, D-295, D-297, D-303) |
| `sonar-l59` M11 Holoscan, `sonar-3s7` M13 Jetson/Spark (+ Mac Metal), `sonar-k29` stacked rows | P1, in progress | physical target hardware |
| `sonar-wntj` tone far-sidelobe false detections | P2 | owner (`STATUS.md` question 57; 0 false detections with notch on 12 km train scene, D-252) |
| `sonar-68e` grating lobe beyond ±42° at 6 kHz | P2 | owner: limit sector, shade transmit, or change pitch |
| `sonar-mu3` hardware design gaps | P2 | wet-end & electrical hardware design |
| `sonar-02c` Sensor Bridge on bare-metal host & RoCE | P2 | Linux host with `rmem_max >= 31 MB` + ConnectX NIC |
| `sonar-ya2c` SAS with bed multipath | P2 | owner: whether SAS benchmark scenes carry bed multipath (3-D mesh Kirchhoff/SBR/shadows added in `sonar-vfxf`) |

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
| `handoff/README.md` | this page | 2026-12-02 | yes | current to D-303: reading orders, current state, risks, and document map |
| `FUTURE_WORK.md` | takeover roadmap: executive summary, applied owner recommendations (`D-291`–`D-293`), completed software/physics packages (`D-291`–`D-303`), 10 open of 13 Bucket 3 specs, and hardware/Metal/real-data bring-up | 2026-12-02 | yes (D-303) | current |
| `METAL.md` | Apple Silicon Metal 3 + Accelerate GPU backend architecture (`Backend::Metal`, 48-bit `ds_float`, zero-copy unified memory, `.metal`/`.mm` kernels, build & verification status) | 2026-12-01 | yes (D-296) | current |
| `POPOTO_PHYSICS_PRIMER.md` (with `primer/*.png`) | self-contained Popoto active-sonar physics primer: beamforming, lobes, Vernier elevation, refraction, CZs, HFM Doppler, layered sediments, and analog filter RC sensitivity | 2026-12-02 | yes (D-303) | current |
| `handoff/HARDWARE.md` | hardware unknowns/risks, block diagram, assumption register, Popoto builds (`hardware_builds.json`), `203 dB` `4 s` HFM SS5 alternate, analog filter RC sensitivity, `GSFB` `FLAG_TEMPLATE`, `tx_mark` & `clock_scale_range`, `pages <= 4096` clamp | 2026-12-02 | written with this set | current to D-303 |
| `handoff/SOFTWARE.md` | layers, data flow, CUDA (`10` `.cu` files, zero-copy `DLPack` v1.0, `cuda_graph`) & Apple Metal (`6` `.metal`/`.mm` pairs) backends, dual live-chain engines, all D-291–D-303 defaults and opt-ins | 2026-12-02 | written with this set | current to D-303 |
| `handoff/TESTS.md` | CPU, 3-shard CUDA GPU, Apple Metal, and wave-oracle (`bounce.exe`, `krakenc.exe`, `scooter.exe`) test execution, switches, Cgroup diagnostics, and test inventory | 2026-12-02 | written with this set | current to D-303 |
| `handoff/SIMULATION.md` | simulator limits, pipeline, ocean feeds, N-layer & elastic bottoms, 3-D mesh Kirchhoff/SBR/shadows, analog filter/impairments, scenarios, and pointer to 10 remaining Bucket 3 specs | 2026-12-02 | written with this set | current to D-303 |
| `handoff/EXAMPLES.md` (with `handoff/examples/`: scripts, pictures, saved outputs) | twelve worked examples run on the CPU with their commands, run times, real outputs and pictures | 2026-12-01 | written with this set | current |
| `handoff/OUTPUTS.md` | regenerated gallery, `112 × 4` scenario views, formed-beam layouts, depth-range & Doppler evaluations | 2026-12-02 | yes | current to D-303 |
| `HANDOFF.md` | rules, build and test, GPU jobs, open work, how to work here | 2026-12-02 | yes | current to D-303 |
| `STATUS.md` | what works, how it was checked, what is wrong, owner questions | 2026-12-02 | yes (to D-303) | current to D-303 |
| `DECISIONS.md` | every decision D-1 to D-313 with what got worse first | 2026-12-03 | yes | current; append and amend only |
| `RESULTS.md` | every measured number and its source | 2026-12-03 | yes (to D-313) | current to D-313 (D-298 to D-313 added 2026-12-03 from the decisions and `docs/calibration/*.json`) |
| `HYDROPHONE_LAYOUTS.md` (with `layouts/*.png`, `layouts/beams_3d_viewer.html`) | array coordinates, board wiring, grating lobes, **formed sector beam banks (`formed_beams_3d.png`)**, Vernier elevation, and 3-D beam patterns across all 33 base sonars | 2026-12-02 | yes (D-303) | current |
| `SCENARIO_ATLAS.md` | visual index of all 120 scenarios across geometry, 2-D eigenray/signal, **3-D formed-beam corridor**, and interactive WebGL views | 2026-12-02 | yes (D-303) | current |
| `ASSUMPTIONS_AND_REFERENCES.md` | consolidated epistemic register (`confirmed`, `via secondary`, `ours`, `unconfirmed`) **plus Section 7 complete mathematical specifications for all 13 Bucket 3 items (10 open, 3 closed)** | 2026-12-02 | yes (D-303) | current |
| `SCENARIOS.md` | every scene with figures and per-scene results | 2026-12-02 | yes (to D-303) | current |
| `CONFIGURATION.md` | every config key | 2026-12-02 | yes (to D-303) | current: includes `receive.analog_filter` & `impairments`, `propagation.bottom.layers` & `.brc` & `elastic_shear`, `scene` `mesh` (`PO`/`SBR`/shadows), `chain.cuda_graph` & `DLPack`, and `tools/fetch_environment.py` |
| `DEPLOYMENT.md` | running the live chain: what the vehicle provides, the report line, staged build, Sensor Bridge, the host check | 2026-11-26 | yes (to D-257) | swept 2026-11-26 and extended in D-257; checked by `tests/python/test_architecture.py` |
| `DESIGN.md` | generated design report: requirements against configs, link budgets | 2026-12-01 | no | held to the configs by `tests/python/test_design.py` (`POP-3` `"met"`) |
| `REFERENCE_DESIGN.md` | from a spec sheet to a build: the build-spec fields and steps | 2026-11-30 | yes (D-284) | current: documents `operation.coverage.reverberation_rows_gain` (added in D-284, `sonar-8fzu` closed), `sound_speed.rung: pre_mission` (D-281), and `short_range` (D-281) |
| `ARCHITECTURE.md` | system architecture, simulation vs real chains, data flow, backends (`DLPack` + `CUDA Graph` + `Metal`), ocean feeds, 3-D meshes, wave oracles | 2026-12-02 | yes (D-303) | current: checked by `tests/python/test_architecture.py`; accompanied by `architecture/*.png` |
| `PHYSICS_NOTES.md` | derivations, Secs. 1 to 47 (37 N-layer `(U, W)` & elastic `W_pp/W_ps`, 38 3-D triangle Kirchhoff `PO` + `MeshBVH` + `SBR`, 39 `TEOS-10` & `cast_anchor_local`, 40 analog filter dispersion & I/Q IRR, 41 `scooter.exe` Hankel & `1/B` broadband TL, 42 steerable 3-D FLS, 43 ship cavitation & `DEMON`, 44 `JPDA` & grating-lobe veto, 45 ocean fronts, internal waves & wakes, 46 a profile's provenance and the depth sigma, on the branch) | 2026-12-03 | yes | current through Sec. 46 |
| `PAPER_NOTES.md` | reading of the ASASIN paper | 2026-11-23 | yes (D-164) | current |
| `REFERENCES.md` | register of sources with status (confirmed, via secondary, ours, unconfirmed) | 2026-12-02 | yes (D-303) | current |
| `RECORD_FORMAT.md` | the HDF5 record, schema 1.1.0 | 2026-11-30 | yes (D-283) | current: bumped `1.0.0 -> 1.1.0` in D-283 with owner approval to add `WaveformType::Hfm = 4` (`1.1.0` reads `1.0.0` and `1.1.0`) |
| `OPEN_SOURCE.md` | every open-source dependency and decision | 2026-12-02 | yes (D-303) | current (`DLPack` v1.0 Apache-2.0, `NVIDIA/cuRF` inspiration, `uacpy` GPL-3 rejection, `bounce.exe`/`krakenc.exe`/`scooter.exe` separate processes, public ocean feeds in Sec. 3.15) |
| `HOLOSCAN_NOTES.md` | source-reading notes on Holoscan and Sensor Bridge | 2026-11-22 | no | reading notes; what was then built and measured is in `DECISIONS.md` D-151 to D-173, D-285 and `DEPLOYMENT.md` |
| `API_AUDIT.md`, `HARDCODED_AUDIT.md`, `ORG_ARL_SURVEY.md` | historical audits (`2c5bb8a`, `3113327`) and org-arl survey | 2026-11-21 | no | historical; do not read a finding as open without checking the code |
| `SIM_CALIBRATION.md` | calibrating the simulator to real data | 2026-11-16 | no | method only; never run on the owner's own data (issue `sonar-sul`; checked by `test_architecture.py`); public open data sets were processed by other tools in D-313 (`docs/calibration/*.json`) |
| `JETSON.md` | build steps for Jetson and DGX Spark | 2026-11-26 | no | **untested**, as its first line says; names `hsb_host_check.py` (D-189) and L4 chain times |
| `tasks/VEHICLE_ADAPTERS.md`, `tasks/REAL_DATA.md`, `tasks/PROPAGATION_3D.md`, `tasks/SST_GAPS_JACKSON.md` | task briefs and open owner questions (`sonar-o7m`, `sonar-sul`, `sonar-rcq`, acoustic/boundary gaps) | 2026-11-26..30 | yes | current |
| `tasks/DOPPLER.md` (with `doppler_*.json`) | the Doppler workstream (`sonar-u1fu`): packages D1 to D9, 12 km large-submerged & deep-site studies (`doppler_deep12_eval.json` merged in D-275), 2 s HFM baseline, D-287 `sweep_bank`, D-288 `cfar.hull_span_m` | 2026-11-30 | yes | current |
| `tasks/DEPTH_RANGE.md` (with `depth_range_sweep.json`) | depth against range on the three-row face (`sonar-9035`, `sonar-4e2h`, `sonar-1l0m`, `sonar-ehf2`, `sonar-q5o4`, `sonar-gjtk`) | 2026-12-03 | yes | current: D-280 L4 90-case 2 s HFM sweep (`job 6b0d455854072e8b717244ad`, `0/60` deep-water dishonest; stripped chain, D-319), D-276/D-281 `pre_mission` anchored SSP, and DR.10 (on the branch: a profile's provenance, the climatological spread, the own-ship check; the 90-case grid not rerun on the deployed chain; `depth_range_sweep.json` not regenerated at the projector's new place) |
| `tasks/FACE_3X40_STUDY.md` (with `face3x40_study.json`, `face3x40_deep12_eval.json`, `face3x40_deep12_eval_job1.json`) | the 3 x 40 face (3.6 m rows, 120 channels) beside the default 3 x 32, one / two / four T170 rings, measured at 12 km (`sonar-qr88`, D-322) | 2026-12-03 | yes | current; its tables are generated by `tools/face3x40_study.py --doc` and held by `test_face3x40_study_doc.py` |
| `benchmarks/README.md` | exact scripts, `GPUSONAR_JOB` modes and reproduction commands for every benchmark and evaluation group | 2026-12-01 | yes (D-289 / D-290) | current: covers all 8 benchmark/evaluation script families |
| `benchmarks/*.json`, `*.md` (35 files) | raw benchmark, ablation and ten-seed evaluation output | newest 2026-11-22 | n/a | measurements at the commits in their names; post-D-186 Sensor Bridge, Doppler `sweep_bank` (`D-287`) and HFM (`D-283`) timings are summarised with job IDs in `RESULTS.md` |
| `figures/` | the D-297 CUDA gallery (57 files), fresh `sst_validation.{md,json}` + `sst_pursuit.png` (D-275), **112 of 112** `scenes/<name>{.png,_3d.png,.html}`, and 2 `scenes/chain/` pages | newest 2026-12-02 | n/a | current (`fjord_depth_plan.md` and `fjord_rehearsal.md` predate D-156, noted in `RESULTS.md`) |
| `scenarios/` | geometry + SSP/TL diagram `<name>.png` for **all 112 of 112** scenarios, plus `transmission_loss.json` | newest 2026-12-02 | n/a | current: 112 of 112 drawn by `tools/scenario_diagrams.py` |
| `layouts/` | `overview_all_sonars.png`, `popoto_and_flank_arrays.png`, `formed_beams_3d.png`, `beams_3d_gallery.png`, `beams_3d_steered_and_vernier.png`, and `beams_3d_viewer.html` | newest 2026-12-02 | n/a | current: drawn by `tools/hydrophone_layout_diagrams.py` |
| `design/` | `derived.json`, study JSON, build diagrams (including `build_face_3x32_ss5_{hardware,timing}.png`; none for the 3 x 40 builds), parts, `popoto_trade_study.*`, `short_range_mode.*`, `popoto_depth_planner.*`, `direct_sound_study.json` | newest 2026-12-03 | n/a | `derived.json`, `direct_sound_study.json` and DESIGN.md follow the projector at the bottom centre (D-321); `popoto_trade_study.json`, `popoto_depth_planner.json` and `projector_requirements.json` were made with the projector at `[4, 0, 0]` and are not regenerated (D-321) |
| `architecture/` | `how_it_works.png`, `simulation_chain.png`, `real_chains.png`, `backends.png`, `dataflow.png`, `live_chain.png`, `deployment.png`, `deployment_build.png`, `sim_calibration.png` | newest 2026-12-02 | n/a | current: drawn by `tools/architecture_diagrams.py`; checked by `tests/python/test_architecture.py` |
| `examples/reference_design/example_static_2x24.yaml` | the worked example of `REFERENCE_DESIGN.md` | 2026-11-24 | n/a | current (touched by D-180's YAML numbers) |
| `plan/GPU-FLS-Phased-Plan.pdf` | the owner's phased plan | 2026-11-16 | n/a | input document, unchanged |

Outside `docs/`: the repository `README.md` is current to D-303 and its counts are stale (it says 27 base sonars, 8 FLS deploy files and a 108/108 scenario atlas; the tree has 28, 9 and 112). It covers the 3-D beam viewers, Wave 1–2 ocean feeds / N-layer & elastic bottoms / 3-D meshes / `DLPack` + `cuda_graph`, L4 benchmark highlights and the full document table, and points here. The root `CLAUDE.md` and `AGENTS.md` are synchronized instruction files pointing to `docs/handoff/README.md`, `docs/HANDOFF.md`, `docs/FUTURE_WORK.md`, `docs/ARCHITECTURE.md`, `docs/POPOTO_PHYSICS_PRIMER.md`, `docs/HYDROPHONE_LAYOUTS.md`, `docs/SCENARIO_ATLAS.md`, and `docs/ASSUMPTIONS_AND_REFERENCES.md`.
