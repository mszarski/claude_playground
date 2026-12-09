# Which Bellhop program: Fortran, bellhopcxx or bellhopcuda (sonar-249n)

Written 2026-12-04 for the owner's questions "please add support for bellhopcuda for all scenes just like bellhopcxx" and
"why not bellhopcxx as default? lets look at that too". **No default was changed**: Fortran Bellhop stays the program of
the `eigenray` and `eigenray3d` tiers; `bellhopcxx` and `bellhopcuda` are opt-in. Status of every number: `ours`
(measured here; job ids named). The programs: github.com/A-New-BellHope/bellhopcuda at d28b217 (GPL-3, separate
processes; `docs/OPEN_SOURCE.md` section 3.17).

**Since sonar-vuey (2026-12-04; the owner: "yes single-threaded bellhopcxx fallback"):** whenever the simulator runs
bellhopcxx, named in `GPUSONAR_BELLHOP` / `GPUSONAR_BELLHOP3D` or found as a fallback, it passes `-1 -mem=1GB`, 2-D and
3-D (`sim/bellhop.py` `BHC_DEFAULT_ARGS`). That is option 2's way of running it below, without making it the default
program. `GPUSONAR_BHC_ARGS`, when set (even to the empty string), replaces those arguments entirely:
`GPUSONAR_BHC_ARGS=` runs it multi-threaded with its own 4 GiB, as measured in section 1. bellhopcuda is unchanged: no
default arguments, `-1` refused, and its fallback warning now says that its results differ from Fortran's and are not
repeatable. The providers record the arguments as `program_args`. Fortran Bellhop stays the default program. Since the
same package the CMake build makes it (`SONAR_BUILD_BELLHOP`, `docs/OPEN_SOURCE.md` 3.18), so a fallback to
bellhopcxx happens only where that build could not run. `tools/bellhop_programs.py` keeps its measured meanings: a
program named `NAME=PATH` with no arguments in `results`, and the multi-threaded runs of `repeat`, run with no
arguments; `compare` and the scene tests run the program as the simulator does.

## 1. What would get worse with bellhopcxx or bellhopcuda as the default

1. **Results move by several dB, both ways, and one target appears.** As the simulator runs them (all cores but one),
   both programs write the two steps of a pair as two arrivals where Fortran writes one (their `src/mode/arr.hpp`:
   arrivals are merged only on one thread; opened). The simulator's arrival selection (the strongest within
   `arrival_floor_db` = 20 dB, at most `max_arrivals_cap` = 64 a point at the time, 128 since sonar-emsw, `sim/bellhop.py`) and its reverberation (incoherent
   `|A|^2` sums, `sim/reverb.py`) then see different arrivals. Through the deployment chain, same seeds, 4 pings, simulator
   and chain on an A10G (job `6b120ff29a452457e1866d43`), against Fortran, worst first:

   | Scene | Target | Fortran SNR (dB, pings 1-4) | bellhopcxx / bellhopcuda SNR | Detections a ping | Tracks (last ping) |
   | --- | --- | --- | --- | --- | --- |
   | `flank_patrol` | `small_vehicle` | not detected (0/4) | 13.2, 12.5, 12.4, 13.2 (4/4, tracked, static) | 2,2,2,2 -> 3,3,3,3 | 2 -> 3 |
   | `flank_env_gravel_30m` | ship | 31.4, 30.9, 29.8, 30.3 | 26.4, 26.8, 27.3, 28.4 (-5.0 dB worst) | 1,1,1,1 -> same | 1 mover -> same |
   | `flank_patrol` | submarine | 25.4, 25.8, 25.6, 25.6 | 28.6, 28.7, 27.9, 28.4 (+3.3 dB) | | mover -> same |
   | `flank_patrol` | wreck | 27.0, 26.9, 27.1, 27.0 | 29.4, 29.5, 29.6, 29.7 (+2.6 dB) | | static -> same |
   | `flank_12km_3row` | ship | 23.3, 22.9, 23.3, 25.5 | 24.2, 24.2, 24.9, 26.3 (+1.6 dB) | 1,1,2,1 -> 1,1,1,1 | 1 mover -> same |
   | `flank_12km` | ship | 23.9, 25.1, 25.9, 26.4 | 24.9, 24.5, 25.3, 25.9 (+1.0 dB) | 1,3,2,2 -> 1,1,1,1 | 1 mover -> same |

   bellhopcxx and bellhopcuda gave the same SNRs to 0.01 dB on all four scenes, with and without `-mem=1GB`. Which of the
   two mechanisms moves which number was not separated (a follow-up). **bellhopcxx on one thread (`-1`) with
   `-mem=1GB` reproduced Fortran**: target SNRs within 0.03 dB, the same detections a ping, tracks and classes on all
   four scenes.
2. **Not repeatable as run.** Multi-threaded bellhopcxx and bellhopcuda wrote different arrivals files run to run on every
   captured scene (the order of the arrivals; job `6b120ff2eac0109646acf3af`, `repeat`), so a simulated record is not bit
   for bit repeatable; and the arrivals depend on the core count (one thread: merged; more: not). bellhopcxx `-1` was
   byte-identical run to run on every scene tried (17 scenes, same job; 2 closed cases here).
3. **bellhopcuda with one thread is wrong.** `bellhopcuda -1` switches merging on while GPU threads write the same arrivals
   unguarded; its arrivals changed run to run by up to 38 dB a receiver (`flank_patrol`, same job). The suite refuses
   `-1` for bellhopcuda (`GPUSONAR_BHC_ARGS`). From the same source reading (not measured): on a host with one or two
   logical cores bellhopcuda picks one thread by itself and would do the same.
4. **No speed-up; slower as run.** Seconds inside the program for a scene's two runs (A10G, 8 vCPUs; jobs
   `6b120ff29a452457e1866d43` and the coordinator's `6b1204ee9a452457e18657ef`):

   | Scene | Fortran | bellhopcxx | bellhopcxx -mem=1GB | bellhopcxx -1 -mem=1GB | bellhopcuda | bellhopcuda -mem=1GB |
   | --- | --- | --- | --- | --- | --- | --- |
   | `flank_12km` | 10.2 | 17.9 | 14.2 | 10.0 | 17.3 | 14.4 |
   | `flank_12km_3row` | 10.1 | 18.0 | 14.1 | 9.9 | 17.2 | 14.5 |
   | `flank_env_gravel_30m` | 3.8 | 8.6 | 4.9 | 4.6 | 7.1 | 5.0 |
   | `flank_patrol` | 2.8 | 8.4 | 4.7 | 3.6 | 7.7 | 5.5 |

   Why (measured here on a captured `flank_trial_100m` run, one core under the shared lock): (a) both programs
   allocate their default 4 GiB of arrival memory on every run: bellhopcxx took 1.9 to 2.6 s with it and 0.16 to 0.19 s
   with `-mem=200MB`, Fortran 0.23 s; (b) without merging they write about twice the arrivals (5.6 MB against 2.8 MB
   here; 4.19 against 2.20 million on `flank_12km`), and the simulator then reads and pairs twice as many (simulation
   84 s against 72 s on `flank_12km`); (c) the runs are small (two runs a scene, seconds each), so neither 7 CPU threads
   nor the GPU have much to do: bellhopcuda was 0.1 to 0.7 s faster than bellhopcxx and never faster than Fortran
   with the default memory. GPU start-up was not measured on its own. Bellhop is 9 to 14 % of the simulation time on
   these scenes with Fortran (10.2 of 71.6 s; 10.1 of 113.5 s; 3.8 of 46.2 s; 2.8 of 34.5 s), so even a free Bellhop
   would save at most that. The chain's seconds a ping do not depend on the program (0.019 to 0.030 s on the Flank
   scenes, 0.075 to 0.078 s on `flank_patrol`).
5. **Arrivals differ from Fortran's beyond merging.** After joining pairs (`tools/bellhop_programs.py`,
   `compare_arrivals`), the coherent pressure at the run's frequency differs at the 99th percentile of receivers by
   **5.86 dB on `flank_env_deep_silt_1000m`** (refracting deep water; bellhopcxx on this machine's CPU, eigenray delays
   up to 155 us apart, joined energy within 0.12 dB), **3.45 dB on `flank_12km_ocean_front`** (range-dependent water;
   max 24.5 dB, eigenray delays p95 10 us; job `6b123aa39a452457e186ae6a`), **2.29 dB on `flank_env_winter_sand_200m`**
   (CPU, bellhopcxx); these three are `xfail` with the reason in `test_bellhop_programs_equal.py`, not explained beyond
   the field near caustics being sensitive to small ray differences; then 1.26 dB on `fjord_static_trial_2row`
   (8 eigenrays without a counterpart, one 21 ms away), 1.16 to 1.20 dB on `flank_seamount_3d_opening_nx2d`, and 0.30 to
   0.95 dB on the other scenes (all 36 compared with bellhopcxx: 25 on the device in jobs `6b120ff2eac0109646acf3af` and
   `6b123aa39a452457e186ae6a`, with bellhopcuda too; 11 on this machine's CPU, one run each, bellhopcxx only). Eigenray by eigenray,
   95 % agree within 0.19 dB and 1.4 us (10 us on the front; 195 us on the closed Munk case, where several eigenrays share
   bounce counts and pair differently); about 1 % (steep, many-bounce, at beam edges) differ by several dB. Fortran
   keeps about 4 % more eigenrays (2.20 against 2.11 million on `flank_12km`'s two runs); the joined incoherent energy
   agrees within 0.009 to 0.6 dB (p99). bellhopcxx and bellhopcuda gave identical numbers on every run compared. The
   authors compare against their own modified Fortran Bellhop, not the original, and changed the boundary handling
   (their `doc/accuracy.md`, opened), which can account for differences of this kind; it was not shown case by case.

## 2. Committed results and tests that pin Fortran-Bellhop numbers (not regenerated)

Would move or need regenerating if the program changed:
- JSON results: `docs/design/flank_12km.json`, `flank_range_study.json`, `flank_depth_planner.json`,
  `flank_trade_study.json`, `refraction_depth_study.json`, `short_range_mode.json`, `surface_image_validation.json`,
  `derived.json`, `flank_parts.json`; `docs/tasks/doppler_baseline.json`, `doppler_bank_eval.json`, `doppler_d3_eval.json`,
  `doppler_large_submerged_eval.json`, `hfm_doppler_eval.json`, `face3x40_deep12_eval.json`, `face3x40_deep12_eval_job1.json`
  (the files under `docs/` that name an `eigenray` scene or Bellhop; other `docs/tasks/*.json` may come from the same scenes
  and were not checked one by one);
  `docs/figures/gallery.json`, `ssp_range_study.json`, `decay_time_sensitivity.json`, `scenes/index.json`, and the figures
  of the gallery and of `docs/SCENARIO_ATLAS.md` drawn from `eigenray` scenes; the timing tables of `docs/benchmarks/`.
- Tests whose bounds were measured on Fortran output (they skip without Bellhop): `test_long_range.py`,
  `test_realistic_scenes.py`, `test_large_submerged_scenes.py`, `test_doppler_scenes.py`, `test_multipath_depth.py`,
  `test_depth_range_sweep.py`, `test_ssp_range.py`, `test_refraction_rays.py`, `test_hfm_baseline.py`,
  `test_reverb_budget.py`, `test_reverb_relief.py`, `test_wakes_and_fronts.py`, `test_surface.py`, `test_basin.py`,
  `test_lloyd.py`, `test_propagation.py` (the image-source tier against Bellhop), `test_sediment_table.py`,
  `test_elastic_bottom.py`, `test_elastic_live.py`, `test_layered_and_elastic_bottom.py`, `test_bellhop_nx2d_agreement.py`,
  `test_sampled_engine.py`, `test_sampled_waveform.py`, `test_sim_engine_record.py`, `test_gallery_d272_remedies.py`,
  `test_scene_trace.py`, `test_scene_views.py`, `test_buildspec.py`, `test_coverage.py`; for `eigenray3d`:
  `test_bellhop3d_provider.py`, `test_bellhop3d_reader.py`, `test_seamount_3d.py`, `test_3d_scenarios.py`,
  `test_scene_3d.py`, `test_eigenray3d_scenario.py`. Which of them would actually fail was not run.

## 3. Practical points

- **Build.** Fortran: gfortran and make (`tools/build_oracles.sh`). bellhopcxx / bellhopcuda: CMake >= 3.27 (their
  `doc/compilation.md`), a C++17 compiler, the `glm` submodule; bellhopcuda also the CUDA toolkit and a GPU at build time
  (their CMake asks for `native` architectures). `tools/build_oracles.sh --bhc` builds both where it can. Times: the
  whole oracle build (Acoustics Toolbox, then bellhopcxx and bellhopcuda) took 1051 s on an a10g-small (8 vCPUs,
  `-j 8`; both jobs `6b120ff2eac0109646acf3af` and `6b120ff29a452457e1866d43`); bellhopcxx alone (three programs, CPU, no Nx2D) 1219 s at `-j1` on this
  machine; the Fortran tree alone was not timed separately.
- **Threads and determinism.** bellhopcxx uses all logical cores but one (their `src/util/timing.hpp`); `-1` uses one.
  Only one thread merges, and only one thread was repeatable (section 1).
- **Precision.** Both builds compute in double unless built with `BHC_USE_FLOATS` (off here); the arrivals are stored in
  single precision (`struct Arrival`, floats), as Fortran writes them; the CUDA build flushes denormals (`-ftz=true`).
- **Without a GPU.** bellhopcuda fails; the suite raises `BellhopError` naming the program and the GPU and runs nothing in
  its place (`test_bellhop_programs_equal.py::test_bellhopcuda_without_a_gpu_is_a_clear_error` with
  `CUDA_VISIBLE_DEVICES=''`).
- **macOS.** Their documentation names Linux and Windows only; CUDA does not exist on Apple Silicon, so bellhopcuda cannot
  run there; whether bellhopcxx builds on macOS was not tried. Fortran Bellhop builds there with gfortran
  (`tools/build_oracles.sh --portable`, `docs/NIX.md`).
- **3-D.** With the reader fix of this package (bellhopcxx writes the binary arrival amplitude as 4 bytes, Fortran as 8),
  bellhopcxx as `GPUSONAR_BELLHOP3D` gave the level-bed case of `test_bellhop3d_provider.py` within 0.0002 dB of Bellhop3D
  (here, one core); before it the `eigenray3d` tier could not read bellhopcxx's arrivals at all.

## 4. Options (what gets worse first)

1. **Keep Fortran as the default (recommended).** Nothing moves. bellhopcxx / bellhopcuda stay opt-in and are compared on
   every GPU run that sets `GPUSONAR_BHC_ORACLES=1`.
2. **bellhopcxx as the default, run as `-1 -mem=1GB`, Fortran as the oracle.** Results equal Fortran's to 0.03 dB on the
   four scenes measured and repeatable, but no faster (within 0.3 s of Fortran a scene on the A10G), the 3-D tier and
   the remaining 32 scenes' results were not checked through the chain, and the build needs CMake 3.27+. Little gain.
3. **bellhopcxx or bellhopcuda as run now (multi-threaded).** Worse: results move by up to 5 dB and one target appears on
   `flank_patrol`, records are not repeatable, slower. Would need every Fortran-pinned result regenerated (section 2) and the
   owner's decision on the numbers.
4. **Per-machine choice.** Possible today through `GPUSONAR_BELLHOP` and `GPUSONAR_BHC_ARGS`; the record does not say which
   program ran (the provider does, `program`), so records from different machines could differ unnoticed. A follow-up
   would put the program into the record's metadata (needs the owner: schema).
