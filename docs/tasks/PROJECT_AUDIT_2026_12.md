# Project audit, December 2026 (whole suite)

Written 2026-12-08 against the branch pkg/wave9 (the development branch at `a892de0`, D-379, plus the seven packages merged that
day: sim-2-6, sim-3-7, cal-1-2-3, rtsim-2-3-4, minsas-quality, visual-review, docs-3dviews). It builds on
`docs/tasks/VISUAL_REVIEW.md` and `docs/tasks/SAS_IMAGE_QUALITY.md` (same day) and does not repeat them. Every number
below was measured here, on the CPU host backend with one OpenMP thread, unless it says otherwise; the scripts were
small throw-away runs, and the ones that matter are now tests in `tests/python/test_project_audit.py` and
`tests/python/test_box_calibration_pipeline.py`. Nothing here ran on a GPU, on Metal, on hardware or on real data.

What failed or is still wrong comes first in each section. Status words: **fixed** (a test that failed before and
passes after), **xfail** (a strict expected failure with the measured numbers, not fixed), **reported** (no test).

## 1. Confirmed faults, worst first

### K. The calibration suite's K-texture result was wrong for a reason in the tool, and stays wrong for two reasons in the scene and the estimator (the one open "cause not found" of the day)

**Fixed by `sonar-s9mc` (2026-12-08; all three causes; the strict xfail is now a passing test with its bounds
unchanged).** Item 3: `simcal.calibrate_fls(..., k_shapes={i: nu})` (opt-in; unset it is bit-for-bit the old result,
`test_calibrate_fls_without_k_shapes_is_unchanged_bit_for_bit`) scales boundary `i`'s Rayleigh basis by
`k_clutter_fit.k_median_ratio(nu)`, the exact median of unit-mean K intensity over ln 2 (ours, from the K exceedance;
nu 2.5: 0.7834, -1.06 dB; the audit's -1.07 dB was 2 M draws), so only that boundary's offset moves, by +1.06 dB at
nu 2.5. `tools/run_box_calibration.py` refits with the shape its texture fit finds (no new simulation;
`--no-k-median-correction` keeps the old offset; a Rayleigh log, `k_shape: null`, is unchanged). Item 2: the hidden-K
acceptance scene now has the seabed as its only boundary item, and 10 pings 6 s apart (12 m of track each) instead of
6 pings 0.5 s apart: with 6 pings 1 m apart one world-fixed realisation of 10 m texture leaves +-2 to 4 dB ripple in
the median profile at 30 to 110 m (fit RMS 1.15 dB, measured), with 10 pings 12 m apart 0.32 dB. Measured on that
scene (seed 99, the test's run): texture band 72-200 m, `k_shape` 2.96 (95 % CI 2.62-3.47; truth 2.5), correlation
9.7 m (truth 10), correction +0.91 dB, bottom +3.68 dB before the correction and +4.59 dB after (truth +4.5), noise
42.08 dB (truth 42.0), fit RMS 0.32 dB (`test_hidden_k_texture_comes_back`). The Rayleigh run of the same file is
unchanged (bottom +4.49 dB, noise 41.98 dB, fit RMS 0.17 dB, no correction). What was not done: the scene with the
surface item kept still cannot be calibrated for texture (the surface dominates the band); the fit cannot separate a
Rayleigh surface from a K bottom where they overlap.
**The fitted shape was high by a systematic +0.2 to +0.7; fixed by `sonar-s9mc` (follow-on).** Cause, tested: the
texture band reaches rows where the bottom carries only 80 % of the profile, and Rayleigh noise added in amplitude
makes a row read as texture s tau + 1 - s (s the bottom's share), which looks less spiky (shape about nu / s^2;
derivation in `k_clutter_fit.nu_from_log_variance_mixed`, ours). Controlled synthetic (shape 2.5, 6 pings, 3 seeds,
measured): uncorrected log / moment estimates 2.61 / 2.58 at s 1, 3.06 / 2.87 at 0.95, 3.56 / 3.21 at 0.9, 4.78 / 4.10 at
0.8 (nu / s^2: 2.77, 3.09, 3.91); with the row shares 2.61-2.65. The hidden-K scene, seeds 99, 1, 2, 3, 4 (measured):

| band (share >=) | uncorrected | corrected with each row's share | band |
| --- | --- | --- | --- |
| 0.8 | 2.96, 3.20, 3.03, 2.87, 2.73 (mean 2.96) | 2.53, 2.73, 2.58, 2.43, 2.30 (mean 2.51) | 72-200 m |
| 0.9 | 2.81, 3.06, 2.87, 2.78, 2.58 (mean 2.82) | 2.52, 2.75, 2.57, 2.48, 2.29 (mean 2.52) | 74-178 m |
| 0.95 | 2.71, 2.93, 2.80, 2.72, 2.51 (mean 2.73) | 2.51, 2.72, 2.59, 2.52, 2.31 (mean 2.53) | 78-160 m |

(truth 2.5). `tools/run_box_calibration.py` now passes each row's fitted share to the texture fit (`row_share`): the
summary's `k_shape` is the corrected value and `k_shape_uncorrected` the old one. The 95 % interval is a block
bootstrap over tiles four texture correlation lengths wide, all pings together (before: over pings and bearing blocks,
which treated pings sharing one texture as independent; seed 99: 2.62-3.47 around 2.96). `test_hidden_k_texture_comes_back`
runs all five seeds and asks for the interval to cover 2.5 and the shape within 0.5 of it (tightened from [1.8, 3.5]);
a Rayleigh log is still reported as Rayleigh. **Worse:** the larger median correction that follows the lower shape
moves the bottom from +4.43 to +4.63 dB (uncorrected shape) to +4.57 to +4.80 dB (seeds 99, 1, 2, 3, 4: 4.73, 4.57,
4.74, 4.75, 4.80; truth 4.5), still inside the 0.6 dB bound; intervals 2.23-2.93, 2.42-3.04, 2.39-2.84, 2.26-2.60,
2.11-2.59 all cover 2.5.

Finding of cal-1-2-3 (`sonar-4g8b`): a simulated FLS log with a K-distributed seabed (`k_shape` 2.5, correlation
10 m) came back from `tools/run_box_calibration.py` as `k_shape` 11.5 and the bottom +6.1 dB for a truth of +4.5 dB.
The cause is three things, in this order of size; none is in the simulator's K texture.

1. **Tool fault (fixed).** `stage_boundaries` fitted the texture over the range span from the first to the last
   profile bin where the bottom's model share is at least 0.8. In the hidden-K run the share is 0.95 in the first bin
   (26.1 m), then 0.4 % to 74 % from 28 to 41 m (the Rayleigh surface item dominates there), then 0.88 to 0.996 from
   43.8 to 54.9 m. The span 26 to 55 m was fitted, mostly surface: `k_shape` 11.5. Now `texture_rows` takes the
   longest contiguous run of qualifying bins (43 to 56 m): `k_shape` 7.1. Test:
   `test_texture_rows_take_the_longest_run_where_the_first_boundary_dominates`. Severity: silent wrong result.
   Shipped results affected: none (the tool is new); any `--export-safe` override written before the fix.
2. **Scene choice (reported).** In that scene (`fls_120k_transit` at 45 m of water, sonar at 20 m, free field) the
   Rayleigh surface item is 4 to 8 dB above the bottom at every range but the 12 m just past the bottom's first
   arrival (measured: mean power of the bottom-only run over the both-items run, per 10 m band: -7.9, -3.5, -0.1,
   -14.2, ..., -7.0 dB from 25 to 285 m). In that band the estimator on the bottom alone gives 6.0 to 7.3 (12 m bands
   at 43 to 68 m), against 1.7 to 3.6 on 12 m bands where the level is smooth (70 to 212 m) and 2.1 to 3.5 on wide
   bands. With the surface item removed from the same test (a scratch copy), the pipeline returns `k_shape` **2.71**,
   correlation 8.9 m (truth 10), noise 42.3 dB (truth 42.0): the simulator's K texture is right where the bottom
   dominates. Marginal check of `python/gpusonar/sim/reverb.py` `WorldTexture` on 200 000 points: mean 0.9998, variance 0.401
   (expected 0.400), Var(ln tau) 0.488 (expected 0.490).
3. **Estimator bias (reported; the remaining offset).** Without the surface item the bottom comes back at +3.3 dB
   (truth +4.5): -1.2 dB. `simcal.calibrate_fls` compares the median over bearings of the observed intensity with
   Rayleigh bases. The median of K intensity of shape 2.5 is 1.07 dB below that of Rayleigh intensity of the same mean
   (2 000 000 draws, ours), so a K seabed is read low by about that much. The +1.6 dB of the original run is the
   realisation, not a bias: the bottom-only K run over the bottom-only Rayleigh run with the same seed is +2.2 to
   +3.5 dB at 35 to 55 m (a bright texture patch in the only band the bottom dominates) and -1.5 to +0.9 dB elsewhere.
   Fix (not made: it moves calibration outputs): when the texture fit gives a shape, divide the observed median by
   the K median-to-mean ratio, or simulate the bases with the fitted `k_shape` and refit. Every `calibrate_fls` run on
   a heavy-tailed seabed carries this bias, including the open-data calibrations of D-313 if their beds were K
   (suspected, not checked).
4. Also fixed: `k_clutter_fit.detrend` raised a broadcast `ValueError` on frames with fewer than `2 detrend_rows + 1`
   rows (`np.convolve(mode="same")` returns the longer length). Test:
   `test_detrend_takes_frames_shorter_than_its_window`.

(As written on the day of the audit:) The strict xfail `test_hidden_k_texture_comes_back` stays, its reason updated
with these numbers. To make it pass: a scene where the bottom dominates over many correlation lengths, and item 3.
Both were done by `sonar-s9mc` (top of this item).

### A1. A non-finite scatterer or platform pose wrote NaN into every channel without a word (fixed in Python; C++ guard fixed, sonar-6u7a)

`Scene().add_points([[nan, 250, 0]])` or a NaN pose gave a `flank_32` record with a NaN in sample 0 of each of the 32
channels; an infinite position the same. Cause: the synthesis kernel's window
(`libs/sim/include/sonar/sim/synth_kernel.hpp` lines 137 to 143) passes NaN through `if (n_last < n_first) return;`,
and line 233 casts NaN to `std::int64_t` (undefined behaviour). Fixed: `Scene.add_points` refuses non-finite
positions, velocities and amplitudes, and `simulate_ping` a non-finite pose
(`python/gpusonar/sim/scene.py`, `python/gpusonar/sim/simulator.py`). All 132 shipped scenarios build finite scenes
(checked), so no result moves. Tests: `test_a_non_finite_scatterer_is_refused`, `test_a_non_finite_pose_is_refused`.
C++ guard (fixed, sonar-6u7a): `sim::synthesize` refuses a non-finite path position, velocity, acceleration or
amplitude, receiver position, velocity, lever arm or clock, and transmitter or time by name before any backend runs
(`libs/sim/src/synth.cpp`; O(paths + channels), nothing in the kernels' loops), and every copy of the kernel skips a
pair whose arrival times are not finite before the window is cast to an integer: the host kernel (both pulse kinds,
`synth_kernel.hpp`), its AVX2 form (`libs/sim/src/synth.cpp`), the CUDA stage A (`synth_tiled.hpp`) and Metal
(`libs/sim/src/synth_metal.metal`). Finite input is unchanged to the bit (the guard only adds a branch that finite
times never take). GoogleTest: `Synth.NonFiniteInputIsRefusedBeforeTheKernels`,
`Synth.KernelsSkipAPairWhoseArrivalIsNotFinite`. CUDA and Metal were not compiled here (no GPU, no Apple host): the
Metal source is checked by `tests/python/test_metal_backend.py`, the CUDA build by the GPU suite.

### A2. `synthesis.exact_ray_doppler: true` turned the per-path target aspect and shadows off without a word (fixed, `sonar-rwcl`)

A static 2 m mesh plate at 80 m in the `image_source` tier: echo energy -41.22 dB with the default synthesis, -60.55 dB
with `exact_ray_doppler: true`, and the second record equals the record of `per_path_targets: false, per_path_shadows:
false` to the bit. `simulate_ping` sets `per_path = (... and not exact_ray_doppler and not tbufs ...)`. The same holds
for target pose ticks (RTSIM-1). Not a wrong default (the option is opt-in and no shipped scenario combines it with a
mesh or occluder: the three example scenes that use it are points), but a silent wrong result for a user who combines
them. The audit added a `RuntimeWarning`, behaviour unchanged.
**Fixed in `sonar-rwcl`:** the per-path treatment now runs with both, on every tier where it applies (`image_source`,
`sediment`, `eigenray`, `eigenray3d`, `refracted`): every pairing call takes the exact ray-triad velocity of its own two
legs, and a pose-ticked scatterer's retarded hit time and acceleration (D-377) are carried onto each of its kept pairs by
the pair's indices (`perpath.kept_pairs`, `per_path_two_way(..., with_rows=True)`, `simulator._retarded_shift`). The
warning is gone; nothing is refused. The static plate with `exact_ray_doppler: true` now gives the default record's
energy (within 0.001 dB). Tests: `test_project_audit.py::test_exact_ray_doppler_keeps_the_per_path_aspect` (it checked
the warning before), and in `test_per_path_targets.py` the plate on `image_source` and `refracted`, each pair's
two-way path-length rate against the analytic rate of its unfolded legs, the plate with a still and with a moving
pose-ticked point (the moving one equal to the plate plus the ticked point alone, which takes D-377's branch). Still
open: a rigid target's per-pair aspect is evaluated at the scene's pose for the ping, not at the pose buffer's (a
buffer moves scatterers, not an aspect model). The cross-ping ghosts now take the per-path aspect and shadows under
the ping's keys too (they kept the straight line before), but without `exact_ray_doppler` or pose ticks, as before.

### A3. A directory of per-board `.wav` files was read in plain sorted order (fixed)

`trial_ingest.read_daq(<directory>)` sorted file names as strings, so `board10` to `board12` were read between
`board1` and `board2` and their channels moved silently. Natural order now. Test:
`test_a_directory_of_board_files_is_read_in_natural_order`. Affected: CAL-2 ingests of more than nine unpadded board
files (new code; nothing shipped).

### A4. MVDR detects every strong echo at many bearings (fixed, `sonar-gw0o`)

On the `test_live.py` scene (two 10 dB points at 250 m and 320 m, `flank_32`, six pings), `beamformer: mvdr` gives 96
to 103 detections and 16 to 18 tracks against 12 detections and 2 tracks for backprojection and farfield, at noise
rms 1e-5 and 3e-3; at 1e-2 all three give 12. The extra detections sit at the targets' ranges across the fan
(ping 0: 11 detections at 249 to 257 m from -23.9 to +39 degrees at 13 to 16 dB, the true one at 35.9 dB). Both
engines agree exactly, so it is the method: the detector's sidelobe margin (`cfar.sidelobe_margin_db`) models the
conventional pattern, not MVDR's data-dependent one. Opt-in beamformer; no shipped deployment uses it (not checked
for every file).

**Fix (`sonar-gw0o`).** The suspected cause was not the cause. A rect-window farfield map passes the detector's
sidelobe rule with 2 detections a ping, and MVDR with its weights forced to the conventional ones (loading 1e6) gave
49 in the first ping (noise 1e-5): the faults were in the MVDR beamformer, two of them. (1) Brick-wall sub-bands: the
beam's gain stepped from sub-band to sub-band, a staircase periodic in frequency with the sub-band width (4 kHz / 32 =
125 Hz), which puts ghost echoes every c / (2 x 125 Hz) = 6 m in range (the 1e-5 detections were at 240, 247, 253, 259,
265 m along the target's beam). Neighbouring sub-bands now share the bins between their centres with cos^2 / sin^2
weights (`mvdr_subband_weights`, both engines' beamformer, NumPy reference, batched host, CUDA and Metal kernels).
(2) About 175 snapshots per sub-band for a 32 x 32 covariance: weights fitted to its noise scatter had random
sidelobes some 20 dB below the beam (the 3e-3 detections across the fan). The loading is now at least 10 times each
sub-band's noise floor (the mean of the smaller half of the eigenvalues of its covariance over the record;
`MvdrOptions::noise_loading`). Before -> after, six pings, both engines equal: noise 1e-5 103 -> 25 detections, 16 -> 4
tracks; noise 3e-3 96 -> 12 detections, 18 -> 2 tracks (backprojection and farfield 12 and 2 at both).
**Second step (`sonar-gw0o`).** With (1) and (2) alone, at 1e-5 (echoes 85 dB above the noise) each target was still
detected at the other's bearing: 25 detections and 4 tracks. Cause: signal self-nulling. A strong echo in other blocks'
training data close to a beam's look direction is partly nulled by that beam; its weights grow and its sidelobes rose to
the echo's own level (ping 2: beam -12 deg passed the target at 5 deg 1.4 dB above that target's own beam). Remedies
tried (NumPy, six pings, noise 1e-5, detections / tracks): loading 0.03 to 0.3, block 512, guard 3, 16 or 64 sub-bands:
24 to 25 / 4 (no change); leaving strong blocks out of the training: 69 to 91 / 11 to 14 (worse); first-derivative
constraint: 24 / 4; three-point mainlobe constraint: 32 / 6; white-noise-gain limit 3 dB (1 dB): 14 / 2 (13 / 2); the
adaptive sidelobe rule alone: 14 / 2. Settled: (3) a white-noise-gain limit, each beam's noise gain n_el |w|^2 at most
3 dB above the conventional beam's by the least extra loading that meets it (`mvdr_wng_limit`), and (4) the detector's
sidelobe rule also takes the adaptive weights' own response, per sub-band and range block, to the stronger echo's
bearing (`MvdrWeights::response`, both engines). After, both engines equal: 12 detections and 2 tracks at both noise
levels, both targets within 3 m and 1.5 deg on every ping; jammer case 22.6 dB against conventional 7.5 dB (15.1 dB),
white noise 22.8 dB against 22.8 dB.
Held by `tests/python/test_beamform_cpp.py` (test_mvdr_chain_reports_the_two_targets_about_as_often_as_backprojection: exactly 12 and 2).

### A5. A record whose sample rate is NaN broke the chain's derive step with an unrelated error (fixed, sonar-6u7a)

The Python engine fails with `json.JSONDecodeError` (libs/live `derive.cpp` writes `"sample_rate": nan`, which is not
JSON); the C++ engine with "FFT size is too large". A sound speed of 0 or NaN is refused by name in both. The record
validator (`gpusonar.validate`) does flag NaN sample rate, sound speed, start time, centre frequency, pose and lever
arms, but neither chain runs it on its input. Strict xfail:
`test_both_live_engines_refuse_a_record_without_a_sample_rate_by_name`. Fix: check `sample_rate`, `start_time`,
`center_frequency` in `derive` (both engines), and write non-finite numbers as `null` in derive's JSON as
`chain.cpp` already does.

Fixed (sonar-6u7a): libs/live `check_record` (`libs/live/include/sonar/live/derive.hpp`) refuses by name a sample rate
that is not finite or not above 0, a non-finite start time, centre frequency (or a negative one), pulse start or stop
frequency or duration; `sonar_facts` calls it and also refuses an infinite sound speed. Both engines call it on every
ping at their input (`LiveChain::process`; `live.py` `LiveChain.process` through `core.live_check_record`), so the
message is the same (`derive: the record's sample rate (samples.sample_rate) is nan: a finite number of Hz above 0`).
Derive's JSON writes a non-finite number `null`. The full validator (`gpusonar.validate`) is not run: it reads every
sample and refuses records the chain takes today (no `metadata.boards`). The strict xfail is now a passing test.

### A6. Two tests have failed since D-379 wherever Bellhop is built (fixed)

`tests/python/test_sim_engine_record.py::test_the_eigenray_tier_names_bellhop[cpp]` and `[numpy]` run only where a
Bellhop program is found, which the CMake build now provides (`python/gpusonar/_bin`). D-379 made `paths: own` the
default of an eigenray scenario without `paths`, and the tests still expected the engine note `bellhop`: they failed
with `{'eigenrays': 'own_numpy'}`. D-379 had no full GPU suite, so the next one would have shown them. The test now
asks for `paths: bellhop` by name (what it is named for) and checks that the default names `own_<engine>`. Other
tests that might expect Bellhop by default were searched for by name (none found); the Bellhop-dependent files were
not all run here.

### B1. A scenario's keys were not checked; the K-texture keys were documented under names the code does not read (fixed, sonar-6u7a)

`docs/CONFIGURATION.md` named the reverberation item's texture keys `texture_corr_m` and `texture_tau_s` with
defaults 15 / 20 / 25 m and null / 4 / 12 s. The code reads `correlation_length_m` and `decorrelation_time_s`
(`python/gpusonar/sim/reverb.py`), with defaults max(5 m seabed or volume, 15 m surface, twice the resolution cell) and static /
max(1, 0.73 U) s or 5 s for a surface, on a B-spline time lattice, not AR(1). A file written from the document ran
with the defaults: a reverberation item's unknown keys, and a scenario's unknown top-level keys (`recevier:`), are
not refused (the live chain refuses unknown keys since `sonar-6hf`). Fixed: the document's row. Strict xfail:
`test_a_scenario_refuses_keys_it_does_not_read`. Also: D-371's text says `fls_120k_cluttered_seabed` was given
`texture_corr_m: 12.0`; its file carries only `k_shape: 3.0` (`configs/scenarios/fls_120k_cluttered_seabed.yaml`
line 33), so it runs at the default length. D-371 is append-only: a new entry should say so.

Fixed (sonar-6u7a): one table of the known keys, `python/gpusonar/config_keys.py`, refuses an unknown key at any level
of a scenario or sonar file with its path and the nearest known key; `docs/CONFIGURATION.md` "How keys are checked"
says where it runs, which sections are free-form or checked by their own readers, and how to add a key. Every shipped
scenario and sonar passes; a test fails a declared key that no code reads and a documented scenario key the table does
not declare. The strict xfail is now a passing test.

### B2. The refracted tier's per-path mesh aspect cannot be switched on (fixed: wired as `synthesis.per_path_refracted` in wave 9, the default since `sonar-rwcl`)

`perpath.applies(..., refracted=True)` is the only way in, and nothing in `python/gpusonar` calls it with
`refracted=True` (`simulator.py` line 400 calls `perpath.applies(provider, scene)`). Its tests call the module
directly. Not a wrong result; a feature that exists only in tests.

### B3. Small tool faults (reported)

- `tools/validate_real_sidecar.py --sidecar <file with a YAML syntax error>` ends in a `yaml.parser.ParserError`
  traceback (exit 1) instead of its named `sidecar_unreadable` error; a list, a missing file and a sidecar without a
  recording are named properly. **Fixed (`sonar-s9mc`):** now `sidecar_unreadable` with "YAML syntax
  error at line L, column C: <what the parser found>", no path (`test_a_yaml_syntax_error_is_named_not_a_traceback`).
- `tools/hfm_reseed_study.py --scene flank_target_1km` reports re-seed differences of 0 for every interval without
  saying that the scene's pulse is LFM (`flank_32`), where the interval does not apply. On an HFM pulse the interval
  does act (relative differences 8.6e-8 between intervals 1 and 4 to 16 on `flank_long_range`).
- `tools/channel_validation.py --synthetic` did not finish in 10 minutes on one core (killed by the time limit; no
  crash).

## 2. Suspected, not confirmed

1. **The open-data FLS calibrations (D-313) read heavy-tailed beds low** by the K median bias of item K.3 (about 1 dB
   at shape 2.5, more for spikier beds). Confirm: fit the K shape of each calibrated data set's frames
   (`k_clutter_fit`) and recompute the offsets with the median corrected. **Checked as far as the committed files allow (`sonar-s9mc`); not
   confirmed.** No K shape, scintillation index or frame statistic of the Oculus or ARIS beds is recorded in
   `docs/calibration/open_fls_multifreq_oculus_aris.json`, and the frames are not here, so the shape of those beds is
   unknown. What the files do fix is the direction: all eight Oculus logs are relative-level fits; six hold the
   Lambert bed (offset 0.0) and move the noise, so a K bed of shape nu would leave the bed offset at 0 and lower
   `noise_level_db_rel` (and `recommended_overrides` `ambient_noise.level_db`) by 10 log10(1 / k_median_ratio(nu)):
   2.44 dB at nu 1, 1.06 at 2.5, 0.55 at 5, 0.28 at 10, 0.09 at 30 (ours). The two logs where the Lambert bed was
   dropped (`125519`, `141252`: the Chapman-Harris surface held) and `133506` (noise held, surface unconstrained at
   5.3 %) would move only if the surface were K. The InSAS flat-sediment scintillation index 1.132
   (`open_sas_insas_picmus.json`) read as K gives nu 15.1 and 0.19 dB, but that is a different sonar and seabed and
   its calibration (`calibrate_sas_image`) is not a median fit. To confirm: run `k_clutter_fit.fit_k_clutter_texture`
   on each Oculus log's frames and `calibrate_fls(..., k_shapes={0: nu})` (needs the data sets). The hydrophone and
   EK80 fits (`calibrate_hydrophones`) also use a median and would carry the same kind of bias on a K bed: not
   examined.
2. **The buried-point SAS image is "too coherent" because the coarse quadtree cells are fixed-phase points**, not
   because of a sign or conjugation error. Read: the band-centre phase of a delay bin,
   `exp(-i w0 (t - t_b))` (`python/gpusonar/sim/penetration.py` `point_rays`), has the sign of the kernel's carrier phase
   `exp(-2 pi i f_c tau)` (`python/gpusonar/sim/waveform.py` line 219), and the bins average to J&R (15.14) over seeds (its test).
   What is wrong is the model's (a): a cell of side s (half a water wavelength at the finest level, doubling every
   `refine` sides away) keeps one complex deviate for every ping, whereas a real patch of that size decorrelates when
   the incidence direction turns by about lambda / (2 s). Cells several wavelengths across are therefore coherent over
   the whole synthetic aperture, which widens the wavenumber support and sharpens the image (0.118 m against 0.148 m
   for an ideal point, SIM-6's own measurement). Confirm: key each cell's deviate also by its incidence direction
   quantised at lambda / (2 s) and remeasure the width; it should rise towards D / 2.
3. **The specular-only mesh is a missing term, not a phase error** (`docs/tasks/SAS_IMAGE_QUALITY.md` item 2 measured
   it). Not re-examined here.
4. **`coded` transmit with a sampled (`Arbitrary`) waveform skips the per-beam loop** (`simulate_ping`: the sampled
   branch is taken before the coded loop). Not built: `transmit_beams` gives every coded beam an analytic sweep, so the
   case may be unreachable. Confirm: a coded schedule on a sonar whose base waveform is sampled.
5. **The ship-signature `machinery.harmonics_db` mapping form ignores `phases_deg`** (`python/gpusonar/sim/sources.py`: the mapping
   branch draws every phase at random; the list branch reads them). Confirm: a test with both forms and fixed phases.

## 3. Tests that cannot fail, or cannot see what they are named for

Worst first. Scan: an AST pass over `tests/python` for tests without an assertion, self-comparisons and wide
tolerances, then reading.

1. **Every "NumPy against C++ simulator" record test compares one echo kernel with itself for analytic pulses.** With
   `engine="numpy"` the paths, pairing and reverberation run in NumPy, but the echoes of an LFM, HFM or CW pulse are
   still synthesised by `core.synthesize_into` (only a sampled pulse has the NumPy kernel `python/gpusonar/sim/waveform.py`). So
   `test_sim_engine_record.py`, `test_equivalence_scenes.py` and the engine comparisons in `test_mesh_targets.py`,
   `test_multipath_scenes.py`, `test_deep12_scenes.py` and others cannot detect a fault in the analytic kernel. The
   kernel is held by physical tests instead (echo level, `test_source_level.py`).
2. **`test_calibration_json_consistency.py::test_document_ks_percent_equals_json` is a non-strict xfail**: if the
   document is corrected it passes silently (XPASS), and its reason ("being reworded by another package") is stale;
   it still xfails today. **Fixed (`sonar-s9mc`):** the document now prints `-56 %` (the JSON's -55.53 % to the precision
   printed) and the test is a normal one.
3. **`test_head_wave.py::test_geometry_level_and_validity` restates the implementation's amplitude formula** (rel
   1e-13); the only outside check of the head wave's level is the SPARC comparison, which runs only with
   `GPUSONAR_SLOW_ORACLES=1`.
4. **The box-calibration tests use the same simulator for the hidden truth and the bases** (they say so): model error
   cannot show. The Rayleigh test passed while the K one exposed a tool fault: a K-free calibration test cannot see
   texture handling.
5. **The data-set tests (`GPUSONAR_PICMUS_DIR`, `GPUSONAR_UACR_DIR`, `GPUSONAR_SMARTOCEAN`, `GPUSONAR_WATERMARK_DIR`,
   `GPUSONAR_NVUS_DIR`) skip in every suite run**: none of these variables is set by `tools/gpu_job.sh` (only
   `GPUSONAR_NVUS_DIR` appears in a job script). The calibration figures are held only by
   `test_calibration_json_consistency.py`, which compares documents with committed JSON, not with data.
6. **Engine-parity tests of the live chain cover options, not methods' validity**: this audit's 16 option sets were
   equal in both engines (section 5), including MVDR, which is wrong in the same way in both (A4).
7. **`test_project_audit.py::test_exact_ray_doppler_says_that_it_turns_the_per_path_aspect_off`** (this audit) checked a
   warning, not physics. Replaced in `sonar-rwcl` by `test_exact_ray_doppler_keeps_the_per_path_aspect`, which checks the
   level.
8. Wide tolerances that are derived and adequate, listed so nobody re-scans them: `test_basin.py` line 108
   (rel = 6 / sqrt(n) + 0.01), `test_noise_statistics.py` line 140 (a third moment), `test_elevation.py` line 747 (abs
   in radians times 1000), `test_scene_targets.py` line 62 (rel = 1 / kr). `test_metocean_feeds.py` line 46 compares a
   value with itself on purpose (a NaN check).

Fewer than 15 are listed: the suite's assertions are generally specific (new tests of the day: 84, 48, 42, 30 and 22
assertions with at most 2 weak ones each), and only six test functions without any assertion were found, all of
them raising checks or opt-in studies. Pins moved many times were not looked for.

## 4. Missing work, ranked by value against cost

Items already listed in `docs/STATUS.md`, `docs/FUTURE_WORK.md` or `docs/tasks/AGENT_EXECUTION_PLAYBOOK.md` are left
out (SAS autofocus LIVE-4, refracted fusion LIVE-1, multipath association LIVE-2, platform bring-up PLAT-1..3, the
realism items of the two reviews of the day, Del Grosso and the other SIM-7 sources, real-time host follow-ups).

| rank | work | why | size |
| --- | --- | --- | --- |
| 1 | Refuse unknown scenario keys (per section, nearest-key message, as the live chain does) | B1: a misspelt or documented-but-unread key runs with the default | 1 to 2 days; a strict mode first, then default |
| 2 | Run the record validator at every chain input and in trial ingest; refuse non-finite metadata by name in `derive` (both engines); NaN guard in the three synthesis kernels | A1, A5: corrupt metadata gives NaN records or unrelated errors | 1 day plus a GPU job |
| 3 | ~~K-aware FLS calibration~~ done (`sonar-s9mc`): median correction for the fitted shape (opt-in in `calibrate_fls`, applied by the box runner when the texture fit finds K); still open: separating a Rayleigh surface from a K bottom where both overlap | item K: -1.06 dB at shape 2.5 | done; the overlap 1 to 2 days |
| 4 | A NumPy reference of the analytic echo kernel in the engine-parity tests | section 3 item 1: no independent check of the kernel every scene uses | 2 days |
| 5 | MVDR-aware sidelobe veto and loading tied to the noise floor: done (`sonar-gw0o`) | A4: was 8 times the detections; now equal to backprojection | done |
| 6 | Per-path treatment for `exact_ray_doppler` and pose-ticked targets (or refusal) | A2; done in `sonar-rwcl` | 2 days |
| 7 | Wire the refracted per-path aspect into `simulate_ping` behind an option | B2; done in wave 9, the default since `sonar-rwcl` | 1 day |
| 8 | Cell deviates that decorrelate with incidence angle in the rough-penetration model | section 2 item 2: buried targets too sharp in SAS | 3 to 5 days, both engines |
| 9 | Bearings-only target motion analysis (passive ranging from own-ship manoeuvre) for the passive flank tracks | no passive range estimate exists in `python/gpusonar` or `libs/live` (no TMA code found) | 1 to 2 weeks |
| 10 | Track-before-detect or multi-ping integration for the 12 km weak-target case | none in the code; the 12 km design point lives on single-ping SNR | 2 weeks |
| 11 | Sanitiser and fuzz runs of the C++ readers and options parsers (ASan, UBSan, a fuzzer on `RecordReader`, `options.cpp`, the UDP source) | none found; A1's undefined cast is the kind they catch | 3 days to set up |
| 12 | Line coverage of the Python package and the C++ libraries in the GPU job | none reported; would show what the 5 400 tests do not reach | 1 day |
| 13 | Continuous integration outside the owner's GPU job (no CI configuration in the tree) | every check depends on one manual job | 1 to 2 days |
| 14 | A sonar-equation warning inside the array's near field | the unfocused SAS broadside gain at 40 m is 10.8 dB below the far-field equation (section 5) | half a day |
| 15 | Heavy-tail clutter models beyond K for the detector and coverage (Weibull, K plus noise) | only K exists (no Weibull in docs or code) | 1 week |
| 16 | Change detection between repeat SAS passes (coherent and incoherent) | the SAS chain images one pass only (none found) | 2 weeks |
| 17 | A record-level round trip of every metadata field between the Python and C++ writers and readers | `test_record.py` checks samples, ids and lever arms; `navigation.ins`, calibration offsets and `extra_json` blocks were not seen in a round-trip test | 1 day |
| 18 | Doppler-sensitive CW waveforms and a CW Doppler processing path in the long-range chain | none found beside the HFM/LFM sweep bank | 1 to 2 weeks |
| 19 | A packaged install (wheel or conda) of the Python module with the C++ extension | only in-tree builds and Nix | 3 days |
| 20 | Multistatic geometry in the live chain (the simulator has bistatic reverberation) | the chain assumes a co-located projector | 2 weeks |

## 5. What was covered, and what was not

Covered, with what was run:

- **Engine parity of the simulator** (NumPy against C++, one ping, records compared): 14 combinations;
  `fls_120k_transit` as shipped, with a K texture, K in free field with a still platform, per-path off with a rolled
  platform, an HFM pulse, `exact_ray_doppler` with a rolled platform, a mesh with `diffuse` in free field;
  `sas_auv_thermocline` (refracted); `buried_cylinder` with `penetration` fluid, rough at the point and rough at the
  entry; `flank_sst_spread` (time spread); `flank_target_1km` (eigenray, own paths); `flank_passive_moving_ships`. All
  agree to float32: largest relative difference 4.0e-7, mean-square power ratios 0.0000 dB. Each option was checked to
  change the record (K: 5.4 % rms; HFM: 143 %), except the two rough-penetration runs, which equal the fluid run
  to the bit: `buried_cylinder`'s first ping sees its target above the critical angle, where `rough` adds nothing, so
  the rough engines were not exercised by this run.
- **Engine parity of the live chain** (Python against C++, the `test_live.py` scene, six pings, detections and tracks
  compared): 16 option sets (`noise_model: map`, per-scale budgets with a hull, `cell_statistic` mean and peak,
  `integrate_cells`, `search_factor` with `merge_m`, `range_estimate: centroid`, `background: smallest_of` with
  `tail_span_m`, `hull_span_m`, MVDR, farfield, JPDA with `bearing_sigma_snr`, `sweep_bank`, `look: port`,
  `range_doppler: ownship`, and the base), 11 of them at two noise levels: all equal.
- **Sonar equation against the simulator** (`SonarEquation.from_sonar` against a simulated 0 dB point, matched filter,
  broadside sum, noise at the echo's samples): `flank_long_range` CW 20 ms 3.04 / 3.02 dB, LFM 100 ms rectangular
  9.82 / 10.01 dB, its 2 s HFM 22.54 / 23.02 dB (the 0.1 taper); `fls_120k` 70.51 / 70.90 dB; `sas_minsas120` at
  1500 m 21.49 / 22.14 dB, and at 40 m 74.30 / 85.10 dB because an unfocused sum is inside L^2 / lambda (250 m): not a
  fault of either, a limit of the equation (missing-work item 14). Echo level on axis equal to 0.01 dB; per-channel
  noise 3 dB above NL + 10 log fs in all three, as the peak-envelope convention requires.
- **Numerical edges**: empty scene, a point at the array (zero range), at 1 mm, beyond the window, at both window
  edges, end-fire, NaN and infinite positions, NaN pose (A1). A point at zero range is in the window because the
  2 s pulse is (not a fault).
- **Metadata the chain trusts**: sound speed 0, NaN and 1400 m/s, sample rate NaN, element position NaN (A5; NaN
  positions end in an SVD or "array axes" error, unrelated messages again).
- **Tools run** (quickest real invocation): `coverage_map.py --build flank_testauv_1x32` (ran), `hsb_host_check.py
  --json` (ran), `design_report.py --check` (exit 0), `validate_real_sidecar.py` on four bad sidecars (B3),
  `hfm_reseed_study.py` (B3), `channel_validation.py --synthetic` (B3); `--help` of eight more.
- **Option interactions read in `simulate_ping`**: per-path gating (A2), coded transmit branches (section 2 item 4).
- **Units and conventions spot-checked**: degree keys read in `python/gpusonar/sim/sources.py`, `python/gpusonar/sim/basin.py`, `python/gpusonar/sim/mesh_targets.py`
  (converted where used); absorption shares one function between the simulator and the equation.

Not looked at: CUDA and Metal backends (no GPU here); the Holoscan and Sensor Bridge paths; the FPGA side; the
Bellhop3D and KRAKEN oracle tiers beyond one eigenray scene; the passive tonal and DEMON chain beyond one parity
run; the SAS reconstruction chain (motion estimation, InSAS); `docs/RESULTS.md` numbers against their JSON; the
airborne SAR/ISAR module; the YAML number test; test pins that moved many times; float32 at 12 km in the CUDA kernel.
