# Architecture

How the pieces fit, where each runs, how the core acoustic and signal-processing algorithms work,
and how to inspect data at every boundary. Diagrams are generated from code and configuration by
`tools/architecture_diagrams.py` (nine PNGs under `docs/architecture/`) and checked against the
source tree by `tests/python/test_architecture.py` and `tests/python/test_software_diagrams.py`.

**Current through D-379 (swept against the tree 2026-12-04, `sonar-ho7w`, after D-344, `sonar-l9cf`, 2026-12-06 through D-363, and 2026-12-07 through D-379; D-380 to D-387 of 2026-12-08 are in the Since-line below).** Companion references: [`handoff/SOFTWARE.md`](handoff/SOFTWARE.md) for
every live-chain key, default and parity test; [`RECORD_FORMAT.md`](RECORD_FORMAT.md) for the on-disk
container; [`CONFIGURATION.md`](CONFIGURATION.md) for YAML and `key=value` options;
[`DEPLOYMENT.md`](DEPLOYMENT.md) for vehicle and Holoscan Sensor Bridge integration; and
[`PHYSICS_NOTES.md`](PHYSICS_NOTES.md) (Secs. 1–57) for derivations. Where any prose summary disagrees with the
tree, trust code and configs first, then `DECISIONS.md`, `STATUS.md` and `RESULTS.md`.

---

## Scope, limits and standing trade-offs first

- **Since 2026-12-04 (D-323 to D-422), worst first; details in `docs/STATUS.md`, "Read first (2026-12-07)" and "Read first (2026-12-04)":** (+1) D-422 (2026-12-11): the anchored boat dropping out of `fls_170k_transit` under the D-412 36 dB self-noise is a physical margin loss (echo about 8 dB over the floor at 405-420 m, CFAR needs about 12.6 dB); diagnosed on 10 pings, no code change. (+2) D-409 (2026-12-09, `sonar-ba7d`): merged opt-in small-craft & displacement hull meshes (`sim/hull_forms.py`, `configs/meshes/hull_forms.yaml`, `boat.hull_mesh`, `tools/hull_form_ts.py`; zero shipped scenes changed). (+1) D-408 (2026-12-09, `sonar-gb8x`): fixed rolled-array `record_profile: true` `+2911 dB` cliff by padding out-of-water cone rows in `imaging_profile.cpp` and flipped `imaging_profile.record_profile` default to `true` in both engines; added dual-engine `sound_speed` (`c_record`) to `ray_depth` / `ray_depth_arcs` / `profile_depth_sigma`; `propagation.kernel_speed` stays `source` pending 5 km caustic monotonicity. (0) D-407 (2026-12-09): Wave 10 batch merge of `refs2` (four reading notes), `tsrefs` (opt-in per-bounce SBR hull roughness), `convgpu` (C++/CUDA convolution seabed as SAS default; opt-in `static_scatterers: convolution`), `metal` (Metal passive/mesh/seabed-FFT kernels, host-emulated, never compiled on macOS), and `range` (record sound speed at array depth, moving 25 records <= 4 m); fixed `KERNEL_SPEED` `ContextVar` leak and `D-406` opt-out interaction; 6-shard GPU suite and 9 SAS scene-page redraws still owed. (-1) D-380 to D-387 (2026-12-08, all opt-in, no shipped record moved): the remote-box calibration suite does not yet recover a K seabed (strict xfail; `calibrate_fls` reads a K bed about 1.1 dB low, D-387); MVDR gives about 8 times the detections of backprojection on strong echoes (opt-in, D-387); scenario keys are not checked (strict xfail, D-387); the coded Mills-cross `up_down_chirp` gives 1.1 to 1.4 deg against a 0.4 deg aim (D-380); the SAS scenes are too sparse for speckle, 0.003 to 0.12 scatterers per cell (D-384); 45 scene pages and about 44 figures wait for a GPU redraw (D-385, D-386). Built: coded transmit and rough-penetration entry refinement (D-380), calibration tools (D-381), Del Grosso, head wave and `synthesis.per_path_refracted` (D-382), the real-time tick host (D-383), a diffuse mesh term (D-384), saved 3-D scene views (D-385), `docs/tasks/VISUAL_REVIEW.md` (D-386), `docs/tasks/PROJECT_AUDIT_2026_12.md` (D-387). (0) D-365 (`sonar-0amk`): ground-up 9-lesson animated sonar physics course (`docs/SONAR_FUNDAMENTALS.md`, `docs/explainers/sonar_physics_from_ground_up.html`) and 14-stage Simulator -> `PingRecord` -> `LiveChain` / Recon bit-by-bit pipeline steppers across Flank, FLS, and SAS/InSAS (`docs/explainers/*.html`). D-366 (`sonar-b19z`, `sonar-qxbw`, `sonar-ljvs`): both `SPARC`-found `refracted`-tier faults fixed and enabled by default (`n_caustic` cumulative KMAH phase `+178.9 -> -1.1 deg` vs `SPARC` and `95.9 %` vs Bellhop; parameter-free $A_3$ Pearcey / $A_2$ Airy duct regularisation `+15.9 -> +1.5 dB` vs `SPARC`, both `test_sparc_oracle.py` `xfail`s removed; `0.0000 dB` drift on all 13 shipped `refracted` scenes). D-367 (`sonar-c0gl`): 2-stage zero-atomic deterministic sample-tiled GPU echo synthesis (`CUDA` + `Metal`, `< 1e-6` vs atomic race order, native Mac timing `unconfirmed`) and `196.6x` C++20/OpenMP `mesh_targets` (`7499 -> 38.1 ms`, `2.7e-15` rel err), both enabled by default. D-368 (`sonar-yne9`, `sonar-ya2c`): `MotionOptions.nadir_blank_factor = 1.05` default (`23.5x–25.5x` wide-window surface-glint DPCA sway/heave error cut) and `multipath_suppression: auto` on `configs/chains/sas_auv_multipath.yaml` (`-9.2 to -26.0 dB` ghost suppression across 1-row SAS and 2-row InSAS, `100.6 %` free-field sharpness). D-369 (`sonar-7ub7`, `sonar-itzy`, `sonar-ef64`, `sonar-wntj`): `LiveChain` `sweep_bank` winning-hypothesis complex demodulation for 3-D `elevation` & `SBL` DOA plus `sidelobe_veto_db = 20.0` and `tone_ridge_veto_db = 12.0` across `Host`, `CUDA`, and `Metal`. D-370 (`sonar-vu4c`): `20x–97x` faster Ping-1 `ImagingProfile` (`5840 -> 59.9 ms` on `12.7 km` 3-row) and `Coverage` (`37513 -> 1737 ms` on 11 depths) cold-start across `Host`, `CUDA`, and `Metal`. D-371 (`sonar-v4ao`, `sonar-6fc`): world-frame compound K-distributed reverberation texture (`WorldTexture`, `KS < 0.03`) across `Host`, `CUDA`, and `Metal`, enabled (`k_shape: 3.0`) on `fls_120k_cluttered_seabed` (`1 -> 0` false movers). D-372 & D-373: step-by-step agent execution specifications across all 25 remaining non-wet-end open packages (`docs/tasks/AGENT_EXECUTION_PLAYBOOK.md`), including real-time tick-driven external simulation hosting with non-stop-and-hop maneuvering ownship & reflector kinematics (`RTSIM-1..4`, `docs/tasks/REALTIME_TICK_SIMULATION_HOST.md`) and the air-gapped remote-box real-data calibration & validation suite (`CAL-1..3`, `docs/tasks/REMOTE_BOX_CALIBRATION_SUITE.md`), alongside `SIM-1..7`, `LIVE-1..4`, `COMP-1..4`, and `PLAT-1..3`. D-374 (`sonar-3rnh`, `sonar-7iy`): opt-in multi-bounce (`< 0.05 dB` vs `ImageSourceProvider` across `2 H..8 H`) and separated-bistatic (`< 0.25 dB` reciprocity at `40 m`) 3-D relief reverberation plus batched `Bellhop3DProvider.batched_eigenrays` and `audit_canyon_tl_scaling()`. D-375 (`sonar-cct8`, `sonar-uc2c`): opt-in 3-D anisotropic/correlated `volume_model: spectral_3d` (`+15.01 dB` forward-vs-backscatter shift, `< 1e-13` reciprocal, `--volume-model` in `tools/fit_sediment.py`), `slope_average: book_1d`, J&R `(13.78)` `composite`/`combined` validity warnings, and Wagner `pi^(-1/2)` pin. D-376 (`sonar-xtqu`, `sonar-9le`, `sonar-64sm`): opt-in `dahl_1999_bistatic`, ultrasonic `bragg_capillary` (`whitecap_onset_m_s`), and `time_spread.slope_tail: two_scale` (`~1.89x` `SPACE'08` steep decay tail). D-377 (`sonar-jd3h`): non-stop-and-hop maneuvering ownship & reflector kinematics across C++20/CUDA/Metal/Python (`PoseRingBuffer`, 3-D Fermat ray-triad reflector Doppler, retarded target hit-time Taylor back-shift, and Stage A1 sub-ping `navigation.ins` synthesis; L4 CUDA gate `6b17380bee3e16bc21b1ee90` `331 passed, 0 failed`; native macOS Metal `unconfirmed`). D-378 (`sonar-wn94`): native C++20 coarse seafloor, sea-surface, forward time-spread acoustic laws and OpenMP `build_reverb_power` (`libs/sim/include/sonar/sim/acoustic_laws.hpp`, `< 7e-14` analytic / `8.7e-9` Kirchhoff spline / `1.04e-15` 3-D relief `ReverbPower` parity vs Python). D-379: `make_eigenray_provider` defaults omitted `propagation.paths` to `"own"` (`0 ULP` on all 132 shipped scenarios, zero runtime Bellhop requirement for ad-hoc 2-D `eigenray` callers; `paths: "bellhop"` keeps Fortran Bellhop) and `README.md`/overview stale-Bellhop sweep. (1) FLK-3 reads "partly met" (D-329): neither deployed build holds `false_alarms_per_ping <= 0.001` at the deep 12 km site (8.2e-3 and 7.5e-3 a ping over 6000 target-free pings each, D-328, `docs/tasks/AUDIT_MEASUREMENTS.md`), so `tools/design_report.py --check` exits 1; detection is held on every seed 61 to 65 on the deployed chain. Most of the cause is found (D-339): the beams' noise is not white across the band and the hull scale draws from too few looks; the opt-in `cfar.noise_model: map` lowers the rate (baseline 7.3e-3 -> 3.2e-3, sea-state-5 alternate 1.2e-2 -> 4.3e-3; with the budget at 2e-4, 6.7e-4 and 1.4e-3) but no configuration is shown to hold 1e-3 a ping at 95 %; `map` at a budget of 2e-4 is the long-range default since D-349 (the owner), and its 10 000-ping proof does not show 1e-3 either (9 and 6 false detections, one-sided 95 % bounds 1.6e-3 and 1.2e-3; the detector before gave 82 and 71 on the same pings); it costs 0.26 to 0.32 dB on every long-range margin. (2) The depth plan's reach is continuous coverage since D-336: the reach figures quoted before (4.90 -> 8.02 km, 9.07 km, "about 9 km at 13 m") were the farthest range held, a single lobe; the +5 dB class over the 100 m shelf on the shipped 3 x 32 is held continuously to 1.80 km at 33 m (`docs/handoff/EXAMPLES.md` section 13); the trade study's committed `reach_m` values are still of the old kind (`sonar-rjto`). (3) Metal has never been compiled: the HFM re-seed switch (D-335; Metal's default stays 4, D-338), the imaging correction for a depth profile (D-337) and the steered transmit line's cone (D-344) are written for Metal, not run, and an address-space qualifier may stop the existing Metal recon and live shaders compiling (`docs/METAL.md`, `sonar-8t4c`). Nix: two derivations were built on the development machine (`acoustics-toolbox`, `gpusonar-core`); the default package and `nix flake check` were not, and no `flake.lock` is committed (D-340). (4) bellhopcxx and bellhopcuda run multi-threaded moved chain results by up to 5 dB and are not repeatable (D-331, `docs/tasks/BELLHOP_PROGRAMS.md`); bellhopcxx now runs single-threaded by default, its results inferred, not re-measured (D-333, `sonar-n3qc`). Fortran Bellhop stays the default and the CMake build now builds it (`SONAR_BUILD_BELLHOP`, a separate GPL-3 program, never linked; D-333); the default Nix outputs carry it (D-334). (5) The opt-in `refracted` tier (curved paths through a depth-only profile, FLS and SAS, both simulator engines) and the opt-in imaging correction for that profile (FLS, SAS and the 3-D FLS, on host, CUDA and, written only, Metal; D-332, D-337) are incomplete: mesh targets are not put back, the 2-D FLS needs an assumed depth (`docs/tasks/FLS_REFRACTION.md`); SPARC, a wave-solution test oracle since D-343, shows an arrival after two caustic passages with the wrong sign (178.9 degrees from SPARC's) and a near-grazing group in a gradient duct 15.9 dB too loud (cause not traced); neither is fixed, both are strict expected failures in `tests/python/test_sparc_oracle.py`. (6) Simulator stage timers and record-preserving speed-ups (D-330): the echo kernel is untouched and is 93 % of a CUDA 12 km ping; the HFM re-seed interval, 8 by default on host and CUDA since D-338 (4 on Metal; 4 everywhere before, D-335), cuts it by a quarter to a third and moved every default HFM record there by up to 2.1e-7 of the peak; `synthesis.hfm_reseed_interval: 4` gives the earlier records. (7) Results regenerated at the bottom-centre projector (D-327) and the multipath depth term made continuous (D-326) moved the depth plan and the deployed depth sigmas. (8) The FLS scenes run a classic Mills cross (D-344): 24 scenes moved to the six `fls_*_cross` sonars and six were added (132 scenarios, 39 base sonars); the default beam makes the line-array records (host bit for bit in both engines but `metadata.array_id`, CUDA to its run-to-run rounding), so no default result moved; the echo kernel gained a steered line's cone (`line_directivity`); narrow steered beams are opt-in; every beam radiates the configured source level (ours: a quarter line would be about 12 dB lower); coded transmit is not built (`sonar-j530`). (9) Environment construction in Python, ambient noise by component, a ship's source level and wind and wave feeds are in, opt-in (D-342): the feeds have never run against the live services, ISO 17208-2 was not read, and the column and variable names are `unconfirmed`. D-345 (`sonar-l9cf`): the overview documents and diagrams were swept against the tree; no code, default or result moved. D-346 (`sonar-fbv4`): `docs/SYSTEM_SUMMARY.md` and `docs/SIMULATION_SETUP.md`, generated from the tree, list what is not equivalent across families and tiers (none fixed there; `sonar-kvjc`). D-347 (`sonar-z7v9`): every Mills cross offers a 20 and a 5 degree beam with its own source level; no default beam moved. D-348 (`sonar-7gmg`): one host-made HFM result regenerated (at most 5.1e-9 dB), the CUDA-made ones left; NDBC fetched live once, Open-Meteo refused every request (daily limit) then; it ran live on 2026-12-05 after a reader fix (`8baa5da`). D-349 (`sonar-942c`): the false-alarm fix is the long-range default and FLK-3 stays partly met; six trade-study cells and four sensitivity cells go from held to not held, and eight reach-chosen depth plans move. D-350 (`sonar-1b94`): our own 2-D eigenray tracer beside Bellhop, opt-in; 16 of 35 scenes are not within 0.1 dB of Bellhop and none is switched (the owner's gate: parity on every scene). D-351 (`sonar-kvjc`): the site's wind is on the sea surface by default and unsimulated site values are said; three acceptance tests are strict expected failures that pass with the flat surface, and one deep target can give two detections on the image_source tier. D-352 (`sonar-x1jp`): the 22 seabed-origin scenes are in the surface frame with water depths that are ours; records equal to 2.0e-7 of the peak. D-353 (`sonar-87rm`): the live chain can image through a sound-speed profile in both engines, off in every shipped file. D-354 (`sonar-sd4e`): CUDA gallery regenerated under D-349 to D-352 (520.2 s on L4; 4 image_source FLS scenes move under the default wind surface, all 10 D-352 scenes within 1e-4), D-351 record-level before -> after measured across all 30 wind scenes, 33 wind/refracted scene pages redrawn on CUDA, and 132 of 132 Mills-cross scenes pass. D-355 (`sonar-1b94`, `sonar-k1gh`): our own 2-D eigenray tracer reaches 35 of 35 parity gates (0 outside; `flank_env_summer_mud_60m` passes Bellhop and 99.33 % of closed-form clusters, `fjord_static_trial_2row` agrees with step-converged PyRAM within +0.29 to +0.40 dB), `Nx2D` slices 3-D `bathymetry` per bearing, and before -> after numbers are recorded for the 10 unconverged Bellhop scenes (`docs/tasks/BELLHOP_NBEAMS_STUDY.md`; `paths: own` stays opt-in). D-356 (`sonar-95wk`, `sonar-99lx`, `sonar-8t4c`): cgroup CPU quota awareness and fused SBL DOA cut the `a10g-large` gate 4900 -> 10 ms (`test_doa.py` 631 -> 9.5 s), 0-ULP AVX2 4-channel synthesis and vectorised rough-surface scattering cut `flank_static_trial_2row` 1081 -> 413 s and 2175 -> 823 s on L4, and four Metal shader defects are fixed (`docs/METAL.md`). D-357 (`sonar-5scv`): opt-in `cfar.cell_false_alarms_per_ping` and `cfar.hull_false_alarms_per_ping` prove `FLK-3 <= 1.0e-3` at one-sided 95 % over 10 000 pings on both builds (`cal_s350e7`: 4 and 3 in 10 000, bounds 9.15e-4 and 7.75e-4, at -0.106 dB vs D-349; default unchanged). D-358 (`sonar-lmxz`): opt-in `cfar.tail_span_m`, `time_spread.max_spacing`, `time_spread.coherence_length: dahl`, and `cfar.background: smallest_of` resolve the rough-surface tail 2nd detection and all three D-351 expected failures when opted in (`docs/PHYSICS_NOTES.md` Sec. 52; defaults unchanged). D-359 (`sonar-cqy6`): `LiveChain` `imaging_profile` runs device-resident on CUDA (`cuda_graph: true` supported) and Metal Unified Memory in both engines (`flank_12km_deep` C++ 241.23 -> 80.99 ms/ping, Python 640.05 -> 139.77 ms/ping on L4, `fls_120k_live_thermocline` C++ 77.83 -> 20.78 ms/ping; off in shipped files). D-360 (`sonar-5scv`, `sonar-lmxz`, `sonar-rjto`, `sonar-brpp`): owner-approved promotion of `cal_s350e7` + `tail_span_m: 60.0` to `LONG_RANGE_CFAR` (`FLK-3` now `"met"`, `tools/design_report.py --check` exits `0`, trade study regenerated with continuous reach on HF job `6b15c921dccc34da945b002d`, `-0.106 dB` and 4 main + 31 credit cells lost vs D-349), `cfar.background: smallest_of` on `flank_face_2x32`, and `time_spread.coherence_length: dahl` on `>= 170 kHz` FLS transit/traffic scenes (removing all three D-351 expected failures). D-361 (`sonar-1b94`, `sonar-k1gh`, `sonar-brpp`): all 35 `eigenray` scenarios switched to `propagation.paths: own` and converged `n_beams` set on the 10 unconverged scenes (`flank_12km_ocean_front` `8040` beams, 1 -> 2 ship tracks; Fortran Bellhop preserved in oracle tools). D-362 (`sonar-cqy6`, `sonar-brpp`): `chain.imaging_profile: {mode: scene}` enabled uniformly across all 23 shipped backprojection deployment files including 12 km builds (`< 5 ms` flat-profile fast path; `+12.9 ms/ping` L4 `cuda_graph`). D-363 (`sonar-20rn`): interactive 3-D and time-domain HTML physics explainers (`docs/explainers/*.html`) and `docs/PHYSICS_NOTES.md` Secs. 53-56. D-364 (`sonar-fhbv`): unified `flank` naming and `FLK-1`–`FLK-4` requirement IDs across all configs, tools, tests, docs, and diagrams. D-410 (`sonar-gb8x` Part 1, owner 2026-12-09): bounce-aware `[-1, +1]` interval-max `profile_depth_sigma` in C++ and Python, and `propagation.kernel_speed: record` default (`source` opt-out). D-411 (`pkg/w10-sasambig`, `sonar-v6rn`, owner 2026-12-09): default SAS along-track ambiguity weight (`-20 dB`, `max_widening: 1.2`) and `sas_minsas120` swap on all 11 `sas_auv` scenes (`1,185` passed on HF L4). D-412 (`pkg/w10-flsnoise`, `sonar-lhd7`, owner 2026-12-09): flat `36 dB` FLS/SAS receiver self-noise default (`self_noise_rng` isolated) and `fls_330k_3d` multiscale avoidance (`83 passed, 1 xfailed` on HF L4); all 8 Wave-10 branches merged. D-421 (`pkg/w11-elerr`, owner 2026-12-10): opt-in `receive.element_errors` (`gain_db_rms`, `phase_deg_rms`, `position_m_rms`, `seed`; `ours, unconfirmed`, off by default) across FLS, SAS, and Flank in both engines plus `calibrate.estimate_element_gain_phase`. D-420 adds optional schema 1.2.0 environment sections and range-dependent live imaging. GPU validation remains open.
- **Simulation, analysis, and public open-dataset calibration only.** Nothing in this repository has run on an underwater vehicle,
  physical Flank capture boards, a Jetson, a DGX Spark, native Apple Silicon hardware, or physical Holoscan Sensor Bridge hardware
  (`STATUS.md`, first paragraph; public open datasets calibrated in `D-313`, `docs/calibration/*.json`). The board UDP forwarder (`sonar-o7m`) and vendor navigation
  field mapping (`configs/nav/sprintnav_template.yaml`) await hardware integration.
- **Record schema `1.1.0` (`D-283`).** `PingRecord` bumped from `1.0.0` to `1.1.0` (`RECORD_FORMAT.md`,
  `libs/core/include/sonar/core/record.hpp`) to carry closed-form hyperbolic sweeps natively as
  `WaveformType::Hfm = 4`. Readers at `1.1.0` accept `1.0.0` and `1.1.0` containers; an older `1.0.0`
  reader checks the major version only and opens a `1.1.0` file, carrying `waveform_type = 4` without a case
  for it (`RECORD_FORMAT.md`, D-316). Further schema edits require owner sign-off.
- **Default `range_doppler: full` trade-off (`D-283`).** On `Lfm` and `Hfm` sweeps (when neither
  `sweep_bank` nor `tone: bank` is active), `LiveChain` removes both ownship closing speed on
  detections and fitted target radial speed on tracks (`f0 T / B` on `Lfm`; `f_stop T / B = 6.0 s`
  on the 2 s 4–6 kHz `Hfm`). That eliminates the `36 m` range bias of a `6 m/s` closing target, at
  the cost of multiplying tracker radial-velocity scatter by `6.0 s` (`~2 m` extra range scatter on
  broadside or slow targets; `flank_12km` gallery outline distance moved `0.31 -> 2.32 m`, `D-279`).
  Set `range_doppler: off` to opt out; there is no single-ping range rate on HFM.
- **Default `cfar.range_edge_correction: pulse` (`D-264`, `D-280`) & `LONG_RANGE_CFAR` (`cal_s350e7` + `tail_span_m: 60.0`, `D-360`).** Referencing the
  multiscale leading edge (`range_estimate: first`) to the compressed pulse's own skirt removes the
  SNR-dependent `-1.4` to `-3.3 m` early range offset (`< 2 mm` average bias on point echoes; all
  `42/42` Flank `--self-test` trials pass, `D-280`, `D-283`), while `D-360` promoted `cfar.noise_model: map`, decoupled per-scale false-alarm budgets (`false_alarms_per_ping: 3.5e-5`, `cell_false_alarms_per_ping: 5.0e-6`, `hull_false_alarms_per_ping: 2.0e-6`), and `tail_span_m: 60.0` rough-surface tail merging across long-range Flank deployments (`FLK-3` `"met"`, `tools/design_report.py --check` exits `0`).
- **12 km baseline blind zone and sea-state ceiling (`D-260`, `D-262`, `D-288`, `D-293`).** The shipped
  long-range face builds transmit a `2 s`, `4–6 kHz`, `197 dB` hyperbolic sweep: nothing is seen
  inside `1.5 km` (`c T / 2`, unless the opt-in interleaved `short_range` `0.25 s` mode of `D-265`,
  `D-269`, `D-281` is enabled), sea state 3 is held on all 5 reference classes (`+1.28 / +0.73 dB`
  on closing/oblique resolved hulls before `hull_span_m`; `+2.63` to `+3.43 dB` higher with default
  `cfar.hull_span_m: 100.0`, `D-288`, `D-293`), sea state 4 is not held on the resolved hulls, and sea state 5
  needs more energy: the `flank_face_3x32_ss5` alternate (`4 s`, `203 dB`, `D-293`), whose sea-state-5
  "met" rests on one seed and fails at seed 62 over five (`D-322`). The projector is named since
  2026-12-03: the Neptune T170 free-flooded ring (`D-320`; one ring 197 dB on the baseline, a vertical
  stack of two on the alternate; level via secondary, unconfirmed), at the bottom centre of the face
  (`[0, 0, 1.0]` m, `D-321`; simulated direct sound 208.7 dB re 1 uPa at the nearest hydrophone, +38.3 dB
  over full scale, `docs/design/direct_sound_study.json`, a point-source figure).
- **Two array options for the face (`D-322`).** The default build is `flank_face_3x32` (3 rows of 32 at
  `0.15 m`, 96 channels, 12 boards); the `flank_face_3x40` family (3 rows of 40 at `0.09 m`, 3.6 m rows,
  120 channels, 15 boards) is a documented, tested alternate. Both run through the same record, chain and
  simulator: only the sonar and deployment files differ. At 12 km (`docs/tasks/face3x40_deep12_eval.json`,
  five seeds) the 3 x 40 with one ring at 197 dB does not hold the resolved hulls (closing 19/30, oblique
  20/30 pings); with two rings (203 dB) or four (210 dB, 5-8 kHz) it holds every target
  (`docs/tasks/FACE_3X40_STUDY.md`).
- **Long-range depth uncertainty & refracted `imaging_profile: {mode: scene}` (`D-266`–`D-370`).**
  Shallow-water window truncation and multipath dishonesty (`F1`–`F4`) are fixed (`D-268`, `D-280`),
  `chain.imaging_profile: {mode: scene}` (`D-353`, `D-359`, `D-362`, `D-370`) focuses curved wavefronts inside the direct/refracted horizon (`< 8.85 km` in temperate climatology, `59.9 ms` Ping-1 cold-start, `80.99 ms/ping` steady-state L4 CUDA) with `0 ULP` 1-speed fallback beyond, and `sound_speed.source: measured | climatology | none` (`D-324`) propagates honest climatology spread (`±70 m` on anchored `Q72` vs `±2479 m` on `gradient_sigma_per_s: 0.05`; smooth `cast_anchor_local` live AUV dive CTD blending via `environment_feeds.blend_live_cast_into_profile`, `sonar-mhu8`; `0.2–1.2 m` deep-water `multipath_depth`, `D-280`).
- **Hard channel and queue ceilings (`D-57`, `D-285`).** Sparse Bayesian DOA kernels cap at
  `kSblMaxChannels = 64` channels per row and raise an error above it (never silently falling back).
  Holoscan Sensor Bridge's `LinuxReceiverOp` caps ring-buffer `pages <= 4096`, which per-board
  `HsbLiveApp` clamps automatically (`D-291`, `sonar-sjvq`).

---

## System overview: one record, many sources, shared kernels

![Data flow across sources, stages and taps](architecture/dataflow.png)

Everything crossing a stage boundary is a `PingRecord` (`libs/core/include/sonar/core/record.hpp`,
on-disk HDF5 container in `libs/io/include/sonar/io/record_file.hpp`): the `n_channels x n_samples`
float32 block (`RealPassband`, `ComplexBaseband`, or `ComplexAnalytic` under the `exp(+i omega t)`
sign convention, exported zero-copy via DMLC `DLPack` v1.0 `__dlpack__` / `__dlpack_device__`,
D-302), per-element TX/RX positions, lever arms and boresights in the body frame
(x forward, y starboard, z down; world frame NED, with `z = 0` at the calm sea surface across all 132 scenarios since `D-352`), platform pose and sub-ping `10–100 Hz` `navigation.ins` attitude/position/velocity history (`PoseRingBuffer::slice_ins`, `D-377`),
medium properties, and the `Waveform` descriptor (`Cw = 0`, `Lfm = 1`, `Gaussian = 2`,
`Arbitrary = 3`, `Hfm = 4`). Simulated pings and recorded or streamed pings are identical from the
first processing stage onward.

```mermaid
flowchart LR
  FEEDS["Ocean & Seabed Feeds<br/>environment_feeds.py, fetch_environment.py<br/>WOA23, Argo/CMEMS, GEBCO, CRUST1.0,<br/>TEOS-10 v_75, cast_anchor_local"]

  subgraph SRC["Sources (each yields PingRecord 1.1.0)"]
    S1["Simulator + C++20 MeshBVH PO/SBR<br/>PoseRingBuffer + C++20 Acoustic Laws"]
    S2["HDF5 Container / Tap<br/>sources/container.py, taps.py"]
    S3["WAV + YAML Sidecar<br/>sources/wav.py, wav_watch.py"]
    S4["UDP GSFB Stream<br/>flank_stream + BoardMerger"]
    S5["Sensor Bridge Frames<br/>sources/hsb.py"]
    S6["PICMUS / NVUS<br/>picmus.py, nvus_scanner.py"]
  end

  REC(["PingRecord 1.1.0<br/>WaveformType::Hfm = 4<br/>navigation.ins + samples.__dlpack__()"])
  FEEDS -.-> S1
  S1 & S2 & S3 & S4 & S5 & S6 --> REC

  subgraph CORE["Shared C++20 / CUDA / Metal Kernels & Libraries"]
    COND["Conditioning & Sync<br/>decimate, sync, prepare (cuFFT),<br/>whiten, TVG, DRC"]
    DOP["Batched Doppler (opt-in)<br/>BankBpRowKernel + 3-D demod (D-369)<br/>libs/live/src/doppler_cuda.cu"]
    MOT["SAS Micronavigation<br/>nadir_blank 1.05 + Ceres Eq. 8"]
    BP{{"recon::BpKernel<br/>scene imaging_profile (D-362)<br/>+ cuda_graph & DLPack"}}
    DET["Detection & DOA<br/>cal_s350e7 + tail_span=60 + Hull Top-K,<br/>sidelobe/tone veto, fused SBL"]
    EL["3-D Depth, JPDA Track, Classify<br/>3-row elev, multipath_depth,<br/>cast_anchor_local, Kalman/JPDA"]
  end

  FEEDS -.-> EL
  REC --> COND
  COND --> BP
  COND --> DOP --> DET
  COND --> MOT --> BP
  BP --> IMG["GeoTIFF / PNG<br/>FLS fan, SAS, 3-D volume<br/>+ samples_dlpack()"]
  BP --> DET --> EL --> REP["JSONL & UDP Reports<br/>+ fine_power_dlpack()"]
```

### Sources & ocean feeds

| Source `type` / entry | What it ingests | Implementation |
| --- | --- | --- |
| `environment_feeds` | Clean-room public ocean & seabed feeds (`WOA23`, `Argo`/`CMEMS` CTD casts, `GEBCO`/`EMODnet` bathymetry, `CRUST1.0` basement, `TEOS-10` 75-term sound speed, and `cast_anchor_local` live AUV dive CTD blending) into site YAML | `environment_feeds.py`, `tools/fetch_environment.py` (D-299, `sonar-mhu8`) |
| `scenario` | Physics & signal simulator from `configs/scenarios/<name>.yaml` (`132` shipped scenes + `examples/scenarios/*_d378.yaml`) | `pipeline._load_records` -> `sim.run_scenario` |
| `tap` | Saved `PingRecord` container after an earlier run's named stage | `pipeline._load_records` -> `taps.py` |
| `container` | Any `.h5` `PingRecord` recording or exported template | `sources/container.py`, `libs/io` |
| `wav` / `wav_watch` | Multichannel WAV + YAML sidecar (including `type: sampled`, `D-269`), or watched directory | `sources/wav.py`, `sources/wav_watch.py` |
| `flank_udp` | Real-time GSFB UDP blocks (whole-array or per-board via `BoardMerger` + `ClockEstimator`, `D-184`, `D-185`, `D-285`, `D-291`) | `sources/flank_stream.py`, `sources/board_merge.py`, `libs/live` `udp_source.cpp` / `board_merge.cpp` |
| Sensor Bridge (`hsb`) | Fixed-size 400-sample Ethernet frames via Holoscan Sensor Bridge `LinuxReceiverOp` into `FrameReceiver` | `sources/hsb.py`, `tools/sonar_live_hsb.py` (`D-79`, `D-200`, `D-285`, `D-291`) |
| `nvus_scanner` / `picmus` | NVIDIA Holoscan ultrasound reference runtime and PICMUS benchmark datasets | `sources/nvus_scanner.py`, `sources/picmus.py` |

### Three runtime callers, zero duplicated math

Processing logic lives in library functions and C++ kernels; only three thin orchestrators wire them:

1. **Batch imaging pipeline (`gpusonar/pipeline.py`, `tools/sonar_run.py`):** executes declarative
   `configs/chains/*.yaml` steps (`prepare`, `calibrate`, `tvg`, `whiten`, `median_tvg`, `motion`,
   `sas_image`, `fan_image`, `volume`, `drc`) to produce calibrated GeoTIFFs, PNGs and metrics.
2. **Real-time vehicle live chain (`gpusonar/live.py` `LiveChain` and `libs/live` `LiveChain`):**
   processes one ping at a time in Python or standalone C++ (`build/bin/sonar_live`), held
   numerically equal by `tests/python/test_live_cpp.py`.
3. **Holoscan operators (`gpusonar/holoscan_ops.py` and `libs/holoscan_ops`,
   `build/bin/sonar_live_holoscan`):** wrap the exact same functions and `libs/live` classes as
   Holoscan SDK 4.6 operators (`UdpSourceOp`, `ReplaySourceOp`, `RecordSinkOp`, `LiveChainOp`,
   `PassiveBearingsOp`, `ReportSinkOp`), with full whole-array `ClockEstimator` and `--listen`
   parity since `D-285`.

---

## End-to-end simulation chain

The whole system on one page, generated from the tree, with every non-equivalence worst first:
[`SYSTEM_SUMMARY.md`](SYSTEM_SUMMARY.md). How a single ping is set up (frames, lever arms, where rays start and end
per tier): [`SIMULATION_SETUP.md`](SIMULATION_SETUP.md), whose stage figure is:

![simulate_ping, stage by stage](simulation_setup/ping_pipeline.png)


![End-to-end simulation chain](architecture/simulation_chain.png)

`sim.run_scenario(name_or_cfg, backend=)` (`python/gpusonar/sim/simulator.py`, `libs/sim`) synthesises
physically calibrated channel-level hydrophone voltages and 24-bit ADC counts together with exact
ground truth:

1. **Declarative YAML, `PoseRingBuffer` trajectory ticks & ocean-feed composition (`config.py`, `environment.py`, `environment_feeds.py`,
   `buildspec.py`, `libs/sim/include/sonar/sim/pose_buffer.hpp`):** composes `configs/scenarios/` (`132` scenarios across `39` base sonars),
   `configs/sonars/`, `configs/environments/` (one authoritative site definition expanded into every
   physics block, `D-100`, populated offline or via `tools/fetch_environment.py` from `WOA23`,
   `Argo`/`CMEMS` CTD casts, `GEBCO`/`EMODnet` bathymetry, `CRUST1.0` basement, `TEOS-10` 75-term
   sound speed, and smooth `cast_anchor_local` dive CTD blending, D-299, `sonar-mhu8`), and
   `configs/sediments.yaml`; or, opt-in since D-342, `gpusonar.envbuild`. Continuous maneuvering 6-DOF ownship and reflector trajectories (`platform.pose_ticks`, `target_pose_ticks`, `D-377`) feed C++20 $C^1$ cubic Hermite `PoseRingBuffer` instances that populate `PingRecord.navigation.ins` (`10–100 Hz`) and solve retarded target hit times.
2. **Scene & C++20/OpenMP 3-D mesh evaluation at retarded reflection time (`sim/scene.py`, `sim/targets.py`,
   `sim/mesh_targets.py`, `libs/sim/src/mesh_targets.cpp`):** evaluates moving hulls, highlight structures, rotor/wake scatterers,
   and 3-D `TriangleMesh` targets (`.obj` or parametric `plate`, `box`, `dihedral`, `trihedral`,
   `cylinder_hull`, `manta_mine`, and ~1,150-triangle `ship_hull`) accelerated by a native C++20/OpenMP 30-bit Morton
   `MeshBVH` (`196.6x` faster than NumPy at `2.7e-15` rel err, `D-367`, NumPy reference kept) with singularity-free Gordon `sinc` Kirchhoff physical optics (`PO`, `FLAT_PHASE = +1j`),
   opt-in 2/3-bounce collimated ray-tube `SBR` (`sbr_bounces`), and target-cast seabed acoustic shadow
   occlusion (`cast_shadow: true`, D-301), plus world-pinned SAS point seabeds and 3-D bathymetry.
3. **Six propagation tiers, `own_rays` curved tracer, N-layer sediments & wave oracles (`sim/propagation.py`,
   `libs/sim/src/{paths,own_rays,refraction}.cpp`):** selected per scenario by `fidelity`, all returning uniform `Eigenray`
   structs (delay, complex amplitude, TX/RX angles, surface/bottom bounce counts) unified on the
   **`exp(+i omega t)` (`+Phi > 0` sub-critical phase advance)** convention (`D-272`; `0.59 dB` median vs 3-D Pekeris modes), cross-checked
   against separate-process GPL-3 wave oracles (`bounce.exe`, `krakenc.exe` + `field.exe`, `scooter.exe` `.grn` Hankel quadrature,
   `sparc.exe` time-marched pulse solver with `0` `xfail`s since `D-366`, `tests/python/test_sparc_oracle.py`) and test-only `PyRAM` (`0.0077 dB` and `0.0098 dB` `1/B` pulse-gated direct arrival):
   - `free_field`: direct slant path with Francois-Garrison absorption;
   - `image_source`: flat boundaries plus arbitrary 3-D tilted beds and walls (`D-201`) with fluid
     Rayleigh, elastic shear (`J&R 9.34–9.40`), or non-singular homogeneous `(U, W)` N-layer
     fluid-over-elastic reflection (`layered_reflection`, `< 1e-14` C++/Python parity, `2.1e-6` vs `bounce.exe`);
   - `sediment`: Snell-refracted path into buried targets (`constant`, `fluid`, `elastic_shear: true`
     $W_{pp}(\theta)$ & $W_{ps}(\theta)$ transmission satisfying $|R|^2 + F_p + F_s = 1$ to `< 1e-13`, or `rough` frozen interface realization);
   - `refracted` (opt-in, D-332, D-366): closed-form piecewise-linear curved paths through a depth-only profile for FLS and SAS in both
     engines (`sim/refraction.py`, `libs/sim/src/refraction.cpp`), with cumulative multi-turn `n_caustic` KMAH phase (`-1.1 deg` vs `SPARC`, `95.9 %` vs Bellhop) and parameter-free $A_3$ Pearcey / $A_2$ Airy duct regularisation (`+1.5 dB` vs `SPARC`, `D-366`), paired with `recon` / `LiveChain` depth-profile imaging correction (`D-332`, `D-337`, `D-362`);
   - `eigenray`: curved 2-D range-dependent rays run by default across all 35 shipped `eigenray` scenes on our clean-room C++/Python tracer `propagation.paths: own` (`own_rays.cpp`, `35/35` Bellhop parity + `Nx2D` per-bearing 3-D bathymetry slicing, `D-355`, `D-361`), or opt-in external Fortran `bellhop.exe` (CMake-built, `SONAR_BUILD_BELLHOP`, `D-333`) / `bellhopcxx` (`-1 -mem=1GB`) / `bellhopcuda` (`D-331`) with `.brc` (`Bottom Opt 'F'`) tables and `ocean_3d` fronts/internal waves (`D-308`);
   - `eigenray3d` (opt-in): full 3-D horizontal-refraction Bellhop3D (`sim/bellhop3d.py`, separate GPL-3 process, inline shear, `.brc` tables, and `D-374` batched 3-D relief reverberation `batched_eigenrays`).
4. **Two-way pairing, 3-D Fermat ray-triad Doppler, `two_scale` spreading & zero-atomic GPU echo synthesis (`libs/sim/src/{paths.cpp,synth_cuda.cu,synth_metal.metal}`):**
   pairs outbound and return eigenrays with retarded target hit-time Taylor back-shift (`q_accel`/`p_accel`) and exact 3-D Fermat orthonormal ray-triad Doppler projection (`project_ray_target_velocity`, flipping vertical Doppler sign on mirror bounces, `D-377`), applies APL-UW TR 0702 + Dahl + `SPACE'08` `slope_tail: two_scale` forward time/Doppler spreading (`timespread.py`, C++20 `sim_timespread_params`, `D-376`, `D-378`), element/Mills-cross `line_directivity` (`D-344`), and sub-ping `PingRecord.navigation.ins` ownship interpolation inside the **2-stage zero-atomic deterministic sample-tiled GPU kernel** (`CUDA` + `Metal`, `D-367`, `D-377`) and `0-ULP` AVX2 4-channel host kernel (`D-356`), with `WaveformType::Hfm = 4` phasor re-seeding every `8` samples on Host/CUDA (`4` on Metal, `D-338`).
5. **Native C++20 acoustic laws, 3-D relief, `WorldTexture` K-clutter & cross-ping reverberation (`libs/sim/src/{acoustic_laws.cpp,reverb_cuda.cu}`, `sim/reverb.py`):**
   evaluates seafloor (`jackson_briggs`, `kirchhoff`, `small_slope`, `composite` `2d`/`book_1d` + Wagner $\pi^{-1/2}$, `stockhausen`, `layered_volume`, and 3-D anisotropic/correlated `spectral_3d`, `D-375`), sea-surface (`chapman_harris`, `mcdaniel`, `eckart`, `bubble_layer_surface`, `dahl_1999_bistatic`, and ultrasonic `bragg_capillary` with `whitecap_onset_m_s`, `D-376`), multi-bounce & separated-bistatic 3-D bathymetry relief (`reverb_relief.py`, `D-374`), and OpenMP `build_reverb_power` in both Python and native C++20 (`< 7e-14` analytic / `1.04e-15` 3-D relief parity, `D-378`), modulated by world-frame compound K-distributed `WorldTexture` clutter (`Host`/`CUDA`/`Metal`, `D-371`) and synthesized with `doppler: per_frequency` (`D-251`), basin tails, and opt-in `cross_ping` carryover (`D-271`).
6. **Direct arrival, board clocks, ocean noise, analog front-end & 24-bit ADC (`sources.py`,
   `noise.py`, `receiver.py`):** adds the bottom-centre Neptune T170 projector's direct wave (`D-320`, `D-321`), per-board clock drift (`ppm`) and
   38–48 kHz sync reference bursts, spatially coherent Wenz/Knudsen ambient noise (plus opt-in component spectra, `gpusonar.ambient`, `D-342`, and continuous C++ `Wales–Heitmeyer`/`DEMON` ship streams, `D-305`), opt-in `receive.analog_filter` (`Butterworth`, `Chebyshev-I`, `Bessel`, `flank_hfm_filter_sensitivity`) and quadrature `receive.impairments` (`D-301`), preamp overload + TVG, 24-bit ADC quantization, and `GSFB` `FLAG_TEMPLATE = 0x01` mixed-window streaming (`D-291`).

---

## Operational processing chains: batch, active live and passive listen

![Operational processing chains across batch imaging, active live and passive listen](architecture/real_chains.png)

### Real-time vehicle ping sequence (Path B)

```mermaid
sequenceDiagram
  autonumber
  participant Wet as Boards / HSB (flank_udp / hsb.py)
  participant Nav as Nav & Feeds (UDP JSON / environment_feeds)
  participant In as BoardMerger + ClockEstimator + PingAssembler
  participant Rec as RecordWriter (.h5 schema 1.1.0 + DLPack)
  participant GPU as Conditioning + BpKernel (cuda_graph) / BankBpRowKernel
  participant Det as Multiscale + Pulse Edge + Hull Top-K + 3-D Depth
  participant Trk as Tracker + Classifier + Report Sink

  Wet->>In: GSFB blocks or 400-sample HSB frames
  Nav->>In: Pose, attitude, DVL, SSP / cast_anchor_local, water depth
  In->>In: Merge boards, estimate clock_ppm (D-285), interpolate nav
  In->>Rec: Write raw PingRecord before any processing
  In->>GPU: Optional decimate + Hann-sinc board sync + blanking
  GPU->>GPU: prepare (cuFFT) OR batched sweep_bank / tone: bank (D-287)
  GPU->>GPU: Per-row range x bearing map (+ opt-in cuda_graph replay)
  GPU->>Det: Summed fine & 2 m cell maps (resident handoff + fine_power_dlpack)
  Det->>Det: Multiscale + pulse edge (D-280) + opt-in hull_span_m (D-288)
  Det->>Det: Optional SBL DOA (<= 64 ch) + 3-row elev (D-268) + multipath_depth + Q72 SSP
  Det->>Trk: Timed detections [range_m, bearing, depth_m +- sigma, range_rate]
  Trk->>Trk: Observable-window EKF (D-269) + range_doppler: full (D-283) + echo grouping
  Trk-->>Wet: JSONL file + split UDP report datagrams (+ optional chain_taps)
```

- **Path A — Batch imaging (`pipeline.run`, `tools/sonar_run.py`):** runs conditioning, optional SAS
  micronavigation (`libs/motion`: redundant-subarray cross-correlation delays + BSD Ceres solver for
  ASASIN Eq. 8 sway/heave residuals, `D-12`..`D-19`, `D-30`, `D-164`, `D-171`), `recon::BpKernel`
  (with opt-in `cuda_graph: true` steady-state replay and `BackprojectSession.samples_dlpack()`,
  D-302) into 2-D FLS fans (`recon/fls.py`), trajectory-tabulated SAS stripmaps (`recon/sas.py`),
  or refraction-corrected 3-D near-field volumes (`recon/volume.py`), followed by dynamic-range
  compression (`drc`), cell-averaging CFAR (`detect.cfar`), and GeoTIFF/PNG export (`output.py`).
- **Path B — Active live chain (`LiveChain` in Python and C++):**
  - **Two equal engines:** `engine: python` (`gpusonar/live.py`) and `engine: cpp` (`libs/live`,
    `build/bin/sonar_live`, `build/bin/sonar_live_holoscan`). Both enforce strict unknown-key and
    invalid-choice refusal (`D-145`, `D-166`, `D-177`, `D-285`), sub-three-cell receive-window
    refusal (`D-286`, closing `sonar-r8nr`), opt-in `cuda_graph` steady-state CUDA Graph replay, and
    zero-copy `fine_power_dlpack()` tensor views (D-302).
  - **FLS and flank look directions (`D-257`, `D-286`):** flank builds use `look: starboard` (or
    `port`); all eight FLS deployment configs (`configs/deploy/fls_{120k,170k,300k,330k,400k,750k}.yaml`,
    `l12_5d.yaml`, `p4_2v.yaml`) set `look: boresight` so elements laid across the bow map ahead
    rather than astern.
  - **Interleaved `short_range` tracking (`D-265`, `D-269`, `D-281`):** `Tracker::update` takes each
    ping's observable window `[r_min_obs, r_max_obs]` and `range_doppler_dt` so targets outside a
    short ping's window never accumulate false misses (`seen = 1.0`), and radial gates inflate
    cleanly across `0.25 s <-> 2.0 s` pulse transitions (`Detection::rd_ownship_removed`, `D-283`).
- **Path C — Passive listen & tonal chain (`sonar_live --listen`, `sonar_live_holoscan --listen`):**
  runs in C++ (`libs/live` and `libs/holoscan_ops`, held at full feature parity since `D-285`).
  `StreamAssembler` cuts continuous ADC streams into frames with optional `listen_decimate` and
  `blanking`, averages channel FFT snapshots, solves multi-frequency SBL (`doa_cuda.cu`) or
  conventional bearings, steers stacked rows for passive elevation (`elevation=1`, including
  `look="boresight"` parity, `D-273`), and runs `TonalAnalyzer` (`tonal=1`: narrowband Goertzel
  harmonic sets + envelope DEMON shaft/blade-rate lines, `libs/live/src/tonal.cpp`).

---

## How it works: core algorithms and acoustic physics

![How it works: backprojection, sweeps & Doppler, multiscale/hull CFAR, and 3-D depth](architecture/how_it_works.png)

### 1. Time-domain backprojection & tiled `BankBpRowKernel`

`libs/recon/include/sonar/recon/backproject_kernel.hpp` (`recon::BpKernel`) is the single delay-and-sum
formulation across FLS, SAS, 3-D volume imaging, live `range x bearing` maps, and 3-row elevation
steering:

1. **Cone & range pre-culling (`CullKernel`, `D-09`, `D-270`):** evaluates a cheap FP32 field-of-view
   and range mask (`traj_allowance` + `kFovRoundingMargin`) so out-of-sector pixels never enter the
   element loop.
2. **Exact FP64 stop-and-hop-free reference delay (`reference_delay`):** solves the implicit two-way
   arrival time $\tau = (r_{\mathrm{tx}} + \|\mathbf{x} - \mathbf{p}_{\mathrm{ref}}(\tau)\|)/c$ in
   double precision using 3 fixed-point contractions (accurate to machine epsilon at platform speeds
   $v \ll c$), adding sub-millimetre SAS trajectory residuals from a hardware `tex2D<float4>` texture
   or host table (`D-07`), and splits $(n_0, \mathrm{frac}_0, \phi_0)$ while still in FP64.
3. **Nanometre-accurate FP32 element differential (`element_delay`):** evaluates only the aperture
   differential $\Delta r_e = (\|\mathbf{d}_e\|^2 - 2\,\mathbf{w}\cdot\mathbf{d}_e)/(r_e + r_{\mathrm{ref}})$
   divided by per-element Doppler-adjusted sound speed $c - \dot{r}_e$, interpolates the complex
   baseband envelope, and rotates by the exact carrier phasor $e^{+i 2\pi f_c \tau_e}$.
4. **Tiled GPU Doppler sweep bank (`BankBpRowKernel`, `D-287`):** when `chain.doppler.mode: sweep_bank`
   is enabled on LFM transmits (`libs/live/src/doppler_cuda.cu`), `BankBpRowKernel` processes
   `kTile = 8` Doppler hypotheses per thread block in registers — computing the expensive FP64
   reference delay, FOV weights and per-element `(cos, sin)` carrier phasors **once per 8 hypotheses**,
   packing multi-row channels (`2x32`, `3x32`) into one batched cuFFT, caching packed filter spectra
   across pings (`8` host LRU slots: `354.01 -> 0.098 ms`; `4` device LRU slots: `70–110 -> 1.01–1.75 ms`),
   and handing device-resident `SweepBankDeviceMaps` directly to `multiscale_cells_cuda_resident`
   (`DetectorGivenCellKernel`) without a host round-trip.

### 2. Sweep waveforms, range-Doppler coupling & tone banks

- **Hyperbolic vs linear sweeps (`D-247`, `D-262`, `D-283`):** a linear sweep (`Lfm`) of bandwidth $B$
  and duration $T$ suffers a quadratic phase error $\pi B T |\dot{r}| / c$ on moving targets,
  collapsing plain matched-filter gain by `6` to `> 12 dB` at `2–6 m/s` for $T \ge 2\text{ s}$. A
  hyperbolic sweep (`WaveformType::Hfm = 4`, instantaneous period linear in time from $1/f_{\mathrm{start}}$
  to $1/f_{\mathrm{stop}}$) is intrinsically Doppler-invariant across target speeds without a filter
  bank, trading away single-ping range rate for a deterministic range-time coupling shift
  $\Delta R = (f_{\mathrm{stop}} T / B)\,\dot{r}$ (`6.0 m` per `m/s` on the `2 s`, `4–6 kHz` baseline)
  removed by `range_doppler: full` (`D-283`).
- **Opt-in `sweep_bank` and `tone: bank` (`D-232`, `D-237`, `D-246`, `D-258`):** for `Lfm` waveforms,
  `sweep_bank` steps time-scaled replicas by $\Delta\dot{r} = c / (2 B T)$ (`<= 0.24 dB` scalloping);
  `combine: cfar` normalises each `(beam, hypothesis)` map by its own background (`D-237`), recovering
  mover SNR where `combine: max` loses `3.4–5.3 dB` to maximum-of-$H$ noise lift. For `Cw` or hybrid
  `CW + sweep` pulse trains, `doppler.tone: bank` runs a per-beam Doppler filter bank (`tone_stage`)
  with automatic grating-lobe and endfire own-motion ridge notching (`tone_lobe_notch: auto`, `D-246`,
  `D-270`) and sequential scalar EKF range-rate updates (`tracker.range_rate`, `D-258`).

### 3. Multiscale, `pulse` leading-edge & resolved-hull `topk_gamma` detection

- **Lugannani-Rice multiscale cell statistic (`D-93`, `D-134`, `D-150`):** `libs/live` `detector.cpp`
  and `detector_cuda.cu` (`DetectorMedianKernel`, `DetectorRowKernel`, `DetectorCellKernel`) estimate
  a sloped local cell-mean background per beam and simultaneously test the `0.375 m` fine peak sample
  and `2.0 m` cell mean (plus optional `integrate_cells`) at a unified whole-ping false-alarm budget
  (`cfar.false_alarms_per_ping = 1e-3`).
- **Pulse-skirt leading-edge reference (`D-264`, `D-280`):** raw threshold crossings occur early on
  strong point echoes by $\approx (c / 2\pi B)\sqrt{S / F}$ along the compressed pulse's sidelobe
  skirt. `cfar.range_edge_correction: pulse` (default on modulated `first` pings) steps forward from
  the onset until the rise is no longer explained within `3 dB` by the pulse's analytic autocorrelation
  envelope, placing point echoes within `< 2 mm` of `2R/c`.
- **Opt-in aspect-free resolved-hull scale (`cfar.hull_span_m`, `D-288`):** a `100 m` submarine hull
  at `2 kHz` bandwidth resolves into sparse highlights across `~51` `2 m` cells, losing `3.8–6.0 dB`
  against a point target when tested cell by cell (`D-260`). Setting `cfar.hull_span_m: 100.0`
  (`hull_highlights: 5`, default `0.0` = off) adds `DetectorHullKernel` + `detect::topk_gamma_tail`
  (48-point Gauss-Legendre quadrature + Lugannani-Rice saddlepoint tail), summing the top $K = 5$ of
  $M = 51$ disjoint `2 m` blocks against background strictly outside the `100 m` hull (`guard_cells >= w_cells`).
  Measured on `flank_12km_deep` (`D-288`): `+2.63` to `+3.43 dB` hull margin gain, `[9,9,9,9,9,9] -> [5,5,5,5,5,5]`
  merged detections/ping, and `closing` track classification fixed from `multipath -> mover` (`-0.09 dB`
  point-target budget-split cost).

### 4. No-dive 3-D depth estimation

- **Unequal 3-row Vernier elevation (`elevation.cpp`, `D-128`, `D-268`, `D-273`):** `flank_long_range_3row`
  mounts three 32-element rows at `up = [-0.75, -0.20, +0.75] m` (`0.55 m` and `0.95 m` vertical
  spacings over a `1.50 m` aperture), breaking grating-lobe periodicity. Each detection window uses
  a `160 m` `lead` cap so `108–118 m` shallow-water multipath tails never truncate the direct arrival
  (`D-268`), samples range at `0.125 c / B` (`0.094 m`) with 3-point parabolic peak interpolation
  (`D-273`), folds boundary images into `[0, H]`, and widens `depth_sigma_m` to `H / sqrt(12)` when no
  ray path explains the measured angle (`!lim.explained`, `D-268`).
- **Exact replica-correlated `multipath_depth` & F4 guard (`D-109`, `D-268`, `D-280`):** estimates
  target depth from surface/bottom bounce delays using one or more rows by correlating against the
  cached exact complex baseband replica autocorrelation (`multipath_pulse_correlation`), steering
  each row by arrival slowness `s_rx[k]` (fixing the `5.74 deg` vertical-sidelobe phase flip), probing
  `below_search_floor`, and withholding secondary bounce detections (`reason = "secondary_arrival"`,
  `F4`) while inflating `depth_sigma_m` on `LiveChain` (`0` dishonest timing pings across all 60
  deep-water 2 s HFM cases, `D-280`).
- **Locally-anchored pre-mission SSP (`Q72`, `D-276`, `D-281`) & live CTD dive blending (`sonar-mhu8`):**
  `elevation.profile` (`supplied.anchor_local: true`, `anchor_decay_m: 75.0`, default on `buildspec`
  `sound_speed.rung: "pre_mission"`) shifts a historical/climatological profile smoothly onto the hull
  sensor's measured `c(z_own)` with zero gradient kink (`rho'(0) = 0`), propagating depth-dependent
  `sigma_profile_m_s` and profile ensembles through the arc ray tracer (`raytrace.cpp`) to cut 8 km
  depth error on 96-channel Bellhop waveforms from `626.8 ± 1144.7 m` (`gradient_prior`) to
  `143.8 ± 24.6 m` (`true 150 m`, `D-276`). When an AUV dives through `[z_min, z_max]` collecting
  hull CTD casts, `environment_feeds.blend_live_cast_into_profile` (`cast_anchor_local`,
  `tools/fetch_environment.py --blend-cast`) replaces the background profile inside `[z_min, z_max]`
  and decays the boundary anomaly exponentially (`exp(-dz / decay_m)`) outside `[z_min, z_max]`,
  eliminating step discontinuities and artificial refraction ducts (`sonar-mhu8`).

---

## Inspection, zero-copy DLPack views and taps at every boundary

| Goal | Configuration / command |
| --- | --- |
| Save `PingRecord` `.h5` containers after every batch stage | `output: {taps: {dir: taps/}}` (or `stages: [prepare, whiten]`) in chain YAML |
| Save stage containers for the first $N$ live pings | `output: {taps: {dir: taps/, pings: 2}}` in deploy YAML |
| Capture read-only internal `LiveChain` evidence (`D-253`) | `LiveChain(..., taps={"chain": ["detector", "tracker", "classifier"]})` (`LiveChain.chain_taps`, equal across Python & C++) |
| Zero-copy DMLC `DLPack` v1.0 (`kDLCPU` / `kDLCUDA`) views (D-302) | `np.from_dlpack(rec.samples)`, `session.samples_dlpack(device=)`, `chain.fine_power_dlpack()` (`torch.from_dlpack` / `cupy.from_dlpack`) |
| Capture simulator internal arrays after each physics stage | `source: {type: scenario, name: ..., sim_taps: dir/}` or `with taps.sim_capture(dir, per_item=True):` |
| Inspect RMS, peak, clipping, spectra, spectrograms | `tools/inspect_tap.py taps/ --stage prepare --plot out.png` (or `--wav out.wav`, `--npy out.npy`) |
| Interactive 2-D / 3-D ray, beam, audio & live-chain viewer | `tools/scenario_view.py flank_target_1km --out dir/ --3d --audio --chain` (`D-248`, `D-253`) |
| Resume a batch chain from a saved tap | `source: {type: tap, dir: taps/, stage: whiten}` |

![inspect_tap.py on a tapped Flank ping](figures/inspect_tap_example.png)

Simulator `sim_capture` stages in execution order (`python/gpusonar/sim/simulator.py`): `echoes`,
optional `reverberation_start` and `reverberation_item_<i>` (`per_item=True`, `D-248`), optional
`direct_arrival` (when direct projector sound is enabled), `reverberation`, `reference_and_clocks`,
`noise`, `hardware_gain`, and `adc` (which equals the returned `PingRecord`).

---

## GPU architecture, strict backend contract and benchmarks

![Stage by backend](architecture/backends.png)

- **Ten `.cu` translation units, eleven CUDA stage rows.** Every CUDA translation unit under `libs/`
  is verified against the source tree by `tools/software_diagrams.py` (`10` `.cu` files:
  `synth_cuda.cu`, `reverb_cuda.cu`, `dsp_cuda.cu`, `backproject_cuda.cu`, `beamform_cuda.cu`,
  `delay_cuda.cu`, `cfar_cuda.cu`, `detector_cuda.cu`, `doppler_cuda.cu`, `doa_cuda.cu`), and
  `STAGES` in `tools/architecture_diagrams.py` lists all `11` CUDA-enabled stage rows (counting
  stacked-row elevation steering on `backproject_cuda.cu`), verified by
  `tests/python/test_architecture.py`.
- **Zero-copy DMLC `DLPack` v1.0 & opt-in `CUDA Graph` steady-state replay (D-302).**
  `libs/core/include/sonar/core/dlpack_abi.hpp` (`Apache-2.0` DMLC ABI, `confirmed`; our own
  `DeviceTensorView` design, with `NVIDIA/cuRF` v0.1.0 `Apache-2.0` named as an influence: what of cuRF was opened is not recorded in the tree, so its provenance is not recorded) exposes borrowed zero-copy
  `__dlpack__` and `__dlpack_device__` capsules with deleter keepalive on `PingRecord.samples`
  (`kDLCPU`), `BackprojectSession.samples_dlpack(device=)` (`kDLCPU` / `kDLCUDA`), and
  `LiveChain.fine_power_dlpack()` (`kDLCUDA` when device-resident, `kDLCPU` on host).
  `libs/core/include/sonar/core/cuda_graph.hpp` (`CudaGraphRunner<Key>`) adds opt-in `cuda_graph: true`
  (`default: false`) steady-state `cudaStreamBeginCapture` / `cudaGraphLaunch` replay (call 1 warm-up,
  call 2 capture + launch, call 3+ single-launch replay, automatic invalidation on shape/pointer key
  change) on `recon::backproject`, `BackprojectSession`, and `LiveChain`.
- **Single-TU device kernel rule (`D-245`).** CUDA sources compile without relocatable device code,
  and `doppler_cuda.cu` / `detector_cuda.cu` use `--fmad=false`. Every device kernel template is
  instantiated in **exactly one `.cu` file** and called from other TUs through host launchers
  (`launch_on_device`, `farfield_cuda_device`, `multiscale_cells_cuda_resident`), verified via `nm`
  in `tests/python/test_doppler_device.py`.
- **No silent fallback (`D-147`).** `backend: auto` (default everywhere) selects CUDA when compiled
  and a usable device is present, else Apple Metal when compiled and a Metal 3 GPU is present, else
  host OpenMP. Requesting `backend: cuda` or `backend: metal` when built without that backend or when
  no device is usable throws `std::runtime_error` (`RuntimeError` in Python) across every library
  entry point. Check with `core.cuda_compiled()`, `core.cuda_available()`, `core.metal_compiled()`,
  and `core.metal_available()`.
- **The imaging correction for a depth-only profile (D-332, D-337), opt-in.** `sound_speed_profile=` on
  `recon.fan_image`, `recon.sas_image` and `fls3d.image_fls3d` (backprojection method only) carries the profile
  into the backprojection kernel as tables, one per distinct sensor depth (a leg's delay is hypot/c_ref in double
  plus a bilinear excess). Host and CUDA run it, CUDA graphs included (CUDA against host images 1.6e-7 FLS,
  9.7e-8 SAS); the Metal kernel has it in `ds_float` (buffers 10 to 12), host-checked to 7.3e-14 s and **never
  compiled or run**. Simulator stage timers (`GPUSONAR_SIM_TIMINGS=1`, D-330) time any backend.
- **Apple Silicon Metal 3 + Accelerate GPU backend (`Backend::Metal`, `-DSONAR_ENABLE_METAL=AUTO|ON|OFF`,
  [`docs/METAL.md`](METAL.md), `sonar-azds`).** Six `.metal` / `.mm` translation-unit pairs (`synth_metal`,
  `reverb_metal`, `pulse_compression_metal`, `backproject_metal`, `cfar_metal`, `live_metal`) plus
  `metal_runtime.mm` are written to accelerate every simulation, DSP, imaging, CFAR, and live-chain stage on Apple M1–M4
  GPUs using zero-copy page-aligned `MTLResourceStorageModeShared` unified memory and Accelerate `vDSP` FFTs.
  Because Metal Shading Language lacks hardware `double`, `libs/core/include/sonar/core/ds_float.hpp`
  provides a header-only 48-bit double-single (`{float hi, float lo}`) FMA type (`MTLLanguageVersion3_0` +
  `MTLMathModeSafe` / `fastMathEnabled = NO`) shared between C++20 and Metal 3. Nothing has been compiled with the Metal toolchain: Linux CI runs the type as host
  C++ emulation (`test_metal.cpp`) to `< 0.05 ps` delay error and `< 2e-9` cycles carrier-phase error across Flank 12 km,
  SAS, and 5 MHz FLS, and only text-checks the shader files (`unconfirmed` on native Apple Silicon hardware until run on macOS).
- **Measured NVIDIA L4 timings (host vs CUDA):**
  - **Active C++ live chain (`docs/benchmarks/gpu_benchmark_all_l4.json` and `.md`, decimated pings
    of scenario size, 1 / 2 / 3 rows of 32):** **`0.015`, `0.028` and `0.040` s/ping** on L4 CUDA vs
    `0.15`, `0.31` and `0.46` s/ping on 8 EPYC host threads (`live_chain_ablation_l4_b2a918e.json`
    with device multiscale statistic and `--fmad=false`: `12.7`, `25.9` and `37.5` ms/ping; plain
    `Backend::Cuda` `backprojection` now also keeps the fine power map device-resident into
    `multiscale_cells_cuda_resident` and downloads only flagged bearing rows, `sonar-1m4`). Full
    undecimated board rate (`102.4 kHz`) on L4 CUDA: `0.48`, `1.03` and `1.49` s/ping
    (`design/flank_stage2.json`); with `decimate` + parallel Hann-sinc sync (`D-191`–`D-195`):
    `0.048`, `0.054` and `0.065` s/ping at 32 / 64 / 96 channels.
  - **Batched GPU Doppler sweep bank (`D-287`, L4 job `6b0e96446c5d61fff192f809`,
    `tools/live_chain_timing.py`, C++ CUDA median ping 2+):** on `flank_patrol` (`35` hypotheses,
    `269,235` samples), **`0.213` s/ping (`combine: max`) and `0.250` s/ping (`combine: cfar`)** —
    down from `0.393 / 0.418 s` in `D-242` and `3.65 / 4.02 s` unbatched (`17.1x` / `16.1x` faster);
    on `flank_far_mover` (`45` hypotheses, `50,206` samples), **`0.152` s/ping (`max`) and `0.188`
    s/ping (`cfar`)** — down from `0.349 / 0.374 s` in `D-242` and `2.45 / 2.80 s` unbatched
    (`16.2x` / `14.9x` faster); `2x32` stacked-row trial (`64` ch, `3` hyp): `0.053` / `0.057` s/ping.
  - **Sparse Bayesian DOA & simulation (`RESULTS.md`):** active chain with `doa: sbl` takes `0.48 s/ping`
    on L4 (`2.5x` over host); the `445,000`-scatterer SAS synthesis benchmark runs in `96 s` on L4 vs
    `818 s` on four CPU cores; batched reverberation kernels run `5.6x–8.8x` faster (`2.2x–4.1x`
    end-to-end with host power/draws).
- **Host-only stages and why:** clustering, Kalman tracking, track classification (`max_step_fraction = 0.65`
  cluster-hop guard `Q64` and opt-in planar-wall / short-delay bed multipath ghost rules `sonar-izys`),
  `multipath_depth`, and Q72 ray tracing operate on tens of detections/tracks per ping; SAS Ceres solver
  (`dpc_solver.cpp`) solves tiny pose graphs (note: `MotionOptions.delay_backend: cuda` exists in
  `delay_cuda.cu`, `D-148`, but defaults to `numpy` because host delays are faster on an L4); board sync
  and decimation run in parallel OpenMP blocks in `27–39 ms` (`D-192`).

---

## Live chain stages, deployment and simulator calibration

![The live chain with stacked rows, both engines, active and passive](architecture/live_chain.png)

`LIVE_STAGES` in `tools/architecture_diagrams.py` defines the 14 active live-chain stages rendered
above (`record`, `sync`, `prepare`, `doppler`, `rows`, `map`, `cfar`, `cluster`, `sbl`, `elevation`,
`depth`, `track`, `classify`, `report`), and `tests/python/test_architecture.py` verifies that every
stage marked GPU-capable (`prepare`, `doppler`, `map`, `cfar`, `sbl`, `elevation`) accepts `backend`.

![Deployment view of a build from its generated files](architecture/deployment_build.png)

![One-row wet-end to vehicle computer deployment sketch](architecture/deployment.png)

Hardware specs, port assignments, `template.h5` + `chain.options` (for standalone C++ `sonar_live`
and `sonar_live_holoscan` without Python at run time), systemd service files, and self-test scenarios
are generated from `configs/builds/<build>.yaml` by `tools/build_from_spec.py` (`REFERENCE_DESIGN.md`,
`DEPLOYMENT.md`). Note that `deployment.png` draws a generic shared sync reference for illustration,
whereas per-build hardware truth is driven by `deployment_build.png` and `tools/build_diagrams.py`.

![Calibrating the simulator to real FLS and SAS logs](architecture/sim_calibration.png)

`tools/calibrate_sim.py` (`gpusonar/simcal.py`, `SIM_CALIBRATION.md`) exploits the linearity of
reverberation and noise power in `run_scenario`: it simulates seabed, surface and noise contributions
once, images them identically to a real FLS log, and fits non-negative per-component `offset_db`
scales (or extracts seafloor scatterer density and shadow depth from bare-seabed SAS tiles). Array
element phase/gain calibration lives separately in `gpusonar/calibrate.py` (`libs/live/src/calibrate.cpp`).

---

## Repository layout

| Path | Language / role | Key contents |
| --- | --- | --- |
| `libs/core`, `libs/io` | C++20 | `PingRecord` schema `1.1.0` (`WaveformType::Hfm = 4`, `navigation.ins`), NED math, fluid/elastic/N-layer reflections (`exp(+iwt)`, `D-272`, `sonar-3k1`), `dlpack_abi.hpp` & `cuda_graph.hpp` (D-302), `ds_float.hpp`, `SlabAllocator`, `Backend`, HDF5 reader/writer & validator |
| `libs/dsp`, `libs/recon`, `libs/sim`, `libs/detect` | C++20 / CUDA / Metal | Baseband & cuFFT/vDSP pulse compression (`dsp_cuda.cu`), `BpKernel` + `CudaGraphRunner` (`backproject_cuda.cu`), 2-stage zero-atomic synthesis (`synth_tiled.hpp`, `synth_cuda.cu`, `D-367`), `PoseRingBuffer` (`pose_buffer.hpp`, `D-377`), C++20 `MeshBVH` `PO/SBR` (`mesh_targets.cpp`, `D-367`), C++20 `acoustic_laws.cpp` (`D-378`), `WorldTexture` reverberation (`reverb_cuda.cu`, `D-371`), 2-D `own_rays.cpp` (`D-355`, `D-361`), `SPARC`-clean `refraction.cpp` (`D-332`, `D-366`), elastic $W_{pp}/W_{ps}$ `penetration.cpp` (`sonar-hpzg`), CFAR (`cfar_cuda.cu`) & `topk_gamma_tail` (`D-288`) |
| `libs/motion` | C++20 / opt-in CUDA | Cross-correlation delay estimation (`delay_cuda.cu`, `nadir_blank_factor = 1.05` default `D-368`) and SuiteSparse-free Ceres solver for ASASIN Eq. 8 (`dpc_solver.cpp`) |
| `libs/live`, `apps/sonar_live.cpp` | C++20 / CUDA / Metal | Complete vehicle live & passive library (`beamform_cuda.cu` + `CudaGraphRunner`, `imaging_profile.cpp` `D-359`/`D-362`/`D-370`, `detector_cuda.cu` `cal_s350e7` + `tail_span_m` + sidelobe/tone vetoes `D-360`/`D-369`, `doppler_cuda.cu` + 3-D `sweep_bank` demod `D-369`, fused `doa_cuda.cu` `D-356`, `elevation`, `multipath_depth`, `environment` Q72 SSP, `tracker` JPDA, `board_merge`, `tonal`, `fine_power_dlpack`) and standalone `build/bin/sonar_live` |
| `libs/holoscan_ops`, `apps/sonar_live_holoscan.cpp` | C++20 (Holoscan 4.6) | C++ Holoscan operators (`UdpSourceOp`, `LiveChainOp`, `PassiveBearingsOp` with `D-285` clock & `--listen` parity) and `build/bin/sonar_live_holoscan` (`-DSONAR_BUILD_HOLOSCAN=ON`) |
| `python/bindings/`, `python/gpusonar/` | pybind11 / Python | `_gpusonar` C++ bindings (`core` + `DLPack` + `PoseRingBuffer` + `sim_*_strength`), `environment_feeds.py` (D-299, `sonar-mhu8`), `sim/` (incl. `own_rays.py`, `refraction.py`, `reverb_relief.py`, `mesh_targets.py`, `bottom.py`, `surface.py`, `timespread.py`, `penetration.py`, `receiver.py`), `sources/` (`hsb.py`, `board_merge.py`), `recon/`, `viz/`, `pipeline.py`, `live.py`, `doppler.py`, `detect.py`, `classify.py`, `elevation.py`, `multipath_depth.py`, `buildspec.py`, `taps.py`, `holoscan_ops.py` |
| `configs/`, `examples/` | YAML / Python | `configs/sonars/` (`39` base sonars), `configs/scenarios/` (`132` shipped scenes), `examples/scenarios/` (`*_d378.yaml` monostatic Flank `3x32`, bistatic, and `330 kHz` FLS physics scenarios), `environments/`, `chains/`, `deploy/` (14 Flank & 9 FLS configs), `builds/`, `nav/`, `sediments.yaml` (incl. `CRUST1.0` rows) |
| `tools/` | Python / Bash / JS | `sonar_live.py`, `sonar_live_hsb.py`, `sonar_run.py`, `fetch_environment.py`, `build_oracles.sh`, `gallery.py`, `scenario_view.py`, `inspect_tap.py`, `build_from_spec.py`, `architecture_diagrams.py`, `software_diagrams.py`, `simulation_setup_diagrams.py`, `system_summary.py`, `flank_physics_diagrams.py`, `live_chain_timing.py`, `gpu_job.sh` |
| `tests/` | GoogleTest & pytest | `tests/cpp/` (C++20/CUDA/Metal/`PoseBuffer`/`SimAcousticLaws` GoogleTest suites) and `tests/python/` (250+ pytest files holding C++/Python, Host/CUDA/Metal, and wave-oracle parity) |
