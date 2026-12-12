# gpusonar

One GPU software suite that turns raw per-channel sonar data into images and detections
for forward-looking sonar (FLS), synthetic aperture sonar (SAS) and a long-range flank
array. Every mode runs through the same record format, the same time-domain
backprojection kernel, the same config system and the same simulator.

**Continuing the work?** Start at [`docs/handoff/README.md`](docs/handoff/README.md): the
entry point of the handoff set (state, risks, hardware, software, tests, outputs, and a map
of every other document). **New to underwater acoustics or the Flank array?** Read [`docs/FLANK_PHYSICS_PRIMER.md`](docs/FLANK_PHYSICS_PRIMER.md) (`docs/primer/*.png`) for a self-contained visual primer on digital beamforming, 3-D Vernier beams, lobes, sound-speed refraction, shadow and convergence zones, HFM Doppler, and reverberation.

**State of the project.** Everything here is software, simulation and analysis: no sonar
described in it is built, and nothing has run on a vehicle, on the Flank boards, on a DGX
Spark, a Jetson, native Apple Silicon macOS hardware, or Sensor Bridge hardware. Milestones 1 to 10 of 13 are done on the CPU, 12
(propagation and reverberation) in open-literature form (audited 2026-11-25, with `10` of `13` Bucket 3 acoustic & 3-D propagation extensions code-complete through `D-376` and all `21` remaining non-wet-end open packages specified in [`docs/ASSUMPTIONS_AND_REFERENCES.md`](docs/ASSUMPTIONS_AND_REFERENCES.md) Section 7, [`docs/FUTURE_WORK.md`](docs/FUTURE_WORK.md), and [`docs/tasks/AGENT_EXECUTION_PLAYBOOK.md`](docs/tasks/AGENT_EXECUTION_PLAYBOOK.md)), the CUDA backend has been run and benchmarked on rented NVIDIA GPUs, and a complete Apple Silicon Metal 3 + Accelerate GPU backend (`Backend::Metal`, [`docs/METAL.md`](docs/METAL.md), D-296) is implemented with 48-bit `ds_float` `< 0.05 ps` delay precision (`unconfirmed` on physical Mac hardware until run there). **Worst first, on branch `claude/gpu-sonar-suite-u289p5` (D-268 to D-379; the newest first):**
- **Since 2026-12-04 (D-323 to D-422), worst first; details in `docs/STATUS.md`, "Read first (2026-12-07)" and "Read first (2026-12-04)":** (+1) D-422 (2026-12-11): the anchored boat dropping out of `fls_170k_transit` under the D-412 36 dB self-noise is a physical margin loss (echo about 8 dB over the floor at 405-420 m, CFAR needs about 12.6 dB); diagnosed on 10 pings, no code change. (+2) D-409 (2026-12-09, `sonar-ba7d`): merged opt-in small-craft & displacement hull meshes (`sim/hull_forms.py`, `configs/meshes/hull_forms.yaml`, `boat.hull_mesh`, `tools/hull_form_ts.py`; zero shipped scenes changed). (+1) D-408 (2026-12-09, `sonar-gb8x`): fixed rolled-array `record_profile: true` `+2911 dB` cliff by padding out-of-water cone rows in `imaging_profile.cpp` and flipped `imaging_profile.record_profile` default to `true` in both engines; added dual-engine `sound_speed` (`c_record`) to `ray_depth` / `ray_depth_arcs` / `profile_depth_sigma`; `propagation.kernel_speed` stays `source` pending 5 km caustic monotonicity. (0) D-407 (2026-12-09): Wave 10 batch merge of `refs2` (four reading notes), `tsrefs` (opt-in per-bounce SBR hull roughness), `convgpu` (C++/CUDA convolution seabed as SAS default; opt-in `static_scatterers: convolution`), `metal` (Metal passive/mesh/seabed-FFT kernels, host-emulated, never compiled on macOS), and `range` (record sound speed at array depth, moving 25 records <= 4 m); fixed `KERNEL_SPEED` `ContextVar` leak and `D-406` opt-out interaction; 6-shard GPU suite and 9 SAS scene-page redraws still owed. (-1) D-380 to D-387 (2026-12-08, all opt-in, no shipped record moved): the remote-box calibration suite does not yet recover a K seabed (strict xfail; `calibrate_fls` reads a K bed about 1.1 dB low, D-387); MVDR gives about 8 times the detections of backprojection on strong echoes (opt-in, D-387); scenario keys are not checked (strict xfail, D-387); the coded Mills-cross `up_down_chirp` gives 1.1 to 1.4 deg against a 0.4 deg aim (D-380); the SAS scenes are too sparse for speckle, 0.003 to 0.12 scatterers per cell (D-384); 45 scene pages and about 44 figures wait for a GPU redraw (D-385, D-386). Built: coded transmit and rough-penetration entry refinement (D-380), calibration tools (D-381), Del Grosso, head wave and `synthesis.per_path_refracted` (D-382), the real-time tick host (D-383), a diffuse mesh term (D-384), saved 3-D scene views (D-385), `docs/tasks/VISUAL_REVIEW.md` (D-386), `docs/tasks/PROJECT_AUDIT_2026_12.md` (D-387). (0) D-365 (`sonar-0amk`): ground-up 9-lesson animated sonar physics course (`docs/SONAR_FUNDAMENTALS.md`, `docs/explainers/sonar_physics_from_ground_up.html`) and 14-stage Simulator -> `PingRecord` -> `LiveChain` / Recon bit-by-bit pipeline steppers across Flank, FLS, and SAS/InSAS (`docs/explainers/*.html`). D-366 (`sonar-b19z`, `sonar-qxbw`, `sonar-ljvs`): both `SPARC`-found `refracted`-tier faults fixed and enabled by default (`n_caustic` cumulative KMAH phase `+178.9 -> -1.1 deg` vs `SPARC` and `95.9 %` vs Bellhop; parameter-free $A_3$ Pearcey / $A_2$ Airy duct regularisation `+15.9 -> +1.5 dB` vs `SPARC`, both `test_sparc_oracle.py` `xfail`s removed; `0.0000 dB` drift on all 13 shipped `refracted` scenes). D-367 (`sonar-c0gl`): 2-stage zero-atomic deterministic sample-tiled GPU echo synthesis (`CUDA` + `Metal`, `< 1e-6` vs atomic race order, native Mac timing `unconfirmed`) and `196.6x` C++20/OpenMP `mesh_targets` (`7499 -> 38.1 ms`, `2.7e-15` rel err), both enabled by default. D-368 (`sonar-yne9`, `sonar-ya2c`): `MotionOptions.nadir_blank_factor = 1.05` default (`23.5x–25.5x` wide-window surface-glint DPCA sway/heave error cut) and `multipath_suppression: auto` on `configs/chains/sas_auv_multipath.yaml` (`-9.2 to -26.0 dB` ghost suppression across 1-row SAS and 2-row InSAS, `100.6 %` free-field sharpness). D-369 (`sonar-7ub7`, `sonar-itzy`, `sonar-ef64`, `sonar-wntj`): `LiveChain` `sweep_bank` winning-hypothesis complex demodulation for 3-D `elevation` & `SBL` DOA plus `sidelobe_veto_db = 20.0` and `tone_ridge_veto_db = 12.0` across `Host`, `CUDA`, and `Metal`. D-370 (`sonar-vu4c`): `20x–97x` faster Ping-1 `ImagingProfile` (`5840 -> 59.9 ms` on `12.7 km` 3-row) and `Coverage` (`37513 -> 1737 ms` on 11 depths) cold-start across `Host`, `CUDA`, and `Metal`. D-371 (`sonar-v4ao`, `sonar-6fc`): world-frame compound K-distributed reverberation texture (`WorldTexture`, `KS < 0.03`) across `Host`, `CUDA`, and `Metal`, enabled (`k_shape: 3.0`) on `fls_120k_cluttered_seabed` (`1 -> 0` false movers). D-372 & D-373: step-by-step agent execution specifications across all 25 remaining non-wet-end open packages (`docs/tasks/AGENT_EXECUTION_PLAYBOOK.md`), including real-time tick-driven external simulation hosting with non-stop-and-hop maneuvering ownship & reflector kinematics (`RTSIM-1..4`, `docs/tasks/REALTIME_TICK_SIMULATION_HOST.md`) and the air-gapped remote-box real-data calibration & validation suite (`CAL-1..3`, `docs/tasks/REMOTE_BOX_CALIBRATION_SUITE.md`), alongside `SIM-1..7`, `LIVE-1..4`, `COMP-1..4`, and `PLAT-1..3`. D-374 (`sonar-3rnh`, `sonar-7iy`): opt-in multi-bounce (`< 0.05 dB` vs `ImageSourceProvider` across `2 H..8 H`) and separated-bistatic (`< 0.25 dB` reciprocity at `40 m`) 3-D relief reverberation plus batched `Bellhop3DProvider.batched_eigenrays` and `audit_canyon_tl_scaling()`. D-375 (`sonar-cct8`, `sonar-uc2c`): opt-in 3-D anisotropic/correlated `volume_model: spectral_3d` (`+15.01 dB` forward-vs-backscatter shift, `< 1e-13` reciprocal, `--volume-model` in `tools/fit_sediment.py`), `slope_average: book_1d`, J&R `(13.78)` `composite`/`combined` validity warnings, and Wagner `pi^(-1/2)` pin. D-376 (`sonar-xtqu`, `sonar-9le`, `sonar-64sm`): opt-in `dahl_1999_bistatic`, ultrasonic `bragg_capillary` (`whitecap_onset_m_s`), and `time_spread.slope_tail: two_scale` (`~1.89x` `SPACE'08` steep decay tail). D-377 (`sonar-jd3h`): non-stop-and-hop maneuvering ownship & reflector kinematics across C++20/CUDA/Metal/Python (`PoseRingBuffer`, 3-D Fermat ray-triad reflector Doppler, retarded target hit-time Taylor back-shift, and Stage A1 sub-ping `navigation.ins` synthesis; L4 CUDA gate `6b17380bee3e16bc21b1ee90` `331 passed, 0 failed`; native macOS Metal `unconfirmed`). D-378 (`sonar-wn94`): native C++20 coarse seafloor, sea-surface, forward time-spread acoustic laws and OpenMP `build_reverb_power` (`libs/sim/include/sonar/sim/acoustic_laws.hpp`, `< 7e-14` analytic / `8.7e-9` Kirchhoff spline / `1.04e-15` 3-D relief `ReverbPower` parity vs Python). D-379: `make_eigenray_provider` defaults omitted `propagation.paths` to `"own"` (`0 ULP` on all 132 shipped scenarios, zero runtime Bellhop requirement for ad-hoc 2-D `eigenray` callers; `paths: "bellhop"` keeps Fortran Bellhop) and `README.md`/overview stale-Bellhop sweep. (1) FLK-3 reads "partly met" (D-329): neither deployed build holds `false_alarms_per_ping <= 0.001` at the deep 12 km site (8.2e-3 and 7.5e-3 a ping over 6000 target-free pings each, D-328, `docs/tasks/AUDIT_MEASUREMENTS.md`), so `tools/design_report.py --check` exits 1; detection is held on every seed 61 to 65 on the deployed chain. Most of the cause is found (D-339): the beams' noise is not white across the band and the hull scale draws from too few looks; the opt-in `cfar.noise_model: map` lowers the rate (baseline 7.3e-3 -> 3.2e-3, sea-state-5 alternate 1.2e-2 -> 4.3e-3; with the budget at 2e-4, 6.7e-4 and 1.4e-3) but no configuration is shown to hold 1e-3 a ping at 95 %; `map` at a budget of 2e-4 is the long-range default since D-349 (the owner), and its 10 000-ping proof does not show 1e-3 either (9 and 6 false detections, one-sided 95 % bounds 1.6e-3 and 1.2e-3; the detector before gave 82 and 71 on the same pings); it costs 0.26 to 0.32 dB on every long-range margin. (2) The depth plan's reach is continuous coverage since D-336: the reach figures quoted before (4.90 -> 8.02 km, 9.07 km, "about 9 km at 13 m") were the farthest range held, a single lobe; the +5 dB class over the 100 m shelf on the shipped 3 x 32 is held continuously to 1.80 km at 33 m (`docs/handoff/EXAMPLES.md` section 13); the trade study's committed `reach_m` values are still of the old kind (`sonar-rjto`). (3) Metal has never been compiled: the HFM re-seed switch (D-335; Metal's default stays 4, D-338), the imaging correction for a depth profile (D-337) and the steered transmit line's cone (D-344) are written for Metal, not run, and an address-space qualifier may stop the existing Metal recon and live shaders compiling (`docs/METAL.md`, `sonar-8t4c`). Nix: two derivations were built on the development machine (`acoustics-toolbox`, `gpusonar-core`); the default package and `nix flake check` were not, and no `flake.lock` is committed (D-340). (4) bellhopcxx and bellhopcuda run multi-threaded moved chain results by up to 5 dB and are not repeatable (D-331, `docs/tasks/BELLHOP_PROGRAMS.md`); bellhopcxx now runs single-threaded by default, its results inferred, not re-measured (D-333, `sonar-n3qc`). Fortran Bellhop stays the default and the CMake build now builds it (`SONAR_BUILD_BELLHOP`, a separate GPL-3 program, never linked; D-333); the default Nix outputs carry it (D-334). (5) The opt-in `refracted` tier (curved paths through a depth-only profile, FLS and SAS, both simulator engines) and the opt-in imaging correction for that profile (FLS, SAS and the 3-D FLS, on host, CUDA and, written only, Metal; D-332, D-337) are incomplete: mesh targets are not put back, the 2-D FLS needs an assumed depth (`docs/tasks/FLS_REFRACTION.md`); SPARC, a wave-solution test oracle since D-343, shows an arrival after two caustic passages with the wrong sign (178.9 degrees from SPARC's) and a near-grazing group in a gradient duct 15.9 dB too loud (cause not traced); neither is fixed, both are strict expected failures in `tests/python/test_sparc_oracle.py`. (6) Simulator stage timers and record-preserving speed-ups (D-330): the echo kernel is untouched and is 93 % of a CUDA 12 km ping; the HFM re-seed interval, 8 by default on host and CUDA since D-338 (4 on Metal; 4 everywhere before, D-335), cuts it by a quarter to a third and moved every default HFM record there by up to 2.1e-7 of the peak; `synthesis.hfm_reseed_interval: 4` gives the earlier records. (7) Results regenerated at the bottom-centre projector (D-327) and the multipath depth term made continuous (D-326) moved the depth plan and the deployed depth sigmas. (8) The FLS scenes run a classic Mills cross (D-344): 24 scenes moved to the six `fls_*_cross` sonars and six were added (132 scenarios, 39 base sonars); the default beam makes the line-array records (host bit for bit in both engines but `metadata.array_id`, CUDA to its run-to-run rounding), so no default result moved; the echo kernel gained a steered line's cone (`line_directivity`); narrow steered beams are opt-in; every beam radiates the configured source level (ours: a quarter line would be about 12 dB lower); coded transmit is not built (`sonar-j530`). (9) Environment construction in Python, ambient noise by component, a ship's source level and wind and wave feeds are in, opt-in (D-342): the feeds have never run against the live services, ISO 17208-2 was not read, and the column and variable names are `unconfirmed`. D-345 (`sonar-l9cf`): the overview documents and diagrams were swept against the tree; no code, default or result moved. D-346 (`sonar-fbv4`): `docs/SYSTEM_SUMMARY.md` and `docs/SIMULATION_SETUP.md`, generated from the tree, list what is not equivalent across families and tiers (none fixed there; `sonar-kvjc`). D-347 (`sonar-z7v9`): every Mills cross offers a 20 and a 5 degree beam with its own source level; no default beam moved. D-348 (`sonar-7gmg`): one host-made HFM result regenerated (at most 5.1e-9 dB), the CUDA-made ones left; NDBC fetched live once, Open-Meteo refused every request (daily limit) then; it ran live on 2026-12-05 after a reader fix (`8baa5da`). D-349 (`sonar-942c`): the false-alarm fix is the long-range default and FLK-3 stays partly met; six trade-study cells and four sensitivity cells go from held to not held, and eight reach-chosen depth plans move. D-350 (`sonar-1b94`): our own 2-D eigenray tracer beside Bellhop, opt-in; 16 of 35 scenes are not within 0.1 dB of Bellhop and none is switched (the owner's gate: parity on every scene). D-351 (`sonar-kvjc`): the site's wind is on the sea surface by default and unsimulated site values are said; three acceptance tests are strict expected failures that pass with the flat surface, and one deep target can give two detections on the image_source tier. D-352 (`sonar-x1jp`): the 22 seabed-origin scenes are in the surface frame with water depths that are ours; records equal to 2.0e-7 of the peak. D-353 (`sonar-87rm`): the live chain can image through a sound-speed profile in both engines, off in every shipped file. D-354 (`sonar-sd4e`): CUDA gallery regenerated under D-349 to D-352 (520.2 s on L4; 4 image_source FLS scenes move under the default wind surface, all 10 D-352 scenes within 1e-4), D-351 record-level before -> after measured across all 30 wind scenes, 33 wind/refracted scene pages redrawn on CUDA, and 132 of 132 Mills-cross scenes pass. D-355 (`sonar-1b94`, `sonar-k1gh`): our own 2-D eigenray tracer reaches 35 of 35 parity gates (0 outside; `flank_env_summer_mud_60m` passes Bellhop and 99.33 % of closed-form clusters, `fjord_static_trial_2row` agrees with step-converged PyRAM within +0.29 to +0.40 dB), `Nx2D` slices 3-D `bathymetry` per bearing, and before -> after numbers are recorded for the 10 unconverged Bellhop scenes (`docs/tasks/BELLHOP_NBEAMS_STUDY.md`; `paths: own` stays opt-in). D-356 (`sonar-95wk`, `sonar-99lx`, `sonar-8t4c`): cgroup CPU quota awareness and fused SBL DOA cut the `a10g-large` gate 4900 -> 10 ms (`test_doa.py` 631 -> 9.5 s), 0-ULP AVX2 4-channel synthesis and vectorised rough-surface scattering cut `flank_static_trial_2row` 1081 -> 413 s and 2175 -> 823 s on L4, and four Metal shader defects are fixed (`docs/METAL.md`). D-357 (`sonar-5scv`): opt-in `cfar.cell_false_alarms_per_ping` and `cfar.hull_false_alarms_per_ping` prove `FLK-3 <= 1.0e-3` at one-sided 95 % over 10 000 pings on both builds (`cal_s350e7`: 4 and 3 in 10 000, bounds 9.15e-4 and 7.75e-4, at -0.106 dB vs D-349; default unchanged). D-358 (`sonar-lmxz`): opt-in `cfar.tail_span_m`, `time_spread.max_spacing`, `time_spread.coherence_length: dahl`, and `cfar.background: smallest_of` resolve the rough-surface tail 2nd detection and all three D-351 expected failures when opted in (`docs/PHYSICS_NOTES.md` Sec. 52; defaults unchanged). D-359 (`sonar-cqy6`): `LiveChain` `imaging_profile` runs device-resident on CUDA (`cuda_graph: true` supported) and Metal Unified Memory in both engines (`flank_12km_deep` C++ 241.23 -> 80.99 ms/ping, Python 640.05 -> 139.77 ms/ping on L4, `fls_120k_live_thermocline` C++ 77.83 -> 20.78 ms/ping; off in shipped files). D-360 (`sonar-5scv`, `sonar-lmxz`, `sonar-rjto`, `sonar-brpp`): owner-approved promotion of `cal_s350e7` + `tail_span_m: 60.0` to `LONG_RANGE_CFAR` (`FLK-3` now `"met"`, `tools/design_report.py --check` exits `0`, trade study regenerated with continuous reach on HF job `6b15c921dccc34da945b002d`, `-0.106 dB` and 4 main + 31 credit cells lost vs D-349), `cfar.background: smallest_of` on `flank_face_2x32`, and `time_spread.coherence_length: dahl` on `>= 170 kHz` FLS transit/traffic scenes (removing all three D-351 expected failures). D-361 (`sonar-1b94`, `sonar-k1gh`, `sonar-brpp`): all 35 `eigenray` scenarios switched to `propagation.paths: own` and converged `n_beams` set on the 10 unconverged scenes (`flank_12km_ocean_front` `8040` beams, 1 -> 2 ship tracks; Fortran Bellhop preserved in oracle tools). D-362 (`sonar-cqy6`, `sonar-brpp`): `chain.imaging_profile: {mode: scene}` enabled uniformly across all 23 shipped backprojection deployment files including 12 km builds (`< 5 ms` flat-profile fast path; `+12.9 ms/ping` L4 `cuda_graph`). D-363 (`sonar-20rn`): interactive 3-D and time-domain HTML physics explainers (`docs/explainers/*.html`) and `docs/PHYSICS_NOTES.md` Secs. 53-56. D-364 (`sonar-fhbv`): unified `flank` naming and `FLK-1`–`FLK-4` requirement IDs across all configs, tools, tests, docs, and diagrams. D-410 (`sonar-gb8x` Part 1, owner 2026-12-09): bounce-aware `[-1, +1]` interval-max `profile_depth_sigma` in C++ and Python, and `propagation.kernel_speed: record` default (`source` opt-out). D-411 (`pkg/w10-sasambig`, `sonar-v6rn`, owner 2026-12-09): default SAS along-track ambiguity weight (`-20 dB`, `max_widening: 1.2`) and `sas_minsas120` swap on all 11 `sas_auv` scenes (`1,185` passed on HF L4). D-412 (`pkg/w10-flsnoise`, `sonar-lhd7`, owner 2026-12-09): flat `36 dB` FLS/SAS receiver self-noise default (`self_noise_rng` isolated) and `fls_330k_3d` multiscale avoidance (`83 passed, 1 xfailed` on HF L4); all 8 Wave-10 branches merged. D-421 (`pkg/w11-elerr`, owner 2026-12-10): opt-in `receive.element_errors` (`gain_db_rms`, `phase_deg_rms`, `position_m_rms`, `seed`; `ours, unconfirmed`, off by default) across FLS, SAS, and Flank in both engines plus `calibrate.estimate_element_gain_phase`. D-420 adds optional schema 1.2.0 environment sections and range-dependent live imaging. GPU validation remains open.
- **Two array options for the vehicle face, and the projector (D-320 to D-322, 2026-12-03; ours unless named):** the **default** build stays `flank_face_3x32` (three rows of 32 at 0.15 m, 4.8 m rows, 96 channels, 12 boards, 235.9 Mbit/s); the **alternate** `flank_face_3x40` family (`_2ring`, `_4ring`, `_8k`, `_ss5`: three rows of 40 at 0.09 m, 3.6 m rows, 120 channels, 15 boards, 294.9 Mbit/s; `docs/tasks/face3x40_study.json`) is documented and tested beside it (the owner: "leave both options documented and tested so we dont have to run again"). Worse first, measured at 12 km at the deep site, sea state 3, five seeds (`docs/tasks/face3x40_deep12_eval.json`, [`docs/tasks/FACE_3X40_STUDY.md`](docs/tasks/FACE_3X40_STUDY.md)): with one T170 ring at 197 dB the 3 x 40 does not hold the resolved hulls (closing 19/30, oblique 20/30 pings; the 3 x 32: 27/30, 30/30); the 7-9 kHz mode at 197 dB fails; and the shipped 3 x 32 sea-state-5 alternate, "met" on one seed since D-293, fails the acceptance at seed 62 over five seeds (closing 21/30, oblique 19/30). Two rings (203 dB, 4-6 kHz) hold every target on every seed on the 3 x 40 (hulls +5.17 / +4.93 dB), four rings (210 dB, 5-8 kHz) too (+10.43 / +10.76 dB). The projector is the Neptune T170 free-flooded ring (D-320; its sheet via secondary): one ring at 197 dB on the baseline, a vertical stack of two at 203 dB on the sea-state-5 alternate, four at 210 dB on `flank_face_3x40_4ring`. By the sheet one ring gives 192.5 / 196.5 / 197.5 dB at 4 / 5 / 6 kHz and no level above 6 kHz is on record: the levels used are the owner's and unconfirmed; the baseline's 10.6 % duty is over the ring's 10 % rating. It sits at the bottom centre of the face, `[0, 0, 1.0]` m (D-321; the owner's statement, the exact offset unconfirmed): the simulated direct sound at the nearest hydrophone of the 3 x 32 is 208.7 dB re 1 uPa, +38.3 dB over full scale (`docs/design/direct_sound_study.json`), a point-source figure that overstates a vertical-axis ring by an amount not on record; overload recovery and preamp protection are open hardware questions. The superseded `2 x Massa TR-1075D` pair and the placeholder position `[4, 0, 0]` m are history.
- **A supplied sound-speed profile states where it came from (`sonar-gjtk`, D-324; the moved default accepted by the owner on 2026-12-03, "Wider depth sigmas is fine."):** `sound_speed.source: measured | climatology | none`; the face builds' climatology carries a climatological spread (6 / 7 / 7 / 7 / 4 m/s, ours, unconfirmed, not read from an atlas; refused under 3 m/s); the own-ship sound speed is checked against the profile (`svs_check`); a cast's sigma grows with range and with distance from the cast. Worse first: on the 12 sweep cases the median stated depth sigma goes 51.6 -> 97.4 m and four right "submerged" calls are lost with the three wrong ones (`docs/tasks/DEPTH_RANGE.md` DR.10, `docs/PHYSICS_NOTES.md` Sec. 46, `docs/CONFIGURATION.md`). Metal was not run; the 90-case depth grid was not run on the deployed chain (D-327 regenerated it on the stripped chain, `docs/tasks/DEPTH_RANGE.md` DR.12); the five 3 x 40 builds carry the same labelling since D-325, their depths not measured.
- **12 km no-dive depth with anchored `pre_mission` climatology & clean-room ocean feeds (`D-293`, `D-299`, Q71/Q72; the profile's sigma superseded in part on the branch by the item above):** `flank_face_3x32` and `flank_face_3x32_ss5` ship with `sound_speed: {rung: pre_mission, profile_file: temperate_climatology.yaml, anchor_local: true}` (`unconfirmed` operational feed, `sonar-971n`), cutting 12 km median `|dz|` `148.8 -> 16.4 m` and `sigma` `±2479 -> ±70 m` (`submerged >= 60 m` separated in `9/24` cases at 12 km and `15/24` at 8 km vs `0/24` on `rung: local`; reproduced 2026-12-03 by `tools/refraction_depth_study.py` `q72_study`, 40 cases at 12 km). **What that study assumed:** its "true" oceans are the climatology itself lightly perturbed (+3 m/s surface warming, the thermocline 15 m deeper or shallower with a 25 % steeper or weaker gradient, a 2.2 m/s mode-1 anomaly), so the climatology is close to the truth by construction; the depth is computed from the true ray's own launch angle (no stacked-row angle measurement, no angle noise in the estimate); and the uncertainty studied (`sigma_profile_m_s` 2.0/2.5/2.5/0.4/0.4/0.4 at 0/50/200/250/600/1000 m, sample 0.1 m/s) is not the one shipped in the builds (2.0/2.5/1.5/0.8/0.5 at 0/50/200/600/1000 m, sample 0.2 m/s). The builds' own coverage site (`shelf_100m_sand`, 100 m of uniform water) is outside it: there the supplied profile's gradient is wrong (−0.113 /s between 50 and 200 m against none), which by straight arithmetic g r² / 2c = 0.113 × 1700² / 3000 = 109 m at 1.7 km; through the anchored profile as shipped (own depth 30 m) the chain's own ray-arc depth is off by +28.6 / +11.2 / +15.7 / −6.6 m for targets at 10 / 30 / 60 / 90 m (reported refraction sigma 34 / 43 / 49 / 25 m). The profile choice is unchanged. Clean-room `WOA23`/`Argo`/`GEBCO`/`CRUST1.0`/`TEOS-10` 75-term ingestion and smooth `cast_anchor_local` live AUV dive blending (`python/gpusonar/environment_feeds.py`, `tools/fetch_environment.py`, D-299 & `sonar-mhu8` closed) are ready once an operational feed is named (`sonar-971n`), while unmeasured deep eddies (`> z_own + 75 m`) still bound worst-case single-ping `|dz|` to `564 m` and single-thread Ping-1 `coverage` ray-fan tracing across all 11 candidate own depths takes `~20.6 s` (`1.49 s` per depth after `RayStepper` periodic-cycle acceleration in `D-297`, down from `~125 s`; `~0.00 s` cached thereafter).
- **Default `cfar.hull_span_m: 100.0` (`D-293`, Q67), `cal_s350e7` + `tail_span_m: 60.0` (`D-360`), `classify.max_step_fraction: 0.65` (`D-292`, Q64), and Sea State 5 alternate (`D-293`, Q68):** long-range Flank deployments enable `cfar: {hull_span_m: 100.0, hull_highlights: 5, noise_model: map, false_alarms_per_ping: 3.5e-5, cell_false_alarms_per_ping: 5.0e-6, hull_false_alarms_per_ping: 2.0e-6, tail_span_m: 60.0}` (`D-360`, proving `FLK-3 <= 1.0e-3` at one-sided 95 % across 20,000 target-free deep-site pings: `4 / 10,000` on `flank_face_3x32` SS3, bound `9.15e-4`; `3 / 10,000` on `flank_face_3x32_ss5` SS5, bound `7.75e-4`; `FLK-3` is `"met"` and `tools/design_report.py --check` exits `0`), gaining `+2.1..+3.4 dB` on resolved 100 m hulls, collapsing `[9..9] -> [5..5]` split detections, and fixing 12 km `closing` `multipath -> mover`, at the cost of `-0.106 dB` on 3-row planning thresholds vs D-349 and merging same-beam contacts `< 100 m` (or absorbing a second contact `< 60 m` behind if `> 6 dB` weaker). `classify.max_step_fraction: 0.65` (`rule: "hop"`) demotes the single-step stationary wake-hop false mover (`fls_170k_traffic` `2.54 m/s` on `11 m` jump -> `uncertain`), and `time_spread.coherence_length: dahl` on `>= 170 kHz` FLS scenes (`D-360`) gives `3/3` seeds `mover` with `0` false movers on `fls_170k_traffic`, alongside the 9 tuned FLS deploy files (`D-292`, `D-303`, `D-304`, Q65: `pool_fls_p4_2v` speckle `[127] -> [13]`, `pool_fls_l12_5d` resolving `5/5` `< 0.04 m`, plus `fls_400k` and `fls_330k_3d`). `flank_face_3x32_ss5` (`4 s` `203 dB` HFM) holds Sea State 5 (`12.6 m/s` wind: `closing` `5/6` `+1.22 dB`, `oblique` `4/6` `+0.56 dB`; `30/30` and `30/30` over five seeds with the hull scale on the deployed chain) at a `3.0 km` monostatic blind range, `19.1 %` duty (a ping every `20.93 s`), and, since 2026-12-03 (the owner), a vertical stack of two Neptune T170 free-flooded rings in phase (`2 x Neptune T170 (vertical stack)`; the baseline: one ring). Uncertain first: by the sheet as read (via secondary) one ring gives `140 + 20 log10(750) = 197.5 dB` at its 6 kHz resonance at the 10 % duty rating and `192.5 / 196.5 dB` at `4 / 5 kHz`; the pair `203.5 dB` at 6 kHz, but the alternate's `19.1 %` duty is nearly twice the rating, so `203 dB` there is `unconfirmed` (constant average power, ours: `543 V`, `195.7 / 199.7 / 200.7 dB`); the simulation assumed `203 dB` in every direction from a point. The stack is uniform in bearing and narrows only in elevation (`-0.2 / -0.3 / -0.5 dB` at 10°, `-1.8 / -3.0 / -4.6 dB` at 30° at `4 / 5 / 6 kHz`, spacing `0.15 m` `unconfirmed`). Superseded: the former side-by-side `2 x Massa TR-1075D` pair (`0.19 m` apart) was down `-3.1 / -5.3 / -8.7 dB` at `±30°` and `-14.4 / -16.4 / -6.4 dB` at `±60°` in bearing at `4 / 5 / 6 kHz`; that loss does not apply to the stack (`FLK-3` scoped `"met"` since D-360, `design_report.py --check` exiting `0`; `"partly met"` from D-329 to D-359; the evidence and what was not measured are printed beside it in `docs/DESIGN.md`: the summer-mud site is out of scope, and the planner holds each class at its own own depth, one depth for both classes not run).
- **Completed across D-268–D-303:** all `42/42` Flank `--self-test` trials pass directly against true range (`predicted_range_bias_m: None`, L4 `job 6b0e04e354072e8b7173bdea`), `multipath_depth` achieves `0/60` dishonest deep-water cases (`job 6b0d455854072e8b717244ad`), sub-critical reflection & Bellhop `.arr` phases use `exp(+i omega t)` (`0.59 dB` vs `4.44 dB` median against Pekeris modes, D-272), GPU `sweep_bank` runs `1.7–2.3x` faster (`D-287`, `job 6b0e96446c5d61fff192f809`), `HsbLiveApp` and `HsbSourceOp` clamp `pages <= 4096` for 8/12-board streams (`D-291`), per-board `tx_mark` alignment, `clock_scale_range`, `omega x L` lever-arm velocity, and `GSFB` `FLAG_TEMPLATE` `short_range` streaming are in both engines (`D-291`), planar-wall & bed multipath ghost classification and plain-chain CUDA resident fine maps are in place (`D-292`), C++ `Coverage` includes volume reverberation and opt-in K-clutter Sommerfeld tails (`D-294`), `--plan-by reach` extends `shelf_100m_sand` `xl_auv` reach `4.90 -> 8.02 km` (`D-294` (D-294's "reach": the farthest range held, gaps allowed, a single-lobe figure; since sonar-9c0x reach is continuous coverage, `docs/handoff/EXAMPLES.md` section 13)), non-singular `(U, W)` N-layer reflection + `.brc` + J&R `13.26`/`M.36–M.47` layered scattering + elastic `W_pp/W_ps` transmission + `bounce.exe`/`krakenc.exe`/`scooter.exe` wave oracles are verified (`D-300`), 3-D `TriangleMesh` Kirchhoff `PO` + 2/3-bounce `SBR` + `MeshBVH` shadows + `receive.analog_filter` & `receive.impairments` + `sas_uhf_600k` / `fls_400k` are added (`D-301`/`D-303`), zero-copy DMLC `DLPack` v1.0 (`kDLCPU`/`kDLCUDA`) + opt-in `cuda_graph` (`CudaGraphRunner`) are wired into `BackprojectSession` and `LiveChain` (`D-302`), and formed-beam 3-D layouts (`docs/layouts/formed_beams_3d.png` + all `108 × 4` scenario views) and CUDA Doppler audio (`job 6b0f647454072e8b71760e82`) are committed (`D-290`, `D-295`, `D-297`, `D-303`).
The latest full GPU suite on record (2026-12-07, D-364 to D-371 on `pkg/d364-d371-staging`) is **5429 passed, 127 skipped, 10 xfailed, none failed** on one tree, `58b2a4d9`, in one pass (`6b16bfd5c52f6959271761c4`, `6b16bfd6c52f6959271761c6`, `6b16bfd6c52f6959271761cb`, plus `GPUSONAR_SLOW_ORACLES=1` job `6b16bfd4c52f6959271761be` 105 passed, 0 failed; targeted L4 CUDA gate `6b17380bee3e16bc21b1ee90` on `50fcc8b8` for D-374 to D-377: 331 passed, 0 failed; before it on `158cfe09` at D-354 to D-359: **5382 passed, 126 skipped, 13 xfailed, none failed**; before it at D-350's amendment: **5342 passed, 112 skipped, 17 xfailed, none failed** on `d7626b1`; `docs/STATUS.md`, "Full GPU suite history"). Before it batch 8 (D-349 to D-353): 5303 passed, 112 skipped, 9 xfailed, counted over two trees and not in one pass (three tests failed first in shard 2, all the false-alarm default's moved thresholds, and were fixed; `docs/STATUS.md`, "Full GPU suite history"). Before it batch 7 (D-345 to D-348): 5012 passed, 109 skipped, 8 xfailed (two tests of the design document's check failed first in shard 2 and were fixed; one speed bound of `test_doa.py` fails on `a10g-large` and passes on `l4x1`, cause not found; `docs/STATUS.md`, "Full GPU suite history"). Before it batches 5 and 6 (D-338 to D-344): 4838 passed, 109 skipped, 7 xfailed, and batch 4 (D-333 to D-337): 4613 passed, 61 skipped, 5 xfailed, and batch 3 (D-330 to D-332): 4527 passed, 57 skipped, 5 xfailed, each over two trees after first-pass failures. The last on one tree with nothing failed: **4307 passed, 48 skipped, 5 xfailed** on `a65dd11` (D-321 to D-325). Before them three CUDA shards on Hugging Face Jobs gave (**4199 passed, 48 skipped, 6 xfailed, none failed** on `1892cc2`, 2026-12-03, jobs `6b1149dbee94d665b6fe58fd`, `6b1149dbcffacbec9ab42243`, `6b1149dcee94d665b6fe5901`; before it **3842 passed, 47 skipped, 4 xfailed, none failed** at D-297 `b60f4b5`, jobs `6b0fe346ae6e90e29ff9fa1c`, `6b0fe347ae6e90e29ff9fa20`, `6b0fe347219d723235d371a0`; D-289 at `b965256`: `3771 passed, 47 skipped, 4 xfailed`; D-283: `3695 passed`; D-282: `3692 passed`; D-267: `3567 passed`; [`docs/STATUS.md`](docs/STATUS.md)), the opt-in
3-D propagation tier and the slow Bellhop3D checks included; the first suite on the fifth batch had
failed 4 tests, because new device code had made two programs built from one library disagree in the
last digits on the GPU (fixed, with a test that guards it, D-245); the
whole CPU suite has not been
rerun on the present tree (last whole run on record: the tree of D-157, 157 of 157 ctest
entries). Since D-227 the shipped sites state their boundary scattering (illustrative values) and the
depth plan and the coverage pictures include it: the +5 dB class over the 100 m shelf reaches
1.80 km in the depth plan of the shipped 3 x 32, held continuously from the first range evaluated (own depth 33 m, -3.29 dB at 12 km; since sonar-9c0x reach means continuous coverage and, where no own depth holds a class at 12 km, the plan is by reach, which here gives the same 33 m, `docs/handoff/EXAMPLES.md` section 13; the figures quoted before, 9.07 km at 5 m before D-321 and 8.34 km at 13 m, were the farthest range held, a single lobe; the trade study's `docs/design/flank_trade_study.json` was regenerated with continuous reach in D-360, job `6b15c921dccc34da945b002d`) and the +25 dB classes stay noise-limited at 12 km; the
free-field link budgets have no site and stay noise-only, and say so. A trade study per site and
class (D-233; `docs/design/flank_trade_study.md`, illustrative sites, assumed target strengths) finds
the +5 dB class short of 12 km at every site with the shipped three rows of 32, and at three sites no
variant tried reaches it; by that model the +25 dB classes are met at four of six sites on the baseline, and since D-360 `FLK-3` (`"met"` from D-360 to 2026-12-08, `"partly met"` from D-329 to D-359 and again since 2026-12-09 for range errors in real-site summer water: `docs/tasks/PROFILE_RANGE.md`) is scoped (`P_d >= 0.5`, `false_alarms_per_ping <= 0.001`) to non-shadow waters up to Sea State 3 (`6.9 m/s` wind) on the baseline (`2 s` `197 dB` HFM) and up to Sea State 5 (`12.6 m/s` wind) on the alternate `flank_face_3x32_ss5` (`4 s` `203 dB` HFM, a vertical stack of two Neptune T170 rings since D-320, level `unconfirmed`). The sweep's Doppler
bank exists in the live chain as an option (D-232) and with its default combiner lowers every target's
margin by 3.4 to 5.3 dB on the scenes measured, so it stays off; an opt-in CFAR combiner and a tone path
(D-237) give the movers their margin back. **The simulator's boundary reverberation applied Doppler as one
shift at the record's centre frequency where each frequency should shift (D-249); fixed, and the
per-frequency law the default, since D-251 (the owner: "FIx it").** Since D-292 and D-303 (`Q64`, `Q65`), `classify.max_step_fraction: 0.65` (`rule: "hop"`) demotes the single-step stationary wake-hop false mover on `fls_170k_traffic` (D-297's gallery still keeps `1` false mover there, `seed=42`: a wake hopping across intermediate clusters), and all nine
forward-looking sonars have tuned deployment files (`fls_120k`, `170k`, `300k`, `330k`, `330k_3d`, `400k`, `750k`, `l12_5d`, `p4_2v`, with `look: boresight`). With the Doppler bank on, the chain costs 1.9 to 3.2 times its cost a
ping on an NVIDIA L4 since D-287 (`0.213 / 0.250 s` on `flank_patrol` and `0.152 / 0.188 s` on `flank_far_mover`, job `6b0e96446c5d61fff192f809`). Every shipped SAS scene
but one (`sas_auv_multipath`) is free field: no surface or bed multipath (D-201). [`docs/STATUS.md`](docs/STATUS.md) says
what works, how each part was checked, and lists what is open or known to be wrong;
[`docs/RESULTS.md`](docs/RESULTS.md) has the numbers.

**Pictures, formed 3-D beams, and sound of every scenario** (D-248, D-253, D-290, D-295, D-297, D-303): **the 132 scenarios of 2026-12-04** carry committed geometry and transmission-loss diagrams (`docs/scenarios/<name>.png`), 2-D eigenray/bounce/signal pages (`docs/figures/scenes/<name>.png`), 3-D formed-beam sector corridor and target-bearing perspective figures (`docs/figures/scenes/<name>_3d.png`, upgraded in D-297), and interactive `three.js` 3-D WebGL scenario and volumetric beam pages (`docs/figures/scenes/<name>.html`, `--three cdn`; the nine realistic-environment twins of sonar-umqd, 2026-12-08, have their geometry diagrams and wait for the next GPU gallery run for the other three views; offline `three.js` vendored under `third_party/three/`), indexed in [`docs/SCENARIO_ATLAS.md`](docs/SCENARIO_ATLAS.md) and [`docs/figures/scenes/index.html`](docs/figures/scenes/index.html). All 4 slow Doppler tone-and-sweep scenes have verified CUDA traces and `228` WAVs (`job 6b0f647454072e8b71760e82`, D-295), while human listening review remains open (`docs/tasks/VISUALIZATION.md`).
Since D-253 the same page can draw the live chain (`tools/scenario_view.py NAME --chain`, with
`--chain-engine python|cpp|both` and `--chain-full`). Every array's hydrophone geometry, formed sector beam bank (`docs/layouts/formed_beams_3d.png`), and 3-D beam pattern across all 39 base sonars is documented in [`docs/HYDROPHONE_LAYOUTS.md`](docs/HYDROPHONE_LAYOUTS.md) (`docs/layouts/overview_all_sonars.png`, `docs/layouts/flank_arrays.png`, `docs/layouts/beams_3d_gallery.png`, `docs/layouts/beams_3d_steered_and_vernier.png`, and the offline interactive WebGL explorer [`docs/layouts/beams_3d_viewer.html`](docs/layouts/beams_3d_viewer.html)).

## What is in it

- **One record format** (HDF5, schema 1.1.0; reads 1.0.0 and 1.1.0) between every source and every stage, with
  taps after any stage that are themselves sources, plus zero-copy borrowed DMLC `DLPack` v1.0 (`kDLCPU` / `kDLCUDA`) views.
- **Three compute backends (`Host` OpenMP, `CUDA` with opt-in `cuda_graph` steady-state replay, and `Apple Metal` [`docs/METAL.md`](docs/METAL.md))**: time-domain backprojection for forward-looking sonar, stripmap and rail
  SAS, and 3D near-field imaging of buried objects; conditioning, pulse compression,
  motion estimation from the data (Ceres), ray culling, sessions that keep samples on the
  device (48-bit `ds_float` double-single delay/phase precision on Metal 3).
- **A long-range chain for a towed or hull-mounted line array** (`libs/live`, in C++ and
  mirrored in Python): board synchronisation (including `tx_mark` alignment and `clock_scale_range`), beamforming (backprojection with `chain.imaging_profile: {mode: scene}` default across all 23 backprojection deploy files since D-362/D-370, far-field,
  MVDR, sparse Bayesian bearings, and `sweep_bank` winning-hypothesis 3-D demodulation plus `sidelobe_veto_db` / `tone_ridge_veto_db` guards across Host, CUDA, and Metal since D-369), a 3-scale detector (`cfar.hull_span_m: 100.0`, `cal_s350e7`, and `tail_span_m: 60.0` default on long-range Flank since D-360) with a stated false-alarm budget, tracking (`association: jpda` opt-in),
  classification (`max_step_fraction: 0.65` wake-hop guard and opt-in planar-wall/bed multipath ghosts), a report per ping. For two or three stacked rows: elevation and depth
  (honest in shallow water since D-268/D-280, and using anchored `pre_mission` climatology on 3-row Flank face builds since D-293, with `environment_feeds.py` `WOA23`/`Argo`/`GEBCO` + `cast_anchor_local` live CTD blending). Depth from the timing of the surface echo (`0/60` dishonest deep-water cases on the 2 s HFM sweep, D-280; opt-in). Rays through the sound-speed profile the
  vehicle holds. A coverage picture (with boundary and volume reverberation plus opt-in K-clutter tails in both Python and C++). Passive bearings
  and tonal analysis (Goertzel lines, DEMON). The same program runs on a simulation, a
  recording, an emulated board over UDP (including mixed-window `GSFB` `FLAG_TEMPLATE` `short_range`), and as Holoscan operators.
- **A simulator** with four propagation tiers in general use (`free_field`, `image_source` with
  opt-in tilted beds, walls, and N-layer `(U, W)` `layered_reflection`, `sediment` interface with `constant | fluid | rough` & elastic `W_pp/W_ps` transmission, and `eigenray` running our clean-room C++20/NumPy `own_rays` curved-ray solver by default across all 35 `eigenray` scenarios and `make_eigenray_provider` since D-361/D-379, with external Fortran Bellhop / `.brc` kept via `paths: bellhop` as an opt-in credibility oracle) and two opt-in tiers (`eigenray3d`: eigenrays over a 3-D bed from Bellhop3D, run as a separate program; `refracted`: curved paths through a depth-only profile for FLS and SAS, in both simulator engines with cumulative KMAH `n_caustic` phase and $A_3$ Pearcey / $A_2$ Airy caustic regularisation, `0` `SPARC` `xfail`s since D-366), 2-stage zero-atomic deterministic tiled GPU echo synthesis (`CUDA` + `Metal`, D-367), non-stop-and-hop maneuvering ownship & reflector kinematics (`PoseRingBuffer`, 3-D Fermat ray-triad Doppler, retarded target hit-time back-shift, and Stage A1 sub-ping `navigation.ins` across `Host`/`CUDA`/`Metal`, D-377), reverberation from bottom (including J&R `13.26` & `M.36–M.47` stratified sediments, opt-in 3-D `spectral_3d` volume scattering D-375, multi-bounce/bistatic 3-D relief D-374, world-frame `WorldTexture` K-clutter D-371, and native C++20 `libs/sim/src/acoustic_laws.cpp` D-378),
  surface (`dahl_1999_bistatic`, ultrasonic `bragg_capillary`, `two_scale` tail D-376) and volume, time, angle and frequency spreading of bounce paths, 3-D triangle-mesh Kirchhoff `PO` + 2/3-bounce `SBR` + `MeshBVH` target-cast seabed shadows (`196.6x` C++20/OpenMP `libs/sim/src/mesh_targets.cpp` and `python/gpusonar/sim/mesh_targets.py`, D-367), targets and
  specular shapes, one-way sources, noise with a spectrum and array coherence, the
  projector's direct sound, receiver overload, analog front-end filters (`receive.analog_filter`), and I/Q impairments (`receive.impairments`), a basin's late reverberation, and sound
  speed that changes with range. Checked against APL-UW TR 0702 section by section, external wave oracles (`Bellhop`, `Bellhop3D`, `KRAKEN`, `bounce.exe`, `krakenc.exe`, `scooter.exe`, `sparc.exe` (pulses in the time domain, D-343, D-366), `PyRAM`), and
  three sets of measured channel soundings; `10` of `13` Bucket 3 acoustic & 3-D extensions are code-complete through `D-376` and the remaining items are specified in [`docs/ASSUMPTIONS_AND_REFERENCES.md`](docs/ASSUMPTIONS_AND_REFERENCES.md) Section 7 and [`docs/FUTURE_WORK.md`](docs/FUTURE_WORK.md).
- **Designs traced to config files**: 120, 170, 300, 330, 400 and 750 kHz forward-looking sonars (each as a line array and as a classic
  Mills cross with a vertical transmit line, `fls_*_cross`, which the FLS scenes run since D-344; the 3-D `fls_330k_3d`), a
  MINSAS-class 120 kHz and UHF 600 kHz SAS (`sas_minsas120`, `sas_uhf_600k`), and a 4 to 6 kHz long-range array on Flank boards as a staged build
  (a one-row prototype, a static frame, the vehicle's face with one to three rows plus the 4 s 203 dB Sea State 5 alternate), with
  link budgets, a depth planner, projector requirements, parts lists and checklists
  generated from each build's spec.

The repository also holds the older `trajectory_classifier` Python package, which is
unrelated to the sonar suite.

## Build and test

Requirements (Ubuntu 24.04 names): `cmake ninja-build g++ libhdf5-dev libeigen3-dev
libgtest-dev libomp-dev`, Python 3.10+ with `pybind11 numpy scipy h5py pyyaml pytest`.
A CUDA toolkit (Linux/NVIDIA) or Xcode Metal 3 + Accelerate toolchain (Apple Silicon macOS, [`docs/METAL.md`](docs/METAL.md)) is optional.

Motion estimation needs Ceres Solver built **without SuiteSparse** (SuiteSparse is GPL and
the Ubuntu Ceres package links it):

```bash
git clone -b 2.2.0 https://github.com/ceres-solver/ceres-solver && cd ceres-solver
cmake -S . -B build -G Ninja -DSUITESPARSE=OFF -DCXSPARSE=OFF -DLAPACK=OFF -DGFLAGS=OFF \
      -DMINIGLOG=ON -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF -DUSE_CUDA=OFF \
      -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_INSTALL_PREFIX=/opt/ceres-nosuitesparse
cmake --build build && sudo cmake --install build
```

Without it the suite still builds; motion estimation is left out and its tests skip.

All 2-D `eigenray` scenarios (`40` of `40`) and `make_provider("eigenray", ...)` run our clean-room C++20/NumPy `own_rays` solver natively by default (`propagation.paths: own`, D-361, D-379), so **135 of 141 shipped scenarios run with no `gfortran` or `bellhop.exe` installed**. For the 6 opt-in 3-D `eigenray3d` scenarios (`Bellhop3D`), the `paths: bellhop` credibility-oracle tests, and stratified-profile `depthplan.py` runs, Fortran Bellhop and Bellhop3D (Acoustics Toolbox, GPL-3) are built automatically by the same CMake build when `gfortran` and `make` are installed (`apt-get install gfortran make`; macOS: `brew install gcc`, not tried). The build fetches the toolbox at a pinned revision (network needed; offline: `-DSONAR_BELLHOP_SOURCE_DIR=<local checkout>`) and builds `bellhop.exe` and `bellhop3d.exe` as separate programs into `python/gpusonar/_bin` (git-ignored). Nothing of it is linked into the suite. Without `gfortran` the build goes on and warns once that `eigenray3d`, `paths: bellhop` oracle checks, and SSP `depthplan` runs will skip unless `GPUSONAR_BELLHOP` / `GPUSONAR_BELLHOP3D` names an executable. `-DSONAR_BUILD_BELLHOP=OFF` switches it off (`docs/OPEN_SOURCE.md` 3.18, 3.20).

```bash
tools/test.sh            # configure, build, run GoogleTest and pytest (the whole suite)
```

The whole Python suite takes a long time on a small machine and needs several GB of
memory. To run parts of it:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSONAR_ENABLE_CUDA=OFF && cmake --build build -j3
ctest --test-dir build -E pytest --output-on-failure        # the C++ tests only
PYTHONPATH=python python3 -m pytest tests/python/test_detector.py -q      # one Python file
GPUSONAR_SIM_ENGINE=numpy PYTHONPATH=python python3 -m pytest tests/python/test_sim.py -q   # the NumPy reference engine
```

Tests that need something external skip without it. The switches:

| Variable | What it enables |
| --- | --- |
| `GPUSONAR_BELLHOP=/path/to/bellhop.exe` | Fortran Bellhop for `paths: bellhop` oracle cross-checks (`test_own_rays_vs_bellhop.py`, `test_bellhop*.py`) and stratified `depthplan.py` (`tools/build_oracles.sh` builds it; all 2-D `eigenray` scenarios run natively via `own_rays` without it). Unset: the built-in program of the CMake build, else PATH |
| `GPUSONAR_KRAKEN_DIR` | the rays-against-normal-modes cross-check and `scooter.exe` / `sparc.exe` under `Scooter/` |
| `GPUSONAR_BELLHOP3D=/path/to/bellhop3d.exe` | Bellhop3D: the seamount comparison and the 6 opt-in `eigenray3d` scenarios (`flank_seamount_3d` and siblings; without the variable, `bellhop3d.exe` beside `bellhop.exe` is used) |
| `GPUSONAR_SLOW_ORACLES=1` | the `eigenray3d` tier's 8-minute acceptance test against Bellhop3D and the 6 slow `SPARC` time-domain comparisons (not part of the suite) |
| `GPUSONAR_REQUIRE_ORACLES=1` | an oracle test (Bellhop, Bellhop3D, KRAKEN, SPARC, PyRAM) that would skip fails instead; without it the run ends with a line counting the oracle skips (`tests/python/oracle_gate.py`; `GPUSONAR_ORACLES=1 tools/gpu_job.sh` sets it) |
| `GPUSONAR_PICMUS_DIR` | the PICMUS ultrasound benchmark (`tools/fetch_picmus.py`) |
| `GPUSONAR_UACR_DIR`, `GPUSONAR_WATERMARK_DIR`, `GPUSONAR_SMARTOCEAN` | the measured channel data sets (`tools/fetch_channels.py`; not in the repository, see `docs/OPEN_SOURCE.md` 3.13) |
| `GPUSONAR_SIM_ENGINE=numpy` or `cpp` | which simulator engine the tests use |
| `GPUSONAR_BELLHOP_NO_FALLBACK=1`, `GPUSONAR_BHC_ARGS` | refuse a substitute Bellhop program (bellhopcxx, bellhopcuda, a PATH program); the arguments given to bellhopcxx / bellhopcuda (bellhopcxx default `-1 -mem=1GB`, D-333; `docs/tasks/BELLHOP_PROGRAMS.md`) |
| `GPUSONAR_SIM_TIMINGS=1`, `GPUSONAR_SIM_OVERLAP=0` or `1` | the simulator's opt-in stage timers; the echo/reverberation overlap off anywhere, or on for Metal (D-330) |

On a GPU machine `tools/gpu_job.sh` builds with CUDA and runs the suite and the
benchmarks (`GPUSONAR_JOB=benchall` for the table of every stage).

- The CUDA backend is built when a CUDA compiler is found. Force it with
  `SONAR_CMAKE_ARGS=-DSONAR_ENABLE_CUDA=ON` or turn it off with `=OFF`.
- With a toolkit whose nvcc needs an older host compiler, set `CUDAHOSTCXX`
  (for example `CUDAHOSTCXX=g++-12` with CUDA 12.0).
- From Python: `PYTHONPATH=python python3 -c "import gpusonar"`.

## Everything on a CPU

No GPU is needed for anything here. The CUDA backend is an optional second implementation
of the same kernels and gives the same results.

```bash
SONAR_CMAKE_ARGS=-DSONAR_ENABLE_CUDA=OFF tools/test.sh      # build and run every test
tools/build_oracles.sh ~/at                                 # Bellhop, Bellhop3D, KRAKEN/bounce, Scooter and SPARC (needs gfortran)
tools/build_nvus_reference.sh ~/nvus                        # the ultrasound reference's native module, patched
tools/design_report.py                                      # docs/DESIGN.md and its diagrams
tools/fetch_environment.py --demo-synthetic                 # clean-room WOA23/Argo/GEBCO/CRUST1.0/TEOS-10 + cast_anchor_local bundle
tools/scenario_diagrams.py                                  # docs/scenarios/<name>.png: geometry + SSP/TL of all 177 scenarios
tools/scenario_beams_3d.py                                  # docs/figures/scenes/<name>_3d.png: 3-D volumetric beams + scenes (132 drawn; the nine twins of sonar-umqd owed)
tools/hydrophone_layout_diagrams.py                         # docs/layouts/*: array layouts and 3-D beam patterns + WebGL viewer
tools/flank_range_study.py --range 12000                   # frequency and source level for a range
tools/gallery.py --backend host                             # every realistic scenario, full size: figure and animation
tools/sonar_live.py configs/deploy/flank_vehicle.yaml --scenario flank_far_mover --out run/   # the vehicle chain on a simulation
tools/sonar_live.py configs/deploy/flank_vehicle.yaml --export-template template.h5          # template + command for the C++ program
build/bin/sonar_live --replay run/recording.h5 doa=sbl                                         # the same chain in C++, sparse Bayesian bearings
build/bin/sonar_live --passive run/recording.h5 --band 4000 6000                               # passive bearing-time record
build/bin/sonar_live --udp 5700 --template template.h5 --listen --band 4000 6000               # the same from the untriggered board stream
build/bin/sonar_live_holoscan --replay run/recording.h5 backend=cuda                           # as C++ Holoscan operators (-DSONAR_BUILD_HOLOSCAN=ON)
tools/live_benchmark.py run/recording.h5                                                       # per-ping time: host/CUDA, map/SBL
tools/inspect_tap.py run/taps/ping0000 --stage prepare --plot ping.png                          # look at any stage's data
tools/calibrate_sim.py fls --log dive.h5 --scenario fls_120k_transit                            # fit the simulator to a real log
tools/gallery.py --backend host --quick                     # the same, thinned, into build/gallery_quick/ (not docs/figures)
```

The long-range array's design and study tools. Most write a committed file under
`docs/design/` or `docs/figures/`, named in `docs/RESULTS.md`; not all: `tonal_range_study.py`
only prints (`--json` prints JSON), `coverage_map.py` writes only with `--json PATH` or
`--figure PATH`, `gpu_benchmark_all.py` prints its table unless given `--out` / `--json`,
`nav_adapter.py` converts a stream, and `build_from_spec.py` writes sonar and deployment files
under `configs/`:

```bash
tools/build_from_spec.py configs/builds/flank_face_3x32.yaml --validate   # a build spec: sonar and deployment files, self-tests, checklists
tools/build_from_spec.py --check-shipped                    # the generated files in the repository match their specs
tools/parts_list.py                                         # docs/design/flank_parts.md
tools/flank_depth_planner.py --shipped                     # own depth against detection margin
tools/projector_requirements.py; tools/projector_candidates.py   # what the projector must do; listed candidates against it
tools/direct_sound_study.py                                 # the projector's direct sound at every hydrophone
tools/flank_12km_study.py                                  # the 12 km design point through the chain (runs natively via own_rays)
tools/coverage_map.py --build flank_face_1x32 --environment shelf_100m_sand --own-depth 50   # where a build can detect (prints; --json, --figure to write)
tools/multipath_depth_study.py; tools/refraction_depth_study.py --bellhop   # depth from the surface echo; depth against profile knowledge
tools/depth_range_sweep.py --physics                       # the closed forms of depth against range on the three-row face (docs/tasks/DEPTH_RANGE.md)
tools/short_range_study.py --no-bellhop                    # the short-range mode's model figures, the sites with a profile skipped (docs/design/short_range_mode.md)
tools/ssp_range_study.py; tools/fjord_rehearsal.py          # water that changes with range; a trial in fjord-type water
tools/nav_adapter.py --help                                 # a vendor's navigation stream to the chain's datagrams
tools/tonal_range_study.py                                  # passive detection range of a tonal (model figures; prints only)
tools/gpu_benchmark_all.py --backend host                   # every stage with a CUDA backend, timed (the CUDA column on a GPU; prints, --out / --json to write)
```

Simulator validation and fitting: `tools/sst_validation.py` (against TR 0702),
`tools/channel_validation.py`, `channel_watermark.py`, `channel_smartocean.py` (against
measured channels), `tools/basin_reverberation_fit.py`, `tools/fit_noise.py`,
`tools/fit_sediment.py`, `tools/boundary_models_study.py`, `tools/timespread_study.py`,
`tools/coherent_phase_study.py`, `tools/decay_time_sensitivity.py`.

The host backend uses every core (OpenMP). Per-scenario times on four cores are in
`docs/SCENARIOS.md`; all 26 gallery scenarios take about an hour in total, the 120 kHz transit 77 s and the
flank patrol eleven minutes (72 before the kernel rework). Those times were measured
before the latest changes of levels, noise and defaults. The gallery's numbers are from the
full-size CUDA run on `claude/gpu-sonar-suite-u289p5` (regenerated in D-354, Hugging Face L4 job `6b14a7dfdccc34da9455c85b` in `520.2 s` under D-349 to D-352, down from `714.4 s` on `a10g-large` / `628 s` on L4 in D-297 job `6b0fcd1c54072e8b7177212e`, with `FLANK_MULTIPATH = True`, `RANGE_DOPPLER = "full"`, `classify.MAX_STEP_FRACTION = 0.65`,
the 2 s hyperbolic baseline, and `exp(+i omega t)` reflection phase; `gallery.json`).

Without Bellhop / Bellhop3D, all 40 2-D `eigenray` scenarios (`flank_*`,
`fjord_*`, `ssp_*`, `asiaex_dahl_2004_realenv`) still run natively via `own_rays` (`paths: own`, default since D-361/D-379); only the 6 opt-in `eigenray3d` scenarios (`Bellhop3D`) and the external Bellhop/KRAKEN/SPARC oracle comparison tests are skipped.

## Layout

| Path | Contents |
| --- | --- |
| `libs/core` | ping record, geometry (ASASIN Eq. 2), directivity, N-layer & elastic `reflection.hpp`, zero-copy `dlpack_abi.hpp`, `cuda_graph.hpp`, `ds_float.hpp`, slab allocator, host/CUDA/Metal `parallel_for` |
| `libs/io` | HDF5 container reader and writer, validator |
| `libs/sim` | simulator kernels: 2-stage zero-atomic deterministic tiled GPU echo synthesis (`synth_tiled.hpp`, D-367; HFM re-seed interval 8 on host and CUDA, 4 on Metal, D-338; a steered transmit line's cone, D-344), non-stop-and-hop `pose_buffer.hpp` & 3-D Fermat Doppler (`paths.cpp`, D-377), clean-room 2-D `own_rays.cpp` (D-361/D-379), `196.6x` C++20/OpenMP `mesh_targets.cpp` (`MeshBvh` Kirchhoff `PO` + `SBR`, D-367), native C++20 `acoustic_laws.cpp` (`bottom`, `surface`, `timespread` + `build_reverb_power`, D-378), path pairing, sediment/elastic penetration, reverberation + `WorldTexture` K-clutter (host, CUDA, and Metal, D-371), the `refracted` tier's ray solve (`refraction.cpp`, `0` `SPARC` `xfail`s, D-332, D-366) |
| `libs/dsp` | baseband conversion, pulse compression, calibration, TVG, whitening, DRC, FFT, host and device executors |
| `libs/recon` | the backprojection kernel (host, CUDA with `CudaGraphRunner`, and Metal 3 `ds_float` from one formulation; the opt-in imaging correction for a depth-only profile on all three, Metal written and never run, D-332, D-337) |
| `libs/motion` | Ceres solve of ASASIN Eq. 8 (sway and heave, with default `nadir_blank_factor = 1.05` specular glint blanking, D-368) |
| `libs/detect` | CFAR kernel (host, CUDA, Metal); the detector's statistics (tails and thresholds of sums of exponentials and `topk_gamma_tail`) |
| `libs/live` | the long-range chain: board stream, navigation, synchronisation, beamformers (including `imaging_profile.cpp` 2-D ray delay tables across Host, CUDA + `cuda_graph`, and Metal, D-362, D-370, and `sweep_bank` 3-D demodulation + sidelobe/tone vetoes, D-369), detector, elevation, multipath depth, ray code, coverage, sound-speed ladder, tonal analysis, tracking (`association: jpda` opt-in), report |
| `libs/holoscan_ops` | Holoscan operators in C++ around the live library (`-DSONAR_BUILD_HOLOSCAN=ON`) |
| `apps/` | `sonar_live` (the chain as a standalone program) and `sonar_live_holoscan` |
| `third_party/` | vendored pocketfft (BSD-3) and `three.js` 0.170.0 (MIT, offline 3-D viewer); patches applied to separately built third-party trees |
| `python/gpusonar` | bindings and the Python layer: sources, configs, `environment.py` & `environment_feeds.py` (`WOA23`/`Argo`/`GEBCO`/`CRUST1.0`/`TEOS-10`), the live chain's Python engine, flank beamforming, detection, tracking, elevation, ray tracing, coverage, link budget and build specs, depth planning, calibration, sync, tonal analysis |
| `python/gpusonar/sim` | the simulator: scenes, `own_rays.py` (default 2-D `eigenray` solver, D-361/D-379), the `refracted` tier (`refraction.py`, D-366), opt-in stage timers (`stage_timer.py`, `GPUSONAR_SIM_TIMINGS=1`), 3-D `mesh_targets.py` (Kirchhoff `PO` + 2/3-bounce `SBR` + `MeshBVH` shadows, C++20 default D-367), targets, propagation providers (including Bellhop & Bellhop3D as external processes, N-layer & elastic bottoms), reverberation (`WorldTexture` K-clutter D-371, multi-bounce/bistatic 3-D relief D-374), time spreading (`two_scale` D-376), boundary models (`spectral_3d` D-375, `dahl_1999_bistatic` & `bragg_capillary` D-376), noise, one-way sources, receiver overload / `analog_filter` / `impairments`, basin reverberation, channel replay |
| `configs/sonars`, `configs/scenarios` | 39 base sonars (27 written by hand, six of them the Mills-cross `fls_*_cross` of D-344, and 12 generated from the 12 build specs, among them the default face's `flank_long_range_3row` and the five `flank_long_range_3x40*` of the alternate face) + 12 `_clocks` variants, and the 177 scenarios (`docs/SCENARIOS.md` lists every one) |
| `configs/environments`, `configs/sediments.yaml` | named sites and sediments (20 classes, 5 measured sites, `rock`, `pebbles`, `crust1_oceanic_basalt`, `crust1_continental_basement`) |
| `configs/builds`, `configs/deploy`, `configs/nav`, `configs/chains` | build specs of the staged Flank array, deployment files (generated and hand-written, including 9 FLS deploy files), navigation adapter mappings, processing chains |
| `tools/` | study, design, environment-fetch, validation and benchmark programs (listed above) |
| `tests/cpp`, `tests/python` | GoogleTest and pytest suites |
| `docs/` | documents (below); `docs/design/`, `docs/layouts/`, `docs/primer/`, `docs/explainers/` and `docs/figures/` hold generated tables, JSON, interactive HTML physics explainers, 3-D WebGL viewers and figures; `docs/benchmarks/` the GPU timings |

## Realistic scenes for every mode

`docs/SCENARIOS.md` shows 26 extended scenes across the modes, each simulated and imaged
end to end, each with a geometry diagram, a result figure and an animation:

- forward-looking: pool, harbour, seafloor objects; the 120, 170 and 330 kHz designs under
  way against boats, a buoy and a pinnacle; a cluttered seabed with a pipeline; a rough sea
  with waves; boat traffic;
- synthetic aperture: a wreck and a mined seabed with unknown motion; the MINSAS-class
  survey over a wreck, cable and calibration cube; a boulder field; rippled sand with a
  rock outcrop; the rail; buried objects in 3D (all free field: with bed multipath, outside the
  gallery in `sas_auv_multipath`, the unmitigated image's sharpness falls to about a third, D-201; `configs/chains/sas_auv_multipath.yaml` enables `multipath_suppression: auto` + `nadir_blank_factor = 1.05` since D-368, suppressing ghosts `-9.2 to -26.0 dB` at `100.6 %` free-field sharpness);
- long range: the flank patrol; the multi-board flank array against a ship at 6 km and at 12 km, and
  in four other oceans (winter duct over sand, summer thermocline over mud, shallow gravel,
  deep water over silt).

Reproduce them with `tools/gallery.py` (needs `matplotlib`; `--quick` thins the scenes).

## Visual guides and benchmark highlights

- **Architecture and chains** ([`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)): how the simulator, conditioning, backprojection and live chain fit together (`docs/architecture/how_it_works.png`, `docs/architecture/simulation_chain.png`, `docs/architecture/real_chains.png`, `docs/architecture/backends.png`).
- **Flank physics primer** ([`docs/FLANK_PHYSICS_PRIMER.md`](docs/FLANK_PHYSICS_PRIMER.md)): wave-to-beam active sonar primer (`docs/primer/*.png`), paired with the ground-up 9-lesson animated course ([`docs/SONAR_FUNDAMENTALS.md`](docs/SONAR_FUNDAMENTALS.md)) and 3-D/time-domain modality explainers ([`docs/SONAR_PHYSICS_EXPLAINERS.md`](docs/SONAR_PHYSICS_EXPLAINERS.md)).
- **Hydrophone layouts and 3-D beams** ([`docs/HYDROPHONE_LAYOUTS.md`](docs/HYDROPHONE_LAYOUTS.md)): element coordinates, board wiring, grating-lobe cones, formed sector beam banks (`docs/layouts/formed_beams_3d.png`), and Vernier row elevation across all 39 base sonars (`docs/layouts/overview_all_sonars.png`, `docs/layouts/flank_arrays.png`, `docs/layouts/beams_3d_gallery.png`, `docs/layouts/beams_3d_steered_and_vernier.png`, and the offline interactive WebGL explorer [`docs/layouts/beams_3d_viewer.html`](docs/layouts/beams_3d_viewer.html)).
- **Scenario atlas — all 177 scenarios** (132 with all four views; the nine realistic-environment twins of sonar-umqd and the 36 scenes of wave 10 have their geometry diagrams and 3-D figures, the scene and WebGL pages owed to the next GPU gallery run) ([`docs/SCENARIO_ATLAS.md`](docs/SCENARIO_ATLAS.md)): every scenario in `configs/scenarios/` has a geometry + SSP/TL diagram (`docs/scenarios/<name>.png`, `tools/scenario_diagrams.py`), a 2-D eigenray/bounce/signal page (`docs/figures/scenes/<name>.png`, `tools/scenario_view.py`), a static 3-D volumetric beam + scene figure (`docs/figures/scenes/<name>_3d.png`, `tools/scenario_beams_3d.py`), and an interactive `three.js` 3-D WebGL scenario & beam page (`docs/figures/scenes/<name>.html`, `tools/scenario_view.py --3d --three cdn`, indexed at [`docs/figures/scenes/index.html`](docs/figures/scenes/index.html)).
- **Assumptions and literature register** ([`docs/ASSUMPTIONS_AND_REFERENCES.md`](docs/ASSUMPTIONS_AND_REFERENCES.md)): consolidated audit of `confirmed`, `via secondary`, `ours` and `unconfirmed` values across configs and physics models.
- **Measured NVIDIA L4 benchmark highlights** ([`docs/RESULTS.md`](docs/RESULTS.md); simulation and loopback only — never run on real sonar hardware, Jetson or DGX Spark):
  - **Backprojection**: culled `2560 x 1200` SAS session `0.36 s` (`225x` real time; `0.19 s` on A100); `6.4 Mpixel` FLS fan `0.09 s`; `7.7 Mpixel` flank map `0.16 s` (`90x` real time).
  - **Live chain per ping**: `12.73 / 25.92 / 37.52 ms` (C++, 1 / 2 / 3 rows, ideal clocks, D-150); **`48 / 54 / 65 ms` (C++)** and `84 / 180 / 250 ms` (Python) with 4 / 8 / 12-board clock synchronisation against a `3–18.9 s` ping interval (D-192, D-195); **`81.0 ms` (C++ `cuda_graph`)** on 12 km stratified profiles with `imaging_profile: {mode: scene}` (`30.6 ms` 8-vCPU cold-start, D-359, D-362, D-370).
  - **GPU Doppler `sweep_bank` (D-287, job `6b0e96446c5d61fff192f809`)**: `flank_patrol` `0.113 -> 0.213 -> 0.250 s` (`off -> max -> cfar`) and `flank_far_mover` `0.059 -> 0.152 -> 0.188 s` (`1.7–2.3x` faster than D-242); host 2 s LFM filter cache `354.0 -> 0.10 ms`.
  - **Analytic `WaveformType::Hfm = 4` (D-283)**: `5x–17x` faster CPU 2 s HFM synthesis than `{type: sampled}`, zeroing the `384 KB`/ping sampled-replica overhead.
  - **Sensor Bridge loopback at Flank 102.4 kHz**: whole-array `40/40` lossless after `0.25 s` warm-up (`1.2–3.4 ms` worst delay, D-188); 4/8/12-board per-board streams unblocked via `LinuxReceiverOp` `pages <= 4096` clamp (`0.089 ms` median delay on 4-board `1x32`, D-285, D-291).

## Documents

Start with the handoff set and the roadmap.

| Document | Contents |
| --- | --- |
| [`docs/handoff/README.md`](docs/handoff/README.md) | Entry point of the handoff set: reading orders by role, current state, top risks, and a map of every document |
| [`docs/HANDOFF.md`](docs/HANDOFF.md) | Binding project rules, CPU/GPU build and test workflow, Hugging Face GPU job launcher, and open-issue summary |
| [`docs/FUTURE_WORK.md`](docs/FUTURE_WORK.md) | Takeover roadmap for incoming agents and engineers: applied owner decisions, completed software/physics packages, all 21 remaining non-wet-end open packages (`10/13` Bucket 3 items code-complete), and hardware bring-up |
| [`docs/STATUS.md`](docs/STATUS.md) | What works, how it was checked, what is open or known wrong, and the owner's open questions (Q1–Q79) |
| [`docs/RESULTS.md`](docs/RESULTS.md) | Measured numbers against theory, references and GPU benchmarks (`docs/benchmarks/README.md`), each with its command and job ID |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Append-only decision log (`A-01` onward, `D-01` to `D-387`), each leading with what got worse |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | System architecture, simulation vs real chains, GPU backends (`CUDA` + `DLPack`/`CUDA Graph` & `Metal`), and stage taps (`docs/architecture/*.png`) |
| [`docs/FLANK_PHYSICS_PRIMER.md`](docs/FLANK_PHYSICS_PRIMER.md) | Self-contained Flank active-sonar physics primer (`docs/primer/*.png`) |
| [`docs/HYDROPHONE_LAYOUTS.md`](docs/HYDROPHONE_LAYOUTS.md) | Array geometries, board channel maps, grating lobes, formed sector banks, Vernier elevation, and 3-D beam patterns across all 39 base sonars (`docs/layouts/*`) |
| [`docs/SCENARIO_ATLAS.md`](docs/SCENARIO_ATLAS.md) | Visual index of all 177 scenarios across geometry, 2-D eigenray/signal, 3-D perspective, and interactive WebGL views |
| [`docs/SYSTEM_SUMMARY.md`](docs/SYSTEM_SUMMARY.md) | The whole system on one page, generated from the tree (`tools/system_summary.py`): every scenario (tier, water, surface, bottom, targets, engines, backends, chain, views), the capability matrix with what is not equivalent, worst first, the backends, and what validates what |
| [`docs/SIMULATION_SETUP.md`](docs/SIMULATION_SETUP.md) | How a simulated ping is set up: frames, lever arms, where rays start and end per tier, two-way paths, reverberation, noise, the record, and one worked example per family (`docs/simulation_setup/*.png`) |
| [`docs/ASSUMPTIONS_AND_REFERENCES.md`](docs/ASSUMPTIONS_AND_REFERENCES.md) | Consolidated register of hardware, environmental and physics assumptions (`confirmed` / `via secondary` / `ours` / `unconfirmed`) plus Section 7 Bucket 3 specifications |
| [`docs/DESIGN.md`](docs/DESIGN.md) | Generated sonar design report: requirements (`FLK-3` `"partly met"` since 2026-12-09, the owner: range errors of 33 to 251 m in real-site summer water, `docs/tasks/PROFILE_RANGE.md`; its false alarms `"met"` since D-360 with the 20,000-ping proof beside it), arrays, timing, link budgets, and the 12 km design point |
| [`docs/REFERENCE_DESIGN.md`](docs/REFERENCE_DESIGN.md) | Step-by-step guide from a hardware build spec (`configs/builds/*.yaml`) to generated sonar/deploy configs and self-tests |
| [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) | Running the live chain on a vehicle: report contract, staged Flank build, sound-speed ladder, Sensor Bridge, and FLS deployment |
| [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md) | Every key of the sonar, scenario, environment and deployment YAML files, with units and conventions |
| [`docs/SCENARIOS.md`](docs/SCENARIOS.md) | The 26 gallery scenes with figures and metrics, plus the catalogue of all 141 scenario files |
| [`docs/PHYSICS_NOTES.md`](docs/PHYSICS_NOTES.md) | APL-UW TR 0702 section by section and derivations behind the simulator and live chain (Secs. 1 to 57) |
| [`docs/REFERENCES.md`](docs/REFERENCES.md) | Every external source behind a formula, table or constant, with `confirmed` / `via secondary` / `ours` / `unconfirmed` status |
| [`docs/RECORD_FORMAT.md`](docs/RECORD_FORMAT.md) | HDF5 `PingRecord` container (`schema 1.1.0`; reads `1.0.0` and `1.1.0`) and WAV sidecar |
| [`docs/OPEN_SOURCE.md`](docs/OPEN_SOURCE.md) | Open-source projects, test oracles (Bellhop, Bellhop3D, KRAKEN/bounce, Scooter, SPARC, PyRAM, opt-in bellhopcxx and bellhopcuda), Bellhop as built by the CMake build, `DLPack` v1.0, and data sets, with licences and roles |
| [`docs/SIM_CALIBRATION.md`](docs/SIM_CALIBRATION.md) | Fitting the simulator to a real FLS log or SAS image (`tools/calibrate_sim.py`) |
| [`docs/PAPER_NOTES.md`](docs/PAPER_NOTES.md), [`docs/HOLOSCAN_NOTES.md`](docs/HOLOSCAN_NOTES.md), [`docs/JETSON.md`](docs/JETSON.md) | ASASIN equation notes, Holoscan/Sensor Bridge source notes, and untested Jetson / DGX Spark build notes |
| [`docs/ORG_ARL_SURVEY.md`](docs/ORG_ARL_SURVEY.md), [`docs/HARDCODED_AUDIT.md`](docs/HARDCODED_AUDIT.md) | Historical org-arl survey and hard-coded assumption audit |

## Simulate and image a forward-looking sonar ping

```python
import numpy as np
from gpusonar import recon
from gpusonar.sim import run_scenario

result = run_scenario("point_grid_l12_5d")          # two pings: the two mux halves
fan = recon.fan_image(result.records,
                      ranges=np.linspace(0.8, 2.9, 1500),
                      bearings_rad=np.radians(np.linspace(-20, 20, 801)))
print(abs(fan.image).shape)                         # range x bearing
```

Scenarios live in `configs/scenarios`, sonars in `configs/sonars`. A scene is a list of
objects (`points`, `polar_grid`, `wire`, `seafloor`, `plate`, `sphere`, `box`, `rocks`,
`pool`); see `seafloor_objects_fls.yaml` for one with shadows. A new sonar is a new
YAML file; no signal-processing code changes.

The PICMUS benchmark: `tools/fetch_picmus.py <dir>`, then run the tests with
`GPUSONAR_PICMUS_DIR=<dir>`.

## Simulate and image a stripmap SAS run

```python
from gpusonar import recon
from gpusonar.sim import run_scenario

result = run_scenario("stripmap_points")                 # 90 pings past three targets
grid = recon.stripmap_grid(result.records, ground_range=(36.0, 47.0), pixel=(0.02, 0.04),
                            plane_z="seafloor")                # the bed, from the records' water depth
image = recon.sas_image(result.records, grid.points)     # along-track x ground range, complex
```

On a GPU machine pass `backend=gpusonar.core.Backend.Cuda`: conditioning (cuFFT) and
backprojection then run on the device. To image the same pings more than once (tiles,
depth layers, several GPUs, repeated focus trials), build a session so the samples are
uploaded once:

```python
from gpusonar import core, motion

recon.prepare(result.records, backend=core.Backend.Cuda)           # baseband + pulse compression
session = core.BackprojectSession(result.records)
image = session.backproject(grid.points.reshape(-1, 3), interp="linear", fov_factor=1.13,
                            backend=core.Backend.Cuda).reshape(grid.points.shape[:2])
```

With motion that navigation does not know, estimate it from the data first
(`estimate = motion.estimate_motion(records); motion.apply_motion(records, estimate)`);
the `wreck_sas` scenario and `docs/figures/wreck_sas.png` show the whole chain.

## Flank array: range x bearing map, detections, predicted range

```python
import numpy as np
from gpusonar import detect, flank
from gpusonar.sim import run_scenario
from gpusonar.sonar import SonarModel
from gpusonar.sonar_equation import SonarEquation

ping = run_scenario("point_grid_flank_32").records[0]
bearings = np.radians(np.arange(-60, 60.5, 0.5))
beams = flank.farfield_beamform(ping, bearings).valid()     # or flank.mvdr_beamform
power = abs(beams.data) ** 2
hits = detect.cluster(detect.cfar(power, pfa=1e-6), power, beams.ranges, bearings)

eq = SonarEquation.from_sonar(SonarModel.load("flank_32"), noise_spectrum_db=50.0)
print(eq.detection_range(threshold_db=13.0))
```

For several boards with their own clocks, run `gpusonar.sync.synchronise(record, reference)`
on the raw record first. For an array with unknown channel errors,
`gpusonar.calibrate.estimate_channel_errors` on pings of known sources.

### Long range: multipath, reverberation and noise

The `flank_target_{1,5,10}km` and `flank_trial_*` scenarios run at the `eigenray` tier:
our clean-room C++20/NumPy `own_rays` solver computes the curved-ray arrivals natively by default (`propagation.paths: own`, D-361, D-379), while setting `paths: bellhop` runs external Fortran Bellhop as a separate credibility-oracle process (GPL-3, never linked; CMake builds `python/gpusonar/_bin/bellhop.exe` when `gfortran` is installed, or set `GPUSONAR_BELLHOP=/path/to/bellhop.exe`). A scenario can add, under `reverberation:`,
boundary reverberation by the scattering-function method, and under
`receiver.ambient_noise:` noise with a spectrum and array coherence:

```yaml
propagation:
  environment: {depth: 100.0, sound_speed: 1500.0, bottom_speed: 1600.0, bottom_density: 1.8, bottom_attenuation: 0.5}   # older spellings, still accepted; see CONFIGURATION.md, "Environment"
  frequency: 8000.0
  max_range: 10500
  max_arrivals: 80          # too few drops echo energy: see docs/RESULTS.md
  wind_speed: 0.0           # m/s; above 0 adds rough-surface reflection loss per bounce
reverberation:
  - {boundary_z: 100.0, mu_db: -27.0}                               # seabed, Lambert
  - {boundary_z: 0.0, model: chapman_harris, wind_speed: 5.0}       # sea surface
receiver:
  ambient_noise: {level_db: 45.0}
```

The 10 km case has thousands of two-way paths; pass `backend=gpusonar.core.Backend.Cuda` to
`run_scenario` on a GPU machine. The tests that compare the eigenray tier with normal
modes also need KRAKEN (`GPUSONAR_KRAKEN_DIR`, the root of an Acoustics Toolbox build).
`GPUSONAR_ORACLES=1 tools/gpu_job.sh` builds both in a clean container.

### Simulator options after SST (APL-UW TR 0702)

The simulator also has, all opt-in and all listed key by key in `docs/CONFIGURATION.md`:

- targets as sets of highlights with strength against aspect, and smooth spheres,
  cylinders, plates and discs that return specular glints (`type: target`);
- seabeds and bottom reverberation from a rough fluid sediment model, with two named
  sediments (`sediment: medium_sand`), Kirchhoff, small-slope and composite regimes;
- time spreading of boundary-bounce paths, with angle and frequency spreading
  (`time_spread:`);
- reverberation with separate, moving transmitter and receiver, K statistics, moving
  scatterers and a seabed with relief (`geometry: bistatic`, `statistics:`,
  `scatterer_motion:`, `bathymetry:`); volume-scattering layers;
- sampled transmit pulses: LFM, HFM, stepped FM, Barker and m-sequence codes, or samples
  from a file (`transmit.waveform: {type: sampled, ...}`).

Added since: one-way sources and passive captures (`sources:`, `pings.transmit: false`);
one environment per site (`environment:` naming a file in `configs/environments/`);
source levels stated as RMS (`transmit.waveform.source_level_db_rms`); the projector's
direct sound and a receiver that overloads (`transmit.direct_path`, `receive.overload`);
noise fitted to a recording; a basin's late reverberation (`basin_reverberation:`); sound
speed that changes with range (`environment.profiles_by_range`).

`tools/sst_validation.py` checks the models against TR 0702 section by section
(`docs/figures/sst_validation.md`), and `tools/channel_validation.py` against measured
channels. What to know before relying on them (`docs/STATUS.md`): the boundary models are
open-literature substitutes for a handbook (APL-UW TR 9407) that was not read; no measured
data set settles the decay time of a rough bounce's tail; the bubble-loss law has no
stated range of validity; water that changes with range is rings about the sonar; and
many shipped shallow-water scenarios state far fewer bounces than their energy would
justify.

## The long-range array from a build spec

```bash
tools/build_from_spec.py configs/builds/flank_static_3x32.yaml --validate
tools/sonar_live.py configs/deploy/flank_static_3row.yaml --scenario flank_static_trial_3row --out run/ --engine cpp
```

A build spec (`configs/builds/*.yaml`) states the array, the boards, the projector, the
platform and the operation; the sonar file, the deployment file, a parts list, diagrams
and checklists are generated from it, and seven self-tests run the generated chain on
simulated pings. `docs/REFERENCE_DESIGN.md` walks through it; `docs/DEPLOYMENT.md` says
what each report field means. The link budget's threshold is the chain's own detector's
(`docs/DECISIONS.md` D-117, D-134), so margins and the chain agree to about half a dB in noise.
The free-field link budgets are noise-only (no site, nothing to scatter). The depth plan and the
coverage picture include the site's boundary scattering since D-227 (`coverage.reverberation`,
`SonarEquation(reverberation_db=...)`, D-221; one rule, `environment.boundary_scattering`; every site
value illustrative), which shortened the +5 dB class's reach most (over the 100 m shelf 2.56 km
against 8.02 to 9.58 km before; both figures the farthest range held, a single lobe, not the continuous reach used since D-336). For `flank_patrol`'s small vehicle the noise-only budget gives about
30 dB, where the simulated data give about 4 dB over the background (D-198); with the term 10.3 dB is
predicted against 6.9 dB measured (D-227).

## Run a whole chain from one YAML file

```bash
tools/sonar_run.py configs/chains/stripmap_points.yaml
```

The config names the source, the steps and the outputs (GeoTIFF, a JSON-lines processing
log with per-stage timings, optional debug products per stage). `python/gpusonar/pipeline.py`
lists the stages. GeoTIFF output needs `pip install rasterio pyproj`.

## Live pipelines with Holoscan

`python/gpusonar/holoscan_ops.py` wraps the stages as Holoscan operators
(`PingSourceOp`, `ConditionOp`, `FanImageOp`, `DetectOp`, `DisplayPrepOp`) and
`FanPipeline` composes them. Needs the Holoscan SDK (`pip install holoscan-cu12` on a
CUDA 12 machine); see `tests/python/test_holoscan.py` for pipelines fed by the simulator
and by file replay. The C++ operators (`libs/holoscan_ops`, `build/bin/sonar_live_holoscan`)
wrap the long-range chain. Both ran on rented GPUs with Holoscan SDK 4.6.0, fed by the
simulator, by replay and by an emulated board over UDP; no capture hardware has been
connected (`docs/STATUS.md`).

## Reading recorded data

```python
from gpusonar.sources import make_source

# Our container
for ping in make_source({"type": "container", "path": "run.h5"}):
    print(ping.metadata.sequence, ping.samples.array.shape)

# Flank or generic multichannel .wav, described by a YAML sidecar
for ping in make_source({"type": "wav", "sidecar": "trial.yaml"}):
    ...
```

## Connecting real data sources

Every source ends in the same thing: a `PingRecord` per transmit. What exists for each:

| Source | Path into the suite | State |
| --- | --- | --- |
| Our container files | `make_source({"type": "container", ...})` | works, tested |
| Flank modem or any multichannel recorder | record to `.wav`, describe it in a YAML sidecar (geometry, transmit, ping times), `make_source({"type": "wav", ...})` | works on simulated recordings; no real Flank file has been read |
| Several recorder boards with their own clocks | as above, then `gpusonar.sync.synchronise(record, reference)` | tested on simulated clocks; reference-signal wiring per the plan (`flank_4x7`) |
| PICMUS plane-wave ultrasound sets | `tools/fetch_picmus.py`, `make_source({"type": "picmus", ...})` | works, tested |
| Holoscan ultrasound rig (TI TX7332 / AFE5832LP board, L12-5 or P4-2v) | `make_source({"type": "nvus_scanner", ...})`: the NVIDIA reference's native runtime programs one plane wave per multiplexer half and acquires; each observation becomes two records | runs against the reference's simulated hardware (built from the pinned commit); the reference's compiler limits the window to 0.88 m; **never run on hardware or with the SDK build** |
| Flank array capture board (32 channels, 24-bit, 64 kSPS) | blocks of samples with a small header, assembled into pings: `make_source({"type": "flank_udp", ...})`, or `PingAssembler.feed(block)` behind any transport | tested against an emulated board over UDP, including lost blocks; the board does not exist yet, so the block layout (`sources/flank_stream.py`) is provisional; not yet run through the Sensor Bridge receiver |

Ultrasound rig, step by step (all on the Holoscan host; nothing here changes FPGA code):

1. Check out `nvidia-holoscan/holoscan-ultrasound-imaging` at commit `24d405e` with the
   Sensor Bridge and Holoscan versions it pins (2.7.0 and 4.4.0). The current Sensor
   Bridge (3.0, Holoscan 5) does not build with it; see `docs/HOLOSCAN_NOTES.md`.
2. Work through the first-run checklist in `docs/HOLOSCAN_NOTES.md` section 11, receive
   only and with the high-voltage supplies off, before any transmit.
3. Build the reference (`./setup` on the rig; for a dry run without hardware,
   `cmake -S . -B build -DNVUS_BUILD_PYTHON=ON` gives the native module alone) and make its
   `nvus` package importable, or set `GPUSONAR_NVUS_PYTHON` to the directory holding it.
4. Acquire through the reference's own sequence API:

```python
from gpusonar.sources import make_source

source = make_source({"type": "nvus_scanner", "sonar": "l12_5d", "repetitions": 100,
                      "hardware": hardware})        # omit `hardware` for the simulated one
for record in source:                                # "odd" half, then "even", per repetition
    ...
```

   The window is the longest the reference's compiler accepts, 0.88 m. A 2 to 3 m window
   needs its slower Python driver or a change to its compiler (`docs/HOLOSCAN_NOTES.md` 9.1).
5. From there it is the same chain as the simulator: `recon.fan_image([odd, even], ...)`
   or the Holoscan operators above.

Values the hardware has to confirm (sampling rate, element order, start-of-capture delay,
gain steps) live in `configs/sonars/*.yaml` under `unconfirmed:`, not in code.
