# Handoff notes

Refreshed 2026-11-24 at commit `933972b` on branch `claude/gpu-sonar-suite-u289p5`
(decisions to D-181; the version before this one was written 2026-11-19 at `2160fe8` and
stopped at D-144), and brought through batches 1 to 10 (D-201 to D-267), then to D-274 (`a8d0544`, D-268 to D-273), D-278 (`e8d8383`, D-275 to D-277), D-282 (`7fede84`, D-279 to D-281), D-283 (`15cacec`, schema `1.1.0` analytic `WaveformType::Hfm = 4` + `LiveChain` `range_doppler: full` default), D-289 / D-290 (`b965256` / `0ec56ef`), D-291 to D-298 (`2026-12-01`), **D-299 to D-303** on `2026-12-02`, and the audit batches D-314 to D-329 and packages D-330 to D-348 (2026-12-03 and 04; this file swept against the tree on 2026-12-04, `sonar-ho7w`, and again after D-344, `sonar-l9cf`).

**Read first (D-268 to D-379; full takeover roadmap and all 21 remaining non-wet-end open packages (`10` of `13` Bucket 3 acoustic/3-D extensions code-complete through `D-376`) in [`docs/FUTURE_WORK.md`](FUTURE_WORK.md), [`docs/tasks/AGENT_EXECUTION_PLAYBOOK.md`](tasks/AGENT_EXECUTION_PLAYBOOK.md), and [`docs/ASSUMPTIONS_AND_REFERENCES.md`](ASSUMPTIONS_AND_REFERENCES.md) Section 7): what remains genuine physics, a trade-off, or blocked on physical hardware/site inputs first:**
- **Since 2026-12-04 (D-323 to D-406), worst first; details in `docs/STATUS.md`, "Read first (2026-12-07)" and "Read first (2026-12-04)":** (-1) D-380 to D-387 (2026-12-08, all opt-in, no shipped record moved): the remote-box calibration suite does not yet recover a K seabed (strict xfail; `calibrate_fls` reads a K bed about 1.1 dB low, D-387); MVDR gives about 8 times the detections of backprojection on strong echoes (opt-in, D-387); scenario keys are not checked (strict xfail, D-387); the coded Mills-cross `up_down_chirp` gives 1.1 to 1.4 deg against a 0.4 deg aim (D-380); the SAS scenes are too sparse for speckle, 0.003 to 0.12 scatterers per cell (D-384); 45 scene pages and about 44 figures wait for a GPU redraw (D-385, D-386). Built: coded transmit and rough-penetration entry refinement (D-380), calibration tools (D-381), Del Grosso, head wave and `synthesis.per_path_refracted` (D-382), the real-time tick host (D-383), a diffuse mesh term (D-384), saved 3-D scene views (D-385), `docs/tasks/VISUAL_REVIEW.md` (D-386), `docs/tasks/PROJECT_AUDIT_2026_12.md` (D-387). (0) D-365 (`sonar-0amk`): ground-up 9-lesson animated sonar physics course (`docs/SONAR_FUNDAMENTALS.md`, `docs/explainers/sonar_physics_from_ground_up.html`) and 14-stage Simulator -> `PingRecord` -> `LiveChain` / Recon bit-by-bit pipeline steppers across Flank, FLS, and SAS/InSAS (`docs/explainers/*.html`). D-366 (`sonar-b19z`, `sonar-qxbw`, `sonar-ljvs`): both `SPARC`-found `refracted`-tier faults fixed and enabled by default (`n_caustic` cumulative KMAH phase `+178.9 -> -1.1 deg` vs `SPARC` and `95.9 %` vs Bellhop; parameter-free $A_3$ Pearcey / $A_2$ Airy duct regularisation `+15.9 -> +1.5 dB` vs `SPARC`, both `test_sparc_oracle.py` `xfail`s removed; `0.0000 dB` drift on all 13 shipped `refracted` scenes). D-367 (`sonar-c0gl`): 2-stage zero-atomic deterministic sample-tiled GPU echo synthesis (`CUDA` + `Metal`, `< 1e-6` vs atomic race order, native Mac timing `unconfirmed`) and `196.6x` C++20/OpenMP `mesh_targets` (`7499 -> 38.1 ms`, `2.7e-15` rel err), both enabled by default. D-368 (`sonar-yne9`, `sonar-ya2c`): `MotionOptions.nadir_blank_factor = 1.05` default (`23.5x–25.5x` wide-window surface-glint DPCA sway/heave error cut) and `multipath_suppression: auto` on `configs/chains/sas_auv_multipath.yaml` (`-9.2 to -26.0 dB` ghost suppression across 1-row SAS and 2-row InSAS, `100.6 %` free-field sharpness). D-369 (`sonar-7ub7`, `sonar-itzy`, `sonar-ef64`, `sonar-wntj`): `LiveChain` `sweep_bank` winning-hypothesis complex demodulation for 3-D `elevation` & `SBL` DOA plus `sidelobe_veto_db = 20.0` and `tone_ridge_veto_db = 12.0` across `Host`, `CUDA`, and `Metal`. D-370 (`sonar-vu4c`): `20x–97x` faster Ping-1 `ImagingProfile` (`5840 -> 59.9 ms` on `12.7 km` 3-row) and `Coverage` (`37513 -> 1737 ms` on 11 depths) cold-start across `Host`, `CUDA`, and `Metal`. D-371 (`sonar-v4ao`, `sonar-6fc`): world-frame compound K-distributed reverberation texture (`WorldTexture`, `KS < 0.03`) across `Host`, `CUDA`, and `Metal`, enabled (`k_shape: 3.0`) on `fls_120k_cluttered_seabed` (`1 -> 0` false movers). D-372 & D-373: step-by-step agent execution specifications across all 25 remaining non-wet-end open packages (`docs/tasks/AGENT_EXECUTION_PLAYBOOK.md`), including real-time tick-driven external simulation hosting with non-stop-and-hop maneuvering ownship & reflector kinematics (`RTSIM-1..4`, `docs/tasks/REALTIME_TICK_SIMULATION_HOST.md`) and the air-gapped remote-box real-data calibration & validation suite (`CAL-1..3`, `docs/tasks/REMOTE_BOX_CALIBRATION_SUITE.md`), alongside `SIM-1..7`, `LIVE-1..4`, `COMP-1..4`, and `PLAT-1..3`. D-374 (`sonar-3rnh`, `sonar-7iy`): opt-in multi-bounce (`< 0.05 dB` vs `ImageSourceProvider` across `2 H..8 H`) and separated-bistatic (`< 0.25 dB` reciprocity at `40 m`) 3-D relief reverberation plus batched `Bellhop3DProvider.batched_eigenrays` and `audit_canyon_tl_scaling()`. D-375 (`sonar-cct8`, `sonar-uc2c`): opt-in 3-D anisotropic/correlated `volume_model: spectral_3d` (`+15.01 dB` forward-vs-backscatter shift, `< 1e-13` reciprocal, `--volume-model` in `tools/fit_sediment.py`), `slope_average: book_1d`, J&R `(13.78)` `composite`/`combined` validity warnings, and Wagner `pi^(-1/2)` pin. D-376 (`sonar-xtqu`, `sonar-9le`, `sonar-64sm`): opt-in `dahl_1999_bistatic`, ultrasonic `bragg_capillary` (`whitecap_onset_m_s`), and `time_spread.slope_tail: two_scale` (`~1.89x` `SPACE'08` steep decay tail). D-377 (`sonar-jd3h`): non-stop-and-hop maneuvering ownship & reflector kinematics across C++20/CUDA/Metal/Python (`PoseRingBuffer`, 3-D Fermat ray-triad reflector Doppler, retarded target hit-time Taylor back-shift, and Stage A1 sub-ping `navigation.ins` synthesis; L4 CUDA gate `6b17380bee3e16bc21b1ee90` `331 passed, 0 failed`; native macOS Metal `unconfirmed`). D-378 (`sonar-wn94`): native C++20 coarse seafloor, sea-surface, forward time-spread acoustic laws and OpenMP `build_reverb_power` (`libs/sim/include/sonar/sim/acoustic_laws.hpp`, `< 7e-14` analytic / `8.7e-9` Kirchhoff spline / `1.04e-15` 3-D relief `ReverbPower` parity vs Python). D-379: `make_eigenray_provider` defaults omitted `propagation.paths` to `"own"` (`0 ULP` on all 132 shipped scenarios, zero runtime Bellhop requirement for ad-hoc 2-D `eigenray` callers; `paths: "bellhop"` keeps Fortran Bellhop) and `README.md`/overview stale-Bellhop sweep. (1) FLK-3 reads "partly met" (D-329): neither deployed build holds `false_alarms_per_ping <= 0.001` at the deep 12 km site (8.2e-3 and 7.5e-3 a ping over 6000 target-free pings each, D-328, `docs/tasks/AUDIT_MEASUREMENTS.md`), so `tools/design_report.py --check` exits 1; detection is held on every seed 61 to 65 on the deployed chain. Most of the cause is found (D-339): the beams' noise is not white across the band and the hull scale draws from too few looks; the opt-in `cfar.noise_model: map` lowers the rate (baseline 7.3e-3 -> 3.2e-3, sea-state-5 alternate 1.2e-2 -> 4.3e-3; with the budget at 2e-4, 6.7e-4 and 1.4e-3) but no configuration is shown to hold 1e-3 a ping at 95 %; `map` at a budget of 2e-4 is the long-range default since D-349 (the owner), and its 10 000-ping proof does not show 1e-3 either (9 and 6 false detections, one-sided 95 % bounds 1.6e-3 and 1.2e-3; the detector before gave 82 and 71 on the same pings); it costs 0.26 to 0.32 dB on every long-range margin. (2) The depth plan's reach is continuous coverage since D-336: the reach figures quoted before (4.90 -> 8.02 km, 9.07 km, "about 9 km at 13 m") were the farthest range held, a single lobe; the +5 dB class over the 100 m shelf on the shipped 3 x 32 is held continuously to 1.80 km at 33 m (`docs/handoff/EXAMPLES.md` section 13); the trade study's committed `reach_m` values are still of the old kind (`sonar-rjto`). (3) Metal has never been compiled: the HFM re-seed switch (D-335; Metal's default stays 4, D-338), the imaging correction for a depth profile (D-337) and the steered transmit line's cone (D-344) are written for Metal, not run, and an address-space qualifier may stop the existing Metal recon and live shaders compiling (`docs/METAL.md`, `sonar-8t4c`). Nix: two derivations were built on the development machine (`acoustics-toolbox`, `gpusonar-core`); the default package and `nix flake check` were not, and no `flake.lock` is committed (D-340). (4) bellhopcxx and bellhopcuda run multi-threaded moved chain results by up to 5 dB and are not repeatable (D-331, `docs/tasks/BELLHOP_PROGRAMS.md`); bellhopcxx now runs single-threaded by default, its results inferred, not re-measured (D-333, `sonar-n3qc`). Fortran Bellhop stays the default and the CMake build now builds it (`SONAR_BUILD_BELLHOP`, a separate GPL-3 program, never linked; D-333); the default Nix outputs carry it (D-334). (5) The opt-in `refracted` tier (curved paths through a depth-only profile, FLS and SAS, both simulator engines) and the opt-in imaging correction for that profile (FLS, SAS and the 3-D FLS, on host, CUDA and, written only, Metal; D-332, D-337) are incomplete: mesh targets are not put back, the 2-D FLS needs an assumed depth (`docs/tasks/FLS_REFRACTION.md`); SPARC, a wave-solution test oracle since D-343, shows an arrival after two caustic passages with the wrong sign (178.9 degrees from SPARC's) and a near-grazing group in a gradient duct 15.9 dB too loud (cause not traced); neither is fixed, both are strict expected failures in `tests/python/test_sparc_oracle.py`. (6) Simulator stage timers and record-preserving speed-ups (D-330): the echo kernel is untouched and is 93 % of a CUDA 12 km ping; the HFM re-seed interval, 8 by default on host and CUDA since D-338 (4 on Metal; 4 everywhere before, D-335), cuts it by a quarter to a third and moved every default HFM record there by up to 2.1e-7 of the peak; `synthesis.hfm_reseed_interval: 4` gives the earlier records. (7) Results regenerated at the bottom-centre projector (D-327) and the multipath depth term made continuous (D-326) moved the depth plan and the deployed depth sigmas. (8) The FLS scenes run a classic Mills cross (D-344): 24 scenes moved to the six `fls_*_cross` sonars and six were added (132 scenarios, 39 base sonars); the default beam makes the line-array records (host bit for bit in both engines but `metadata.array_id`, CUDA to its run-to-run rounding), so no default result moved; the echo kernel gained a steered line's cone (`line_directivity`); narrow steered beams are opt-in; every beam radiates the configured source level (ours: a quarter line would be about 12 dB lower); coded transmit is not built (`sonar-j530`). (9) Environment construction in Python, ambient noise by component, a ship's source level and wind and wave feeds are in, opt-in (D-342): the feeds have never run against the live services, ISO 17208-2 was not read, and the column and variable names are `unconfirmed`. D-345 (`sonar-l9cf`): the overview documents and diagrams were swept against the tree; no code, default or result moved. D-346 (`sonar-fbv4`): `docs/SYSTEM_SUMMARY.md` and `docs/SIMULATION_SETUP.md`, generated from the tree, list what is not equivalent across families and tiers (none fixed there; `sonar-kvjc`). D-347 (`sonar-z7v9`): every Mills cross offers a 20 and a 5 degree beam with its own source level; no default beam moved. D-348 (`sonar-7gmg`): one host-made HFM result regenerated (at most 5.1e-9 dB), the CUDA-made ones left; NDBC fetched live once, Open-Meteo refused every request (daily limit) then; it ran live on 2026-12-05 after a reader fix (`8baa5da`). D-349 (`sonar-942c`): the false-alarm fix is the long-range default and FLK-3 stays partly met; six trade-study cells and four sensitivity cells go from held to not held, and eight reach-chosen depth plans move. D-350 (`sonar-1b94`): our own 2-D eigenray tracer beside Bellhop, opt-in; 16 of 35 scenes are not within 0.1 dB of Bellhop and none is switched (the owner's gate: parity on every scene). D-351 (`sonar-kvjc`): the site's wind is on the sea surface by default and unsimulated site values are said; three acceptance tests are strict expected failures that pass with the flat surface, and one deep target can give two detections on the image_source tier. D-352 (`sonar-x1jp`): the 22 seabed-origin scenes are in the surface frame with water depths that are ours; records equal to 2.0e-7 of the peak. D-353 (`sonar-87rm`): the live chain can image through a sound-speed profile in both engines, off in every shipped file. D-354 (`sonar-sd4e`): CUDA gallery regenerated under D-349 to D-352 (520.2 s on L4; 4 image_source FLS scenes move under the default wind surface, all 10 D-352 scenes within 1e-4), D-351 record-level before -> after measured across all 30 wind scenes, 33 wind/refracted scene pages redrawn on CUDA, and 132 of 132 Mills-cross scenes pass. D-355 (`sonar-1b94`, `sonar-k1gh`): our own 2-D eigenray tracer reaches 35 of 35 parity gates (0 outside; `flank_env_summer_mud_60m` passes Bellhop and 99.33 % of closed-form clusters, `fjord_static_trial_2row` agrees with step-converged PyRAM within +0.29 to +0.40 dB), `Nx2D` slices 3-D `bathymetry` per bearing, and before -> after numbers are recorded for the 10 unconverged Bellhop scenes (`docs/tasks/BELLHOP_NBEAMS_STUDY.md`; `paths: own` stays opt-in). D-356 (`sonar-95wk`, `sonar-99lx`, `sonar-8t4c`): cgroup CPU quota awareness and fused SBL DOA cut the `a10g-large` gate 4900 -> 10 ms (`test_doa.py` 631 -> 9.5 s), 0-ULP AVX2 4-channel synthesis and vectorised rough-surface scattering cut `flank_static_trial_2row` 1081 -> 413 s and 2175 -> 823 s on L4, and four Metal shader defects are fixed (`docs/METAL.md`). D-357 (`sonar-5scv`): opt-in `cfar.cell_false_alarms_per_ping` and `cfar.hull_false_alarms_per_ping` prove `FLK-3 <= 1.0e-3` at one-sided 95 % over 10 000 pings on both builds (`cal_s350e7`: 4 and 3 in 10 000, bounds 9.15e-4 and 7.75e-4, at -0.106 dB vs D-349; default unchanged). D-358 (`sonar-lmxz`): opt-in `cfar.tail_span_m`, `time_spread.max_spacing`, `time_spread.coherence_length: dahl`, and `cfar.background: smallest_of` resolve the rough-surface tail 2nd detection and all three D-351 expected failures when opted in (`docs/PHYSICS_NOTES.md` Sec. 52; defaults unchanged). D-359 (`sonar-cqy6`): `LiveChain` `imaging_profile` runs device-resident on CUDA (`cuda_graph: true` supported) and Metal Unified Memory in both engines (`flank_12km_deep` C++ 241.23 -> 80.99 ms/ping, Python 640.05 -> 139.77 ms/ping on L4, `fls_120k_live_thermocline` C++ 77.83 -> 20.78 ms/ping; off in shipped files). D-360 (`sonar-5scv`, `sonar-lmxz`, `sonar-rjto`, `sonar-brpp`): owner-approved promotion of `cal_s350e7` + `tail_span_m: 60.0` to `LONG_RANGE_CFAR` (`FLK-3` now `"met"`, `tools/design_report.py --check` exits `0`, trade study regenerated with continuous reach on HF job `6b15c921dccc34da945b002d`, `-0.106 dB` and 4 main + 31 credit cells lost vs D-349), `cfar.background: smallest_of` on `flank_face_2x32`, and `time_spread.coherence_length: dahl` on `>= 170 kHz` FLS transit/traffic scenes (removing all three D-351 expected failures). D-361 (`sonar-1b94`, `sonar-k1gh`, `sonar-brpp`): all 35 `eigenray` scenarios switched to `propagation.paths: own` and converged `n_beams` set on the 10 unconverged scenes (`flank_12km_ocean_front` `8040` beams, 1 -> 2 ship tracks; Fortran Bellhop preserved in oracle tools). D-362 (`sonar-cqy6`, `sonar-brpp`): `chain.imaging_profile: {mode: scene}` enabled uniformly across all 23 shipped backprojection deployment files including 12 km builds (`< 5 ms` flat-profile fast path; `+12.9 ms/ping` L4 `cuda_graph`). D-363 (`sonar-20rn`): interactive 3-D and time-domain HTML physics explainers (`docs/explainers/*.html`) and `docs/PHYSICS_NOTES.md` Secs. 53-56. D-364 (`sonar-fhbv`): unified `flank` naming and `FLK-1`–`FLK-4` requirement IDs across all configs, tools, tests, docs, and diagrams.
- **Two array options for the vehicle face, and the projector (D-320 to D-322, 2026-12-03; ours unless named):** the **default** build stays `flank_face_3x32` (three rows of 32 at 0.15 m, 4.8 m rows, 96 channels, 12 boards, 235.9 Mbit/s); the **alternate** `flank_face_3x40` family (`_2ring`, `_4ring`, `_8k`, `_ss5`: three rows of 40 at 0.09 m, 3.6 m rows, 120 channels, 15 boards, 294.9 Mbit/s; `docs/tasks/face3x40_study.json`) is documented and tested beside it (the owner: "leave both options documented and tested so we dont have to run again"). Worse first, measured at 12 km at the deep site, sea state 3, five seeds (`docs/tasks/face3x40_deep12_eval.json`, `docs/tasks/FACE_3X40_STUDY.md`): with one T170 ring at 197 dB the 3 x 40 does not hold the resolved hulls (closing 19/30, oblique 20/30 pings; the 3 x 32: 27/30, 30/30); the 7-9 kHz mode at 197 dB fails; and the shipped 3 x 32 sea-state-5 alternate, "met" on one seed since D-293, fails the acceptance at seed 62 over five seeds (closing 21/30, oblique 19/30). Two rings (203 dB, 4-6 kHz) hold every target on every seed on the 3 x 40 (hulls +5.17 / +4.93 dB), four rings (210 dB, 5-8 kHz) too (+10.43 / +10.76 dB). The projector is the Neptune T170 free-flooded ring (D-320; its sheet via secondary): one ring at 197 dB on the baseline, a vertical stack of two at 203 dB on the sea-state-5 alternate, four at 210 dB on `flank_face_3x40_4ring`. By the sheet one ring gives 192.5 / 196.5 / 197.5 dB at 4 / 5 / 6 kHz and no level above 6 kHz is on record: the levels used are the owner's and unconfirmed; the baseline's 10.6 % duty is over the ring's 10 % rating. It sits at the bottom centre of the face, `[0, 0, 1.0]` m (D-321; the owner's statement, the exact offset unconfirmed): the simulated direct sound at the nearest hydrophone of the 3 x 32 is 208.7 dB re 1 uPa, +38.3 dB over full scale (`docs/design/direct_sound_study.json`), a point-source figure that overstates a vertical-axis ring by an amount not on record; overload recovery and preamp protection are open hardware questions. The superseded `2 x Massa TR-1075D` pair and the placeholder position `[4, 0, 0]` m are history.
- **A supplied sound-speed profile states where it came from (`sonar-gjtk`, D-324; the moved default accepted by the owner on 2026-12-03, "Wider depth sigmas is fine."):** `sound_speed.source: measured | climatology | none`; the face builds' climatology carries a climatological spread (6 / 7 / 7 / 7 / 4 m/s, ours, unconfirmed, not read from an atlas; refused under 3 m/s); the own-ship sound speed is checked against the profile (`svs_check`); a cast's sigma grows with range and with distance from the cast. Worse first: on the 12 sweep cases the median stated depth sigma goes 51.6 -> 97.4 m and four right "submerged" calls are lost with the three wrong ones (`docs/tasks/DEPTH_RANGE.md` DR.10, `docs/PHYSICS_NOTES.md` Sec. 46, `docs/CONFIGURATION.md`). Metal was not run; the 90-case depth grid was not run on the deployed chain (D-327 regenerated it on the stripped chain, `docs/tasks/DEPTH_RANGE.md` DR.12); the five 3 x 40 builds carry the same labelling since D-325, their depths not measured.
1. **12 km no-dive depth with anchored `pre_mission` climatology & clean-room ocean feeds (`D-293`, `D-299`, `Q71/Q72`):** `flank_face_3x32.yaml` and `flank_face_3x32_ss5.yaml` ship with `sound_speed: {rung: pre_mission, profile_file: temperate_climatology.yaml, anchor_local: true}` (`unconfirmed` operational feed, `sonar-971n`), cutting 12 km median `|dz|` `148.8 -> 16.4 m` and `sigma` `+-2479 -> +-70 m` (a best case: the true launch angle and travel time given and the profile built from the truth's own base, D-315, D-316) (`submerged >= 60 m` separated in `9/24` cases at 12 km and `15/24` at 8 km vs `0/24` on `rung: local`), with clean-room `WOA23` / `Argo` / `CMEMS` / `GEBCO` / `CRUST1.0` / `TEOS-10` 75-term ingestion and smooth `exp(-dz / decay_m)` `cast_anchor_local` live AUV CTD dive blending (`python/gpusonar/environment_feeds.py`, `tools/fetch_environment.py`, D-299 & `sonar-mhu8` closed) ready once an operational feed is named (`sonar-971n`), while unmeasured deep eddies (`> z_own + 75 m`) still bound worst-case single-ping `|dz|` to `564 m` and single-thread host Ping-1 `coverage` ray-fan tracing across all 11 candidate own depths takes `~20.6 s` (`1.49 s` per depth after `RayStepper` periodic-cycle acceleration in `D-297`, down from `~125 s`; `~0.00 s` cached thereafter).
2. **Default long-range `cfar.hull_span_m: 100.0` (`D-293`, `Q67`), `cal_s350e7` + `tail_span_m: 60.0` (`D-360`), and `classify.max_step_fraction: 0.65` (`D-292`, `Q64`):** long-range Flank deployments enable `cfar: {hull_span_m: 100.0, hull_highlights: 5, noise_model: map, false_alarms_per_ping: 3.5e-5, cell_false_alarms_per_ping: 5.0e-6, hull_false_alarms_per_ping: 2.0e-6, tail_span_m: 60.0}`, proving `FLK-3 <= 1.0e-3` at one-sided 95 % across 20,000 target-free deep-site pings (`4 / 10,000` SS3, `3 / 10,000` SS5; `D-360`), gaining `+2.1..+3.4 dB` on resolved 100 m hulls, collapsing `[9..9] -> [5..5]` split detections, and fixing 12 km `closing` `multipath -> mover`, at `-0.106 dB` 3-row planning threshold cost vs D-349, merging two same-beam contacts closer than `100 m`, and widening radial tracker sigma `15.0 -> 52.2 m`. Both engines default `classify.max_step_fraction` to `0.65` (`rule: "hop"`, gap-scaled across missed pings), demoting the single-step stationary wake hop on `fls_170k_traffic` (`2.54 m/s` on an `11 m` jump -> `uncertain`), with `time_spread.coherence_length: dahl` (`D-360`) removing the remaining wake-hop false mover (`3/3` seeds `mover`, `0` false movers).
3. **2 s HFM baseline (`197 dB` rms) & 4 s HFM Sea State 5 alternate (`203 dB` rms, `D-293`, `Q68`):** the baseline is blind inside `1.5 km` (covered by opt-in `0.25 s` `short_range` mode with `GSFB` `FLAG_TEMPLATE` streaming, `D-291`, `D-293`, `sonar-ybfw`) and holds Sea State 3 (`6.9 m/s` wind: `closing` `+1.28 dB`, `oblique` `+0.73 dB` on 2-scale; `+9.48 dB` on `oblique` with `hull_span_m: 100.0`). `flank_face_3x32_ss5` (`4 s` `203 dB` HFM) holds Sea State 5 (`12.6 m/s` wind: `closing` `5/6` `+1.22 dB`, `oblique` `4/6` `+0.56 dB`; `30/30` and `30/30` over five seeds with the hull scale on the deployed chain), at the cost of a `3.0 km` monostatic blind range and `19.1 %` duty (nearly twice the T170 ring's `10 %` rating); its source is a vertical stack of two Neptune T170 rings since D-320 (level `unconfirmed`; the superseded side-by-side `2 x Massa TR-1075D` pair is history). Since `D-360`, `FLK-3` is `"met"` under explicit non-shadow scope and `tools/design_report.py --check` exits `0` (`exit 1` only if any requirement regresses to `"partly met"`).
4. **Schema `1.1.0`, `range_doppler: full` (`D-283`), zero-copy `DLPack` / `CUDA Graph` (`D-302`), and Apple Metal native hardware (`D-296`):** a schema `1.0.0` reader does not reject `waveform_type = 4` (`WaveformType::Hfm`): it checks the major version only and carries the value without a case for it (`docs/RECORD_FORMAT.md`, D-316); `range_doppler: full` (`off` opt-out) multiplies radial-velocity scatter by `6.0 s` on 2 s HFM while removing closing bias; zero-copy DMLC `DLPack` v1.0 (`kDLCPU` / `kDLCUDA`) views and opt-in `cuda_graph` steady-state replay (`CudaGraphRunner`) are available on `BackprojectSession` and `LiveChain` (D-302); and `Backend::Metal` ([`docs/METAL.md`](METAL.md)) has never been compiled with the Metal toolchain: what ran on Linux CI is host C++ emulation of the double-single arithmetic (`ds_float` `< 0.05 ps` / `< 2e-9 cycles`) and a text check of the shader files; Metal compilation (`xcrun metal`) and native macOS M1–M4 execution remain `unconfirmed` until run on a Mac.

**What was fixed and brought current through D-303:**
- **Sensor Bridge, board clocks, navigation & `short_range` wire streaming (`D-291`):** clamped `LinuxReceiverOp(..., pages=min(self._queue, 4096))` in Python `HsbLiveApp` (`python/gpusonar/sources/hsb.py`; there is no C++ Sensor Bridge operator) (`sonar-sjvq` closed), added opt-in per-board `tx_mark` alignment and `clock_scale_range` (`< 0.03 m` at 6 km under `+200 ppm`, `sonar-9a2` closed), pre-connect `warm_chain` + `min_lead_s` + cgroup `nr_throttled` diagnostics (`sonar-4zx`, `sonar-6rs` closed), rotational `omega x L` lever-arm velocity + deploy emission (`sonar-0ca`, `sonar-vjq` closed), and `GSFB` `FLAG_TEMPLATE = 0x01` mixed-window `short_range` streaming (`sonar-ybfw`).
- **FLS deploy tuning, wall/bed multipath ghosts, plain-chain CUDA residency, coverage, Apple Metal & Primer (`D-292`–`D-298`):** tuned the 8 FLS deploy files then shipped (9 since `fls_330k_3d`, D-304; `sonar-w3fq` closed), added opt-in planar-wall and bed multipath ghost classification (`sonar-izys` closed), kept plain `LiveChain` CUDA fine map device-resident (`sonar-1m4` closed), added C++ `Coverage` volume reverberation + K-tail threshold inflation + worker pool (`sonar-6jca` closed), `--plan-by reach` (`sonar-b1p0` closed), swath cross-slope warning (`sonar-cu1g` closed), universal `_Loader` YAML scientific-notation gate (`sonar-1yq` closed), CUDA Doppler scene audio (`job 6b0f647454072e8b71760e82`, `D-295`), Section 7 specs (`D-295`), Apple Silicon `Backend::Metal` (`sonar-azds` closed, `D-296`), formed-beam 3-D diagrams (`docs/layouts/formed_beams_3d.png` + `docs/figures/scenes/*_3d.png`, `sonar-08sh` closed, `D-297`), and Flank array physics primer (`docs/FLANK_PHYSICS_PRIMER.md`, `D-298`).
- **Ocean feeds, N-layer/elastic seafloor & wave oracles, 3-D mesh Kirchhoff/SBR/shadows, analog receiver & DLPack/CUDA Graph (`D-299`–`D-303`):** added clean-room `WOA23`/`Argo`/`GEBCO`/`CRUST1.0`/`TEOS-10` feeds & smooth `cast_anchor_local` live CTD blending (D-299, `sonar-mhu8` closed), non-singular `(U, W)` N-layer reflection + `.brc` + J&R `13.26` / `M.36–M.47` layered scattering + elastic `W_pp/W_ps` transmission + external `bounce.exe`/`krakenc.exe`/`scooter.exe` wave oracles (`sonar-3k1`, `sonar-hpzg` closed), singularity-free planar-triangle Kirchhoff `PO` + 2/3-bounce `SBR` + 30-bit Morton `MeshBVH` seabed shadows + `receive.analog_filter` & `receive.impairments` + `sas_uhf_600k` / `fls_400k` (`27` base sonars, `8` FLS deploy files, `108` scenarios; D-301), and zero-copy `DLPack` v1.0 + opt-in `cuda_graph` (D-302).
- **Earlier baseline milestones (`D-268`–`D-290`):** all `42/42` Flank `--self-test` trials pass directly against true range (`predicted_range_bias_m: None`, L4 `job 6b0e04e354072e8b7173bdea`), `multipath_depth` has `0/60` deep-water dishonest cases (`job 6b0d455854072e8b717244ad`), and GPU `sweep_bank` runs `1.7–2.3x` faster (`D-287`, `job 6b0e96446c5d61fff192f809`).

These notes are for whoever picks the work up next, a person or a coding
model. `docs/STATUS.md` is the authoritative list of what works and what is wrong; [`docs/FUTURE_WORK.md`](FUTURE_WORK.md) is the actionable takeover roadmap; this
file tells you how to work here and where the edges are. The wider handoff set is in
`docs/handoff/` (start at `docs/handoff/README.md`).

**Everything here is simulation and analysis, and calibration against public open data sets (D-313, `docs/calibration/*.json`). Nothing has run on a vehicle, on the Flank
boards, on a DGX Spark, a Jetson, native Apple Silicon macOS hardware, any Sensor Bridge hardware, or on the owner's own data.**

## 1. What this is

One GPU sonar suite for a forward-looking sonar (FLS), synthetic aperture sonar (SAS) and a
long-range flank array, in this repository beside the unrelated
`trajectory_classifier` package. C++20/CUDA/Metal core (`libs/`), Python package
(`python/gpusonar/`), tools (`tools/`), YAML configuration (`configs/`), tests
(`tests/cpp`, `tests/python`), documents (`docs/`).

The owner's brief asked for: Holoscan capture, a reimplementation of ASASIN
(arXiv:2101.05888), a simulator for all modes, one record format, one CUDA backprojection
kernel, YAML config, GoogleTest and pytest behind one command (`tools/test.sh`), and the
documents `PAPER_NOTES`, `HOLOSCAN_NOTES`, `OPEN_SOURCE`, `DECISIONS`, `STATUS` (kept
current), `RESULTS`, `PHYSICS_NOTES` and a README.

## 2. Rules that are in force

From the owner's brief:

- Tests before or alongside components. Never mark a milestone done with failing tests.
  Never weaken a test to make it pass without saying so plainly.
- **Stop and ask the owner before**: adding a large or copyleft dependency; changing the
  record schema (`docs/RECORD_FORMAT.md`, bumped from `1.0.0` to `1.1.0` with owner approval in D-283 to add `WaveformType::Hfm = 4`); changing any FPGA code; acting when the paper
  and a cited reference disagree in a way that changes results.
- GPL and LGPL code may be used only as a separate test oracle or optional tool, never
  linked into the core. Bellhop, Bellhop3D, KRAKEN, `bounce.exe`, `krakenc.exe` + `field.exe`, `scooter.exe`, `sparc.exe` (test oracle for pulses, D-343), and optional `bellhopcxx` and `bellhopcuda` run as separate processes; PyRAM is
  imported by tests only (D-149, D-300). Our clean-room C++20/NumPy `own_rays` solver is the `eigenray` tier's default (`paths: own`, D-361, D-379), while Bellhop is the opt-in `paths: bellhop` program and credibility oracle and, since
  2026-11-26 with the owner's approval, Bellhop3D is the opt-in `eigenray3d` tier's program
  (`python/gpusonar/sim/bellhop3d.py`; nothing linked or copied).
- Outside code vendored with the owner's approval: three.js 0.170.0 (MIT), one unmodified file of 691,648
  bytes under `third_party/three/`, embedded only into the generated 3-D scene pages
  (`python/gpusonar/viz/page3d.py`) and never imported by the suite, the simulator or the chains; the owner
  approved the viewer dependency ("dependency is fine") and, on 2026-11-27, taking it from the npm registry
  after the two CDNs were refused by the network policy ("Yes its acceptable"; D-248; `docs/OPEN_SOURCE.md`
  2g, 3.14). Bring any further browser library to the owner first.
- Do not copy code from any closed or GPL source into the core.
- Do not invent numbers that a paper reports.
- Unconfirmed hardware facts live in config, not code.
- Record every open-source decision in `docs/OPEN_SOURCE.md`.

Set by the owner since (each is in `docs/DECISIONS.md`):

- **The owner approves each work package before it starts, and any change that moves a
  default result before it is merged.** Bring before -> after numbers on a representative
  case, worst first. New behaviour is opt-in unless the owner says otherwise.
- **Defaults the owner chose, not to be moved without asking:** `auto` is the default
  backend everywhere and `cuda` / `metal` never fall back silently (D-147, D-296); the Sensor Bridge loopback test
  runs at real time and a failure is reported, not retried (D-153); the gallery's FLS
  classification uses `row_snr_db: 6` (D-154), `FLANK_MULTIPATH = True` and `RANGE_DOPPLER = "full"` (D-279); echo grouping and what the gallery scores
  (D-155, D-172); detections at their reflection time (D-156); the classifier fits the
  measured positions (D-157) with `classify.max_step_fraction: 0.65` wake-hop guard (`D-292`); the leading edge is the live chain's default range (D-160)
  and the gallery's (D-178); the Sensor Bridge receive thread count (D-162) and `pages <= 4096` `LinuxReceiverOp` clamp (`D-291`); ping 0's
  height free in motion estimation and the window energy gate (D-164, D-171); the
  detector's constants stay as they are (D-168); a per-board stream's missing span drops its
  ping (`missing: drop`, D-184); the Sensor Bridge receiver's queue holds 4 s of stream
  (D-187); a frame damaged in the first 0.25 s of a Flank-rate loopback is start-up loss
  (D-188); `flank_patrol`'s small vehicle stays a hard target (D-198); the long-range baseline is the
  plain filter with Doppler filter banks (`doppler.mode`, `doppler.tone`) off (D-244), `cfar.range_edge_correction: pulse`
  on by default on modulated leading-edge pings (D-280), `cfar.hull_span_m: 100.0` (`hull_highlights: 5`), `cal_s350e7`, and `tail_span_m: 60.0` on by default on long-range Flank deployments (`D-293`, `D-360`), `propagation.paths: own` on all 35 `eigenray` scenes and `make_eigenray_provider` (`D-361`, `D-379`), the arrival cap `max_arrivals_cap: 64` on every eigenray provider (the owner 2026-12-09, "lets just set 64 everywhere", after 128 was measured: the gravel ship +0.74 dB one-way, the 12 km ship +0.05 dB, for 1.4 to 3.5 times the GPU run time; sonar-emsw), `chain.imaging_profile: {mode: scene}` across all 23 backprojection deploy files (`D-362`), `sound_speed.rung: pre_mission` (`anchor_local: true`) on 3-row Flank face builds (`D-293`), and `range_doppler: full` on by default on LFM/HFM sweeps
  with `range_doppler: off` opt-out (D-283); its waveform is a 2 s hyperbolic sweep at 197 dB (D-256 decided,
  D-262 done, carried natively as `WaveformType::Hfm = 4` in schema `1.1.0` since D-283; `4 s` at `203 dB` on the Sea State 5 alternate `flank_face_3x32_ss5` since `D-293`): blind inside 1.5 km,
  no single-ping range rate, range-Doppler coupling `f_stop T / B = 6 m` per m/s corrected from ownship nav +
  fitted track velocity by default (`range_doppler: full`). The scenes and tests made for the 1 s linear sweep
  (the three elevation scenes, the bank's scene `flank_12km_large_submerged`, the 0.1 s builds) state it.
  The SAS seabed (the owner, 2026-12-09: "make the fast seabed the default for sas"; `sonar-lnnh`): in a SAS-mode
  scenario a `type: seafloor` item without `synthesis` takes the convolution bed where it supports the scenario (free
  field, a still Lambert bed, an analytic pulse, no beam plan, board clock errors, cross-ping echoes, INS pose table or
  wake curtain) and the point bed otherwise, with one log line naming the bed and why; `synthesis: points` names the
  point bed, the reference. Known limit: its raw element records differ from the point bed's by -58 to -67 dB of a
  patch's energy off the transmit main lobe (-71 dB at broadside) while the SAS image agrees to -80 dB; use
  `synthesis: points` for raw off-broadside records (`docs/tasks/SAS_IMAGE_QUALITY.md` section 14.4).
  The SAS static scatterers through the same synthesizer (`synthesis.static_scatterers: convolution`): the owner
  accepted it as the SAS default on 2026-12-09, but it ships opt-in (default `points`) until a reframe difference is
  explained (`tests/python/test_surface_frame.py` on `wreck_sas` 1.5e-4 and `rail_cylinder_glint` 8.6e-6 of the peak
  against 6e-7; `docs/tasks/SAS_IMAGE_QUALITY.md` section 14.5).
- **Left opt-in on purpose** (each measured better on some scenes and worse on others):
  the per-axis outlier test `classify.outlier_alpha` (D-159), the classification rules from
  detections (D-152), planar-wall and short-delay bed multipath ghost classification (`classify.multipath.walls`, `bed_static`, `D-292`), the sub-grid Flank bearing (D-176), merging FLS detections before tracking (D-135), a board clock's
  rate, transmit-mark alignment, range scaling, and discipline (`source.clock_ppm`, `source.clock`, `source.boards.align_by_tx_mark`, `source.clock_scale_range`, `source.min_lead_s`, D-185, D-285, D-291), SO(3) finite-difference attitude rates (`nav.estimate_rates`, `D-291`), the K
  reverberation shape from a density and K-tail coverage threshold inflation (`k_shape`, D-196, D-294, `WorldTexture` `D-371` enabled on `fls_120k_cluttered_seabed`), image sources off a tilted bed and walls as any
  plane (D-201), the `eigenray3d` tier (2026-11-26), the range integration
  `cfar.integrate_cells` (D-97), and enabling `short_range.enabled: true` on shipped Flank builds (D-265, D-281, D-291, D-293). Turning one on by default is the owner's call.
- **The two live-chain engines are kept equal.** A behaviour change in the Python engine
  (`python/gpusonar/live.py`, `detect.py`, `classify.py`) is made in the C++ engine
  (`libs/live`) in the same package and held by the parity tests in
  `tests/python/test_live_cpp.py`.
- **Every change names its source**: a paper and equation, a datasheet, an opened
  implementation, or "ours" with the reason, in the status words of `docs/REFERENCES.md`
  (confirmed, via secondary, ours, unconfirmed).

Privacy and access, set during the work:

- The owner's email and project details are private. The **only** approved external
  destination for project content is Hugging Face: the private dataset
  `mszarski/gpusonar-ci` and HF Jobs. Literature and product searches use generic terms
  only. No contact, quote or registration forms, no accounts, no emails.
- **Nothing is deleted from the Hugging Face dataset without the owner's say.** A job
  uploads under its own tarball name and its own folder (`GPUSONAR_UPLOAD_PATH`) and
  touches no other file there.
- **APL-UW TR 9407 is distribution-limited. A download of it was denied. Do not download
  or read it from anywhere, and do not route around the denial** (not through a subagent
  either). The owner's ruling: "Use anything from arxiv that cites things you need".
- Paywalled, login-gated or bot-challenged pages: move on. No sci-hub.
- Licensed downloaded data (UACR, Watermark, Smart Ocean channel soundings) is never
  committed or redistributed; only derived tables and figures, with attribution.
- No `LD_PRELOAD` or capability tricks in HF containers. Never paste or print the HF token.

Repository and git:

- Push only to `claude/gpu-sonar-suite-u289p5`. No pull request unless the owner asks.
- Commit messages end with the co-author and session trailer lines the harness specifies.
  No model identifier in any committed artifact.
- Issue tracking is `bd` (beads), prefix `sonar-`. Put it on the path first:
  `export PATH=$PATH:$HOME/.local/bin:$HOME/go/bin`. Every `bd` write re-exports
  `.beads/issues.jsonl`, which then needs its own commit; a stop hook refuses to end a turn
  with uncommitted changes. Only the orchestrating session runs `bd`; an agent in a
  worktree does not, and lists follow-ups in its report instead.
- `.claude/worktrees/` is excluded locally. Remove an agent worktree with
  `git worktree remove -f -f <path>` and delete its branch after merging.

Writing style the documents hold to: plain statements, what failed or got worse is stated
first and in bold, nothing is called fixed that was not measured, every number names the
tool and commit it came from.

## 3. How to build and test

The container has 15 GB of RAM and 4 cores and no GPU, and a few GB of free disk. More than
one test process at a time, or a wide build, exhausts it.

```bash
cd <repository root>                               # the checkout (or a worktree)
export OMP_NUM_THREADS=2 PYTHONPATH=$PWD/python
export GPUSONAR_BELLHOP=<path to bellhop.exe>     # optional: 2-D eigenray uses own_rays by default; CMake builds Bellhop when gfortran is present
cmake --build build -j2                            # build/ is the CPU build
ctest --test-dir build --output-on-failure         # the entry named `pytest` is the whole pytest run
```

`tools/test.sh` does configure, build and ctest in one command (`cmake -S . -B build -G
Ninja`, `cmake --build build`, `ctest`; `SONAR_BUILD_DIR`, `CMAKE_BUILD_TYPE` and
`SONAR_CMAKE_ARGS` override), but builds at full width; on this machine run the two steps
above instead. The whole suite took about two hours here when last timed (2026-11-19). For
a quick check run single pytest files, one at a time:
`python3 -m pytest tests/python/test_live.py -q -p no:cacheprovider`.

A build for a worktree (checked against `CMakeLists.txt`: the options exist with these
names; `SONAR_BUILD_TESTS` and `SONAR_BUILD_PYTHON` default ON, `SONAR_BUILD_HOLOSCAN`
OFF, `SONAR_ENABLE_CUDA` AUTO, `SONAR_CERES_DIR` `/opt/ceres-nosuitesparse`):

```bash
cmake -S <worktree> -B <build dir outside the worktree> -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSONAR_BUILD_TESTS=ON -DSONAR_BUILD_PYTHON=ON -DSONAR_ENABLE_CUDA=OFF -DSONAR_BUILD_HOLOSCAN=OFF \
  -DSONAR_CERES_DIR=/opt/ceres-nosuitesparse -DSONAR_ALLOW_SUITESPARSE=OFF
cmake --build <build dir> -j1          # one job when other builds run at the same time
export PYTHONPATH=<worktree>/python OMP_NUM_THREADS=1
```

The Python module is written into `<worktree>/python/gpusonar/` (ignored by git). **The
built module in the main checkout can be older than the C++ sources**: on 2026-11-24 it
dated from 2026-11-22 and `tools/sonar_live.py --scenario ...` failed there with
`KeyError: 'classify_max_fit_rms_bearing'`. Rebuild before trusting a local failure.

**Bellhop is part of the build (sonar-vuey); 2-D `eigenray` runs natively without it (`own_rays`, D-361, D-379).** All 40 2-D `eigenray` scenarios (35 before the five twins of sonar-umqd) and `make_eigenray_provider` default to our clean-room C++20/NumPy `own_rays` solver (`paths: own`), so `135` of `141` scenarios run without `gfortran` or `bellhop.exe`. With `gfortran` and `make` installed, the CMake build
(option `SONAR_BUILD_BELLHOP`, default ON; `cmake/BellhopProgram.cmake`) fetches the Acoustics Toolbox
(GPL-3) at the revision `tools/build_oracles.sh` pins, builds Fortran `bellhop.exe` and `bellhop3d.exe` as
separate programs (never linked) into `<build>/bin`, and copies them to `<worktree>/python/gpusonar/_bin`
(git-ignored) for the 6 opt-in `eigenray3d` scenarios (`Bellhop3D`), the `paths: bellhop` oracle checks, and stratified `depthplan.py`. That adds a shallow fetch of the toolbox (its `.git` is about 40 MB) and, measured here, 9 s for the `bellhop` target (fetch and build) to a fresh build. The package
finds them with no environment variable. The search order is `GPUSONAR_BELLHOP` / `GPUSONAR_BELLHOP3D`, then
that built-in place, then PATH. Without `gfortran`, or offline, the build goes on and prints one loud
warning that `eigenray3d`, `paths: bellhop` oracle checks, and SSP `depthplan` runs will skip unless configured. The fixes are `apt-get install gfortran make`, or
`-DSONAR_BELLHOP_SOURCE_DIR=<local Acoustics Toolbox checkout>` for an offline machine.
`-DSONAR_BUILD_BELLHOP=OFF` switches it off. Licence notes: `docs/OPEN_SOURCE.md` 3.18, 3.20. bellhopcxx and
bellhopcuda are not built by default; they stay behind `tools/build_oracles.sh --bhc`.
A Bellhop also exists in the session scratchpad at `<scratchpad>/at/Bellhop/bellhop.exe` (the scratchpad
is not durable). `tools/build_oracles.sh` still builds Bellhop, Bellhop3D and KRAKEN for the oracle tests.
With a built-in Bellhop the Bellhop-dependent oracle tests run on a plain `pytest` instead of skipping,
which makes a whole CPU run longer (see `docs/handoff/TESTS.md` section 1). Without any Bellhop they skip,
and the run ends with a line counting those skips; with `GPUSONAR_REQUIRE_ORACLES=1` they fail instead. Other switches (the full table is
`docs/handoff/TESTS.md` section 1): `GPUSONAR_BELLHOP3D` (Bellhop3D; else `bellhop3d.exe` beside
Bellhop), `GPUSONAR_SLOW_ORACLES=1` (the 8-minute acceptance of the `eigenray3d` tier, not part of
the suite; its skip names no oracle variable, so `GPUSONAR_REQUIRE_ORACLES=1` does not fail it),
`GPUSONAR_HSB_STUDY=1` and `GPUSONAR_HSB_TIMING=1` (Sensor Bridge measurements, not tests),
`GPUSONAR_DOPPLER_STUDY=1` (the margin tests of the Doppler scenes) and `GPUSONAR_DOPPLER_CHAIN=1` (the
chain's acceptance on `flank_patrol_doppler_tone`; not run yet: the scene's simulation did not finish in
4 h 40 min on this machine, D-237); in the GPU job,
`GPUSONAR_SHARD=I/N` (one shard of the test files, D-239).

The Holoscan and Sensor Bridge tests cannot run here (the SDK cannot be imported in this
container); they skip locally and run in the GPU job.

A container restart kills background jobs (it happened once, mid-suite). Committed and
pushed work is safe; anything only in the scratchpad or a running process is not.

## 4. GPU work goes through Hugging Face Jobs

The owner's instruction: "Use huggingface to test all gpu things" and "You can use hf to
build cuda". The `hf` CLI is installed and logged in. The pattern:

1. `git -C <worktree> archive --format=tar.gz -o <name>.tar.gz HEAD` (your own tarball name)
2. `hf upload mszarski/gpusonar-ci <name>.tar.gz <name>.tar.gz --type dataset`
3. Launch a job that downloads the archive and runs `tools/gpu_job.sh`.
4. Remove the local tarball afterwards (the disk is small). Leave the dataset as it is.

The launcher script lives in the scratchpad (`hf/launch_named.sh`; not durable); its whole
content is:

```bash
#!/usr/bin/env bash
# launch_named.sh <tarball-name.tar.gz> <flavor> <timeout> [-e KEY=VAL ...]
tb=$1; flavor=$2; to=$3; shift 3
hf jobs run --detach --flavor "$flavor" --timeout "$to" --secrets HF_TOKEN "$@" \
  nvidia/cuda:12.6.3-devel-ubuntu24.04 bash -c "apt-get update -qq && apt-get install -y -qq python3-venv python3-pip > /dev/null && python3 -m venv /opt/b && /opt/b/bin/pip install -q huggingface_hub && export PATH=/opt/b/bin:\$PATH && hf download mszarski/gpusonar-ci $tb --type dataset --local-dir /w > /dev/null && mkdir -p /w/s && tar -xzf /w/$tb -C /w/s && cd /w/s && (bash tools/gpu_job.sh; echo JOB_EXIT \$?)" \
  2>&1 | grep -o "mszarski/[0-9a-f]\{24\}" | head -1
```

The full suite before a merge (what "2278 passed, 102 skipped, 1 xfailed" was run with):

```bash
launch_named.sh <name>.tar.gz l4x1 3h -e GPUSONAR_ORACLES=1 -e GPUSONAR_CERES=1 \
  -e GPUSONAR_HOLOSCAN_CPP=1 -e GPUSONAR_HSB=1 -e GPUSONAR_REQUIRE_ORACLES=1
```

The same suite in shards (D-239): three jobs at once, the same switches plus `GPUSONAR_SHARD`; each shard
runs its share of the test files (`tools/test_shards.py`, weights in `tests/python/shard_weights.json`;
the C++ suites in shard 1). **The suite has passed when every shard has.** Each shard pays the whole build,
so three cost more GPU time than one job; the first trial was done about 60 minutes after launch, against
85 minutes of tests alone unsharded (D-239).

```bash
for i in 1 2 3; do
  launch_named.sh <name>.tar.gz l4x1 3h -e GPUSONAR_ORACLES=1 -e GPUSONAR_CERES=1 \
    -e GPUSONAR_HOLOSCAN_CPP=1 -e GPUSONAR_HSB=1 -e GPUSONAR_REQUIRE_ORACLES=1 -e GPUSONAR_SHARD=$i/3
done
```

Job modes of `tools/gpu_job.sh` (its header, `bash tools/gpu_job.sh --help`, lists every
switch and variable; uploads happen only with `-e GPUSONAR_UPLOAD_REPO=<dataset>`, into the
folder `GPUSONAR_UPLOAD_PATH`, which defaults to the mode's name):

| Mode | How | Typical time on `l4x1` | Output |
| --- | --- | --- | --- |
| whole test suite (default, `GPUSONAR_JOB` unset) | the command above; `GPUSONAR_HSB=1` builds Sensor Bridge 2.7.0 and implies the Holoscan C++ operators | about 45 to 50 min (49 min 55 s for D-201's); timeout 3h | log only; grep for `passed` and `JOB_EXIT` |
| `gallery` | add `-e GPUSONAR_JOB=gallery -e GPUSONAR_ORACLES=1 -e GPUSONAR_CERES=1` (`GPUSONAR_GALLERY_ARGS` appended to `tools/gallery.py --backend cuda`) | about 20 to 40 min including build; the 26 scenes themselves take 628 s (`docs/SCENARIOS.md`, D-279) | 57 files in the folder, default `gallery` |
| `clseval` | `-e GPUSONAR_JOB=clseval -e GPUSONAR_ORACLES=1` (`GPUSONAR_CLSEVAL_ARGS`, e.g. `--seeds 10 --commit <hash>`) | about 50 min for 12 scenes x 10 seeds | `classify_rules_eval.json`, `.md` and `captures/` |
| `falsealarm` | `-e GPUSONAR_JOB=falsealarm` (`GPUSONAR_FA_ARGS`, e.g. `--maps long_range`) | not recorded; the three-row static count timed out at about 43 000 pings (D-168) | `at_default.json` |
| `benchall` | `-e GPUSONAR_JOB=benchall -e GPUSONAR_ORACLES=1 -e GPUSONAR_CERES=1` (`GPUSONAR_SCALE` default 1, `GPUSONAR_BENCHALL_ARGS`, `GPUSONAR_BENCHALL_PYTEST`) | timeout 150m | `gpu_benchmark_all.json` and `.md` |
| `motion` | `-e GPUSONAR_JOB=motion -e GPUSONAR_CERES=1` | not recorded | log only: `tests/python/test_motion*.py`, then `tools/motion_study.py timing` |
| `elevbench` | `-e GPUSONAR_JOB=elevbench` (`GPUSONAR_ELEVBENCH_ARGS`) | timeout 60m | `flank_stage2.json` |
| `liveablate` | `-e GPUSONAR_JOB=liveablate` (`GPUSONAR_LIVEABLATE_ARGS`) | not recorded | `live_chain_ablation.json` |
| `benchmark` | `-e GPUSONAR_JOB=benchmark` (`GPUSONAR_SCALE` 2, `GPUSONAR_PIXEL` 0.05 m, `GPUSONAR_MODES` `sas,fls,flank`) | not recorded | log only: one `BENCHMARK_JSON {...}` line |
| `doppler` (D-241) | `-e GPUSONAR_JOB=doppler -e GPUSONAR_ORACLES=1` (Bellhop): `tools/doppler_gpu_runs.sh /work/doppler`, simulator and chain on the device. Sub-runs `GPUSONAR_DOPPLER_RUNS` (default `tone,falsealarm,timing`; since D-258 `tone` and `ls12` take a second pass on the same cached pings with the tracker taking the tone's range rate; only when named: `ls12`, the 12 km large-submerged scenes of D-243, since D-246 with the train scene run again with the grating-lobe notch off on the same cached pings, `hfm12`, D-247: `flank_12km_large_submerged` with the linear and the hyperbolic sweep at 1 s and 4 s, plain and with the bank, `deep12`, D-260: `flank_12km_deep_sea_state_5` at sea states 3, 4, 5 case by case (`GPUSONAR_DOPPLER_DEEP12_CASES`; any `<ss>_<lfm\|hfm><seconds>[p<level>][_cfar]`, e.g. the energy candidates of DOPPLER.md DM.5), and `regen`, D-260: the outputs D-251/D-272 made stale through `tools/regen_stale.py` (`GPUSONAR_DOPPLER_REGEN_PARTS`, default `bank,d3,ls,baseline,p12km`; `GPUSONAR_DOPPLER_REGEN_TREE` names the tree)), each under its own limit `GPUSONAR_DOPPLER_TIMEOUT_TONE`, `_FALSEALARM`, `_TIMING`, `_LS12`, `_HFM12`, `_DEEP12` (a case's), `_REGEN` (a part's) (80m, 30m, 40m, 110m since D-258 (80m before), 150m, 45m, 60m); `GPUSONAR_DOPPLER_DEEP12_ARGS` is appended to each `deep12` call; `GPUSONAR_DOPPLER_FA_PINGS` (4000) and `GPUSONAR_DOPPLER_FA_ROW_SECONDS` (780) size the false-alarm count; `GPUSONAR_DOPPLER_TONE_ARGS`, `_FA_ARGS`, `_TIMING_ARGS`, `_LS12_ARGS`, `_HFM12_ARGS` are appended; `GPUSONAR_DOPPLER_BACKEND=host` and `GPUSONAR_DOPPLER_QUICK=1` are a plumbing check on a CPU that measures nothing (`tests/python/test_doppler_gpu_job.py` runs it with `GPUSONAR_DOPPLER_JOB_QUICK=1`). `bash tools/doppler_gpu_runs.sh --help` is the authority | `regen` all 5 parts ~37 min on L4 (job `6b0c0bef6c5d61fff18f23ba`, D-273); the tone scene's 6 pings simulated in 189 s; the bank's false-alarm rows stopped at their one-hour limit (D-241) | `doppler_tone_eval.json`, `doppler_bank_at_default.json`, `timing_*.json`, with `ls12` `ls12_tone_train.json`, `ls12_tone_train_lobe_off.json` and `ls12_tone_alternate12.json`, with `hfm12` `hfm12_<wave><T>[eq]_*.json`, with `deep12` `deep12_<case>.json` (summarised by `tools/deep12_eval.py`), with `regen` the committed files' names with the stale parts replaced, with the D5 passes `doppler_tone_eval_rate.json`, `ls12_tone_train_rate.json`, `ls12_tone_alternate12_rate.json`, one log a sub-run, uploaded after each sub-run (default folder `doppler`); exit status the first failing sub-run's (124: stopped by its limit) |
| `depthrange` (D-266, D-273, D-280) | `-e GPUSONAR_JOB=depthrange`: `tools/depth_range_sweep.py --backend cuda`, the depth estimate against range on the three-row face with the 2 s hyperbolic baseline, three sweeps (deep water at own depth 225 m and 30 m, 100 m of water at 30 m), 1.7 to 12 km, targets at 4, 30, 60, 150 and 300 m, two seeds, 3 pings; `GPUSONAR_DEPTHRANGE_ARGS` replaces the sweeps' common arguments; then the pooled tables. `docs/tasks/DEPTH_RANGE.md` DR.7, DR.8 | ~25 min on `l4x1` across all 90 cases (job `6b0d455854072e8b717244ad`, D-280) | `deep_own225.json`, `deep_own30.json`, `shelf100_own30.json` and their logs, uploaded after each sweep (default folder `depthrange`), then `tables.md` and `pooled.json` (committed as `docs/tasks/depth_range_sweep.json` in `3c32d61`, D-280) |
| `tradestudy` (D-327) | `-e GPUSONAR_JOB=tradestudy -e GPUSONAR_ORACLES=1`: `tools/flank_trade_study.py` run again in parts on the host's cores, merged by `--merge`, then `--report` (`GPUSONAR_TRADESTUDY_PROCS`, `_TIMEOUT`); needs no GPU: a cpu flavor with `SONAR_CMAKE_ARGS=-DSONAR_ENABLE_CUDA=OFF` | not recorded here | `flank_trade_study.{json,md}` and the parts, to `GPUSONAR_UPLOAD_PATH` (default `tradestudy`); run it again for D-336's continuous reach (`sonar-rjto`) |
| `simtiming` (D-330) | `-e GPUSONAR_JOB=simtiming -e GPUSONAR_ORACLES=1`: the simulator's stage timers, host and device (`tools/sim_speed_runs.sh --help`: `GPUSONAR_SIMTIMING_RUNS`, `_TREES`, `_LIMIT`) | not recorded here | log only |
| `hfmreseed` (D-335; the default 8 on host and CUDA since D-338) | `-e GPUSONAR_JOB=hfmreseed -e GPUSONAR_ORACLES=1`: `tools/hfm_reseed_study.py` on `GPUSONAR_HFMRESEED_RUNS` (default `flank_12km_3row` on CUDA with the chain, `flank_12km` on CUDA and host); `GPUSONAR_HFMRESEED_CTEST` / `_PYTEST` first | not recorded here | log only (`HFMRESEED_JSON` lines) |
| `bhprograms` (D-331) | `-e GPUSONAR_JOB=bhprograms -e GPUSONAR_BHC_ORACLES=1`: Fortran Bellhop, bellhopcxx and bellhopcuda on the suite's own Bellhop runs (`tools/bellhop_programs.py`; `GPUSONAR_BHPROG_SCENES`, `_MAX_CASES`, `_RESULTS`) | not recorded here | JSONs to `GPUSONAR_UPLOAD_PATH` (default `bhprograms`); `docs/tasks/BELLHOP_PROGRAMS.md` |

Flavours and pitfalls:

- **`l4x1` is the reference flavour.** Every timing and every Sensor Bridge number in the
  documents is from an L4 unless it says otherwise.
- L4 capacity can be unavailable for hours (the job sits in `SCHEDULING`). `a10g-large`
  is an acceptable fallback for tests. **`a10g-small` is not, for a job that builds Ceres** (the owner approved it on 2026-12-03 for other jobs, D-328; D-328 to D-337 ran there): its 16 GB ran out in the
  Ceres build and the job hung at 0 % CPU, and it has a 3-CPU cgroup quota the affinity
  does not show (D-173).
- `hf jobs wait <id>` returned early while a job was still `SCHEDULING`. Poll
  `hf jobs inspect <id> --format json` instead, then `hf jobs logs <id>`.
- One GPU job at a time per agent unless explicitly directed by the owner; timeout 3 h at most.
- Results come back with
  `hf download mszarski/gpusonar-ci --type dataset --include "<folder>/*" --local-dir <dir>`.
  Copy gallery files into `docs/figures/`. `tests/python/test_realistic_scenes.py::test_documented_full_size_classes`
  reads `docs/figures/gallery.json`, so a new gallery can break it; update its expectations
  honestly, with a comment saying what got worse.

## 5. Where things are

| Need | Read |
| --- | --- |
| The handoff set: entry point, hardware, software, tests, outputs | `docs/handoff/README.md`, `HARDWARE.md`, `SOFTWARE.md`, `TESTS.md`, `OUTPUTS.md` |
| Takeover roadmap: owner decisions blocking default flips, ready software packages, acoustic & hardware milestones | `docs/FUTURE_WORK.md` |
| Visual architecture, hydrophone & 3-D beam layouts, and 132-scenario atlas | `docs/ARCHITECTURE.md` (`docs/architecture/{how_it_works,simulation_chain,real_chains,backends,dataflow,live_chain}.png`, `tools/architecture_diagrams.py`), `docs/HYDROPHONE_LAYOUTS.md` (39 base sonars, `docs/layouts/{overview_all_sonars,flank_arrays,formed_beams_3d,beams_3d_gallery,beams_3d_steered_and_vernier}.png`, `docs/layouts/beams_3d_viewer.html`, `tools/hydrophone_layout_diagrams.py`), `docs/FLANK_PHYSICS_PRIMER.md` (`docs/primer/*.png`), `docs/SCENARIO_ATLAS.md` (`docs/scenarios/*.png` via `tools/scenario_diagrams.py`, `docs/figures/scenes/{*.png,*.html}` via `tools/scenario_view.py`, `docs/figures/scenes/*_3d.png` via `tools/scenario_beams_3d.py`) |
| What works, what is wrong, questions for the owner | `docs/STATUS.md` (open items and owner questions 1 to 79) |
| Why anything is the way it is | `docs/DECISIONS.md` (D-1 to D-363; later entries amend earlier ones) |
| Every measured number, executive benchmark table, and reproduction commands | `docs/RESULTS.md` (executive summary + GPU tables), `docs/benchmarks/README.md` |
| Scenes, with figures and per-scene results | `docs/SCENARIOS.md`, `docs/SCENARIO_ATLAS.md`, `docs/figures/` (gallery of D-354, L4 job `6b14a7dfdccc34da9455c85b`, `520.2 s`; before it D-297, job `6b0fcd1c54072e8b7177212e`, `714.4 s`) |
| Work waiting on owner input, written as briefs for an agent | `docs/FUTURE_WORK.md`; `docs/tasks/VEHICLE_ADAPTERS.md` (`sonar-o7m`), `docs/tasks/REAL_DATA.md` (`sonar-sul`); `docs/tasks/PROPAGATION_3D.md` (`sonar-rcq` closed, `sonar-3rnh` open); `docs/tasks/DOPPLER.md` (`sonar-u1fu`); `docs/tasks/DEPTH_RANGE.md` (DR.1 to DR.12; the 90-case 2 s HFM sweep regenerated in DR.12, A10G job `6b11fc9a9a452457e1864f5f`); `docs/tasks/FLS_REFRACTION.md` (the `refracted` tier, `sonar-xp9i`); `docs/tasks/BELLHOP_PROGRAMS.md` (Fortran Bellhop, bellhopcxx and bellhopcuda compared, `sonar-249n`); `docs/tasks/AUDIT_MEASUREMENTS.md` (the deployed chain at the deep 12 km site, `sonar-esy9`) |
| The Flank array design, budget, builds | `docs/DESIGN.md` (generated by `tools/design_report.py`, `FLK-3` "met" since D-360, "partly met" D-329 to D-359), `docs/REFERENCE_DESIGN.md`, `docs/DEPLOYMENT.md`, `docs/design/` (`flank_trade_study.md`, `build_face_3x32_ss5_{hardware,timing}.png`) |
| Config keys | `docs/CONFIGURATION.md`; files in `configs/{sonars,scenarios,environments,deploy,builds,chains,nav}` |
| Assumptions, literature provenance, and physics derivations | `docs/ASSUMPTIONS_AND_REFERENCES.md` (with Section 7 Bucket 3 specs), `docs/REFERENCES.md`, `docs/references/CONFORMANCE.md`, `docs/PHYSICS_NOTES.md` (Secs. 1 to 57), `docs/PAPER_NOTES.md` |
| Record format (schema 1.1.0 since D-283) | `docs/RECORD_FORMAT.md` |

Code worth knowing first:

- `libs/live/` and `python/gpusonar/live.py`: the long-range live chain (beamform, detect,
  track, classify, elevation and depth). Two engines, C++ and Python, held equal by tests.
- `python/gpusonar/buildspec.py` and `tools/build_from_spec.py`: the build-spec generator.
  Twelve Flank build specs in `configs/builds/` (the staged 3 x 32 builds, the sea-state-5 alternate `flank_face_3x32_ss5`, the five `flank_face_3x40*`); it writes sonar and deployment files and runs
  per-build self-tests (`--check-shipped` verifies the committed files match).
- `tools/gallery.py`: runs 26 scenes end to end and writes `docs/figures/gallery.json` (with `--quick`: `build/gallery_quick/`, not committed).
- `tools/classify_rules_eval.py`: the same scenes over several seeds, with saved captures
  that can be re-scored offline; the ten-seed numbers of D-159 to D-181 come from it.
- `tools/sonar_live.py`, `tools/sonar_live_hsb.py`, `apps/sonar_live.cpp`: the live chain
  as a program (Python, through Sensor Bridge, standalone C++).
- `tools/hsb_host_check.py`: a read-only check of a host for Sensor Bridge's socket receiver
  at a Flank build's rate, and the command that measures it there (`DEPLOYMENT.md`,
  "Checking a host and making the measurement"; not run on such a host yet).
- `tools/hsb_frame_timing.py` (the receive path's cost a frame, D-190, D-285), `tools/live_chain_timing.py`
  (chain and synchronisation time a ping on the Flank trials, D-191, and GPU Doppler `sweep_bank` timing, D-241, D-242, D-287), `tools/eigenray_tl_check.py`
  (each eigenray scenario's target loss by each route, D-197), `tools/board_merge.py` (a relay for
  per-board streams; every receiver merges itself since D-200).
- `python/gpusonar/sim/bellhop3d.py`: the opt-in `eigenray3d` tier (Bellhop3D as a separate
  process; `docs/tasks/PROPAGATION_3D.md`).
- `tools/flank_12km_study.py`, `tools/fjord_rehearsal.py`, `tools/design_report.py`: the
  studies behind the design documents.
- `tools/doppler_tone_eval.py` (D-237: the tone path end to end through both engines, per target and
  ping, with the background's false detections) and `tools/doppler_bank_threshold.py --chain cfar` (the
  CFAR combiner's false detections on noise); `tools/test_shards.py` (D-239: the shard a GPU job runs);
  `tools/doppler_gpu_runs.sh` (D-241: the `doppler` job mode's sub-runs; `--help` lists its variables).
- `tools/deep12_eval.py` (D-260, D-275: each deep-site case set against the planner's prediction from the trade study's
  own functions; `--predict CASE`, `--predict-cases`), `tools/regen_stale.py` (D-260: which parts of each output
  D-251/D-272 made stale, `--list`, and their rerun), `tools/gallery.py --evidence` and `--reverb` (D-259, opt-in: each
  track's classifier evidence; an old reverberation law for comparison).
- `tools/depth_range_sweep.py` (D-266, D-268, D-273, D-280: depth against range on the three-row face through both engines;
  `--physics`, `--table`; the GPU job mode `depthrange`; `docs/tasks/DEPTH_RANGE.md`), `tools/short_range_study.py`
  (D-265, D-271: the short-range mode's model and cross-ping carryover figures; `docs/design/short_range_mode.md`),
  `tools/reflection_phase_study.py` (D-270, D-272: 3-D Pekeris normal-mode verification of `propagation.reflection_phase`).
- `libs/live/include/sonar/live/doppler_batched.hpp`, `libs/live/src/doppler_batched.cpp`,
  `libs/live/src/doppler_cuda.cu` (D-242, D-287): the sweep bank (`BankBpRowKernel`, across-ping host/device filter LRU, stacked-row batching, resident detector handoff) and the tone bank batched over an executor
  (`doppler.batched`), on CPU threads or the device; the shared kernels are launched through their own
  files' launchers (section 11).

## 6. State of verification (to D-289)

- **GPU, as of 2026-12-04:** the latest full GPU suite on record is batches 5 and 6's (D-338 to D-344): **4838 passed, 109 skipped, 7 xfailed, counted over two trees and not in one pass** (four tests failed first in shard 1 on `54bdaf4` and were fixed in `79a8798`; jobs and counts in `docs/STATUS.md`, "Full GPU suite history"). Before it, batch 4 (D-333 to D-337): 4613 passed, 61 skipped, 5 xfailed, and batch 3 (D-330 to D-332): **4527 passed, 57 skipped, 5 xfailed**, each counted over two trees after first-pass failures. Before them: 4325 passed, 48 skipped, 5 xfailed (D-326 to D-329, not on one tree) and **4307 passed, 48 skipped, 5 xfailed, nothing failed, on one tree** (`a65dd11`, D-321 to D-325). **As of 2026-12-03: 4199 passed, 48 skipped, 6 xfailed** on `1892cc2` (2026-12-03; the audit corrections D-314 to D-320; three `l4x1` CUDA shards `6b1149dbee94d665b6fe58fd` `1304/17/3`, `6b1149dbcffacbec9ab42243` `1586/7/2`, `6b1149dcee94d665b6fe5901` `1309/24/1`; `GPUSONAR_ORACLES=1 GPUSONAR_CERES=1 GPUSONAR_HOLOSCAN_CPP=1 GPUSONAR_HSB=1 GPUSONAR_REQUIRE_ORACLES=1 GPUSONAR_SLOW_ORACLES=1`; the C++ suites ran in shard 1 and the job ended without error, but the log does not print the GoogleTest case count). The tree before the corrections, `f3fa3bd`, ran the same way with nothing failed: **4045 passed, 47 skipped, 4 xfailed** (`6b112511219d723235d62ae3` `1272` passed, `6b112511219d723235d62ae5` `1552`, `6b1125122568543f63def945` `1221`; D-314). Commits after `1892cc2` ran no full suite until the `f3fa3bd` run (4045 passed) and the `1892cc2` run (4199 passed, 48 skipped, 6 xfailed, nothing failed; `docs/STATUS.md`) unless a later line says so. The history before these two runs: **Last full GPU suite with nothing failed, on one tree: 3842 passed, 47 skipped, 4 xfailed** at D-297 (`b60f4b5`; three CUDA shards, `l4x1` `6b0fe346ae6e90e29ff9fa1c` `1379/15/2`, `a10g-large` `6b0fe347ae6e90e29ff9fa20` `1253/9/1`, `a10g-large` `6b0fe347219d723235d371a0` `1210/23/1`; `GPUSONAR_ORACLES=1 GPUSONAR_CERES=1 GPUSONAR_HOLOSCAN_CPP=1 GPUSONAR_HSB=1 GPUSONAR_REQUIRE_ORACLES=1`; `DECISIONS.md` D-297). **No full suite with nothing failed between D-297 and `f3fa3bd`.** The Wave 1–4 tree `a799976` (D-299 to D-308) ran three `a10g-large` shards (`6b10e41c219d723235d5ac99`, `6b10e41d219d723235d5ac9e`, `6b10e41d2568543f63de84be`) and **failed**: two shipped-catalogue count tests (fixed in `c95d1aa`) and Sensor Bridge loopback jitter in `test_hsb.py` (`sonar-4zx`); of its totals only one shard's is recorded (`1497` passed, `7` skipped). A partial `l4x1` job on `1a83dae` (`6b1101c92568543f63dec411`) re-ran `ctest` (`243` GoogleTest cases) and eight test files (`test_hsb.py`, `test_sim.py`, `test_scene_trace.py`, `test_shards.py` and the four Wave 4 files): `196` passed, `5` skipped, none failed. The figure "4016 passed, 52 skipped, 5 xfailed, none failed" given for D-299 to D-312 before 2026-12-03 is those two runs, on two trees, added together; it is not one suite and the first of them failed. The commits after `1a83dae` (`2cf116a` to `f3fa3bd`: 7 commits and one merge, 31 files, +15,581 lines; Wave 5 and D-313) had no full suite until the `f3fa3bd` run above. The last suite the orchestrating session vouches for from its own runs: **3567 passed, 126 skipped, 9 xfailed, none failed** (D-267; tree `904c744`, merged as `cd620b4`; state documents `d120c44`).
- **GPU, D-289 (three CUDA shards on `l4x1` and `a10g-large`, HF jobs `6b0ea1de54072e8b7174743a`, `6b0e90796c5d61fff192f358`, `6b0e907a6c5d61fff192f35a`, commit `b965256` of D-284 to D-289): 3771 passed, 47 skipped, 4 xfailed, none failed** (`1189 + 1408 + 1174` passed, `15 + 7 + 25` skipped, `2 + 1 + 1` xfailed; GoogleTest **`232` C++ cases** in `ctest -E pytest` with `231` passed + `1` CPU-only skip on CUDA in `32.17 s` and `0` failed; `184` Python test files; `102` scenario files). **Earlier trial reported honestly:** running Shard 1 first on `a10g-large` while `l4x1` was queued (`6b0e93896c5d61fff192f603`, `1185 passed, 3 failed`) passed all `231/231` C++ tests, `12/12` Holoscan C++ tests, and every new test, hitting only the known `a10g-large` cgroup-throttled (`nr_throttled: 1434`) `flank_32` loopback `5.0 ms` jitter bound (`sonar-4zx`: `0` lost frames, `0.30 ms` median, `6.64–9.16 ms` single-frame jitter), and passed `1189/1189` (`JOB_EXIT 0`) on `l4x1` (`6b0ea1de54072e8b7174743a`).
- **Suites between D-273 and D-289:** D-283 (`5e8c65a` / `825b451`, jobs `6b0e203d54072e8b7173e7fd`, `6b0e075d6c5d61fff192646b`, `6b0e04e26c5d61fff1926007`): **3695 passed, 45 skipped, 4 xfailed, none failed** (`229` C++ `ctest` cases; Shard 2 & 3 runtime dropped `68m -> 37m 47s` and `71m -> 48m 41s` with analytic `WaveformType::Hfm = 4`); D-282 (`8e906c2` (hash not in this repository; D-282: the code of `7fede84`, which differs from it in 4 documentation/example files), jobs `6b0d6c5354072e8b717297f6`, `6b0d62de6c5d61fff1913c6e`, `6b0d62df54072e8b71728391`): **3692 passed, 45 skipped, 4 xfailed, none failed** (`228` C++ `ctest` cases); D-278 (`c7a4783` (hash not in this repository; D-278 records the merge as `e8d8383`), jobs `6b0cf3c754072e8b7171b724`, `6b0cf3c76c5d61fff1907fa3`, `6b0cf3c854072e8b7171b728`): **3684 passed, 45 skipped, 4 xfailed, none failed** (`225/225` C++ `ctest`).
- **The suite at D-273 (three CUDA shards on `l4x1` / `l40sx1` / `a10g-large`, HF jobs `6b0c8ee16c5d61fff18fec55`, `6b0c943254072e8b717120f0`, `6b0c793d54072e8b7170e2bd`, `1c9399c0` of D-268 to D-273): 3680 passed, 40 skipped, 4 xfailed, none failed** (`224/224` C++ GoogleTests; `86` `test_tools_help.py` checks unskipped via gitless `_tree_state()`; all 5 `test_depth_range_sweep.py` xfails removed in D-268). **Earlier 3-shard L4 runs on `169a7e5f` and `bd3fa6f0` failed 8 and 4 cases respectively**, all fixed in `bd3fa6f0`..`1c9399c0` without weakening a tolerance.
- **Earlier suites:** D-267 (`904c744`, merged `cd620b4`): **3567 passed, 126 skipped, 9 xfailed, none failed**; D-263 (`dfe9733`, merged `e16e214`): **3507 passed, 124 skipped, 4 xfailed**; D-261 (`3fb6bf4`, merged `08ddfab`): **3494 passed, 124 skipped, 4 xfailed**; D-254 (`81364e0`, merged `e06fac8`): **3392 passed, 122 skipped, 4 xfailed**; D-250 (`67d962b`, merged `bda7c7d`): **3321 passed, 121 skipped, 5 xfailed**; D-245 (`a37e0be`, merged `f40d4c3`): **3002 passed, 117 skipped, 4 xfailed** (after fixing 4 device-instantiation bit-identity failures on `d54deb9`); D-240 (`da015ba`, merged `8581533`): **2933 passed, 113 skipped, 4 xfailed** (and 2941 in D-239's 3 shards); D-234: 2886; D-229: 2823; D-225: 2763; D-202: 2301; D-201: 2278 (`docs/handoff/TESTS.md`, "Current counts").
- **CPU: the last whole-suite run on record is the tree of D-157** (`605a4e1`, 2026-11-22: 157 of
  157 ctest entries; `docs/STATUS.md`, the paragraphs before "Open questions for the project
  owner"). Since then each package ran its affected test files locally and the whole suite on the
  GPU job. A whole CPU run at HEAD is not on record.
- **Committed gallery and generated outputs (nothing committed is stale at D-289):**
  - The gallery (`docs/figures/`, `gallery.json`, 57 files) is from the L4 job `6b0d19b56c5d61fff190b8fd` (`627.6 s`, committed in `7e96c83`, D-279), with `FLANK_MULTIPATH = True` and `RANGE_DOPPLER = "full"` on by default (`sonar-ittr`), the 2 s HFM baseline, and D-272's `exp(+i omega t)` reflection phase. **Worse against D-273's gallery (`bd3fa6f0`):** `flank_12km` ship `0.31 -> 2.32 m` from its outline (`centroid` `2.61 -> 3.48 m`, `mover`), FLS still mooring buoys up to `+0.16 m`, `fls_170k_traffic` `boat_closing` centroid `4.51 -> 5.85 m` (`0.00 m` from outline); **better:** `flank_patrol` wreck **`14.13 -> 5.57 m`**, submarine **`0.94 -> 0.27 m`** (`5 -> 3` tracks), `flank_env_gravel_30m` **`15.02 -> 8.42 m`** (`1` track), `flank_env_winter_sand_200m` **`4.44 -> 3.64 m`**, `flank_far_mover` **`1.16 -> 0.49 m`**, FLS moving boats' centroids `0.59 -> 0.45 m`, `1.26 -> 0.84 m`, `0.84 -> 0.57 m`.
  - Refreshed in D-275..D-284 (the tracker still shows `sonar-n8ho`, `sonar-tmvu`, `sonar-bbqr` and `sonar-8fzu` open on 2026-12-04: what each still asks is in its issue): `docs/tasks/depth_range_sweep.json` (L4 job `6b0d455854072e8b717244ad`, D-280: `0/60` deep-water dishonest `multipath_depth` cases), `docs/tasks/doppler_deep12_eval.json` (`ss3_baseline` merged, D-275), `docs/handoff/hardware_builds.json` (`at_range` outside `blind_range_m`, D-275), `docs/figures/sst_validation.{md,json}` + `sst_pursuit.png` (D-275), `docs/handoff/examples/live_flank_12km_*` and `docs/design/flank_depth_planner.json` (D-283 `5e8c65a`), and `docs/DESIGN.md`, `docs/REFERENCE_DESIGN.md`, `docs/handoff/img/backends_head.png` (D-284 `6e1c97d`). Only `fjord_depth_plan.md` / `fjord_rehearsal.md` (historical study notes) and `channel_validation_*` (awaiting licensed UACR / Smart Ocean data, `sonar-56ux`) predate D-272.
- **The build-spec generator's self-tests (`tools/build_from_spec.py --self-test`):** **all 6 standard Flank builds (`42/42` trials including `stream`) pass out of the box across both C++ and Python engines directly against true range** (`predicted_range_bias_m: None`, L4 job `6b0e04e354072e8b7173bdea`, D-283, building on D-268, D-275, and D-280; `flank_face_{1,2,3}x32` `free` range errors `-0.0156`, `-0.0166`, `+0.0057 m`).
- Nothing has run on real hardware or on the owner's own data; public open data sets were processed in D-313 (`docs/calibration/*.json`). Nothing has run on DGX Spark or Jetson.

## 7. What was done in D-158 to D-201, and what each broke or left open

Numbers are in the `DECISIONS.md` entries. Issues named here are open in `bd` unless said.

**Live chain correctness**

| Decisions | What | Worse, or left open |
| --- | --- | --- |
| D-158 | The detector's first scale is checked to be the single sample; pings whose navigation sent no velocity are counted (`pings_without_velocity`) | A counter, not a refusal: such pings are processed with velocity 0 |
| D-159 | Bearing sigma kept; opt-in per-axis outlier test; the fit limit grows with range (on in the live chain) | The 12 km cross-range error is not reduced (mean -23.3 m, seeds 51-60); false movers under the grown limit unmeasured (`sonar-kal`); the outlier test has little power on six points (`sonar-69f`) |
| D-160 | **The leading edge is the default range** (`cfar.range_estimate: first`) | A detection no elevation places reads 1 to 3.6 m short for a strong point echo; the ship's depth at 12 km with three rows is 8-35 m (true 4 m); blanking and burst filter untested with it (`sonar-9hy`) |
| D-165 | No fitted velocity from echo delays alone | A source without timestamps gives speed 0, never a mover; its tracker has no clock unless `tracker.ping_interval_s` is set (D-175; `sonar-y7k`) |
| D-166, D-177 | Every options dict in both engines refuses a key it does not read, naming the nearest | An out-of-repo config with a stale key now stops; the stages' own key=value readers (`tonal_`, `multipath_depth_`, `coverage_`) are not covered |
| D-167 | Navigation unit to array: `nav.lever_arm_m`, `nav.mount_rpy_deg` | Zero until surveyed; the array's velocity is not corrected (`sonar-0ca`); generated deploy files do not carry the keys (`sonar-vjq`) |
| D-172, D-175 | Echo groups within one gate of their object; bounces never a group's object; an earlier detection is taken at the track's time; `pings_without_time` | Grouping gate sensitive to one point (`sonar-36z`); bounce grouping not measured on captures with multipath on (`sonar-ome`); two-ship scene's ship B is a later arrival on 2 seeds (`sonar-i28`) |
| D-181 | Opt-in LFM range-Doppler correction `range_doppler: off / ownship / full` | Off by default; `far_mover` and the closing FLS boat get worse with it; in the live chain held by tests only, not measured on the scenes |

**Sensor Bridge path**

| Decisions | What | Worse, or left open |
| --- | --- | --- |
| D-161, D-177 | Flank stream receive: blocks placed by sample counter, pings lost whole counted, repeats told from restarts | Still miscounts an index skip that also lost samples, and a real loss with jitter beyond half an interval; `reorder_blocks` and `max_held_bytes` are not exposed as options and the passive assembler does not reorder (`sonar-thu`) |
| D-162 | `receive --chain-omp-threads`: the chain's OpenMP below the core count | About +10 % chain time on L4; assumes the single-thread scheduler (`sonar-vmm`) |
| D-163 | `receive` always stops (`hsb.ReceiveStop`); exit status 3 when stopped short | An idle stop after the board has gone ends with `shutdown_error` and `os._exit`; the idle path only ran in runs set up for it (`sonar-3wd`) |
| D-173 | Loopback tests for `serve --scenario` and `engine: cpp`; thread count from the CPU quota | Pace table measured on a10g-small, not repeated on L4 (`sonar-e2u`); `serve` has no `--backend` (`sonar-l6j`) |
| D-180 | `sonar_live_hsb receive` builds navigation with `NavListener.from_config` | none recorded |

**Motion estimation**

| Decisions | What | Worse, or left open |
| --- | --- | --- |
| D-164 | Ping 0's height is an unknown tied to its DVL sample | Some seeds a little worse, all inside the bounds; the bounds are ours, the paper states none |
| D-171 | Range windows with no seabed dropped by energy (`min_window_energy_db: -20`); the two SAS gallery scenes' seabed widened | The scenes are new draws, not paired with before; `wreck_sas` sway 0.045 -> 0.053 wavelengths; the `minefield_sas` benchmark row in RESULTS is of the old scene (`sonar-egj`); delays read 0.2-0.9 % below the model in every window (`sonar-oii`) |

**Gallery and evaluation**

| Decisions | What | Worse, or left open |
| --- | --- | --- |
| D-168 | False alarms counted at the default budget: 0.82 of it pooled; constants kept | Two-row cell mean runs 1.26 times its share (`sonar-031`); three-row static count unfinished (`sonar-4xn`); the 9 dB floor drops most stacked-row noise detections (`sonar-xl7`) |
| D-169, D-170 | The closing boat's 4.6 m is its propeller; what remains of the FLS class symptoms | `fls_120k_rough_surface` glint movers (78 over ten seeds) kept as a known limit; the winter-sand stray detection (`sonar-2o5`); FLS slant-range bias (`sonar-m1r`) |
| D-172 | Gallery places Flank echoes from the array at reception | `winter_sand_200m` reads ahead of the ship's centre |
| D-174, D-179 | Gallery regenerated twice | `wreck_sas` and `minefield_sas` numbers are new draws; `gravel_30m` 10.0 m short of the hull; `flank_12km` 9.8 m from the ship's centre |
| D-176 | Opt-in sub-grid Flank bearing (`FLANK_BEARING = "parabola"`) | Worse on three measures, so off; gallery tracker bearing sigma 1 degree against 0.05-0.3 of scatter (`sonar-bu3`) |
| D-178 | The gallery's range in the multipath scenes is the leading edge; `flank_patrol` is classified | `gravel_30m` 34.3 m beyond -> 10.1 m short, mover -> uncertain on seed 52 (explained in D-181, not cured; the scene's lower peak since D-137 is `sonar-9b8`); `flank_12km` seed 60 3.0 -> 65.4 m (`sonar-tlc`); `small_vehicle` never detected (explained by D-198: below the scene's reverberation, kept as a hard target) |

**Since D-182** (the handoff set is D-182)

| Decisions | What | Worse, or left open |
| --- | --- | --- |
| D-183 | `source.sound_speed`: the receive window's layout speed in every receiver; `sonar_live` reports an error on its UDP path | The key both lays out the window and is the record's speed until navigation replaces it (`sonar-qei`); `receive` against `serve --scenario` multi-board at a non-nominal speed not verified (`sonar-ui5`) |
| D-184, D-185, D-200, D-285 | One stream per board, merged in every receiver (Python source, `sonar_live` with and without `--listen`, the Holoscan source operator, `sonar_live_hsb.py receive`); a board clock's rate configured or estimated on both whole-array and per-board streams (`sonar-pnyv` closed in D-285) | A wire-format use of two reserved header fields (the owner accepted it); capture starts must agree with true time to about 0.8 ms; ranges not corrected for a clock's rate (`sonar-9a2`); through Sensor Bridge all boards share one data channel and must have equal channel counts (and `LinuxReceiverOp` caps `pages <= 4096` at 8/12 boards); never run against a real board or network |
| D-186 to D-189 | Sensor Bridge at Flank rates: the loss is at the start of a run; the queue holds 4 s of stream; damaged frames named; a host check (`tools/hsb_host_check.py`) and runbook | A board must stream 0.25 s before the first transmit that matters, nothing enforces it (`sonar-a75`); the host with Sensor Bridge's own socket setup and the RoCE receiver are unmeasured (`sonar-02c`); the containers refuse every such setting |
| D-190 to D-192, D-195 | The frame path decodes only what a window takes; boards resampled by board in both engines; weights from three trig calls; the decimate-first correction by board. C++ 0.048 / 0.054 / 0.065 s a ping at 32 / 64 / 96 channels on an L4 (from 1.05 to 1.83 s at 64 and 96) | Outputs the same to the bit on every case measured; a sample could round one float32 step the other way on other data (D-192). The first 32-channel loopback of a job shows 6 to 11 ms worst delay (`sonar-6rs`) |
| D-193 | The boundary models against Gallaudet 2001 at 68 kHz | The surface model lies 3.4 and 13.0 dB above the data at 3 m/s ("a lower bound" withdrawn against data; `sonar-64sm`) |
| D-194 | Stale simulator statements corrected (the TR 0702 matrix, RESULTS, SCENARIOS, SIMULATION, REFERENCES) | none |
| D-196 | The K shape of reverberation from a density per cell (opt-in) | No density is known for any seabed; texture correlation between cells and pings not modelled (`sonar-6fc`) |
| D-197, D-199 | The eigenray tier against Bellhop3D's N × 2-D mode explained | The fjord beds kept; whether the 2-row scenario keeps its 12-arrival limit is the owner's (`sonar-2e9e`) |
| D-198 | `flank_patrol`'s small vehicle is below the scene's reverberation; left as a hard target | The link budget and coverage model had no reverberation term; since D-221 the term exists, and since D-227 the shipped planning sites and face deployment files state their scattering (illustrative values) |
| D-201 | Image sources off a tilted bed and walls as any plane (opt-in); four multipath scenes | The FLS chain tracks multipath ghosts as objects (`sonar-izys`); SAS sharpness falls to a third with bed multipath, and every other SAS scene is free field (`sonar-ya2c`); wall coefficients are placeholders; no diagrams of walls (`sonar-ttr1`) |
| (2026-11-26) | The opt-in `eigenray3d` tier (Bellhop3D), the cross-slope warning, one top-level `bathymetry`, `flank_seamount_3d` (`docs/tasks/PROPAGATION_3D.md` P1 to P6) | No reverberation over relief at that tier; its acceptance test takes 8 minutes and runs only with `GPUSONAR_SLOW_ORACLES=1` (the entry is D-202) |
| D-204 to D-225 (2026-11-26) | Five 3-D scenes; the general image construction in C++; the conformance alignments applied (grain-size relations, the fit's small-slope and prior, elastic rock in the simulator, Bellhop and the live chain, `dahl_1997` and the geometric-mean bistatic rule, the large-scale slope law); `penetration: fluid` (the two buried scenes) and `rough`; the engine never silent and recorded; the link budget's reverberation term; four papers and five site rows | Surface reverberation about 1 dB lower in multipath scenes; SPACE'08 steep tails 1.89 measured over model, the Kirchhoff tail rejected as the cause; rock shear unconfirmed; `rough` costly on large scenes; design budgets noise-only (no site states scattering); three fit tests and two other tests weakened (D-216, D-223, D-225); gallery and `sst_validation` stale |
| D-226 to D-229 (2026-11-26) | Williams-Jackson (1998) and Jackson-Briggs (1992) as opt-ins; the sites' boundary scattering in the depth plan and the coverage pictures; the Doppler workstream scoped (`docs/tasks/DOPPLER.md`); the owner's answers 36 to 42 | The +5 dB class over the 100 m shelf reaches 2.56 km in the plan (8.02 to 9.58 before); every site value illustrative; `flank_patrol` worst margin error 3.4 dB; simulated surface reverberation has no Doppler spread at long range |
| D-279 to D-289 (2026-11-30 and 12-01) | Gallery defaults (`FLANK_MULTIPATH = True`, `RANGE_DOPPLER = "full"`, D-279); `cfar.range_edge_correction: pulse` default on modulated pings & `multipath_depth` exact replica + vertical slowness + F4 guard (`0/60` deep-water dishonest cases, D-280); `buildspec.py` `pre_mission` `anchor_local: true` default & `short_range` key (D-281); Schema `1.1.0` analytic `WaveformType::Hfm = 4` (5x–17x faster CPU HFM) & `LiveChain` `range_doppler: full` default with `off` opt-out (`42/42` Flank self-tests against true range, D-283); `software_diagrams.py` 10th CUDA unit & `DESIGN.md` `reach_limited_by` + `REFERENCE_DESIGN.md` fields (`sonar-bbqr`, `sonar-8fzu` closed, D-284); whole-array `clock_ppm`/`clock` & `--listen` parity across Holoscan and `sonar_live_hsb.py receive` (`sonar-pnyv` closed, D-285); Python `< 3`-cell window refusal & `fls_300k`/`fls_750k` deployment files (`sonar-r8nr` closed, D-286); GPU Doppler bank `BankBpRowKernel` + host/device filter cache + stacked-row batching + resident detector handoff (`flank_patrol` `0.393/0.418 -> 0.213/0.250 s`, `flank_far_mover` `0.349/0.374 -> 0.152/0.188 s` on L4, `sonar-j1f9` closed, D-287); opt-in aspect-free sparse hull detector `cfar.hull_span_m` (`+3.43/+3.41 dB` on 100 m hulls, `flank_12km_deep` `oblique` `+6.85 -> +9.48 dB`, `closing` `multipath -> mover`, `[9..9] -> [5..5]` detections/ping, D-288) | **Schema `1.0.0` binaries reject `1.1.0` `WaveformType::Hfm = 4` files; `range_doppler: full` multiplies tracker velocity scatter by `6 s` on 2 s HFM; opt-in `cfar.hull_span_m` stays off by default (`+0.09 dB` point-target budget-split cost and wider radial gate when enabled, owner's call on default); Sensor Bridge `LinuxReceiverOp` caps `pages <= 4096` at 8/12 per-board streams; FLS tracker tuning still awaits owner approval (`sonar-w3fq`)** |
| D-268 to D-273 (2026-11-29, `claude/post-d267-audit-fixes`, `1c9399c0`) | Stacked-row shallow-water depth honesty (`sonar-4e2h`) and multipath-timing floor/pairing/steering (`sonar-1l0m`) fixed across both engines (D-268, D-273); `short_range` observable-window classification (`M-2`, `sonar-qsna`), 42 m overlap gating (`M-3`), `Coverage` refresh, `WavSource` sampled sidecars, A2 emulator guards and opt-in cross-ping echo & reverberation (`short_range.cross_ping` / `pings.cross_ping`, `r_prev = R + 3.19 km`) (D-269, D-271); 2-row `sonar-hygi` parity, multi-row `tone_lobe_notch`, `classify` `rate_mover` order (`M-9`), `look: boresight` 3-D projection (`M-14.1`), `SonarEquation` coherent grazing angles (`M-18`) and C++/CUDA/pybind safety hardening (D-270, D-273); sub-critical reflection & Bellhop arrival phase fixed to `exp(+i omega t)` by default (`propagation.reflection_phase: exp_plus_iwt \| legacy_d36`, `0.59 dB` vs `4.44 dB` median vs exact 3-D Pekeris modes, D-272); gitless `_tree_state()` unskipping 86 `--help` checks; full 3-shard CUDA verification (`3680 passed, 40 skipped, 4 xfailed, none failed`) and L4 regeneration of `docs/figures/*` (`625 s`), `depth_range_sweep.json` (90 2 s HFM cases), `doppler_*.json` + `flank_12km.json`, `flank_trade_study.*`, and `DESIGN.md` + `docs/design/*` (D-273) | **As deployed, depth still cannot tell a submerged target from a ship at 12 km (2400 m gradient sigma; 1.5 m aperture); on the regenerated gallery `flank_env_gravel_30m` moves `8.37 -> 15.02 m` from its ship outline (tracks `3 -> 1`, speed `4.41 -> 4.71 m/s`) and `flank_patrol` wreck `3.41 -> 14.13 m` (`flank_env_winter_sand_200m` improves `9.29 -> 4.44 m`, `+13.4 dB`, and `flank_12km` ship `1.14 -> 0.31 m`, `mover`)**; on the L4 2 s HFM depth-range sweep, `shelf100_own30` deployed is `2/24` dishonest at 8 km (`0/24` wrong surface/submerged calls vs D-266's `22/28` dishonest and `7` wrong calls) and `multipath_depth` with known water has `2/30` carrier-fringe pulls on `deep_own225`; earlier `169a7e5f` and `bd3fa6f0` 3-shard L4 runs failed 8 and 4 cases respectively, all fixed in `bd3fa6f0`..`1c9399c0` without weakening a tolerance; `claude/gpu-sonar-suite-u289p5` left untouched at `d120c44d` (`.beads/issues.jsonl` untouched until merge) |
| D-264 to D-267 (2026-11-28) | Depth against range on the three-row face measured (D-266, `tools/depth_range_sweep.py`, `docs/tasks/DEPTH_RANGE.md`, GPU job mode `depthrange`); an opt-in pulse reference for the leading-edge range (D-264, `cfar.range_edge_correction: pulse`, both engines); a short-range mode, opt-in (D-265, the sonar's `short_range` block; `flank_short_range_mode`, `flank_elevation_short_range`); the merge (D-267: 3567 passed, 126 skipped, 9 xfailed) | **The deployed stacked-row depth is dishonest in 100 m of water at 1 to 2 km (22 of 28 depths; a ship 4 m deep at 1.7 km reads 95.7 +- 27.4 m, called submerged on 4 of 4 pings); fixed in D-268 / D-273 (`sonar-4e2h`); as deployed (the gradient prior) depth tells nothing from the surface beyond about 2 km and cannot tell a submerged target from a ship at 12 km**; the opt-in timing stage's own dishonest cases (`sonar-1l0m`, fixed in D-268 / D-273); with the range correction on two tracks end 0.006 and 0.019 m further from the truth, a weak highlight within 3 dB of a stronger skirt read as that skirt, judgement constants, no clutter test (`sonar-82nx`, the default the owner's); the short-range mode costs the long mode 18 % of its update rate (`sonar-qsna`, follow-ups fixed in D-269 / D-271); the engines disagreed on `flank_face_2row_shallow` without `elevation` (`sonar-hygi`, fixed in D-270) |
| D-262, D-263 (2026-11-28) | The 12 km baseline transmits a hyperbolic sweep of 2 s at 197 dB, plain filter (D-262, `sonar-7h6q` closed; a default moved; `docs/tasks/DOPPLER.md` HB.1 to HB.4); `projector.waveform.type: hfm` in a build spec; `range_doppler: ownship \| full` refused on a sampled pulse in both engines; the Python multipath-depth window timed as the C++ engine's; the gallery regenerated (job 6b0a8a776c5d61fff18bd237, `4720050`); the merge (D-263) | **Nothing seen inside 1.5 km; the elevation scenes keep the 1 s sweep, no depth at 12 km measured; two face self-checks fail (depth at 1.7 km, `sonar-9035`, explained by D-266 as F1; the 3 m range check by 0.06 m, `sonar-8h09`, corrected by D-264: -3.06 / -3.31 m, set by the echo's SNR, not the pulse length) and one's criterion changed; a mover's range 6 m per m/s off, no range rate; the winter-sand ship's track 2.8 -> 9.3 m; deep silt confirmed tracks 3 -> 2; the projector's longest pulse at that drive on no sheet; the simulator 5 to 17 times slower on a CPU**; the baseline holds sea state 3 at the deep site thinly (+1.28 / +0.73 dB on the hulls, one seed), not sea state 4; `doppler_deep12_eval.json` lacks the baseline's own cases (`sonar-n8ho`); not merged then: `depthrange`, `rangeedge`, `shortmode` (merged since, D-267) |
| D-255 to D-261 (2026-11-27 and 28) | The owner's decisions: the baseline at sea state 3, an alternate at sea state 5, an FLS deployment block (D-255); after the deep site's measurement, the baseline's waveform a 2 s hyperbolic sweep at 197 dB and sea state 5 as needing a larger transmitter not yet identified (D-256; done in D-262, merged D-263). FLS deployment files and `look: boresight`, opt-in (D-257); tracks use the measured range rate, `tracker.range_rate`, opt-in (D-258); the gallery's differences explained, gallery `--evidence` and `--reverb` (D-259); the deep site at 12 km measured, the scenes `flank_12km_deep` and `flank_12km_deep_sea_state_5`, the placeholder alternate build `flank_face_3x32_ss5`, `tools/deep12_eval.py`, the stale outputs of D-251 regenerated with `tools/regen_stale.py`, the `deep12` and `regen` sub-runs (D-260); the merge (D-261) | **The shipped baseline (1 s, 197 dB, linear, plain filter) at the deep site at sea state 3 holds neither the closing nor the oblique `large_submerged` hull nor the ship (0 of 6 pings each); the alternate fails at sea state 5 for both hulls**; the planner's margins hold for an unresolved, non-moving target only; the decided fix holds the hulls at sea state 3 by +1.28 / +0.73 dB on one seed, the oblique hull not tracked, not at sea state 4; regenerating D-251's outputs: the closing hull untracked at the last alternating ping, `flank_12km_doppler` 4 false detections on 4 target-free pings; `fls_170k_traffic`'s wake false mover a rate of 5 of 8 seeds, a rule would move a default (`sonar-ya9s`); the range rate: the oblique target's class flickers on alternating pings, the navigation accuracy assumed; FLS: no 300k or 750k files, the engines disagree on the pool scenes with the defaults, one test narrowed (`sonar-w3fq`); the first suite on the batch failed 3 tests (fixed, D-260) |
| D-251 to D-254 (2026-11-27) | The reverberation's Doppler per frequency as the default (`doppler: per_frequency \| centre` on reverberation items; both engines and the CUDA sum; D-251); the tone path at 12 km counted again with it (D-252); the live chain in the viewer (`tools/scenario_view.py --chain`) with opt-in read-only taps in both engines (tracker, classifier, detector), the audio default by record (time stretch under 0.5 s), the gallery regenerated (D-253); the merge (D-254) | **On the regenerated gallery `fls_170k_traffic` has one mover not on a moving object** (`sonar-4pon`) and `flank_env_gravel_30m` one confirmed track fewer (3 -> 2); outputs made before D-251 with a moving platform and boundary reverberation are stale (`sonar-rar0`); two tests changed with the default (a bound 13 -> 15, one test sums six seeds; no tolerance loosened); the generator 1.0 to 1.14 times slower in C++, 1.1 to 1.4 in NumPy; the tone path: 0 false detections with the notch, 17 without, on 4 target-free pings only, still off by default; **the chain's default `look: starboard` mirrors an FLS's echoes astern** (the viewer sets `look: port`; an FLS deployment block is the owner's, `sonar-tpex`); the pool scenes have no chain view; `flank_env_summer_mud_60m` no detection; nobody has listened |
| D-246 to D-250 (2026-11-27) | The tone path's grating-lobe and endfire notch, opt-in with the tone path (`doppler.tone_lobe_notch`, `tone_lobe_floor_db`), its coverage of both paths and `docs/design/doppler_tradeoffs.md`, the attribution of false detections (D-246); transmit options by sea state and the plain filter on a mover, linear against hyperbolic sweep (`flank_trade_study.py --transmit`, sections 0 and 0a; `source: hfm` through both engines, `tools/hfm_doppler_eval.py`, the `hfm12` sub-run; D-247); the visualization: 2-D pages, a 3-D viewer and sound for every scenario (`tools/scenario_view.py`, `python/gpusonar/viz/`, three.js vendored; D-248); the simulator's reverberation Doppler found (D-249); the merge (D-250) | **The simulator's boundary reverberation applied Doppler as one shift at the record's centre frequency** (D-249; fixed by D-251; the owner: "FIx it", `sonar-l8yp`); **D-243's 22 false tone detections were mostly that artefact** (D-246: 25 with the notch, at its edge; recounted by D-252); far-sidelobe false detections remain (`sonar-wntj`); **the hyperbolic sweep's gain on the real 12 km scene is small** (1 to 2.4 dB for four times the energy) and the noise-limited case is not run (`sonar-rctz`); **the shipped transmitter holds 12 km at the deep site only to sea state 3** (the model's, for a point target; measured by D-260, not even there for the resolved hull); the visualization: four scenes without rays or sound, six without sound, nobody has listened, FLS and SAS sound a click (time stretch agreed; the default since D-253) |
| D-241 to D-245 (2026-11-27) | `GPUSONAR_JOB=doppler` (`tools/doppler_gpu_runs.sh`; sub-runs `tone`, `falsealarm`, `timing`, opt-in `ls12`) and its first runs (D-241); `doppler.batched` and `doppler.batch`: the sweep bank and the tone bank batched on the device (`libs/live/src/doppler_cuda.cu`, `doppler_batched.cpp`, `include/sonar/live/doppler_batched.hpp`; D-242); two opt-in 12 km large-submerged scenes and the ls12 sub-run (D-243); the owner's decisions on the baseline, the tone path and the transmitter (D-244); the merge (D-245) | **With the tone path on, 22 false detections on 4 target-free pings at 12 km at the default budget**, all the tone's, against 0 off (put on the grating lobes beyond ±32.4 degrees by D-243; mostly a simulator artefact by D-246); the tone path stays off by default (D-244; the notch is branch `notch`, `sonar-bc5r`; the far-sidelobe choice `sonar-wntj`); **the default chain is blind on `flank_patrol_doppler_tone`** (0 of 6 pings for all three targets, 26 false detections on 4 target-free pings; D-241); **D-242's first device code broke the default chain on cuda** (four bit-identity tests failed; a kernel instantiated in two `.cu` files; fixed, guarded by a test); the bank still costs 3.4 to 6.0 times the chain a ping on the device (`sonar-j1f9`); tracks ignore the measured rate (`sonar-evd4`); one device test loosened to 1e-5 m/s; the bank's false-alarm rows stopped at their one-hour limit |
| D-235 to D-240 (2026-11-26 and 27) | The owner's answers on the 12 km requirement and the sea-state labels (D-235); the rows' gain against reverberation (`reverberation_rows_gain`), `reach_limited_by` and the `penetration: rough` cost cap `roughness.max_pairs`, opt-in (D-236); Doppler D3, both engines, opt-in: `doppler.combine: cfar` and `doppler.tone: bank`, the scene `flank_patrol_doppler_tone` (D-237); FLK-3 for `large_submerged` first and `ship` second, per site (D-238); the GPU suite in shards, `GPUSONAR_SHARD=I/N` (D-239); the merge (D-240) | **The tone above the band is not measured end to end** (its simulation did not finish in 4 h 40 min on a CPU; `sonar-iu67`); the tone path's leakage rule was designed on the records that showed 43 to 50 false detections a ping (not an independent test); the default chain finds the ship on `flank_12km_doppler` on 0 of 6 pings (a pulse train compressed whole); **FLK-3 reads "partly met"** (not at the sea-state-5 and summer-mud sites); `cfar` costs the still wreck 0.48 dB; the Python chain's nonsense on a short CW record; three shards cost more GPU time than one job; not merged: `gpujob`, `scene12`, `viz`, the CUDA port (`sonar-ca0o`) |
| D-230 to D-234 (2026-11-26) | The library sediment fit takes a row (D-230); pulse trains and four Doppler scenes (D-231); the sweep's Doppler bank in both engines, opt-in (D-232); the Flank 12 km trade study (D-233); the merge (D-234) | **The bank lowers every target's margin 3.4 to 5.3 dB and stays off** (`sonar-094p`, `sonar-ef64`, `sonar-itzy`); a tone in the sweep's band is masked by the sweep's reverberation (10.9 against 39.8 dB; `sonar-3in1` for the ±3 dB scatter); **the +5 dB class is not reached at 12 km at any illustrative site**, FLK-3 names no class (`sonar-bh5c`, `sonar-b1p0`); not merged: the tone path (D3) and branch `a-rows` (both merged since, D-240) |

**Tooling and configuration**

| Decisions | What | Worse, or left open |
| --- | --- | --- |
| D-177 | The beads pre-commit hook skips linked worktrees | Agents still commit with `-c core.hooksPath=/dev/null` |
| D-180, D-294 | YAML numbers written with a signed exponent (`38.0e+3`); all user-facing YAML loaders routed through `gpusonar.config._Loader` with AST gate in `tests/python/test_yaml_numbers.py` (`sonar-1yq` closed) | None |

## 8. Open work (bd issues)

**2026-12-04, after batches 5 and 6 (D-338 to D-344; export at `b3ac2aa`, 300 issues, 126 not closed):** closed `sonar-td8u`, `sonar-8dq8`, `sonar-ho7w`, `sonar-z5oc`, `sonar-1a0t`, `sonar-v3at`; `sonar-cl0q` in progress (the default noise model waits on the owner); filed: `sonar-swls` (P1, the 10 000-ping proof of the false-alarm budget with `map`), `sonar-qxbw` and `sonar-ljvs` (P1, the two `refracted`-tier faults SPARC found), `sonar-dzz8` (P2, Mills cross follow-ups), `sonar-mmsw` (P3, Nix default package and `nix flake check`), `sonar-67uq` (P3, tracker reconciliation and stale code comments), `sonar-n5uy` (P3, environment and noise follow-ups), `sonar-l9cf` (P1, this second documentation sweep). The table below was not rebuilt for them.

**2026-12-04 (sweep `sonar-ho7w`): the tracker and this section disagree.** The export of 2026-12-04 (292 issues, 127 not closed) shows open about 25 issues this section and the handoff set call closed, among them `sonar-2bjq`, `sonar-bh5c`, `sonar-b1p0`, `sonar-w3fq`, `sonar-ya9s`, `sonar-izys`, `sonar-9a2`, `sonar-0ca`, `sonar-vjq`, `sonar-4zx`, `sonar-6rs`, `sonar-1m4`, `sonar-6jca`, `sonar-cu1g`, `sonar-1yq`, `sonar-4e2h`, `sonar-1l0m`, `sonar-82nx`, `sonar-hygi`, `sonar-j1f9`, `sonar-n8ho`, `sonar-qsna`, `sonar-r8nr`, `sonar-pnyv`, `sonar-tmvu`, `sonar-8fzu`, `sonar-bbqr`: read the issue before taking either side; the decision named beside each says what was done. In progress on other branches and not merged on 2026-12-04: `sonar-v3at` (Mills cross FLS), `sonar-z5oc` (environment API, noise models, visualisation), `sonar-1a0t` (SPARC oracle), `sonar-cl0q` (false alarms at the deep site), `sonar-td8u` (the re-seed interval's default). Eighteen package labels cited for D-298 to D-313 were never filed in the tracker (D-314); the overview documents now cite their decision numbers.

From `.beads/issues.jsonl` as of 2026-11-26 (the tree of D-201 and the 3-D work): 77 not closed of
176. P1: 6 (3 in progress, 3 open); P2: 7, all open; P3: 39 (1 in progress); P4: 25 (1 in progress).
Recounted from the export at `76e01a5`: 96 not closed of 208; at `02bce49`: 101 of 214; at `b7c38d0`: 104 of 221; at `0fb640c`: 105 of 224; at `bec83e5`: 106 of 227; at `138ee99`: 106 of 232; at `050b568`: 108 of 235; at `c431dbd`: 110 of 240; at D-290 (`0ec56ef`): 103 not closed of 256. **In D-291–D-297, 18 issues were completed and closed (`sonar-2bjq`, `sonar-w3fq`, `sonar-ya9s`, `sonar-bh5c`, `sonar-sjvq`, `sonar-9a2`, `sonar-4zx`, `sonar-6rs`, `sonar-izys`, `sonar-1m4`, `sonar-b1p0`, `sonar-6jca`, `sonar-0ca`, `sonar-vjq`, `sonar-cu1g`, `sonar-1yq`, and new `sonar-azds` `Backend::Metal` and `sonar-08sh` formed-beam 3-D diagrams).** The complete actionable takeover guide — including all 13 open acoustic & 3-D propagation specifications — is [`docs/FUTURE_WORK.md`](FUTURE_WORK.md) and [`docs/ASSUMPTIONS_AND_REFERENCES.md`](ASSUMPTIONS_AND_REFERENCES.md) Section 7.
"In progress" on a milestone issue means the milestone is not closed, not that someone is working on
it now. Milestone 12 (`sonar-dzu`), `sonar-k7m` (closer to SST) and this documentation set
(`sonar-4mu`) were closed on 2026-11-24 and 25.

| Theme | Issues (priority) |
| --- | --- |
| Waiting on physical hardware, vendor bench or site data | `sonar-o7m` (P1) vehicle adapters: board samples and navigation; `sonar-sul` (P1) calibration and the live chain on real data; `sonar-68e` (P2) the grating lobe beyond ±42° at 6 kHz; `sonar-2e9e` (P3) the fjord beds' 12-arrival limit; `sonar-ya2c` (P2) whether SAS scenes carry bed multipath; `sonar-971n` (P4) operational pre-mission SSP forecast/CTD feed and bathymetry source (`flank_face_3x32` and `_ss5` use `temperate_climatology.yaml` since D-293); `sonar-ybfw` (P4) vendor bench confirmation of `2 s`/`0.25 s` ping-to-ping switching and `blanking_after_s` (`GSFB` `FLAG_TEMPLATE` streaming and build keys done in D-291, D-293) |
| Milestones not closed | `sonar-l59` (P1, in progress) M11 Holoscan / Sensor Bridge bare-metal host; `sonar-3s7` (P1, in progress) M13 performance model, Jetson & DGX Spark (plus native Apple Silicon Metal 3 hardware run, `docs/METAL.md`); `sonar-k29` (P1, in progress) stacked rows on real water |
| Link budget & coverage | `sonar-w2w3` (P1; closed 2026-11-26), `sonar-8fzu` (closed D-284), `sonar-6jca` (closed D-294: C++ volume reverberation, K-distribution Sommerfeld tail threshold inflation `k_shape`, and multi-worker depth evaluation), and `sonar-b1p0` (closed D-294: `--plan-by {margin,reach}`, extending `shelf_100m_sand` `xl_auv` reach `4.90 -> 8.02 km` at `13 m` depth (D-294's "reach": the farthest range held, gaps allowed, a single-lobe figure; since sonar-9c0x reach is continuous coverage, `docs/handoff/EXAMPLES.md` section 13)); remaining optional credits: Doppler reverberation rejection `D6` and hull baffle |
| Doppler | `sonar-u1fu` (P1, in progress): D2, D4, D3, D8, D5 and `sonar-j1f9` merged (`BankBpRowKernel` + filter LRU + resident detector in D-287; `sonar-r8nr` closed D-286); open: `sonar-wntj` (P2) far-sidelobe tone leakage (0 false detections with notch on 12 km train scene, D-252); `sonar-ef64` (P3); `sonar-itzy` (P3); `sonar-3in1` (P3) |
| The 12 km requirement | Closed through D-293: `sonar-7h6q`, `sonar-4e2h`, `sonar-1l0m`, `sonar-ehf2`, `sonar-82nx`, `sonar-ittr`, `sonar-o6tv`, `sonar-qsna`, `sonar-2fm5`, `sonar-n8ho`, `sonar-8fzu`, **`sonar-2bjq` (`cfar.hull_span_m: 100.0` default on long-range Flank builds, D-293)**, **`sonar-bh5c` (`FLK-3` scoped `"met"`, strict `design_report.py --check`, and `flank_face_3x32_ss5` upgraded to `4 s` `203 dB` HFM, D-293)**, and **`sonar-b1p0` (`--plan-by reach`, D-294)**; `sonar-3983` (P1, in progress) parent trade study |
| Visualization & beam diagrams | **`sonar-08sh` closed (D-297: `docs/layouts/formed_beams_3d.png` + all 102 `docs/figures/scenes/*_3d.png` showing formed sector beam banks)**; `sonar-lkga`, `sonar-u2fu`, `sonar-sd7u`, `sonar-x4r7`, `sonar-rhr1`, `sonar-tpex`, `sonar-bbqr` closed; `sonar-6k79` (P1): all `102 × 4` visuals, `< 0.5 s` stretch verification, and all 4 slow CUDA Doppler `.trace.json` + `228` WAVs complete (`job 6b0f647454072e8b71760e82`, D-295); only human listening review remains |
| FLS chain | **`sonar-ya9s` (`classify.max_step_fraction: 0.65` wake-hop guard), `sonar-w3fq` (all 7 FLS deploy files tuned), and `sonar-izys` (planar-wall & short-delay bed multipath ghost classification) all closed in D-292**; `sonar-r8nr` and `sonar-4pon` closed; open: `sonar-mib` (P3), `sonar-m1r` (P4), `sonar-a2s` (P4) |
| Open acoustic & 3-D propagation extensions (all 13 Bucket 3 items) | `sonar-cu1g` closed in D-294 (swath cross-slope warning); **all 13 remaining open acoustic & 3-D items are fully specified in `docs/ASSUMPTIONS_AND_REFERENCES.md` Section 7 and `docs/FUTURE_WORK.md` Section 4:** `sonar-hpzg` (P3, elastic rock shear provenance & `sediment`-tier shear transmission), `sonar-zl0i` (P3, rough sub-critical along-track patch decorrelation & medium-sand `K0`), `sonar-3k1` (P3, layered fluid-sediment recursion), `sonar-uc2c` (P4, composite-roughness validity warnings & Wagner `Lambda` constant), `sonar-cct8` (P3, anisotropic spectral/bistatic sediment volume scattering), `sonar-xtqu` (P3, steep-angle `1.89x` SPACE'08 decay time & `W12` Dahl 1999 bistatic surface scattering), `sonar-64sm` (P3, low-wind `<= 3 m/s` `68 kHz` surface backscatter), `sonar-9le` (P3, `> 70 kHz` to `750 kHz` FLS surface scattering), `sonar-rcq` (P3, out-of-plane 3-D horizontal refraction), `sonar-3rnh` (P3, `eigenray3d` reverberation over 3-D relief), `sonar-7iy` (P3, pre-cell bottom-bounce legs & separated TX/RX ground points in `reverb_relief.py`), `sonar-pup` (P4, bearing-dependent SSP fronts: closed by D-308 for the N x 2-D part, the 3-D Bellhop3D grid unfiled), and `sonar-ya2c` (P2, SAS bed/surface multipath policy) |
| Hardware design | `sonar-mu3` (P2) sync reference generator, input protection, power, mechanical and depth rating, FLS and SAS front ends, hydrophones; `sonar-68e` (P2) above |
| Detector, tracking & long-range follow-ups | `sonar-031` (P3), `sonar-4xn` (P3), `sonar-xl7` (P3), `sonar-gg6` (P4), `sonar-9hy` (P3), `sonar-tlc` (P3) dense multipath gate association, `sonar-36z` (P3), `sonar-69f` (P3), `sonar-kal` (P3), `sonar-ome` (P3), `sonar-dqc` (P3), `sonar-2o5` (P3), `sonar-9b8` (P3), `sonar-t4u` (P3), `sonar-i28` (P4), `sonar-7q0` (P4), `sonar-bu3` (P4), `sonar-y7k` (P4) |
| Depth, elevation & navigation | **`sonar-0ca` (`omega x L` rotational lever-arm velocity) and `sonar-vjq` (lever-arm deploy emission) closed in D-291/D-293**; `sonar-4e2h`, `sonar-1l0m`, `sonar-ehf2`, `sonar-hygi`, `sonar-q5o4` closed; open: `sonar-d91` (P3), `sonar-971n` (P4, operational SSP feed), `sonar-mhu8` (P4, live `built` SSP blending) |
| Motion estimation (SAS) | `sonar-0bc` (P3) retune lambda2; `sonar-dix` (P3) bathymetry also moves the DVL seabed; `sonar-7k2` (P3) along-track surge; `sonar-oii` (P4) delays below the model; `sonar-b6r` (P4) CUDA delay estimation slower than host |
| Sensor Bridge, streams & receive | **`sonar-sjvq` (`pages <= 4096` clamp), `sonar-9a2` (`tx_mark` alignment & `clock_scale_range`), `sonar-4zx` (cgroup `nr_throttled` diagnostics), and `sonar-6rs` (`warm_chain` & `min_lead_s`) all closed in D-291**; `sonar-pnyv` closed D-285; open on bare-metal host: `sonar-02c` (P2), `sonar-a75` (P3), `sonar-57w` (P3), `sonar-ui5` (P3), `sonar-thu` (P3), `sonar-3wd` (P3), `sonar-l6j` (P3), `sonar-e2u` (P4), `sonar-vmm` (P4), `sonar-qei` (P4) |
| Performance & compute backends | **`sonar-1m4` (plain `LiveChain` CUDA resident fine map, D-292) and `sonar-azds` (Apple Silicon `Backend::Metal`, D-296) closed**; open: `sonar-egj` (P4) rerun `minefield_sas` benchmark row |
| Generated outputs & config hygiene | **`sonar-1yq` closed in D-294**; `sonar-tmvu`, `sonar-n8ho`, `sonar-rar0`, `sonar-pli3` closed; open: `sonar-56ux` (P4) regenerate `channel_validation_*` when licensed data are staged; `sonar-pqz5` (P3); `sonar-hcna` (P3); `sonar-ess` (P4) |

Also known, with no issue: `docs/figures/fjord_depth_plan.md` and `fjord_rehearsal.md` predate D-156 / D-272;
`RESULTS.md`'s "Sensor Bridge loopback" section keeps its first record (the loopback test not yet
passed) beside a "Since then" paragraph that says it has passed since D-153.

## 9. Waiting on the owner

Five lists. Software recommendations Q51, Q52, Q55, Q62, Q64, Q65, Q67, Q68, Q71–Q75, and Q13 were accepted and applied in D-291–D-293; remaining physical hardware, vendor, and survey questions are summarised in [`docs/FUTURE_WORK.md`](FUTURE_WORK.md) sections 2, 5, and 6.

| List | Where | Count | About |
| --- | --- | --- | --- |
| Open questions for the project owner | `docs/STATUS.md`, section of that name | 75 numbered; Q51/Q52/Q55/Q62 (`FLK-3` scope & `--check`), Q64 (`max_step_fraction`), Q65 (FLS tuning), Q67 (`hull_span_m: 100.0` default), Q68 (`203 dB` `4 s` HFM SS5 alternate), Q71–Q75 & Q13 (`pre_mission` SSP, `short_range` keys & `GSFB` `FLAG_TEMPLATE`) accepted and applied in D-291–D-293 | Physical Flank hardware/site survey facts (1–12), board timing on hardware (30), ±42° grating-lobe choice (31, `sonar-68e`), fjord/SAS/3-D scope (32–34), confirmed rock shear & site scattering (38, 40), Doppler operational scope (44–49, 57 `sonar-wntj`), 32-per-row custom ADC board (53), vendor projector `4–6 kHz` TVR, max burst length & `2 s`/`0.25 s` switching (61, 66, 68, 73, 74, `sonar-ybfw`), and operational forecast/CTD SSP feed (71–72, `sonar-971n`) |
| Vehicle adapters | `docs/tasks/VEHICLE_ADAPTERS.md` section 3 (issue `sonar-o7m`) | 17 | the boards' output format, timing and transmit signal; the navigation unit's interface; the clock between them; the surveyed lever arm |
| Real data | `docs/tasks/REAL_DATA.md` section 3 (issue `sonar-sul`) | 11 | which data exists (FLS log, SAS image, Flank recording), its instruments, levels, geometry and navigation |
| Doppler | `docs/tasks/DOPPLER.md` section 5 (issue `sonar-u1fu`; the same as `STATUS.md` questions 43 to 49) | 7; 1 answered (the transmitter is free to choose along with the Flank, 2026-11-26, D-231) | the slowest target speed of interest, whether stationary targets must stay detectable, the navigation unit's velocity accuracy, a `range_rate_m_s` report field, real data with a CW transmit |
| 3-D propagation | `docs/tasks/PROPAGATION_3D.md` section 6 (issue `sonar-rcq`) | 9; 1 answered (Bellhop3D as an opt-in provider, 2026-11-26), 5 answered by `sonar-6c8`, 6 done (swath cross-slope warning upgraded in D-294 `sonar-cu1g`), 8 settled as built, 9 narrowed by D-199 | relief across the look in the owner's waters, the ranges and slopes that matter, run time and disk, walls and banks in the FLS and SAS use |

Each task file states first what is unknown, then the questions to ask before any code, the
current state of the code, a plan and the rules.

Already decided by the owner, besides the list in section 2: two rows recommended on the
face; the FLS merge stays off; the deployment defaults were accepted (D-118 to D-120,
D-137 to D-143); the tracker takes the most probable pairs first (D-141); the per-board header
field and `missing: drop` (D-184); the receiver queue of 4 s (D-187); damaged frames at the
start accepted when the index confirms it (D-188); the resampler's weights from three trig calls and the
decimate-first correction by board (asked for by the owner, D-192, D-195); the K density as an opt-in input (D-196);
`flank_patrol`'s small vehicle left as a hard target (D-198); Bellhop3D as an opt-in provider
run as a separate process (2026-11-26); the answers to `STATUS.md` questions 36 to 42 (D-229; the
library fit's row of 36 built, D-230); the transmitter (projector, drive board, waveform) free to
choose along with the Flank (2026-11-26, D-231); the 12 km requirement is for `large_submerged` first and
`ship` second, and the sea-state labels corrected (D-235); the GPU suite in shards (D-239); the Doppler
GPU job mode and the CUDA port agreed, and the visualization workstream asked for (2026-11-26, as the
issues `sonar-iu67`, `sonar-ca0o` and `sonar-6k79` record); the baseline is the plain sweep on the
three-row face with every Doppler option off, the 12 km requirement worded with its conditions, the
transmitter specified by energy (level and pulse length) and chosen for the sea state needed with a table
of transmit options by sea state, the present default kept; the tone path off by default, the notch to be
implemented with test coverage and documents for both (D-244); three.js vendored from the npm registry and time
stretch as the default sound of short records (D-248; done for records under 0.5 s, D-253, "this includes fls,
yes of course that makes sense"); the simulator's reverberation Doppler to be fixed, the per-frequency law the
default with the old law an option (D-249; done, D-251); the baseline at sea state 3 for testing and prototyping and an
alternate at sea state 5, and an FLS deployment block (D-255; the block done, D-257); after the deep-site measurement the
baseline's waveform a 2 s hyperbolic sweep at 197 dB with the plain filter, done as its own package with every
long-range result regenerated, and sea state 5 recorded as needing a larger transmitter not yet identified (D-256;
done, D-262); the depth estimate against range, the leading-edge range offset and a short-range mode ("do all 3", D-263; done, D-264 to D-266, merged D-267); `M-1` sub-critical reflection &
Bellhop arrival phase conjugated into `exp(+i omega t)` by default ("yes implement on this branch", D-272) and cross-ping
echo/reverberation simulation (`short_range.cross_ping`, D-271), verified and regenerated on L4 (D-273); flipping gallery defaults (`FLANK_MULTIPATH = True`, `RANGE_DOPPLER = "full"`, D-279), `LiveChain` `cfar.range_edge_correction: pulse` default and `multipath_depth` exact replica + F4 guard (D-280), and `buildspec.py` `pre_mission` `anchor_local: true` default ("that's fine lets do all of that", D-279..D-282); and bumping `PingRecord` schema `1.0.0 -> 1.1.0` for analytic `WaveformType::Hfm = 4` and making `range_doppler: full` the `LiveChain` default on `Lfm`/`Hfm` sweeps with `off` opt-out (D-283).

## 10. Design numbers to keep straight

**First (D-266, D-268, D-276, D-280, D-281): depth.** Shallow-water stacked-row dishonesty (`sonar-4e2h`) and `multipath_depth` exact replica correlation, per-row slowness steering, and F4 `secondary_arrival` guard (`sonar-1l0m`, `sonar-ehf2`) are fixed across both engines (L4 90-case 2 s HFM sweep `job 6b0d455854072e8b717244ad` in `docs/tasks/depth_range_sweep.json`, `Engines equal: yes` on all 90 cases): **`0` dishonest timing pings and `0` wrong timing calls across all 60 deep-water cases** (`deep, 225 m` holds `30..300 m` `"submerged"` `6/6` from `1.7` to `12 km` with `0.2–1.2 m` sigma), and `shelf100_own30` stacked-row depth has `0` wrong calls at `1.7–3 km` (`4 m` ship at `1.7 km`: `0.9 +- 39.3 m`, `8 km`: `5.9 +- 2.5 m` on timing, while `100 m` shallow `3 km, 30 m` `0.6 +- 0.9 m` bottom-bounce alias and `8 km, 30–60 m` waveguide aliasing remain). **As deployed (`rung: local`, gradient prior `0.05 /s`), however, sigma is `48 m` at `1.7 km` and `2400 m` at `12 km`: depth still cannot tell a submerged target from a ship at 12 km** (`buildspec.py` `sound_speed.rung: "pre_mission"` defaults `anchor_local: true` in D-281, cutting 12 km median `|dz|` `148.8 -> 16.4 m` and `sigma` `+-2479 -> +-70 m` (a best case: the true launch angle and travel time given and the profile built from the truth's own base, D-315, D-316), awaiting an operational SSP feed `sonar-971n`). The leading edge's SNR offset is removed by default on modulated leading-edge pings (`cfar.range_edge_correction: pulse`, D-280; point echoes within 2 mm on average). The opt-in `short_range` mode (D-265, D-269, D-271, D-281): `23.2 s` cycle (`82 %` of long update rate at `every: 1`, `93 %` at `every: 3`), blind inside `187.5 m`, `+0.077 dB` max diffuse carryover on `shelf_100m_sand`.

**Then (D-262, amended by D-283 and D-288): the 12 km baseline is an analytic 2 s hyperbolic sweep (`WaveformType::Hfm = 4`, schema `1.1.0`) at 197 dB with the plain filter, `range_doppler: full` (`off` opt-out), and `cfar.range_edge_correction: pulse`, and every budget/planner margin below is for a steady, unresolved, non-moving point echo.**
What the 2 s pulse costs: nothing is seen inside `1.5 km` (`c T / 2`; `0.75 km` at 1 s); `range_doppler: full` corrects ownship and fitted-track closing speed (`f_stop T / B = 6 m` per m/s, so all `42/42` Flank self-tests pass directly against true range on L4 `job 6b0e04e354072e8b7173bdea`), at the cost of multiplying tracker radial-velocity scatter by `6 s`, with no single-ping range rate; the elevation scenes keep the 1 s sweep. Analytic `WaveformType::Hfm = 4` (D-283) removes `384 KB`/ping of sampled replica data and speeds up 2 s HFM CPU synthesis `5x–17x`. Measured at the illustrative deep site at sea state 3 with the `apl_1994` bubble law (one seed, 6 pings; `job 6b0a8a7854072e8b716cb7a8`, `docs/tasks/doppler_deep12_eval.json` `ss3_baseline` merged in D-275): every target `6 of 6`, closing hull `+1.28 dB`, crossing `+5.13`, point `+6.12`, ship `+6.26`, oblique hull `+0.73 dB` (thin on default 2-scale CFAR; **with opt-in `cfar.hull_span_m: 100.0` in D-288, `job 6b0ea55a6c5d61fff19305f5`, `flank_12km_deep` `oblique` rises `+6.85 -> +9.48 dB`, detections collapse `[9..9] -> [5..5]`, and `closing` fixes `multipath -> mover` at `-0.09 dB` point budget-split cost**). Sea state 4: the two hulls `0 of 6`. Sea state 5: nothing held (needs a larger transmitter not yet identified, Q68). On the reverberation-limited 12 km shelf the baseline gives `9.84 / 10.0 / 12.61 dB` (closing / oblique / crossing), all `6 of 6` and tracked as movers (`job 6b0a8a7954072e8b716cb7aa`).

Checked against `docs/design/derived.json` (`FLK-3`, regenerated for D-349), `docs/design/flank_12km.json` (regenerated for D-349 in L4 `job 6b13f316dccc34da94529b2d` on tree `e1a452f`; before it D-273's), and `docs/design/flank_stage2.json`:

- 12 km link-budget margins for one, two and three rows at 197 dB with the 2 s baseline: `+1.5 / +4.1 / +5.5 dB`;
  single-ping detection probability `0.89 / 1.00 / 1.00` against the deployed detector at 2e-4 false alarms a ping since D-349
  (`derived.json`, `FLK-3`: one row has `17.6 dB` at 12 km and needs `16.1`, `13.6` and `12.1 dB`; at 1e-3 before it
  `+1.8 / +4.4 / +5.8 dB`, `0.93`). With the 1 s sweep: `−1.5 / +1.0 / +2.5 dB`, `0.14 / 0.80 / 0.98` (`14.6 dB` in one
  row; `buildspec.performance`). Steady point echo of `+25 dB` (placeholder) in noise, spherical spreading.
- In simulation the ship at 12 km is detected on `6 of 6` pings and tracked from ping 3 in
  100 m over sand with one, two and three rows; not detected in the deep-silt and
  summer-mud waters (`flank_12km.json`, regenerated for D-349 in L4 `job 6b13f316dccc34da94529b2d`). Worse since D-273's file:
  in the gravel water 45 and 120 detections off the ship in 6 pings with two and three rows (25 and 69 before), with 10 and 20
  `uncertain` tracks (`docs/handoff/OUTPUTS.md` section 2.1).
- Full-rate GPU ping (0.5 to 13 km at 102.4 kHz, C++ chain, L4): `0.48 / 1.03 / 1.49 s` for
  one, two and three rows against the 1 s sweep's 17.9 s ping interval (`flank_stage2.json`,
  `decimation.timing.cuda`). With the 2 s baseline `derived.json` gives `min_ping_interval_s` `18.93` and the window opens at `1.5 km`.
- The live chain on the device at the working rate: `12.7 / 25.9 / 37.5 ms` a ping for one,
  two and three rows (L4, `docs/benchmarks/live_chain_ablation_l4_b2a918e.json`, D-150), on
  pings with ideal clocks (no board `sync`). With board `sync`, on the Flank trials' pings: C++ `0.048 / 0.054 / 0.065 s` and Python `0.084 /
  0.18 / 0.25 s` a ping at 32 / 64 / 96 channels (L4, D-192, D-195; `tools/live_chain_timing.py`).
- With the Doppler `sweep_bank`, on the scenes' pings (L4, C++ CUDA median ping 2+, bank off -> `max` -> `cfar`, `tools/live_chain_timing.py`):
  after D-287 (`BankBpRowKernel` + host/device filter LRU + stacked-row batching + resident detector, `job 6b0e96446c5d61fff192f809`, `sonar-j1f9` closed): **`flank_patrol` `0.113 -> 0.213 -> 0.250 s`** (`1.84x / 1.67x` faster than D-242's `0.393 -> 0.418 s`; `17.1x / 16.1x` over D-241's loop `3.558 -> 3.935 s`), **`flank_far_mover` `0.059 -> 0.152 -> 0.188 s`** (`2.30x / 1.99x` faster than D-242's `0.349 -> 0.374 s`), **`flank_face_2x32` (`64 ch`, `2` stacked rows, `3` hyp) `0.056 -> 0.053 -> 0.057 s`**, and host `2 s` LFM `prepare` filter cache **`354.01 -> 0.098 ms`** (`1.01–1.75 ms` on L4). Still `1.9 to 3.2x` the plain filter at 35–45 hypotheses, and off by default.
- The 12 km transmitter by sea state (D-247; `docs/design/flank_trade_study.md` section 0; illustrative deep
  site, assumed target strengths, the shipped 3 x 32 face; **the model's, for a point target**): the 2 s 197 dB baseline `+4.0 / +6.0 dB` at sea state 3 and `-1.3 / +0.8 dB`
  at sea state 4 (D-349; `+4.3 / +6.2` and `-1.0 / +1.1 dB` before it) (`DESIGN.md` FLK-3; measured, sea state 3 held thinly on default CFAR, sea state 4 not, above); the least energy a ping that holds both at sea states 2 to 6 with the
  `apl_1994` bubble law is `197, 197, 203, 206, 212 dB re 1 uPa^2 s at 1 m`.
- **The link budget's margins above are for noise.** The reverberation term exists (`coverage.reverberation`,
  `SonarEquation(reverberation_db=...)`, D-221), and since D-227/D-273/D-284 the depth plan (`flank_depth_planner.json`, carrying `reach_limited_by` in `DESIGN.md`) and deployment coverage include the shipped sites' scattering (illustrative values: `+5 dB` `xl_auv` over `shelf_100m_sand` reaches `1.80 km` (continuous coverage, D-336) in the depth plan since D-349, vs `9.79 km` noise-only; with the measured row gain (`3.47 dB`, the trade study's `rows_measurement`) the farthest range held at 33 m is `2.56 km` (`5.68 km` before D-349); `flank_patrol` stationary `small_vehicle` `10.25 dB` 4-image budget vs `12.06 dB` simulated under `exp_plus_iwt`, `8.6 dB` moving).
- **With the sites' reverberation, per class** (the trade study, D-233, run again for D-349 in cpu-xl `job 6b13f315dccc34da94529b28` on tree `e1a452f`, `docs/design/flank_trade_study.md`): the `+5 dB` `xl_auv` is not met at 12 km by the shipped 3 x 32 at any of 6 sites; on the 2 s HFM `large_submerged` is held by the planner at 5 of 6 sites (`+16.4 dB` shelf, `+0.4 dB` summer mud; fails at Sea State 5 `-4.4 dB`) and `ship` at 4 of 6 (fails at Sea State 5 `-3.5 dB` and over summer mud `-93.5 dB`). D-349 turned six cells from held to not held (`docs/RESULTS.md`, "Measured in D-349"). Not robust to one sea state or 3 dB of bottom scattering.

## 11. How to work here

The method that kept the tree sound from D-158 to D-289:

1. **One `bd` issue per package.** Claim it, and commit the claim before creating any
   worktree.
2. **A git worktree per package** under `.claude/worktrees/<name>` on its own branch. An
   agent works only there, with a written brief (lead the report with what failed; do not
   edit STATUS, RESULTS, DECISIONS; list stale generated files and follow-ups).
3. **Tests first, both engines.** Every behaviour change has a test that fails before and
   passes after. A change to one live-chain engine is made in the other and held by the
   parity tests in `tests/python/test_live_cpp.py`.
4. **The orchestrator checks before merging**: re-reads the diff, reruns the affected test
   files, trial-merges on a side branch, runs the full GPU suite on Hugging Face Jobs
   (section 4), and only then fast-forwards the session branch and pushes. Agents' reports
   contained errors more than once; check their numbers against the files before quoting
   them.
5. **Ask before a default moves.** Anything that changes a default result goes to the
   owner with before -> after numbers first.
6. **Write it down.** `DECISIONS.md` gets an entry per package (what got worse first),
   `STATUS.md`'s "(now to D-xxx)" line is updated, follow-ups are filed in `bd`, and the
   worktrees, build directories and uploaded tarballs are removed.

False failures and other pitfalls:

- The program tests in `tests/python/test_live_cpp.py` need `<worktree>/build/bin/sonar_live`.
  With the build directory elsewhere, make a temporary `build` symlink and remove it
  afterwards. While it exists,
  `tests/python/test_study_resume.py::test_gallery_quick_does_not_default_to_the_committed_gallery`
  fails (it compares an unresolved path) and the stop hook reports an untracked file.
  Neither is a real failure.
- Since D-177 the beads pre-commit hook skips linked worktrees (before, a worktree commit
  exported into the main checkout's `issues.jsonl`). Agents still commit with
  `git -c core.hooksPath=/dev/null commit`, staging explicit paths, never `.beads/`.
- The main checkout's built Python module can be stale (section 3).
- YAML: PyYAML reads `38.0e3` as a string. Write `38.0e+3` (D-180;
  `tests/python/test_yaml_numbers.py` fails on any such value in a tracked file).
- The container's disk is small: remove build directories and tarballs after use.
- The Sensor Bridge loopback test runs at real time with a socket buffer worth about 20 ms
  of `flank_32`'s stream (4.4 to 12.8 ms at a Flank build's rate); on a loaded machine it can
  lose a frame. It is reported, not retried (D-153). The Flank-rate cases lose their first
  frames at start-up (likely Sensor Bridge's receiver allocating its queue: read in its source, not
  traced) and pass when only the first 0.25 s is lost
  (D-187, D-188); one of six ending as an expected failure (xfail) in a full suite is the known
  state (D-201's job), not a regression.
- Hugging Face Jobs pitfalls are in section 4.

Device code (learned in D-242; `docs/tasks/DOPPLER.md` D8.5):

- **One device instantiation per kernel template in the whole build.** The project's CUDA files are
  compiled without relocatable device code, so a kernel template (`parallel_for_kernel<K>`) instantiated
  in two `.cu` files registers two device bodies under one weak host stub, and the program's link and
  load order picks one. When the files' flags differ (`doppler_cuda.cu` is compiled with `--fmad=false`,
  `backproject_cuda.cu` and `beamform_cuda.cu` are not), two programs built from one library give
  different last digits: the first suite on the fifth batch failed four bit-identity tests that way with
  every Doppler option off (D-245). Call a shared kernel through its own file's launcher
  (`launch_on_device` in `backproject_cuda.cu` and `detector_cuda.cu`, `farfield_cuda_device` in
  `beamform_cuda.cu`); never instantiate it again in a new file.
- The guard: `tests/python/test_doppler_device.py::test_no_kernel_template_is_instantiated_for_the_device_in_two_cuda_files`
  (`nm` on every built `build/**/*.cu.o`; it runs in the GPU job and skips without a CUDA build), with the
  CUDA-gated `::test_the_default_chain_on_the_device_gives_the_same_lines_in_fresh_processes`. A new `.cu`
  file also needs a row in `tools/software_diagrams.py` (all 10 `.cu` files are named there and guarded by
  `tests/python/test_software_diagrams.py`, D-284).
- Bit-identity comparisons between programs are not to be loosened when they fail on cuda only: look for
  a duplicated device instantiation first.
