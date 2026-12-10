# Software handoff

For a software engineer or a coding model continuing the code with no conversation history.
Written at the tree of `933972b` on branch `claude/gpu-sonar-suite-u289p5`, decisions to D-181;
brought to D-201 and the opt-in 3-D tier on 2026-11-26 (sections 1, 5.1, 5.4, 6 and 8 changed), and to
D-225 the same day (the link-budget row of section 1 and the simulator engine in section 6), and to
D-229 the same day (the Doppler row of section 1), and to D-234 the same day (the Doppler rows of section 1, the
repository map, `chain.doppler` in 5.6, pulse trains in section 6, the new tools in section 8), and to D-240 on
2026-11-27 (the Doppler rows and a FLK-3 row of section 1, the repository map, `doppler.combine` and
`doppler.tone` in 5.6, the `penetration: rough` cost cap in section 6, the new tools in section 8), and to
D-245 the same day (the Doppler rows of section 1, a device-code trap, the CUDA units, the repository map,
`doppler.batched` in 5.6, the Doppler cost on the device in 5.4, the job mode in section 8, section 10), and to
D-250 the same day (the simulator's reverberation Doppler and the tone path's rows of section 1, the repository map
with `python/gpusonar/viz/` and `third_party/three/`, `doppler.tone_lobe_notch` in 5.6, the hyperbolic sweep and
the visualization in section 6, the new tools in section 8, section 10), and to D-254 the same day (the
reverberation Doppler and tone path rows of section 1, the opt-in chain taps in sections 4, 5.3, 5.8 and 5.9,
the viz package's `chain.py` in the repository map, the simulator's `doppler` key in section 6,
`scenario_view.py --chain` in section 8, section 10), and to D-261 on 2026-11-28 (the 12 km, FLS, range-rate and
reverberation Doppler rows of section 1, `chain.look: boresight` in 5.5, `tracker.range_rate` in 5.8 and the rule
`mover_range_rate` in 5.9, `gallery.py --evidence` and `--reverb` in section 8; `deep12_eval.py` and `regen_stale.py`
were added there by the batch), and to D-263 the same day (the 12 km baseline rows of section 1, `range_doppler` in
5.6: the 2 s hyperbolic baseline of D-262 and what it changed in the chain), and to D-267 the same day (the depth,
leading-edge, short-range and engine-equality rows of section 1, `cfar.range_edge_correction` in 5.6, the measured
depth in 5.7, the new tools in section 8), to D-272/D-273 (D-268
shallow-water depth & multipath-timing repairs `sonar-4e2h`/`sonar-1l0m`, D-269 `short_range` observable windows,
`Coverage` refresh, `WavSource` sampled sidecars & A2 guards, D-270 `sonar-hygi` 2-row parity & C++/CUDA/pybind
 hardening, D-271 `short_range.cross_ping`, and D-272 `exp(+i omega t)` reflection phase default `M-1`), to **D-289 / D-290 on `claude/gpu-sonar-suite-u289p5`** (D-279 gallery defaults, D-280 `LiveChain` `cfar.range_edge_correction: pulse` default & `0/60` deep-water `multipath_depth` dishonest cases `sonar-ehf2`, D-281 `buildspec.py` `pre_mission` `anchor_local: true` & `short_range` key `sonar-2fm5`, D-283 `PingRecord` schema `1.1.0` analytic `WaveformType::Hfm = 4` & `range_doppler: full` default `sonar-o6tv`, D-284 10th CUDA unit in `software_diagrams.py` `sonar-bbqr`, D-285 Holoscan/HSB whole-array clock & `--listen` parity `sonar-pnyv`, D-286 Python `< 3`-cell window refusal parity `sonar-r8nr` & `fls_{300k,750k}.yaml`, D-287 `1.7–2.3x` faster L4 GPU `sweep_bank` `sonar-j1f9`, and D-288 opt-in `cfar.hull_span_m` `sonar-2bjq`), to **D-291–D-303** (D-291–D-294 owner recommendations & `_Loader` YAML enforcement `sonar-1yq`, D-296 Apple Silicon Metal 3 `Backend::Metal` `sonar-azds`, D-299 public ocean/seabed feeds `environment_feeds.py` & `cast_anchor_local` live CTD blending D-299/`sonar-mhu8`, D-300 non-singular `(U, W)` `layered_reflection`, Bellhop `.brc`, elastic $W_{pp}/W_{ps}$ & `bounce.exe`/`krakenc.exe`/`scooter.exe` wave oracles `sonar-3k1`/`sonar-hpzg`, D-301 3-D `TriangleMesh` Kirchhoff `PO` + `SBR` + `MeshBVH` shadows & `receive.analog_filter`/`impairments` D-301, D-302 zero-copy DMLC `DLPack` v1.0 views & opt-in `cuda_graph` `CudaGraphRunner` D-302, and D-303 `27` base sonars, `8` FLS deploy files & `108` scenarios), to **D-314–D-322 and the profile package** (2026-12-03: audit corrections, the Neptune T170 projector at `[0, 0, 1.0]` m, the 3 x 40 alternate face beside the default 3 x 32, `sound_speed.source`), and to **D-350–D-378** (2026-12-07: `FLK-3` `"met"` via `cal_s350e7` + `tail_span_m: 60.0` D-360, `own_rays.cpp` default across all 35 `eigenray` scenes D-361, `LiveChain` `imaging_profile: {mode: scene}` across all 23 backprojection deploy files D-362 & `20–97x` cold-start D-370, `SPARC`-clean `refracted` `0` `xfail`s D-366, `196.6x` C++20 `mesh_targets.cpp` & zero-atomic GPU synthesis D-367, `sweep_bank` 3-D demod & sidelobe/tone vetoes D-369, `WorldTexture` K-clutter D-371, remote-box calibration suite D-372, and D-374–D-378 3-D relief/sediment/surface laws, `PoseRingBuffer` maneuvering & C++20 `acoustic_laws.cpp`). The tree now holds 39 base sonars, 9 FLS deploy files of 24 and 132 scenarios (`tests/python/test_state_documents.py`).
Every statement was checked against the code at that tree; where a document and the code
disagree, the code is what is written here and the document is listed in section 10.

Companions: [README.md](README.md) (the set), [`docs/FUTURE_WORK.md`](../FUTURE_WORK.md) (open-work roadmap), [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md) (`docs/architecture/*.png`), [TESTS.md](TESTS.md) (how to test and what each
test protects), [HARDWARE.md](HARDWARE.md) (the arrays, boards and what is unconfirmed, with [`docs/ASSUMPTIONS_AND_REFERENCES.md`](../ASSUMPTIONS_AND_REFERENCES.md)),
[OUTPUTS.md](OUTPUTS.md) (figures and numbers). Deeper documents are linked where they are used;
this file does not copy them.

Contents: 1 what is fragile or wrong, 2 architecture, 3 repository map, 4 the two live-chain
engines, 5 the live chain stage by stage, 6 SAS, FLS and the simulator, 7 configuration,
8 tools and programs, 9 how to add things, 10 stale statements found.

## 1. What is fragile or wrong

Read this first. Each item names its issue in `.beads/issues.jsonl` (prefix `sonar-`) or its
item in `docs/STATUS.md`.

**Nothing has run on hardware or on the owner's own data** (public open data sets were processed in D-313, `docs/calibration/*.json`). No vehicle, no Flank board, no DGX Spark, no
Jetson, no Sensor Bridge hardware (`docs/STATUS.md`, first paragraph). The board forwarder is
not written and the navigation mapping for the vehicle's unit is a template (STATUS item 36;
`sonar-o7m`, `sonar-sul`; `docs/tasks/VEHICLE_ADAPTERS.md`, `docs/tasks/REAL_DATA.md`).

### Things that break the build or the tests without being a bug

| Trap | What happens | Where recorded |
| --- | --- | --- |
| The live chain exists twice (Python and C++). A behaviour change in one engine only | the parity tests in `tests/python/test_live_cpp.py` fail, or worse, pass because the case is not covered | section 4 |
| `build/bin/sonar_live` missing | every program test skips (`skipif(not EXE.exists())`), so a run can pass without having run them | [TESTS.md](TESTS.md) section 4 |
| The built Python module `python/gpusonar/_gpusonar*.so` older than the C++ sources | local test failures that are not real; rebuild before trusting them | [TESTS.md](TESTS.md) section 4 |
| A misspelt or stale key in any options dictionary | the chain stops at construction with the key's name (D-166, D-177). Before D-166 it ran on the default in silence, so old out-of-repo configs may now stop | section 7 |
| A YAML number written `38.0e3` | `config.load_yaml_file` (`_Loader`) reads a float; plain `yaml.safe_load` reads a string and the C++ readers then refuse it. Write `38.0e+3` (D-180). All repo Python readers now route through `_Loader` (D-294, `sonar-1yq` closed, guarded by an AST check in `test_yaml_numbers.py`) | `sonar-1yq` closed |
| The function defaults are not the chain's defaults | `detect.Tracker()` has `max_misses=3`, `initial_speed_sigma=10`; `classify.classify_tracks()` has `min_speed=0.5`. `live.DEFAULTS` gives 2, 8 and 1.0. The gallery tools call the functions directly with their own settings | `python/gpusonar/detect.py`, `classify.py`, `live.py` |
| The gallery is not the live chain | `tools/gallery.py` runs `detect.cfar` + `detect.cluster` and its own tracker settings (1 degree bearing sigma), not `LiveChain`; a gallery number does not prove a live-chain number | D-160, D-178; `sonar-bu3` |
| A kernel template instantiated for the device in a second `.cu` file | the CUDA files are compiled without relocatable device code, so each file registers its own device body under one weak host stub and link order picks one; with different flags (`doppler_cuda.cu` has `--fmad=false`) two programs built from one library differ in the last digits. D-242's first version did this and four bit-identity tests failed on cuda with every Doppler option off (D-245). Rule: one device instantiation per kernel template; call the shared kernel through its own file's launcher (`launch_on_device`, `farfield_cuda_device`) | `test_doppler_device.py::test_no_kernel_template_is_instantiated_for_the_device_in_two_cuda_files`; `docs/tasks/DOPPLER.md` D8.5; `docs/HANDOFF.md` section 11 |
| Small machine | 4 cores, 15 GB, a few GB of disk free. A wide build or two test processes exhaust it; the whole suite takes about two hours on the CPU (`docs/HANDOFF.md` section 3) | [TESTS.md](TESTS.md) |

### Known limits in the live chain

| Limit | Detail | Issue |
| --- | --- | --- |
| Track hopping at long range | at 12 km about a dozen multipath arrivals lie inside one 4 sigma gate; association is decided by small likelihood differences, and a change such as the leading edge reshuffles which arrival a track takes (D-181, `sonar-oqa` explained) | `sonar-tlc` |
| The leading edge on strong point echoes (`pulse` default on `LiveChain` since D-280) | without skirt referencing (`cfar.range_edge_correction: off`), a detection no elevation places reads 1 to 3.6 m short (D-160; about `(c / 2 pi B) sqrt(S / F)` before the peak, capped one cell before it, D-264). **Since D-280 (`3c32d61`, `sonar-82nx` closed), `LiveChain` defaults `cfar.range_edge_correction` to `pulse` on modulated pings with `range_estimate: first` and `doppler.mode != sweep_bank`** (`off` on `cw` pings, `centroid`, `sweep_bank`, or standalone `DetectorOptions`; explicit `off` restores bit-for-bit earlier output): point echoes read within 2 mm on average, all Flank face `--self-test` range checks pass directly (`-0.016 / -0.017 / +0.006 m`, D-283), while a weak highlight within 3 dB of a stronger skirt is read as that skirt (judgement constants, not tested in real clutter). Blanking and the burst filter judging by the centroid is untested | `sonar-9hy`; `sonar-82nx` closed |
| A source without timestamps | tracks get speed 0 and are never movers (D-165); the tracker has no clock unless `tracker.ping_interval_s` is set (D-175). No deployment file sets it | `sonar-y7k` |
| Lever arm (plumbed in D-291 & D-293; physical values `unconfirmed`) | `nav.lever_arm_m` and `nav.mount_rpy_deg` default to zero (`unconfirmed` until surveyed on the hull, D-167). `NavListener` and `NavigationCpp` now apply the rotational lever-arm velocity `omega x L` (`sonar-0ca` closed, D-291), and `tools/build_from_spec.py` writes `nav.lever_arm_m` / `mount_rpy_deg` (`sonar-vjq` closed, D-293) | `sonar-0ca`, `sonar-vjq` closed |
| Detector constants | measured on a few maps; at the default budget the detector runs 0.73 to 1.01 of its budget (D-168). The two-row cell mean runs 1.26 times its share; the 9 dB `min_snr_db` floor drops 33 % and 54 % of two- and three-row noise detections. The -40 dB sidelobe floor is an assumption | `sonar-031`, `sonar-xl7`, `sonar-gg6`, `sonar-4xn` |
| Echo grouping | the velocity gate is sensitive to one point; bounce grouping (D-175) is not measured on captures with `multipath` on; in the two-ship scene ship B's object is a later arrival on 2 seeds | `sonar-36z`, `sonar-ome`, `sonar-i28` |
| Sweep range-Doppler coupling (`range_doppler: full` default since D-283) | **`LiveChain` defaults `range_doppler` to `full` on `Lfm`/`Hfm` sweeps when neither bank nor tone is active (`D-283` `5e8c65a`, `range_doppler: off` opt-out; gallery default since `D-279`, job `6b0d19b56c5d61fff190b8fd`)**: removes ownship and fitted-track closing range bias (`f_stop T / B = 6 m` per m/s on the 2 s 4–6 kHz HFM) at the cost of multiplying tracker radial-velocity scatter by `6 s` (`flank_12km` gallery outline `0.31 -> 2.32 m`, while improving `flank_patrol` wreck `14.13 -> 5.57 m` and submarine `0.94 -> 0.27 m`) | D-181, D-279, D-283; `sonar-o6tv` closed |
| The sweep's Doppler bank loses margin (`1.7–2.3x` faster on L4 since D-287; 3-D demod & sidelobe/tone vetoes in D-369) | opt-in `chain.doppler: {mode: sweep_bank}` (D-232, both engines): every target's margin falls 3.4 to 5.3 dB on the scenes measured with the default `max` combiner (the maximum over 17 to 35 hypotheses raises background 4.8 to 5.6 dB); off by default and not to become a Flank default. Since D-237 the opt-in `combine: cfar` gives the movers back their mismatch (12 km ship 9.11 -> 9.63 dB against max's 5.57) and costs the still wreck 0.48 dB; its threshold correction is measured only at 3, 1 and 0.3 false detections a ping; the default combiner stays `max`. Thresholds not moved (shift 0); range rate scatters ±3 m/s on extended targets; cost 22 to 51 times the chain a ping on a CPU (`docs/tasks/DOPPLER.md` table 9.5); **on an NVIDIA L4 since D-287 (`sonar-j1f9` closed, job `6b0e96446c5d61fff192f809`: `BankBpRowKernel` across hypotheses, host/device filter LRU cache `354.0 -> 0.10 ms`, stacked-row batching `flank_face_2x32` `0.056 -> 0.053 -> 0.057 s`, and resident device detector handoff), `flank_patrol` costs `0.213 / 0.250 s` (`1.9 / 2.2x` plain `0.113 s`, down from `0.393 / 0.418 s` in D-242) and `flank_far_mover` `0.152 / 0.188 s` (`2.6 / 3.2x` plain `0.059 s`, down from `0.349 / 0.374 s`)**; at the default budget on noise `cfar` counts 8 false detections in 10 296 pings (0.78 of the budget) and `max` 0 in 16 557 (D-241); **since D-369 (`sonar-itzy`, `sonar-ef64`, `sonar-wntj`), `elevation` and `SBL` apply matched-hypothesis Doppler time-stretch demodulation (`+12.7 dB` 3-row SNR, `8.3 m` depth error vs `272 m` before), and cross-bearing sidelobe vetoes eliminate `80–90 dB` echo sidelobe false detections (`12 -> 0`) and tone far-sidelobe clutter leaks (`15 -> 0`) in Python and C++** | `sonar-ef64`, `sonar-itzy`, `sonar-wntj` (`D-369`); `sonar-j1f9` closed; `docs/tasks/DOPPLER.md` |
| The tone path is opt-in, off by default by the owner's decision; its false-alarm count is measured on one train scene, 4 target-free pings | with it on, `flank_12km_large_submerged_tone` gave 22 false detections on 4 target-free pings at the default budget, all the tone's, against 0 off (D-243); **D-246: mostly an artefact of the simulator's reverberation Doppler (one shift at the record's centre frequency, D-249, fixed by D-251; section 6), not a property of the tone path**; with the grating-lobe notch 25 on the same pings under the old law, at the notch's edge, and 0 in 6 tone pings on CW alternating pings. **With the corrected simulator (D-252, job 6b0947c354072e8b71697a5a): 0 false detections with the notch (auto), 17 with it off (all on a lobe's ridge), 1 with the tone path off**; at 3 a ping 25 with the notch, 3 of them the tone's; not shown over more than 4 pings. The owner: off by default (D-244; it stays so, D-252). Since D-246 `doppler.tone_lobe_notch: auto` notches each beam's visible grating lobes' and endfire's own-motion ridges (5.6; extended to multi-row arrays in D-270); its cost under way is 7 to 16 % of headings at 2 m/s on beams from 24 degrees (long-range array, 6.5 kHz); far-sidelobe false detections on strong still fields (`15 -> 2` before, `15 -> 0` with `D-369` `tone_sidelobe_floor_db`). A crossing target is invisible to the tone (its notch, ±0.38 m/s about each beam's own-ship rate). Without it the chain's baseband keeps only the transmitted band for a tone: a 1 s CW at 8 kHz keeps 8.7 Hz and a 2 m/s echo comes out 92 dB down (D-228, ours), and **on a `< 3`-cell window (such as a short CW record without `doppler.tone` or `pool_fls_*` under `DEFAULTS`) both engines refuse the record identically since D-273 and D-286 (`sonar-r8nr` closed)**; the default chain compresses a pulse train with the whole train as replica and finds the ship on `flank_12km_doppler` on 0 of 6 pings. Since D-237 `doppler.tone: bank` (both engines, one C++ function `tone_stage`) gives the tone room (`plan_tone`), compresses a train's sweep with the sweep part alone (`sweep_only_replica`; 6 of 6 there) and runs the tone's Doppler filter bank. Measured end to end on an L4 since D-241: on `flank_patrol_doppler_tone` with it on the three targets 6 of 6 and 1 false detection on 4 target-free pings; **with it off the chain is blind there** (0 of 6 for all three, 26 false detections). Its leakage rule was designed on the records that showed 43 to 50 false detections a ping (not an independent test); its normalisation runs along rate, not range; it is refused with `range_doppler` and `elevation`; **tracks take the measured range rate via opt-in `tracker.range_rate: update \| update_and_gate` since D-258 (`sonar-evd4` closed)**; on the device since D-242 (interpolated rate within 1e-5 m/s of the host's) | `sonar-wntj` (`D-369`); `sonar-evd4` & `sonar-r8nr` closed; `docs/tasks/DOPPLER.md`; `docs/DECISIONS.md` D-252, D-258, D-286, D-369; `docs/design/doppler_tradeoffs.md` |
| Sparse Bayesian bearings | the kernels take at most 64 channels (`kSblMaxChannels`, `libs/live/include/sonar/live/sbl_kernel.hpp`). Passive listening on stacked rows without `elevation=1` takes all channels as one line: wrong bearings | `docs/ARCHITECTURE.md` |
| Passive | exists in the C++ library and program only; the Python chain has no listen mode | `docs/ARCHITECTURE.md` |
| **Depth: shallow-water dishonesty F1 and deep-water timing F2–F4 fixed in D-268 & D-280; public ocean feeds & `cast_anchor_local` live CTD blending wired in D-299** | At D-266 (`tools/depth_range_sweep.py`, `docs/tasks/DEPTH_RANGE.md`), 100 m water from own depth 30 m was dishonest on 22 of 28 depths at 1 to 2 km because `elevation` capped `lead` at 24 m behind 108 to 118 m multipath clusters; **fixed in D-268 (`c0ae437c`, `sonar-4e2h`, `sonar-1l0m`) and D-280 (`3c32d61`, `sonar-ehf2`, L4 job `6b0d455854072e8b717244ad`)**: `elevation` moves the 4 m ship at 1.7 km from `95.7 +- 27.4 m` (`"submerged"` 4/4) to `0.9 +- 39.3 m` (`6/6` honest, 0 wrong calls), and `multipath_depth` exact replica + vertical slowness + carrier-fringe guard + F4 secondary-arrival guard yield **`0` dishonest timing pings and `0` wrong timing calls across all 60 deep-water cases** (`19/19` `test_depth_range_sweep.py` passed). What remains physics: without a profile (`gradient_sigma_per_s` 0.05) sigma grows by 48 m at 1.7 km and 2400 m at 12 km (**`buildspec.py` `sound_speed.rung: "pre_mission"` defaults `anchor_local: true` on `flank_face_3x32*`, cutting 12 km median `|dz|` `148.8 -> 16.4 m` and `sigma` `±2479 -> ±70 m`, and `environment_feeds.py` / `tools/fetch_environment.py` (`D-299`, `sonar-mhu8` closed) ingest public `WOA23` / `Argo` / `CMEMS` feeds via `resolve_ssp_ladder` `cast -> forecast -> woa23` and smooth `exp(-dz/decay_m)` `cast_anchor_local` live AUV dive CTD blending; shipped `temperate_climatology.yaml` stays flagged `unconfirmed` until site deployment `sonar-971n`**); two rows in shallow water give a wide sigma at 1 km (`sonar-d91`); the ship's depth at 12 km with three rows reads 8 to 35 m for a true 4 m (ambiguous elevation, D-160) | `sonar-971n`, `sonar-d91`; `sonar-4e2h`, `sonar-1l0m`, `sonar-ehf2`, D-299, `sonar-mhu8` closed |
| **Two-row parity on `flank_face_2row_shallow` without `elevation` (fixed in D-270)** | At D-264 C++ reported 2 detections and Python 1 because `chain.cpp` took `pos[n - 1] - pos[0]` across stacked rows (tilting `across` out of the horizontal plane); **fixed in D-270 (`c86c0d0e`, `sonar-hygi`)** via `array_axes` principal horizontal axes in `chain.cpp` and `doppler.cpp`, with parity tests in `test_live_cpp.py` and `test_doppler_tone_lobes.py` | `sonar-hygi` closed |
| The short-range mode (opt-in, D-265; fixed in D-269, D-271, D-281 & D-291) | a sonar `short_range` block (`sonar.ping_schedule`; straight runs only) with per-pulse detector planning, wired into `buildspec.py` (`short_range.pulse_s`, `max_range_m`, `every`, `blanking_after_s`) and `flank_face_3x32*` (`enabled: false` until wet-end recovery `Q74` is measured). **Streaming wired in D-291 (`Q13`, `sonar-ybfw`):** `FlankBoardEmulator`, `PingAssembler` / `PingAssemblerCpp`, `BoardMerger` / `BoardMergerCpp`, `FrameStream` / `FrameReceiver`, and `sonar_live --udp` stream mixed-window real-passband `short_range` schedules via `FLAG_TEMPLATE = 0x01` and `template_id` (byte 46 of `GSFB`), while opt-in `short_range.cross_ping` / `pings.cross_ping` simulates cross-ping echoes and boundary reverberation (`+0.077 dB` max rise on `shelf_100m_sand`). Still awaiting vendor hardware confirmation (`Q73–Q75`) before flipping `enabled: true` | `sonar-ybfw` (hardware `Q73–Q75` only); `sonar-qsna`, `sonar-2fm5` closed |
| Device round trip (fixed in D-292) | **Fixed (`sonar-1m4` closed):** plain `LiveChain` (`Backend::Cuda`, `beamformer: backprojection`, `cell_statistic: multiscale`) now keeps the fine power map device-resident (`backprojection_power_cuda_resident` -> `multiscale_cells_cuda_resident`) and downloads only bearing rows containing flagged detections (`download_flagged_fine_rows`) | `sonar-1m4` closed |
| Stage key=value readers | the `tonal_`, `multipath_depth_` and `coverage_` key=value readers do not refuse an unknown key (D-177, "not covered") | D-177 |

### Known limits around the chain

| Limit | Detail | Issue |
| --- | --- | --- |
| Sensor Bridge loopback | **Updated in D-291 (`sonar-sjvq`, `sonar-4zx`, `sonar-6rs` closed):** `HsbLiveApp` (`python/gpusonar/sources/hsb.py`; there is no C++ `HsbSourceOp`) clamps `LinuxReceiverOp` `pages=min(queue_frames, 4096)` for 8- and 12-board Flank streams, `warm_chain` warms CUDA/cuFFT/OpenMP before opening board connections, opt-in `source.min_lead_s` warns and counts `pings_inside_lead` when a ping transmits inside the initial lead window, and `test_hsb.py` records `/sys/fs/cgroup/cpu.stat` `nr_throttled` deltas while keeping `D-153`'s `5.0 ms` unthrottled bound strict. Bare-metal host `rmem_max >= 31,326,208` and stock `RoceReceiverOp` still await physical NIC hardware (`D-189`) | `sonar-02c`, `sonar-3wd`, `sonar-e2u`, `sonar-l59`; `sonar-sjvq`, `sonar-4zx`, `sonar-6rs` closed |
| Per-board streams | **Updated in D-291 (`sonar-9a2` closed):** opt-in `source.boards.align_by_tx_mark` (`align: tx_mark`) aligns skewed per-board streams (`> 65..710 ms` `capture_start_ns` skew) sample-for-sample across Python `BoardMerger` and C++ `BoardMergerCpp`, and opt-in `source.clock_scale_range` scales `sample_rate` and `start_time` by `1 + ppm * 1e-6` (`< 0.03 m` residual range error at `6 km` under `+200 ppm` drift); default `capture_start` alignment and `clock_scale_range=False` remain unchanged | `sonar-9a2`, `sonar-pnyv` closed |
| Multipath in the FLS chain | **Updated in D-292 (`sonar-izys` closed):** opt-in `classify.multipath.walls` (planar wall mirror/mixed kinematics) and `classify.multipath.bed_static` (short-delay tilted-bed / surface bounce ghosts) reclassify `8` ghosts on `fls_120k_quay_multipath` and `20` ghosts on `pool_fls_p4_2v_walls` as `"multipath"` with exact `parent` IDs in both Python and C++ engines; off by default unless `walls` / `bed_static` are configured | `sonar-izys` closed |
| Link budget & `Coverage` | **Updated in D-294 (`sonar-6jca`, `sonar-b1p0` closed):** C++ `Coverage` (`libs/live/src/coverage.cpp`) now matches Python on water-column volume reverberation (`reverb_volume_db` and layered `{model: "volume"}` items within `< 0.25 dB`), opt-in K-distribution reverberation threshold inflation (`k_shape`, Abraham & Lyons 2002 Sommerfeld tail inversion: `+1.685 dB` at `nu = 10`, `+2.694 dB` at `nu = 5` at `Pfa = 1e-6`), and multi-threaded `workers` candidate own-depth evaluation, while `tools/flank_trade_study.py` adds opt-in `--plan-by {margin,reach}`. Doppler reverberation rejection (`D6`) and 3-D hull baffle patterns remain future options | `sonar-w2w3`; `sonar-6jca`, `sonar-b1p0`, `sonar-8fzu` closed |
| **The 12 km baseline is a 2 s hyperbolic sweep at 197 dB (`WaveformType::Hfm = 4`, `range_doppler: full`, and `cfar.hull_span_m: 100.0` default since D-293)** | `configs/sonars/flank_long_range.yaml` and `flank_face_{1,2,3}x32` transmit `type: hfm`, 4-6 kHz, 2 s, 197 dB (`schema 1.1.0`), with `range_doppler: full` (`off` opt-out) and **`cfar.hull_span_m: 100.0` (`hull_highlights: 5`) enabled by default on long-range builds (`window_range[1] >= 5000 m`, owner approval Q67, `sonar-2bjq` closed)**. Worse, first: point-target 50 % `P_d` thresholds rise `+0.073` to `+0.082 dB` (`flank_depth_planner.json` margins `-0.078` to `-0.073 dB`), targets within `100 m` on one beam merge, and the window opens at 1.5 km; better: resolved 100 m 5-highlight hulls gain `+2.1` to `+3.4 dB` (D-293; on the same echo the hull scale itself gains `+2.68 / +2.37 dB`, D-319; a `+2.8 dB` upper figure printed here before has no source on record) (`+9.48 dB` on 12 km `oblique`, `closing` `multipath -> mover`). `flank_face_3x32` and `_ss5` also switch `sound_speed.rung` to `pre_mission` (`anchor_local: true`, Q71/Q72, `sonar-971n`, with `configs/builds/profiles/temperate_climatology.yaml` flagged `unconfirmed` awaiting an operational site deployment; `environment_feeds.py` / `fetch_environment.py` provide public `WOA23`/`Argo`/`CMEMS` ingestion since `D-299`) and emit `nav.lever_arm_m` / `mount_rpy_deg` (`sonar-vjq` closed, with `omega x L` rotational velocity in `NavListener` / `NavigationCpp`, `sonar-0ca` closed) | `sonar-2bjq`, `sonar-0ca`, `sonar-vjq`, D-299, `sonar-mhu8` closed; `sonar-971n` (site selection) |
| FLK-3 `"met"` & Sea State 5 alternate (`D-293`, `D-360`) | **Since 2026-12-09 (the owner) FLK-3 reads `"partly met"`**: met on the constant-speed case; with real-site summer profiles the range is 33 to 251 m long at five of six sites before the profile-aware mapping, and two cases are misses (`docs/RESULTS.md`, "The 12 km ship over depth-varying water"; `docs/tasks/PROFILE_RANGE.md`; `tools/design_report.py --check` exits `1` on it). **Since D-360 (`sonar-cl0q` closed, L4 20,000-ping proof), `FLK-3` is `"met"` again (`tools/design_report.py --check` exits `0`, held by `test_design.py`):** D-328/D-329 had moved `FLK-3` to `"partly met"` when the measured false-alarm rate at the deep 12 km site exceeded `1e-3` a ping; `D-360` switched long-range builds to empirical heavy-tail calibration `cal_s350e7` + hull-CFAR `tail_span_m: 60.0` (`2` false detections in `20,000` target-free pings = `1.0e-4/ping`, Wilson `95 %` upper `3.6e-4 <= 1.0e-3`, holding `6/6` on all 12 km targets at SS3). `flank_face_3x32_ss5` (`4.0 s` `203.0 dB` analytic HFM, `unconfirmed` source: a vertical stack of two Neptune T170 rings since D-320, the side-by-side `2 x Massa TR-1075D` pair before) held `closing` `+1.22 dB` and `oblique` `+0.56 dB` at SS5 on one seed (D-293) and fails at seed 62 over five seeds (`21/30` and `19/30` pings, D-322, `docs/tasks/face3x40_deep12_eval.json`) | `sonar-bh5c`, `sonar-cl0q` closed |
| The chain's default `look` and the FLS (`D-292`, `D-303`) | **Updated in D-292 & D-303 (`sonar-w3fq`, `sonar-ya9s` closed, owner approvals Q64, Q65):** all eight FLS deployment files then shipped (`fls_120k`, `170k`, `300k`, `330k`, `400k`, `750k`, `l12_5d`, `p4_2v`; the ninth, `fls_330k_3d`, came with D-304) carry `look: boresight`, target-scaled `range_cell_m` / CFAR (`pool_fls_p4_2v` speckle detections `[127] -> [13]`, `0` derivation warnings across all 8 files), and default `classify.max_step_fraction: 0.65` cluster-hop guard (`rule: "hop"`), demoting the single-step stationary wake-patch hop on `fls_170k_traffic` (`2.54 m/s` on an `11 m` jump -> `uncertain`) identically in Python and C++; D-297's regenerated gallery still keeps `1` false mover there (`seed=42`, a wake hopping across intermediate clusters, D-316) | `sonar-w3fq`, `sonar-ya9s`, `sonar-r8nr` closed |
| **Two array options and the projector (D-320 to D-322)** | the **default** build stays `flank_face_3x32` (three rows of 32 at 0.15 m, 4.8 m rows, 96 channels, 12 boards, 235.9 Mbit/s); the **alternate** `flank_face_3x40` family (`_2ring`, `_4ring`, `_8k`, `_ss5`: three rows of 40 at 0.09 m, 3.6 m rows, 120 channels, 15 boards, 294.9 Mbit/s; `docs/tasks/face3x40_study.json`) is documented and tested beside it (the owner: "leave both options documented and tested so we dont have to run again"). Worse first, measured at 12 km at the deep site, sea state 3, five seeds (`docs/tasks/face3x40_deep12_eval.json`, `docs/tasks/FACE_3X40_STUDY.md`): with one T170 ring at 197 dB the 3 x 40 does not hold the resolved hulls (closing 19/30, oblique 20/30 pings; the 3 x 32: 27/30, 30/30); the 7-9 kHz mode at 197 dB fails; and the shipped 3 x 32 sea-state-5 alternate, "met" on one seed since D-293, fails the acceptance at seed 62 over five seeds (closing 21/30, oblique 19/30). Two rings (203 dB, 4-6 kHz) hold every target on every seed on the 3 x 40 (hulls +5.17 / +4.93 dB), four rings (210 dB, 5-8 kHz) too (+10.43 / +10.76 dB). The projector is the Neptune T170 free-flooded ring (D-320; its sheet via secondary): one ring at 197 dB on the baseline, a vertical stack of two at 203 dB on the sea-state-5 alternate, four at 210 dB on `flank_face_3x40_4ring`. By the sheet one ring gives 192.5 / 196.5 / 197.5 dB at 4 / 5 / 6 kHz and no level above 6 kHz is on record: the levels used are the owner's and unconfirmed; the baseline's 10.6 % duty is over the ring's 10 % rating. It sits at the bottom centre of the face, `[0, 0, 1.0]` m (D-321; the owner's statement, the exact offset unconfirmed): the simulated direct sound at the nearest hydrophone of the 3 x 32 is 208.7 dB re 1 uPa, +38.3 dB over full scale (`docs/design/direct_sound_study.json`), a point-source figure that overstates a vertical-axis ring by an amount not on record; overload recovery and preamp protection are open hardware questions. The superseded `2 x Massa TR-1075D` pair and the placeholder position `[4, 0, 0]` m are history. Software: one chain, one simulator and one record for both faces; only the sonar, `_clocks` and deployment files differ (generated by `tools/build_from_spec.py`); `tools/doppler_gpu_runs.sh` `deep12` takes opt-in `GPUSONAR_DOPPLER_DEEP12_BUILDS` / `_SEEDS`; `tools/face3x40_study.py` | `sonar-4yxg`, `sonar-qr88` |
| **A supplied profile's provenance (`sonar-gjtk`, D-324, D-325)** | `sound_speed.source`: `measured`, `climatology` or `none`; the face builds' climatology carries a climatological spread (6 / 7 / 7 / 7 / 4 m/s, ours, unconfirmed, not read from an atlas; refused under 3 m/s); the own-ship sound speed is checked against the profile (`svs_check`); a cast's sigma grows with range and with distance from the cast. Worse first: on the 12 sweep cases the median stated depth sigma goes 51.6 -> 97.4 m and four right "submerged" calls are lost with the three wrong ones (`docs/tasks/DEPTH_RANGE.md` DR.10, `docs/PHYSICS_NOTES.md` Sec. 46, `docs/CONFIGURATION.md`). Metal was not run; the 90-case depth grid was not run on the deployed chain; the 3 x 40 builds still carry the old cast sigma with no `source`. Code: `libs/live/src/environment.cpp` and `python/gpusonar/live.py` (both engines, held equal), keys `elevation.profile.supplied.{source, min_climatology_sigma_m_s, climatology_sigma_m_s, svs_check, svs_flag_sigmas, svs_fallback_sigmas}` (`docs/CONFIGURATION.md`); report `profile: {svs_check, svs_misfit_m_s, svs_misfit_sigma_m_s}`; timing stage `multipath_reason: profile_unanchored` | `sonar-gjtk` |
| **D-330 to D-337 (2026-12-04)** | Simulator: opt-in stage timers (`sim/stage_timer.py`, `GPUSONAR_SIM_TIMINGS=1`, `tools/sim_stage_timing.py`) and four record-preserving speed-ups, the echo/reverberation overlap on by default on CUDA, off on the host, off on Metal unless `GPUSONAR_SIM_OVERLAP=1` (`sim/overlap.py`, D-330); the HFM re-seed interval `synthesis.hfm_reseed_interval` (opt-in at D-335) in the host, CUDA and Metal kernels (default 8 on host and CUDA since D-338, 4 on Metal; Metal never compiled; D-335). Bellhop: bellhopcuda opt-in under bellhopcxx's rules (D-331); bellhopcxx `-1 -mem=1GB` by default (`BHC_DEFAULT_ARGS`, `GPUSONAR_BHC_ARGS` replaces it), Fortran `bellhop.exe` / `bellhop3d.exe` built by the CMake build into `python/gpusonar/_bin` (`SONAR_BUILD_BELLHOP`, `cmake/BellhopProgram.cmake`; `find_bellhop` looks at the variables, then there, then PATH; D-333); Nix default outputs with Bellhop, `gpusonar-core` without (D-334). The `refracted` tier (`sim/refraction.py`, `libs/sim/src/refraction.cpp`, both engines) and the imaging correction (section 5, D-332, D-337). The depth planner's continuous reach and own-depth rule (`depthplan.OWN_DEPTH_RULE`, `continuous_reach`, D-336). No live-chain default moved in D-330 to D-337 | D-330 to D-337 |
| **D-338 to D-378 (2026-12-04 to 2026-12-07)** | Simulator: HFM re-seed interval default 8 on host and CUDA, 4 on Metal (D-338); Mills-cross steered `20`/`5` deg beams (D-344, D-350); `z = 0` at the sea surface across all 132 scenarios (D-352); own curved-ray tracer `libs/sim/src/own_rays.cpp` + `sim/own_rays.py` default via `paths: own` across all 35 `eigenray` scenarios (`35/35` parity with Bellhop, D-355, D-361); `SPARC`-clean multi-caustic KMAH + $A_3/A_2$ duct regularisation in `refracted` (`0` `xfail`s, D-366); `196.6x` C++20 OpenMP `mesh_targets.cpp` & 2-stage zero-atomic CUDA/Metal synthesis (D-367); `WorldTexture` spatial K-clutter (D-371); 3-D relief/sediment/surface laws (D-374–D-376); sub-ping `PoseRingBuffer` maneuvering & 3-D Fermat ray-triad Doppler (D-377); C++20 `acoustic_laws.cpp` (D-378). Live chain, both engines: `cfar.noise_model: map` opt-in (D-339); `FLK-3` `"met"` via `cal_s350e7` + `tail_span_m: 60.0` (`1.0e-4/ping` over 20k pings, D-360); `imaging_profile: {mode: scene}` across all 23 backprojection deploy files on Host, CUDA (+ `cuda_graph`), and Metal* (`20–97x` cold-start `libs/live/src/imaging_profile.cpp`, D-353, D-359, D-362, D-370); `sweep_bank` 3-D demod & sidelobe/tone vetoes (D-369); SAS `nadir_blank_factor = 1.05` & `multipath_suppression: auto` (D-368); remote-box calibration tooling (D-372) | D-338 to D-378 |
| **Echo time to range through the record's profile (`sonar-iiql`, 2026-12-08)** | Both engines, one class (`libs/live/include/sonar/live/range_map.hpp`, bound as `core.LiveRangeMapper`): `chain.range_mapping: {mode: auto}` (default) maps each detection's one-speed range through the record's `environment.profile_depth` / `profile_speed` (first-arrival two-way time against horizontal range from the chain's own `RayFan`, with the bed; the profile's part only), `flat` keeps the record's one speed. A record without a profile, or with one of one speed, is processed bit for bit as before. The report line says `range_mapping`, `range_flat_m`, `range_mapping_sigma_m` where a profile was used. Where the map was imaged through a profile the table maps the travel time its curved path stands for. Method, limits and numbers: `docs/tasks/PROFILE_RANGE.md` | `sonar-iiql` |
| Tracks with the measured range rate | opt-in `tracker.range_rate` (D-258, both engines): a sequential scalar EKF update after the position update and one classifier rule (`mover_range_rate`); the oblique 12 km target's class flickers on alternating pings; `update_and_gate` tested on a made case only; the navigation accuracy (0.05 m/s) assumed | D-258 |
| Flank stream receive | a ping-index skip that also lost samples in the gap, and a real loss with jitter beyond half an interval, are still miscounted (D-177) | `sonar-thu` |
| Wire format | the sample word length is configuration on both ends (the block header has no field); the Holoscan report sink cannot split an over-long report and refuses it | STATUS item 35 |
| Motion estimation | lambda 2 is tuned on few scenes; `MotionOptions.bathymetry` also moves the DVL seabed; delays read 0.2 to 0.9 % below the model in every window; no along-track surge estimation; the CUDA delay path is slower than the host | `sonar-0bc`, `sonar-dix`, `sonar-oii`, `sonar-7k2`, `sonar-b6r` |
| Classes in the gallery scenes | glint movers in `fls_120k_rough_surface` and the FLS detection merge (off) remain (D-135, D-170); FLS slant range is read as horizontal (+h²/2R); a stray ping-1 detection near the winter-sand ship moves its speed | `sonar-mib`, `sonar-m1r`, `sonar-2o5` |
| The simulator's boundary reverberation Doppler, fixed; outputs made before the fix | `doppler: per_frequency` is the default (`D-251`), `doppler: centre` reproduces earlier records bit for bit, and `classify.max_step_fraction: 0.65` (`D-292`, `sonar-ya9s` closed) demotes two-cluster wake hops (`rule: "hop"`) | `sonar-ya9s` closed; `docs/PHYSICS_NOTES.md` 14.7 |
| A hyperbolic sweep through the chain | closed-form `transmit.waveform: {type: hfm}` (`WaveformType::Hfm = 4`, schema `1.1.0`, D-283; opt-in `{type: sampled, source: hfm}` from D-247 remains `WaveformType::Arbitrary` with its replica): on `WaveformType::Hfm`, `detect.sweep_range_doppler_factor` is `f_stop T / B` (`6 s` on the 2 s 4-6 kHz sweep, `12 s` on `flank_face_3x32_ss5`'s 4 s sweep) and `range_doppler` defaults to `full` (`off` opt-out); the sweep bank still refuses HFM (`plan_doppler` takes a linear sweep only) | `sonar-7h6q`, `sonar-o6tv` (closed) |
| Propagation, swath cross-slope warning, layered/elastic seafloor & sub-critical reflection phase (`D-272`, `D-294`, `D-300`, `D-374`–`D-376`) | the shipped tiers run our C++20/NumPy `own_rays` tracer across all 35 `eigenray` scenes (`D-361`; opt-in TL fields, Gaussian beams, source pattern and n2-linear / spline / PCHIP profiles since sonar-pygu, `docs/tasks/OWN_TRACER_CAPABILITIES.md`), plus opt-in `eigenray3d` (Bellhop3D, now supporting `batched_eigenrays` 3-D relief reverberation since `D-374`). **Updated in D-294, D-300 & D-374–D-376 (`sonar-cu1g`, `sonar-3k1`, `sonar-hpzg` closed; 9 more Bucket 3 items code-complete through D-376):** `reverb_relief.cross_slope_report` evaluates lateral slope across the `-3 dB` horizontal beam swath (`flank_canyon_3d` `+6.16 dB` warns `flagged = True`, `flank_ridge_3d` `-0.20 dB` `flagged = False`), `layered_reflection` & `.brc` (`Bottom Opt 'F'`/`'F~'`) model N-layer fluid-sediment beds (`2.1e-6` vs `bounce.exe`), `SedimentProvider` + `CRUST1.0` basement rows model elastic P/SV transmission (`< 1e-13`), and `D-374`–`D-376` complete 3-D relief reverberation, anisotropic sediment volume / sub-critical patch decorrelation, and `68–750 kHz` `capillary_spectral` / Dahl `W12` / steep-curvature surface physics (`3` remaining acoustic/3-D items in [`docs/FUTURE_WORK.md`](../FUTURE_WORK.md)) | `sonar-cu1g`, `sonar-3k1`, `sonar-hpzg`, `sonar-pup` (D-308) closed; `sonar-9b8`, `sonar-kal` open |

The record schema is at 1.1.0 (`docs/RECORD_FORMAT.md`, bumped from 1.0.0 in D-283 with owner approval to add `WaveformType::Hfm = 4`): changing it is on the
stop-and-ask list (section 9).

## 2. Architecture

### Layers

| Layer | Language | Where | What it holds |
| --- | --- | --- | --- |
| Record and file | C++20 | `libs/core`, `libs/io` | the ping record (`record.hpp`), zero-copy DMLC `DLPack` v1.0 ABI (`dlpack_abi.hpp`), `cuda_graph.hpp` (`CudaGraphRunner`), 48-bit `ds_float.hpp`, the HDF5 container (`record_file.hpp`), the validator |
| Kernels | C++20, compiled for the host (OpenMP), CUDA (`.cu`), and Apple Metal 3 (`.metal`/`.mm`) | `libs/sim`, `libs/dsp`, `libs/recon`, `libs/detect`, parts of `libs/live`, `libs/motion` | echo synthesis, reverberation, baseband and pulse compression, backprojection, CFAR, beamformers, the detector's statistic, Doppler banks, sparse Bayesian bearings, delay estimation |
| Live library | C++20 | `libs/live` | the long-range chain end to end with no Python: stream assembly, navigation, decimation, synchronisation, map, detector, elevation and depth, tracker, classifier, report |
| Programs | C++ | `apps/sonar_live.cpp`, `apps/sonar_live_holoscan.cpp` | `build/bin/sonar_live` (what goes on a vehicle), `build/bin/sonar_live_holoscan` |
| Bindings | pybind11 | `python/bindings/` | one module `gpusonar._gpusonar` (imported as `core`) |
| Python package | Python, NumPy | `python/gpusonar/` | the simulator's scene and physics models, sources, batch pipeline, the Python engine of the live chain, SAS motion glue, configuration, build specs |
| Tools | Python, bash | `tools/` | command-line programs, studies, generators, the GPU job script |

C++ against Python is decision A-02 and D-34 (`docs/DECISIONS.md`); one kernel source for host and
GPU backends is A-03, D-122 and D-296 (`docs/METAL.md`). Stages ported to C++ keep their NumPy versions as references, and
NumPy keeps the random numbers (D-61).

### Data flow

Everything between stages is a ping record: the samples of one transmit with the array
geometry, pose, waveform and time (`docs/RECORD_FORMAT.md`). Simulated and real data are the
same thing from the first stage on.

```mermaid
flowchart LR
  subgraph Sources
    SIM["simulator<br/>sim/simulator.py<br/>run_scenario"]
    H5["container .h5 or a tap<br/>sources/container.py, taps.py"]
    WAV["WAV + sidecar, or a watched directory<br/>sources/wav.py, wav_watch.py"]
    UDP["board blocks over UDP<br/>sources/flank_stream.py<br/>libs/live udp_source"]
    HSB["Holoscan Sensor Bridge frames<br/>sources/hsb.py"]
    OTH["PICMUS, NVIDIA ultrasound reference<br/>sources/picmus.py, nvus_scanner.py"]
  end
  REC(["ping record<br/>libs/core record.hpp"])
  SIM --> REC
  H5 --> REC
  WAV --> REC
  UDP --> REC
  HSB --> REC
  OTH --> REC
  BP{{"the backprojection kernel<br/>libs/recon backproject_kernel.hpp"}}
  REC --> PREP["prepare: baseband, pulse compression<br/>libs/dsp"]
  PREP --> COND["whiten, TVG, median TVG<br/>libs/dsp conditioning"]
  COND --> MOT["motion estimation, SAS only<br/>motion.py, libs/motion"]
  PREP --> BP
  COND --> BP
  MOT --> BP
  BP --> FLS["FLS fan image<br/>recon/fls.py"]
  BP --> SAS["SAS image, volume<br/>recon/sas.py, volume.py"]
  BP --> MAP["range x bearing map<br/>flank.py, libs/live chain.cpp"]
  MAP --> DET["detector"] --> EL["elevation, depth"] --> TRK["tracker"] --> CLS["classifier, echo grouping"] --> REP["report: JSON line, file and UDP"]
  FLS --> OUT["GeoTIFF, figures<br/>output.py"]
  SAS --> OUT
```

Three callers hold the stages together, and nothing else holds processing logic
(`docs/ARCHITECTURE.md`):

| Caller | For | File |
| --- | --- | --- |
| `pipeline.run(config)` | a batch chain from a YAML file: imaging | `python/gpusonar/pipeline.py`, `tools/sonar_run.py`, `configs/chains/` |
| `live.LiveChain` and `live::LiveChain` | one ping at a time: the long-range arrays | `python/gpusonar/live.py`, `libs/live/src/chain.cpp` |
| Holoscan operators | the same functions as operators | `python/gpusonar/holoscan_ops.py`, `libs/holoscan_ops/` |

The existing data-flow drawing. Look at the violet band: a tap after any stage is a container
file and therefore a source.

![Data flow](../architecture/dataflow.png)

### The one backprojection kernel

`libs/recon/include/sonar/recon/backproject_kernel.hpp` is the primary delay-and-sum formulation
(mirrored in 48-bit `ds_float` Metal Shading Language 3.0 in `libs/recon/src/backproject_metal.metal`).
It is compiled for the host in `libs/recon/src/backproject.cpp`, for CUDA in `backproject_cuda.cu`,
and for Apple Metal in `backproject_metal.mm`, and reached from Python as `core.backproject(backend=)`.

| Product | Caller of the kernel |
| --- | --- |
| FLS fan image | `recon.fan_image` (`python/gpusonar/recon/fls.py`) |
| Mills-cross FLS narrow mode (opt-in, `sonar-v3at`): one fan per ping of a steer cycle, elevation per pixel | `recon.mills_cross.cycle_images`, `narrow_elevation`, `combine_steers`, `launch_depth` (`python/gpusonar/recon/mills_cross.py`) |
| SAS stripmap and rail image | `recon.sas_image` (`recon/sas.py`), with ray culling (D-09) and the tabulated trajectory (D-07) |
| 3-D near-field volume | `recon/volume.py` |
| The live chain's range x bearing map | `flank.backprojection_map` (Python engine), `live::range_bearing_power` (C++ engine); D-55 |
| Elevation at each detection (stacked rows) | `elevation.py`, `libs/live/src/elevation.cpp`: the whole array steered over elevation with the same kernel |

The far-field and MVDR beamformers (`libs/live/src/beamform.cpp`) are alternatives the chain
can select (`beamformer: farfield | mvdr`); the default is the kernel. The detector's sidelobe rule models the
conventional (rect-window for MVDR) beam. With `beamformer: mvdr` it also takes MVDR's own beams: the map keeps its
weights (`MvdrWeights`, `keep_weights`) and a flagged cell is put down to a stronger cell's sidelobes against the largest
response, over the sub-bands and the range blocks of the cell, of each beam to the stronger cell's bearing (and the
bearings next to it), where that exceeds the conventional envelope (`detect.py` `_adaptive_envelope`,
`libs/live/src/detector.cpp` `multiscale_group`'s `BearingResponse`; not with a Doppler bank of several hypotheses).
The beamformer itself blends its sub-bands (`mvdr_subband_weights`), loads at least 10 times each sub-band's noise floor,
and limits each beam's noise gain to 3 dB above the conventional beam's (`mvdr_wng_limit`, against signal self-nulling;
`sonar-gw0o`). Held by `tests/python/test_beamform_cpp.py`.

The kernel's options that change the travel time (`BpOptions`, `libs/recon/include/sonar/recon/backproject.hpp`), all
off by default: `refraction` (a flat water-sediment interface, D-23; Newton per path and element in double) and, since
`sonar-xp9i` phase 2 (2026-12-04), `profile` with a `BpProfileTable`: travel times through a depth-only sound-speed
profile, each leg hypot / c_ref in double plus an excess interpolated from tables of the earliest boundary-free path
(built on the host by `python/gpusonar/recon/profile.py` from `libs/sim/src/refraction.cpp`), the receive leg's
direction the curved one so the element differentials keep D-06's float32 form. Host and CUDA (the tables uploaded per
call). At D-332 CUDA graphs and Metal refused it; since `sonar-cto5` (D-337): on Metal too (`ds_reference_delay_profile_core` in `ds_float.hpp`; written and host-checked only,
`docs/METAL.md`), with CUDA graphs (the tables in the session's work slab, refilled before each replay), and in the
3-D FLS volume (`fls3d.image_fls3d(sound_speed_profile=)`, `method="backproject"` only).
From Python: `core.backproject(..., refraction=<the table dict>)`, `recon.fan_image(sound_speed_profile=,
image_depth=)`, `recon.sas_image(sound_speed_profile=)`. Error bound and design: `docs/PHYSICS_NOTES.md` Sec. 47.9;
oracle `tests/python/reference_bp.py` (`profile`); tests `tests/python/test_recon_profile.py`,
`test_refraction_device.py` (host against CUDA).

### What has a CUDA build

Drawn from the tree by `tools/software_diagrams.py` (it fails if a `.cu` file under `libs/` is
not on the table, held by `tests/python/test_software_diagrams.py`). Look at the right-hand column:
thirteen CUDA translation units (`libs/live/src/doppler_cuda.cu`, D-242, added in `sonar-bbqr`; `libs/sim/src/mesh_cuda.cu` and `libs/sim/src/passive_cuda.cu`, `sonar-7n1z`; `libs/sim/src/conv_seabed_cuda.cu`, `sonar-lnnh`);
everything else is host code.

![Stage by backend at this tree](img/backends_head.png)

- `backend: auto` is the default everywhere and uses CUDA when the build has it and a device is
  present, else Apple Metal when present, else host OpenMP. `backend: cuda` (or `metal`) without a
  usable device is an error, never a fallback (D-147).
- The CPU path is complete: everything runs without a GPU.
- Zero-copy borrowed DMLC `DLPack` v1.0 (`Apache-2.0`, `confirmed`, `D-302`) views (`__dlpack__`, `__dlpack_device__`) expose `PingRecord.samples` (`SampleBuffer`), `BackprojectSession.samples_dlpack()`, and `LiveChain.fine_power_dlpack()` (`kDLCUDA` on resident GPU maps, `kDLCPU` on host, with deleter keepalive), and opt-in `cuda_graph: true` replays steady-state `CudaGraphRunner` (`cudaStreamBeginCapture` / `cudaGraphLaunch`) graphs on `BackprojectSession` and `LiveChain`.
- The architecture backend matrix `docs/architecture/backends.png` (`tools/architecture_diagrams.py`)
  shows how each stage is reached from Python across all 11 GPU-accelerated stage rows.

![Stage by backend, older drawing with a Where column](../architecture/backends.png)

### What has an Apple Metal build (`docs/METAL.md`)

Built on macOS when `-DSONAR_ENABLE_METAL=AUTO|ON` (`Backend::Metal`, `sonar-azds`; off on Linux,
where `test_metal.cpp` and `test_metal_backend.py` verify 48-bit `ds_float.hpp` precision, MSL 3.0
shader syntax, zero-`double` tokens, entry-point parity, and dispatch refusal contracts):

- **Core runtime & FFT (`libs/core/src/metal_runtime.mm`):** `MTLCopyAllDevices`, thread-safe PSO
  cache compiled with `MTLLanguageVersion3_0` + `MTLMathModeSafe` (`fastMathEnabled = NO`), zero-copy
  page-aligned `SharedMetalBuffer` (`MTLResourceStorageModeShared`) on unified memory, and Accelerate
  `vDSP` + Bluestein arbitrary-length FFTs.
- **Six Metal 3 shader modules:** `libs/sim/src/synth_metal.{metal,mm}`, `libs/sim/src/reverb_metal.{metal,mm}`,
  `libs/dsp/src/pulse_compression_metal.{metal,mm}`, `libs/recon/src/backproject_metal.{metal,mm}`,
  `libs/detect/src/cfar_metal.{metal,mm}`, and `libs/live/src/live_metal.{metal,mm}` (`multiscale_cells_metal`,
  `DetectorHullKernel`, `sweep_bank_metal`, `tone_bank_metal`, `farfield_metal`, `mvdr_metal`,
  `range_bearing_power_metal`, and `ds_float` SBL DOA). Native execution on an Apple Silicon Mac remains
  to be run (`unconfirmed` on hardware).

### Where Holoscan wraps the same code

| Operators | File | What they wrap |
| --- | --- | --- |
| `PingSourceOp`, `ConditionOp`, `FanImageOp`, `DetectOp`, `DisplayPrepOp`, `CollectOp`, `FanPipeline` | `python/gpusonar/holoscan_ops.py` | the Python stages (`recon.prepare`, `recon.fan_image`, `detect`) |
| `ReplaySourceOp`, `UdpSourceOp`, `RecordSinkOp`, `LiveChainOp`, `PassiveBearingsOp`, `ReportSinkOp` | `libs/holoscan_ops/include/sonar/holoscan_ops/operators.hpp` | shells around `libs/live` (D-59); built with `-DSONAR_BUILD_HOLOSCAN=ON` against Holoscan SDK 4.6 |
| Sensor Bridge receive application, `HsbStopOp`, `ReceiveStop`, `FrameReceiver` | `python/gpusonar/sources/hsb.py`, `tools/sonar_live_hsb.py` | Sensor Bridge's Linux receiver operator feeding `flank_stream.PingAssembler` and `LiveChain` (D-79, D-153, D-162, D-163, D-173) |

Notes on the SDK and what was and was not run: `docs/HOLOSCAN_NOTES.md`.

### The live chain and the deployment view

The existing drawing of the live chain. Look at the green boxes: the stages that take the
chain's `backend`. It is still correct for what it shows, with two omissions: its "CFAR" box
is the multiscale detector by default (D-93), and echo grouping (D-155) is inside "classify".

![The live chain with stacked rows, both engines, active and passive](../architecture/live_chain.png)

The deployment view of one build, drawn from its files. Look at the middle box: one program,
Python or C++, with the same two inputs (boards, navigation) and one output (report lines).

![Deployment view of a build](../architecture/deployment_build.png)

The older, typed deployment sketch (`../architecture/deployment.png`) carries numbers typed in
the generator (4 to 6 kHz, 197 dB, 32 hydrophones at 15 cm, four boards of eight inputs). They
agree with `configs/sonars/flank_long_range.yaml` (`array.pitch: 0.15`,
`transmit.source_level_db_rms: 197.0`) but are not read from it; use `deployment_build.png` and
[HARDWARE.md](HARDWARE.md) for hardware facts.

![Deployment sketch](../architecture/deployment.png)

The simulator-calibration method (section 6). Look at the three "simulate ... alone" boxes:
each contribution is simulated once and scaled.

![Calibrating the simulator](../architecture/sim_calibration.png)

The architecture pictures were corrected and redrawn when this set was merged (2026-11-24):
`backends.png` now shows the device builds of the beamformers, the motion delays, the reverberation
FFTs and the multiscale statistic (`tests/python/test_architecture.py` pins 10 CUDA rows);
`live_chain.png` shows the multiscale detector and echo grouping; `dataflow.png` includes Sensor
Bridge frames. Known left: `dataflow.png` still labels detection "detect (CFAR)", and
`deployment.png` draws a shared sync reference that `flank_long_range` does not have.

## 3. Repository map

| Directory | Key files | What they hold |
| --- | --- | --- |
| `libs/core` | `record.hpp`, `vec.hpp`, `waveform.hpp`, `allocator.hpp`, `platform.hpp`, `parallel.hpp`, `parallel_cuda.hpp`, `directivity.hpp`, `reflection.hpp`, `dlpack_abi.hpp`, `cuda_graph.hpp`, `ds_float.hpp` | the ping record, ASASIN Eq. 2 rotations, waveforms, the slab allocator (D-08), `Backend`, `cuda_compiled()` / `cuda_available()`, N-layer `(U, W)` & elastic reflection/transmission (`D-300`), zero-copy DMLC `DLPack` v1.0 & `CudaGraphRunner` (`D-302`), 48-bit Metal float (`D-296`) |
| `libs/io` | `record_file.hpp`, `validate.hpp` | the HDF5 container (A-01), the record validator |
| `libs/dsp` | `baseband.hpp`, `pulse_compression.hpp`, `conditioning.hpp`, `fft.hpp`, `dsp_cuda.cu` | conditioning: baseband, pulse compression (cuFFT on the device, D-42), whitening, TVG, DRC |
| `libs/recon` | `backproject_kernel.hpp`, `backproject.hpp`, `sinc_table.hpp`, `backproject_cuda.cu` | the backprojection kernel, culling, the position lookup |
| `libs/sim` | `synth_kernel.hpp`, `paths.hpp`, `penetration.cpp`, `reverb.hpp`, `reverb_batched.hpp`, `reverb_kernel.hpp` | echo synthesis (D-51, D-81, D-83), eigenray & elastic-sediment providers (`D-300`), the reverberation generator |
| `libs/detect` | `cfar.hpp`, `cfar_kernel.hpp`, `statistic.hpp` | cell-averaging CFAR, `cfar_window` (D-98), the statistics the multiscale detector is built on |
| `libs/live` | `chain.hpp` (`ChainOptions`, `Report`, `LiveChain`, `PassiveChain`), `options.cpp` (key=value), `derive.hpp`, `detector.hpp`, `detections.hpp` (tracker, classifier), `elevation.hpp`, `environment.hpp` (sound-speed ladder), `decimate.hpp`, `sync.hpp`, `udp_source.hpp` (assembler, navigation), `board_merge.hpp` (per-board streams, clock estimate), `doppler.hpp` (the sweep's Doppler bank: plan, fold, `bank_threshold_db`, D-232; the CFAR combiner `fold_normalised`, `normalised_map`, and the tone path `plan_tone`, `tone_stage`, `sweep_only_replica`, `merge_tone`, D-237), `doppler_batched.hpp` with `src/doppler_batched.cpp` and `src/doppler_cuda.cu` (D-242: the bank and the tone bank as kernels over an executor, `sweep_bank_batched`, `sweep_bank_bytes`, `sweep_bank_batch`, called from `sweep_bank_stage` in `src/chain.cpp`; on CPU threads or the device), `doa.hpp`, `sbl_kernel.hpp`, `beamform.hpp`, `raytrace.hpp`, `multipath_depth.hpp`, `coverage.hpp`, `tonal.hpp`, `calibrate.hpp` | the long-range live chain in C++ |
| `libs/motion` | `dpc_solver.hpp`, `delay_estimation.hpp`, `delay_kernel.hpp`, `delay_cuda.cu` | the Ceres solve of ASASIN Eq. 8 (D-30) and delay estimation (D-148). Built only with a Ceres without SuiteSparse |
| `libs/holoscan_ops` | `operators.hpp`, `operators.cpp` | C++ Holoscan operators around `libs/live` |
| `apps` | `sonar_live.cpp`, `sonar_live_holoscan.cpp` | the standalone program and the Holoscan application |
| `python/bindings` | `module.cpp`, `bind_core.cpp`, `bind_live.cpp`, `bind_detect.cpp`, `bind_beamform.cpp`, `bind_recon.cpp`, `bind_sim.cpp`, `bind_simcpp.cpp`, `bind_motion.cpp`, `bind_refraction.cpp`, `bind_tonal.cpp`, `vec_caster.hpp` | pybind11; `bind_core.cpp` exposes `PingRecord` & `DLPack` (`D-302`); `bind_live.cpp` holds `LiveChainCpp`, `PingAssemblerCpp`, `NavigationCpp`, `live_derive`, `live_detector_plan`, `live_options_from_text` |
| `python/gpusonar` | `live.py`, `detect.py`, `classify.py`, `elevation.py`, `flank.py`, `sync.py`, `multipath_depth.py`, `coverage.py`, `tonal.py`, `raytrace.py`, `doppler.py` (the Python engine's part of the Doppler bank, D-232; since D-237 `NormalisedFold`, `tone_stage` (calls the C++ function), `merge_tone`, `tone_from_sonar`) | the Python engine of the live chain and its stages |
| | `pipeline.py`, `taps.py`, `output.py`, `processing.py`, `metrics.py`, `motion.py`, `calibrate.py` | the batch chain, taps, GeoTIFF output, SAS motion estimation, array calibration |
| | `config.py`, `sonar.py`, `environment.py`, `environment_feeds.py`, `buildspec.py`, `hardware.py`, `navadapter.py`, `target_classes.py` | configuration loading, the sonar model, the one environment per site (D-100), public `WOA23`/`GEBCO`/`Argo`/`CRUST1.0` & `cast_anchor_local` feeds (`D-299`), build specs (D-127), the navigation adapter |
| | `transmit_beams.py` | a Mills cross's vertical transmit line: `transmit.line`, `transmit.beams`, `transmit.schedule` parsed and checked, the beam of each ping (`SonarModel.make_record`), its block in `metadata.extra_json`, the steered line's cone pattern (NumPy mirror of `core/directivity.hpp` `line_directivity`) (`sonar-v3at`) |
| | `sonar_equation.py`, `lloyd.py`, `depthplan.py`, `acoustics.py`, `simcal.py`, `benchmarks.py` | link budget, surface image, depth plan, medium properties, simulator calibration, PICMUS evaluation |
| `python/gpusonar/recon` | `fls.py`, `sas.py`, `volume.py`, `gain.py`, `multigpu.py` | imaging on the kernel; the gain law derived from the record (D-91) |
| `python/gpusonar/sim` | `simulator.py`, `scene.py`, `targets.py`, `mesh_targets.py`, `propagation.py`, `penetration.py`, `bellhop.py`, `bellhop3d.py`, `reverb.py`, `reverb_bistatic.py`, `reverb_relief.py`, `reverb_specular.py`, `bottom.py`, `surface.py`, `timespread.py`, `noise.py`, `noise_fit.py`, `receiver.py`, `sources.py`, `waveform.py`, `basin.py`, `bathymetry.py`, `passive.py`, `channel_replay.py`, `channel_sounding.py`, `sediment_fit.py`, `engine.py`, `parallel_normal.py` | the simulator (section 6) |
| `python/gpusonar/sources` | `base.py`, `container.py`, `wav.py`, `wav_watch.py`, `flank_stream.py`, `board_merge.py` (per-board streams, clock estimate), `hsb.py`, `picmus.py`, `nvus.py`, `nvus_scanner.py` | sources; each yields ping records |
| `configs` | `sonars/`, `scenarios/`, `environments/`, `deploy/`, `builds/` (with `modules/`, `environments/`, `targets/`), `chains/`, `nav/`, `sediments.yaml` | all configuration (section 7) |
| `tools` | section 8 | programs, studies, generators |
| `python/gpusonar/viz` | `trace.py` (the scene trace, `build_trace`, `static_trace`), `page2d.py` (the 2-D page, matplotlib), `page3d.py` and `page3d_template.html` (the 3-D page), `scene3d.py` (Bellhop3D's rays re-shot in ray mode), `audio.py` (`listen_plan`, `to_audio`, `write_ping_audio`), `arrivals.py` (one arrival alone), `beams.py`, `catalogue.py` (families, the ping a page shows), `index.py`, `chain.py` (since D-253: the live chain's view from its report line and opt-in taps, `look_toward_boresight`) | the visualization (D-248, D-253; `docs/tasks/VISUALIZATION.md`). It reads a scenario, runs the simulator (or reads cached traces) and its providers, and writes pictures, pages and sound; **it changes nothing in the simulator, the chain or the record**: its only hooks are the read-only taps `reverberation_start` and `reverberation_item_<i>` in `simulate_ping`'s item loop, captured only with `taps.sim_capture(per_item=True)` (records bit-identical off and on). Imported by no chain or simulator module |
| `tests/cpp`, `tests/python` | [TESTS.md](TESTS.md) | GoogleTest and pytest |
| `third_party` | `patches/hsb-2.7.0-emulator-udp-socket.patch`, `patches/holoscan-ultrasound-imaging-24d405e-long-window.patch`, `pocketfft/`, `three/` (three.js 0.170.0, MIT, `three.module.min.js` of 691,648 bytes unmodified, its `LICENSE` and a README with the SHA-256; D-248) | opt-in patches to outside code (D-45, D-79); the host FFT; three.js, embedded only into the generated 3-D pages by `viz/page3d.py` (the only file that names it), never imported by the suite, approved by the owner and taken from the npm registry (`docs/OPEN_SOURCE.md` 2g, 3.14) |
| `docs` | `STATUS.md`, `DECISIONS.md`, `RESULTS.md`, `CONFIGURATION.md`, `DEPLOYMENT.md`, `RECORD_FORMAT.md`, `ARCHITECTURE.md`, `PHYSICS_NOTES.md`, `PAPER_NOTES.md`, `REFERENCES.md`, `OPEN_SOURCE.md` | the authority order is code and configs, then DECISIONS (later entries amend earlier), then STATUS, then RESULTS |
| `trajectory_classifier` | | an unrelated package in the same repository; the root `CLAUDE.md` describes it, not this suite |

### Build

```bash
# CPU build with tests and the Python module (the root README.md, "Build and test")
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSONAR_ENABLE_CUDA=OFF
cmake --build build -j2
PYTHONPATH=python python3 -c "import gpusonar"
```

| CMake option | Default | Meaning (`CMakeLists.txt`) |
| --- | --- | --- |
| `SONAR_ENABLE_CUDA` | `AUTO` | `AUTO`, `ON` or `OFF`: build the CUDA backend |
| `SONAR_BUILD_TESTS` | `ON` | the GoogleTest suites and the `pytest` ctest entry |
| `SONAR_BUILD_PYTHON` | `ON` | the pybind11 module, written into `python/gpusonar/` |
| `SONAR_BUILD_HOLOSCAN` | `OFF` | the C++ Holoscan operators and `sonar_live_holoscan`; needs the SDK's C++ package |
| `SONAR_CERES_DIR` | `/opt/ceres-nosuitesparse` | a Ceres built without SuiteSparse; without one motion estimation is not built and CMake prints `motion estimation OFF` |
| `SONAR_ALLOW_SUITESPARSE` | `OFF` | a Ceres that links SuiteSparse (GPL) is refused unless this is on: the owner's sign-off is required |

Requirements and the Ceres build command: the repository's root `README.md`, "Build and test". Programs land in
`build/bin/`.

## 4. The two live-chain engines

| | Python engine | C++ engine |
| --- | --- | --- |
| What | `gpusonar.live.LiveChain` with `chain.engine: python` (the default of `live.DEFAULTS`) | `libs/live` `LiveChain`; from Python `core.LiveChainCpp`, or `chain.engine: cpp`; the program `build/bin/sonar_live` |
| Stages | NumPy on top of the C++ kernels: `detect.py`, `classify.py`, `elevation.py`, `sync.py`, `flank.py` | `chain.cpp`, `detector.cpp`, `cluster.cpp`, `tracker.cpp`, `classify.cpp`, `elevation.cpp`, `sync.cpp`, `decimate.cpp`, `doa.cpp` |
| Why it exists | every stage callable on its own in NumPy; the reference each C++ stage is tested against; the simulator as a source | no Python at run time: what goes on a vehicle (D-58) |
| Only here | a tap after `sync` (taps `raw`, `prepare`, `beamform` and `report` are written with either engine; the opt-in chain taps `tracker`, `classifier` and `detector` exist in both, D-253, section 5.3) | sparse Bayesian bearings (`doa: sbl` puts the C++ chain behind the Python class), passive listening, the Holoscan C++ operators |

With `engine: cpp` or `doa: sbl`, `live.LiveChain` keeps navigation, recording, taps and the
report file and hands every other stage to one `core.LiveChainCpp` object
(`cpp_chain_options` builds its options).

**How parity is enforced.**

| Test file | What it compares |
| --- | --- |
| `tests/python/test_live_cpp.py` (57 tests) | clustering, tracker state, classes, echo grouping, synchronisation offsets, the assembler, whole reports of both engines and of the program; every option through the binding and through key=value text (`test_every_chain_option_round_trips_through_binding_and_text`) |
| `tests/python/test_detector.py` | the multiscale detector's thresholds, detections and range estimate on both engines |
| `tests/python/test_elevation.py`, `test_multipath_sigma.py`, `test_multipath_depth.py`, `test_refraction_rays.py`, `test_coverage.py`, `test_profile_ladder.py` | elevation, depth, rays, coverage and the sound-speed ladder on both engines |
| `tests/python/test_decimate.py`, `test_blanking.py`, `test_calibration_sync.py`, `test_beamform_cpp.py`, `test_nav_adapter.py`, `test_nav_lever_arm.py`, `test_hsb_receive.py`, `test_dict_keys.py`, `test_tonal.py` | the stages around the chain, each against its counterpart |
| `tests/cpp/test_live.cpp`, `test_detector.cpp`, `test_elevation.cpp`, `test_stage2.cpp`, `test_derive.cpp` | the library alone, on records built in the test |
| `tests/python/data/*.json` | frozen outputs both engines must reproduce ([TESTS.md](TESTS.md), goldens) |

**The rule.** A behaviour change is made in both engines, with a parity test that fails before
and passes after. The decisions from D-141 on record each chain change as made in both engines
("both engines" in D-141, D-155 to D-160, D-165, D-166, D-172, D-175, D-177, D-181). A change
that moves a default result goes to the owner with before and after numbers first (the working
method in [README.md](README.md)).

## 5. The live chain stage by stage

Defaults are those of `python/gpusonar/live.py` `DEFAULTS` and `libs/live` `ChainOptions`
(`chain.hpp`); the two are the same and `tests/python/test_live_cpp.py` holds them together.
A deployment file's `chain:` section is merged over `DEFAULTS`; anything left out keeps its
default. "Derived" means the value is left `None` (Python) or NaN (C++) and resolved from the
first ping by `libs/live/include/sonar/live/derive.hpp`: the larger of a standing value
(`Standing`) and a floor that follows from the sonar. `LiveChain.resolved` and the programs'
first lines say what was used. "—" in the Decision column means no decision entry records
the value: the comment at the symbol is the record.

Every key, its `sonar_live` option name and its unit: `docs/CONFIGURATION.md`, "Every
`sonar_live` key of the chain".

```mermaid
flowchart LR
  A["source<br/>blocks, replay, simulator"] --> N["navigation intake<br/>pose into the record"] --> R["record raw ping<br/>.h5"]
  R --> D["decimate first<br/>(opt-in)"] --> S["synchronise boards<br/>(with several)"] --> B["blank<br/>(opt-in)"] --> P["prepare<br/>baseband, compress"]
  P --> M["map per row,<br/>powers added"] --> X["multiscale detector"] --> E["elevation, depth<br/>(stacked rows)"] --> T["tracker"] --> C["classify,<br/>group echoes"] --> O["report"]
```

Order as in `LiveChain.process` (`live.py`) and `LiveChain::process` (`chain.cpp`).

### 5.1 Source

Selected by the deployment file's `source:` section (`type`), or by `--replay`, `--scenario`,
`--emulate` of `tools/sonar_live.py`. Output: ping records in transmit order.

| Key | Default | Unit | Decision | Notes, alternatives |
| --- | --- | --- | --- | --- |
| `source.type` | none; `flank_udp` in every file of `configs/deploy/` | | — | registered types: `container`, `wav`, `wav_watch`, `flank_udp`, `picmus`, `nvus_scanner` (`sources/base.py` `make_source`); `scenario` and `tap` are handled by `pipeline.py` and the tools |
| `source.sonar` | none | | — | the sonar file that gives array, band, sampling and window |
| `source.port`, `source.host` | none (5700 in `flank_vehicle.yaml`), `0.0.0.0` | | — | `bind` for `sonar_live` |
| `source.timeout` | 30.0 (`StreamOptions::idle_seconds`) | s | — | the program ends after this long without a block; 0: never |
| `source.sound_speed` | absent, None or 0: the sonar file's nominal speed | m/s | D-183 | the speed at which `receive.window.range` becomes the window's first sample and length, in every receiver (`--export-template` writes it into the C++ program's template; `--emulate` sets it to the scenario's). It is also the record's speed until navigation or `chain.sound_speed` replaces it (`sonar-qei`) |
| `source.sample_bytes` | 3 (`StreamOptions::sample_bytes`; `flank_stream.SAMPLE_BYTES`) | bytes | D-131 | 2, 3 or 4. The block header does not carry it: both ends are configured alike. An unconfirmed hardware fact ([HARDWARE.md](HARDWARE.md)) |
| `source.buffer_bytes` | 0: the larger of 8 MB and half a second of the stream | bytes | — | `derive.hpp` `kStreamBufferSeconds` |
| `source.queue_mb` | 1024 | MB | — | blocks waiting for the chain; beyond it arriving blocks are dropped and counted |
| reorder grace | `REORDER_BLOCKS = 2` (`flank_stream.py`; C++ `PingAssembler`) | blocks | D-161 | blocks are placed by their sample counter; a hole is given up 2 blocks after it. Constructor argument `reorder_blocks`, not a deployment key |
| held bytes | `MAX_HELD_BYTES = 64 MiB` | bytes | D-161 | rows held behind holes on the decimating path |
| lost-ping count | a ping-index jump counts lost pings only with missing samples between the transmits | | D-161, D-177 | counters `frames_lost`, `frames_late`, `frames_repeated`, `dropped_pings`, `pings_discarded_at_stop` |
| `source.boards` (`stream_boards`) | absent: one whole-array stream | | D-184 | one stream per board, merged before the assembler (`sources/board_merge.py` `BoardMerger`, `libs/live` `board_merge.hpp`): `channels` (map; default the sonar file's `receive.boards`), `reference` (first), `missing` (`drop`), `wait_s` (0.05 s), `clock_ppm` (per board, 0). Per-board statistics. Boards aligned by capture start (they must agree to about 0.8 ms) and rate. Every receiver merges (the Python source, the program with and without `--listen`, the Holoscan source operator, `sonar_live_hsb.py receive`; sonar-bwu); `tools/board_merge.py` relays for a receiver elsewhere |
| `source.clock_ppm` (`stream_clock_ppm`) | 0: capture start + tx / fs, as before | ppm | D-185 | the board clock's rate error: `transmit.time_ns` = capture start + tx / (fs (1 + ppm 1e-6)). Unconfirmed until measured |
| `source.clock` (`stream_clock_estimate`) | absent: no estimate | | D-185 | the rate from arrival times (`ClockEstimator`: earliest arrival per `bin_s` 1 s, least squares over `window_s` 600 s), reported; `discipline` (false) stamps with it once `min_span_s` 300 s and `max_sigma_ppm` 0.5 are met |

Through Sensor Bridge (`tools/sonar_live_hsb.py`, `sources/hsb.py`):

| Option | Default | Unit | Decision | Notes |
| --- | --- | --- | --- | --- |
| `receive --chain-omp-threads N` | not set: OpenMP's own count | threads | D-162, D-173 | sets OpenMP's count on the thread that runs the chain. The loopback tests pass half of min(affinity, cgroup CPU quota) (`hsb.usable_cpus`) |
| `receive --idle` | 15.0 | s | D-163 | stop after this long without a frame, whatever was lost; exit status 3 when fewer pings were reported than asked |
| `receive --find-timeout` | 30.0 | s | D-173 | how long to wait for the board; `serve --scenario` simulates every ping before announcing it |
| `receive --queue` | 4 s of the stream (640 frames of 400 samples at 64 kHz, 1024 at 102.4 kHz; with `source.boards`, 4 s of all boards' frames) | frames | D-187 | 256 frames before; the receiver operator drops the oldest beyond it. A longer queue loses more frames at start-up (D-187) |
| `receive --receiver-core`, `--socket-buffer` | not set: Sensor Bridge's own | core, bytes | D-162, D-189 | where its receiver thread runs; the data socket's buffer (the kernel doubles it, up to twice `rmem_max`) |
| `receive` with `source.boards` | | | D-200 | every frame is one board's block; `receive` merges before the assembler (`hsb.FrameReceiver(boards=...)`); statistics add `boards`. `serve --per-board` sends such frames |
| `damaged_frames` (statistic) | the frame numbers of the first 16 frames counted in `frames_damaged` | | D-188 | a damaged frame without a frame number is counted, not listed |
| `--frame-samples` | 400 (`hsb.FRAME_SAMPLES`) | samples | — | the same on both sides |
| `serve --pace` | 1.0 | x real time | D-153 | |
| `serve --catch-up` | `spread` | | D-151 | `burst`: the behaviour before |
| `serve --hold` | 0.0 | s | D-163 | keeps the emulated board up after its linger |

### 5.2 Navigation intake

`live.NavListener` (Python) and `live::Navigation` (`udp_source.hpp`, C++): JSON datagrams,
one fix each, interpolated to each ping's transmit time and written into the record (pose,
attitude history, depth and Doppler-log samples, sound speed, water depth). Replay applies no
navigation: the recording already carries it. Vendor streams are turned into these datagrams
by `tools/nav_adapter.py` (`navadapter.py`, `configs/nav/`).

| Key | Default | Unit | Decision | Notes |
| --- | --- | --- | --- | --- |
| `nav.port`, `nav.host` | none, `0.0.0.0` | | — | 5702 in `flank_vehicle.yaml` |
| `nav.static` | none | | — | a fixed pose for a bench or a moored array; at rest unless it says otherwise |
| `nav.lever_arm_m` | `[0, 0, 0]` | m, the unit's body axes (forward, starboard, down) | D-167 | the array's reference point from the navigation unit's. **Unconfirmed until surveyed.** `nav_lever_arm_m` for `sonar_live` |
| `nav.mount_rpy_deg` | `[0, 0, 0]` | degrees, ASASIN Eq. 2 order | D-167 | the array's axes against the unit's. Unconfirmed until surveyed |
| `nav.keep_s` | 120.0 | s | — | fixes kept: a ping is processed after its window closes |
| `nav.history_margin_s` | 2.0 | s | — | attitude history either side of the receive window |
| `nav.surface_z` | 0.0 | m | — | z of the sea surface in the navigation's frame |
| `nav.profile_step_m` | 0.5 | m | D-129 | depth step between (depth, sound speed) samples kept for the ladder |
| `nav.water_depth` | `{source: datagram}` (`live.WATER_DEPTH_DEFAULTS`) | | D-129 | `source: altitude`: depth + Doppler-log altitude, held `hold_s` 60 s without bottom lock, sigma growing by `hold_sigma_m_per_m` 0.05 per metre travelled (an assumption); `altitude_sigma_m`, `depth_sigma_m` 0.0 are datasheet values, unconfirmed |

Counters on the report line: `pings_without_nav` (always), `pings_without_velocity` (D-158;
only once above 0), `pings_without_time` (D-175; only once above 0).

### 5.3 Recording

Always first, before anything touches the samples: `output.recording` (a container file,
`core.RecordWriter`; `--recording` for `sonar_live`). The recording holds the raw ping with
its pose and replays through the same chain to the same reports
(`tests/python/test_live.py`). With `source.decimate` the receiver decimates as blocks arrive
and the recording holds decimated pings (`decimate_streaming=1`). Taps
(`output.taps: {dir, pings}`) write every stage of the first pings (`taps.py`; D-54). No
settings beyond the paths. Since D-253 the opt-in chain taps of what exists only inside the chain,
`taps={"chain": ["tracker", "classifier", "detector"]}` on `live.LiveChain` (each ping's in
`LiveChain.chain_taps`) and `LiveChainCpp.set_taps` / `tap` behind the same names in C++: **default off,
read only**; report lines bit-identical to a build of `67d962b` with taps off and on (12 of 12 hashes); the
engines' taps equal at 1e-5 (`test_live_cpp.py::test_the_two_chains_taps_are_equal`); cost within noise; no
report-line or record field. `tracker` (`detect.TRACKER_TAP`): the tracks entering the update, every gated
(track, detection) pair with d², cost, prediction and innovation covariance, what each track took, births,
confirmations, misses and drops with their reason, every track's state and covariance after; `classifier`
(`classify.CLASS_EVIDENCE`): per reported track the numbers the rules compared and the first rule that gave
the kind, then what changed it; `detector`: the multiscale detector's background per cell and its plan. Read
by `viz/chain.py` (`tools/scenario_view.py --chain`).

### 5.4 Decimate, synchronise, blank

Output: one record of complex baseband (after `prepare`), boards aligned, reference inputs
dropped when dedicated.

| Key | Default | Unit | Decision | Notes |
| --- | --- | --- | --- | --- |
| `chain.decimate` | `None`: off | | D-129 | `{}`: every default. On in `configs/deploy/flank_face_1row.yaml` and `flank_testauv_1row.yaml` |
| `decimate.f_low`, `f_high` | 0, 0: the record's transmit band | Hz | D-129 | `libs/live/include/sonar/live/decimate.hpp` `DecimateOptions` |
| `decimate.band_margin` | 1.5 | x band | — | the band kept flat |
| `decimate.output_rate` / `oversample` | 0 / 2.0 | Hz / x | D-129 | 0: `oversample` times the kept band; realised as input rate over an integer |
| `decimate.ripple_db`, `stopband_db`, `taps` | 0.1, 80.0, 0 | dB, dB, taps | — | 0 taps: from Kaiser's estimate |
| `chain.sync` | `None`: off | | D-32 | `{sonar: NAME}` or `{reference: {...}}`; on in every shipped file with a `_clocks` sonar |
| `sync.min_quality` | 0.0 (`sync.hpp` `Reference`) | 0..1 | D-129 | a burst below it, or clipped, is not used and its board is flagged |
| `sync.search_time` | 2e-3 | s | — | either side of where a burst is expected |
| `sync.tolerance_us` | 0: a twentieth of a period at the top of the band | µs | — | what boards must agree within |
| reference burst | 38 to 48 kHz, 4 ms, lead 5 ms, tail 10 ms (`Reference`) | | D-32 | normally read from the sonar file's `receive.reference` |
| `chain.blanking` | `None`: off | | D-129 (the overload it answers: D-125) | `{recovery_s: 0.0, taper_s: 0.0, mode: zero}`; `mode: ignore` leaves the samples and only does not detect there. `recovery_s` is hardware, unconfirmed until measured |
| `chain.dead_channels` | `[]` | channel rows | — | left out of every stage, after synchronisation |
| `chain.sound_speed` | `None` | m/s | D-111 | replaces the record's when navigation does not send one |

Report: `sync: {ok, worst_residual_us, offsets_us, drift_ppm, flagged}`; `blanking:
{min_range_m, mode}`.

How the stage works since D-190 to D-195 (every output the same to the bit on every case measured):
the assembler decodes only the rows a window takes (`flank_stream.decode_header`, `decode_rows`;
D-190); synchronisation moves each board's samples onto the first board's timeline with one set of
16 Hann-sinc weights a board and a block of 256 samples, applied to up to 8 rows at once
(`resample_rows` in `libs/live/src/sync.cpp`, the blocks in parallel; `sync.py` in the Python engine;
D-190, D-191); a sample's 16 weights come from three trig calls and a table
(`resample_weights`, `_sinc_weights`; the binding `core.live_resample_weights` compares the
engines; D-192); the decimate-first stage's baseband correction (`correct_baseband`,
`libs/live/src/decimate.cpp`, called by both engines through the bindings) works a board and a
block at a time with the same weights, and refuses a channel whose board has no clock entry
(D-195). Measured on an L4 (chain time a ping after the first, median): C++ 0.048 / 0.054 / 0.065 s
and Python 0.084 / 0.18 / 0.25 s at 32 / 64 / 96 channels; before D-191 the C++ engine took 1.05 to
1.83 s at 64 and 96 channels, mostly this stage. `tools/live_chain_timing.py` measures it. With the
Doppler options (same tool, L4, C++ chain, off -> `max` -> `cfar`, s a ping): before D-242 `flank_patrol`
0.112 -> 3.558 -> 3.935, `flank_far_mover` 0.062 -> 2.410 -> 2.766, `flank_12km` 0.019 -> 0.372 -> 0.532
(job 6b08c9d954072e8b71685cd6, D-241); after D-242 and its fix 0.115 -> 0.393 -> 0.418, 0.062 -> 0.349 ->
0.374, 0.019 -> 0.097 -> 0.108 (job 6b090cd56c5d61fff1888217, D-242).

### 5.5 Beamform

Output: power over bearing x fine range for each row of hydrophones; with stacked rows the
rows' power maps are added (D-128). The fine map has samples no more than 0.75 of a range
resolution apart (`_fine_map` in `live.py`).

| Key | Default | Unit | Decision | Notes, alternatives |
| --- | --- | --- | --- | --- |
| `chain.beamformer` | `backprojection` | | D-55 | `farfield`, `mvdr` (`libs/live` beamformers; D-33 for MVDR's training) |
| `chain.bearings_deg` | `[-40.0, 40.0, 0.5]` | degrees from broadside: first, last, step | — | every shipped deployment file sets `[-60.0, 60.0, 0.5]` |
| `chain.window` | `hann` | | D-99 | `rect`. Hann costs 1.76 dB against uncorrelated noise |
| `chain.look` | `starboard` | | — | `port`; `boresight` (opt-in, D-257: each ping the side the record's elements face; refused when the elements' boresight lies along the array or straight up or down; the FLS deployment files set it) |
| `chain.backend` | `auto` | | D-147 | `host`, `cuda` (an error without a device). The C++ struct's own field default is `Backend::Host`; `sonar_live` and `LiveChain` resolve `auto` when the key is absent |
| `chain.range_cell_m` | derived: 2.0 m standing, at least one range resolution | m | D-131 | the cell the fine map is averaged into |

### 5.6 Detector

Output: detections `{range_m, bearing_deg, snr_db, extent_m, first_range_m, arrivals}`. What
`snr_db` means against a link budget: the comment block above `_map_geometry` in `live.py` and
`docs/DEPLOYMENT.md`, "What `snr_db` is".

| Key | Default | Unit | Decision | Notes, alternatives |
| --- | --- | --- | --- | --- |
| `chain.cell_statistic` | `multiscale` | | D-93 | `mean` (the detector before D-93), `peak`. `libs/live/include/sonar/live/detector.hpp` |
| `cfar.false_alarms_per_ping` | 1e-3 | per ping, whole map | D-94; counted in D-134, D-168 | multiscale only |
| `cfar.integrate_cells` | `None`: the sample and the cell | cells | D-97 | `[1, 4, 16]` adds longer means |
| `cfar.sidelobe_margin_db`, `sidelobe_floor_db` | 10.0, -40.0 | dB | D-95 | the floor is an assumption, not a measurement |
| `cfar.search_factor` | `None`: tests counted as measured | | D-134 | 2.5: the detector as it was |
| `cfar.merge_m` | `None`: `tracker.range_sigma` | m | D-95 | flagged cells of one bearing this close are one detection |
| `cfar.range_estimate` | `None`: `first` with `multiscale`, else `centroid` | | D-157 (opt-in), D-160 (default) | `first`: the leading edge; `centroid`. `first` with `mean` or `peak` is refused. The elevation search, SBL's gates, `multipath_depth`, blanking and the burst filter go by the centroid either way (`Detection.centroid_range`) |
| `cfar.range_edge_correction` | `None`: `pulse` on modulated `first`, else `off` | | D-264 (opt-in), D-280 (default) | `pulse`: the leading edge referenced to the compressed pulse's own skirt (`docs/CONFIGURATION.md`); `off` explicit opt-out |
| `cfar.pfa` | 1e-5 | per cell | — | `mean` and `peak` only |
| `cfar.guard_m`, `cfar.train_m` | derived: 100 m and 300 m standing | m | D-98, D-131 | converted to cells by `detect::cfar_window` in both engines |
| `chain.min_snr_db` | 9.0 | dB | — (D-138: a build spec with `site_kind: enclosed` writes 15) | a detection below it is dropped |
| `chain.range_doppler` | `None`: `full` on LFM/HFM sweeps when bank/tone off, else `off` | | D-181 (opt-in), D-283 (default) | `off`: explicit opt-out; `ownship`: each detection's range gets factor x the ownship's closing speed; `full`: also each track's position by its own closing speed. Factor `f0 T / B` on `Lfm` and `f_stop T / B` on `Hfm` (`detect.sweep_range_doppler_factor`); explicit `ownship`/`full` refused on `Arbitrary` sampled pulses (D-262) |
| `chain.doppler.combine` | `max` | | D-237 | with `sweep_bank` only; `cfar`: each (beam, hypothesis) map normalised by its own background, the largest normalised value kept, the thresholds planned for the budget over the hypotheses a beam. Every mover gains, the still wreck loses 0.48 dB (section 1). Flat key `doppler_combine` |
| `chain.doppler.batched`, `chain.doppler.batch` | `auto`, None | hypotheses | D-242 | where the bank and the tone's filter bank are computed: `auto` the batched form on `cuda`, the loop on the host (byte for byte as before); `on` the batched form on either backend (on the host it equals the loop bit for bit, C++; the Python engine within the engines' tolerances); `off` the loop. `batch`: hypotheses at a time (None: as many as half the device's free memory holds). Not with the `elevation` rows. Flat keys `doppler_batched`, `doppler_batch` |
| `chain.doppler.tone_lobe_notch`, `chain.doppler.tone_lobe_floor_db` | `auto`, -40 | dB | D-246 | with the tone path on, `auto` notches, for a uniform line and a known velocity, each beam's visible grating lobes' own-motion ridges and the endfire ridge where the beam's response towards endfire reaches the floor (`plan_tone` step 4b, `tone_notch_mask`; one C++ function for both engines, the option words written twice); `off` is the tone path before D-246, for comparison. Where no lobe adds a hypothesis (no visible lobe, a still platform) bit for bit as before; the plan says it (`lobes`, `lobe_hidden`, `lobe_beams`), `sonar_live` once on stderr; nothing on the report line (`docs/tasks/DOPPLER.md` GL.2, GL.3) |
| `chain.doppler.tone`, `tone_*` | `off` | Hz, s | D-237 | `bank`: the tone's Doppler filter bank beside the sweep path (`mode: off` or `sweep_bank`); a CW record is a tone-only ping, a train names its tone (`tone_frequency_hz`, `tone_start_s`, `tone_duration_s`, `tone_window_alpha`; `doppler.tone_from_sonar`), a train without it is refused; `doppler_path` on the report only with `report: true`; refused with `range_doppler` and `elevation`. `docs/CONFIGURATION.md`; flat `doppler_tone*` keys |
| `chain.doppler` | `{mode: off}` | m/s for its spans | D-232 | `sweep_bank` (an LFM transmit, `multiscale`, `backprojection` only): one compression and map per range-rate hypothesis, step c / (2 B T), each beam centred on its own-ship rate, the largest power kept; `max_range_rate_m_s` 3.0, `unknown_ownship_m_s` 2.0, `threshold_db` 0, `report` false (`range_rate_m_s` on the report line only with it). Lowers every margin measured by 3.4 to 5.3 dB: keep it off (section 1). `docs/CONFIGURATION.md`; flat `doppler_*` keys for `sonar_live` |
| `chain.doa` | `map` | | D-57 | `sbl`: sparse Bayesian bearings at each detected range (C++ engine) |
| `chain.sbl` | `grid_step_deg` 0.25, `max_sources` 6, `min_snr_db` 6.0, `dynamic_range_db` 20.0, `max_gates` 24, `min_contrast_db` 8.0, `max_iterations` 20, `tolerance` 0.01 | | D-57 | |

Each detection is timed at its reflection time, transmit + R/c (D-156).

### 5.7 Elevation and depth

**Measured against range (D-266; shallow-water dishonesty fixed in D-268 `c0ae437c`):** before D-268, the deployed
depth was dishonest in 100 m of water at 1 to 2 km (`sonar-4e2h`); since D-268 it is honest across `test_depth_range_sweep.py`
(0 dishonest of 16 pooled cases, widening `depth_unresolved_sigma_m` where boundary echoes overlap), while with the
deployed gradient prior it still tells nothing from the surface beyond about 2 km; shown to work at about 1 km with
the short pulse in the elevation scenes' geometry, and with the water known from a deep own depth
(`docs/tasks/DEPTH_RANGE.md` DR.5, DR.6; `docs/STATUS.md` item 101).

Off unless `chain.elevation` is given and the array has two or more rows (found from the
hydrophone positions, `elevation.find_rows`). Defaults: `python/gpusonar/elevation.py`
`DEFAULTS` and `PROFILE_DEFAULTS`; C++ `ElevationOptions` (`elevation.hpp`). Output per
detection: `elevation_deg`, `elevation_sigma_deg`, `elevation_quality`, `elevation_ambiguous`
(with candidates), the corrected bearing, `depth_m`, `depth_sigma_m`, `path`; tracks carry
depth.

| Key | Default | Unit | Decision | Notes |
| --- | --- | --- | --- | --- |
| `elevation.sector_deg` | `[-30.0, 30.0, 0.25]` | degrees | D-128 | |
| `elevation.sector_from_rays` | `None` | | D-116; on in the stacked-row deployment files, D-118 | `{bounces: 2, margin_deg: 1.0, max_depth_m: 500}` |
| `elevation.sector_from_depth` | `None` | | — | `{bounces: 1, margin_deg: 1.0}`; needs the water depth |
| `elevation.multipath_sigma` | `None` | | D-133; on in the stacked-row deployment files | `{bounces: 2, max_depth_m: 500}` |
| `elevation.arrival` | `first` (`first_arrival_db` 8.0, `first_arrival_snr_db` 13.0) | dB | D-128 | `strongest` |
| `elevation.min_quality` | 0.6 | | D-128 | below it no elevation is reported |
| `elevation.ambiguity_db`, `ambiguity_sigma`, `alternatives_db` | 1.0, 3.0, 6.0 | dB, sigma, dB | D-128 | a repeat within `ambiguity_db` is never trusted |
| `elevation.max_detections` | 32 | per ping | — | strongest first |
| `elevation.range_window_m` | `None`: 1.5 range cells | m | — | |
| `elevation.correct_bearing`, `depth`, `fold`, `classify` | all `True`; `classify_sigma` 2.0 | | D-128 | |
| `elevation.water_depth`, `water_depth_sigma_m` | `None` (the record's), 0.0 | m | D-128 | |
| `elevation.attitude_time` | `transmit` | | D-28, D-128 | `arrival`: attitude as it was when the echo arrived |
| `elevation.gradient_per_s`, `gradient_sigma_per_s` | `None`, 0.05 | 1/s | D-128 | |
| `elevation.ssp` | `None` | | — | a supplied profile: a mapping, a table, or `{file: profile.csv}` |
| `elevation.ray_method` | `arcs` | | D-139 | `steps`, the default before |
| `elevation.profile` | `None` | | D-129 | the sound-speed ladder: `supplied`, `built`, `family`, `local`, `prior`. `built.sample_sigma_m_s` has no default (a datasheet number); the age and distance sigmas are placeholders, unconfirmed |
| `elevation.roll_sigma_deg`, `depth_process_noise` | 0.0, 0.5 | degrees, m/sqrt(s) | — | |
| `elevation.row_tolerance_m`, `min_row_elements` | derived (2 cm, or a quarter wavelength when less), 3 | m | D-131 | |

Two opt-in hooks read with `.get`, each with its own options function:
`chain.multipath_depth` (depth from multipath timing with one row; `multipath_depth.py`
`DEFAULTS`; D-109, D-119) and `chain.coverage` (the coverage picture; `coverage.py`
`DEFAULTS`; D-114, D-120: water depth and bottom are required, with no default).

### 5.8 Tracker

`detect.Tracker` and `live::Tracker` (`tracker.cpp`): nearest-neighbour Kalman tracker,
constant velocity in the horizontal plane, in a world-fixed frame with the ownship's motion
removed. Output: confirmed tracks with a history of filtered and measured positions.

| Key | Default | Unit | Decision | Notes |
| --- | --- | --- | --- | --- |
| `tracker.range_sigma` | derived: 15 m standing, at least one range resolution | m | D-131; kept in D-99 | also the default merge distance of the detector |
| `tracker.bearing_sigma_deg` | derived: max(1 degree, beamwidth / 16) | degrees | D-99, kept in D-159 | sets the gate; the report no longer depends on it (D-157) |
| `tracker.confirm_hits` | 3 | detections | — | |
| `tracker.max_misses` | 2 | pings | — | |
| `tracker.initial_speed_sigma` | 8.0 | m/s | — | |
| `tracker.process_noise` | 0.05 | m/s² | — | |
| gate | 4.0 (`TrackerOptions::gate`) | sigma | — | not a chain key |
| `tracker.association` | `likelihood` | | D-141 | `in_order`: the rule before |
| `tracker.range_rate` | `off` | | D-258 | `update` (a scalar EKF update with the detection's range rate, relative to the platform, after the position update), `update_and_gate` (also vetoes a pair whose rate innovation is beyond the gate); `range_rate_from` `tone` (default: only the tone path's rates) or `any`; `range_rate_nav_sigma_m_s` 0.05 (assumed, unconfirmed). Off is byte for byte as before |
| `tracker.ping_interval_s` | `None`: off | s | D-175 | on a ping whose transmit time does not increase, the tracker's clock advances by this; such pings are counted in `pings_without_time` either way. `tracker_ping_interval_s` for `sonar_live` |

Rules that are behaviour, not keys: each track is predicted to each detection's own time
(D-156); a missed track never moves back in time (D-156); a detection timed before the time a
track holds is taken at the track's time (D-175). The opt-in `tracker` tap (D-253, section 5.3) holds the
gates, associations, births, confirmations and drops with their reason, and each track's state and covariance.

### 5.9 Classifier and echo grouping

`classify.classify_tracks` then `classify.group_echoes` (Python); `classify.cpp` (C++).
Output per track: `kind` (`mover`, `static`, `multipath`, `uncertain`; `line` comes only from
the corridor test, which the live chain never runs), `parent`, position and velocity of the
fitted line at the report's time, `speed_m_s`, `mean_snr_db`, `seen`.

| Key | Default | Unit | Decision | Notes |
| --- | --- | --- | --- | --- |
| `classify.min_speed`, `static_speed` | 1.0, 1.0 | m/s | — (the method: D-53) | the functions' own defaults are 0.5 |
| significance, `min_points`, `min_seen` | 5.0, 4, 0.7 (`ClassifyOptions`) | | — | not chain keys |
| `classify.max_fit_rms` | derived: 60 m standing | m | D-131 | |
| `classify.max_fit_rms_bearing_deg` | derived: four bearing floors over sqrt 2 (0.63 degrees for the Flank array) | degrees | D-159 | the fit limit is at least this times the track's range; 0: off |
| `classify.outlier_alpha` | 0.0: off | probability | D-159 | at most one measured point left out of the line; 0.01 is what was measured |
| `classify.multipath.max_excess_range` | 800.0 | m | D-155, D-172 | a group member farther than this from the group's object in range is left out (D-172) |
| `classify.multipath.bearing_deg` | derived: 3 degrees standing | degrees | D-131 | |
| `classify.multipath.velocity` | 2.5 | m/s | D-155 | |
| `classify.detections` | `None`: off | | D-152 | `{min_mover_cells: N}`; `row_snr_db` is refused in the live chain (the gallery's FLS classification uses 6, D-154) |

Rules that are behaviour, not keys: the line is fitted through the measured positions
(D-157); no velocity is fitted when the points' transmit times span no more than their echo
delays (D-165); a group's object is its earliest established arrival (D-155); a track the
elevation step finds outside the water is multipath before grouping and never a group's
object (D-175); with `tracker.range_rate` on (D-258) one more rule, `mover_range_rate`: a track that took a rate
whose filter velocity is significant (v^T P^-1 v at least 25) at `min_speed` or more on `min_seen` of its pings is a
mover where the fit does not already make it one, with the filter's velocity reported. The opt-in `classifier` tap
(D-253, section 5.3) holds each reported track's evidence: the numbers the rules compared and the rule that gave its
kind (since D-258 also `rate_updates`, `filter_speed`, `filter_chi2`).

### 5.10 Report

One JSON object per ping (`Report::json` in `chain.cpp`; the dictionary built at the end of
`_after_map` in `live.py`), to `output.report` and, when set, `output.report_udp`. Fields and
an example: `docs/DEPLOYMENT.md`, "The report line".

| Key | Default | Unit | Decision | Notes |
| --- | --- | --- | --- | --- |
| `output.report_udp_max_bytes` | 65000 (`REPORT_UDP_MAX_BYTES`, `StreamOptions::report_max_bytes`) | bytes | D-131 | a longer line goes out as several complete lines with `"part": [k, n]` (`split_report`, `Report::datagrams`); `join_report_parts` rejoins them |

Non-finite numbers are written as `null` (`finite_or_null`).

### 5.11 Unknown keys, wrong words, wrong numbers

| What is refused | Where | Decision |
| --- | --- | --- |
| A key the chain does not read, at the top or in `cfar`, `sbl`, `tracker`, `classify`, `classify.multipath`, `sync`, `elevation` and its sub-sections; named with the nearest known key | `live.check_keys`, `_refuse_unknown`; C++ `LiveChainCpp` constructor (`bind_live.cpp`) | D-166 |
| A key in `decimate`, `nav`, `nav.water_depth`, `elevation.profile`, and in every other options dictionary of the live library | `decimate_options`, `check_nav_keys`, `profile_options`; `PingAssemblerCpp`, `NavigationCpp`, `SoundSpeedLadder`, `live_derive`, `live_detector_plan` and the rest | D-177 |
| An unknown `key=value` option of `sonar_live` ("unknown option K; did you mean J?") | `libs/live/src/options.cpp`, `nearest_key` | D-145, D-177 |
| A word that is not one of a setting's words (`beamformer`, `look`, `window`, `backend`, `range_doppler`, `cfar.range_estimate`, `engine`, `doa`, `cell_statistic`, `tracker.association`) | `live.check_choices` and `CHOICES`, the `LiveChain` constructor, `detect.Tracker`; `options.cpp`, `option_value.hpp` | D-145 |
| `tracker.ping_interval_s` not above 0; `classify.outlier_alpha` outside 0 to below 1; a negative or non-finite `max_fit_rms_bearing_deg` | `check_ping_interval`, `check_classify_fit` | D-175, D-159 |

## 6. SAS and FLS processing, and the simulator

### The ASASIN reimplementation, paper section to code

The paper is arXiv:2101.05888. The full table with a test for every row is
`docs/PAPER_NOTES.md`, Part 3; where the paper is silent, Part 2 names the decision (D-01 to
D-31).

| Paper | What | Code | Decision |
| --- | --- | --- | --- |
| Sec. II, Fig. 1 | config-driven chain, readers from a base class, GeoTIFF, debug products, processing log | `pipeline.py`, `tools/sonar_run.py`, `configs/chains/`, `sources/base.py`, `output.py` | A-01, A-04 |
| Sec. II-A, Eq. 1 | forward model | `libs/sim/include/sonar/sim/synth_kernel.hpp` | A-05, D-51 |
| Sec. II-A | time-domain backprojection | `libs/recon/include/sonar/recon/backproject_kernel.hpp` | D-01 to D-06 |
| Sec. II-B, Eq. 2 | NED frame, rotations, lever arms | `libs/core/include/sonar/core/vec.hpp`, `record.cpp` | D-10, D-28 |
| Sec. II-C | slab allocator, texture position lookup, ray culling | `libs/core` `allocator.hpp`; `trajectory_residual` and `CullKernel` in `backproject_kernel.hpp` | D-07, D-08, D-09, D-92 |
| Sec. II-D, Eq. 3 to 8 | motion estimation | `python/gpusonar/motion.py` (`estimate_motion`, `measure_delays`, `correlate_window`), `libs/motion/src/dpc_solver.cpp` (Ceres), `delay_estimation.cpp` | D-12 to D-19, D-30, D-31, D-148, D-164, D-171 |
| Sec. II-E, Eq. 9 to 12 | whitening, TVG, DRC | `libs/dsp/src/conditioning.cpp`, `recon/gain.py` | D-20, D-21, D-22, D-91 |
| Sec. III-A, III-B | imaging, 3-D near-field imaging with refraction | `recon/sas.py`, `recon/volume.py` | D-23, D-46, D-47 |
| Sec. III-C | benchmark, multi-GPU | `tools/benchmark.py`, `recon/multigpu.py` | D-24 |

Not implemented: along-track surge estimation (the paper's reference [9]; `sonar-7k2`).

FLS: `recon.fan_image` (`recon/fls.py`); what "resolution within 10 % of theory" is measured
against is D-26. SAS with known navigation: `recon.sas_image`, D-29. Since `sonar-v6rn` it applies the along-track
ambiguity weight by default (`ambiguity_suppression: weight`, level -20 dB; `none` is the image before, bit for bit):
`ambiguity_weight` in `backproject_kernel.hpp`, applied per ping and pixel on host, CUDA and Metal
(`backproject_metal.metal` mirrors it); it lowers the receive array's grating-lobe copies about 5 dB and widens the
along-track main lobe to about 1.1 x D/2; an array whose predicted main lobe would exceed 1.2 x D/2 (`sas_auv`) is
left as it was (`docs/tasks/SAS_IMAGE_QUALITY.md` section 12). Batch chain stages
(`pipeline._stage`): `prepare`, `calibrate`, `tvg`, `whiten`, `median_tvg`, `motion`,
`sas_image`, `fan_image`, `volume`, `drc`. A step passes on only the keys it is given; the
default of every other parameter is the default of the function it calls.

### Motion estimation defaults

`python/gpusonar/motion.py` `MotionOptions`; C++ `SolveOptions` in `dpc_solver.hpp`.

| Field | Default | Decision | Notes |
| --- | --- | --- | --- |
| `n_windows`, `window_samples`, `max_lag_samples` | 8, 256, 12 | D-17 | or `window_m`, `max_lag_m` in metres |
| `min_coherence` | 0.5 | D-17 | measurements below it are dropped |
| `min_window_energy_db` | -20.0 | D-171 | a range window this far below its ping pair's median energy holds no seabed at the footprint and is dropped; `None`: no energy test |
| `lambda_smooth`, `lambda_dvl` | 1.0, 1.0 | D-16, D-31 | the paper gives neither |
| `huber` | `True` | D-12 | `False`: the squared loss |
| `fix_first_height` | `False` | D-164 | ping 0's height is an unknown tied to its DVL sample; `True` keeps the old anchor. Ping 0's sway is held either way |
| `seafloor_z`, `bathymetry` | 0.0, `None` | D-148 | `"auto"`: from the records |
| `delay_backend` | `numpy` | D-148 | `host` (C++), `cuda` |

The acceptance bounds (a fraction of a wavelength) are ours: the paper reports no sway or
heave accuracy (D-164).

### The simulator

`sim.run_scenario(name_or_cfg, backend=)` (`python/gpusonar/sim/simulator.py`) turns a
scenario into ping records plus ground truth. Stages in order, each tappable
(`taps.sim_capture`): `echoes`, `reverberation`, `reference_and_clocks`, `noise`,
`hardware_gain`, `adc`. The last equals the record returned.

| Model | File | Decision | What calibrates or checks it |
| --- | --- | --- | --- |
| Echo synthesis in the time domain, analytic and sampled pulses; pulse trains (a tone, a sweep and gaps in one ping, one sampled envelope; opt-in `source: train`, `source_energy_db`) | `libs/sim` `synth_kernel.hpp`; `sim/waveform.py` (`build_train`), `sonar.py` (energy) | A-05, D-51, D-74, D-75, D-81, D-83, D-231 | `test_sim.py`: delay and amplitude against analytic values, an independent frequency-domain oracle; `test_pulse_train.py` |
| A steered transmit line's pattern (a cone about the line axis; Mills-cross FLS narrow beams) | `core/directivity.hpp` `line_directivity`; `sim/synth_kernel.hpp` `tx_directivity` (host, CUDA), `synth_metal.metal` `synth_tx_directivity` (unrun on Apple hardware); `synthesize_into(tx_line=)`; NumPy `transmit_beams.line_pattern` | `docs/FLS_3D_DESIGN.md` Sec. 7.0 (`sonar-v3at`) | `test_mills_cross.py`: 24 point projectors summed, both engines, CUDA against host, Metal struct text check |
| Scenes: point scatterers, extended objects as clouds of surface points, highlight targets | `sim/scene.py`, `sim/targets.py` | D-41, D-64, D-65 | closed forms of arXiv:1805.06945 (`test_scene_targets.py`) |
| Propagation: free field, image sources (opt-in a tilted bed and walls as any plane, D-201), sediment refraction; Bellhop eigenrays as an external program; opt-in Bellhop3D eigenrays over a 3-D bed (`eigenray3d`, 2026-11-26) | `sim/propagation.py`, `libs/sim` `paths.hpp`, `sim/bellhop.py`, `sim/bellhop3d.py` | D-36, D-39, D-104, D-105, D-110, D-137, D-142, D-197, D-201 | Bellhop, KRAKEN, PyRAM, Bellhop3D as oracles (`test_propagation.py`, `test_kraken_crosscheck.py`, `test_ram_crosscheck.py`, `test_seamount_3d.py`, `test_bellhop_nx2d_agreement.py`, `test_image_planes.py`, `test_bellhop3d_provider.py`) |
| Reverberation: point scatterers and the scattering-function method; bistatic; relief (with the cross-slope warning); K shape fixed or from a density per cell; a moving platform's Doppler per frequency (`doppler: per_frequency`, the default since D-251; `centre` the old law) | `sim/reverb.py`, `reverb_bistatic.py`, `reverb_relief.py`, `libs/sim` `reverb.hpp`, `reverb_kernel.hpp` | D-37, D-43, D-69, D-70, D-72, D-73, D-80, D-196, D-251 | sonar-equation level within 2 dB (`test_reverberation.py`); the Doppler per frequency against the closed form (`test_reverb_doppler.py`); `tools/calibrate_sim.py fls` on a real log |
| Bottom scattering, named sediments | `sim/bottom.py`, `configs/sediments.yaml` | D-63, D-66, D-67, D-86, D-88, D-89, D-90, D-132 | open literature values (`test_sediment_literature.py`); `tools/fit_sediment.py` on measured backscatter. APL-UW TR 9407 is unread and must stay so |
| Sea surface: bubble loss, backscatter, a travelling surface | `sim/surface.py` | D-38, D-52, D-68, D-84, D-87, D-193 | `test_surface_models.py`, `test_bubble_layer.py`; Gallaudet 2001's 68 kHz values (`test_gallaudet_boundaries.py`: the surface model lies above them at 3 m/s) |
| Time, angle and frequency spreading of bounce paths | `sim/timespread.py` | D-62, D-76, D-77, D-82, D-85, D-107, D-108 | APL-UW TR 0702 section by section (`tools/sst_validation.py`); measured channels (`tools/channel_validation.py`, `channel_sites.py`, `channel_watermark.py`, `channel_smartocean.py`) |
| Noise: spectra, array coherence, K statistics; fitted to a recording | `sim/noise.py`, `sim/noise_fit.py` | D-103, D-123, D-124 | `tools/fit_noise.py` on a passive recording |
| Receiver: hardware gain, ADC, overload and recovery, the projector's direct sound | `sim/receiver.py`, `sim/sources.py`, `hardware.py` | D-102, D-125 | `tools/direct_sound_study.py` |
| Sediment penetration: `constant`, `fluid`, opt-in `rough` (one frozen realisation of the interface); since D-236 `roughness.max_pairs` (default 1 000 000) caps `rough`'s outbound-by-return ray pairs: both engines estimate an echo's pairs as the square of one leg's rays and raise before any pairing, never truncating | `sim/penetration.py` (`rough_cost_check`), `libs/sim` `penetration.hpp` | D-212, D-213, D-236 | `test_sediment_penetration.py`, `test_sediment_roughness.py`; `Paths.SedimentRough*` |
| A basin's late reverberation | `sim/basin.py` | D-106 | `tools/basin_reverberation_fit.py` |
| One-way sources, passive records | `sim/sources.py`, `sim/passive.py` | D-78, D-123 | `test_oneway_sources.py` |

Which implementation the ported parts run on: `sim/engine.py`, `GPUSONAR_SIM_ENGINE=numpy` or
`cpp`. Since D-219 an explicit `cpp` without the C++ simulator raises `EngineUnavailable` (the
default falls back to NumPy with one warning a process) and a module older than the sources raises
`StaleModuleError` naming the binding it lacks; since D-220 the run's engine reaches every provider
the simulator builds itself and every record names the engine of each stage
(`extra_json` `gpusonar.engine`). Calibrating the simulator to real data (`simcal.py`, `tools/calibrate_sim.py`) fits
strengths, not geometry, and has only been checked on its own simulated logs
(`docs/SIM_CALIBRATION.md`; `sonar-sul`).

## 7. Configuration

### Kinds of file and how they compose

| Kind | Where | Loaded by | Refers to |
| --- | --- | --- | --- |
| Sonar | `configs/sonars/<name>.yaml` | `config.load_sonar_config`, `SonarModel.load(name, overrides)` | `base:` another sonar |
| Scenario | `configs/scenarios/<name>.yaml` | `config.load_scenario_config(name, overrides, expand=True)` | a sonar (`sonar:`, `sonar_overrides:`), an environment; `base:` another scenario |
| Environment | `configs/environments/<name>.yaml` | `environment.py` (`expand_scenario`) | one description per site, written into the blocks that use it (D-100) |
| Chain | `configs/chains/<name>.yaml` | `pipeline.run` | `source:`, `steps:`, `output:` |
| Deployment | `configs/deploy/<name>.yaml` | `tools/sonar_live.py`, `tools/sonar_live_hsb.py` | `source:` (with `sonar:`), `nav:`, `chain:`, `output:` |
| Build spec | `configs/builds/<build>.yaml`, with `modules/`, `environments/`, `targets/` | `buildspec.py`, `tools/build_from_spec.py` | generates sonar, deployment and scenario files (D-127); `--check-shipped` verifies the committed ones |
| Navigation mapping | `configs/nav/<name>.yaml` | `navadapter.py`, `tools/nav_adapter.py` | a vendor's fields, units, signs and time base; `sprintnav_template.yaml` has every vendor entry to fill in |
| Sediments | `configs/sediments.yaml` | `sim/bottom.py` | named sediments (D-132) |

- **Loader.** `python/gpusonar/config.py`: `load_yaml` (a `SafeLoader` subclass that also
  reads `1e3` as a float), `deep_merge` (nested mappings merge, everything else replaces),
  `base:` inheritance with a loop check, `list_configs(kind)`.
- **Search path.** The shipped `configs/` (override with `GPUSONAR_CONFIG_DIR`), then
  `GPUSONAR_CONFIG_PATH`, then `config.add_config_dir(path)`: how a generated build is used
  without copying it in.
- **Overrides without editing files.** `SonarModel.load("fls_330k", {"array": {"count": 256}})`,
  `load_scenario_config(name, {...})` (`docs/CONFIGURATION.md`, "Changing a design without
  editing files").
- **The C++ program reads no YAML.** `tools/sonar_live.py CONFIG --export-template FILE` writes
  a template record and prints the command; `live.program_options` is the one mapping from a
  deployment file to `key=value` options, also used by `tools/build_from_spec.py` for
  `chain.options`.

### Rules

| Rule | Detail | Decision |
| --- | --- | --- |
| Unknown keys are refused | section 5.11. D-166 and D-177 cover the live library's options dictionaries and a deployment file's `chain`, `nav` and `decimate` sections; whether a sonar or scenario file's unknown key is refused was not checked for this document | D-166, D-177 |
| YAML numbers | write a dot in the mantissa and a signed exponent: `38.0e+3`, not `38.0e3` or `1e3`. Our loader reads both; plain PyYAML reads the second as a string. `tests/python/test_yaml_numbers.py` loads every tracked YAML with plain PyYAML | D-180 |
| Unconfirmed hardware facts live in config, not code | a sonar or scenario file lists dotted keys under `unconfirmed:`; through `base:` the lists accumulate and a child takes one off by naming it under `confirmed:` (`config.merge_flags`) | D-131; `docs/HANDOFF.md` section 2 |
| No physical default | sound speed, boresight, reflection coefficients, sediment and bounce counts are NaN or unset in the C++ structs and refused at entry points | D-131, D-104, D-146 |
| Source levels are RMS | `source_level_db_rms`; the square root of two is applied in one place (`sonar.py`) | D-102 |
| Units | SI; angles in degrees in YAML and radians in code; NED frame; `docs/CONFIGURATION.md`, "Units and conventions" | |

Where the unconfirmed values are: the `unconfirmed:` lists of `configs/sonars/flank_*.yaml`
and the build specs; `nav.lever_arm_m`, `nav.mount_rpy_deg` (commented out in
`configs/deploy/flank_vehicle.yaml`); `nav.water_depth.altitude_sigma_m`, `depth_sigma_m`;
`blanking.recovery_s`; `elevation.profile.built` sigmas; `source.sample_bytes`; every target
strength and depth in `configs/builds/targets/reference_classes.yaml`. [HARDWARE.md](HARDWARE.md)
states each with its status and how to confirm it.

## 8. Tools and programs

Every Python tool answers `--help` and does nothing else
(`tests/python/test_tools_help.py`). Run from the repository root with `PYTHONPATH=python`.
Examples are from each tool's docstring or its argument list.

### Programs

| Program | Purpose | Example |
| --- | --- | --- |
| `build/bin/sonar_live` (`apps/sonar_live.cpp`) | the live chain in C++: replay, UDP boards with navigation, passive | `build/bin/sonar_live --replay recording.h5 --report out.jsonl range_doppler=off` |
| `build/bin/sonar_live_holoscan` (`apps/sonar_live_holoscan.cpp`) | the same chain as a Holoscan application | built with `-DSONAR_BUILD_HOLOSCAN=ON`; `docs/DEPLOYMENT.md`, "As a Holoscan application" |
| `configs/deploy/sonar_live.service` | a systemd unit for the program | |

### Running and inspecting

| Tool | Purpose | Example |
| --- | --- | --- |
| `sonar_live.py` | the live chain on boards, a recording, the simulator or an emulated board (`--per-board`: one stream per board); exports the C++ program's template | `tools/sonar_live.py configs/deploy/flank_vehicle.yaml --scenario flank_12km` |
| `sonar_live_hsb.py` | the chain through Holoscan Sensor Bridge, as two processes | `tools/sonar_live_hsb.py serve --scenario flank_patrol` and `tools/sonar_live_hsb.py receive CONFIG --pings 20 --report r.jsonl` |
| `hsb_host_check.py` | read-only check of a host for Sensor Bridge's socket receiver at a Flank build's rate (`rmem_max`, the granted socket buffer, isolated receiver core, imports, CUDA, RDMA devices); prints the study's command for that host (sonar-02c; nothing measured with it yet) | `tools/hsb_host_check.py --receiver-core 2 --json-out hsb_host_check.json` |
| `hsb_frame_timing.py` | the receive path's cost a frame at a Flank build's rate, a profile, and the one-thread schedule emulated with the real chain (D-190) | `tools/hsb_frame_timing.py` |
| `live_chain_timing.py` | chain time and board-synchronisation time a ping for each engine on the Flank trials (D-191); with `--decimate`, the decimate-first stage's time (D-195); with `--doppler`, the sweep's Doppler bank on (D-232) | `tools/live_chain_timing.py` |
| `sonar_run.py` | a batch chain from a YAML file | `tools/sonar_run.py configs/chains/stripmap_points.yaml` |
| `inspect_tap.py` | numbers and plots of records in a container or a tap directory | `tools/inspect_tap.py taps/ --stage prepare --ping 2` |
| `eigenray_tl_check.py` | each `eigenray` scenario's one-way loss at its target by the provider, every arrival, Bellhop's own loss run and (for a profile bed) the curvilinear form; diagnostic, opt-in (D-197) | `GPUSONAR_BELLHOP=.../bellhop.exe tools/eigenray_tl_check.py --scenarios fjord_static_trial_2row` |
| `board_merge.py` | per-board GSFB streams to one whole-array stream, as a UDP relay (D-184); since D-200 every receiver merges itself, so it is needed only for a receiver elsewhere | `tools/board_merge.py flank_testauv_1row_clocks --port 5710 --to 127.0.0.1:5700` |
| `nav_adapter.py` | a vendor's navigation stream to the chain's datagrams | `tools/nav_adapter.py configs/nav/generic_csv.yaml --replay nav.csv --out-udp 127.0.0.1:5702` |
| `gallery.py` | every mode's realistic scenario end to end; writes `docs/figures/` and `gallery.json`; since D-257 the FLS transit settings are read from `configs/deploy/fls_*.yaml`; since D-259 opt-in `--evidence` (each track's classifier evidence in `gallery.json`) and `--reverb` (restore an old reverberation law for comparison) | `tools/gallery.py --backend host --only flank_12km --out DIR` (`--quick` for thinned scenes) |
| `classify_rules_eval.py` | multi-seed scoring of classification against truth; re-scores saved captures | `tools/classify_rules_eval.py --evaluate-only --captures DIR --json OUT` |
| `flank_truth_check.py` | scores the live chain's classes on a recording against simulated truth | `tools/flank_truth_check.py recording.h5 --scenario flank_12km` |

### Builds, design and diagrams

| Tool | Purpose | Example |
| --- | --- | --- |
| `build_from_spec.py` | a build spec to sonar, deployment and scenario files, with self-tests | `tools/build_from_spec.py SPEC --out DIR --self-test` |
| `build_diagrams.py` | hardware and timing diagrams of a build | `tools/build_diagrams.py SONAR [DEPLOY] --out DIR` |
| `parts_list.py` | the parts list of a build | `tools/parts_list.py` |
| `design_report.py` | `docs/DESIGN.md` from the config files, each requirement checked | `tools/design_report.py --check` |
| `reference_plan.py` | generated sections of `docs/DESIGN.md` (called by `design_report.py`) | |
| `scenario_diagrams.py` | a geometry diagram of every scenario | `tools/scenario_diagrams.py --only flank_12km,fls_170k_traffic` |
| `scenario_view.py` | the visualization (D-248): a 2-D page of a scenario's rays, bounces, beams, boundary models and signal parts; with `--3d` the 3-D page (three.js embedded or from the CDN, `--three`), with `--audio` its sound (`--audio-method auto\|as_recorded\|heterodyne\|time_stretch`); `--all` every scenario and `DIR/index.html`; `--traces DIR` from cached traces; since D-253 `--chain` the live chain's view (detections, tracks, truth; `--chain-engine python\|cpp\|both`, `--chain-full` the scene as written instead of the gallery's quick form; the viewer sets `look: port` for an FLS when no deployment file gives `look`, and says so); time stretch is the audio default for records under 0.5 s | `PYTHONPATH=python python3 tools/scenario_view.py flank_target_1km --out DIR --3d` |
| `page3d_check.js` | loads 3-D pages in headless Chromium (Node, Playwright, SwiftShader WebGL) and fails on a console error, a page error or a failed request; screenshots them | `node tools/page3d_check.js DIR` (needs Node and Playwright; not in the GPU job's image) |
| `architecture_diagrams.py` | `docs/architecture/*.png` | `tools/architecture_diagrams.py` |
| `software_diagrams.py` | `docs/handoff/img/backends_head.png`, checked against the tree | `tools/software_diagrams.py --check` |
| `projector_requirements.py`, `projector_candidates.py` | what the projector must do, and listed projectors against it | `tools/projector_requirements.py [build ...] --ranges 6000 12000` |
| `coverage_map.py` | the coverage picture of a build in one water | `tools/coverage_map.py --build flank_face_1x32 --environment slope_1000m_silt_profile --own-depth 225 --figure out.png` |
| `flank_depth_planner.py`, `fjord_depth_plan.py` | detection margin against own depth; the recommended own depth is the best margin at the range of interest, or the largest reach (continuous coverage) where no depth holds the class there (`depthplan.OWN_DEPTH_RULE`, sonar-9c0x; `EXAMPLES.md` section 13) | `tools/flank_depth_planner.py --build flank_face_3x32`; `--environment shelf_100m_sand --by-depth xl_auv` |

### Calibration and fitting

| Tool | Purpose | Example |
| --- | --- | --- |
| `calibrate_sim.py` | simulator calibration to an FLS log or a SAS image | `tools/calibrate_sim.py fls --log dive12.h5 --scenario fls_120k_transit --levels absolute` |
| `fit_noise.py` | a noise model from a passive multichannel recording | `tools/fit_noise.py RECORDING --out model.h5` |
| `fit_sediment.py` | bottom model parameters from measured backscattering strength | `PYTHONPATH=python python3 tools/fit_sediment.py --data site.csv --sediment fine_sand` |
| `basin_reverberation_fit.py` | a basin's decay law from measured energy-time curves | `tools/basin_reverberation_fit.py --cache <dir>` |

### Benchmarks and GPU jobs

| Tool | Purpose | Example |
| --- | --- | --- |
| `test.sh` | configure, build, run every test | `tools/test.sh` |
| `gpu_job.sh` | CUDA build and the suite or another job mode on a GPU machine; `GPUSONAR_SHARD=I/N` runs one shard (D-239) | [TESTS.md](TESTS.md) section 1 |
| `doppler_gpu_runs.sh` | the `doppler` job mode (D-241): sub-runs `tone`, `falsealarm`, `timing` and the opt-in `ls12` (D-243; since D-246 with the lobe notch off and on, on the same cached pings) and `hfm12` (D-247: the linear and hyperbolic sweeps at 1 s and 4 s on `flank_12km_large_submerged`), each under its own limit, uploaded after each; run by `gpu_job.sh` after its CUDA build | `GPUSONAR_JOB=doppler GPUSONAR_ORACLES=1 tools/gpu_job.sh`; `bash tools/doppler_gpu_runs.sh --help` |
| `test_shards.py` | the shard of the test files a GPU job runs (every file in exactly one shard, weights in `tests/python/shard_weights.json`, `--weights LOG` rewrites them from a suite's `--durations` lines; D-239) | `python3 tools/test_shards.py 2/3`, `--table 3` |
| `build_oracles.sh`, `build_hsb.sh`, `build_nvus_reference.sh` | build Bellhop, Bellhop3D and KRAKEN; Sensor Bridge; the ultrasound reference's native module | `tools/build_oracles.sh <out-dir>` |
| `benchmark.py` | the ASASIN-style imaging benchmark | `tools/benchmark.py --backend host --scale 1.0 --out result.json` |
| `gpu_benchmark_all.py` | every stage with a CUDA backend, host against CUDA | `tools/gpu_benchmark_all.py --quick` |
| `live_benchmark.py`, `live_chain_ablation.py` | the live chain's time per ping, and where it goes | `tools/live_chain_ablation.py --backend host --rows 1` |
| `flank_elevation_bench.py` | the chain's cost with one, two and three rows at the boards' full rate | `PYTHONPATH=python python3 tools/flank_elevation_bench.py --full-rate --backend cuda` |
| `detector_search_factor.py` | the detector's false detections on noise-only pings: where its constants come from | `tools/detector_search_factor.py --verify --pings 200 --budgets 3,1` |
| `fetch_picmus.py`, `fetch_channels.py` | download public data sets into a directory (never committed) | `tools/fetch_picmus.py <directory> --reference` |
| `fetch_metocean.py` | wind and wave conditions of a site (NDBC buoy file, Open-Meteo JSON) as environment fields `wind_speed_m_s`, `rms_wave_height_m` (sonar-z5oc; offline by default, `--live` fetches; pure Python, no compiled module needed; NDBC run live once, Open-Meteo refused with HTTP 429 (sonar-7gmg). **Open-Meteo's free API is non-commercial: opt-in, warned once; a commercial user needs their paid plan or another source.** NDBC: US government data. Nothing fetched is committed) | `tools/fetch_metocean.py --file 46026.txt --out site.yaml` |

### Studies (each writes a table, a JSON or a figure named in its docstring)

| Tool | Question it answers |
| --- | --- |
| `environment_overview.py` | an environment built in Python (`gpusonar.envbuild`), its TL field (image-source tier; Bellhop with `GPUSONAR_BELLHOP`), its ambient noise and decidecade levels, and the overview figures (`gpusonar.viz.environment`; sonar-z5oc; `docs/handoff/EXAMPLES.md` section 14) |
| `flank_range_study.py`, `flank_12km_study.py` | which frequency and source level reach a range; the 12 km design point through the chain (`tools/flank_12km_study.py --quick`) |
| `flank_elevation_study.py`, `flank_stage2_study.py`, `multipath_depth_study.py`, `refraction_depth_study.py` | what stacked rows, the sound-speed ladder, decimation and multipath timing buy (`tools/flank_stage2_study.py --no-write`) |
| `flank_bearing_study.py` | the gallery's Flank bearing estimate from `--profiles` captures (D-176) |
| `fjord_rehearsal.py`, `ssp_range_study.py`, `decay_time_sensitivity.py` | trials in fjord water; water that changes with range; the decay-time rule. These three reuse stored results unless `--fresh` |
| `motion_study.py` | motion estimation sweeps and timing (`tools/motion_study.py sweep --seeds 1 2 3`) |
| `direct_sound_study.py` | the projector's direct sound and receiver overload |
| `tonal_range_study.py` | how far the listening array detects a tonal |
| `timespread_study.py`, `coherent_phase_study.py`, `boundary_models_study.py`, `rough_surface_bands.py`, `surface_image_validation.py` | time spreading, the coherent surface arrival, boundary models, the bands in `fls_120k_rough_surface`, the surface-image factor |
| `sst_validation.py`, `channel_validation.py`, `channel_sites.py`, `channel_watermark.py`, `channel_smartocean.py` | the simulator against APL-UW TR 0702 and against measured channels |
| `doppler_study.py` | the Doppler baseline and the pulse trains' margins and fade on scenes, in NumPy (`margin`, `fade`; D-228, D-231; `docs/tasks/DOPPLER.md`) |
| `doppler_bank_eval.py`, `doppler_bank_threshold.py` | the sweep's bank end to end through both engines (margins, detections, tracks, false detections, cost; `docs/tasks/doppler_bank_eval.json`), and the threshold shift the bank needs, counted on noise and reverberation (`docs/tasks/doppler_bank_threshold.json`) (D-232); since D-237 `--combine cfar` and `--chain cfar` for the CFAR combiner |
| `doppler_tone_eval.py` | the tone path end to end through both engines: each target's detection, path, range rate and error, track, the tone's own margin, the background's false detections, the cost a ping (`--alternate HZ` for alternating pings, `--cache DIR`; `docs/tasks/doppler_d3_eval.json`; D-237) |
| `flank_trade_study.py` | the 12 km trade study: row length, rows, band, pulse, source level and credits per site and class (`--grid`, `--sensitivity`, `--coverage`, `--measure-rows`, `--crosscheck`, `--report`, `--quick`; `docs/design/flank_trade_study.{md,json}`; D-233); since D-247 `--transmit`, the transmit options by sea state (section 0) and the plain filter on a mover, linear against hyperbolic sweep (section 0a); the `.md` is generated and compared with a regeneration by `test_flank_trade_study.py`: edit the tool, not the file |
| `hfm_doppler_eval.py` | the hyperbolic and linear sweeps on a mover through both chain engines in free field (margins against zero speed, range errors, the bank's cost; `docs/tasks/hfm_doppler_eval.json`; D-247) | `tools/hfm_doppler_eval.py --pulses 1 2 4 8 --pings 3 --ts-offset-db 20` |
| `deep12_eval.py` | the deep site at 12 km (`flank_12km_deep_sea_state_5`, the `doppler` job's `deep12` sub-run) measured through the chain against the planner's prediction for the same site, sea state, class, geometry and energy, from the trade study's own functions (issue `sonar-rctz`) | `tools/deep12_eval.py DIR --json OUT --markdown`; `--predict CASE` |
| `regen_stale.py` | the outputs D-251 made stale (issue `sonar-rar0`): which parts of each file are stale and which are kept and why (`--list`), their rerun on the device under the same file names (`run`, `merge`; the `doppler` job's opt-in `regen` sub-run) | `tools/regen_stale.py --list` |
| `depth_range_sweep.py` | depth against range on the three-row face (D-266, D-268; `docs/tasks/DEPTH_RANGE.md`, `docs/tasks/depth_range_sweep.json`): `--physics` the closed forms, a sweep through both chain engines (`--ranges`, `--depths`, `--own`, `--water`, `--waveform`, `--multipath`, `--json`), `--table` the pooled tables; `--backend cuda` in the GPU job `GPUSONAR_JOB=depthrange` |
| `short_range_study.py` | the short-range mode's model figures and cross-ping reverberation carryover (`carryover`, D-265, D-271; `docs/design/short_range_mode.json`; `--no-bellhop` skips the sites with a profile, `--sections`) |
| `reflection_phase_study.py` | read-only diagnostic comparing `rayleigh_reflection`'s sub-critical fluid reflection phase (`exp(-i omega t)`) against the conjugated `exp(+i omega t)` convention across `configs/sediments.yaml` and a 4-path Pekeris coherent TL sweep (`M-1`, D-270) |

### Environment, ambient noise and figures from Python (sonar-z5oc)

Four opt-in modules; none is imported by the simulator's default path or by the chains.

| Module | What | One example |
| --- | --- | --- |
| `gpusonar/envbuild.py` | an environment built from Python: the `environment.FIELDS` mapping (equal to the YAML path's, field for field), profile factories (`isovelocity`, `pairs`, `munk`, `linear`, `from_temperature_salinity` with Mackenzie / TEOS-10 / Medwin, `by_range`, `stacked_casts`), `sample_profile` (linear, n2-linear, PCHIP, spline), the seabed catalogue (`seabed`, `seabed_parameters`), `rough_surface`; hand-off `propagation_options`, `ocean` (a Bellhop `OceanEnvironment`, with `bathymetry`, `altimetry`, `ssp_interpolation`, `geoacoustics_by_range`), `scenario` | `env = envbuild.build("site", water_depth_m=50.0, water=envbuild.munk(), bottom=envbuild.seabed("sand"), wind_speed_m_s=5.0)` |
| `gpusonar/ambient.py` | the Wenz terms one by one and any subset summed with given spectra; decidecade bands and band levels; the merchant-ship spectrum; a ship's monopole source level from a radiated-noise level (`monopole_source_level_db`) | `ambient.band_spectrum_level_db(lambda f: ambient.ambient_spectrum_db(f, 5.0, 0.5, include=["wind", "thermal"]), 8e3, 12e3)` |
| `gpusonar/metocean_feeds.py` | wind and wave feeds (NDBC, Open-Meteo) parsed into `wind_speed_m_s`, `rms_wave_height_m`; offline by default; `FeedError` names a refusal; `OpenMeteoTermsWarning` once a process (the free API is non-commercial) | `metocean_feeds.build_environment_fields(metocean_feeds.conditions(metocean_feeds.parse_ndbc_stdmet(text)))` |
| `gpusonar/viz/environment.py` | one-call figures: `environment_section`, `profile`, `transmission_loss_grid` + `tl_field`, `arrivals_stick`, `transfer_function` / `impulse_response`, `noise_spectrum`, `compare_cuts`, `compare_maps`, `overview` | `viz.environment.overview(env, r, z, viz.environment.transmission_loss_grid(env, 1e3, 15.0, r, z))` |

Bellhop opt-ins on `sim.bellhop.OceanEnvironment` (defaults write the same `.env` byte for byte): `ssp_interpolation`
(C/N/P/S), `altimetry` (`.ati`), `geoacoustics_by_range` (long-format `.bty`). Gap analysis: `docs/tasks/ENVIRONMENT_NOISE_VIZ.md`.

## 9. How to add things without breaking the rules

### A new chain option

1. Write the tests first: one for the behaviour in each engine and one that both engines give
   the same answer (in `tests/python/test_live_cpp.py`, or the stage's own file).
2. Python engine: add the key and its comment to `live.DEFAULTS` (`check_keys` then accepts
   it); read it in `LiveChain`; add its word list to `CHOICES` or a check function if it is a
   word or a bounded number.
3. C++ engine: add the field to `ChainOptions` (`chain.hpp`) with the same default; use it in
   `chain.cpp` or the stage.
4. Binding: read the key in the `LiveChainCpp` constructor in `python/bindings/bind_live.cpp`
   through its `Keys` wrapper (a key not read there is refused).
5. Python to C++: emit it from `live.cpp_chain_options`, and from `live.program_options` if its
   text form differs. Emit it only when it is not the default if existing option dumps must
   stay line for line as they were (`range_doppler` does this).
6. Key=value: parse and dump it in `libs/live/src/options.cpp`; add it to the header comment of
   `apps/sonar_live.cpp` and to `docs/CONFIGURATION.md`.
7. Round trip: add it to `_every_option_chain` in `tests/python/test_live_cpp.py`, away from
   its default, so that `test_every_chain_option_round_trips_through_binding_and_text` covers
   it.
8. Make it opt-in unless the owner has chosen it as a default with before and after numbers.
9. Record it: a `DECISIONS.md` entry, the "(now to D-xxx)" line of `STATUS.md`, an issue for
   anything left open.

### A new source

Subclass `sources.base.Source`, set `type_name`, decorate with `@register`, yield valid ping
records (`core.validate`), import it in `sources/__init__.py`. Unconfirmed facts of the device
go in the sonar file under `unconfirmed:`. Test it against a container round trip
(`tests/python/test_sources.py` is the model). For a live stream, reuse
`flank_stream.PingAssembler` (and its C++ twin) rather than writing a second assembler: its
counting rules (D-161, D-177) are tested in both engines.

### A new scenario

Add `configs/scenarios/<name>.yaml` (copy the nearest; use `base:`), name a sonar and an
environment, write numbers with a signed exponent (D-180), list assumptions under
`unconfirmed:`. `tools/scenario_diagrams.py --only <name>` draws it. Tests that sweep every
scenario file (`test_environment.py`, `test_yaml_numbers.py`) will pick it up; a Bellhop scenario needs `GPUSONAR_BELLHOP`. A new gallery scene is a change to
`tools/gallery.py` and to the committed gallery: that is a regeneration on a GPU and goes to
the owner.

### A new decision entry

Append `### D-<next> <title>` to `docs/DECISIONS.md` (D-182 is next). State first what got
worse or is uncertain; give before and after numbers with the tool, seeds, machine and job;
name the tests; say what was not measured and what was not regenerated. Mark each source with
the status words of `docs/REFERENCES.md` (confirmed, via secondary, ours, unconfirmed). Later
entries amend earlier ones: say which. Update the "(now to D-xxx)" line at the top of
`docs/STATUS.md` and file follow-ups as issues.

### Stop and ask the owner before

From the owner's brief (`docs/HANDOFF.md` section 2) and the working rules of this session:

- adding a large or copyleft dependency; linking GPL or LGPL code into the core (Bellhop,
  KRAKEN and Bellhop3D run as separate processes; a Ceres with SuiteSparse is refused by
  CMake);
- changing the record schema (at 1.1.0 since D-283) or any FPGA code;
- acting when the paper and a cited reference disagree in a way that changes results;
- anything that moves a default result: give before and after numbers first;
- regenerating committed figures or JSON (the gallery, the design files);
- inventing a number a paper or datasheet reports, or presenting an unconfirmed hardware fact
  as known;
- fetching or reading APL-UW TR 9407 (distribution-limited: never), or circumventing a
  paywall or a login;
- sending project content anywhere but the approved Hugging Face dataset and Jobs.

## 10. Stale or contradictory statements found in existing documents

**Fixed since.** Every row below was corrected in
the same merge that added this document; the table is kept as a record of what was wrong.

Not rewritten here; listed for whoever owns each file.

| File | Where | What is wrong at this tree |
| --- | --- | --- |
| `docs/architecture/backends.png`, `tools/architecture_diagrams.py` `STAGES` | rows "Far-field beamformer, MVDR", "Motion estimation (SAS)", "Boundary reverberation" | shown as CPU only, or with the FFTs on the CPU; each has a CUDA translation unit (D-122, D-148). The multiscale detector's statistic (D-150) is missing. `tests/python/test_architecture.py` pins 7 CUDA rows |
| `docs/ARCHITECTURE.md` | "Layout" table, `libs/motion` row | "C++20 (host only)"; `libs/motion/src/delay_cuda.cu` exists and is built with CUDA (D-148) |
| `docs/ARCHITECTURE.md` | source table | no row for the Sensor Bridge path (`sources/hsb.py`); the `scenario` and `tap` types are handled by `pipeline.py`, not registered sources |
| `docs/ARCHITECTURE.md` | "What runs on a GPU", "Not on a GPU, and why" | lists motion estimation as CPU code; its delay estimation has a CUDA path (D-148; `docs/STATUS.md` milestone 13 says so) |
| `docs/architecture/live_chain.png` | box "CFAR on the summed map" | the default detector is `multiscale` (D-93); echo grouping is not drawn |
| `docs/architecture/dataflow.png` | sources column | no Sensor Bridge source |
| `docs/HANDOFF.md` | header, sections 5, 6 and 8 | written at `2160fe8`: "D-1 to D-140", "138 entries", the issue table and the suite time predate D-141 to D-181 (the refreshed file is the handoff agent's) |
| `docs/STATUS.md` | open item 14, "Nothing is measured at the default budget" (about line 460) | superseded by D-168, which counted it; the same file's "What is next" item 5 (about line 757) says so, so the two passages disagree |
| root `CLAUDE.md` | whole file | described `trajectory_classifier` only; a section on this suite pointing to `docs/handoff/README.md` was added in the same merge |

**Found at D-250, not fixed** (this sweep changes no code, figure or generated file):

| File | Where | What is wrong at this tree |
| --- | --- | --- |
| `docs/tasks/DOPPLER.md` | HFM.1 item 1 and HFM.6 | say the 12 km scene was not run with the hyperbolic sweep ("the GPU-job sub-run `hfm12` ... not run"); D-247 reports the chain on `flank_12km_large_submerged` with both sweeps at 1 s and 4 s (job 6b091ba66c5d61fff188a75c). D-247 is the authority |
| `docs/design/flank_trade_study.md` | section 0a, last paragraph ("Not run: the HFM at 12 km through the eigenray scene") and section 0's "Not run." | the same; generated by `tools/flank_trade_study.py --report` and compared with a regeneration by `test_flank_trade_study.py`, so it is corrected in the tool, not by hand |
| `docs/tasks/DOPPLER.md` | GL.1 item 3 ("Expected after this package: near 0 at the default budget") | the GPU run gave 25 with the notch (GL.8, D-246): the simulator's reverberation Doppler, not the chain. GL.8 is the authority |
| `tools/software_diagrams.py`, `docs/handoff/img/backends_head.png` | the CUDA column | still as found at D-245 (below); issue `sonar-bbqr` (fixed since: row added, `backends_head.png` redrawn, held by `tests/python/test_software_diagrams.py`) |

**Found at D-245, not fixed** (this sweep changes no code or figure):

| File | Where | What is wrong at this tree |
| --- | --- | --- |
| `tools/software_diagrams.py` `ROWS`, `docs/handoff/img/backends_head.png` | the CUDA column | `libs/live/src/doppler_cuda.cu` (D-242) is on no row: the tool's own `check()` reports "a CUDA translation unit no row names", and the picture shows nine units where the tree has ten. No test runs the check (fixed since in `sonar-bbqr`) |
| `docs/tasks/DOPPLER.md` | D8.5, last sentence | says the device timing of D8 "has not been measured again" after the fix; D-242 gives the cost a ping after the fix (job 6b090cd56c5d61fff1888217). D-242 is the authority |
