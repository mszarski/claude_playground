# Task: everything in Python also in C++, accelerated where possible (`sonar-7n1z`)

The owner, 2026-12-08: "make sure everything that is in python is in cpp, and make sure everything is accelerated
where possible." This document is the audit (section 2), the measured cost (section 1), what this package ported
(section 3), what other agents of wave 10 still owe in C++ (section 4) and the plan for the rest (section 5).
All timings are `ours`: measured on the shared 4-core CPU machine, one thread (`OMP_NUM_THREADS=1`), host backend,
with the stage timers (`python/gpusonar/sim/stage_timer.py`, `tools/sim_stage_timing.py`) and `cProfile`. They are
wall seconds of one machine shared by other agents; read them as shares, not as absolute speed.

## 0. Answer first (what is still Python-only, worst first)

- **Nothing that costs much per ping on the five representative scenes is Python-only.** On every one, 88-98 % of a
  ping is already in C++ kernels (echo synthesis, AVX2 + OpenMP on the host, CUDA, Metal written; passive streams,
  OpenMP on the host). The Python-only per-ping work measured on them is under 10 % of a ping (the largest: the
  scene evaluation of point targets, 6-9 % of a SAS ping).
- **The exception is the environment twin over relief** (`flank_target_1km_realenv`: 269 s a ping against 12.4 s for
  its base scene, 21.7x): 91 % of its ping is the reverberation power setup over relief, and most of that is
  Python: `sim/own_rays.py` `_hat_arrivals` (78 s, agent `tracer` owns it this wave), `sim/reverb_bistatic.py`
  `ComponentSum.add` (32 s in 112,896 calls) and the loops of `sim/reverb_relief.py` `directional_power` (12 s of
  its own, 21 s in `numpy.array_split`). The C++ ray trace is 105 s of it (394 traces of one sector each, OpenMP
  over rays; `tracer`).
- **C++ paths with no device version that dominate a GPU run:** the passive stream and tone kernels
  (`libs/sim/src/passive_stream.cpp`, 97 % of a passive ping, host OpenMP only), the mesh physical-optics and SBR
  kernels (`libs/sim/src/mesh_targets.cpp`, 1.8 % of a mesh FLS ping), the own-rays trace (`tracer`).
- **Ported here:** the per-path pairing loop of `sim/perpath.py` `per_path_two_way` (one C++ call instead of one per
  ray pair, bit for bit; section 3).
- **C++ written but not wired:** the coarse boundary laws and the `ReverbPower` builder of D-378
  (`libs/sim/src/acoustic_laws.cpp`, bindings `sim_bottom_strength`, `sim_surface_strength`, `sim_build_reverb_power`,
  `sim_timespread_params` ...) are held equal to the Python by `tests/python/test_sim_cpp_acoustic_laws.py` but no
  simulator code calls them: the simulator runs the Python laws (`sim/bottom.py`, `sim/surface.py`,
  `sim/timespread.py`, `sim/reverb.py`). Their cost on the measured scenes is under 1 % (section 1), so wiring them
  is a parity step, not a speed step.

## 1. Where the time goes (stage timers, host, one thread)

| scene (tier, family) | ping wall s | largest stages (share of the ping) | Python-only per-ping share |
| --- | --- | --- | --- |
| `fls_120k_transit` (image_source, FLS, 128 ch) | 70.5 / 65.7 (first / second) | echo synthesis 88.6 % (C++); reverberation 9.8 % (C++ sum 7.6 %, power setup 1.1 %, draws 1.1 %) | about 2 % (power setup's beam patterns 0.5 %, noise 0.6-0.9 %) |
| `sas_minsas_survey` (free_field, SAS, 48 ch, 160 pings) | 1.2 median | echo synthesis 89.6-93.2 % | 6-9 % (`Scene.evaluate`) |
| `fls_120k_mesh_shipwreck` (free_field, mesh FLS, 128 ch) | 109.6 / 112.0 | echo synthesis 98.2 %; scene evaluation 1.5-1.8 % (C++ mesh PO/SBR inside) | under 0.5 % |
| `flank_passive_moving_ships` (image_source, passive, 96 ch) | 18.8 / 17.2 | one-way sources 98-99 % (C++ `synthesize_passive_stream` 14.1 s and `synthesize_passive_tones` 14.1 s of a 29 s profiled ping) | under 1 % (series generation 0.1 s) |
| `flank_patrol` (eigenray `paths: own`, long range, 32 ch) | 174.7 / 162.6 | echo synthesis 91.6-92.8 %; reverberation 5-8 % (C++ sum) | under 1 % (first ping: ray tables 1.8 %) |
| `flank_target_1km` (eigenray, long range, 32 ch) | 12.4 | echo synthesis 77.1 %; reverberation 13.9 % (C++ 13.1 %) | about 5 % (noise) |
| `flank_target_1km_realenv` (the same, environment twin with relief) | 269.2 | reverberation 96.4 %, of which power setup over relief 90.7 % (244 s) | about 50 % (see section 0) |
| `flank_trial_sea_state_bubble` (image_source + wind taps + mesh, profiled) | 273.9 | `synthesize_into` 273.3 s (99.8 %) | 0.2 % (per-path pairing 0.16 s, time-spread taps 0.05 s) |

Raw output: the stage tables and `cProfile` listings were made with `tools/sim_stage_timing.py --scene NAME --pings
2` (`--pings 1` for the two `flank_target_1km` scenes); they are not committed (machine-dependent wall times).

## 2. The audit

Columns: **NumPy** the Python implementation; **C++ host** the C++ one; **AVX2/OMP** vectorised or threaded on the
host; **CUDA**, **Metal** device kernels (Metal: written, never compiled or run; `docs/METAL.md`); **held equal by**
the test that holds the engines (or backends) equal; **cost** measured share (section 1) where known; **class**:
`both` (the two engines exist and are held equal), `C++ only`, `(a)` setup code that runs once per scene or run and
costs nothing measurable (left in Python, reason given), `(b)` per-ping or per-sample work that should be in C++,
`(c)` work that should also be on the device. "owned by X" marks code another agent of wave 10 holds: audited, not
edited here.

### 2.1 Simulation

| computation | NumPy (file: function) | C++ host | AVX2/OMP | CUDA | Metal | held equal by | cost | class |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Echo synthesis, analytic pulses (CW, LFM, HFM, Gaussian) | none | `libs/sim/src/synth.cpp` (`SynthKernel`, `synth_4channels_avx2`) | yes | `libs/sim/src/synth_cuda.cu` | `libs/sim/src/synth_metal.metal` | `test_timespread.py` (AVX2 = scalar, 0 ULP), `test_sim_cpp.py::test_cuda_scenario_matches_the_host` | 77-99.8 % of every active scene | C++ only (by design); agent `sasfast` may edit it this wave |
| Echo synthesis, sampled pulse | `sim/waveform.py`: `synthesize` (NumPy reference) | same kernel, envelope table | yes | yes | yes | `test_sampled_engine.py` | as above | both |
| Coded transmit (SIM-2): beams and codes | `sim/simulator.py`: `_coded_setup`, `_coded_beams` | the kernel, once a beam | yes | yes | yes | `test_mills_cross.py` | bookkeeping only | (a) per-ping setup of a few beams; the work is the kernel's |
| Paths: free field, image source, plane images, sediment, head wave | `sim/propagation.py`: `FreeFieldProvider`, `ImageSourceProvider`, `SedimentProvider` | `libs/sim/src/paths.cpp` | OpenMP over points | - | - | `test_sim_cpp.py` | under 1 % | both |
| Paths: rough sediment penetration (G-13) | `sim/penetration.py`: `RoughSediment.point_rays` | `libs/sim/src/penetration.cpp` (`sim_rough_*`) | - | - | - | `test_sim_cpp.py::test_rough_penetration_matches` | not in the five scenes | both (the object's own default engine is NumPy unless given) |
| Paths: refracted tier | `sim/refraction.py`: `RefractedProvider` | `libs/sim/src/refraction.cpp` | - | - | - | `test_refraction_cpp.py` | not timed | both; owned by `refbathy` this wave |
| Paths: own rays 2-D (eigenray `paths: own`) | `sim/own_rays.py`: `trace`, `_hat_arrivals`, `_pack` | `libs/sim/src/own_rays.cpp`: `trace`, `launch_angles` | OpenMP over rays | - | - | `test_own_rays.py` | 1.8 % first ping of `flank_patrol`; 105 s trace + 78 s `_hat_arrivals` + 23 s `_pack` of the twin's 269 s | trace both; arrival assembly `_hat_arrivals`, `_pack`, `_beam_half_widths` Python only: (b); owned by `tracer` |
| Paths: own rays 3-D | `own_rays3d.py` (on agent `rays3d`'s branch) | none | - | - | - | - | not timed | (b) owed by `rays3d` |
| Paths: Bellhop, Bellhop3D | external programs (`sim/bellhop.py`, `sim/bellhop3d.py`) | - | - | - | - | oracle tests | not in the five scenes | external (GPL, separate process) |
| Nx2-D bearing sectors (relief, `ocean_3d`) | `sim/bellhop.py`: `BellhopProvider.eigenrays` (loop over sectors), `sector_provider_for` | each sector's trace in C++ | per trace | - | - | `test_own_rays.py`, `test_wakes_and_fronts.py` | 394 sector traces in one twin ping | (b) the loop and the per-sector arrival assembly; plan in section 5 |
| Time-spread surface/bottom taps | `sim/timespread.py`: `TimeSpreadProvider.eigenrays` | parameters only: `sim_timespread_params` (D-378, not called by the simulator) | - | - | - | `test_sim_cpp_acoustic_laws.py` (parameters) | 0.05 s of a 274 s ping | (b) low cost |
| Pairing of eigenrays into two-way paths | `sim/propagation.py`: `pair_eigenrays` (NumPy branch) | `libs/sim/src/paths.cpp`: `two_way_paths`, `two_way_paths_doppler` | - | - | - | `test_sim_cpp.py::test_two_way_paths_match` | under 1 % | both |
| Per-path pairing (rigid targets, shadows per ray pair) | `sim/perpath.py`: `per_path_two_way` loop over (outbound, return) rays | **`libs/sim/src/paths.cpp`: `two_way_paths_by_pair` (this package)** | - | - | - | **`test_perpath_cpp.py`** (bit for bit against the loop) | 0.16 s of 274 s; 1.6 s at image order 10 (105 rays) | ported here (was (b)) |
| Per-path target aspect | `sim/perpath.py`: `pair_amplitudes` (at most 16 class pairs a target) | the target models (below) | - | - | - | `test_per_path_targets.py` | 0.02 s | (a) bounded per ping |
| Per-path shadows | `sim/perpath.py`: `unfolded_legs`, `_end_on_points`, `leg_visible`; `sim/scene.py`: `visible`, `visible_along` | mesh occluders: C++ BVH (`sim_mesh_bvh_occluded`) | OpenMP | - | - | `test_per_path_targets.py`, `test_mesh_targets.py` | 0.2 s at order 10 | (b) low cost |
| Point targets, highlights, glints, shapes | `sim/scene.py`: `Scene.evaluate`; `sim/targets.py`: `HighlightTarget.evaluate`, `SphereGlint`, `CylinderGlint`, `PlateGlint`, `DiscGlint` | none | - | - | - | - | 6-9 % of a SAS ping | (b) |
| Mesh targets: Kirchhoff PO, SBR, BVH | `sim/mesh_targets.py`: `MeshShape._po_evaluate_smooth`, `_sbr_evaluate`, `MeshBVH` | `libs/sim/src/mesh_targets.cpp` | OpenMP | `libs/sim/src/mesh_cuda.cu` | `libs/sim/src/mesh_metal.metal` (`sonar-jc0k`, float local frame; host-emulated) | `test_mesh_targets.py` (< 1e-12) | 1.5-1.8 % of a mesh FLS ping | both; (c) for a device |
| Mesh roughness factor | `sim/mesh_targets.py`: `MeshShape._roughness_factor` | none | - | - | - | - | per facet, vectorised | (b) low cost |
| Mesh tessellation, OBJ, hull builders, diffuse points | `sim/mesh_targets.py`: `subdivide`, `_refine_tensor_grid`, `ship_hull`, `from_obj`, `mesh_surface_points`, `mesh_material` | none | - | - | - | - | scene build 0.6 s once | (a) once per scene |
| Ship wakes (plume, curtain) | `sim/wakes.py`: `ShipWake.evaluate`, `apply_wake_curtain` | none | - | - | - | - | not in the five scenes | (b) |
| Reverberation: power setup (beam patterns, pairs) | `sim/reverb.py`: power setup, `tx_power_pattern`, `element_power_pattern` | `sim_build_reverb_power` (D-378, not called) | OpenMP | - | - | `test_sim_cpp_acoustic_laws.py` | 0.35 s a ping, 0.5 % (FLS) | (b) wire the builder |
| Reverberation over a flat boundary, bistatic, Doppler components | `sim/reverb_bistatic.py`: `directional_power`, `ComponentSum.add`, `ComponentSum.result` | none | - | - | - | `test_reverb_bistatic.py` | 32 s of the twin's 269 s (`ComponentSum.add`) | (b); `sasfast` may touch reverberation this wave |
| Reverberation over relief | `sim/reverb_relief.py`: `directional_power`, `_leg`, `Horizon` | none | - | - | - | `test_reverb_relief.py` | 12 s own + 21 s `array_split` of the twin | (b) |
| Reverberation, specular part | `sim/reverb_specular.py`: `boundary_part` | none | - | - | - | `test_reverb_specular.py` | not timed | (b) low cost |
| Boundary laws (Lambert, Chapman-Harris, Kraus, APL, Jackson composites, Bragg, bubble layer) | `sim/bottom.py`, `sim/surface.py` | `libs/sim/src/acoustic_laws.cpp` (D-378, not called) | OpenMP | - | - | `test_sim_cpp_acoustic_laws.py` | inside power setup | (b) wire |
| K texture of reverberation (`WorldTexture`, `TiledWorldTexture`), scatterer K texture | `sim/reverb.py`: `WorldTexture`; `sim/noise.py`: `k_texture` | none | - | - | - | `test_k_reverberation.py` | not separately timed | (b) |
| Reverberation draws (random numbers) | `sim/parallel_normal.py` (NumPy generator on threads) | - | threads | - | - | `test_parallel_normal.py` | 0.4-0.8 s a ping | (a) by design: the NumPy generator's stream is the record's; a C++ draw would move every record |
| Reverberation sum into channels, finish | `sim/reverb.py` (NumPy reference) | `libs/sim/src/reverb.cpp` | OpenMP | `libs/sim/src/reverb_cuda.cu` | `libs/sim/src/reverb_metal.metal` | `test_sim_cpp.py::test_reverberation_matches_sample_for_sample`, `test_cuda_reverberation_matches_the_host` | 4-14 % | both |
| Basin late reverberation | `sim/basin.py`: `BasinReverberation.after_echoes`, `one_way` | none (the pulse through `synthesize_into`) | - | - | - | `test_basin.py` | not in the five scenes | (b) |
| Passive sources: tones, noise, ship signature, files | `sim/sources.py`: `_stream` (NumPy reference) | `libs/sim/src/passive_stream.cpp`: `synthesize_passive_tones`, `synthesize_passive_stream` | OpenMP over channels | `libs/sim/src/passive_cuda.cu` | `libs/sim/src/passive_metal.metal` (`sonar-jc0k`, `ds_float` phases; host-emulated) | `test_oneway_sources.py`, `test_passive_ship_signature.py` | 97-99 % of a passive ping | both; (c) device port (section 5) |
| Passive series generation | `sim/sources.py`: `_ship_cavitation_series`, `_noise_series`, `propeller_demon_envelope` | none | - | - | - | - | 0.1 s a ping | (a) per ping but small; random stream is NumPy's |
| One-way pulses, the projector heard directly | `sim/sources.py`: `_pulse`, `direct_arrival` | the synthesis kernel | yes | yes | yes | `test_sources.py` | not in the five scenes | both |
| Ambient noise (Wenz, isotropic / surface coherence, K, alpha-stable) | `sim/noise.py`: `gaussian_noise`, `baseband_gaussian_noise`, `k_noise`, `alpha_stable_noise`, `surface_noise_coherence` | none | - | - | - | `test_noise.py`, `test_noise_statistics.py` | 0.4-5 % | (b) low cost; the random stream is NumPy's, so a port must keep the draws in NumPy |
| Rain noise spectrum (Ma, Nystuen and Lien 2005) | `sim/noise.py`: `ma_rain_spectrum_db`, `with_rain` | none | - | - | - | `test_rain_noise.py` | a spectrum function | (a) evaluated once per spectrum grid |
| Receiver self-noise option | `sim/noise.py` / `sim/simulator.py` on branch pkg/w10-flsnoise | none | - | - | - | its own tests | not timed | (b) candidate; owned by `flsnoise` this wave |
| Receiver front end: limiting, recovery, AC coupling, ADC, channel errors, reference signal | `sim/receiver.py`: `apply_front_end`, `limit_stage`, `coupling_highpass`, `quantise`, `apply_channel_errors`, `add_reference_signal` | none | - | - | - | `test_receiver_analog_filter.py` | under 0.1 % | (b) low cost |
| Board clocks, INS | `sim/simulator.py`: `_set_board_clocks`, `_add_true_ins`; `core.PoseRingBuffer` | pose buffer C++ (`libs/sim/include/sonar/sim/pose_buffer.hpp`) | - | the kernel reads it | - | `test_realtime_kinematics.py` | negligible | (a) |
| Realtime tick host | `sim/realtime_host.py`, `sim/transport.py` | `core.PoseRingBuffer` | - | - | - | `test_realtime_sim_host.py` | orchestration | (a) orchestration per tick; the ping is the simulator's |
| Seabed rows, reflection coefficient | `configs` rows; `sim/propagation.py`: Rayleigh reflection | `libs/sim/src/paths.cpp`: `rayleigh_reflection` (`sim_rayleigh_reflection`) | - | - | - | `test_sim_cpp.py::test_rayleigh_coefficient_matches` | under 1 % | both |
| Ocean fronts, internal waves, bathymetry grids | `sim/ocean_fronts.py`, `sim/bathymetry.py` | none | - | - | - | `test_wakes_and_fronts.py` | per sector, small | (a) tables per scene; queried per sector |
| Measured channel replay, channel sounding | `sim/channel_replay.py`, `sim/channel_sounding.py` | none | - | - | - | their tests | analysis tools | (a) offline analysis |
| Environment and metocean feeds | `environment_feeds.py`, `metocean_feeds.py`, `envbuild.py` | none | - | - | - | their tests | once per scene | (a) |
| Calibration and fitting tools | `sim/sediment_fit.py`, `sim/noise_fit.py`, `k_clutter_fit.py`, `simcal.py`, `simcal_array.py`, `fls_open_cal.py` | none | - | - | - | their tests | offline | (a) offline fits, not per ping |

### 2.2 Reconstruction and the chains

| computation | NumPy / Python | C++ host | AVX2/OMP | CUDA | Metal | held equal by | class |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseband conversion, pulse compression | orchestration `recon/__init__.py`, `processing.py` | `libs/dsp` (pocketfft) | yes | cuFFT | written | `test_metal_backend.py` (text), CUDA suite | both |
| Backprojection: fan, stripmap, volume, range x bearing | `recon/fls.py`, `recon/sas.py`, `recon/volume.py`, `fls3d.py` (orchestration) | `libs/recon` | OpenMP | yes | written | `test_backproject.py`, `test_recon_profile.py`, CUDA suite | C++; SAS reconstruction owned by `sasambig` this wave |
| Imaging through a sound-speed profile | `recon/profile.py` (tables) | `sim_refracted_first_arrival_table`, `core.LiveImagingProfile` | - | yes | written | `test_live_imaging_profile.py` | both |
| Motion estimation (SAS): delays | `motion.py` (NumPy default, the reference) | C++ | - | opt-in | - | `test_motion.py`, `test_motion_delays.py` | both; NumPy default by the owner's choice |
| Live chain: every stage after recording | `live.py`, `detect.py`, `classify.py`, `multipath_depth.py`, `coverage.py`, `elevation.py`, `doppler.py`, `tonal.py` (engine `python`, the heavy parts call `core`) | `libs/live` (engine `cpp`, `sonar_live`) | OpenMP | yes (beamform, detector, Doppler, SBL) | written | `test_live_cpp.py` | both; MVDR and veto owned by `mvdr`; time-to-range mapping owned by `range` this wave |
| Record schema | `docs/RECORD_FORMAT.md` (1.1.0) | `libs/io` | - | - | - | `test_record.py` | owned by `range` (1.2.0 proposal) this wave |

### 2.3 Counts

| | count | items |
| --- | --- | --- |
| Python-only per-ping (b) | 17 | point targets / `Scene.evaluate`; per-path shadows; mesh roughness factor; wakes; time-spread taps; reverberation power setup; bistatic `ComponentSum`; relief `directional_power`; specular part; boundary laws (C++ exists, not wired); K texture; basin; ambient noise; receiver front end; Nx2-D sector loop; own-rays arrival assembly (`tracer`); own rays 3-D (`rays3d`) |
| Python-only, also for the device (c) | 2 | passive stream and tones (C++ host only); mesh PO/SBR (C++ host only) |
| Setup or offline (a), left in Python | 14 | coded-transmit bookkeeping, per-path aspect classes, mesh tessellation and builders, reverberation draws (random stream), passive series, rain spectrum, board clocks/INS, realtime host, ocean fronts/bathymetry tables, channel replay/sounding, feeds, calibration tools, environment builders, pose orchestration |
| Ported in this package | 1 | per-path pairing (`two_way_paths_by_pair`) |
| Owed by other agents of wave 10 | 4 | `tracer`: own-rays arrival assembly; `rays3d`: own rays 3-D; `flsnoise`: receiver self-noise; `refbathy`: refracted tier with a sloping bed (C++ twin of whatever is added) |

## 3. Ported in this package

### 3.1 Per-path pairing in one call (`sim/perpath.py` -> `libs/sim/src/paths.cpp` `two_way_paths_by_pair`)

Before: `per_path_two_way` called the C++ pairing once per (outbound ray, return ray) pair whose amplitudes differed
across pairs, from a double Python loop over sets reduced to one ray each: up to Ko x Kb calls a ping (1,225 calls at
35 rays, 6,135 calls at 105 rays). Now the C++ engine makes one call (`sim_two_way_paths_by_pair`) that pairs every
pair that ran with its own scatterer amplitudes and writes the rows in the loop's order (outbound ray, return ray,
point), with each pair's own choice of velocity (none; the scatterer's; one per end with range rates on either ray
column or exact ray Doppler). The arithmetic is `pair_paths`' own, in the same order, so the result is the loop's to
the bit: `tests/python/test_perpath_cpp.py` checks `np.array_equal` on q, p, amplitude, both velocities and the row
indices across static, moving, Lambert, normals, exact-Doppler and target-sound-speed cases, and that
`per_path_two_way` on the C++ engine makes one call and no per-pair call. The NumPy engine keeps the loop
(the reference); the two engines agree to the pairing's own tolerance (`rtol` 1e-12). No record moves (identical
rows in identical order into the same kernel).

Timing (`per_path_two_way` alone, the ImageSource + TimeSpread + sphere + cylinder scene of `test_timespread.py`, one
thread, ours): the loop it replaces cost 0.22 s at image order 3 (35 rays, 1,225 pairs) and 1.6 s at order 10 (105
rays, 6,135 pairing calls); on the shipped windy scene `flank_trial_sea_state_bubble` it was 0.16 s of a 274 s ping,
so this is a parity step more than a speed step.

### 3.2 `ComponentSum.add` in C++ (`sim/reverb_bistatic.py` -> `libs/sim/src/reverb_components.cpp`)

The reverberation power over relief and over a flat boundary accumulates each cell's power into (component, time bin)
tables with `ComponentSum.add`: 112,896 calls in one ping of `flank_target_1km_realenv`. On the C++ engine its sums are
`sim_component_sum_add`: every `numpy.bincount` sum (each bin's weights added to 0.0 in input order, then that sum
added to the table) is made the same way, so the tables are NumPy's to the bit (`tests/python/test_reverb_components_cpp.py`:
with and without Doppler bins, growing tables, a Doppler variance, NaN, zero and negative powers, times outside the
window; and a replay of 3,000 calls captured from the twin). The NumPy code stays the reference (`engine="numpy"`).
The twin's record is unchanged: SHA-256 `f22c67c4...de823` before and after. Measured (one thread, shared machine):
`add` 27.6 s -> 5.0 s a ping; the replayed calls 0.685 s -> 0.171 s (4.0x).

### 3.3 Mesh physical optics and SBR on CUDA (`libs/sim/src/mesh_cuda.cu`)

`MeshBvh::po_evaluate` and `sbr_evaluate` again for the device: one thread a facet or a ray tube, the LBVH traversal,
Moller-Trumbore and the planar-triangle phase integral in the host's order of operations, double precision. Reached by
`core.sim_mesh_po_evaluate` / `sim_mesh_sbr_evaluate(backend=core.Backend.Cuda)`; the simulator runs them on CUDA when
the ping runs on CUDA (`mesh_targets.set_device_for_ping`; `GPUSONAR_MESH_BACKEND=host` keeps them on the host). Held
to the host by `tests/python/test_mesh_cuda.py` (points 1e-9 m; amplitudes 1e-9 of the largest but for at most 0.1 %
of facets, edge-grazing occlusion decisions; the coherent sum 1e-6 relative): passed on an A10G. No Metal version (the
kernels need double precision): Metal pings keep the host kernels. *Superseded by `sonar-jc0k` (section 3.10).*

### 3.4 The CUDA echo kernel fills the device (`libs/sim/src/synth_cuda.cu`; Metal mirrored in source)

The owner, 2026-12-09: "make GPU as fast as possible (cuda and metal), by default. no need for bit for bit." The
default Stage B runs up to 16 pairs of a (tile, channel) at once, each into its own row, and adds the rows into the tile
sample by sample in path order; only pairs overlapping the tile are loaded; a channel's pairs are cut into path-order
segments when tiles x channels blocks do not fill the device (8 a multiprocessor), each summed into a zeroed partial
tile and added in segment order; pairs a batch come from a third of free device memory. Deterministic run to run (no
atomics). With one segment the record is the ordered kernel's to the bit; with segments the float32 sums are regrouped.
`GPUSONAR_SYNTH_KERNEL=ordered` keeps the one-pair-at-a-time kernel for checking. Metal: the same structure in
`synth_metal.metal` / `synth_metal.mm` (8 passband or 4 baseband pairs at once in 32 KB of threadgroup memory; segments
cut from the batch's path count): written, never compiled or run on Apple hardware (it passes the host C++14 syntax
check only).

Measured on an A10G (per-ping wall, ordered kernel -> new default, mean GPU utilisation; `tools/sim_stage_timing.py`
in `GPUSONAR_JOB=simtiming`, ours):

| scene | ordered kernel | new default |
| --- | --- | --- |
| `sas_minsas_speckle` (390 k points) | 12.5-16.8 s (61 %) | 4.2-4.3 s (46 %) |
| `sas_minsas_survey` (6.2 M points, dense bed) | 62.6-64.0 s (51 %) | 40.6-41.6 s (27 %) |
| `fls_120k_mesh_shipwreck` | 15.8-20.1 s (79 %) | 4.0-4.2 s (80 %) |
| `flank_patrol` | 7.4-10.8 s (71 %) | 5.6-7.2 s (68 %) |
| `fls_120k_transit` | 4.8-4.9 s (69 %) | 2.8-3.0 s (52 %) |

Host against device on a dense bed (`tests/python/test_synth_device_drift.py`, A10G): both add float32 terms, in a
different grouping. Bound (ours): a random walk of roundings, |device - host| <= 8 u sqrt(N) RMS_local (u = 2^-24, N the
pairs that overlap a sample). Measured: `sas_minsas_speckle`, N = 26,396: 1.48e-5 of the local RMS (bound 7.75e-5),
4.61e-6 of the peak; `sas_minsas_survey`, N = 109,490: 4.55e-5 (bound 1.58e-4), 5.79e-6 of the peak. The existing
host-vs-CUDA bounds of the suite are unchanged and pass (`Synth|Paths` ctest, `test_sim.py`, `test_sim_cpp.py`,
`test_refraction_device.py`, `test_sampled_engine.py`, `test_hfm_reseed.py` on the A10G).

On the survey the kernel is no longer the wall: at 41 s a ping with the device 27 % busy, about three quarters of a
ping is host work on 6.2 M static points (scene evaluation, shadow tests, beam floor, pairing, transfers).

### 3.5 Stage B, rounds 2 and 3 (`libs/sim/src/synth_cuda.cu`)

Round 2 replaced the rows with fixed-point accumulation (every value rounded to an int64 at a per-channel
power-of-two scale, summed with shared-memory integer atomics: exact, order-free). Correct (A10G drift on the
survey 4.53e-5 of the local RMS against the bound 1.58e-4; host emulation within 1e-7 of the peak) but slower where it
matters, so it is not the default (`GPUSONAR_SYNTH_KERNEL=fixed`): A10G per-ping wall, rows (round 2) -> fixed
(round 2): survey 13.9 -> 22.4 s, mesh FLS 4.1 -> 7.0 s, patrol 5.4-7.0 -> 9.0-9.9 s, FLS transit 3.0-3.3 -> 2.6 s,
speckle level (2.3 s). Round 3: rows is the default again, and a round zeroes and adds only the span its pairs reach
(the same terms in the same order). Kernel inputs on two scenes (counted on the CPU): `flank_patrol` 10,240 paths x 32
channels, a 64,000-sample pulse over 526 tiles (every pair fills about 125 tiles); `fls_120k_mesh_shipwreck` 332,961
paths x 128 channels, an 80-sample pulse over 10 tiles.

### 3.6 Shadow tests in C++ (`sim/scene.py` `Scene.visible` -> `libs/sim/src/occluders.cpp`)

One host ping of the dense survey (6.2 M bed points) spent 30.0 of 36.9 s in `Scene.visible` (NumPy, 18 sphere, box
and capsule occluders, twice a ping). `sim_scene_visible` repeats NumPy's arithmetic in its order (OpenMP over points):
NumPy's answers on all 6.2 M points for three sensors and on synthetic edge cases (`tests/python/test_scene_visible_cpp.py`),
14.82 s -> 0.95 s a call on one thread. On the A10G the survey went 41 -> 13.9 s a ping with it (round 2).

### 3.7 Passive tones and series on CUDA (`libs/sim/src/passive_cuda.cu`)

The host builds the knot plan, each ray's knot tables and shaped series; one device thread a (channel, sample) adds
the rays. On by default on a CUDA ping (`GPUSONAR_PASSIVE_BACKEND=host` keeps the host). A10G: record within 4.11e-8 of
its peak of the host kernels' (`tests/python/test_passive_cuda.py`, bound 1e-6); `flank_passive_moving_ships`
4.58-4.61 s (host) -> 1.61-1.86 s a ping (CUDA), the device 18 % busy: the rest is host work (series generation,
per-ray FFT shaping, array sums, ambient noise; about 1 s on one CPU thread). No Metal version (double-precision phase).
*Superseded by `sonar-jc0k` (section 3.10): the phase is carried in double-single on Metal.*

### 3.8 The D-378 C++ laws as the C++ engine's reverberation laws (`sim/laws_cpp.py`)

`reverberation_item_strength` returns, on the C++ engine, a closure over `sim_surface_strength` / `sim_bottom_strength`
(chapman_harris, kraus_surface, searay_bottom, bubble_layer_surface, dahl_1999_bistatic, bragg_capillary,
fluid_sediment mono- and bistatic); the NumPy engine keeps the Python laws; `GPUSONAR_SIM_LAWS=python` keeps them on the
C++ engine. Within 1e-10 relative (measured 1.09e-11 at worst; `tests/python/test_laws_cpp.py`). Before -> after on
`sst_sediment_reverb`, `flank_sst_shallow`, `fls_glints_on_sediment`, `fls_120k_transit`, `flank_12km_deep` (one ping):
bit for bit identical records. Re-pinned: two `test_reverb_bistatic.py` tests (exact on NumPy, 1e-10 on C++). Not
wired: the `ReverbPower` builder (`sim_build_reverb_power`), still the Python power setup. Pre-existing finding: the
D-378 parity test fails on the base checkout for `dahl_1999_bistatic` (2.0e-11 against its 1e-12).

### 3.9 The convolution seabed: whole ping in C++, on CUDA, Metal in source (`sonar-lnnh`)

The opt-in `synthesis: convolution` seabed (`python/gpusonar/sim/fast_seabed.py`) was NumPy around a C++ trains call
(cull, cone-limited shadow test and FFTs in NumPy on one core). Now, on the C++ engine, the whole ping is one call
(`core.SimConvSeabed.ping`, `libs/sim/src/conv_seabed.cpp`; the shared per-point and per-pair arithmetic is
`libs/sim/include/sonar/sim/conv_seabed.hpp`):

- host: OpenMP over points (cull, preparation), bins (pulse spectra) and elements (trains, pocketfft, decimation);
  against the NumPy engine 2.3e-16 to 5.4e-16 of the peak on five cases, 2.9e-13 behind a mesh occluder (bound 1e-6;
  `tests/python/test_conv_seabed_cpp.py`), the same points kept and pairs counted;
- CUDA (`libs/sim/src/conv_seabed_cuda.cu`): the bed uploaded once a run and kept on the device; the cull, the shadow
  tests of spheres, boxes and capsules, the preparation, a counting sort by time-compression bin, the pairs (one thread
  a pair, 64-bit fixed-point atomic sums: exact and order-free, so a record is the same run to run), the pulse
  spectra and batched cuFFT double-precision transforms (cuFFT: part of the CUDA toolkit, already linked by `libs/dsp`;
  `libs/sim` now links `CUDA::cufft` too; no new dependency). Against the host path on an A10G (job log `convgpu1`, at
  75c1612, two knots): small bed with occluders 1.07e-9 of the peak, `sas_minsas_speckle` bed 9.14e-9, `sas_minsas_survey`
  bed (6.16 M points, 1.9 M kept, 91 M pairs) 1.67e-8 (bound 1e-5, `tests/python/test_conv_seabed_device.py`), two
  CUDA runs bit-identical; the survey bed 0.41-0.42 s a ping on the device against 3.4-3.6 s on the box's 48 host cores
  (1 CPU core here: 16.7 s on 2 threads);
- Metal (`libs/sim/src/conv_seabed_metal.metal`, `.mm`): the pairs on the device in float with relative delays and float
  atomics; the cull, the spectra and the FFTs on the host (double precision; a float vDSP FFT would lose the 1e-6
  agreement). Never compiled or run on Apple hardware; its arithmetic (`libs/sim/include/sonar/sim/conv_seabed_float.hpp`)
  runs on the host as a test hook and agrees with the double path to 3.1e-6 of the peak (bound 1e-4);
- mesh occluders stay Python (their LBVH test, `sim/mesh_targets.py`) on the points the C++ beam floor keeps, passed in
  as a mask; `GPUSONAR_CONVBED_BACKEND=host` keeps the host C++ path on a CUDA or Metal ping;
- the earlier trains-only binding `sim_seabed_trains` is removed (the NumPy engine keeps `trains_numpy`, the reference).
- later in `sonar-lnnh`: the SAS default (a SAS scenario's seafloor takes this bed where supported), a second-order
  compression ramp on the whole 4-knot amplitude polynomial (6 trains; off-lobe record error -37 -> -58 dB; the CUDA
  bed 1.6 times slower than with 4 trains: survey 0.76 -> 1.21 s a ping, job log `convgpu8`), mesh-occluder shadows in
  C++ (`conv_seabed_mesh_hidden`: minsas wreck 1.20 -> 0.009 s a ping), and the opt-in raw mode behind
  `synthesis.static_scatterers: convolution` (`docs/tasks/SAS_IMAGE_QUALITY.md` section 14.5). The Metal kernel keeps
  the first-order ramp (`ramp_order` 0, forced in the binding) until it is ported: its port needs n_knots + 2 trains
  and the ramp r_1 = -i theta1, r_2 = -i theta2 - theta1^2 / 2 on every coefficient (`conv_pair`).

### 3.10 Metal versions of the passive, mesh and convolution-FFT paths (`sonar-jc0k`)

Every CUDA device path is listed against Metal in `docs/METAL.md`, section "Device path inventory". This package wrote
the Metal kernels a default `backend: metal` ping needed and ran on the host before: the passive tones and series
(`libs/sim/src/passive_metal.metal`; the phases and times in double-single, `libs/sim/include/sonar/sim/passive_float.hpp`)
and the mesh PO and SBR (`libs/sim/src/mesh_metal.metal`; float in a local frame, `libs/sim/include/sonar/sim/mesh_float.hpp`),
plus the convolution bed's FFTs and per-bin products (`libs/sim/include/sonar/sim/conv_fft_float.hpp`). Each kernel's
arithmetic is one header compiled both as MSL and as host C++; the host runs it (`metal_arithmetic=True`,
`GPUSONAR_PASSIVE_BACKEND=metal_emulation`, `GPUSONAR_MESH_BACKEND=metal_emulation`) and
`tests/python/test_metal_emulation.py` holds it against the double kernels. Never compiled or run on Apple hardware.
No host or CUDA result moves (the host and CUDA code paths are unchanged; the float host emulation of the convolution
bed, a test hook, now also emulates the float FFTs).

## 4. What other agents of wave 10 owe in C++

| agent | what | Python file | C++ status |
| --- | --- | --- | --- |
| `tracer` | own-rays arrival assembly (`_hat_arrivals`, `_pack`, `_beam_half_widths`): 78 + 23 + 2.5 s of the environment twin's 269 s ping | `sim/own_rays.py` | trace in C++, assembly Python only |
| `tracer` | any new option of the 2-D tracer added this wave | `sim/own_rays.py` | `libs/sim/src/own_rays.cpp` after NumPy validation |
| `rays3d` | the own 3-D ray tracer | `sim/own_rays3d.py` | none |
| `flsnoise` | receiver self-noise | `sim/noise.py`, `sim/simulator.py` | none (NumPy only) |
| `refbathy` | sloping bed on the refracted tier | `sim/refraction.py` | `libs/sim/src/refraction.cpp` must follow (the tier is held both-engine by `test_refraction_cpp.py`) |
| `mvdr` | MVDR and veto changes | `live.py`, `detect.py` | `libs/live` in the same package (`test_live_cpp.py`) |
| `range` | time-to-range mapping in the live chain | `live.py` | `libs/live` in the same package |

## 5. Plan for the rest (measured numbers, worst first)

1. **Environment twins over relief (21.7x slower than their base scene).** The ping is the reverberation power
   setup: 394 single-sector traces (105 s, C++), their arrival assembly in Python (`own_rays._hat_arrivals` 78 s,
   `_pack` 23 s; `tracer`), the bistatic component sums (`ComponentSum.add`, 32 s in 112,896 calls) and the relief
   loop's own work (12 s plus 21 s splitting arrays). Plan: (i) `tracer` moves the arrival assembly into
   `libs/sim/src/own_rays.cpp` beside `trace` (the largest single piece); (ii) `ComponentSum.add` and the per-(ray pair, chunk)
   loop of `reverb_relief.directional_power` become one C++ accumulation over all ray pairs of a chunk, with the
   bins and sums in the same order (bit for bit, as here); (iii) the sector traces run in parallel over sectors
   (independent), which the OpenMP loop inside each trace does not give when a sector has few rays.
2. **Passive streams on the device.** `synthesize_passive_tones` / `synthesize_passive_stream` are 97 % of a passive
   ping and run on the host only (OpenMP over channels). A CUDA kernel per (channel, sample) with the knot tables
   already built on the host is the natural port; a host-vs-CUDA test at a stated float tolerance, device-gated.
   Not started here: it cannot be run on this machine.
3. **Point-target evaluation in C++** (`Scene.evaluate`, `targets.py` shapes): 6-9 % of a SAS ping.
4. **Wire the D-378 C++ laws and `ReverbPower` builder** into the simulator behind the engine choice (parity, about
   0.5 % of an FLS ping).
5. **Mesh PO/SBR on the device**: 1.8 % of a mesh FLS ping on the host; worth it only once synthesis is on a device. Done on CUDA (section 3.3) and written for Metal (section 3.10).
