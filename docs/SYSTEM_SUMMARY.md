# System summary: what the suite has, what is used where, and what is not equivalent

Written 2026-12-04 for the owner's questions (issue `sonar-fbv4`), against the tree at `c0b6473` (decisions to
D-345). Every table between `system_summary:` markers is generated from the tree by `tools/system_summary.py`
(scenario, sonar and environment files, the files on disk, and code evidence found by pattern; no simulation, no
compiled module); `tests/python/test_system_summary.py` fails when a generated table differs from what the tool
gives now, or when a cited code line is no longer there. The prose around the tables is this package's reading of
the code and is not regenerated: when it and a table disagree, the table is right. How a ping is set up, with
diagrams, is [`SIMULATION_SETUP.md`](SIMULATION_SETUP.md).

**State through D-378 (updating the 2026-12-04 snapshot at `c0b6473`):** the long-range false-alarm default
(`sonar-cl0q`, `D-360` `cal_s350e7` + `tail_span_m: 60.0` moving `FLK-3` to `"met"`), the Mills cross `20` and `5`
degree beams (`D-350`), the HFM JSON regeneration and fetchers (`D-351`, `D-357`), the own curved-ray tracer at parity
with Bellhop (`sonar-1b94`, `D-355`, built in NumPy and C++ `libs/sim/src/own_rays.cpp` and switched on via
`propagation.paths: own` across all 35 `eigenray` scenarios in `D-361` with `paths: bellhop` kept as the credibility
oracle), `LiveChain` `imaging_profile: {mode: scene}` across all 23 backprojection deploy files (`D-353`, `D-359`,
`D-362`, `D-370` `20–97x` cold-start), `SPARC`-clean multi-caustic KMAH + $A_3/A_2$ regularisation in `refracted`
(`D-366`, `0` `xfail`s), `196.6x` C++20 `mesh_targets.cpp` + 2-stage zero-atomic GPU synthesis (`D-367`), `WorldTexture`
K-clutter (`D-371`), 3-D relief/sediment/surface scattering laws (`D-374`–`D-376`), sub-ping `PoseRingBuffer`
maneuvering & 3-D Fermat ray-triad Doppler (`D-377`), and C++20 `acoustic_laws.cpp` (`D-378`) are all built and tested.
The equivalence fixes for Section 2 landed in `sonar-kvjc` and `D-352`–`D-370`.

Nothing described here has run on a vehicle, the Flank boards, the owner's own data, Sensor Bridge hardware, a
Jetson or DGX Spark, or Apple hardware (Metal has never been compiled). Public open data sets were processed
(D-313, `docs/calibration/*.json`). That is the first limit of every statement below.

## 1. The owner's questions, answered directly

**"Are all docs and diagrams up to date? Do we have 2-D and 3-D diagrams of all scenarios?"** Every one of the
132 scenarios has all four committed views: the geometry figure (`docs/scenarios/<name>.png`), the 2-D ray and
signal page (`docs/figures/scenes/<name>.png`), the 3-D figure (`docs/figures/scenes/<name>_3d.png`) and the HTML
3-D page (`docs/figures/scenes/<name>.html`); the count is checked on disk by the tool (section 2, last line). The
files exist; whether each still matches its scenario file was not re-rendered here (that needs the simulator and,
for 40 scenes, Bellhop). The stale "NumPy only" label on `refracted` was fixed in `sonar-kvjc` (finding 12). The
engineering documents and architecture/primer/setup figures were updated through `D-378`; what still has no diagram,
and why, is listed in section 10.

**"Am I correct in saying we have our own engine for everything and the other programs are just oracles?"** Almost
everywhere now. Plainly:

- **Ours, everywhere:** the scene and target models (points, highlights, meshes with Kirchhoff/SBR in C++20
  `libs/sim/src/mesh_targets.cpp` and NumPy, `D-367`, seabed point patches, sub-ping maneuvering trajectories via
  `PoseRingBuffer`, `D-377`), the echo synthesis kernel (C++, host/CUDA/Metal, 2-stage zero-atomic on GPU, `D-367`),
  coarse acoustic boundary laws and reverberation power (`libs/sim/src/acoustic_laws.cpp`, `D-378`, plus `WorldTexture`
  K-clutter `D-371` and `D-374`–`D-376` relief/sediment/surface physics), noise, the receiver model, the record,
  five of the six propagation tiers on shipped scenarios (`free_field`, `image_source`, `sediment`, `refracted`, and
  all 35 `eigenray` scenarios via `propagation.paths: own` in NumPy and C++ `libs/sim/src/own_rays.cpp`, D-355 /
  D-361), every imaging and detection stage (including `imaging_profile: {mode: scene}` on Host/CUDA/Metal*, `D-362` /
  `D-370`), and both live-chain engines (Python and C++). The live chain runs no outside program; its own ray code
  (`libs/live/src/raytrace.cpp`, `python/gpusonar/raytrace.py`) gives depth, elevation and curved-ray pixel delays.
- **Not ours, inside the simulation:** in the `eigenray3d` tier (including opt-in 3-D relief reverberation via
  `Bellhop3DProvider.batched_eigenrays`, `D-374`, and when `eigenray` opts into `paths: bellhop`),
  Bellhop3D and Bellhop (GPL-3, Fortran, built by the CMake build, run as separate processes, never linked) compute
  the eigenrays (delays, amplitudes, angles, bounce counts) that the simulator then pairs and synthesises.
  6 of the 177 scenarios use `eigenray3d` on Bellhop3D (70 + 6, all Flank: all 70 `eigenray` scenarios run
  `ours (paths: own)` with converged `n_beams` kept for `paths: bellhop`, and 6 `eigenray3d` scenarios run Bellhop3D;
  the seventh `eigenray3d` scene, `flank_seamount_3d_own3d`, runs our own 3-D tracer, `paths: own3d`, opt-in, sonar-0r95;
  section 3; an own C++20 3-D horizontal-refraction ray tracer is tracked as `PROP-2` in `docs/FUTURE_WORK.md`).
  Bellhop also runs inside the depth planner when an environment has a sound-speed profile
  (`python/gpusonar/depthplan.py`, the design report's depth plans) and inside the environment figures
  (`python/gpusonar/viz/environment.py`).
- **Pure oracles (test side or separately run, never in a simulated result by default):** KRAKEN, KRAKENC + FIELD,
  BOUNCE, SCOOTER, SPARC (`D-343`, `0` expected failures since `D-366`) and PyRAM (imported by tests only).
  bellhopcxx and bellhopcuda are opt-in substitutes for Fortran Bellhop (they can run the tier when chosen;
  `GPUSONAR_BELLHOP_NO_FALLBACK=1` refuses them) and comparison oracles (`docs/tasks/BELLHOP_PROGRAMS.md`). Bellhop is
  also an oracle for our own `own_rays` (`35/35` parity, `D-355`/`D-361`) and `refracted` tiers, `raytrace.cpp`,
  `lloyd.py` and the image-source tier.
- **Where `own_rays` and `refracted` divide the work (`D-355`, `D-361`, `D-366`):** `own_rays` (`OwnRaysProvider`,
  `libs/sim/src/own_rays.cpp`) handles all 35 range-dependent `eigenray` scenes (`c(r, z)`, piecewise bathymetry,
  altimetry, `.brc` layered bottoms, and `Nx2D` 3-D bathymetry slicing). Meanwhile `refracted` (`RefractedProvider`,
  `libs/sim/src/refraction.cpp`) provides closed-form per-layer exact point-to-point curved paths through a depth-only
  profile $c(z)$ for FLS and SAS without a receiver grid: `D-366` fixed both faults `SPARC` had found in `D-343`
  (arbitrary-count `KMAH` turning-point phase `178.9 deg -> -1.1 deg` and smooth Airy/Fock $A_3/A_2$ near-grazing duct
  regularisation `+15.9 dB -> +1.5 dB`, leaving `0` `xfail`s in `tests/python/test_sparc_oracle.py`), while
  range-dependent water/beds stay with `own_rays` and lateral branch-cut head waves (`-40.9 dB` re direct in `SPARC`)
  remain wave-oracle physics.

**"Not everything was equivalent (no thermocline for FLS, no bottom type in some scenarios)."** The shipped scenes
no longer carry a profile that their tier drops (section 2: 0 silent, 0 warned), and every FLS and SAS thermocline
scene runs the `refracted` tier. Since `sonar-kvjc` a profile under `free_field`, `image_source` or `sediment` is said
on loading (`SiteNotSimulatedWarning`, finding 1), and so is every other site value a tier does not simulate; a test
holds the whole catalogue to it (`tests/python/test_site_equivalence.py`). What remains unequal is listed next.

## 2. What is not equivalent, worst first

Each finding names the code line, what is ignored and a one-line fix, and its status after `sonar-kvjc` (the owner,
2026-12-04: "can you fix all the equivalences?", then "switch them on directly in the existing scenes too"): what moved
on the shipped scenes is in `docs/RESULTS.md` ("Equivalence across families") and
`docs/benchmarks/equivalence_kvjc.json`.

<!-- system_summary:findings (generated by tools/system_summary.py: do not edit) -->
1. **A depth profile (thermocline) is silently dropped by free_field, image_source and sediment.** an environment with `profile` under these tiers runs at the one speed at the sonar; only `profiles_by_range` warns. Evidence: `python/gpusonar/sim/propagation.py:1423`, `python/gpusonar/sim/propagation.py:1425`, `python/gpusonar/environment.py:814`. Proposed fix: warn (or refuse unless `environment_overrides` names it) when env.profile is set and the tier has one speed; point to `refracted`. **Status:** done (sonar-kvjc): WARNED, a SiteNotSimulatedWarning naming `environment.profile` (E56, E57); an isovelocity profile is not said; no shipped scene warns.
2. **Wind / sea state does not reach the image_source and refracted paths.** site wind_speed (or sea_state) sets surface reverberation and noise but the bounce paths keep R = -1 unless the scene adds time_spread.surface; the Bellhop tiers apply the coherent loss (E11, E12). Evidence: `python/gpusonar/environment.py:873`, `python/gpusonar/sim/propagation.py:219`, `python/gpusonar/sim/refraction.py` (no `wind`). Proposed fix: apply acoustics.surface_coherent_reflection per surface bounce in ImageSourceProvider / RefractedProvider (opt-in key), or warn that the paths are flat. **Status:** done (sonar-kvjc): on by default on every tier with a surface as time_spread.surface (E70; the shipped image_source scenes of section 2 moved, docs/RESULTS.md; no Bellhop scene moved: each windy one states a flat surface); coherent-only by `propagation.surface_loss: coherent`, flat by `propagation.wind_speed: null`; WARNED with tilted planes (E58).
3. **free_field drops a site bed without a word.** a scenario with water_depth_m and bottom under free_field has no bottom path; reverberation and scene seafloor items still use the bed. Evidence: `python/gpusonar/sim/propagation.py:1423`. Proposed fix: warn when env has water_depth_m and the tier is free_field. **Status:** done (sonar-kvjc): WARNED (E63).
4. **environment.bubble_model is never read by the simulator.** the planners apply the bubble loss; the simulator applies one only when the scene repeats it by hand under time_spread.surface.bubble_loss_db (flank_12km_deep_sea_state_5 does; E55); a site with bubble_model and no such line simulates no bubble loss without a word. Evidence: `python/gpusonar/sim/simulator.py` (no `bubble_model`), `python/gpusonar/depthplan.py:180`, `python/gpusonar/sim/timespread.py:354`. Proposed fix: fill time_spread.surface.bubble_loss_db from environment.bubble_model in apply_to_scenario when time_spread.surface is set, and warn when it is not. **Status:** done (sonar-kvjc): taken from the environment with time_spread.surface (E59), WARNED without it (E60); no shipped scene moves.
5. **Environment dict bottoms lose shear and layers under eigenray / eigenray3d.** apply_to_scenario copies speed, density, attenuation only; `shear_speed`, `layers` of an inline environment bottom are dropped for Bellhop while image_source and refracted honour them. Evidence: `python/gpusonar/environment.py:977`. Proposed fix: pass the whole dict as propagation.environment.bottom (OceanEnvironment accepts shear and layers). **Status:** done (sonar-kvjc): shear and layers passed (E61); no shipped scene has them inline, so none moves.
6. **sediment tier (penetration: constant) ignores the environment's bottom.** only `sediment_speed` and a constant transmission are used; the site's sediment does not set the buried echo. Evidence: `python/gpusonar/environment.py:931`. Proposed fix: warn when env.bottom is set and penetration is constant. **Status:** done (sonar-kvjc): WARNED (E62).
7. **Mesh echoes take one aspect for every path pair.** Kirchhoff/SBR amplitudes are computed from the straight (refracted: earliest curved) geometry and reused on surface/bottom/Bellhop paths that arrive from other directions. Evidence: `python/gpusonar/sim/simulator.py:437`. Proposed fix: evaluate the facets per eigenray pair (launch/arrival directions), at least for the first bounce order. **Status:** done (sonar-kvjc): per pair of first-order legs (E68), default on, opt-out synthesis.per_path_targets: false; refracted: per pair along each leg's Snell-refracted arrival, default since sonar-rwcl (E71; synthesis.per_path_refracted: false for the earliest curved path); with exact_ray_doppler, target pose ticks and the cross-ping ghosts too since sonar-rwcl.
8. **Shadows are tested on the straight line only (all tiers but refracted).** a scatterer visible on the straight line keeps every bounce/Bellhop path; one hidden keeps none. Evidence: `python/gpusonar/sim/simulator.py:479`, `python/gpusonar/sim/simulator.py:474`. Proposed fix: test occlusion along each path's legs (image points / Bellhop launch angles). **Status:** done (sonar-kvjc): each leg's unfolded path (E69), default on, opt-out synthesis.per_path_shadows: false; sediment and tilted planes keep the straight line; refracted: each ray's own curved polyline, default since sonar-rwcl (E71).
9. **Bellhop3D silently ignores altimetry.** propagation.environment.altimetry is written for Bellhop (2-D) only; the 3-D writer has no such field. Evidence: `python/gpusonar/sim/bellhop3d.py:478`, `python/gpusonar/sim/bellhop.py:483`. Proposed fix: refuse altimetry under eigenray3d. **Status:** done (sonar-kvjc): REFUSED (E18).
10. **The live chain (FLS deploy and long-range) has no sound-speed-profile imaging option.** FLS fan and SAS offer the opt-in correction; the live chain images with one speed per ping. Evidence: `python/gpusonar/live.py:161`, `python/gpusonar/recon/fls.py:150`, `python/gpusonar/recon/sas.py:481`. Proposed fix: port recon/profile.py tables to the live chain's backprojection (both engines), opt-in. **Status:** done (D-353, D-359, D-362, D-370): chain.imaging_profile: {mode: scene} enabled across all 23 shipped backprojection deploy files on Host, CUDA (+ cuda_graph) and Metal* (< 5 ms flat fast path, 59.9 ms cold / 81.0 ms L4 12 km); sweep_bank fusion tracked in LIVE-1.
11. **22 scenes put z = 0 at the seabed, not the sea surface.** every free_field SAS and mesh FLS scene and the sediment pair place the platform at negative z over a bed at z = 0 (no surface exists in those tiers, so nothing is wrong today); switching such a scene to image_source, refracted or a Bellhop tier would put the sea surface on the seabed, and nothing refuses it. Evidence: `python/gpusonar/sim/propagation.py:1423`, `python/gpusonar/sim/scene.py:647`. Proposed fix: refuse a platform or scatterer at z < 0 when the tier has a surface (surface_z = 0), and state the frame in each scene's header. **Status:** done (sonar-kvjc): REFUSED (E66); no shipped scene is refused. Done (sonar-x1jp, D-352): the 22 scenes re-framed to z = 0 at the surface with a stated water depth (ours); their record data are unchanged to 2e-7 of the peak (float32 samples), the pose z moved by the depth (tests/python/test_surface_frame.py).
12. **Stale labels say the refracted tier is NumPy only.** both engines run it since D-332; the 2-D scene pages print 'NumPy only' and the engine docstring omits refracted. Evidence: `python/gpusonar/viz/trace.py:890`, `python/gpusonar/sim/propagation.py:1404`, `python/gpusonar/sim/engine.py:32`. Proposed fix: change the three texts (the pages then need redrawing). **Status:** done (sonar-kvjc): texts changed (E30, E31, E50).
<!-- /system_summary:findings -->

Scenario-level facts from the tree (computed per scenario):

<!-- system_summary:attention (generated by tools/system_summary.py: do not edit) -->
- **profile present, tier runs one speed (silent): 0**
- **profile present, tier runs one speed (warned): 0**
- **site wind > 0 but the paths' surface is flat with no loss (image_source, refracted: silent): 0**
- **site wind > 0 but the paths' surface is flat with no loss (image_source, refracted: said on loading; `propagation.wind_speed: site` puts it on the paths): 0**
- **image_source paths with the site's coherent surface loss (propagation.wind_speed): 0**
- **site wind > 0, Bellhop paths flat by a stated environment_overrides: 46**: `fjord_static_trial_2row`, `fjord_static_trial_3row`, `fjord_testauv_trial_1row`, `flank_12km`, `flank_12km_2row`, `flank_12km_3row`, `flank_12km_doppler`, `flank_12km_gaussbeam`, `flank_12km_large_submerged`, `flank_12km_large_submerged_tone`, `flank_12km_ocean_front`, `flank_12km_summer_profile`, `flank_12km_summer_profile_unmeasured`, `flank_12km_two_ships`, `flank_12km_txpattern`, `flank_12km_winter_profile`, `flank_12km_woa_boston_mass_bay_summer`, `flank_12km_woa_boston_mass_bay_winter`, `flank_12km_woa_giuk_denmark_strait_summer`, `flank_12km_woa_giuk_denmark_strait_winter`, `flank_12km_woa_giuk_iceland_faroe_summer`, `flank_12km_woa_giuk_iceland_faroe_winter`, `flank_12km_woa_med_east_levantine_summer`, `flank_12km_woa_med_east_levantine_winter`, `flank_12km_woa_med_west_gulf_of_lion_summer`, `flank_12km_woa_med_west_gulf_of_lion_winter`, `flank_12km_woa_sydney_shelf_summer`, `flank_12km_woa_sydney_shelf_winter`, `flank_env_deep_silt_1000m`, `flank_env_deep_silt_1000m_woa`, `flank_env_gravel_30m`, `flank_env_gravel_30m_woa`, `flank_env_summer_mud_60m`, `flank_env_summer_mud_60m_spline`, `flank_env_summer_mud_60m_woa`, `flank_env_winter_sand_200m`, `flank_env_winter_sand_200m_woa`, `flank_far_mover`, `flank_far_mover_doppler`, `flank_patrol`, `flank_patrol_doppler`, `flank_patrol_doppler_tone`, `flank_patrol_doppler_underway`, `ssp_front_static_trial_2row`, `ssp_front_testauv_trial_1row`, `ssp_thermocline_static_trial_3row`
- **free_field with a site bed (bed not in paths; said on loading): 7**: `fls_120k_cluttered_seabed`, `fls_120k_cluttered_seabed_line`, `fls_120k_cross_narrow_avoidance`, `fls_120k_rough_surface`, `fls_330k_3d_avoidance`, `sas_auv_multipath_free`, `sst_sediment_reverb`
- **free_field with a site bed (bed not in paths; silent): 0**
- **scene seafloor depth differs from the site bed: 0**
- **seabed-origin frame (platform at z < 0: z = 0 is the bed, not the surface): 0**
- **no `fidelity:` key (free_field by default): 0**
- **environment.bubble_model set but not simulated: 0**
- **environment.bubble_model taken from the environment by time_spread.surface: 1**: `flank_trial_sea_state_bubble`
- **environment.bubble_model repeated by hand under time_spread.surface.bubble_loss_db: 1**: `flank_12km_deep_sea_state_5`
- **loading the scenario warns: 7**: `fls_120k_cluttered_seabed`, `fls_120k_cluttered_seabed_line`, `fls_120k_cross_narrow_avoidance`, `fls_120k_rough_surface`, `fls_330k_3d_avoidance`, `sas_auv_multipath_free`, `sst_sediment_reverb`
- **a site value the tier does not simulate, said on loading (SiteNotSimulatedWarning, sonar-kvjc): 7**: `fls_120k_cluttered_seabed`, `fls_120k_cluttered_seabed_line`, `fls_120k_cross_narrow_avoidance`, `fls_120k_rough_surface`, `fls_330k_3d_avoidance`, `sas_auv_multipath_free`, `sst_sediment_reverb`
- **a site value the tier does not simulate, stated under environment_overrides: 20**: `fls_120k_mesh_shipwreck`, `fls_330k_mesh_shipwreck`, `fls_400k_mesh_shipwreck`, `fls_750k_mesh_harbour_hull`, `fls_glints_on_sediment`, `harbour_fls_750k`, `minefield_sas`, `rail_cylinder_glint`, `rail_objects`, `rail_points`, `rail_position_errors`, `sas_minsas_boulder_field`, `sas_minsas_mesh_shipwreck`, `sas_minsas_rocky_ripples`, `sas_minsas_speckle`, `sas_minsas_survey`, `sas_uhf_mesh_shipwreck`, `seafloor_objects_fls`, `stripmap_points`, `wreck_sas`
- **scenarios missing a committed view (geometry, 2-D page, 3-D, HTML): 45**; `asiaex_dahl_2004_realenv`: 2-D page, HTML; `flank_12km_gaussbeam`: 2-D page, HTML; `flank_12km_ocean_front_wind`: 2-D page, HTML; `flank_12km_summer_profile`: 2-D page, HTML; `flank_12km_summer_profile_unmeasured`: 2-D page, HTML; `flank_12km_txpattern`: 2-D page, HTML; `flank_12km_wind`: 2-D page, HTML; `flank_12km_winter_profile`: 2-D page, HTML; `flank_12km_woa_boston_mass_bay_summer`: 2-D page, HTML; `flank_12km_woa_boston_mass_bay_winter`: 2-D page, HTML; `flank_12km_woa_giuk_denmark_strait_summer`: 2-D page, HTML; `flank_12km_woa_giuk_denmark_strait_winter`: 2-D page, HTML; `flank_12km_woa_giuk_iceland_faroe_summer`: 2-D page, HTML; `flank_12km_woa_giuk_iceland_faroe_winter`: 2-D page, HTML; `flank_12km_woa_med_east_levantine_summer`: 2-D page, HTML; `flank_12km_woa_med_east_levantine_winter`: 2-D page, HTML; `flank_12km_woa_med_west_gulf_of_lion_summer`: 2-D page, HTML; `flank_12km_woa_med_west_gulf_of_lion_winter`: 2-D page, HTML; `flank_12km_woa_sydney_shelf_summer`: 2-D page, HTML; `flank_12km_woa_sydney_shelf_winter`: 2-D page, HTML; `flank_bottom_chalk`: 2-D page, HTML; `flank_bottom_moraine`: 2-D page, HTML; `flank_deep_chen_millero`: 2-D page, HTML; `flank_env_deep_silt_1000m_wind`: 2-D page, HTML; `flank_env_deep_silt_1000m_woa`: 2-D page, HTML; `flank_env_gravel_30m_wind`: 2-D page, HTML; `flank_env_gravel_30m_woa`: 2-D page, HTML; `flank_env_summer_mud_60m_spline`: 2-D page, HTML; `flank_env_summer_mud_60m_wind`: 2-D page, HTML; `flank_env_summer_mud_60m_woa`: 2-D page, HTML; `flank_env_winter_sand_200m_wind`: 2-D page, HTML; `flank_env_winter_sand_200m_woa`: 2-D page, HTML; `flank_passive_moving_ships_realenv`: 2-D page, HTML; `flank_patrol_wind`: 2-D page, HTML; `flank_rain_100mmh`: 2-D page, HTML; `flank_rain_25mmh`: 2-D page, HTML; `flank_seamount_3d_own3d`: 2-D page, HTML; `flank_target_1km_realenv`: 2-D page, HTML; `flank_target_5km_realenv`: 2-D page, HTML; `flank_trial_1000m_realenv`: 2-D page, HTML; `fls_120k_thermocline_terrace`: 2-D page, HTML; `fls_120k_transit_realenv`: 2-D page, HTML; `fls_170k_traffic_realenv`: 2-D page, HTML; `sas_auv_mesh_multipath_realenv`: 2-D page, HTML; `sas_auv_multipath_realenv`: 2-D page, HTML
<!-- /system_summary:attention -->

## 3. The scenarios in numbers

Family is the sonar's `mode` (`fls`, `sas`, `flank`); `flank` sonars (the 32-hydrophone flank line, the Flank
boards and faces) feed the long-range live chain. A scenario's tier is its `fidelity` after its `base:` chain.

<!-- system_summary:counts (generated by tools/system_summary.py: do not edit) -->
177 scenario files in `configs/scenarios/`.

| family | scenarios |
| --- | --- |
| FLS | 43 |
| SAS | 24 |
| long-range | 110 |

| tier | scenarios | paths computed by | of them by default (no `fidelity:` key) |
| --- | --- | --- | --- |
| free_field | 45 | ours | 0 |
| image_source | 35 | ours | 0 |
| sediment | 2 | ours | 0 |
| refracted | 18 | ours | 0 |
| eigenray | 70 | ours (paths: own) | 0 |
| eigenray3d | 7 | Bellhop3D (GPL-3, separate process); ours (paths: own3d) | 0 |

| family | free_field | image_source | sediment | refracted | eigenray | eigenray3d |
| --- | --- | --- | --- | --- | --- | --- |
| FLS | 20 | 9 | 0 | 14 | 0 | 0 |
| SAS | 16 | 2 | 2 | 4 | 0 | 0 |
| long-range | 9 | 24 | 0 | 0 | 70 | 7 |

Scenarios whose water is not isovelocity: 58 (FLS, SAS, long-range); of them the profile acts in the paths in 58.
Scenarios with a mesh target: 14 (FLS 9, SAS 4, long-range 1); sonars with a mesh scene: flank_testauv_1row, fls_120k_cross, fls_330k_cross, fls_400k_cross, fls_750k_cross, sas_auv, sas_minsas120, sas_uhf_600k.
Sonars named by a scenario with no mesh scene: flank_32, flank_4x8, flank_8, flank_8_low, flank_array, flank_face_1row, flank_long_range, flank_long_range_2row, flank_long_range_3row, flank_long_range_3row_clocks, flank_static_2row_clocks, flank_static_3row, flank_static_3row_clocks, flank_testauv_1row_clocks, fls_120k, fls_170k_cross, fls_300k_cross, fls_330k_3d, l12_5d, p4_2v, sas_rail, subbottom.
<!-- /system_summary:counts -->

## 4. Capability matrix

### 4.1 Simulation, per tier

A tier is family-free: one row serves FLS, SAS and long-range. The column heading lists the families that have a
scene on that tier. Words: **yes** honoured; **REFUSED** an error says so; **IGNORED** silently not applied (the
worst kind); **WARNED** applied otherwise with a warning; **approx** applied with a stated approximation;
**n/a** the tier has no such thing. [E-numbers] are the evidence lines of section 4.3.

Engines and backends, for every row unless the row says otherwise: the path providers of the four own tiers exist in
NumPy and C++ (`refracted` in both since D-332); the pairing and reverberation in both; echo synthesis of analytic
pulses (CW, LFM, HFM, Gaussian) is the C++ kernel only, so the "NumPy engine" still runs it [E29], and sampled
pulses have a NumPy reference too; mesh facets, shadows and scene evaluation are one NumPy implementation shared by
both engines [E23]. The kernels run on host (OpenMP), CUDA and Metal (written, never compiled); Bellhop and
Bellhop3D run on the CPU as processes.

<!-- system_summary:capabilities (generated by tools/system_summary.py: do not edit) -->
| group | feature | free_field (FLS, SAS, long-range) | image_source (FLS, SAS, long-range) | sediment (SAS) | refracted (FLS, SAS) | eigenray (long-range) | eigenray3d (long-range) | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| water | depth-only sound-speed profile (thermocline) | WARNED [E56] | WARNED [E56] | WARNED [E56] | yes [E4] | yes | yes | free_field, image_source and sediment run at the one speed at the sonar; a depth profile there is said ([E56], [E57]: once per scenario, the key named; environment_overrides states it instead) since sonar-kvjc; before, nothing was said |
| water | range-dependent profile (profiles_by_range) | WARNED [E3] | WARNED [E3] | WARNED [E3] | WARNED [E3] | yes | REFUSED [E5] | warned tiers run one speed |
| water | 3-D ocean front / internal waves | n/a | n/a | n/a | n/a | yes [E45] | REFUSED [E46] | eigenray: per-azimuth 2-D sections (Nx2-D), not 3-D rays |
| bottom | a bed in the paths (flat) | WARNED [E63] | yes | approx (interface, no reflection) | yes | yes | yes | free_field: a site water depth and bottom are not in the paths, said on loading since sonar-kvjc (reverberation and scene seafloor still use them) |
| bottom | named sediment / fluid half-space | WARNED [E63] | yes | WARNED unless penetration fluid/rough [E6] [E62] | yes | yes | yes |  |
| bottom | elastic bottom (shear) | WARNED [E8] | yes | opt-in elastic_shear [E49] | yes | yes (named row; environment dict shear since sonar-kvjc [E61]) | yes (named row; dict shear [E61]) |  |
| bottom | layered sediment | WARNED [E63] | yes (bottom.layers) | REFUSED [E37] | yes | .brc yes; environment dict layers since sonar-kvjc [E61] | .brc yes; dict layers [E61] |  |
| bottom | tilted bed, walls | n/a | yes | n/a | REFUSED [E9] | range profile only [E38] | yes (3-D grid) |  |
| bottom | 3-D bathymetry | n/a | n/a | n/a | n/a | Nx2D per-bearing slices (D-355); radial fallback [E38] | yes (incl. batched 3-D relief reverb, D-374) |  |
| surface | surface reflection in the paths | n/a (none) | yes, flat R = -1 [E36] | n/a (none) | yes, flat R = -1 | yes (vacuum) | yes (vacuum) |  |
| surface | wind speed / sea state: coherent surface loss on bounce paths | n/a | yes by default as time_spread.surface [E70]; coherent-only by propagation.surface_loss: coherent [E13] [E67]; flat by propagation.wind_speed: null; WARNED with tilted planes [E58] | n/a | yes by default as time_spread.surface [E70] (no coherent-only form: WARNED [E64]; no wind in the tier itself [E14]) | yes by default as time_spread.surface [E70]; Bellhop's coherent factor by surface_loss: coherent [E11] | as eigenray [E70] [E12] | sea_state becomes wind_speed everywhere (acoustics.resolve_sea_state); on by default since the owner's decision of 2026-12-04, energy-aware since sonar-kvjc step A: the coherent part on the ray, the incoherent rest spread after it (sim/timespread.py) |
| surface | surface roughness, time and Doppler spread (time_spread.surface) | n/a (no bounce) | yes; REFUSED with tilted planes [E19] | n/a | yes | yes | yes; relief WARNED [E44] | opt-in (+ SPACE'08 slope_tail: two_scale, D-376, and C++20 sim_timespread_params, D-378); rms_wave_height_m reaches only this wrapper ([E54]), not the paths ([E53]) |
| surface | bubble layer loss (environment.bubble_model) | n/a | yes with time_spread.surface (taken from the environment [E59], applied [E55]); WARNED without it [E60] | n/a | yes with time_spread.surface (taken from the environment [E59], applied [E55]); WARNED without it [E60] | yes with time_spread.surface (taken from the environment [E59], applied [E55]); WARNED without it [E60] | yes with time_spread.surface (taken from the environment [E59], applied [E55]); WARNED without it [E60] | read by the planners (depthplan, coverage, multipath_depth: [E16]); the simulator applies it at each surface bounce of the time-spread paths (no reader in simulator.py, [E15]) |
| surface | altimetry (wave shape) | n/a | n/a | n/a | n/a | yes, opt-in via propagation.environment.altimetry [E17] | REFUSED [E18] | a scene sea_surface item ([E41]) adds facets that scatter; it does not move the reflecting surface |
| surface | surface reverberation (chapman_harris, kraus_surface, bubble_layer_surface, dahl_1999_bistatic, bragg_capillary) | yes [E43] | yes [E43] | yes [E43] | yes [E43] | yes [E43] | yes [E43] | scattering-function method through the tier's eigenrays (Python & C++20 acoustic_laws, D-376, D-378); flat boundary ([E39]) |
| surface | wind-driven ambient noise (Wenz) | yes [E42] | yes [E42] | yes [E42] | yes [E42] | yes [E42] | yes [E42] | receiver stage, tier-free |
| surface | metocean wind and wave feeds (D-342) | opt-in, builds the environment | opt-in, builds the environment | opt-in, builds the environment | opt-in, builds the environment | opt-in, builds the environment | opt-in, builds the environment | Python only; NDBC & Open-Meteo run live in D-348 |
| targets | mesh targets (Kirchhoff PO, SBR, material) | yes | yes per first-order leg pair [E68]; higher orders: straight-line aspect | yes, the refracted leg's aspect [E68] | yes per first-order leg pair along each Snell-refracted arrival [E68], default since sonar-rwcl [E71]; per_path_refracted: false: curved-path aspect at centroid [E48] | yes per first-order leg pair [E68] (classes by bounce counts) | as eigenray [E68] | since sonar-kvjc (synthesis.per_path_targets, default on; false: one straight-line aspect on every pair, [E20]) a rigid target is evaluated per pair of first-order legs; C++20 OpenMP 196.6x default since D-367 (NumPy reference kept, [E23]) |
| targets | mesh / occluder shadows | yes, straight line [E21] | yes, each leg's unfolded path [E69]; tilted planes: straight line | approx: straight line | yes, each ray's own curved polyline [E69], default since sonar-rwcl [E71]; per_path_refracted: false: earliest curved path [E22] | approx: each leg unfolded straight between z = 0 and the depth [E69] | as eigenray over a level bed [E69]; relief: straight line | since sonar-kvjc (synthesis.per_path_shadows, default on; false: the straight line for every path, [E21]) |
| targets | boundary reverberation | yes | yes; tilted bed REFUSED [E24] | yes | yes | yes | yes | WorldTexture K-clutter (D-371), multi-bounce/bistatic 3-D relief + batched Bellhop3D (D-374), spectral_3d/book_1d (D-375), and C++20 acoustic_laws (D-378) |
<!-- /system_summary:capabilities -->

### 4.2 Reconstruction and chains, per family

<!-- system_summary:chain (generated by tools/system_summary.py: do not edit) -->
| feature | FLS fan | FLS live chain | 3-D FLS | SAS | long-range live chain | note |
| --- | --- | --- | --- | --- | --- | --- |
| sound-speed profile in imaging | opt-in sound_speed_profile, needs image_depth [E25] [E47] | yes: imaging_profile: {mode: scene} across all 9 FLS deploy files [E27] (D-353, D-359, D-362, D-370) | opt-in, backproject method only [E28] | opt-in [E26] | yes: imaging_profile: {mode: scene} across all 14 Flank deploy files [E27] (D-359, D-362, D-370; sweep_bank fusion open, LIVE-1); depth by the ray ladder |  |
| bottom type in the chain | not used | not used | not used | volume imaging: sediment speed only | multipath depth uses surface/bottom geometry |  |
| backends | host, CUDA, Metal* | host, CUDA, Metal* | host, CUDA, Metal* | host, CUDA, Metal*; motion delays CUDA opt-in | host, CUDA, Metal* | * Metal: written, never compiled or run |
<!-- /system_summary:chain -->

### 4.3 Evidence (line numbers as found in the tree now)

<!-- system_summary:evidence (generated by tools/system_summary.py: do not edit) -->
- [E1] `python/gpusonar/sim/propagation.py:1423`
- [E2] `python/gpusonar/sim/propagation.py:1425`
- [E3] `python/gpusonar/environment.py:814`
- [E4] `python/gpusonar/environment.py:916`
- [E5] `python/gpusonar/sim/bellhop3d.py:475`
- [E6] `python/gpusonar/environment.py:931`
- [E7] `python/gpusonar/environment.py:977`
- [E8] `python/gpusonar/sim/propagation.py:1421`
- [E9] `python/gpusonar/sim/refraction.py:774`
- [E10] `python/gpusonar/environment.py:873`
- [E11] `python/gpusonar/sim/bellhop.py:1310`
- [E12] `python/gpusonar/sim/bellhop3d.py:713`
- [E13] `python/gpusonar/sim/propagation.py:219`
- [E14] `python/gpusonar/sim/refraction.py` (no `wind`)
- [E15] `python/gpusonar/sim/simulator.py` (no `bubble_model`)
- [E16] `python/gpusonar/depthplan.py:180`
- [E17] `python/gpusonar/sim/bellhop.py:483`
- [E18] `python/gpusonar/sim/bellhop3d.py:478`
- [E19] `python/gpusonar/sim/timespread.py:1460`
- [E20] `python/gpusonar/sim/simulator.py:437`
- [E21] `python/gpusonar/sim/simulator.py:479`
- [E22] `python/gpusonar/sim/simulator.py:474`
- [E23] `python/gpusonar/sim/mesh_targets.py:30`
- [E24] `python/gpusonar/sim/simulator.py:1315`
- [E25] `python/gpusonar/recon/fls.py:150`
- [E26] `python/gpusonar/recon/sas.py:481`
- [E27] `python/gpusonar/live.py:161`
- [E28] `python/gpusonar/fls3d.py:916`
- [E29] `python/gpusonar/sim/engine.py:7`
- [E30] `python/gpusonar/viz/trace.py:890`
- [E31] `python/gpusonar/sim/propagation.py:1404`
- [E32] `python/gpusonar/sim/bellhop.py:1320`
- [E33] `tests/python/test_sparc_oracle.py:513`
- [E34] `tests/python/test_sparc_oracle.py:551`
- [E35] `python/gpusonar/sim/scene.py:647`
- [E36] `python/gpusonar/sim/propagation.py:199`
- [E37] `python/gpusonar/sim/propagation.py:869`
- [E38] `python/gpusonar/sim/bellhop.py:929`
- [E39] `python/gpusonar/sim/reverb.py:40`
- [E41] `python/gpusonar/sim/scene.py:734`
- [E42] `python/gpusonar/environment.py:1141`
- [E43] `python/gpusonar/environment.py:748`
- [E44] `python/gpusonar/sim/timespread.py:1474`
- [E45] `python/gpusonar/sim/bellhop.py:995`
- [E46] `python/gpusonar/sim/own_rays3d.py:1667`
- [E47] `python/gpusonar/recon/fls.py:73`
- [E48] `python/gpusonar/sim/refraction.py:1165`
- [E49] `python/gpusonar/sim/propagation.py:868`
- [E50] `python/gpusonar/sim/engine.py:32`
- [E51] `python/gpusonar/metocean_feeds.py:95`
- [E53] `python/gpusonar/sim/propagation.py` (no `rms_wave_height|rms_height`)
- [E54] `python/gpusonar/environment.py:1068`
- [E55] `python/gpusonar/sim/timespread.py:354`
- [E56] `python/gpusonar/environment.py:826`
- [E57] `python/gpusonar/environment.py:689`
- [E58] `python/gpusonar/environment.py:877`
- [E59] `python/gpusonar/environment.py:1082`
- [E60] `python/gpusonar/environment.py:1095`
- [E61] `python/gpusonar/environment.py:983`
- [E62] `python/gpusonar/environment.py:849`
- [E63] `python/gpusonar/environment.py:842`
- [E64] `python/gpusonar/environment.py:907`
- [E65] `python/gpusonar/sim/propagation.py:314`
- [E66] `python/gpusonar/environment.py:774`
- [E67] `python/gpusonar/environment.py:870`
- [E68] `python/gpusonar/sim/perpath.py:217`
- [E69] `python/gpusonar/sim/perpath.py:194`
- [E70] `python/gpusonar/environment.py:789`
- [E71] `python/gpusonar/sim/simulator.py:1366`
<!-- /system_summary:evidence -->

## 5. Backends: what runs where, and how each is tested

The rows are `tools/architecture_diagrams.py` `STAGES` and `METAL_STAGES` (held to the code by
`tests/python/test_architecture.py`), printed here so that one table serves both documents.

<!-- system_summary:backends (generated by tools/system_summary.py: do not edit) -->
| group | stage | host | CUDA | Metal | reached by |
| --- | --- | --- | --- | --- | --- |
| Simulator | Ocean & seabed feeds (WOA23, Argo, GEBCO, CRUST1.0) | Python (h5py, NumPy) | - | - | `environment_feeds, fetch_environment.py` |
| Simulator | 3-D triangle meshes: Kirchhoff PO, SBR & shadows | C++20 OpenMP (NumPy kept) | - | - | `sim.mesh_targets, libs/sim/src/mesh_targets.cpp` |
| Simulator | Echo synthesis (every scatterer, path and channel) | C++ AVX2/OpenMP | 2-stage zero-atomic, CUDA | synth_metal (never compiled) | `core.synthesize_into(backend=)` |
| Simulator | Paths: free field, images, sediment & own_rays 2-D | C++20 (NumPy kept) | - | - | `sim.propagation, own_rays (paths: own, D-361)` |
| Simulator | Paths: refracted (curved, depth-only profile; opt-in) | C++ and NumPy | - | - | `sim.refraction (fidelity: refracted)` |
| Simulator | Paths: Bellhop, Bellhop3D & wave oracles | external programs | - | - | `sim.bellhop(.brc), bellhop3d; test_wave_oracles` |
| Simulator | Coarse boundary/volume laws & ReverbPower builder | C++20 OpenMP (Python kept) | - | - | `libs/sim/src/acoustic_laws.cpp, sim.{bottom,surface}` |
| Simulator | Boundary reverberation: sum over sectors into channels | C++ kernel (NumPy kept) | same kernel, CUDA | reverb_metal (never compiled) | `sim.reverb(backend=, engine=)` |
| Simulator | Ambient noise, analog filter, impairments, ADC | NumPy / SciPy | - | - | `sim.noise, sim.receiver, ambient` |
| Conditioning | Baseband conversion, pulse compression | C++ (pocketfft) | cuFFT | pulse_compression_metal (never compiled) | `recon.prepare(backend=)` |
| Conditioning | Calibration, TVG, whitening, median TVG, DRC | C++ | - | - | `core.whiten, core.drc ...` |
| Conditioning | Decimate first, board synchronisation | C++ (libs/live) and NumPy | - | - | `live chain (decimate, sync); sync` |
| Conditioning | Array calibration | C++ (libs/live) and NumPy | - | - | `calibrate; core.calibrate_*_cpp` |
| Imaging | Backprojection: fan, stripmap, volume, range x bearing | C++ kernel, OpenMP | same kernel, CUDA | backproject_metal (never compiled) | `core.backproject, BpSession(cuda_graph=)` |
| Imaging | Far-field beamformer, MVDR | C++ (libs/live) and NumPy | same templates, CUDA | live_metal (never compiled) | `beamformer: farfield / mvdr; flank` |
| Imaging | Motion estimation (SAS): delays between pings | NumPy (default), C++ | CUDA (opt-in) | - | `MotionOptions.delay_backend` |
| Imaging | Motion estimation (SAS): the solve | C++ and Ceres | - | - | `motion` |
| Detection | CFAR | C++ kernel | same kernel, CUDA | cfar_metal (never compiled) | `detect.cfar(backend=)` |
| Detection | Multiscale detector: the cell statistic | C++ (libs/live) and NumPy | same kernels, CUDA | live_metal (never compiled) | `cell_statistic: multiscale (the live chain's default)` |
| Detection | Batched Doppler: sweep bank and tone filter bank | C++ (libs/live) and NumPy | same templates, CUDA | live_metal (never compiled) | `chain doppler (sweep_bank, tone: bank; batched)` |
| Detection | Sparse Bayesian bearings (active gates, passive) | C++ fused L1, OpenMP | same kernels, CUDA | live_metal (never compiled) | `core.doa_gate(backend=), core.doa_passive, doa: sbl` |
| Detection | Stacked rows: per-row maps, elevation at each detection | C++ (libs/live) and NumPy | same kernel, CUDA | backproject_metal (never compiled) | `chain: {elevation: {...}}` |
| Detection | Clustering, tracking, classification, multipath depth | C++ (libs/live) and NumPy | - | - | `live chain; detect, classify, multipath_depth` |
| Live chain | Board stream, DLPack views, passive listen, report | C++ | - | - | `sonar_live, sonar_live_holoscan, LiveChain` |
<!-- /system_summary:backends -->

How each backend is tested:

| Backend | Where it runs | What tests it | What does not |
| --- | --- | --- | --- |
| Host (C++ with OpenMP, NumPy) | this machine (4 cores, no GPU) | the C++ GoogleTest suites and the pytest files, one file at a time (`docs/handoff/TESTS.md`) | the whole CPU suite in one run: last on `605a4e1` (2026-11-22, `docs/handoff/README.md`) |
| CUDA | Hugging Face Jobs GPUs (L4, A10G, L40S), three shards (`tools/gpu_job.sh`, `docs/handoff/TESTS.md`) | the full suite before every merge; latest 4838 passed, 109 skipped, 7 xfailed, on two trees, not in one pass (batches 5 and 6, `docs/handoff/README.md` "Current state") | any NVIDIA embedded part (Jetson, DGX Spark): `docs/JETSON.md` is untested |
| Metal | nowhere | text checks of the shaders and the double-single arithmetic compiled for x86 (`tests/python/test_metal_backend.py`, `docs/METAL.md`) | compiling, running, timing: never done; an address-space qualifier may stop the recon and live shaders compiling (`docs/METAL.md`, `sonar-8t4c`) |

## 6. The simulation: models and their source status

The models, their sources and status words (`confirmed`, `via secondary`, `ours`, `unconfirmed`) are kept in one
place each; this section points there rather than restating them.

| Model | Code | Status and source |
| --- | --- | --- |
| Sea water: sound speed, absorption, TEOS-10, feeds | `acoustics.py`, `environment_feeds.py` | `ASSUMPTIONS_AND_REFERENCES.md` 2.1; `PHYSICS_NOTES.md` Sec. 39 |
| The six tiers | `sim/propagation.py`, `refraction.py`, `bellhop.py`, `bellhop3d.py` | `ASSUMPTIONS_AND_REFERENCES.md` 2.2; `PHYSICS_NOTES.md` Secs. 2, 27, 30, 31, 47; `handoff/SIMULATION.md` section 3 |
| Bottom reflection: fluid, elastic, layered | `sim/bottom.py`, `propagation.py`, `core/reflection.hpp` | `ASSUMPTIONS_AND_REFERENCES.md` 3.1; `PHYSICS_NOTES.md` Secs. 34, 37 |
| Surface: roughness, time spread, bubbles, surface reverberation | `sim/surface.py`, `timespread.py`, `reverb.py` | `ASSUMPTIONS_AND_REFERENCES.md` 3.2; `PHYSICS_NOTES.md` Secs. 16, 20; TR 9407 not available (substitutes named there) |
| Reverberation (scattering function, bistatic, relief, K statistics) | `sim/reverb*.py`, `libs/sim/src/reverb*.{cpp,cu}` | `PHYSICS_NOTES.md` Secs. 5, 14, 17, 32, 33 |
| Targets, meshes (Kirchhoff PO, SBR, BVH shadows) | `sim/targets.py`, `mesh_targets.py` | `ASSUMPTIONS_AND_REFERENCES.md` 5.2; `PHYSICS_NOTES.md` Secs. 12, 38 |
| Waveforms (CW, LFM, HFM, sampled) and the echo kernel | `libs/sim/include/sonar/sim/synth*.hpp`, `sim/waveform.py` | `ASSUMPTIONS_AND_REFERENCES.md` 5.1; `PHYSICS_NOTES.md` Secs. 3, 15, 19, 35, 48 |
| Noise (Wenz, by component, fitted, K / alpha-stable) | `sim/noise.py`, `noise_fit.py`, `ambient.py` | `PHYSICS_NOTES.md` Secs. 7, 20, 21, 50 |
| Receiver: front end, overload, analog filter, impairments, ADC | `sim/receiver.py`, `sources.py` | `PHYSICS_NOTES.md` Secs. 22, 40 |
| Ocean fronts, internal waves, wakes | `sim/ocean_fronts.py`, `wakes.py` | `PHYSICS_NOTES.md` Sec. 45 |
| Hardware facts (arrays, projector, boards) | `configs/sonars/*.yaml` `unconfirmed:` lists | `ASSUMPTIONS_AND_REFERENCES.md` 6.1 |

## 7. The chains, stage by stage

| Chain | Stages, in order | Where each runs |
| --- | --- | --- |
| FLS fan (batch, `pipeline.run`, `recon/fls.py`) | prepare (baseband, pulse compression) -> TVG / whiten (optional) -> `fan_image` backprojection over range x bearing (opt-in depth-profile correction with an `image_depth`) -> DRC -> CFAR | C++ kernels on host, CUDA, Metal*; prepare on pocketfft / cuFFT |
| FLS live (`configs/deploy/fls_*.yaml`, `look: boresight`) | the live chain below with FLS settings (cell 0.48 m, mean cell statistic, CA-CFAR) | both live engines |
| 3-D FLS (`fls3d.py`) | volumetric backprojection or the separable method; profile correction with `method="backproject"` only | host, CUDA, Metal* |
| SAS (`pipeline.run`, `recon/sas.py`) | prepare -> whiten / median TVG -> motion (DPC delays, Ceres solve) -> `sas_image` stripmap backprojection (opt-in profile correction) -> DRC | kernels host / CUDA / Metal*; motion delays NumPy by default, C++ and CUDA opt-in; the solve on the CPU (Ceres) |
| Buried objects (`recon/volume.py`) | backprojection into a volume with the flat sediment interface's refraction | host, CUDA, Metal* |
| Long-range live, Python (`live.py`) and C++ (`libs/live`) | record -> optional decimate -> board sync -> calibration -> blanking -> prepare (or the Doppler sweep bank / tone bank) -> range x bearing map per row -> detector (multiscale, pulse edge, hull) -> clustering -> per-row elevation and depth (ray ladder, multipath depth) -> tracker -> classifier -> report line | both engines held equal by `tests/python/test_live_cpp.py`; kernels on host, CUDA, Metal*; C++ only: SBL bearings (`doa: sbl`), passive listen, Holoscan operators (`handoff/SOFTWARE.md` section 4) |

`*` Metal: written, never compiled. The diagrams are `docs/architecture/real_chains.png` and `live_chain.png`.

## 8. Validation: what checks each part, and what nothing independent checks

"Independent" here means not our own code checking itself. Every outside program runs as a separate process and is
never linked (`docs/OPEN_SOURCE.md`); PyRAM is imported by tests only.

![What checks each part](simulation_setup/validation_map.png)

| Part | Independent check | Own-code checks |
| --- | --- | --- |
| `image_source` tier | Bellhop on a Pekeris waveguide (coherent TL 0.06 dB median, 0.4 dB worst, `handoff/SIMULATION.md` section 3); SPARC (fluid and layered bottoms, `test_sparc_oracle.py`); BOUNCE for the layered coefficient (2.1e-6, `ARCHITECTURE.md`) | NumPy against C++ (`test_sim_cpp.py`) |
| `refracted` tier | Bellhop at nodes (120 and 330 kHz, `test_refraction.py`); SPARC at 1 to 1.5 kHz (E33, E34: both pass since D-366, the KMAH count and the duct regularisation; slow, `GPUSONAR_SLOW_ORACLES=1`) | closed forms, Fermat, engines equal to 3.3e-16 s (`test_refraction_cpp.py`) |
| `eigenray`, `eigenray3d` tiers | the `eigenray` tier's paths are our own tracer's (`paths: own`, D-361, the default since D-379), held to a parity gate on all 35 scenes against converged Bellhop, the exact closed form or PyRAM (D-355, `test_own_rays_vs_bellhop.py`); Bellhop3D is the `eigenray3d` model, its own correctness taken from the Acoustics Toolbox, not re-validated (`viz/trace.py` source table); 2-D against 3-D over a seamount (`test_seamount_3d.py`); bellhopcxx / bellhopcuda against Fortran (`test_bellhop_programs_equal.py`) | the grid lookup and its first-order correction (E32) |
| Range-dependent propagation | PyRAM PE (500 m windows within 1.42 dB, `ASSUMPTIONS_AND_REFERENCES.md` 6.2); KRAKEN normal modes (`test_kraken_crosscheck.py`) | |
| `sediment` tier | none beyond the J&R formulas it implements (`PHYSICS_NOTES.md` Sec. 31) | both engines equal |
| Reverberation | TR 0702's own figures (`ASSUMPTIONS_AND_REFERENCES.md` 4.1); measured channels for time spreading (UACR, Watermark, Smart Ocean; never committed) | NumPy against C++ (`reverb_reference.py`) |
| Meshes (Kirchhoff, SBR) | analytic dihedral and trihedral (Knott, via secondary) and numerical quadrature (`test_mesh_kirchhoff_sbr.py`) | none against a measured target |
| Echo kernel, waveforms | closed forms; PICMUS ultrasound benchmark for plane-wave imaging (`test_picmus.py`) | host against CUDA bit-identity tests |
| FLS and SAS imaging | PICMUS; open FLS (Oculus, ARIS) and SAS (inSAS, PICMUS) calibrations (D-313, `docs/calibration/open_fls_multifreq_oculus_aris.json`, `open_sas_insas_picmus.json`) | an independent backprojector of ours (`tests/python/reference_bp.py`) |
| Long-range array processing | SWellEx-96 32+ element public data (`docs/calibration/open_array_32plus_swellex96.json`); 1-4 hydrophone public recordings (`open_4hydrophone_watermark_uacr.json`) | the two live engines against each other (`test_live_cpp.py`) |

**What has no independent validation:** the live chain end to end on any real recording of the Flank arrays or of
the owner's sonars; the detector's false-alarm rate on real noise (only simulated, D-328, D-339); depth and
elevation from stacked rows on real data; the classifier; the `sediment` tier's buried echoes; mesh targets against
any measured target strength; reverberation absolute levels at the owner's sites (Lambert strengths are
placeholders, `configs/sonars` and the scenario headers); Bellhop's own output (taken as the reference); every
hardware fact flagged `unconfirmed`; Metal (never compiled); Jetson and DGX Spark builds; Sensor Bridge on
bare-metal hardware. The two `refracted` faults SPARC found (E33, E34) were fixed in D-366 (`sonar-qxbw`, `sonar-ljvs`).

## 9. What is missing, or must be true, before sea trials (no other document states these together)

Ours, from this sweep; each is a statement of what the tree lacks, not a measured result.

1. **A scene-to-site check.** Nothing compares a trial site's environment (depth, bottom, profile, wind) with the
   scenario used to set the chain; the non-equivalences above mean a scene can silently drop the site's profile,
   wind, bubble layer or bed (findings 1 to 6). Before a trial, the trial's own scenario should load with no
   IGNORED cell, enforced by a refusal rather than this document.
2. **Done for FLS (sonar-kvjc, D-351, D-354); still off on the long-range Bellhop-tier scenes.** The FLS transit and
   traffic scenes run `image_source` with the site wind (5 m/s on `fls_120k_transit`) on their surface bounces as
   `time_spread.surface` since D-351 (section 2, finding 2). The 24 long-range `eigenray` scenes of section 2's wind
   list still reflect from a flat surface by a stated `environment_overrides` entry ("so that the record does not
   change"); a trial rehearsal should not (`docs/tasks/VISUAL_REVIEW.md`, `sonar-9b1v`).
3. **Done (D-352): the seabed-origin scenes re-framed.** The 22 scenes that put z = 0 at the seabed now put it at the
   sea surface with a stated water depth (`ours`); section 2 counts 0 left, and `tests/python/test_surface_frame.py`
   holds every scenario to the frame. The depths are placeholders a trial rehearsal replaces with its site's.
4. **The long-range chain on recorded Flank data,** including the board stream, clocks and navigation adapter
   (`docs/tasks/VEHICLE_ADAPTERS.md`, 17 open questions, `sonar-o7m`): nothing in the tree has read a real board
   frame.
5. **A measured false-alarm rate at the trial site,** since the simulated rate does not meet FLK-3 at the deep 12 km
   site (D-329) and the default noise model is in progress (`sonar-cl0q`).
6. **A sound-speed cast at the trial,** and the live chain's handling of it: the chain images with one speed per
   ping (finding 10) and the 12 km depth rests on a climatological profile (`docs/handoff/README.md` risk 2).
7. **The projector's measured source level and directivity** (Neptune T170, levels unconfirmed above 6 kHz and over
   its duty rating, `docs/handoff/README.md`), and the direct-sound overload recovery of the front end.
8. **Which numbers came from which path maker:** the deployed chain does not run Bellhop; the 12 km scenes run the
   own tracer since D-361, but the depth planner over stratified profiles still runs Bellhop (D-379) and results made
   before D-361 (the D-354 gallery among them) came from Bellhop paths; the trial plan should say which is which.
9. **Metal compiled once, or Metal removed from the trial configuration:** `auto` picks Metal on Apple hardware and
   it has never been compiled.
10. **Real-time margins measured on the trial computer** (Jetson or DGX Spark never run; Sensor Bridge only in
    loopback on cloud GPUs).

## 10. The other engineering documents: checked against this summary

Linked from `README.md`, `CLAUDE.md`, `AGENTS.md`, `docs/handoff/README.md` and `docs/ARCHITECTURE.md`. Diagrams
added or linked in this package: `docs/simulation_setup/*.png` (seven figures, `tools/simulation_setup_diagrams.py`)
in `SIMULATION_SETUP.md`, `handoff/SIMULATION.md`, `handoff/TESTS.md`, `PHYSICS_NOTES.md` (Sec. 47),
`OPEN_SOURCE.md` and `ARCHITECTURE.md`; `docs/architecture/backends.png` in `METAL.md`;
`docs/architecture/dataflow.png` in `RECORD_FORMAT.md`. Corrected where a document disagreed with the tree:
`handoff/SIMULATION.md` counted 10 `refracted` scenes and 16 outside the four common tiers; the tree has 13 and 19
(three Mills-cross scenes of D-344 take the tier by `base:` or name it). The code's own stale label (the 2-D pages'
"NumPy only", finding 12) is code and is left for `sonar-kvjc`. Documents in the map that still have no diagram, and why: `STATUS.md`,
`DECISIONS.md`, `RESULTS.md` beyond its three, `HANDOFF.md` and `FUTURE_WORK.md` (registers and logs: every
picture they would carry already lives in the document they point to); `CONFIGURATION.md` and `REFERENCES.md`
(key and source registers); `PAPER_NOTES.md`, `HOLOSCAN_NOTES.md`, `API_AUDIT.md`, `HARDCODED_AUDIT.md`,
`ORG_ARL_SURVEY.md` (reading notes and historical audits); `JETSON.md` (untested build steps); the task documents
(`docs/tasks/*.md`: measurements and owner questions; a figure each would be new work for their own packages);
`benchmarks/README.md` (commands); `REFERENCE_DESIGN.md` (a field-by-field walk of a build spec; the build diagrams
are in `docs/design/`, which `DESIGN.md` shows).

## 11. Every scenario

### 11.1 Physics: tier, water, surface, bottom, reverberation, noise

"profile acts": whether the scene's sound-speed profile reaches its paths. "surface" and "bottom" say what the
paths see, and what the site has that they do not.

<!-- system_summary:scenarios_physics (generated by tools/system_summary.py: do not edit) -->
| scenario | family | sonar type | tier (paths by) | sound speed | profile acts | surface | bottom | bathymetry | reverberation | noise |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `asiaex_dahl_2004` | long-range | line (1) | image_source (ours) | isovelocity 1525.0 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | fluid 1767 m/s, 1.845 | flat 105 m | none | none |
| `asiaex_dahl_2004_realenv` | long-range | line (1) | eigenray (ours) | depth profile | yes | flat + coherent loss (7 m/s) + time spread (wind / rms height: coherent loss and spread) | fluid 1767 m/s, 1.845 | flat 105 m | none | none |
| `buried_cylinder` | SAS | line (4) | sediment (ours) | isovelocity 1500.0 | n/a | none in paths | interface 10.0 m, penetration fluid: medium_sand; no reflection | flat interface 10.0 m | none | white |
| `buried_objects` | SAS | line (4) | sediment (ours) | isovelocity 1500.0 | n/a | none in paths | interface 10.0 m, penetration fluid: medium_sand; no reflection | flat interface 10.0 m + scene seafloor points | seabed points (scene) | white |
| `fjord_static_trial_2row` | long-range | 2 rows x 32 | eigenray (ours) | depth profile | yes | flat, pressure release; site wind 1.9 m/s off for paths (stated override) | fluid 1600 m/s, 1.8 | range profile (same on every bearing) | basin | wenz |
| `fjord_static_trial_3row` | long-range | 3 rows x 32 | eigenray (ours) | depth profile | yes | flat, pressure release; site wind 1.9 m/s off for paths (stated override) | fluid 1600 m/s, 1.8 | range profile (same on every bearing) | basin | wenz |
| `fjord_testauv_trial_1row` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release; site wind 1.9 m/s off for paths (stated override) | fluid 1600 m/s, 1.8 | range profile (same on every bearing) | basin | wenz |
| `flank_12km` | long-range | line (32) | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 100 m | lambert -27 dB, chapman_harris | wenz |
| `flank_12km_2row` | long-range | 2 rows x 32 | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 100 m | lambert -27 dB, chapman_harris | wenz |
| `flank_12km_3row` | long-range | 3 rows x 32 | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 100 m | lambert -27 dB, chapman_harris | wenz |
| `flank_12km_deep` | long-range | 3 rows x 32 | image_source (ours) | isovelocity 1497.6 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | none | none | chapman_harris | wenz |
| `flank_12km_deep_sea_state_5` | long-range | 3 rows x 32 | image_source (ours) | isovelocity 1497.6 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) + bubble loss (time_spread) (environment bubble_model apl_1994 repeated by hand) | none | none | chapman_harris | wenz |
| `flank_12km_doppler` | long-range | line (32) | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 100 m | lambert -27 dB, chapman_harris | wenz |
| `flank_12km_gaussbeam` | long-range | line (32) | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 100 m | lambert -27 dB, chapman_harris | wenz |
| `flank_12km_large_submerged` | long-range | line (32) | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 100 m | lambert -27 dB, chapman_harris | wenz |
| `flank_12km_large_submerged_tone` | long-range | line (32) | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 100 m | lambert -27 dB, chapman_harris | wenz |
| `flank_12km_ocean_front` | long-range | line (32) | eigenray (ours) | depth profile + 3-D front/internal waves | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 400 m | lambert -27 dB, chapman_harris | wenz |
| `flank_12km_ocean_front_wind` | long-range | line (32) | eigenray (ours) | depth profile + 3-D front/internal waves | yes | flat + coherent loss (5 m/s) + time spread (wind / rms height: coherent loss and spread) | fluid 1650 m/s, 1.9 | flat 400 m | lambert -27 dB, chapman_harris | wenz |
| `flank_12km_summer_profile` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 100 m | lambert -27 dB, chapman_harris | wenz |
| `flank_12km_summer_profile_unmeasured` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 100 m | lambert -27 dB, chapman_harris | wenz |
| `flank_12km_two_ships` | long-range | line (32) | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 100 m | lambert -27 dB, chapman_harris | wenz |
| `flank_12km_txpattern` | long-range | line (32) | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 100 m | lambert -27 dB, chapman_harris | wenz |
| `flank_12km_wind` | long-range | line (32) | eigenray (ours) | isovelocity 1496.8 | n/a | flat + coherent loss (5 m/s) + time spread (wind / rms height: coherent loss and spread) | fluid 1650 m/s, 1.9 | flat 100 m | lambert -27 dB, chapman_harris | wenz |
| `flank_12km_winter_profile` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 100 m | lambert -27 dB, chapman_harris | wenz |
| `flank_12km_woa_boston_mass_bay_summer` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 80 m | lambert -27 dB, chapman_harris | wenz |
| `flank_12km_woa_boston_mass_bay_winter` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 80 m | lambert -27 dB, chapman_harris | wenz |
| `flank_12km_woa_giuk_denmark_strait_summer` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 600 m | lambert -27 dB, chapman_harris | wenz |
| `flank_12km_woa_giuk_denmark_strait_winter` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 600 m | lambert -27 dB, chapman_harris | wenz |
| `flank_12km_woa_giuk_iceland_faroe_summer` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 450 m | lambert -27 dB, chapman_harris | wenz |
| `flank_12km_woa_giuk_iceland_faroe_winter` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 450 m | lambert -27 dB, chapman_harris | wenz |
| `flank_12km_woa_med_east_levantine_summer` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 120 m | lambert -27 dB, chapman_harris | wenz |
| `flank_12km_woa_med_east_levantine_winter` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 120 m | lambert -27 dB, chapman_harris | wenz |
| `flank_12km_woa_med_west_gulf_of_lion_summer` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1500 m/s, 1.5 | flat 90 m | lambert -35 dB, chapman_harris | wenz |
| `flank_12km_woa_med_west_gulf_of_lion_winter` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1500 m/s, 1.5 | flat 90 m | lambert -35 dB, chapman_harris | wenz |
| `flank_12km_woa_sydney_shelf_summer` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 120 m | lambert -27 dB, chapman_harris | wenz |
| `flank_12km_woa_sydney_shelf_winter` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 120 m | lambert -27 dB, chapman_harris | wenz |
| `flank_bank_3d` | long-range | line (32) | eigenray3d (Bellhop3D) | isovelocity 1496.8 | n/a | flat, pressure release | fluid 1600 m/s, 1.8 | 3-D grid | none | wenz |
| `flank_bottom_chalk` | long-range | line (32) | image_source (ours) | isovelocity 1496.8 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | jensen_2011_chalk (elastic) | flat 60 m | none | none |
| `flank_bottom_moraine` | long-range | line (32) | image_source (ours) | isovelocity 1496.8 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | jensen_2011_moraine (elastic) | flat 60 m | none | none |
| `flank_canyon_3d` | long-range | line (32) | eigenray3d (Bellhop3D) | isovelocity 1496.8 | n/a | flat, pressure release | fluid 1600 m/s, 1.8 | 3-D grid | none | wenz |
| `flank_canyon_nx2d` | long-range | line (32) | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release | fluid 1600 m/s, 1.8 | flat 250 m | none | wenz |
| `flank_deep_chen_millero` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release | fluid 1650 m/s, 1.9 | flat 1000 m | none | wenz |
| `flank_elastic_layered_bottom` | long-range | line (32) | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release | fluid 2400 m/s, 2.2, elastic, layered (.brc) | flat 60 m | none | none |
| `flank_elevation_free` | long-range | 3 rows x 32 | free_field (ours) | isovelocity 1496.8 | n/a | none in paths | none in paths | none | none | wenz |
| `flank_elevation_rehearsal` | long-range | 3 rows x 32 | image_source (ours) | isovelocity 1490.0 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | fluid 1650 m/s, 1.9 | flat 100 m | none | wenz |
| `flank_elevation_shallow` | long-range | 3 rows x 32 | image_source (ours) | isovelocity 1496.8 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | fluid 1650 m/s, 1.9 | flat 100 m | none | wenz |
| `flank_elevation_short_range` | long-range | 3 rows x 32 | free_field (ours) | isovelocity 1496.8 | n/a | none in paths | none in paths | none | none | wenz |
| `flank_env_deep_silt_1000m` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1575 m/s, 1.7 | flat 1000 m | lambert -30 dB, chapman_harris | wenz |
| `flank_env_deep_silt_1000m_wind` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat + coherent loss (5 m/s) + time spread (wind / rms height: coherent loss and spread) | fluid 1575 m/s, 1.7 | flat 1000 m | lambert -30 dB, chapman_harris | wenz |
| `flank_env_deep_silt_1000m_woa` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1575 m/s, 1.7 | flat 1000 m | lambert -30 dB, chapman_harris | wenz |
| `flank_env_gravel_30m` | long-range | line (32) | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1800 m/s, 2 | flat 30 m | lambert -20 dB, chapman_harris | wenz |
| `flank_env_gravel_30m_wind` | long-range | line (32) | eigenray (ours) | isovelocity 1496.8 | n/a | flat + coherent loss (5 m/s) + time spread (wind / rms height: coherent loss and spread) | fluid 1800 m/s, 2 | flat 30 m | lambert -20 dB, chapman_harris | wenz |
| `flank_env_gravel_30m_woa` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1800 m/s, 2 | flat 30 m | lambert -20 dB, chapman_harris | wenz |
| `flank_env_summer_mud_60m` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1500 m/s, 1.5 | flat 60 m | lambert -35 dB, chapman_harris | wenz |
| `flank_env_summer_mud_60m_spline` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1500 m/s, 1.5 | flat 60 m | lambert -35 dB, chapman_harris | wenz |
| `flank_env_summer_mud_60m_wind` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat + coherent loss (5 m/s) + time spread (wind / rms height: coherent loss and spread) | fluid 1500 m/s, 1.5 | flat 60 m | lambert -35 dB, chapman_harris | wenz |
| `flank_env_summer_mud_60m_woa` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1500 m/s, 1.5 | flat 75 m | lambert -35 dB, chapman_harris | wenz |
| `flank_env_winter_sand_200m` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 200 m | lambert -27 dB, chapman_harris | wenz |
| `flank_env_winter_sand_200m_wind` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat + coherent loss (5 m/s) + time spread (wind / rms height: coherent loss and spread) | fluid 1650 m/s, 1.9 | flat 200 m | lambert -27 dB, chapman_harris | wenz |
| `flank_env_winter_sand_200m_woa` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 200 m | lambert -27 dB, chapman_harris | wenz |
| `flank_face_2row_shallow` | long-range | 2 rows x 32 | image_source (ours) | isovelocity 1496.8 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | fluid 1650 m/s, 1.9 | flat 100 m | none | wenz |
| `flank_far_mover` | long-range | line (32) | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1600 m/s, 1.8 | flat 100 m | lambert -27 dB, chapman_harris | wenz |
| `flank_far_mover_doppler` | long-range | line (32) | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1600 m/s, 1.8 | flat 100 m | lambert -27 dB, chapman_harris | wenz |
| `flank_level_3d` | long-range | line (32) | eigenray3d (Bellhop3D) | isovelocity 1496.8 | n/a | flat, pressure release | fluid 1600 m/s, 1.8 | 3-D grid | none | wenz |
| `flank_level_nx2d` | long-range | line (32) | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release | fluid 1600 m/s, 1.8 | flat 100 m | none | wenz |
| `flank_passive_moving_ships` | long-range | 3 rows x 32 | image_source (ours) | isovelocity 1500.0 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | none | none | none | wenz |
| `flank_passive_moving_ships_realenv` | long-range | 3 rows x 32 | eigenray (ours) | depth profile | yes | flat + coherent loss (5 m/s) + time spread (wind / rms height: coherent loss and spread) | fluid 1600 m/s, 1.8 | 3-D relief, N x 2-D (one profile per bearing) | none | wenz |
| `flank_patrol` | long-range | line (32) | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1600 m/s, 1.8 | flat 100 m | lambert -27 dB, chapman_harris | wenz |
| `flank_patrol_doppler` | long-range | line (32) | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1600 m/s, 1.8 | flat 100 m | lambert -27 dB, chapman_harris | wenz |
| `flank_patrol_doppler_tone` | long-range | line (32) | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1600 m/s, 1.8 | flat 100 m | lambert -27 dB, chapman_harris | wenz |
| `flank_patrol_doppler_underway` | long-range | line (32) | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1600 m/s, 1.8 | flat 100 m | lambert -27 dB, chapman_harris | wenz |
| `flank_patrol_wind` | long-range | line (32) | eigenray (ours) | isovelocity 1496.8 | n/a | flat + coherent loss (5 m/s) + time spread (wind / rms height: coherent loss and spread) | fluid 1600 m/s, 1.8 | flat 100 m | lambert -27 dB, chapman_harris | wenz |
| `flank_rain_100mmh` | long-range | line (32) | image_source (ours) | isovelocity 1496.8 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | fluid 1650 m/s, 1.9 | flat 100 m | none | wenz |
| `flank_rain_25mmh` | long-range | line (32) | image_source (ours) | isovelocity 1496.8 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | fluid 1650 m/s, 1.9 | flat 100 m | none | wenz |
| `flank_ridge_3d` | long-range | line (32) | eigenray3d (Bellhop3D) | isovelocity 1496.8 | n/a | flat, pressure release | fluid 1600 m/s, 1.8 | 3-D grid | none | wenz |
| `flank_ridge_nx2d` | long-range | line (32) | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release | fluid 1600 m/s, 1.8 | range profile (same on every bearing) | none | wenz |
| `flank_seamount_3d` | long-range | line (32) | eigenray3d (Bellhop3D) | isovelocity 1496.8 | n/a | flat, pressure release | fluid 1600 m/s, 1.8 | 3-D grid | none | wenz |
| `flank_seamount_3d_opening` | long-range | line (32) | eigenray3d (Bellhop3D) | isovelocity 1496.8 | n/a | flat, pressure release | fluid 1600 m/s, 1.8 | 3-D grid | none | wenz |
| `flank_seamount_3d_opening_nx2d` | long-range | line (32) | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release | fluid 1600 m/s, 1.8 | range profile (same on every bearing) | none | wenz |
| `flank_seamount_3d_own3d` | long-range | line (32) | eigenray3d (ours) | isovelocity 1496.8 | n/a | flat, pressure release | fluid 1600 m/s, 1.8 | 3-D grid | none | wenz |
| `flank_short_range_mode` | long-range | line (32) | free_field (ours) | isovelocity 1496.8 | n/a | none in paths | none in paths | none | none | wenz |
| `flank_sst_shallow` | long-range | line (32) | image_source (ours) | isovelocity 1496.8 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) + bubble loss (time_spread) | fluid 1650 m/s, 1.9 | flat 100 m | fluid_sediment, chapman_harris, volume | wenz |
| `flank_sst_spread` | long-range | line (32) | image_source (ours) | isovelocity 1496.8 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) + bubble loss (time_spread) | fluid 1650 m/s, 1.9 | flat 100 m | fluid_sediment, chapman_harris | wenz |
| `flank_static_free` | long-range | 3 rows x 32 | free_field (ours) | isovelocity 1496.8 | n/a | none in paths | none in paths | none | none | wenz |
| `flank_static_passing` | long-range | 3 rows x 32 | image_source (ours) | isovelocity 1496.8 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | fluid 1650 m/s, 1.9 | flat 30 m | none | wenz |
| `flank_static_trial_2row` | long-range | 2 rows x 32 | image_source (ours) | isovelocity 1496.8 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | fluid 1650 m/s, 1.9 | flat 100 m | none | wenz |
| `flank_static_trial_3row` | long-range | 3 rows x 32 | image_source (ours) | isovelocity 1496.8 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | fluid 1650 m/s, 1.9 | flat 30 m | none | wenz |
| `flank_target_10km` | long-range | line (32) | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release | fluid 1600 m/s, 1.8 | flat 100 m | lambert -27 dB | wenz |
| `flank_target_1km` | long-range | line (32) | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release | fluid 1600 m/s, 1.8 | flat 100 m | lambert -27 dB | wenz |
| `flank_target_1km_realenv` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release | fluid 1600 m/s, 1.8 | 3-D relief, N x 2-D (one profile per bearing) | lambert -27 dB | wenz |
| `flank_target_5km` | long-range | line (32) | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release | fluid 1600 m/s, 1.8 | flat 100 m | lambert -27 dB | wenz |
| `flank_target_5km_realenv` | long-range | line (32) | eigenray (ours) | depth profile | yes | flat, pressure release | fluid 1600 m/s, 1.8 | 3-D relief, N x 2-D (one profile per bearing) | lambert -27 dB | wenz |
| `flank_testauv_direct_overload` | long-range | line (32) | image_source (ours) | isovelocity 1496.8 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | fluid 1650 m/s, 1.9 | flat 30 m | none | wenz |
| `flank_testauv_direct_overload_fast` | long-range | line (32) | image_source (ours) | isovelocity 1496.8 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | fluid 1650 m/s, 1.9 | flat 30 m | none | wenz |
| `flank_testauv_direct_overload_gain_switch` | long-range | line (32) | image_source (ours) | isovelocity 1496.8 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | fluid 1650 m/s, 1.9 | flat 30 m | none | wenz |
| `flank_testauv_trial_1row` | long-range | line (32) | image_source (ours) | isovelocity 1496.8 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | fluid 1650 m/s, 1.9 | flat 30 m | none | wenz |
| `flank_trial_1000m` | long-range | line (8) | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release | fluid 1600 m/s, 1.8 | flat 30 m | lambert -27 dB | wenz |
| `flank_trial_1000m_realenv` | long-range | line (8) | eigenray (ours) | depth profile | yes | flat, pressure release | fluid 1600 m/s, 1.8 | 3-D relief, N x 2-D (one profile per bearing) | lambert -27 dB | wenz |
| `flank_trial_100m` | long-range | line (8) | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release | fluid 1600 m/s, 1.8 | flat 30 m | lambert -27 dB | wenz |
| `flank_trial_2000m` | long-range | line (8) | eigenray (ours) | isovelocity 1496.8 | n/a | flat, pressure release | fluid 1600 m/s, 1.8 | flat 30 m | lambert -27 dB | wenz |
| `flank_trial_sea_state_bubble` | long-range | line (32) | image_source (ours) | isovelocity 1496.8 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) + bubble loss (time_spread) (environment bubble_model apl_1994 taken) | fluid 1650 m/s, 1.9 | flat 40 m | none | wenz |
| `fls_120k_cluttered_seabed` | FLS | Mills cross (Tx line 24 x Rx line 128) | free_field (ours) | isovelocity 1496.8 | n/a | none in paths | none in paths (site bed 40 m, said) | flat 40 m (reverb/scene only) + scene seafloor points | lambert -27 dB, chapman_harris, seabed points (scene) | wenz |
| `fls_120k_cluttered_seabed_line` | FLS | line (128) | free_field (ours) | isovelocity 1496.8 | n/a | none in paths | none in paths (site bed 40 m, said) | flat 40 m (reverb/scene only) + scene seafloor points | lambert -27 dB, chapman_harris, seabed points (scene) | wenz |
| `fls_120k_cross_narrow_avoidance` | FLS | Mills cross (Tx line 24 x Rx line 128) | free_field (ours) | isovelocity 1496.8 | n/a | none in paths | none in paths (site bed 40 m, said) | flat 40 m (reverb/scene only) | none | white, receiver self-noise |
| `fls_120k_cross_narrow_thermocline` | FLS | Mills cross (Tx line 24 x Rx line 128) | refracted (ours) | depth profile | yes | flat, R = -1.0 | fluid 1650 m/s, 1.9 | flat 60 m | lambert -27 dB | wenz, receiver self-noise |
| `fls_120k_cross_narrow_thermocline_iso` | FLS | Mills cross (Tx line 24 x Rx line 128) | refracted (ours) | depth profile | yes | flat, R = -1.0 | fluid 1650 m/s, 1.9 | flat 60 m | lambert -27 dB | wenz, receiver self-noise |
| `fls_120k_mesh_shipwreck` | FLS | Mills cross (Tx line 24 x Rx line 128) | free_field (ours) | isovelocity 1496.8 | n/a | none in paths | none in paths (site bed 30 m, stated) | flat 30 m (reverb/scene only) + scene seafloor points | seabed points (scene) | wenz, receiver self-noise |
| `fls_120k_quay_multipath` | FLS | Mills cross (Tx line 24 x Rx line 128) | image_source (ours) | isovelocity 1496.8 | n/a | flat, R = -1.0 | fluid 1650 m/s, 1.9 | tilted plane [0.0, 0.0875] + 1 wall(s) + scene seafloor points | seabed points (scene) | wenz, receiver self-noise |
| `fls_120k_rough_surface` | FLS | Mills cross (Tx line 24 x Rx line 128) | free_field (ours) | isovelocity 1496.8 | n/a | none in paths + sea_surface facets | none in paths (site bed 60 m, said) | flat 60 m (reverb/scene only) | lambert -27 dB | wenz, receiver self-noise |
| `fls_120k_sea_state_mine` | FLS | Mills cross (Tx line 24 x Rx line 128) | image_source (ours) | isovelocity 1496.8 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | fluid 1650 m/s, 1.9 | flat 30 m | none | wenz, receiver self-noise |
| `fls_120k_thermocline` | FLS | Mills cross (Tx line 24 x Rx line 128) | refracted (ours) | depth profile | yes | flat, R = -1.0 | fluid 1650 m/s, 1.9 | flat 60 m | lambert -27 dB | wenz, receiver self-noise |
| `fls_120k_thermocline_iso` | FLS | Mills cross (Tx line 24 x Rx line 128) | refracted (ours) | depth profile | yes | flat, R = -1.0 | fluid 1650 m/s, 1.9 | flat 60 m | lambert -27 dB | wenz, receiver self-noise |
| `fls_120k_thermocline_line` | FLS | line (128) | refracted (ours) | depth profile | yes | flat, R = -1.0 | fluid 1650 m/s, 1.9 | flat 60 m | lambert -27 dB | wenz, receiver self-noise |
| `fls_120k_thermocline_mesh` | FLS | Mills cross (Tx line 24 x Rx line 128) | refracted (ours) | depth profile | yes | flat, R = -1.0 | fluid 1650 m/s, 1.9 | flat 60 m + scene seafloor points | lambert -27 dB, seabed points (scene) | wenz, receiver self-noise |
| `fls_120k_thermocline_mesh_iso` | FLS | Mills cross (Tx line 24 x Rx line 128) | refracted (ours) | depth profile | yes | flat, R = -1.0 | fluid 1650 m/s, 1.9 | flat 60 m + scene seafloor points | lambert -27 dB, seabed points (scene) | wenz, receiver self-noise |
| `fls_120k_thermocline_obj` | FLS | Mills cross (Tx line 24 x Rx line 128) | refracted (ours) | depth profile | yes | flat, R = -1.0 | fluid 1650 m/s, 1.9 | flat 60 m + scene seafloor points | lambert -27 dB, seabed points (scene) | wenz, receiver self-noise |
| `fls_120k_thermocline_obj_iso` | FLS | Mills cross (Tx line 24 x Rx line 128) | refracted (ours) | depth profile | yes | flat, R = -1.0 | fluid 1650 m/s, 1.9 | flat 60 m + scene seafloor points | lambert -27 dB, seabed points (scene) | wenz, receiver self-noise |
| `fls_120k_thermocline_terrace` | FLS | Mills cross (Tx line 24 x Rx line 128) | refracted (ours) | depth profile | yes | flat, R = -1.0 | fluid 1650 m/s, 1.9 | flat 60 m in paths; relief under reverberation/scene | lambert -27 dB | wenz, receiver self-noise |
| `fls_120k_transit` | FLS | Mills cross (Tx line 24 x Rx line 128) | image_source (ours) | isovelocity 1496.8 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | fluid 1650 m/s, 1.9 | flat 60 m | lambert -27 dB, chapman_harris, seabed points (scene) | wenz, receiver self-noise |
| `fls_120k_transit_line` | FLS | line (128) | image_source (ours) | isovelocity 1496.8 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | fluid 1650 m/s, 1.9 | flat 60 m | lambert -27 dB, chapman_harris, seabed points (scene) | wenz, receiver self-noise |
| `fls_120k_transit_realenv` | FLS | Mills cross (Tx line 24 x Rx line 128) | refracted (ours) | depth profile | yes | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | fluid 1650 m/s, 1.9 | flat 60 m in paths; relief under reverberation/scene | lambert -27 dB, chapman_harris, seabed points (scene) | wenz, receiver self-noise |
| `fls_170k_ship_wake_curtain` | FLS | Mills cross (Tx line 24 x Rx line 128) | image_source (ours) | isovelocity 1496.8 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | fluid 1650 m/s, 1.9 | flat 35 m | none | wenz, receiver self-noise |
| `fls_170k_traffic` | FLS | Mills cross (Tx line 24 x Rx line 128) | image_source (ours) | isovelocity 1496.8 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | fluid 1650 m/s, 1.9 | flat 60 m | lambert -27 dB, chapman_harris | wenz |
| `fls_170k_traffic_realenv` | FLS | Mills cross (Tx line 24 x Rx line 128) | refracted (ours) | depth profile | yes | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | fluid 1650 m/s, 1.9 | flat 60 m in paths; relief under reverberation/scene | lambert -27 dB, chapman_harris | wenz |
| `fls_170k_transit` | FLS | Mills cross (Tx line 24 x Rx line 128) | image_source (ours) | isovelocity 1496.8 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | fluid 1650 m/s, 1.9 | flat 60 m | lambert -27 dB, chapman_harris, seabed points (scene) | wenz, receiver self-noise |
| `fls_330k_3d_avoidance` | FLS | 2-D array (16 rows x 64) | free_field (ours) | isovelocity 1496.8 | n/a | none in paths | none in paths (site bed 24 m, said) | flat 24 m (reverb/scene only) | none | white |
| `fls_330k_3d_thermocline` | FLS | 2-D array (16 rows x 64) | refracted (ours) | depth profile | yes | flat, R = -1.0 | fluid 1650 m/s, 1.9 | flat 60 m | none | wenz, receiver self-noise |
| `fls_330k_3d_thermocline_iso` | FLS | 2-D array (16 rows x 64) | refracted (ours) | depth profile | yes | flat, R = -1.0 | fluid 1650 m/s, 1.9 | flat 60 m | none | wenz, receiver self-noise |
| `fls_330k_mesh_shipwreck` | FLS | Mills cross (Tx line 24 x Rx line 128) | free_field (ours) | isovelocity 1496.8 | n/a | none in paths | none in paths (site bed 30 m, stated) | flat 30 m (reverb/scene only) + scene seafloor points | seabed points (scene) | wenz, receiver self-noise |
| `fls_330k_transit` | FLS | Mills cross (Tx line 24 x Rx line 128) | image_source (ours) | isovelocity 1496.8 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | fluid 1650 m/s, 1.9 | flat 60 m | lambert -27 dB, chapman_harris, seabed points (scene) | wenz, receiver self-noise |
| `fls_400k_mesh_shipwreck` | FLS | Mills cross (Tx line 24 x Rx line 256) | free_field (ours) | isovelocity 1496.8 | n/a | none in paths | none in paths (site bed 30 m, stated) | flat 30 m (reverb/scene only) + scene seafloor points | seabed points (scene) | wenz, receiver self-noise |
| `fls_750k_mesh_harbour_hull` | FLS | Mills cross (Tx line 24 x Rx line 64) | free_field (ours) | isovelocity 1496.8 | n/a | none in paths | none in paths (site bed 12 m, stated) | flat 12 m (reverb/scene only) + scene seafloor points | seabed points (scene) | white, receiver self-noise |
| `fls_glints_on_sediment` | FLS | Mills cross (Tx line 24 x Rx line 128) | free_field (ours) | isovelocity 1496.8 | n/a | none in paths | none in paths (site bed 10 m, stated) | flat 10 m (reverb/scene only) + scene seafloor points | seabed points (scene) | white, receiver self-noise |
| `fls_highlight_target_aspect` | FLS | Mills cross (Tx line 24 x Rx line 128) | free_field (ours) | isovelocity 1496.8 | n/a | none in paths | none in paths | none | none | wenz, receiver self-noise |
| `harbour_fls_750k` | FLS | Mills cross (Tx line 24 x Rx line 64) | free_field (ours) | isovelocity 1496.8 | n/a | none in paths | none in paths (site bed 12 m, stated) | flat 12 m (reverb/scene only) + scene seafloor points | seabed points (scene) | white, receiver self-noise |
| `minefield_sas` | SAS | line (16) | free_field (ours) | isovelocity 1496.8 | n/a | none in paths | none in paths (site bed 40 m, stated) | flat 40 m (reverb/scene only) + scene seafloor points | seabed points (scene) | white, receiver self-noise |
| `point_grid_flank_32` | long-range | line (32) | free_field (ours) | isovelocity 1489.8 | n/a | none in paths | none in paths | none | none | none |
| `point_grid_flank_4x8` | long-range | line (32) | free_field (ours) | isovelocity 1506.7 | n/a | none in paths | none in paths | none | none | none |
| `point_grid_flank_8` | long-range | line (8) | free_field (ours) | isovelocity 1506.7 | n/a | none in paths | none in paths | none | none | none |
| `point_grid_flank_8_low` | long-range | sparse line (8) | free_field (ours) | isovelocity 1506.7 | n/a | none in paths | none in paths | none | none | none |
| `point_grid_fls_300k` | FLS | Mills cross (Tx line 24 x Rx line 128) | free_field (ours) | isovelocity 1496.8 | n/a | none in paths | none in paths | none | none | white, receiver self-noise |
| `point_grid_fls_750k` | FLS | Mills cross (Tx line 24 x Rx line 64) | free_field (ours) | isovelocity 1496.8 | n/a | none in paths | none in paths | none | none | white, receiver self-noise |
| `point_grid_l12_5d` | FLS | line (128) | free_field (ours) | isovelocity 1482.4 | n/a | none in paths | none in paths | none | none | white |
| `point_grid_p4_2v` | FLS | line (64) | free_field (ours) | isovelocity 1482.4 | n/a | none in paths | none in paths | none | none | none |
| `point_grid_sas_auv` | SAS | line (16) | free_field (ours) | isovelocity 1496.8 | n/a | none in paths | none in paths | none | none | white, receiver self-noise |
| `point_grid_sas_rail` | SAS | line (64) | free_field (ours) | isovelocity 1482.4 | n/a | none in paths | none in paths | none | none | white, receiver self-noise |
| `pool_fls_l12_5d` | FLS | line (128) | free_field (ours) | isovelocity 1482.4 | n/a | none in paths | none in paths | none | none | white |
| `pool_fls_p4_2v` | FLS | line (64) | free_field (ours) | isovelocity 1482.4 | n/a | none in paths | none in paths | none | none | white |
| `pool_fls_p4_2v_walls` | FLS | line (64) | image_source (ours) | isovelocity 1482.4 | n/a | none | none | none + 3 wall(s) | none | white |
| `pool_wires_l12_5d` | FLS | line (128) | free_field (ours) | isovelocity 1482.4 | n/a | none in paths | none in paths | none | none | white |
| `rail_cylinder_glint` | SAS | line (64) | free_field (ours) | isovelocity 1482.4 | n/a | none in paths | none in paths (site bed 1.684 m, stated) | flat 1.684 m (reverb/scene only) | none | white, receiver self-noise |
| `rail_objects` | SAS | line (64) | free_field (ours) | isovelocity 1482.4 | n/a | none in paths | none in paths (site bed 1.684 m, stated) | flat 1.684 m (reverb/scene only) + scene seafloor points | seabed points (scene) | white, receiver self-noise |
| `rail_points` | SAS | line (64) | free_field (ours) | isovelocity 1482.4 | n/a | none in paths | none in paths (site bed 1.684 m, stated) | flat 1.684 m (reverb/scene only) | none | white, receiver self-noise |
| `rail_position_errors` | SAS | line (64) | free_field (ours) | isovelocity 1482.4 | n/a | none in paths | none in paths (site bed 1.684 m, stated) | flat 1.684 m (reverb/scene only) | none | white, receiver self-noise |
| `sas_auv_mesh_multipath` | SAS | line (16) | image_source (ours) | isovelocity 1496.8 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | medium_sand | flat 25 m | none | white, receiver self-noise |
| `sas_auv_mesh_multipath_realenv` | SAS | line (16) | refracted (ours) | depth profile | yes | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | medium_sand | flat 25 m | none | white, receiver self-noise |
| `sas_auv_multipath` | SAS | line (16) | image_source (ours) | isovelocity 1496.8 | n/a | flat, R = -1.0 | medium_sand | flat 25 m + scene seafloor points | seabed points (scene) | white, receiver self-noise |
| `sas_auv_multipath_free` | SAS | line (16) | free_field (ours) | isovelocity 1496.8 | n/a | none in paths | none in paths (site bed 25 m, said) | flat 25 m (reverb/scene only) + scene seafloor points | seabed points (scene) | white, receiver self-noise |
| `sas_auv_multipath_realenv` | SAS | line (16) | refracted (ours) | depth profile | yes | flat, R = -1.0 | medium_sand | flat 25 m in paths; relief under reverberation/scene + scene seafloor points | seabed points (scene) | white, receiver self-noise |
| `sas_auv_thermocline` | SAS | line (16) | refracted (ours) | depth profile | yes | flat, R = -1.0 | medium_sand | flat 25 m + scene seafloor points | seabed points (scene) | white, receiver self-noise |
| `sas_auv_thermocline_iso` | SAS | line (16) | refracted (ours) | depth profile | yes | flat, R = -1.0 | medium_sand | flat 25 m + scene seafloor points | seabed points (scene) | white, receiver self-noise |
| `sas_minsas_boulder_field` | SAS | line (48) | free_field (ours) | isovelocity 1489.8 | n/a | none in paths | none in paths (site bed 40 m, stated) | flat 40 m (reverb/scene only) + scene seafloor points | seabed points (scene) | wenz, receiver self-noise |
| `sas_minsas_mesh_shipwreck` | SAS | line (48) | free_field (ours) | isovelocity 1489.8 | n/a | none in paths | none in paths (site bed 40 m, stated) | flat 40 m (reverb/scene only) + scene seafloor points | seabed points (scene) | wenz, receiver self-noise |
| `sas_minsas_rocky_ripples` | SAS | line (48) | free_field (ours) | isovelocity 1489.8 | n/a | none in paths | none in paths (site bed 40 m, stated) | flat 40 m (reverb/scene only) + scene seafloor points | seabed points (scene) | wenz, receiver self-noise |
| `sas_minsas_speckle` | SAS | line (48) | free_field (ours) | isovelocity 1489.8 | n/a | none in paths | none in paths (site bed 40 m, stated) | flat 40 m (reverb/scene only) + scene seafloor points | seabed points (scene) | wenz, receiver self-noise |
| `sas_minsas_survey` | SAS | line (48) | free_field (ours) | isovelocity 1489.8 | n/a | none in paths | none in paths (site bed 40 m, stated) | flat 40 m (reverb/scene only) + scene seafloor points | seabed points (scene) | wenz, receiver self-noise |
| `sas_uhf_mesh_shipwreck` | SAS | line (96) | free_field (ours) | isovelocity 1489.8 | n/a | none in paths | none in paths (site bed 40 m, stated) | flat 40 m (reverb/scene only) + scene seafloor points | seabed points (scene) | wenz, receiver self-noise |
| `seafloor_objects_fls` | FLS | Mills cross (Tx line 24 x Rx line 128) | free_field (ours) | isovelocity 1496.8 | n/a | none in paths | none in paths (site bed 10 m, stated) | flat 10 m (reverb/scene only) + scene seafloor points | seabed points (scene) | white, receiver self-noise |
| `ssp_front_static_trial_2row` | long-range | 2 rows x 32 | eigenray (ours) | range-dependent | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 100 m | none | wenz |
| `ssp_front_testauv_trial_1row` | long-range | line (32) | eigenray (ours) | range-dependent | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 30 m | none | wenz |
| `ssp_thermocline_static_trial_3row` | long-range | 3 rows x 32 | eigenray (ours) | range-dependent | yes | flat, pressure release; site wind 5 m/s off for paths (stated override) | fluid 1650 m/s, 1.9 | flat 100 m | none | wenz |
| `sst_asiaex` | long-range | line (1) | image_source (ours) | isovelocity 1500.0 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | fluid 1767 m/s, 1.845 | flat 100 m | none | none |
| `sst_echo_level` | long-range | line (4) | image_source (ours) | isovelocity 1489.8 | n/a | flat, R = -1.0 | constant R = 0.5 | flat 600 m | none | none |
| `sst_pursuit` | long-range | line (5) | image_source (ours) | isovelocity 1500.0 | n/a | flat, R = -1.0 + time spread (wind / rms height: coherent loss and spread) | constant R = 0.5 | flat 1275 m | chapman_harris | wenz |
| `sst_sediment_reverb` | long-range | line (8) | free_field (ours) | isovelocity 1500.0 | n/a | none in paths | none in paths (site bed 20 m, said) | flat 20 m (reverb/scene only) | fluid_sediment | none |
| `stripmap_points` | SAS | line (16) | free_field (ours) | isovelocity 1496.8 | n/a | none in paths | none in paths (site bed 40 m, stated) | flat 40 m (reverb/scene only) | none | white, receiver self-noise |
| `wreck_sas` | SAS | line (16) | free_field (ours) | isovelocity 1496.8 | n/a | none in paths | none in paths (site bed 40 m, stated) | flat 40 m (reverb/scene only) + scene seafloor points | seabed points (scene) | white, receiver self-noise |
<!-- /system_summary:scenarios_physics -->

### 11.2 Run: targets, platform, pulse, engines, backends, chain, committed views

<!-- system_summary:scenarios_run (generated by tools/system_summary.py: do not edit) -->
| scenario | sonar | targets | platform | pings | pulse | engines | backends | chain | geometry | 2-D page | 3-D | HTML |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `asiaex_dahl_2004` | `flank_32` | none + 1 radiating source(s) | static | 20 | CW | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `asiaex_dahl_2004_realenv` | `flank_32` | none + 1 radiating source(s) | static | 20 | CW | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `buried_cylinder` | `subbottom` | wire | raster, stop-and-go | 1 | GAUSSIAN | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | volume, sediment interface (recon.image_volume) | yes | yes | yes | yes |
| `buried_objects` | `subbottom` | cylinder, sphere, volume | raster, stop-and-go | 1 | GAUSSIAN | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | volume, sediment interface (recon.image_volume); gallery run_buried | yes | yes | yes | yes |
| `fjord_static_trial_2row` | `flank_static_2row_clocks` | points | static | 4 | LFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `fjord_static_trial_3row` | `flank_static_3row_clocks` | points | static | 4 | LFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `fjord_testauv_trial_1row` | `flank_testauv_1row_clocks` | points | moving 1 m/s + attitude rates | 4 | LFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_12km` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++); gallery run_flank_far | yes | yes | yes | yes |
| `flank_12km_2row` | `flank_long_range_2row` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_12km_3row` | `flank_long_range_3row` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_12km_deep` | `flank_long_range_3row` | points x5 (5 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_12km_deep_sea_state_5` | `flank_long_range_3row` | points x5 (5 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_12km_doppler` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | sampled (train) | NumPy or C++; synthesis C++ or NumPy | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_12km_gaussbeam` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_12km_large_submerged` | `flank_long_range` | points x3 (3 moving) | moving 1.5 m/s | 6 | LFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_12km_large_submerged_tone` | `flank_long_range` | points x3 (3 moving) | moving 1.5 m/s | 6 | sampled (train) | NumPy or C++; synthesis C++ or NumPy | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_12km_ocean_front` | `flank_long_range` | points x2 (2 moving) | moving 1.5 m/s | 4 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_12km_ocean_front_wind` | `flank_long_range` | points x2 (2 moving) | moving 1.5 m/s | 4 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_12km_summer_profile` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_12km_summer_profile_unmeasured` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_12km_two_ships` | `flank_long_range` | points x2 (2 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_12km_txpattern` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_12km_wind` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_12km_winter_profile` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_12km_woa_boston_mass_bay_summer` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_12km_woa_boston_mass_bay_winter` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_12km_woa_giuk_denmark_strait_summer` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_12km_woa_giuk_denmark_strait_winter` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_12km_woa_giuk_iceland_faroe_summer` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_12km_woa_giuk_iceland_faroe_winter` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_12km_woa_med_east_levantine_summer` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_12km_woa_med_east_levantine_winter` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_12km_woa_med_west_gulf_of_lion_summer` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_12km_woa_med_west_gulf_of_lion_winter` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_12km_woa_sydney_shelf_summer` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_12km_woa_sydney_shelf_winter` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_bank_3d` | `flank_32` | points x3 | static | 1 | LFM | paths: external program; pairing + reverb: NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_bottom_chalk` | `flank_face_1row` | points | static | 1 | HFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_bottom_moraine` | `flank_face_1row` | points | static | 1 | HFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_canyon_3d` | `flank_32` | points | static | 1 | LFM | paths: external program; pairing + reverb: NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_canyon_nx2d` | `flank_32` | points | static | 1 | LFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_deep_chen_millero` | `flank_face_1row` | points | static | 1 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_elastic_layered_bottom` | `flank_32` | points | static | 1 | LFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_elevation_free` | `flank_long_range_3row` | points x3 | moving 1.5 m/s | 5 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_elevation_rehearsal` | `flank_long_range_3row_clocks` | points x2 | moving 1.5 m/s + attitude rates | 3 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_elevation_shallow` | `flank_long_range_3row` | points | static | 4 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_elevation_short_range` | `flank_long_range_3row` | points x3 | moving 1.5 m/s | 6 | HFM + short ping | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_env_deep_silt_1000m` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++); gallery run_flank_far | yes | yes | yes | yes |
| `flank_env_deep_silt_1000m_wind` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_env_deep_silt_1000m_woa` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_env_gravel_30m` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++); gallery run_flank_far | yes | yes | yes | yes |
| `flank_env_gravel_30m_wind` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_env_gravel_30m_woa` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_env_summer_mud_60m` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++); gallery run_flank_far | yes | yes | yes | yes |
| `flank_env_summer_mud_60m_spline` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_env_summer_mud_60m_wind` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_env_summer_mud_60m_woa` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_env_winter_sand_200m` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++); gallery run_flank_far | yes | yes | yes | yes |
| `flank_env_winter_sand_200m_wind` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_env_winter_sand_200m_woa` | `flank_long_range` | points (1 moving) | moving 1.5 m/s | 6 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_face_2row_shallow` | `flank_long_range_2row` | points | moving 1.5 m/s | 4 | HFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_far_mover` | `flank_array` | points (1 moving) | moving 1.5 m/s | 6 | LFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++); gallery run_flank_far | yes | yes | yes | yes |
| `flank_far_mover_doppler` | `flank_array` | points (1 moving) | moving 1.5 m/s | 6 | sampled (train) | NumPy or C++; synthesis C++ or NumPy | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_level_3d` | `flank_32` | points x3 | static | 1 | LFM | paths: external program; pairing + reverb: NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_level_nx2d` | `flank_32` | points x3 | static | 1 | LFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_passive_moving_ships` | `flank_long_range_3row` | none + 2 radiating source(s) | moving 1.5 m/s | 4 | HFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_passive_moving_ships_realenv` | `flank_long_range_3row` | none + 2 radiating source(s) | moving 1.5 m/s | 4 | HFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_patrol` | `flank_32` | points x3 (2 moving) | static | 6 | LFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++); gallery run_flank | yes | yes | yes | yes |
| `flank_patrol_doppler` | `flank_32` | points x3 (2 moving) | static | 6 | sampled (train) | NumPy or C++; synthesis C++ or NumPy | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_patrol_doppler_tone` | `flank_32` | points x3 (2 moving) | static | 6 | sampled (train) | NumPy or C++; synthesis C++ or NumPy | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_patrol_doppler_underway` | `flank_32` | points x3 (2 moving) | moving 1.5 m/s | 6 | sampled (train) | NumPy or C++; synthesis C++ or NumPy | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_patrol_wind` | `flank_32` | points x3 (2 moving) | static | 6 | LFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_rain_100mmh` | `flank_face_1row` | points | static | 1 | HFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_rain_25mmh` | `flank_face_1row` | points | static | 1 | HFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_ridge_3d` | `flank_32` | points | static | 1 | LFM | paths: external program; pairing + reverb: NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_ridge_nx2d` | `flank_32` | points | static | 1 | LFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_seamount_3d` | `flank_32` | points | static | 1 | LFM | paths: external program; pairing + reverb: NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_seamount_3d_opening` | `flank_32` | points (1 moving) | static | 4 | LFM | paths: external program; pairing + reverb: NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_seamount_3d_opening_nx2d` | `flank_32` | points (1 moving) | static | 4 | LFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_seamount_3d_own3d` | `flank_32` | points | static | 1 | LFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_short_range_mode` | `flank_long_range` | points x3 (2 moving) | moving 1.5 m/s | 10 | HFM + short ping | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_sst_shallow` | `flank_32` | points | static | 4 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_sst_spread` | `flank_32` | points | static | 4 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_static_free` | `flank_static_3row` | points x3 | static | 4 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_static_passing` | `flank_static_3row` | points (1 moving) | static | 8 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_static_trial_2row` | `flank_static_2row_clocks` | points | static | 4 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_static_trial_3row` | `flank_static_3row_clocks` | points | static | 4 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_target_10km` | `flank_32` | points | static | 1 | LFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_target_1km` | `flank_32` | points | static | 1 | LFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_target_1km_realenv` | `flank_32` | points | static | 1 | LFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_target_5km` | `flank_32` | points | static | 1 | LFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_target_5km_realenv` | `flank_32` | points | static | 1 | LFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_testauv_direct_overload` | `flank_testauv_1row` | points x2 | static | 2 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_testauv_direct_overload_fast` | `flank_testauv_1row` | points x2 | static | 2 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_testauv_direct_overload_gain_switch` | `flank_testauv_1row` | points x2 | static | 2 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_testauv_trial_1row` | `flank_testauv_1row_clocks` | points | moving 1 m/s + attitude rates | 4 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_trial_1000m` | `flank_8` | points | static | 1 | LFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++); gallery run_flank_trial | yes | yes | yes | yes |
| `flank_trial_1000m_realenv` | `flank_8` | points | static | 1 | LFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | **MISSING** | yes | **MISSING** |
| `flank_trial_100m` | `flank_8` | points | static | 1 | LFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_trial_2000m` | `flank_8` | points | static | 1 | LFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `flank_trial_sea_state_bubble` | `flank_testauv_1row` | mesh | static | 2 | LFM | NumPy or C++; synthesis C++ kernel; mesh facets C++20 or NumPy | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `fls_120k_cluttered_seabed` | `fls_120k_cross` | boat x2, cable, debris (1 moving) | moving 2 m/s | 8 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy); gallery run_fls_transit | yes | yes | yes | yes |
| `fls_120k_cluttered_seabed_line` | `fls_120k` | boat x2, cable, debris (1 moving) | moving 2 m/s | 8 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `fls_120k_cross_narrow_avoidance` | `fls_120k_cross` | points x3 | moving 1 m/s | 4 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `fls_120k_cross_narrow_thermocline` | `fls_120k_cross` | sphere x3 | moving 2 m/s | 4 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `fls_120k_cross_narrow_thermocline_iso` | `fls_120k_cross` | sphere x3 | moving 2 m/s | 4 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `fls_120k_mesh_shipwreck` | `fls_120k_cross` | mesh x3 | moving 3.6 m/s | 12 | LFM | NumPy or C++; synthesis C++ kernel; mesh facets C++20 or NumPy | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `fls_120k_quay_multipath` | `fls_120k_cross` | box, plate, sphere | moving 1 m/s | 6 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `fls_120k_rough_surface` | `fls_120k_cross` | boat, points, sphere (3 moving) | moving 2 m/s | 8 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy); gallery run_fls_transit | yes | yes | yes | yes |
| `fls_120k_sea_state_mine` | `fls_120k_cross` | mesh, points, sphere | static | 2 | LFM | NumPy or C++; synthesis C++ kernel; mesh facets C++20 or NumPy | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `fls_120k_thermocline` | `fls_120k_cross` | sphere x3 | moving 2 m/s | 3 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `fls_120k_thermocline_iso` | `fls_120k_cross` | sphere x3 | moving 2 m/s | 3 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `fls_120k_thermocline_line` | `fls_120k` | sphere x3 | moving 2 m/s | 3 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `fls_120k_thermocline_mesh` | `fls_120k_cross` | mesh x2 | moving 2 m/s | 2 | LFM | NumPy or C++; synthesis C++ kernel; mesh facets C++20 or NumPy | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `fls_120k_thermocline_mesh_iso` | `fls_120k_cross` | mesh x2 | moving 2 m/s | 2 | LFM | NumPy or C++; synthesis C++ kernel; mesh facets C++20 or NumPy | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `fls_120k_thermocline_obj` | `fls_120k_cross` | mesh | moving 2 m/s | 2 | LFM | NumPy or C++; synthesis C++ kernel; mesh facets C++20 or NumPy | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `fls_120k_thermocline_obj_iso` | `fls_120k_cross` | mesh | moving 2 m/s | 2 | LFM | NumPy or C++; synthesis C++ kernel; mesh facets C++20 or NumPy | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `fls_120k_thermocline_terrace` | `fls_120k_cross` | sphere x3 | moving 2 m/s | 3 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | **MISSING** | yes | **MISSING** |
| `fls_120k_transit` | `fls_120k_cross` | hull x2, sphere (1 moving) | moving 2 m/s | 10 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy); gallery run_fls_transit | yes | yes | yes | yes |
| `fls_120k_transit_line` | `fls_120k` | hull x2, sphere (1 moving) | moving 2 m/s | 10 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `fls_120k_transit_realenv` | `fls_120k_cross` | hull x2, sphere (1 moving) | moving 2 m/s | 10 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | **MISSING** | yes | **MISSING** |
| `fls_170k_ship_wake_curtain` | `fls_170k_cross` | boat, points x2, ship_wake (2 moving) | moving 2 m/s | 6 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `fls_170k_traffic` | `fls_170k_cross` | boat x3 (2 moving) | moving 2 m/s | 8 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy); gallery run_fls_transit | yes | yes | yes | yes |
| `fls_170k_traffic_realenv` | `fls_170k_cross` | boat x3 (2 moving) | moving 2 m/s | 8 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | **MISSING** | yes | **MISSING** |
| `fls_170k_transit` | `fls_170k_cross` | hull x2, sphere (1 moving) | moving 2 m/s | 10 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy); gallery run_fls_transit | yes | yes | yes | yes |
| `fls_330k_3d_avoidance` | `fls_330k_3d` | points x3 (1 moving) | moving 2.5 m/s | 4 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | 3-D FLS volume (fls3d) | yes | yes | yes | yes |
| `fls_330k_3d_thermocline` | `fls_330k_3d` | sphere x3 | moving 2 m/s | 2 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | 3-D FLS volume (fls3d) | yes | yes | yes | yes |
| `fls_330k_3d_thermocline_iso` | `fls_330k_3d` | sphere x3 | moving 2 m/s | 2 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | 3-D FLS volume (fls3d) | yes | yes | yes | yes |
| `fls_330k_mesh_shipwreck` | `fls_330k_cross` | mesh x4 | moving 2.45 m/s | 12 | LFM | NumPy or C++; synthesis C++ kernel; mesh facets C++20 or NumPy | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `fls_330k_transit` | `fls_330k_cross` | hull x2, sphere (1 moving) | moving 2 m/s | 10 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy); gallery run_fls_transit | yes | yes | yes | yes |
| `fls_400k_mesh_shipwreck` | `fls_400k_cross` | mesh x4 | moving 2 m/s | 12 | LFM | NumPy or C++; synthesis C++ kernel; mesh facets C++20 or NumPy | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `fls_750k_mesh_harbour_hull` | `fls_750k_cross` | cylinder x2, mesh x2 | moving 1.1 m/s | 12 | LFM | NumPy or C++; synthesis C++ kernel; mesh facets C++20 or NumPy | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `fls_glints_on_sediment` | `fls_300k_cross` | target x2 | static | 1 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `fls_highlight_target_aspect` | `fls_120k_cross` | target (1 moving) | static | 8 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `harbour_fls_750k` | `fls_750k_cross` | box, cylinder x6, plate | static | 1 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy); gallery run_fls | yes | yes | yes | yes |
| `minefield_sas` | `sas_auv` | cylinder x2, sphere | straight run + sway/heave | 80 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | SAS backprojection (recon.sas_image); gallery run_sas | yes | yes | yes | yes |
| `point_grid_flank_32` | `flank_32` | polar_grid | static | 1 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `point_grid_flank_4x8` | `flank_4x8` | polar_grid | static | 1 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `point_grid_flank_8` | `flank_8` | polar_grid | static | 1 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `point_grid_flank_8_low` | `flank_8_low` | polar_grid | static | 1 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `point_grid_fls_300k` | `fls_300k_cross` | polar_grid | static | 1 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `point_grid_fls_750k` | `fls_750k_cross` | polar_grid | static | 1 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `point_grid_l12_5d` | `l12_5d` | polar_grid | static | 2 | GAUSSIAN | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `point_grid_p4_2v` | `p4_2v` | polar_grid | static | 1 | GAUSSIAN | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `point_grid_sas_auv` | `sas_auv` | polar_grid | static | 1 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | SAS backprojection (recon.sas_image) | yes | yes | yes | yes |
| `point_grid_sas_rail` | `sas_rail` | polar_grid | static | 1 | GAUSSIAN | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | SAS backprojection (recon.sas_image) | yes | yes | yes | yes |
| `pool_fls_l12_5d` | `l12_5d` | box, cylinder, plate x2, wire x3 | static | 2 | GAUSSIAN | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy); gallery run_fls | yes | yes | yes | yes |
| `pool_fls_p4_2v` | `p4_2v` | box x3, cylinder x5, plate, sphere x3 | static | 1 | GAUSSIAN | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy); gallery run_fls | yes | yes | yes | yes |
| `pool_fls_p4_2v_walls` | `p4_2v` | cylinder x3, plate x3, sphere x3 | static | 1 | GAUSSIAN | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `pool_wires_l12_5d` | `l12_5d` | wire x3 | static | 2 | GAUSSIAN | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy) | yes | yes | yes | yes |
| `rail_cylinder_glint` | `sas_rail` | target | moving 0.02 m/s, stop-and-go | 151 | GAUSSIAN | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | SAS backprojection (recon.sas_image) | yes | yes | yes | yes |
| `rail_objects` | `sas_rail` | box, cylinder, sphere | moving 0.02 m/s, stop-and-go | 151 | GAUSSIAN | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | SAS backprojection (recon.sas_image); gallery run_rail | yes | yes | yes | yes |
| `rail_points` | `sas_rail` | points | moving 0.02 m/s, stop-and-go | 151 | GAUSSIAN | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | SAS backprojection (recon.sas_image) | yes | yes | yes | yes |
| `rail_position_errors` | `sas_rail` | points | straight run + sway/heave | 151 | GAUSSIAN | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | SAS backprojection (recon.sas_image) | yes | yes | yes | yes |
| `sas_auv_mesh_multipath` | `sas_auv` | mesh, points | moving 1.6 m/s | 12 | LFM | NumPy or C++; synthesis C++ kernel; mesh facets C++20 or NumPy | host, CUDA, Metal (never compiled) | SAS backprojection (recon.sas_image) | yes | yes | yes | yes |
| `sas_auv_mesh_multipath_realenv` | `sas_auv` | mesh, points | moving 1.6 m/s | 12 | LFM | NumPy or C++; synthesis C++ kernel; mesh facets C++20 or NumPy | host, CUDA, Metal (never compiled) | SAS backprojection (recon.sas_image) | yes | **MISSING** | yes | **MISSING** |
| `sas_auv_multipath` | `sas_auv` | points x3, sphere | moving 1.6 m/s | 90 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | SAS backprojection (recon.sas_image) | yes | yes | yes | yes |
| `sas_auv_multipath_free` | `sas_auv` | points x3, sphere | moving 1.6 m/s | 90 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | SAS backprojection (recon.sas_image) | yes | yes | yes | yes |
| `sas_auv_multipath_realenv` | `sas_auv` | points x3, sphere | moving 1.6 m/s | 90 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | SAS backprojection (recon.sas_image) | yes | **MISSING** | yes | **MISSING** |
| `sas_auv_thermocline` | `sas_auv` | points x2 | moving 1.6 m/s | 90 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | SAS backprojection (recon.sas_image) | yes | yes | yes | yes |
| `sas_auv_thermocline_iso` | `sas_auv` | points x2 | moving 1.6 m/s | 90 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | SAS backprojection (recon.sas_image) | yes | yes | yes | yes |
| `sas_minsas_boulder_field` | `sas_minsas120` | none | survey legs (1) | 1 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | SAS backprojection (recon.sas_image); gallery run_sas_survey | yes | yes | yes | yes |
| `sas_minsas_mesh_shipwreck` | `sas_minsas120` | mesh x4 | survey legs (1) | 1 | LFM | NumPy or C++; synthesis C++ kernel; mesh facets C++20 or NumPy | host, CUDA, Metal (never compiled) | SAS backprojection (recon.sas_image) | yes | yes | yes | yes |
| `sas_minsas_rocky_ripples` | `sas_minsas120` | cable | survey legs (1) | 1 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | SAS backprojection (recon.sas_image); gallery run_sas_survey | yes | yes | yes | yes |
| `sas_minsas_speckle` | `sas_minsas120` | box, cable, cylinder | survey legs (1) | 1 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | SAS backprojection (recon.sas_image); gallery run_sas_survey | yes | yes | yes | yes |
| `sas_minsas_survey` | `sas_minsas120` | box x2, cable, cylinder, hull | survey legs (2) | 1 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | SAS backprojection (recon.sas_image); gallery run_sas_survey | yes | yes | yes | yes |
| `sas_uhf_mesh_shipwreck` | `sas_uhf_600k` | mesh x4 | survey legs (1) | 1 | LFM | NumPy or C++; synthesis C++ kernel; mesh facets C++20 or NumPy | host, CUDA, Metal (never compiled) | SAS backprojection (recon.sas_image) | yes | yes | yes | yes |
| `seafloor_objects_fls` | `fls_300k_cross` | box, sphere | static | 1 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | FLS fan image + live chain (FLS deploy); gallery run_fls | yes | yes | yes | yes |
| `ssp_front_static_trial_2row` | `flank_static_2row_clocks` | points | static | 4 | LFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `ssp_front_testauv_trial_1row` | `flank_testauv_1row_clocks` | points | moving 1 m/s + attitude rates | 4 | LFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `ssp_thermocline_static_trial_3row` | `flank_static_3row_clocks` | points | static | 4 | LFM | NumPy or C++; synthesis C++ kernel | paths on CPU; host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `sst_asiaex` | `flank_32` | none + 1 radiating source(s) | static | 20 | CW | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `sst_echo_level` | `flank_32` | target | static | 1 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `sst_pursuit` | `flank_32` | target (1 moving) | moving 20 m/s | 1 | CW | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `sst_sediment_reverb` | `flank_8` | none | static | 6 | CW | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | long-range live chain (Python and C++) | yes | yes | yes | yes |
| `stripmap_points` | `sas_auv` | points | moving 1.6 m/s | 90 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | SAS backprojection (recon.sas_image) | yes | yes | yes | yes |
| `wreck_sas` | `sas_auv` | box | straight run + sway/heave | 80 | LFM | NumPy or C++; synthesis C++ kernel | host, CUDA, Metal (never compiled) | SAS backprojection (recon.sas_image); gallery run_sas | yes | yes | yes | yes |
<!-- /system_summary:scenarios_run -->
