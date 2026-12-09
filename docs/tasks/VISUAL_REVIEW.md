# Visual review of the examples and outputs (sonar-9b1v)

Written 2026-12-08 against the tree at `a892de0` (decisions to D-379). The owner asked: "look at the examples and
outputs with your own eyes (fls, sas, long range active, passive), see if they look right or if anything is missing,
consider what physics isnt turned on, the quality of our meshes and environment setups". Everything below is about
simulated pictures; nothing here has run on a vehicle, the boards or the owner's own data.

Each judgement carries one of three marks: **[seen]** observed in the committed figure, **[read]** read in a config
file or the code, **[inferred]** this review's inference, not measured. Numbers name their source. No figure was
regenerated; two small runs were made in scratch (section 6).

## 0. Worst first, across all families

1. **The 13 `refracted` 2-D scene pages draw the wrong scene** [seen, read]. `docs/figures/scenes/fls_120k_thermocline.png`
   and `docs/figures/scenes/fls_120k_thermocline_mesh.png` (redrawn in D-354) show a straight sound-speed line, the
   label "site depth 60 m (the tier has no bottom)", an empty ray panel ("16 eigenray(s) not drawn") and a loss panel
   with the surface only, while their own arrivals panel shows bottom bounces and the scenario has a 15 m/s
   thermocline (`configs/scenarios/fls_120k_thermocline_mesh.yaml`). Cause, read in `python/gpusonar/viz/trace.py`
   (`_environment_part`): there is no branch for the `refracted` provider, so it falls into the free-field branch
   (no profile, no bottom) and no ray polylines are built for it. The setup figure
   `docs/simulation_setup/refracted_rays.png` draws the same scene correctly.
2. **47 committed pictures still carry the pre-D-364 "popoto" names** [seen, read]. `git show -M a671164` renames them
   unchanged (R100): the seven long-range gallery pictures (`docs/figures/flank_12km.png` is titled "popoto_12km:
   Popoto-board array"), 37 long-range 2-D scene pages (`docs/figures/scenes/flank_passive_moving_ships.png` reads
   "popoto_passive_moving_ships ... sonar popoto_long_range_3row"; the plan panels cite configs/deploy/popoto_vehicle.yaml,
   which no longer exists), `docs/design/flank_range_study.png`, `docs/design/flank_depth_planner.png` and
   `docs/handoff/examples/live_flank_12km_beam.png`.
3. **All 35 `eigenray` scene pages state Bellhop as the path model** [read]: their model table says "Bellhop (GPL-3,
   separate process), not re-validated" and the rays are Bellhop ray files matched by bounces
   (`python/gpusonar/viz/trace.py`), while every one of those scenes has run `paths: own` since D-361. The chain page
   `docs/figures/scenes/chain/flank_patrol_chain_3d.png` says the same [seen]. The long-range gallery entries were made
   before D-361, from Bellhop paths [read: D-354 precedes D-361].
4. **The 24 long-range `eigenray` scenes reflect from a flat, lossless sea surface although their site has wind**
   [read]. `configs/scenarios/flank_12km.yaml` sets `propagation.wind_speed: 0.0` with the stated reason "as before, so
   that the record does not change". At 5 m/s and 5 kHz the coherent loss per surface bounce is several dB at 10 degrees
   grazing [inferred from the rms height 0.134 m the page prints and exp(-2(k sigma sin g)^2)], and a 12 km path in 100 m
   of water bounces tens of times, so the multipath spread of about 250 m behind the ship
   (`docs/figures/flank_12km.png`, `docs/handoff/OUTPUTS.md` 1.8) and the "+14 dB over spherical spreading" margin are
   likely overstated [inferred].
   **Addressed additively (sonar-h8wx; the owner 2026-12-08: the 24 stay as they are, as controls).** Seven `_wind`
   twins drop the override (`docs/SCENARIOS.md`, "Wind twins"). Measured one way at each scene's first target over all
   24 (`tools/eigenray_wind_paths.py`, `docs/benchmarks/eigenray_wind_h8wx.json`; ours): the coherent intensity of the
   surface-touching arrivals falls by 0.15 to 9.98 dB (`flank_12km` 2.92 dB), while all intensity with the incoherent
   tail moves by -0.63 to +0.30 dB: "several dB a bounce" holds for the coherent part, and the energy goes into a tail,
   so the multipath spread grows [inferred]. Through the chain at 12 km (`tools/flank_12km_study.py --wind`, row 1, GPU;
   `docs/RESULTS.md`, "The 12 km ship over depth-varying water") the wind costs the constant-speed control 6.2 dB of SNR
   (26.9 -> 20.7 dB) and still detects it on 6 of 6 pings.
   **Worse, found on the way (sonar-h8wx):** over depth-varying water the 12 km result is not the constant-speed one. At
   six real places (WOA23) every winter holds the ship on 6 of 6 pings, but in summer the Gulf of Lion (and the shipped
   `flank_env_summer_mud_60m`) shows nothing on the ship's bearing at any range from 4 to 12 km, and five other summers see
   it on its bearing but place it 33 to 251 m long (the record's one sound speed against the path's mean), outside the
   study's 20 m gate [measured].
5. **The sparse SAS scenes show bright along-track ghosts that a real SAS picture would not** [seen]. In
   `docs/figures/sas_minsas_survey.png` and `docs/figures/sas_minsas_survey_leg1_full.png` the 18 m hull and the cable
   appear as two or three copies about 10 m apart along track, smeared, as bright as 15 to 25 dB over the image median;
   the same in `docs/figures/sas_minsas_rocky_ripples.png` and `docs/figures/sas_minsas_boulder_field.png` (blurred
   copies of the outcrop and boulders). The receive pitch is 5 wavelengths (`configs/sonars/sas_minsas120.yaml`,
   `docs/layouts/beam_patterns_and_grating_lobes.png`) and the ghost of a point is -47 to -54 dB
   (`tests/python/test_minsas_resolution.py`); they show because the seabed has 8 scatterers per square metre against
   about 2500 resolution cells per square metre and the scenes have no noise (`receiver: {noise_rms: 0.0}`), so the
   image median sits far below the hull's peak [inferred]. `docs/figures/sas_minsas_speckle.png`, with developed
   speckle, shows none, as `docs/handoff/OUTPUTS.md` 1.5 says.
6. **No SAS scene has any noise (22 of 22), 26 of 40 FLS scenes have none, and shadows are therefore perfectly black**
   [read: `docs/SYSTEM_SUMMARY.md` 11.1; seen in `docs/figures/mesh_showcase/fls_120k_mesh_shipwreck.png` and
   `docs/figures/mesh_showcase/sas_minsas_mesh_shipwreck.png`]. Real shadows are filled to the noise, multipath and
   volume level, typically 15 to 30 dB below the seabed [inferred, practitioner's figure, no source].
   **FLS noise added (`sonar-lhd7`, 2026-12-08; shadows filled on most, not all; the SAS part is a separate package):** 25 of the 26 silent FLS scenes
   now have receiver noise; 39 of 40 have some. Levels: Wenz (`ambient_noise: {model: wenz}`, the four-term fit,
   via secondary; the environment's wind and shipping, else the stated defaults 5 m/s and 0.5, ours) on the 17 scenes
   whose sonar is calibrated (`fls_120k`, `fls_170k`, `fls_330k`, `fls_400k`, `fls_330k_3d`), as the nine FLS scenes
   at sea that had noise; on the uncalibrated `fls_300k` and `fls_750k` (6 scenes) white `noise_rms` at the same
   in-band Wenz level against the FLS design source level 210 dB (ours; 4.7e-7 to 3.7e-6 in their units); on the two
   pool-probe scenes the white level of their pool scene (3.0e-4, ours). Measured here, first ping, noise-free run
   against the run with noise, same seed (CPU, `fan_image`; ours): the darkest 2 % of the image against its 90th
   percentile rose from -80 to -126 dB to -32 to -34 dB on the thermocline family, `fls_170k_ship_wake_curtain` and
   `fls_750k_mesh_harbour_hull`, and to -19 dB on `fls_120k_sea_state_mine`; on `fls_120k_mesh_shipwreck` from -104
   to -23 dB re the image median; on `harbour_fls_750k` (a sparse floor) the noise sits 2 dB under the clean image's
   median and the darkest 2 % rose from -22.6 to -14.1 dB re it. **Still dark (worst first):**
   `seafloor_objects_fls` and `fls_glints_on_sediment` (300 kHz at 1 to 10 m): the noise is 38 and 42 dB under the
   seabed's median, so their shadows stay at about -40 dB, black on a 40 dB display; `fls_330k_mesh_shipwreck` and
   `fls_400k_mesh_shipwreck` reach only -50 dB re the 90th percentile. Ambient noise against a 210 dB source at tens
   of metres is that low; what fills a real shadow at these ranges is multipath, volume return and receiver
   self-noise, none of which these free-field scenes or sonar files carry (items 3, 5 and 9 of section 7).
   **Left silent:** `point_grid_p4_2v` (the pool's two-ADC-step
   noise at the grid's bare gain put the image peak 11.5 dB over its median: far targets lost; reported, not changed).
   Smallest margins after: `fls_330k_3d_thermocline` image peak 43 dB over the noise (record 25 dB),
   `pool_wires_l12_5d` 41 dB, `point_grid_fls_300k` weakest target (250 m, 40 deg) 28.5 dB. Figures still show the
   noise-free runs until the orchestrator's GPU redraw. `tests/python/test_fls_receiver_noise.py`.
   **Then receiver self-noise (owner 2026-12-08: "dont keep shadows dark"; `sonar-lhd7`).** 28 of the 34 sea FLS
   scenes set `receiver.self_noise: true` (the pool probes keep their ADC-step noise; six are left out, below): the
   sonar file's general figure F = 3 dB, eta = 0.1 (ours, unconfirmed; Mellen 1952 p. 480's factor, 12.8 dB over the
   thermal floor). Measured as above (first ping, with against without, same seed; ours), worst first by the image peak
   over the self-noise: `fls_330k_transit` 15.8 dB, `point_grid_fls_300k` 20.4 (its weakest target, 250 m at -40 deg,
   15.5 dB), `fls_170k_transit` 23.6, `fls_170k_traffic` 24.4, `fls_330k_3d_thermocline` 29.9, `point_grid_fls_750k` 32.2, `fls_120k_thermocline_obj` 34.9;
   all others over 40. Darkest 2 % of the central (+-15 deg) image re its median, before -> after: `seafloor_objects_fls`
   -43.9 -> -32.8 dB (re the seabed median in 3.5-10 m: -41.7 -> -32.8; noise 37.8 -> 25.1 dB under the seabed),
   `fls_glints_on_sediment` -47.7 -> -36.2, `fls_120k_mesh_shipwreck` -38.8 -> -28.9, `fls_400k_mesh_shipwreck` -34.7 ->
   -23.1, `fls_330k_mesh_shipwreck` -32.7 -> -20.7, `fls_120k_quay_multipath` -41.1 -> -33.3, the 120k thermocline family
   -20.7 -> -16, `fls_750k_mesh_harbour_hull` -22.4 -> -11.4, `harbour_fls_750k` -16.3 -> -6.4, the transit scenes
   -16 to -25 -> -6 to -23. So the shadows now sit 6 to 36 dB under the scene, most inside the 15 to 30 dB a
   practitioner expects [inferred, no source: an open paper with measured FLS shadow contrast was not found; Cook and
   Brown's SAS shadow-contrast paper (Institute of Acoustics proceedings) defines the contrast ratio, with 3 dB where the
   noise equals the bottom return, via a search excerpt only: the file would not open]. **Left without self-noise
   (stop rule; their before -> after above is what it did):** `fls_330k_transit` (the boat under way no longer tracked),
   `fls_170k_traffic` (the closing boat no longer tracked), `fls_170k_transit` (the boat tracked at 2.3 m/s, true 4.0),
   `fls_120k_cluttered_seabed` and its `_line` twin (the anchored boat at 1.32 m/s against a 1.2 limit), all in
   `tests/python/test_realistic_scenes.py`'s quick form; `fls_330k_3d_avoidance` (its 1-row sub-aperture gave two sidelobe
   detections, `tests/python/test_fls3d.py`). Re-pinned: `test_seafloor_objects_and_harbour`'s harbour bounds (the
   median of the sparse floor is now the noise, about 10 dB up: pilings > 50 -> > 40, quay > 50 -> > 40, block > 35 ->
   > 25; measured 43.4, 45.7, 28.8; every object still detected by `configs/deploy/fls_750k.yaml`).
7. **`docs/handoff/OUTPUTS.md` sections 1.2 and 1.3 printed D-297's FLS tables, not the committed `gallery.json` of
   D-354** [read]. Corrected in this package: `fls_120k_transit` 5 -> 7 confirmed tracks (2 `uncertain`),
   `fls_330k_transit` anchored boat `static` -> `uncertain` (0.95 m/s), `fls_170k_traffic` 13 -> 11 tracks, and every
   speed and error now as in `docs/figures/gallery.json`. `docs/SYSTEM_SUMMARY.md` section 9 item 2 still said the FLS
   wind did not reach the paths (done since D-351); corrected too.

## 1. FLS

Looked at: `docs/figures/fls_120k_transit.png`, `docs/figures/fls_330k_transit.png`,
`docs/figures/fls_120k_cluttered_seabed.png`, `docs/figures/fls_120k_rough_surface.png`,
`docs/figures/harbour_fls_750k.png`, `docs/figures/seafloor_objects_fls.png`, `docs/figures/pool_fls_l12_5d.png`,
`docs/figures/scenes/fls_120k_transit.png`, `docs/figures/scenes/fls_120k_transit_3d.png`,
`docs/scenarios/fls_120k_transit.png`, `docs/figures/scenes/fls_120k_thermocline.png`,
`docs/figures/scenes/fls_120k_thermocline_mesh.png`, `docs/figures/scenes/fls_120k_thermocline_obj_3d.png`,
`docs/figures/scenes/fls_120k_sea_state_mine.png`, `docs/figures/scenes/fls_330k_3d_avoidance.png`, the four FLS mesh
showcases, `docs/handoff/examples/fls_seafloor_objects_quick.png`, `docs/layouts/fls_arrays.png`.

**What looks wrong or unlike real data, worst first**

- The refracted pages (section 0, item 1) [seen].
- `fls_120k_rough_surface`: the sea-surface facet patch is a hard-edged rectangle (|y| <= 150 m, x >= 45 m), black
  outside it [seen]; the scenario header says so ("a finite patch (its edges show)") [read]. Same in
  `seafloor_objects_fls`: the seabed patch ends in straight black edges at about 2.8 m either side [seen], and in the
  mesh showcases the seabed patch ends at about 40 m either side [seen]. A practitioner reads straight black edges as a
  processing fault [inferred].
- Mesh FLS showcases: highlights are short specular streaks from the few facets facing the sonar, and the shadows are
  black boxes with straight sides (`docs/figures/mesh_showcase/fls_multiband_mesh_comparison.png`) [seen]. The free-field
  tier, no noise and no surface or volume return leave nothing to fill a shadow [read].
- Transit scenes: in `docs/figures/fls_120k_transit.png` the texture is about the same from 30 m to 300 m [seen]; the
  20 degree fan from 20 m depth meets the surface at about 113 m and the 60 m bed at about 225 m
  (`docs/scenarios/fls_120k_transit.png`) [seen], and nothing in the picture marks either intercept. The display's
  range gain and compression may hide it [inferred]; the scene page's "parts of the received signal" panel also has no
  step at 0.15 s or 0.30 s [seen].
- `docs/figures/scenes/fls_330k_3d_avoidance.png`: a "seabed_boulder" sits at 24 m with no seabed in the paths and no
  shadow (free field, white noise) [seen, read].
- Labels: the mesh showcases name the base sonars (`fls_120k`, `fls_330k`, `fls_400k`, `fls_750k`) although the scenes
  run the `_cross` sonars since D-344 [seen, read]; the scene pages print the projector as "kind point" for a Mills cross
  whose vertical transmit line sets the 20 degree fan [seen].
- What looks right [seen]: the near-range surface reverberation and the band-limited spectrograms on the transit page;
  the cluttered-seabed pipeline and the wake; harbour pilings and quay; per-path surface and bed bounces of
  `fls_120k_sea_state_mine`; grating-lobe-free receive patterns (`docs/layouts/beam_patterns_and_grating_lobes.png`).

**Physics not switched on (FLS, 40 scenes; counts from `docs/SYSTEM_SUMMARY.md` 11.1 and grep of `configs/scenarios`)**

| physics | state |
| --- | --- |
| surface and bed multipath | off in 20 of 40 (free field); `image_source` with `max_order: 1` in the transit scenes [read] |
| ambient and receiver noise | none in 26, white in 5, Wenz in 9 [read]; since `sonar-lhd7`: none in 1 (`point_grid_p4_2v`), white in 13, Wenz in 26 |
| boundary reverberation | none in 15 [read] |
| sea surface as moving facets | one scene (`fls_120k_rough_surface`); no breaking, bubble plumes, crest shadowing or orbital Doppler, per its header [read] |
| ownship attitude (roll, pitch, heave) | no FLS scene; option exists (`platform.rates`, `PoseRingBuffer`) [read] |
| volume scatterers, fish, plankton layers | no option for biologics; a box of points exists (`python/gpusonar/sim/scene.py`) and no FLS scene uses it [read] |
| K-distributed clutter (`WorldTexture`), `spectral_3d`, `dahl_1999_bistatic`, `bragg_capillary`, `two_scale` | options exist (D-371, D-375, D-376); only `examples/scenarios/` uses them, no shipped scene [read] |
| element gain, phase and position errors | API only (`simulate_ping(channel_errors=...)`); `run_scenario` does not pass them, no YAML key [read] |
| ping-to-ping interference, other sonars | no option; `pings.cross_ping` carryover exists, no scene sets it [read] |
| self-noise, flow noise | no option [read] |
| absorption | on (Francois-Garrison) [read] |

## 2. SAS

Looked at: `docs/figures/wreck_sas.png`, `docs/figures/minefield_sas.png`, `docs/figures/sas_minsas_survey.png`,
`docs/figures/sas_minsas_survey_leg1_full.png`, `docs/scenarios/sas_minsas_survey.png`,
`docs/figures/sas_minsas_speckle.png`, `docs/figures/sas_minsas_rocky_ripples.png`,
`docs/figures/sas_minsas_boulder_field.png`, `docs/figures/rail_objects.png`, `docs/figures/buried_objects.png`,
`docs/figures/mesh_showcase/sas_minsas_mesh_shipwreck.png`, `docs/figures/mesh_showcase/sas_shipwreck_comparison.png`,
`docs/figures/scenes/sas_minsas_mesh_shipwreck.png`, `docs/figures/scenes/sas_auv_mesh_multipath.png`,
`docs/handoff/examples/sas_wreck_quick.png`, `docs/simulation_setup/reverb_and_seabed.png`.

**What looks wrong or unlike real data, worst first**

- Along-track ghosts in the sparse scenes (section 0, item 5) [seen]. Panel A of
  `docs/figures/mesh_showcase/sas_shipwreck_comparison.png` shows the same and calls it "legacy" [seen].
- The seabed images as separate stars with cross-shaped sidelobes, not speckle, in every scene but
  `sas_minsas_speckle` (`wreck_sas`, `minefield_sas`, survey, boulder, ripples) [seen]; `docs/handoff/OUTPUTS.md` 1.4
  and 1.5 say so [read].
- The mesh wreck seabed is salt-and-pepper at 1.5 cm pixels and its shadow is -17.1 dB re sunlit seabed (panel B')
  [seen]; with no noise, the shadow level is set by sidelobes alone [inferred].
- Rocks and boulders are half-disc highlights with exact hard-edged shadows (`sas_minsas_speckle`, boulders) [seen]:
  rocks are rough spheres with no facets (`docs/handoff/OUTPUTS.md` 1.5) [read].
- Layout: the single-leg figures (`sas_minsas_speckle`, `sas_minsas_rocky_ripples`, `sas_minsas_boulder_field`) keep an
  empty left column where leg 2 would go [seen]. The mesh scene page prints its delay axis as offsets of
  "1e-6+5.968e-2" s [seen].
- What looks right [seen]: navigation-only smear against estimated and true motion in `wreck_sas` and `minefield_sas`;
  speckle, faces and shadows in `sas_minsas_speckle`; the mesh wreck's layered shadow (bridge, mast, hold); the buried
  cylinder and sphere slices; the multipath fan of `sas_auv_mesh_multipath`.

**Physics not switched on (SAS, 22 scenes)**

| physics | state |
| --- | --- |
| noise of any kind | none in 22 of 22 [read] |
| surface and bed multipath | off in 16 (free field); 2 `image_source`, 2 `refracted`, 2 `sediment` [read] |
| seabed texture | point patches at 8 to 125 per square metre against about 2500 cells per square metre; developed speckle in one scene [read] |
| boundary reverberation items | none in 8 [read]; `WorldTexture`, K statistics and sediment volume options unused here [read] |
| platform motion | sway and heave in 3 scenes (`wreck_sas`, `minefield_sas`, `rail_position_errors`); exact navigation elsewhere; no yaw or surge error [read] |
| element errors, self-noise | as FLS (no YAML key, no option) [read] |
| absorption | on [read] |

Since `sonar-2djs` (after this review): receiver noise in all 22 SAS scenes, seabeds of 5000 per square metre in the
MINSAS and `sas_auv` scenes (12,500 on `sas_uhf_mesh_shipwreck`, 3.0e+6 on the rail floor, 1500 on the buried-objects
interface), and SAS figures scaled to the seabed mean; the ghosts are measured in `docs/tasks/SAS_IMAGE_QUALITY.md`
section 8. The rows above are the state this review saw.

## 3. Long-range active (Flank)

Looked at: `docs/figures/flank_12km.png`, `docs/figures/flank_patrol.png`, `docs/figures/flank_far_mover.png`,
`docs/figures/flank_env_deep_silt_1000m.png`, `docs/figures/flank_trial_1000m.png`,
`docs/figures/scenes/flank_12km.png`, `docs/figures/scenes/flank_12km_ocean_front.png`,
`docs/figures/scenes/flank_seamount_3d.png`, `docs/figures/scenes/flank_trial_sea_state_bubble.png`,
`docs/figures/scenes/chain/flank_patrol_chain_3d.png`, `docs/handoff/examples/live_flank_12km_beam.png`,
`docs/handoff/examples/record_ping.png`, `docs/figures/sst_asiaex.png`, `docs/design/link_budgets.png`,
`docs/layouts/beam_patterns_and_grating_lobes.png`.

**What looks wrong or unlike real data, worst first**

- Stale names and stale provenance (section 0, items 2 and 3) [seen, read].
- Flat surface on the 24 `eigenray` scenes (section 0, item 4) [read]. `docs/figures/scenes/flank_12km.png` shows
  hundreds of surface-and-bottom arrivals within 40 dB spread over 0.55 s [seen].
- `docs/figures/scenes/flank_12km_ocean_front.png`: the profile drops 20 m/s in the top 100 m, but the rays are drawn as
  straight zig-zags [seen]; the page draws Bellhop rays matched by bounces as polylines between bounce points
  [inferred from `python/gpusonar/viz/trace.py`].
- The gallery maps show no texture of reverberation or noise and no sidelobes in bearing: a dark field with one bright
  blob (`flank_12km`, `flank_far_mover`, `flank_patrol`) [seen]. The 0 to 30 dB re-median scale clips everything below
  the median [seen]; a real range-bearing display at 12 km in 100 m of water is dominated by bottom reverberation
  structure [inferred].
- The right-hand track panels of the long-range gallery are drawn at full 12 km scale, so the tracks are a few pixels
  [seen].
- Targets are clusters of five isotropic points 30 m apart (`configs/scenarios/flank_12km.yaml`), with no aspect
  dependence, hull length response or wake [read].
- Seamount, canyon, ridge and bank scenes have no reverberation (`docs/figures/scenes/flank_seamount_3d.png`: "no
  reverberation items") [seen]; relief reverberation exists (D-374) and no shipped scene uses it [read].
- `docs/handoff/examples/record_ping.png` shows faint lines crossing 15 to 30 kHz in the 4 s and 7 s echo blocks of a
  6 to 10 kHz record [seen]; cause not found [inferred: overlapping chirps and the plot's leakage].
- What looks right [seen]: the multipath smear growing with water depth across `flank_env_*`; the surface-bounce and
  bubble-loss law panel of `flank_trial_sea_state_bubble`; the SST time-spread comparison; the three-row vernier
  elevation patterns; the HFM chirp in the echo spectrograms.

**Physics not switched on (long-range active, 67 scenes with a transmit)**

| physics | state |
| --- | --- |
| wind on the eigenray paths | off by stated override in 24 [read] (kept as controls); on in seven `_wind` twins since sonar-h8wx |
| boundary reverberation | none in 37 of 70 [read] |
| 3-D relief reverberation, bistatic, multi-bounce reverberation | options exist (D-374); one scene uses `multi_bounce` [read] |
| volume reverberation | one scene (`flank_sst_shallow`) [read] |
| range-dependent water | 3 `ssp_*` scenes and `flank_12km_ocean_front`; the four `flank_env_*` waters are range-independent [read] |
| altimetry | no scene [read] |
| target aspect and strength model | none: isotropic points [read] |
| board clocks | on in the `_clocks` sonars [read]; element gain and phase errors not reachable from YAML [read] |
| ownship attitude | `platform.rates` in 5 scenes [read] |
| interference from other sonars | no option [read] |

## 4. Passive

Three scenes listen: `flank_passive_moving_ships` (two ships), `asiaex_dahl_2004` and `sst_asiaex` (one CW source each,
validation) [read]. Looked at: `docs/figures/scenes/flank_passive_moving_ships.png`,
`docs/figures/scenes/flank_passive_moving_ships_3d.png`, `docs/scenarios/flank_passive_moving_ships.png`,
`docs/figures/sst_asiaex.png`.

**What looks wrong or missing, worst first**

- There is no passive output picture: no LOFARgram, no DEMON spectrum, no bearing-time record longer than 4 s
  [seen: no such PNG under `docs/`]. The scene page's bearing-time panel is two flat lines over 4 s, and its spectrogram
  (60 dB span) shows broadband only [seen]. The signal model is there: a run in scratch (section 6) finds the machinery
  lines at 4419 and 4831 Hz, 15.8 and 18.4 dB over the median at 1 Hz bins (4400 and 4800 Hz Doppler-shifted), and
  DEMON lines at 8.0 and 12.6 Hz (the two blade rates), 28 to 31 dB over the median [measured here, ours].
- No seabed: the environment is `deep_no_bottom_return` with the array at 80 m [read]; shallow-water passive
  propagation is dominated by bottom-interacting paths [inferred]. The sound speed is set to 1500 m/s "to align the
  4.0 s receive window with pings.interval" [read].
- 16 s of data in total [read]: no track can develop on the bearing-time record.
- The geometry figure shades a "receive window 0 to 1.5 km" and both ships lie outside it, at 3 km [seen]; for a
  passive record the range window means nothing [inferred].
- The machinery harmonics rise with order (4th at 148 dB against 132 dB for the fundamental,
  `configs/scenarios/flank_passive_moving_ships.yaml`) [read], chosen to put tonals in the 4 to 6 kHz band [inferred];
  machinery lines of real ships are strongest below 1 kHz [inferred].
- Ambient noise `spectrum: flat` across the band [read]; no rain, biologics or directional shipping noise [read].
- Stale name on the page (section 0, item 2) [seen].

## 5. Meshes and environments

**Meshes** (built from each scenario's items with `python/gpusonar/sim/mesh_targets.py` `mesh_from_config`; counts ours)

| mesh | scenes | faces | edge median / max (m) | closed | notes |
| --- | --- | --- | --- | --- | --- |
| `ship_hull` 18 m (deckhouse, hold, mast) | fls 120k/330k/400k mesh shipwreck, sas_minsas and sas_uhf mesh shipwreck | 3979 | 0.49 / 0.75 | no: 213 boundary edges (open hold and deck edges) | the same hull in five scenes (since sonar-r6hk three: the SAS pair has a 22 m midship-bridge hull) |
| `ship_hull` 14 m | `fls_750k_mesh_harbour_hull` | 4041 | 0.36 / 0.58 | no: 213 boundary edges | |
| `ship_hull` 10 m | `flank_trial_sea_state_bubble` | 784 | 0.67 / 1.50 | no: 104 boundary edges | |
| `manta_mine` | 9 scenes | 728 to 952 | 0.10 to 0.13 / 0.14 to 0.17 | yes, except `sas_uhf_mesh_shipwreck`: 3 boundary edges (a crack; closed since sonar-r6hk, `tests/python/test_mesh_quality.py`) | 24 to 28 azimuth facets |
| `box` 1.2 m | thermocline mesh pair | 384 | 0.21 / 0.30 | yes | |
| `configs/meshes/finned_cylinder.obj` | thermocline obj pair | 1464 | 0.25 / 0.30 | yes | 16 azimuth facets, hand-authored |
| `dihedral`, `trihedral` | 5 scenes | 48 to 768 | 0.04 to 0.40 | open plates by design | calibration reflectors, quay corner |

No pair of faces shares a directed edge (orientation consistent) and every closed mesh has positive signed volume
(outward normals) [measured here]. Against wavelength [ours]: a flat facet of chord L on a surface of radius R departs
from it by L^2/8R; for the hull (L = 0.5 m, R about 2.25 m) that is 14 mm, about 1.1 wavelengths at 120 kHz, 3 at
330 kHz and 5.6 at 600 kHz, against the usual lambda/8 for a smooth specular return; for the mine (L = 0.13 m,
R = 0.5 m) 4 mm, 0.3 to 1.1 wavelengths. The facets are much larger than every sonar's resolution cell (1.25 to
3.75 cm in range). So curved surfaces return as a few bright flat-plate glints and the rest of the hull is dark, which
is what the showcases show [seen]. The facets have no roughness (no diffuse part), no edge diffraction, a constant
`reflection: 0.85` at every angle and frequency, and no elastic response [read]. All shapes are procedural or
hand-made; none is from a survey or a published target model [read]. Meshes appear only in free-field, `refracted` or
first-order `image_source` scenes, with no noise in the mesh showcases [read].

**Environments** [read]: 11 named bases, 17 inline environments and 9 scenes with no `environment:` key, across 132 scenes; 109 isovelocity, 23 with a
profile (all illustrative, `illustrative: true` or "ours" in the headers); every bed flat except six 3-D grids and the
range-profile scenes; bottoms are textbook half-spaces, and two different "sand" rows are in use (1650 m/s, 1.9,
0.8 dB/wavelength in `configs/environments/coastal_12c_sand.yaml`; 1600 m/s, 1.8, 0.5 in
`configs/environments/coastal_12c_bellhop_sand.yaml`); one layered elastic bottom (`flank_elastic_layered_bottom`);
no altimetry; no measured site. `docs/figures/environment/environment_overview_shallow.png` looks like noise with no
range trend [seen]: it samples 150 ranges over 3 km at 1 kHz (`tools/environment_overview.py`), about 13 wavelengths a
sample, so the interference pattern aliases [inferred]. It also shades a summer profile while its own title says the
image-source tier (one speed) [seen]. `docs/figures/environment/environment_overview_deep.png` and
`docs/figures/environment/ambient_noise.png` look right [seen].

*Follow-up (sonar-umqd, 2026-12-08; the owner: "add new twins, change nothing"):* nine realistic-environment twins
(`<base>_realenv`) now sit beside two FLS, two SAS, three long-range active and two passive scenes, each with a
depth-varying profile and, where the scene can show it, bed relief, on the `refracted` or `eigenray` tier; every shipped
scene above is unchanged. Still illustrative (ours), not measured sites: `docs/tasks/REALENV_TWINS.md`.

## 6. What was run here

- Mesh statistics for every mesh item of `configs/scenarios` (section 5): `mesh_from_config` on the built module, no
  simulation.
- `run_scenario("flank_passive_moving_ships")` on the host, NumPy defaults, 4 pings: channel 0, 8192-point Hann-windowed
  averaged spectrum and the envelope spectrum (section 4). Nothing else was simulated; no committed figure was
  regenerated.

## 7. Ten changes that would most improve realism, ranked

| rank | change | moves a shipped result | rough cost |
| --- | --- | --- | --- |
| 1 | Teach `python/gpusonar/viz/trace.py` the `refracted` tier (profile, bottom, curved rays) and `paths: own` (own rays, own provenance); redraw the 13 refracted pages, the 35 eigenray pages and the 47 pictures with old names | no (pictures only) | 1 to 2 days of code and tests; one GPU page job |
| 2 | Put the site's wind on the 24 long-range `eigenray` paths (drop the "so that the record does not change" overrides) | yes: owner decision, before -> after on `flank_12km` first | config only; one gallery GPU run |
| 3 | Give every SAS and FLS scene a noise floor (Wenz or a stated receiver noise) and fill shadows with it (FLS done, `sonar-lhd7`, but for `point_grid_p4_2v`; SAS open) | yes | config; GPU rerun of the gallery and showcases |
| 4 | Replace the sparse point seabeds with developed speckle (at least one scatterer per resolution cell, or `WorldTexture` K-clutter) in the survey, boulder, ripple, wreck and minefield scenes | yes | compute: about 0.4 M scatterers per small patch (`sas_minsas_speckle`), GPU |
| 5 | Run the SAS and mesh FLS scenes with surface and bed multipath (`image_source`) instead of free field | yes | config; GPU; `sas_auv_multipath` already shows the cost (`docs/handoff/OUTPUTS.md` 1.4) |
| 6 | A passive set: a bottom, minutes of data, several ships, directional shipping noise, and LOFARgram, DEMON and bearing-time pictures from the chain's own outputs | no (new opt-in scenes) | a few days: scenes, a figure tool, GPU time |
| 7 | Meshes: subdivide curved parts to a sagitta under lambda/8 or interpolate vertex normals, add a diffuse (rough) facet term, close the `sas_uhf` mine, add a published or surveyed target | yes for mesh scenes | 1 to 2 weeks; compute grows with facet count |
| 8 | Switch on the reverberation options no shipped scene uses: relief reverberation on the seamount/canyon/ridge scenes, `WorldTexture`, `spectral_3d`, `dahl_1999_bistatic`, `bragg_capillary`, `two_scale` on representative scenes | yes | config; GPU and Bellhop3D time |
| 9 | Array and platform realism from YAML: element gain, phase and position errors (exposed to `run_scenario`), ownship attitude on FLS, navigation error on FLS and long-range, cross-ping carryover; add self-noise and other-sonar interference as new options | yes where switched on | small code for the YAML keys; new options are packages of their own |
| 10 | Environments from a site: a measured profile, a layered sediment from `configs/sediments.yaml`, range-dependent bathymetry and altimetry for a trial rehearsal; one sand row, not two; fix the aliased shallow TL figure | yes | medium; depends on owner data (`docs/tasks/REAL_DATA.md`) |
