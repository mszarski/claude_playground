# What the system produces today

Part of the handoff set ([README](README.md); open-work roadmap in [`docs/FUTURE_WORK.md`](../FUTURE_WORK.md)). This page shows the outputs as they stand through decisions D-291 to D-303, checked against the tree to D-337 on 2026-12-04 (`sonar-ho7w`: the design outputs regenerated at the bottom-centre projector in D-327, the depth plan's continuous reach of D-336, the refracted scenes' views of D-332 and D-337) and again to D-344 (`sonar-l9cf`: the 24 FLS scenes moved to a Mills cross redrawn under their cross sonar's name, the six new ones of D-344, `fls_arrays.png` with the transmit lines; the gallery is still D-297's, `sonar-tmvu`) (2026-12-02: full 57-file CUDA gallery regenerated in `D-297` on `a10g-large` job `6b0fcd1c54072e8b7177212e`, reproducing every printed target/track/dB figure of `D-279`'s L4 gallery; **all 108 of 108 scenarios at D-303 (112 of 112 since D-304 to D-308; 122 of 122 since D-332 and D-337; 132 of 132 since D-344, `docs/SCENARIO_ATLAS.md`)** — including the 6 new 3-D triangle-mesh Kirchhoff `PO` + `SBR` + `MeshBVH` shipwreck/harbour scenarios across `sas_minsas120`, `sas_uhf_600k`, and `fls_120k/330k/400k/750k` (D-301) — rendered across geometry, 2-D, formed-beam-sector 3-D (`D-297`, `sonar-08sh`) and interactive WebGL views in [`docs/SCENARIO_ATLAS.md`](../SCENARIO_ATLAS.md); hydrophone layouts across all **27 base sonars at D-303 (28 since `fls_330k_3d`, D-304; 33 since the five 3 x 40 builds, D-322)**, physical lobes and formed sector beam banks (`docs/layouts/formed_beams_3d.png`) in [`docs/HYDROPHONE_LAYOUTS.md`](../HYDROPHONE_LAYOUTS.md); Flank physics primer in [`docs/FLANK_PHYSICS_PRIMER.md`](../FLANK_PHYSICS_PRIMER.md); assumptions and Section 7 mathematical specifications in [`docs/ASSUMPTIONS_AND_REFERENCES.md`](../ASSUMPTIONS_AND_REFERENCES.md); and L4/A10G measurements through `D-303`): the gallery pictures, the scene pages, 3-D beam layouts and chain views (section 1.11), the headline numbers with their sources, what a
live-chain report looks like, and how to make each of them again.

**Everything on this page is simulated.** No picture, track or timing here comes from a
sonar, a vehicle or recorded data. Target strengths, source levels, bottom and surface
strengths are placeholders or textbook values, flagged in the config files that hold them
(`docs/STATUS.md`, first paragraph).

**Not regenerated for this page.** Every number is copied from a committed file, which is
named beside it. The gallery tables were filled by reading `docs/figures/gallery.json`
directly; the keys are named in each section so a reader can check them.

## 1. The gallery

`tools/gallery.py` runs 26 scenes end to end (simulate, condition, image, and where the
scene has movers detect, track and classify) and writes one picture, one animation and one
entry of `docs/figures/gallery.json` per scene.

- The committed gallery (57 files in `docs/figures/`) is the full-size CUDA run on branch
  `claude/gpu-sonar-suite-u289p5` regenerated in `D-297` (`a10g-large`, Hugging Face job `6b0fcd1c54072e8b7177212e`,
  `l4x1` unavailable in `SCHEDULING`), reproducing `D-279`'s L4 gallery (`6b0d19b56c5d61fff190b8fd`) to every printed
  target, track, class and dB figure (`flank_12km` `centroid_error_m` `3.482 -> 3.485 m` from FP32 reduction order; all
  other metrics within `<= 1e-3`), with `FLANK_MULTIPATH = True`
  and `RANGE_DOPPLER = "full"` on by default (`sonar-ittr`), `classify.MAX_STEP_FRACTION = 0.65` (`D-292`, `sonar-ya9s`),
  the 2 s hyperbolic long-range baseline (D-262),
  per-frequency reverberation Doppler (D-251), and D-272's default `exp(+i omega t)` sub-critical reflection and Bellhop
  `.arr` phase (`propagation.reflection_phase: exp_plus_iwt`; `--no-flank-multipath --range-doppler off` reproduces
  D-273's `bd3fa6f0`, job `6b0c0bef54072e8b71703d2d`): every entry has `backend: "cuda"`, `quick: false`; the `seconds`
  entries sum to 714.4 s on `a10g-large` (627.6 s on L4 in D-279's, 625.3 s in D-273's, 638.9 s in D-262's, 498 s in D-253's).
- **Worse against D-273's gallery (`bd3fa6f0`, job `6b0c0bef54072e8b71703d2d`), first:** `flank_12km` the ship's track
  0.3 -> 2.3 m from its hull (centre 2.6 -> 3.5 m, speed 6.30 ± 0.21 m/s unchanged, 11 tracks); FLS mooring buoys shift
  by up to +0.2 m (`fls_120k_transit` 0.7 -> 0.8 m, `fls_330k_transit` 0.4 -> 0.6 m) and `fls_170k_traffic`
  `boat_closing` from centre 4.5 -> 5.8 m (0.0 m from outline). **Better:** `flank_patrol` wreck **14.1 -> 5.6 m**
  (`static`, speed **0.19 ± 0.06 -> 0.06 ± 0.07 m/s**) and submarine **0.9 -> 0.3 m** from outline (**3.11 ± 0.05 ->
  3.02 ± 0.03 m/s**, true 3.0; detections 4 to 5 -> 2 to 3, confirmed tracks 5 -> 3: 1 mover, 1 static, 1 multipath,
  0 uncertain); `flank_env_gravel_30m` ship **15.0 -> 8.4 m** from its hull (centre 15.0 -> 8.5 m, speed 4.71 ±
  0.45 m/s); `flank_env_winter_sand_200m` ship **4.4 -> 3.6 m** from its hull (centre 7.3 -> 6.8 m, speed 6.03 ±
  0.04 m/s); `flank_far_mover` ship **1.2 -> 0.5 m** from its hull (centre 6.8 -> 6.7 m, speed 5.96 ± 0.02 m/s); FLS
  moving boats' centres tighten (`fls_120k_transit` 0.6 -> 0.4 m, `fls_170k_transit` 1.3 -> 0.8 m, `fls_330k_transit`
  0.8 -> 0.6 m). Every named target is tracked as before with the same class; SAS, pool, harbour, rail and buried-object
  scenes agree to the printed digits. Sections 1.2, 1.3, 1.6, 1.7, 1.8, 1.9 and 1.10 are this gallery's.
- **D-273's gallery (`bd3fa6f0`, `exp_plus_iwt` before `sonar-ittr`) vs D-262 (`4720050`, `legacy_d36`), worse first:**
  `flank_env_gravel_30m` moved 8.4 -> 15.0 m (recovered to 8.4 m in D-279), `flank_patrol` wreck 3.4 -> 14.1 m
  (recovered to 5.6 m in D-279), while `flank_env_winter_sand_200m` improved 9.3 -> 4.4 m (32-ch peak 31.2 -> 44.6 dB,
  tracks 6 -> 3) and `flank_12km` 1.1 -> 0.3 m (`uncertain` 1 -> 0).
- **Earlier galleries (D-262 and D-253), worse first:** in D-262 (`4720050`, 2 s HFM under `legacy_d36`) vs D-253,
  `flank_env_winter_sand_200m` moved 2.8 -> 9.3 m, `flank_env_deep_silt_1000m` confirmed tracks 3 -> 2 (nearest track
  301 -> 305 m off, 304.3 m in D-273), `flank_12km` 1.1 -> 0.3 m (`uncertain` 0 -> 1), `flank_env_gravel_30m` 10.0 ->
  8.4 m (tracks 2 -> 3). In D-253 (`082dd21`, per-frequency reverberation Doppler) vs D-179, `fls_170k_traffic` gained
  one mover not on a moving object (movers 3 -> 4; explained by D-259, `sonar-4pon` closed: a wake track, 5 of 8
  full-size seeds under the default law and 3 of 8 under `doppler: centre`, `sonar-ya9s`), `flank_env_gravel_30m`
  confirmed tracks 3 -> 2 (the lost static track was on no object, D-259), `fls_120k_transit` detections 6 to 9 -> 5 to
  8, `fls_120k_cluttered_seabed` tracks 65 -> 66, `flank_patrol` detections 3 to 6 -> 4 to 6 (D-216's, D-259).
- One run, **one seed per scene**. Where a number depends on the seed, section 2.2 has the
  ten-seed figures.
- The gallery's detect-track-classify pipeline is `tools/gallery.py`'s own (it calls
  `detect.cfar`, `detect.cluster` and the tracker directly). It is **not** the live chain
  of `python/gpusonar/live.py` and `libs/live`, though it shares their detector, tracker
  and classifier code. A number from the gallery is not a number from the deployed chain.
- The 26 gallery scenes use clouds of point scatterers on object surfaces (D-41: highlights, shadows,
  layover and speckle, not diffraction or structural resonances), while the 6 new mesh scenes (D-301, `sim/mesh_targets.py`) add exact planar-triangle Kirchhoff `PO`, 2/3-bounce `SBR` corner returns, and `MeshBVH` target-cast seabed shadows.
- Scene descriptions, geometry and the longer reading of each picture are in
  [`docs/SCENARIOS.md`](../SCENARIOS.md), which quotes the same run.

Keys used below, per scene entry of `gallery.json`:

| Key | Meaning |
| --- | --- |
| `targets.<object>.tracked` | a confirmed track lies within the truth gate of the object |
| `targets.<object>.position_error_m` | distance from the track to the nearest point of the object's outline (D-157); for an untracked object, the distance to the nearest track |
| `targets.<object>.centroid_error_m` | distance from the track to the object's centre |
| `targets.<object>.true_velocity_xy`, `track_velocity_xy` | m/s (`true_velocity`, `track_velocity` in `flank_patrol`) |
| `classification.targets.<object>.kind`, `speed_m_s`, `speed_sigma_m_s` | the class of the object's track and its fitted speed |
| `classification.counts` | tracks by class: mover, static, line, multipath, uncertain |
| `classification.movers_not_on_a_moving_object` | false movers |
| `detections_per_ping`, `confirmed_tracks` | counts |
| `object_over_median_db.<object>` | mean image power at the object's scatterers over the image median |
| `peak_over_median_db_by_hydrophone_count` | Flank scenes: map peak over map median with 8, 16, 32 hydrophones |
| `range_estimate` | `first` in the flank scenes: range is the detection's leading edge (D-178) |

### 1.1 FLS, pool to seafloor (pictures only)

**Wrong or missing:** no detection or tracking is run on these four scenes. They are free
field: no floor or surface multipath, which a real pool will have strongly. In
`pool_fls_l12_5d` the rope is barely visible (3.8 dB over the median) and a patch at left
is the side wall seen through a grating lobe, not an object. The `fls_750k` sonar file
behind the harbour scene is a placeholder. The harbour and seafloor pictures and the table below were
made without receiver noise; since `sonar-lhd7` both scenes have it (white, at the in-band Wenz level
against a 210 dB source, ours): the harbour's shadows fill to about -14 dB re the clean image's median
(the noise is 2 dB under it); the seafloor scene's noise is 38 dB under its seabed, so its shadows stay dark.

![pool_fls_l12_5d](../figures/pool_fls_l12_5d.png)

Look at the two wires (bright points at 1 and 2 m), the pipe and the cinder block with the far wall shadowed behind it. Geometry: [`scenarios/pool_fls_l12_5d.png`](../scenarios/pool_fls_l12_5d.png); animation: [`figures/pool_fls_l12_5d.gif`](../figures/pool_fls_l12_5d.gif).


![pool_fls_p4_2v](../figures/pool_fls_p4_2v.png)

Look at the ladder and the three steps against the far wall; the three floats merge into one arc. Geometry: [`scenarios/pool_fls_p4_2v.png`](../scenarios/pool_fls_p4_2v.png); animation: [`figures/pool_fls_p4_2v.gif`](../figures/pool_fls_p4_2v.gif).


![harbour_fls_750k](../figures/harbour_fls_750k.png)

Look at the quay wall, the six pilings and the long shadows of the mooring block and rocks. Geometry: [`scenarios/harbour_fls_750k.png`](../scenarios/harbour_fls_750k.png); animation: [`figures/harbour_fls_750k.gif`](../figures/harbour_fls_750k.gif).


![seafloor_objects_fls](../figures/seafloor_objects_fls.png)

Look at the sphere and the box, each with a shadow on the seafloor behind it. Geometry: [`scenarios/seafloor_objects_fls.png`](../scenarios/seafloor_objects_fls.png); animation: [`figures/seafloor_objects_fls.gif`](../figures/seafloor_objects_fls.gif).


| Scene | `object_over_median_db`, dB | `dynamic_range_db` |
| --- | --- | --- |
| `pool_fls_l12_5d` | `far_wall` 31.0, `side_wall` 13.1, `cinder_block` 42.6, `pipe` 48.0, `rope` 3.8, `wire_1m` 77.5, `wire_2m` 66.8 | 78.2 |
| `pool_fls_p4_2v` | `far_wall` 48.4, `step_1` 34.3, `step_2` 41.2, `step_3` 39.5, `ladder_rail_a` 55.4, `ladder_rail_b` 55.8, `ladder_rung_1` 52.3, `ladder_rung_2` 52.5, `ladder_rung_3` 52.2, `float_1` 45.7, `float_2` 47.7, `float_3` 48.7 | 63.2 |
| `harbour_fls_750k` | `seafloor` 35.7, `quay_wall` 55.8, `piling_1` 56.5, `piling_2` 58.5, `piling_3` 57.8, `piling_4` 55.7, `piling_5` 56.8, `piling_6` 57.0, `mooring_block` 38.1, `rocks` 34.4 | 69.6 |
| `seafloor_objects_fls` | `seafloor` 28.2, `sphere` 43.5, `box` 44.2, `rocks` 35.4 | 59.3 |

### 1.2 FLS, the owner's three designs under way

**Wrong or missing:** the seabed pinnacle is tracked only at 120 kHz; the 5 degree beams
of the 170 and 330 kHz sonars are tilted up and never reach the seabed (as designed, but
it means those two sonars see nothing on the bottom). The tables below are the committed
`gallery.json` of D-354 (`sonar-sd4e`, regenerated after D-351's default-on rough sea surface;
they were D-297's before `sonar-9b1v` corrected them): **at 330 kHz the anchored boat is now
classed `uncertain` (0.95 m/s), not `static`**; `fls_120k_transit` has 2 `uncertain` tracks on
no named object (0 in D-297's); `fls_170k_transit` has none. All four transit/traffic scenes
run `image_source` (the sentence that said 170 and 330 kHz had direct paths only was stale). At 330 kHz the anchored boat's margin over the detection threshold was small in an older run
and has not been measured again (`SCENARIOS.md`).

![fls_120k_transit](../figures/fls_120k_transit.png)

Look at the four tracks with labels: the boat under way (mover), the anchored boat, the buoy and the pinnacle (static). Geometry: [`scenarios/fls_120k_transit.png`](../scenarios/fls_120k_transit.png); animation: [`figures/fls_120k_transit.gif`](../figures/fls_120k_transit.gif).


![fls_170k_transit](../figures/fls_170k_transit.png)

Same objects at 450 m range; the pinnacle is absent. Geometry: [`scenarios/fls_170k_transit.png`](../scenarios/fls_170k_transit.png); animation: [`figures/fls_170k_transit.gif`](../figures/fls_170k_transit.gif).


![fls_330k_transit](../figures/fls_330k_transit.png)

Same objects at 330 kHz; the pinnacle is absent. Geometry: [`scenarios/fls_330k_transit.png`](../scenarios/fls_330k_transit.png); animation: [`figures/fls_330k_transit.gif`](../figures/fls_330k_transit.gif).


| Scene | Object | Tracked | From outline, m | From centre, m | Velocity true -> track, m/s | Class, speed m/s |
| --- | --- | --- | --- | --- | --- | --- |
| `fls_120k_transit` | `boat_under_way` | yes | 0.0 | 0.4 | 0.00, -4.00 -> -0.00, -3.68 | mover, 3.69 ± 0.07 |
| `fls_120k_transit` | `boat_at_anchor` | yes | 0.0 | 0.8 | 0.00, 0.00 -> 0.02, 0.05 | static, 0.05 ± 0.07 |
| `fls_120k_transit` | `mooring_buoy` | yes | 0.9 | 0.9 | 0.00, 0.00 -> 0.03, -0.06 | static, 0.06 ± 0.02 |
| `fls_120k_transit` | `pinnacle` | yes | 0.1 | 6.2 | 0.00, 0.00 -> 0.05, 0.01 | static, 0.05 ± 0.03 |
| `fls_170k_transit` | `boat_under_way` | yes | 0.0 | 1.0 | 0.00, -4.00 -> 0.01, -3.84 | mover, 3.83 ± 0.07 |
| `fls_170k_transit` | `boat_at_anchor` | yes | 0.0 | 2.7 | 0.00, 0.00 -> 0.38, 0.36 | static, 0.56 ± 0.19 |
| `fls_170k_transit` | `mooring_buoy` | yes | 0.4 | 0.4 | 0.00, 0.00 -> 0.00, -0.01 | static, 0.01 ± 0.01 |
| `fls_170k_transit` | `pinnacle` | **no** | nearest track 83.2 m away | | | |
| `fls_330k_transit` | `boat_under_way` | yes | 0.0 | 0.8 | 0.00, -4.00 -> 0.00, -3.99 | mover, 4.00 ± 0.10 |
| `fls_330k_transit` | `boat_at_anchor` | yes | 0.0 | 1.1 | 0.00, 0.00 -> 0.87, 0.30 | **uncertain**, 0.95 ± 0.14 |
| `fls_330k_transit` | `mooring_buoy` | yes | 0.8 | 0.8 | 0.00, 0.00 -> 0.01, -0.11 | static, 0.10 ± 0.04 |
| `fls_330k_transit` | `pinnacle` | **no** | nearest track 24.4 m away | | | |

| Scene | Pings | Detections per ping | Confirmed tracks | mover / static / line / multipath / uncertain | Movers not on a moving object |
| --- | --- | --- | --- | --- | --- |
| `fls_120k_transit` | 10 | 6 to 8 | 7 | 1 / 4 / 0 / 0 / 2 | 0 |
| `fls_170k_transit` | 10 | 3 to 5 | 4 | 1 / 3 / 0 / 0 / 0 | 0 |
| `fls_330k_transit` | 10 | 2 to 4 | 3 | 1 / 1 / 0 / 0 / 1 | 0 |

### 1.3 FLS with clutter: cluttered seabed, rough surface, traffic

**Wrong or missing:**

- **`fls_120k_rough_surface` reports false movers: 6 in this run, 78 over ten seeds**
  (D-170). They are specular points on moving wave faces where the beam meets the surface.
  No threshold on fit, extent, SNR, hits or speed separates more than 57 of the 78 without
  losing a boat track. Kept as a known limit; no classifier change.
- In the same scene the **kayak and the mooring buoy are not tracked**, and the boat's
  velocity is off (table).
- **`fls_170k_traffic` reports one false mover since the gallery of D-253** (movers 3 -> 4; none
  before). Which and why (D-259): a track on the crossing boat's still wake hopping between wake
  clusters (2.54 ± 0.33 m/s against 2.31 m/s needed); over 8 full-size seeds such a mover
  appears in 5 (3 of 8 under `doppler: centre`). `D-292` (`sonar-ya9s` closed) enabled
  `classify.max_step_fraction: 0.65` (`rule: "hop"`) by default, demoting single-step two-cluster wake hops,
  while on this gallery seed (`seed=42`) the wake track steps across intermediate clusters below `0.65 * net`
  and remains `1` false mover. `tools/gallery.py --evidence` (opt-in) writes each track's classifier evidence into `gallery.json`.
- `fls_120k_cluttered_seabed` makes 66 tracks for two boats; 10 are `uncertain` and 2 are
  `line`. Everything on the bed makes a track.
- `fls_170k_traffic`: the closing boat's track is 5.9 m from the boat's centre (4.5 m without
  `RANGE_DOPPLER = "full"`) because its detections are on the propeller, 5.3 m astern of amidships
  (D-169). 11 tracks for three boats (13 before D-354).
- Merging close FLS detections before tracking cures one scene and harms two; it is off
  (D-135, issue `sonar-mib`).

![fls_120k_cluttered_seabed](../figures/fls_120k_cluttered_seabed.png)

Look at the pipeline (a line across the picture), the wake astern of the moving boat, and how many seabed objects carry a track. Geometry: [`scenarios/fls_120k_cluttered_seabed.png`](../scenarios/fls_120k_cluttered_seabed.png); animation: [`figures/fls_120k_cluttered_seabed.gif`](../figures/fls_120k_cluttered_seabed.gif).


![fls_120k_rough_surface](../figures/fls_120k_rough_surface.png)

Left: the first ping, true positions circled. Right: the tracks; look at the mover tracks 50 to 110 m ahead that are on no object (the wave glints), and at the kayak and the buoy, which have no track. Geometry: [`scenarios/fls_120k_rough_surface.png`](../scenarios/fls_120k_rough_surface.png); animation: [`figures/fls_120k_rough_surface.gif`](../figures/fls_120k_rough_surface.gif).


![fls_170k_traffic](../figures/fls_170k_traffic.png)

Look at the three boats: closing, crossing and at anchor. Geometry: [`scenarios/fls_170k_traffic.png`](../scenarios/fls_170k_traffic.png); animation: [`figures/fls_170k_traffic.gif`](../figures/fls_170k_traffic.gif).


| Scene | Object | Tracked | From outline, m | From centre, m | Velocity true -> track, m/s | Class, speed m/s |
| --- | --- | --- | --- | --- | --- | --- |
| `fls_120k_cluttered_seabed` | `boat_under_way` | yes | 0.0 | 0.9 | 1.71, -4.70 -> 1.70, -4.73 | mover, 5.04 ± 0.09 |
| `fls_120k_cluttered_seabed` | `boat_at_anchor` | yes | 0.0 | 0.9 | 0.00, 0.00 -> 0.04, 0.00 | static, 0.04 ± 0.03 |
| `fls_120k_rough_surface` | `boat_under_way` | yes | 0.0 | 0.9 | 0.87, 4.92 -> 0.46, 5.55 | mover, 5.61 ± 0.33 |
| `fls_120k_rough_surface` | `kayak` | **no** | nearest track 41.3 m away | | | |
| `fls_120k_rough_surface` | `mooring_buoy` | **no** | nearest track 88.5 m away | | | |
| `fls_170k_traffic` | `boat_closing` | yes | 0.0 | 5.9 | -5.98, 0.52 -> -5.97, 0.49 | mover, 6.00 ± 0.02 |
| `fls_170k_traffic` | `boat_crossing` | yes | 0.0 | 0.4 | 0.35, 3.98 -> 0.39, 3.88 | mover, 3.90 ± 0.08 |
| `fls_170k_traffic` | `boat_at_anchor` | yes | 0.0 | 1.6 | 0.00, 0.00 -> -0.12, 0.13 | static, 0.18 ± 0.08 |

| Scene | Pings | Detections per ping | Confirmed tracks | mover / static / line / multipath / uncertain | Movers not on a moving object |
| --- | --- | --- | --- | --- | --- |
| `fls_120k_cluttered_seabed` | 8 | 54 to 65 | 66 | 1 / 53 / 2 / 0 / 10 | 0 |
| `fls_120k_rough_surface` | 8 | 42 to 55 | 56 | 8 / 1 / 5 / 0 / 42 | 6 |
| `fls_170k_traffic` | 8 | 8 to 13 | 11 | 3 / 3 / 0 / 0 / 5 | 1 |

### 1.4 SAS with unknown motion: `wreck_sas`, `minefield_sas`

**Wrong or missing:** **both scenes are free field, as is every shipped SAS scene except
`sas_auv_multipath`** (not in the gallery): no surface or bed multipath. With bed multipath (D-201)
the bed-bounce copy of a target above the bed is its brightest echo, 2.7 to 6.6 dB over the direct
one, and the sharpness measure below falls from 178,767 to 63,747 in that scene against its
free-field twin (issue `sonar-ya2c`). Both scenes were re-drawn in D-171 (their seabed widened), so their
sharpness and object levels cannot be compared with any gallery before D-174. `wreck_sas`
sway error went 0.045 -> 0.053 wavelengths with the new draw. The `minefield_sas`
echo-synthesis benchmark row in `RESULTS.md` is still of the old scene (section 2.6). The
seafloor is 25 to 30 scatterers per square metre: separate points, not developed speckle.
Motion estimation has no GPU code. The accuracy bounds are ours; the paper states none
(D-164).

![wreck_sas](../figures/wreck_sas.png)

Compare the three panels: navigation only (smeared), estimated motion, true motion. Geometry: [`scenarios/wreck_sas.png`](../scenarios/wreck_sas.png); animation: [`figures/wreck_sas.gif`](../figures/wreck_sas.gif).


![minefield_sas](../figures/minefield_sas.png)

Look at the two cylinders, the sphere and the rocks, each with a highlight towards the sonar and a shadow behind, and the ripple stripes. Geometry: [`scenarios/minefield_sas.png`](../scenarios/minefield_sas.png); animation: [`figures/minefield_sas.gif`](../figures/minefield_sas.gif).


| Scene | `pings` | `scatterers` | `sway_error_rms_wavelengths` | `heave_error_rms_wavelengths` | `sharpness`: navigation only / estimated / true | estimated over true |
| --- | --- | --- | --- | --- | --- | --- |
| `wreck_sas` | 80 | 13,555 | 0.053 | 0.044 | 59.6 / 219.6 / 224.6 | 0.978 |
| `minefield_sas` | 80 | 20,558 | 0.022 | 0.044 | 140.4 / 275.4 / 277.9 | 0.991 |

### 1.5 SAS, the owner's MINSAS-class design, and rail SAS

**Wrong or missing:** free field, as every gallery SAS scene (section 1.4). Navigation is exact in these five scenes; no motion is estimated.
Fainter copies ("ghosts") of bright objects appear about 10 m up and down the track in the
sparse scenes (a grating lobe of the receive array; -47 to -54 dB at the peak of a point target,
`tests/python/test_minsas_resolution.py`, but about -30 dB in energy, so an extended object's copy stands about
30 dB under it: `docs/tasks/SAS_IMAGE_QUALITY.md` section 8). On developed speckle they fall to a few dB over the
bed beside bright objects (+2.8 dB measured beside a box 17 dB over the bed); they are not removed. **Since
`sonar-v6rn`** the SAS reconstruction weights them down by default (`ambiguity_suppression: weight`): the copy's energy
falls from about -31 to -36 dB of its object's, the copy region beside a box 18 dB over a dense bed from +3.5 to +1.6 dB
over the bed mean, and the along-track main lobe widens from 1.84 to 2.35 cm on a reduced strip; the `sas_auv` scenes
of section 1.4 are left as they were (the weight would cost them too much resolution)
(`docs/tasks/SAS_IMAGE_QUALITY.md` section 12); the committed figures and numbers below are the state before until the
GPU re-render. The wreck's mast barely shows (1.2 and 4.0 dB over the median).
The committed figures and the table below show the survey, boulder and ripple seabeds at 8 to 18 scatterers
per square metre against about 2500 resolution cells, so they image as separate points. **Since `sonar-2djs` the
scenes carry 5000 per square metre (two per cell), Wenz receiver noise, and their figures are scaled to the seabed
mean, not the median; the figures and the numbers here wait for their GPU re-render (`GPUSONAR_JOB=gallery`) and
are the old state until then** (`docs/tasks/SAS_IMAGE_QUALITY.md` section 8). Rocks are rough spheres
with no facets. `rail_objects` uses exact rail positions; the perturbed case
(`rail_position_errors`) is not imaged with correction.

![sas_minsas_survey](../figures/sas_minsas_survey.png)

Look at the wreck (hull, deckhouse) and its shadow away from the sonar, the cable and the calibration cube; the ghosts of hull and cable are visible along track. Geometry: [`scenarios/sas_minsas_survey.png`](../scenarios/sas_minsas_survey.png); animation: [`figures/sas_minsas_survey.gif`](../figures/sas_minsas_survey.gif).


Leg 1 at one image pixel per file pixel: [`figures/sas_minsas_survey_leg1_full.png`](../figures/sas_minsas_survey_leg1_full.png).

![sas_minsas_speckle](../figures/sas_minsas_speckle.png)

This is the texture a real sonar picture should have: continuous speckle, bright faces, clean shadows. Geometry: [`scenarios/sas_minsas_speckle.png`](../scenarios/sas_minsas_speckle.png); animation: [`figures/sas_minsas_speckle.gif`](../figures/sas_minsas_speckle.gif).


![sas_minsas_boulder_field](../figures/sas_minsas_boulder_field.png)

Look at the bright face of each boulder towards the sonar and the shadow behind it. Geometry: [`scenarios/sas_minsas_boulder_field.png`](../scenarios/sas_minsas_boulder_field.png); animation: [`figures/sas_minsas_boulder_field.gif`](../figures/sas_minsas_boulder_field.gif).


![sas_minsas_rocky_ripples](../figures/sas_minsas_rocky_ripples.png)

Look at the ripple stripes, the outcrop and the cable (a thin bright line). Geometry: [`scenarios/sas_minsas_rocky_ripples.png`](../scenarios/sas_minsas_rocky_ripples.png); animation: [`figures/sas_minsas_rocky_ripples.gif`](../figures/sas_minsas_rocky_ripples.gif).


![rail_objects](../figures/rail_objects.png)

Look at the ball, pipe, brick and pebbles on the pool floor, each with a shadow. Geometry: [`scenarios/rail_objects.png`](../scenarios/rail_objects.png); animation: [`figures/rail_objects.gif`](../figures/rail_objects.gif).


| Scene | `pings` | `scatterers` | `object_over_median_db` (for MINSAS scenes under `legs.leg_1`), dB |
| --- | --- | --- | --- |
| `sas_minsas_survey` | 160 | 21,367 | `seabed` 46.6, `wreck_hull` 39.5, `wreck_deckhouse` 30.5, `wreck_mast` 1.2, `cable` 54.2, `rocks` 44.7, `calibration_cube` 52.0 |
| `sas_minsas_speckle` | 44 | 445,567 | `seabed` 14.2, `calibration_cube` 29.7, `cable` 21.5, `rocks` 24.4, `pipe` 27.1 |
| `sas_minsas_boulder_field` | 64 | 27,620 | `sand` 42.0, `boulders` 46.0 |
| `sas_minsas_rocky_ripples` | 64 | 31,992 | `rippled_sand` 42.7, `outcrop` 42.8, `stones` 44.3, `cable` 47.2 |
| `rail_objects` | 151 | 22,942 | `floor` 28.0, `ball` 29.7, `pipe` 31.7, `brick` 30.1, `pebbles` 27.7 |

Other keys: `sas_minsas_survey.legs.leg_1.far_strip_over_near_strip_db` is
-38.1 dB (the
shadow beyond the wreck); `sas_minsas_speckle.legs.leg_1.speckle_contrast` is
1.21 (1.0 is fully
developed); where the calibration cube's along-track copy falls the image is
2.1 dB
over bare seabed (`ghost.calibration_cube.at_copy_over_bare_seabed_db`).

### 1.6 Buried objects: `buried_objects`

**Wrong or missing:** the sediment is a class, not a survey (1700 m/s, medium sand; D-212). Since
D-212 the scene uses `penetration: fluid` (a transmission coefficient per leg and attenuation along the
sediment leg) where it had one refracted path with unit transmission; the entry and figures below were
regenerated for it after D-240 (L4, job 6b08c12b54072e8b71683be9, commit `8391941`): cylinder over
clutter 21.12 -> 20.32 dB, as D-212 predicted; the depths did not move. The whole gallery's regeneration of
D-253 gives the same numbers to the digits below. The clutter level against the
objects is still an assumption of the scenario file, not a prediction.

![buried_objects](../figures/buried_objects.png)

Two depth slices (at the cylinder's top, 0.25 m, and the sphere's top, 0.14 m) and a section of x against depth, all with refraction on; the refraction-off depths are in the table only. Geometry: [`scenarios/buried_objects.png`](../scenarios/buried_objects.png); animation: [`figures/buried_objects.gif`](../figures/buried_objects.gif).


| Key | True | Refraction on | Refraction off |
| --- | --- | --- | --- |
| `cylinder_top_depth_m` | 0.25 | 0.26 | 0.23 |
| `sphere_top_depth_m` | 0.14 | 0.14 | 0.13 |

`cylinder_over_clutter_db`: 20.3 dB (`gallery.json`: 20.35 in D-273; 20.32 in D-253/D-262; 21.12 before).

### 1.7 Flank array: `flank_patrol`

**Wrong or missing:**

- **The small vehicle (-3 dB, 2 m/s) is never detected**: no detection above the cut near
  it on any ping of ten seeds (D-178). In `gallery.json` its
  `position_error_m` of 1280 m is the distance to the nearest
  unrelated track. **It is a hard target on purpose, not a defect** (D-198, issue `sonar-80b`
  closed; the owner chose to leave it): it is below the scene's bottom reverberation, its 4 m
  cell 3.8 to 5.1 dB over the local background against the gallery's 12 dB cut; the live chain's
  defaults miss it by 0.8 dB; the opt-in `cfar.integrate_cells: [1, 4, 16]` detects it at the cost
  of one extra detection a ping. The noise-only link budget predicts about 30 dB for it; with the
  reverberation term (`sonar-w2w3`, D-221, D-227) the coverage picture predicts 10.25 dB against
  12.06 dB for the stationary vehicle (`8.6 dB` moving with the 1 s LFM) under D-272's `exp(+i omega t)`
  sub-critical reflection phase (`docs/PHYSICS_NOTES.md` Sec. 32). [`SCENARIOS.md`](../SCENARIOS.md), `flank_patrol`.
- 3 tracks for two objects with `FLANK_MULTIPATH = True` and `RANGE_DOPPLER = "full"` (`sonar-ittr`; 5 tracks with
  `--no-flank-multipath`): merging split multipath clusters inside the tracker's 20 m range gate and half-HPBW, soft-pedestal
  bearings, and multipath track grouping collapse the wreck's split cluster into 1 `static` track 5.6 m from truth (`14.1 m`
  in D-273 without `FLANK_MULTIPATH`, `3.4 m` under `legacy_d36`) and 1 `multipath` track, with 0 `uncertain` (`1` in D-273).
- The outcome rests on an assumed seabed (-27 dB Lambert), wind (5 m/s) and noise (45 dB);
  none is measured. The platform stands still.

![flank_patrol](../figures/flank_patrol.png)

Left: the first ping's range-bearing map with truth circled and detections crossed; there is no cross at the small vehicle. Right: the submarine's track and the wreck's track with its multipath arrival. Geometry: [`scenarios/flank_patrol.png`](../scenarios/flank_patrol.png); animation: [`figures/flank_patrol.gif`](../figures/flank_patrol.gif).


| Scene | Object | Tracked | From outline, m | From centre, m | Velocity true -> track, m/s | Class, speed m/s |
| --- | --- | --- | --- | --- | --- | --- |
| `flank_patrol` | `submarine` | yes | 0.3 | 5.3 | 3.00, 0.00 -> 2.98, 0.01 | mover, 3.02 ± 0.03 |
| `flank_patrol` | `small_vehicle` | **no** | nearest track 1279.7 m away | | | |
| `flank_patrol` | `wreck` | yes | 5.6 | 5.6 | 0.00, 0.00 -> -0.03, 0.02 | static, 0.06 ± 0.07 |

| Scene | Pings | Detections per ping | Confirmed tracks | mover / static / line / multipath / uncertain | Movers not on a moving object |
| --- | --- | --- | --- | --- | --- |
| `flank_patrol` | 6 | 2 to 3 | 3 | 1 / 1 / 0 / 1 / 0 | 0 |

### 1.8 Flank at long range: `flank_far_mover` (6 km), `flank_12km`

**Wrong or missing:**

- **The pictures carry the old names.** The seven long-range gallery pictures (`flank_far_mover`, `flank_12km`, the four
  `flank_env_*`, `flank_trial_1000m`) were renamed in D-364 but not redrawn: their titles still read `popoto_*` and
  "Popoto-board array" (`sonar-9b1v`); the data they show predate `paths: own` (D-361): they are from Bellhop paths.
- **Track association at 12 km is fragile.** About a dozen arrivals of the one ship lie
  inside one tracker gate (the gallery tracker's 1 degree bearing sigma is 210 m across at
  12 km), so which arrival a track takes is decided by small differences. Over ten seeds
  the median distance to the hull is 3.4 m but seed 60 reads 65.4 m (D-178, D-181; issue
  `sonar-tlc`). The gallery seed shown here is a good one.
- `flank_12km` makes 11 tracks for one ship: 1 mover, 10 `multipath` and 0 `uncertain` (12 tracks
  with 1 `uncertain` under `legacy_d36` in D-262; 11 multipath with the 1 s sweep in D-253). Its speed has a wide
  sigma (6.30 ± 0.21 m/s, true 6.0; 6.13 ± 0.24 in D-262; 5.67 ± 0.50 with the 1 s sweep).
- The ship is 3.5 m from its centre (2.3 m from its hull) with `RANGE_DOPPLER = "full"` (`2.6 m` and `0.3 m` in D-273
  with `RANGE_DOPPLER = "off"`; `7.2 m` and `1.1 m` in D-262; `10.9 m` and `2.1 m` in D-253).
- With the 2 s baseline nothing inside 1.5 km is seen, and a mover's raw matched-filter range reads 6 m per m/s of range
  rate off (D-262; `RANGE_DOPPLER = "full"` corrects the ownship component before tracking and the target component at
  scoring and classification, D-277, D-279).
- 100 m of isovelocity water over sand carries about 14 dB more each way than spherical
  spreading: this scene has margin the link budget does not count, and other waters do
  not (1.9). That is Bellhop's incoherent loss under a flat surface, as this scene runs. With the site's 5 m/s wind
  (`flank_12km_wind`, sonar-h8wx) the coherent part of the surface-touching arrivals is 2.9 dB lower one way at the
  ship and all intensity with the incoherent tail 0.07 dB lower (`docs/RESULTS.md`, "The site's wind on the
  long-range eigenray scenes").
- The depth of the ship cannot be read at 12 km (section 2.1); as deployed, depth cannot tell a submerged target
  from a ship there (D-266).

![flank_far_mover](../figures/flank_far_mover.png)

Look at the one mover track on the ship and the multipath track attached to it. Geometry: [`scenarios/flank_far_mover.png`](../scenarios/flank_far_mover.png); animation: [`figures/flank_far_mover.gif`](../figures/flank_far_mover.gif).


![flank_12km](../figures/flank_12km.png)

Left: the first ping; the ship's echo is spread over some 250 m of range behind its true position (circle). Right: one mover and ten multipath tracks, all on the ship. Geometry: [`scenarios/flank_12km.png`](../scenarios/flank_12km.png); animation: [`figures/flank_12km.gif`](../figures/flank_12km.gif).


| Scene | Object | Tracked | From outline, m | From centre, m | Velocity true -> track, m/s | Class, speed m/s |
| --- | --- | --- | --- | --- | --- | --- |
| `flank_far_mover` | `ship` | yes | 0.5 | 6.7 | -6.00, 0.00 -> -5.61, 0.04 | mover, 5.96 ± 0.02 |
| `flank_12km` | `ship` | yes | 2.3 | 3.5 | -6.00, 0.00 -> -5.87, -0.11 | mover, 6.30 ± 0.21 |

| Scene | Pings | Detections per ping | Confirmed tracks | mover / static / line / multipath / uncertain | Movers not on a moving object |
| --- | --- | --- | --- | --- | --- |
| `flank_far_mover` | 6 | 1 to 3 | 2 | 1 / 0 / 0 / 1 / 0 | 0 |
| `flank_12km` | 6 | 5 to 13 | 11 | 1 / 0 / 0 / 10 / 0 | 0 |

| Scene | Peak over map median, 8 / 16 / 32 hydrophones, dB |
| --- | --- |
| `flank_far_mover` | 21.5 / 24.8 / 28.0 |
| `flank_12km` | 22.2 / 25.6 / 28.8 |

### 1.9 Flank in other waters: `flank_env_*`

**Wrong or missing:**

- **Summer over mud (60 m, 4 km): the ship is not detected at all.** No detection on any
  of six pings.
- **Deep water over silt (1000 m, 10 km): the ship is not tracked at its true position**, the nearest track
  304 m off (`304.5 m` in D-279, `304.3 m` in D-273, `304.6 m` in D-262); **2 confirmed tracks with the 2 s baseline, where there were 3**
  (D-262; multipath 2 -> 1). Its echo arrives about 300 m late in range (consistent with a bottom path; not confirmed
  by tracing the arrivals). The mover reported there counts as a false mover, the only one
  in the Flank scenes. Correcting range with the propagation model is not written.
- **Over gravel (30 m, 3 km): the track is 8.4 m from the hull with `RANGE_DOPPLER = "full"` (`15.0 m` in D-273 with
  `RANGE_DOPPLER = "off"`, `8.4 m` under `legacy_d36` in D-262), a mover at 4.71 ± 0.45 m/s (true 6.0; `4.41 ± 0.56`
  in D-262)**, 1 confirmed track (`multipath` 2 -> 0), 32-ch peak 31.9 dB (`29.9 dB` in D-262). With the 1 s sweep it was
  10.0 m short of the hull with the leading edge (33.7 m beyond it before D-178), explained in D-181 as hull geometry
  7.8 m + sweep range-Doppler coupling + leading edge 0.4 m; `RANGE_DOPPLER = "full"` removes the sweep range-Doppler
  part (6.6 m on the 2 s HFM). On seed 52 the ship is `uncertain`, not a mover. 2 confirmed tracks in the gallery of
  D-253, where there were 3 (the static one lost; D-251; it was on no object, D-259).
- **Winter over sand (200 m, 8 km): tracked, 3.6 m from the hull (`4.4 m` in D-273, `9.3 m` in D-262 under `legacy_d36`,
  `2.8 m` with the 1 s sweep)**, 3 confirmed tracks (`1` mover, `2` multipath, `0` uncertain vs `6` tracks / `1` uncertain
  in D-262), a mover at 6.03 ± 0.04 m/s (`6.26 ± 0.48` in D-262), 32-ch peak 44.6 dB (`31.2 dB` in D-262: under
  `exp_plus_iwt` the sub-critical sand duct adds constructively). With the 1 s sweep: a stray detection 18 to
  22 m beyond the hull at ping 1 on every seed (D-170, issue `sonar-2o5`).
- Bottom parameters are textbook values per sediment, and all four waters are
  range-independent.

![flank_env_winter_sand_200m](../figures/flank_env_winter_sand_200m.png)

A surface duct: the ship is held at 8 km with 45 dB (31 dB under `legacy_d36`). Geometry: [`scenarios/flank_env_winter_sand_200m.png`](../scenarios/flank_env_winter_sand_200m.png); animation: [`figures/flank_env_winter_sand_200m.gif`](../figures/flank_env_winter_sand_200m.gif).


![flank_env_gravel_30m](../figures/flank_env_gravel_30m.png)

Strong echo in 30 m of water; the track sits short of the hull. Geometry: [`scenarios/flank_env_gravel_30m.png`](../scenarios/flank_env_gravel_30m.png); animation: [`figures/flank_env_gravel_30m.gif`](../figures/flank_env_gravel_30m.gif).


![flank_env_summer_mud_60m](../figures/flank_env_summer_mud_60m.png)

Nothing to see: no detection. That is the result. Geometry: [`scenarios/flank_env_summer_mud_60m.png`](../scenarios/flank_env_summer_mud_60m.png); animation: [`figures/flank_env_summer_mud_60m.gif`](../figures/flank_env_summer_mud_60m.gif).


![flank_env_deep_silt_1000m](../figures/flank_env_deep_silt_1000m.png)

Left: the bright streak is about 300 m beyond the ship's true range (circle). Right: the mover track lies beside the truth, not on it. Geometry: [`scenarios/flank_env_deep_silt_1000m.png`](../scenarios/flank_env_deep_silt_1000m.png); animation: [`figures/flank_env_deep_silt_1000m.gif`](../figures/flank_env_deep_silt_1000m.gif).


| Scene | Object | Tracked | From outline, m | From centre, m | Velocity true -> track, m/s | Class, speed m/s |
| --- | --- | --- | --- | --- | --- | --- |
| `flank_env_winter_sand_200m` | `ship` | yes | 3.6 | 6.8 | -6.00, 0.00 -> -5.62, 0.05 | mover, 6.03 ± 0.04 |
| `flank_env_gravel_30m` | `ship` | yes | 8.4 | 8.5 | -6.00, 0.00 -> -4.58, -0.11 | mover, 4.71 ± 0.45 |
| `flank_env_summer_mud_60m` | `ship` | **no** | no detection | | | |
| `flank_env_deep_silt_1000m` | `ship` | **no** | nearest track 304.5 m away | | | |

| Scene | Pings | Detections per ping | Confirmed tracks | mover / static / line / multipath / uncertain | Movers not on a moving object |
| --- | --- | --- | --- | --- | --- |
| `flank_env_winter_sand_200m` | 6 | 3 to 5 | 3 | 1 / 0 / 0 / 2 / 0 | 0 |
| `flank_env_gravel_30m` | 6 | 1 to 3 | 1 | 1 / 0 / 0 / 0 / 0 | 0 |
| `flank_env_summer_mud_60m` | 6 | 0 to 0 | 0 | 0 / 0 / 0 / 0 / 0 | 0 |
| `flank_env_deep_silt_1000m` | 6 | 1 to 4 | 2 | 1 / 0 / 0 / 1 / 0 | 1 |

| Scene | Peak over map median, 8 / 16 / 32 hydrophones, dB |
| --- | --- |
| `flank_env_winter_sand_200m` | 37.9 / 41.3 / 44.6 |
| `flank_env_gravel_30m` | 25.5 / 28.9 / 31.9 |
| `flank_env_summer_mud_60m` | 11.6 / 12.1 / 12.5 |
| `flank_env_deep_silt_1000m` | 12.4 / 11.5 / 11.9 |

### 1.10 The present Flank boards: `flank_trial_1000m`

**Wrong or missing:** one +10 dB point target and one ping; a picture, not a detection
study. The 27.5 kHz band of the present boards cannot reach 12 km (section 2.1).

![flank_trial_1000m](../figures/flank_trial_1000m.png)

Look at the peak at 1000 m on the target's bearing. Geometry: [`scenarios/flank_trial_1000m.png`](../scenarios/flank_trial_1000m.png); animation: [`figures/flank_trial_1000m.gif`](../figures/flank_trial_1000m.gif).


| `peak_range_m` | `true_range_m` | `peak_bearing_deg` | `peak_over_median_db` |
| --- | --- | --- | --- |
| 1000.1 | 1000.0 | 0.0 | 29.6 |

### 1.11 Scene pages, 3-D beam layouts and architecture diagrams (D-248, D-253, D-290, D-295, D-297)

**What is missing or wrong first** (`docs/tasks/VISUALIZATION.md` sections 12 to 14; ours): all four tone-and-sweep
scenes (`flank_patrol_doppler`, `flank_patrol_doppler_tone`, `flank_patrol_doppler_underway`, `flank_12km_doppler`)
are now rendered in `docs/figures/scenes/` (`D-290`) and their full-rate `.trace.json` + `228` WAVs were verified on CUDA
(`D-295`, job `6b0f647454072e8b71760e82`), while **human ear listening review remains open** (`sonar-6k79`): audio is
checked by spectrum, envelope, peak time and level only, and raw `.trace.json` / extra `.audio/` folders stay uncommitted
for disk discipline (`flank_trial_100m.audio/` is committed). Heterodyned FLS and
SAS records were a millisecond click (silent for the four `rail_*` scenes); since D-253 time stretch is the default
for records under 0.5 s (the owner, 2026-11-27; verified across short FLS/SAS scenes in `test_scene_audio.py`, `D-295`). Since D-253 single arrivals are ranked by the
synthesis's own amplitude (72 were silent before). The `eigenray3d` rays are Bellhop3D's own re-shot in its ray mode and matched by bounce counts (0 to 13.7 m
from the target); per-bounce losses are the same law evaluated again, not the provider's numbers. The scene pages
are not the gallery: they show what the simulator puts into a record; since D-253 `--chain` adds what the live
chain makes of it (below).

**The chain view (D-253, D-292; `docs/tasks/VISUALIZATION.md` section 15; ours). Wrong or missing first:** all seven forward-looking sonars now have tuned deployment files with `look: boresight`, range-cell/CFAR sizing, and tracker gates (`D-257`, `D-286`, `D-292`, `sonar-tpex` and `sonar-w3fq` closed), and when no deployment file gives `look` and the default (`look: starboard`, a flank array's) faces away from the boresight, the viewer sets `look: port` and says so on the page; `flank_env_summer_mud_60m` gives no detection on
its 6 pings; most views are of the gallery's quick form (4 pings); the detector's profile on the page is approximate. `tools/scenario_view.py NAME --chain`
(`--chain-engine python|cpp|both`, `--chain-full` for the scene as written) draws, from the report line and the
opt-in chain taps (default off, read only, report lines bit-identical off and on): the cell map as a fan,
detections, tracks with history and 2-sigma covariances, the truth and each track's distance from it, the
classifier's evidence in the track tables, a 2-D chain page `NAME.chain.png`. Committed under
`docs/figures/scenes/chain/` (0.93 MB, measured in the tree): `flank_patrol.html` and
`fls_120k_cluttered_seabed.html` (CDN pages, 0.40 and 0.30 MB) with their screenshots `*_chain_3d.png`; the pages
refer to a `NAME.chain_audio/` folder that is not committed.

`tools/scenario_view.py` (package `python/gpusonar/viz/`) draws, for one ping of a scenario: the rays per
propagation tier with every bounce (grazing angle, loss), the surface, bed and water models in force with the
reflection and scattering laws at the angles used, the receive beams and the projector's pattern, the parts of the
signal against time, and the list of every model in force with key, value, source and status word. With `--3d` a
3-D page (`three.js`) with the hydrophones, volumetric 3-D beams, targets and rays, and a sound panel that plays the record, its
parts and single arrivals at each hydrophone while dots move along the rays.

**All 132 of 132 scenarios are committed across every visual format** (102 when this section was written, D-297; 128 since D-344, 132 since sonar-kvjc) (indexed in [`docs/SCENARIO_ATLAS.md`](../SCENARIO_ATLAS.md) and [`docs/figures/scenes/index.html`](../figures/scenes/index.html)):
- `docs/scenarios/<name>.png`: **132 of 132** geometry, sound-speed profile and transmission-loss diagrams (`tools/scenario_diagrams.py`).
- `docs/figures/scenes/<name>.png`: **132 of 132** 2-D eigenray, bounce, boundary-law and received-signal pages (`tools/scenario_view.py`).
- `docs/figures/scenes/<name>_3d.png`: **132 of 132** static 3-D formed-beam-sector, target-bearing lobe and 3-D scene perspective figures (`tools/scenario_beams_3d.py`, `D-297`, `sonar-08sh`).
- `docs/figures/scenes/<name>.html`: **132 of 132** interactive `three.js` 3-D WebGL scenario and 3-D volumetric beam pages (`tools/scenario_view.py --3d --three cdn`, loading `three.js` from the pinned CDN; `third_party/three/` holds the vendored offline copy), plus one committed sound folder `flank_trial_100m.audio/` (0.24 MB; the full 6,117-WAV audio build of 348 MB and raw scene traces stay uncommitted). The prototype pages of `docs/tasks/viz_prototype/` (0.5 MB) predate the package.

**Hydrophone layouts, formed sector beam banks, 3-D beam explorers and architecture diagrams (D-290, D-297):**
- [`docs/HYDROPHONE_LAYOUTS.md`](../HYDROPHONE_LAYOUTS.md) (`tools/hydrophone_layout_diagrams.py`): `docs/layouts/overview_all_sonars.png`, `docs/layouts/flank_arrays.png`, `docs/layouts/beams_3d_gallery.png` (3-D spherical polar beam surfaces across Flank `1x32`, `3x32` broadside & steered, `4x8`, FLS, SAS and sub-bottom), `docs/layouts/beams_3d_steered_and_vernier.png` (3-D comparison of uniform vs unequal `[-0.75, -0.20, +0.75] m` 3-row Vernier suppression and CW vs 4–6 kHz broadband HFM grating lobes), `docs/layouts/formed_beams_3d.png` (`D-297`, `sonar-08sh`: contrasting one physical `0 deg` lobe against the `241` simultaneous sector beams across `[-60, +60] deg` on `1x32` vs `3x32`, FLS `120k` `301` beams, and SAS synthetic sub-beams), and the offline interactive WebGL explorer [`docs/layouts/beams_3d_viewer.html`](../layouts/beams_3d_viewer.html) for all 28 base sonars with live frequency, azimuth/elevation steering, window and RX/TX/two-way controls.
- [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md) (`tools/architecture_diagrams.py`): `docs/architecture/how_it_works.png`, `docs/architecture/simulation_chain.png`, `docs/architecture/real_chains.png`, alongside `backends.png` (`Host` / `CUDA` / `Metal`), `dataflow.png` and `live_chain.png`.
- Sea-state-5 `4 s` `203 dB` HFM alternate build diagrams (`tools/build_diagrams.py`, `D-293`): `docs/design/build_face_3x32_ss5_hardware.png` and `docs/design/build_face_3x32_ss5_timing.png`.

Regenerate (CPU, NumPy or C++ engine, Bellhop and Bellhop3D for their tiers): one scenario
`PYTHONPATH=python python3 tools/scenario_view.py NAME --out DIR --3d`; all 132 2-D and interactive WebGL pages
`tools/scenario_view.py --all --3d --three cdn --out docs/figures/scenes` (`--audio-method time_stretch` for an FLS or SAS record you want to hear); all 132 static 3-D volumetric beam + scene figures `tools/scenario_beams_3d.py`;
`node tools/page3d_check.js DIR` checks pages in headless Chromium.

## 2. Headline results

Each table names its source. Where the source is a `DECISIONS.md` entry, the measurement
is recorded only there (not in `RESULTS.md`, and with no committed JSON); that is said.

### 2.1 Detection at the 12 km design point

**What is wrong first: long-range depth uncertainty and shallow-water boundary overlap (D-266, shallow-water dishonesty
fixed in D-268 `c0ae437c` and deep-water timing/carrier-fringe/secondary-arrival defects fixed in D-280 `3c32d61`, L4 job `6b0d455854072e8b717244ad`; `docs/tasks/DEPTH_RANGE.md`,
`docs/tasks/depth_range_sweep.json`; simulation through both engines, equal on all 90 cases).** Before D-268, the
deployed stacked-row depth was dishonest in 100 m of water at 1 to 2 km (`sonar-4e2h`; 22 of 28 depths, e.g. a 4 m ship
at 1.7 km read `95.7 +- 27.4 m`, called submerged 4/4). On the D-280 L4 `hfm2` sweep (`depth_range_sweep.json`), **all 60 deep-water cases have `0` dishonest timing pings and `0` wrong timing calls** (`30..300 m` called `"submerged"` `6/6` from `1.7` to `12 km` at `own_depth = 225 m`, `sonar-ehf2` closed), and in
100 m water (`own_depth` 30 m) physical in-water targets (`z in {4, 30, 60} m`) are `6/6` honest at `1.7`, `2.0`, `8.0`
and `12.0 km` (`4 m` ship at `1.7 km`: `0.9 +- 39.3 m`, `0` wrong calls; `60 m` at `1.7 / 2.0 km`: `65.0 +- 9.3 / 44.4 +-
18.6 m`, `"submerged"`), with `1` dishonest elevation case at `5 km` (`z = 4 m`: `77.5 +- 29.1 m`, `undecided` as
deployed) and shallow-water bottom-bounce timing aliasing at `3 km, z = 30 m` (`0.6 +- 0.9 m`). As deployed (`gradient_prior`), depth still cannot tell a submerged target from a ship
at 12 km: the gradient prior gives a sigma of 2400 m there (`buildspec.py` `sound_speed.rung: "pre_mission"` defaults `anchor_local: true` in D-281 building on D-276, cutting 12 km median `|dz|` `148.8 -> 16.4 m` and `sigma` `±2479 -> ±70 m`, separating `submerged >= 60 m` in `9/24` cases at 12 km vs `0/24` deployed, while shipped `flank_face_3x32.yaml` stays on `rung: local` awaiting `sonar-971n`).

**Then: the 12 km baseline since D-262 (analytic `WaveformType::Hfm = 4` in schema `1.1.0` and `range_doppler: full` default since D-283), a 2 s hyperbolic sweep at 197 dB with the plain filter,
holds the resolved hull at the deep site only thinly by default, and costs range.** Nothing is seen inside 1.5 km (0.75 km
with the 1 s pulse; the opt-in short-range mode of D-265/D-269/D-271/D-281 sees inside it and classifies both regimes); depth
against range measured since (D-266, D-268, D-280, above); **all 6 standard Flank builds (`42/42` trials including `stream`) pass `--self-test` directly against true range** (`predicted_range_bias_m: None`, `flank_face_1x32..3x32` `free` range errors `-0.016 / -0.017 / +0.006 m`, L4 job `6b0e04e354072e8b7173bdea`, D-280 and D-283; both face self-checks that failed at D-267 are fixed); single-ping detections carry no range rate while `range_doppler: full` removes ownship and fitted-track closing bias (`f_stop T / B = 6 m` per m/s) at `6 s` tracker velocity-scatter amplification. Measured from its own configuration (D-262, merged into `docs/tasks/doppler_deep12_eval.json` as `ss3_baseline`, `ss4_baseline`, `ss5_baseline` in D-275 `10d0c5b`, `sonar-n8ho` closed; L4, one seed, 6 pings;
illustrative site, assumed class values): at sea state 3 with the `apl_1994` bubble law every target 6 of 6, closing
hull +1.28 dB, crossing +5.13, point +6.12, ship +6.26, the oblique hull +0.73 dB: thin by default (**with D-288's opt-in `cfar.hull_span_m: 100.0`, `a10g-large` job `6b0ea55a6c5d61fff19305f5`, `sonar-2bjq`, 5-highlight 100 m hulls gain `+3.43 / +3.41 dB` at 4.8 km, and on `flank_12km_deep` `oblique` rises `+6.85 -> +9.48 dB`, split detections collapse `[9..9] -> [5..5]`, and `closing` fixes from `multipath -> mover` at `-0.09 dB` point-target budget-split cost**); sea state 4 the two hulls 0 of 6; sea state 5 nothing held (it needs a larger
transmitter not yet identified; the alternate build a placeholder). The
1 s linear sweep it replaced held neither the closing nor the oblique hull nor the ship (0 of 6, D-260). Every
margin below is for a steady point echo; the resolved hull came 3.8 to 6.0 dB under the point in the same case
(D-260). On the reverberation-limited shelf the baseline gives 9.84 / 10.0 / 12.61 dB (closing / oblique /
crossing), all tracked as movers (D-262; 7.98 / 9.22 / 11.41 with the 1 s sweep, D-243,
`docs/tasks/doppler_large_submerged_eval.json`). Then: with the 2 s baseline one row of 32 hydrophones has +1.9 dB
at 12 km (detection probability 0.94 on one ping; -1.1 dB and 0.22 with the 1 s sweep). The target strength (+25 dB) is a placeholder, the source
level (197 dB) is of a projector not yet chosen, and the boards are used an octave below
their specified band (`STATUS.md`, owner questions 2 to 4). The ship's depth at 12 km in
the 12 km study: with three rows it reads 8 to 35 m for a true 4 m (D-160), and the depth
sigma there is 2960 to 3010 m (`RESULTS.md`, "The 12 km study, rerun"); D-266's sweep gives the deployed sigma at
12 km as 2401 m (`DEPTH_RANGE.md` DR.2).

**The table below is noise-only** (`SonarEquation` without `reverberation_db`: a free-field budget
has no site and nothing to scatter): it is optimistic wherever reverberation dominates. At the builds' site
the depth plan (`docs/design/flank_depth_planner.json`) and the coverage picture of the deployment files
include it (issue `sonar-w2w3`; the site's scattering by `gpusonar.environment.boundary_scattering`): the
+5 dB class over the 100 m shelf reaches 1.2 to 1.4 km in the coverage picture (6.4 to 8.1 km before) and 4.9 km in
the depth plan under D-272's `exp(+i omega t)` phase (2.6 km under `legacy_d36`, 8.8 km with the 3.38 dB measured row
gain, 10.4 km noise-only). With the projector at the bottom centre of the face (D-321; files run again 2026-12-03) the
trade study's figure is 1.78 km at own depth 33 m (5.68 km with the 3.44 dB measured row gain) and the shipped depth
plan's 1.80 km at 33 m (9.07 km before): all farthest ranges held, gaps allowed. Since sonar-9c0x reach means continuous
coverage: 1.80 km at 33 m, which the plan recommends by reach (`EXAMPLES.md` section 13). Example:
`flank_patrol`'s −3 dB small vehicle at 2.2 km, peak over background on its beam: 34.3 dB noise-only,
10.25 dB with the 4-image budget term, 12.06 dB stationary (`8.6 dB` moving) in the simulated data under D-272
(D-198's 3.8 to 5.1 dB are the gallery's 4 m cells; section 1.7).

**Per class and site, with the reverberation term: the trade study** (D-233;
`docs/design/flank_trade_study.md`, generated by `tools/flank_trade_study.py --report` from
`flank_trade_study.json`, every section run again at D-349's detector (`noise_model: map`, 2e-4 a ping) in cpu-xl job `6b13f315dccc34da94529b28` on tree `e1a452f` (before: D-272, `1c9399c0`, L4 job `6b0c63cf6c5d61fff18f9556`);
every site value illustrative, every target
strength assumed, the class at the low end of its strength; **the planner's figures for an unresolved,
non-moving target, and the grid's of the 1 s linear sweep: measured at the deep site the 1 s sweep did not hold the resolved hull and the 2 s baseline holds it thinly, above**). Worst first: the +5 dB class (`xl_auv`) is
not met at 12 km by the shipped 3 x 32 at any of the 6 sites (−5.5 dB on the shelf since D-349, −5.2 dB before it,
to −27.5 dB at sea state 5, −116.5 dB in the summer mud shadow), and at three sites no variant in the grid
(up to 3 x 96, 200 dB) reaches it. In the 1 s grid `ship` and `large_submerged` fail at sea state 5 (−6.5, −7.4 dB since D-349) and
over summer mud (−96.5, −2.6 dB) and are met at the other four (in the 2 s `--transmit` column since D-349,
`large_submerged` holds 5 of 6, missing only sea state 5 at −4.4 dB, while `ship` holds 4 of 6, −3.5 dB at sea state 5 and −93.5 dB in summer mud).
D-349 turned six cells from held to not held: `ship` at sea state 5 with 1 s at 200 dB and 2 s at 197 dB in `--transmit`, and four
`xl_auv` shelf cells of the 96-hydrophone rows in the grid (`docs/RESULTS.md`, "Measured in D-349").
One row of 32 holds 12 km wherever three rows do. One sea state of wind or 3 dB of bottom
scattering changes which geometries hold 12 km. Against the chain (`crosscheck`, D-349): the
ship at 12 km 1.3 dB below the prediction, `xl_auv` near its reach 6.2 dB above it. Since D-235 the owner has said 12 km is for `large_submerged` first and `ship`
second; since D-238 `DESIGN.md`'s FLK-3 reads "partly met" (free field yes with three rows, +2.5 dB, +5.5 dB with the 2 s baseline since D-349; not at
`deep_no_bottom_return_sea_state_5` or `summer_60m_mud_profile` for `ship`) and "The 12 km design point" has the
per-site table (since D-260 also the measured verdicts per design). The detection probability, the
false-alarm rate and the waters are still the owner's (`STATUS.md` questions 51, 52, 55 and 56); the worst sea
state is answered (D-255: the baseline sea state 3, an alternate sea state 5). Since D-244 the baseline is the plain sweep
on the three-row face with every Doppler option off. Through the chain at 12 km (D-243; two opt-in
scenes, one seed, assumed class values): the sweep alone holds three `large_submerged` geometries on 6 of
6 pings at 7.98 to 11.41 dB, 2.5 to 5.9 dB under the planner's point target; **with the tone path on, 22
false detections on 4 target-free pings at the default budget** (the tone path stays off by default).

Link budget, free field, spherical spreading, steady point echo in noise. Source:
`docs/design/derived.json`, `requirements` entry `FLK-3` (written by
`tools/design_report.py`; also `RESULTS.md`, "The 12 km margins with the detector's
threshold"). One row has 17.6 dB at 12 km at 5 kHz and 197 dB with the 2 s baseline (14.6 dB with the 1 s sweep,
whose margins are in brackets). Against the deployed detector at 2e-4 false alarms a ping since D-349 (`buildspec.performance`;
before it, at 1e-3: needs 15.8 / 13.3 / 11.8 dB, margins +1.8 / +4.4 / +5.8 dB, one row's P_d 0.93).

| Rows | Needs, dB in one row | Margin at 12 km | Detection probability, one ping |
| --- | --- | --- | --- |
| 1 | 16.1 | +1.5 dB (-1.5) | 0.89 (0.14) |
| 2 | 13.6 | +4.1 dB (+1.0) | 1.00 (0.80) |
| 3 | 12.1 | +5.5 dB (+2.5) | 1.00 (0.98) |

One row would need 198 dB at 4.2 kHz for 15.8 dB (`docs/design/flank_range_study.json`;
`RESULTS.md`, "Flank array: frequency and source level for 12 km"). The present 8
hydrophones at 27.5 kHz would need 322 dB (not possible); 190 dB reaches 2.7 km.

Through the chain on simulated pings. Source: `docs/design/flank_12km.json`
(`tools/flank_12km_study.py`; keys `cases.<case>.<rows>.pings_detected`, `median_snr_db`,
`track_confirmed_at_ping`, `per_ping[].detections`). Regenerated whole for D-349 on an NVIDIA L4 (job `6b13f316dccc34da94529b2d`, tree
`e1a452f`; its `regenerated` block), the deployment files' chain at `noise_model: map`, 2e-4 a ping. The file before was
D-273's, so the change mixes everything since then (D-293's hull scale, D-321's projector, D-349): **worse first**, in the
gravel water the detections off the ship rose from 25 to 45 (two rows) and 69 to 120 (three rows) in 6 pings, with 10 and 20
`uncertain` tracks (3 and 10 before); in the winter sand they fell from 15 / 21 / 28 to 0 / 0 / 15. The ship is detected where
it was (6 of 6 in four waters, 0 of 6 in deep silt and summer mud, every row count), tracked from ping 3, with the median SNR
up 0.7 to 6.3 dB except the winter sand's two and three rows (-0.8, -1.0 dB). The class cases: the same detections, tracks and
classes; median SNR -0.9 to +5.2 dB. Three rows' depth readings in the class cases moved away from the truth (still within two of their wide sigmas): the ship at 12 km 238 ± 2514 -> 710 ± 2175 m (true 4 m), the submerged mover at 12 km 227 ± 2514 -> 784 ± 3438 m and at 6 km 53 ± 633 -> 326 ± 1790 m (true 150 m), the cylinder 38 ± 632 -> 288 ± 872 m; two rows' unchanged (`docs/DESIGN.md`, the class table).

| Case (key under `cases`) | Pings detected of 6, 1 / 2 / 3 rows | Median SNR, dB | Track confirmed at ping | Other detections in 6 pings (before D-349: at D-273) |
| --- | --- | --- | --- | --- |
| flank_12km: 100 m isovelocity over sand, image-source paths | 6 / 6 / 6 | 20.8 / 20.2 / 19.8 | 3 / 3 / 3 | 0 / 0 / 0 (0 / 0 / 0) |
| the same without reverberation (noise only) | 6 / 6 / 6 | 21.0 / 19.8 / 20.1 | 3 / 3 / 3 | 0 / 0 / 0 (1 / 1 / 0) |
| flank_12km: 100 m isovelocity over sand, Bellhop | 6 / 6 / 6 | 27.5 / 26.5 / 25.7 | 3 / 3 / 3 | 1 / 3 / 5 (5 / 6 / 6) |
| flank_env_deep_silt_1000m at 12 km, Bellhop | 0 / 0 / 0 | – / – / – | none / none / none | 9 / 11 / 11 (9 / 11 / 12) |
| flank_env_gravel_30m at 12 km, Bellhop | 6 / 6 / 6 | 38.2 / 38.2 / 38.3 | 3 / 3 / 3 | 0 / 45 / 120 (4 / 25 / 69) |
| flank_env_summer_mud_60m at 12 km, Bellhop | 0 / 0 / 0 | – / – / – | none / none / none | 0 / 0 / 0 (0 / 0 / 0) |
| flank_env_winter_sand_200m at 12 km, Bellhop | 6 / 6 / 6 | 34.9 / 34.6 / 35.1 | 3 / 3 / 3 | 0 / 0 / 15 (15 / 21 / 28) |

### 2.2 Position and speed errors per scene over ten seeds

**What is wrong first:** these are from the gallery pipeline re-scored on saved captures
(`tools/classify_rules_eval.py`), **not from the live chain**; D-181 says in so many words
that the live chain's range-Doppler option is held by its tests only and was not measured
on these scenes. The ten-seed numbers of D-172 to D-181 are recorded in the `DECISIONS.md`
entries only; the latest committed evaluation file,
`docs/benchmarks/classify_rules_eval_e0d9665.json`, is from D-159.

Median distance from the track to the hull, metres, ten seeds (L4 jobs named in the
entries):

| Scene | Before D-172 | D-172: echoes placed from the array at reception | D-178: leading edge | D-181: plus `range_doppler: full` (**default since D-279 / D-283**) |
| --- | --- | --- | --- | --- |
| `flank_12km` | 8.2 | 2.3 | 3.4 (seed 60: 3.0 -> 65.4; seeds 56, 57: 34.8 -> 5.4, 18.6 -> 7.0) | 2.7 |
| `flank_far_mover` | | 36.9 | 0.4 | 0.9 (worse) |
| `flank_env_gravel_30m` | | 34.3 beyond | 10.1 short; mover -> uncertain on seed 52 | 7.5 |
| `flank_env_winter_sand_200m` | | 0.8 | 2.5 (worse) | 2.1 |
| `flank_patrol`, submarine | | 30.0 | 1.1 | 0.3 |
| `flank_patrol`, wreck | | 6.9 | 5.2 | not given |
| `fls_170k_traffic`, `boat_closing` (from its centre; 0.00 m from its hull throughout) | | | 4.6 | 5.9 (worse) |

Cross-range and speed at 12 km (source: D-159, D-172, D-176):

| Quantity, `flank_12km`, ten seeds | Value |
| --- | --- |
| Mean cross-range from the ship's centre, before -> after D-172 | -55.9 -> -31.8 m; worst -118.8 -> -94.7 m |
| The same with the opt-in sub-grid bearing (D-176) | worst -94.7 -> -50.2 m; speed error 0.77 -> 0.41 m/s; but median distance to the hull 2.3 -> 3.3 m, so it stays off |
| Mean speed error, gallery defaults (D-159) | 0.773 m/s; all movers of the 12 scenes 0.209 m/s |
| Per-hit RMS bearing error at 9-11.5 dB SNR, grid -> parabola (D-176) | 0.447 -> 0.297 degrees |

The live chain itself, centroid -> leading edge (source: D-160, "Owner's evidence"; chain
`flank_vehicle`, both engines):

| Scene | Range error of the object, centroid -> leading edge |
| --- | --- |
| `flank_12km`, ship | +49.5 -> +0.9 m |
| `flank_12km`, three stacked rows, seeds 51-60 | track +37.3 -> +2.7 m; last detection +43.5 -> +0.6 m |
| `flank_patrol`, submarine | +36.8 -> -4.2 m |
| `flank_patrol`, wreck | +33.4 -> +0.6 m |
| FLS boats | 1.5 to 1.8 m nearer, to their near face; FLS false movers 461 -> 411 |
| A strong point echo no elevation places (one row) | reads 1.0 to 3.6 m short (worse; the centroid was within 0.05 m) |

Classification over ten seeds (source: `RESULTS.md`, "Classification: the opt-in detection
rules over ten seeds"; `docs/benchmarks/classify_rules_eval_190f8ce.json`, and
`classify_rules_eval_afe0806.json` for the later count): with the rules off, 16.0 ± 4.5
false movers per seed index summed over 12 scenes at D-152; 194 targets in their class and
94 false movers in all at D-159. `fls_120k_rough_surface` supplies most of them.

### 2.3 Detector false alarms at the default budget (D-168)

**What is wrong first:** the one-row intervals lie just under the budget; the two-row cell
mean runs 1.26 times its share (issue `sonar-031`); the three-row static count stopped at
40 000 pings (job timeout, `sonar-4xn`); the chain's 9 dB `min_snr_db` floor drops 33 %
and 54 % of two- and three-row noise detections, so the shipped report runs well under
budget for stacked rows (`sonar-xl7`).

Source: `RESULTS.md`, "False alarms at the default budget, counted";
`tools/detector_search_factor.py --at-default` on an L4. Budget: one false detection per
thousand pings. Intervals are exact Poisson 95 %.

| Map, rows | Noise-only pings | Detector: found, fraction of budget | Reported above 9 dB, fraction of budget |
| --- | --- | --- | --- |
| long-range, 1 | 100 000 | 79, 0.79 (0.63-0.98) | 0.79 |
| long-range, 2 | 100 000 | 90, 0.90 (0.72-1.11) | 0.60 (0.46-0.77) |
| long-range, 3 | 89 594 | 72, 0.80 (0.63-1.01) | 0.37 (0.25-0.52) |
| `flank_32`, 1 | 100 000 | 76, 0.76 (0.60-0.95) | 0.74 (0.58-0.93) |
| static, 2 | 41 553 | 42, 1.01 (0.73-1.37) | 0.75 (0.51-1.06) |
| static, 3 | 40 000 | 29, 0.73 (0.49-1.04) | not split |

Pooled: 0.82 of the budget (0.74-0.91). The constants are kept (owner's choice).

### 2.4 Motion estimation (D-164, D-171)

**What is wrong first:** heave is the weaker estimate (grazing angles span only 17 to 27
degrees). The bounds are ours. Not measured: image contrast loss, attitude errors,
anything on real data. Delays read 0.2 to 0.9 % below the model in every window (issue
`sonar-oii`).

Source: `RESULTS.md`, "Motion estimation" (`tests/python/test_motion.py`, CPU; `sas_auv`
at 200 kHz, wavelength 7.5 mm, 40 pings, 10 mm RMS sway and 4 mm heave unknown to
navigation):

| Quantity | Result | Bound (ours) |
| --- | --- | --- |
| Sway error, RMS | 0.099 mm = wavelength/76 (0.109 before D-164) | wavelength/20 |
| Heave error, RMS | 0.324 mm = wavelength/23 | wavelength/4 |
| Worst sway over seeds 1 to 10 | 0.24 mm (0.87 before D-164, outside the bound) | 0.375 mm |
| Point-response peak after motion estimation against true motion | +0.03 dB (navigation only: -10.01 dB); measured before D-164 | within 1 dB |

Gallery scenes (source: `gallery.json`, section 1.4; D-171 for before -> after):
`minefield_sas` sway 0.140 -> 0.022 wavelengths and heave 0.101 -> 0.044; `wreck_sas`
sway 0.045 -> 0.053 (worse), heave 0.083 -> 0.044.

### 2.5 Sensor Bridge loopback and pace (D-153, D-162, D-163, D-173, D-186 to D-192, D-200, D-285)

**What is wrong first:** this is the board emulator with the opt-in UDP-socket patch, in
a container, never hardware, never the RoCE receiver. The margin is thin: the receiver's
socket buffer (212,992 bytes, which the container cannot raise) is about 20 ms of stream,
and a halved buffer still loses frames in some configurations. An idle stop after the
board has gone ends in a Sensor Bridge shutdown error (`shutdown_error`, `os._exit`). The
pace table is from an `a10g-small`, not the L4 reference (issue `sonar-e2u`).
**At a Flank build's rate (32, 64, 96 channels at 102.4 kHz) the loopback loses frames in
nearly every run** in the containers, whatever buffer, frame size or thread count was tried (D-186;
measured on `a10g-large`, no L4 available). **Located since (D-187, D-188): the loss is at the start
of the run**, the first 12 to 20 ms of stream on an L4 while Sensor Bridge's receiver allocates its
queue; the test passes when every frame missing or damaged lies in the first 0.25 s of stream, and a
board must start streaming at least 0.25 s before the first transmit that matters (nothing enforces
it). **Per-board frames at a Flank build's rate (`D-285`, L4 job `6b0e96446c5d61fff192f809`, `sonar-pnyv` closed):** 4-board (`1x32`, `1024 frames/s`, `queue_frames = 4096`) passes `4/4` pings (`0` dropped, `0.089 ms` median delay, `0.625 ms` worst after start), whereas 8-board (`2048 frames/s`) and 12-board (`3072 frames/s`) streams fail at construction in Sensor Bridge `LinuxReceiverOp` (`pages <= 4096` cap vs `HsbLiveApp` default `8192` / `12288`, `sonar-sjvq`). Not measured: a host with Sensor Bridge's own socket setup (D-189) and the RoCE receiver.
`RESULTS.md`'s "Sensor Bridge loopback" section keeps its 2026-11-17 record (the loopback test not
yet passed, pace 0.5) beside a "Since then" paragraph; "Sensor Bridge at Flank rates" and "Measured in D-275 to D-289" hold D-186 to
D-192 and D-285.

| Measurement | Result | Source |
| --- | --- | --- |
| Reports through Sensor Bridge against the direct chain, same engine, same pings | largest difference 0.0, for `serve --scenario` and for `engine: cpp` | D-173 |
| Loopback at real time (pace 1.0), L4, after the fixes | 9 of 9 runs passed; worst receive delay 0.82 to 2.08 ms (test bound 5 ms) | D-163 |
| Chain OpenMP threads at half the CPUs, L4: frame loss with a halved buffer | 9 of 15 runs -> 0 of 10; worst delay 10-13 -> 1-2 ms; about +10 % chain time | D-162 |
| `receive` when the stream ends early | always stops: quarter buffer 12 of 12 runs ended in 16 s; idle stops 4 of 4 at 53 s with statistics | D-163 |
| Pace 1.0 and 0.5, default and halved buffer, `a10g-small`, thread cap from the CPU quota | 0 of 80 runs lost frames, worst delay at most 2.4 ms; without the cap 2 to 20 of 20 per configuration lost frames, worst 169 ms; cost +40-57 % chain time with one thread there | D-173 |
| Chain time per ping in the loopback, L4, host backend | about 450 ms for the first ping, 85 to 95 ms after | `RESULTS.md`, "Sensor Bridge loopback" (older run) |
| Flank rates, real time, C++ engine, default buffer, `a10g-large`: runs with frames lost or damaged at 32 / 64 / 96 channels | 12 of 20 / 20 of 20 / 20 of 20; at most 8 / 57 / 66 frames a run; a ping dropped in 2 / 1 / 3 runs; every lost datagram refused by the full socket buffer | D-186, `RESULTS.md` "Sensor Bridge at Flank rates" (jobs `6b063a21d0582cfbbefd60a3`, `6b0641ce1460ffe1d5e98956`) |
| Flank rates: doubled buffer (425,984 B), 200-sample frames, chain OpenMP on 2 threads | none lossless at 64 or 96 channels (10 of 10 runs lost frames in each); at 32 channels 5 to 10 of 10 | same |
| Flank rates: chain time per ping after the first, C++ / Python, CUDA backend, `a10g-large` | 0.13 / 0.17 s (32 ch), 1.40 / 1.69 s (64), 2.17 / 2.64 s (96), against the trials' 3 s interval; the Python engine at 96 channels falls behind the stream (receiver queue overflow) | same (before D-190) |
| Flank rates, the same through Sensor Bridge on an L4 since D-192 (board resampling by board, weights from three trig calls; outputs to the bit) | C++ 0.06 to 0.07 s (64 ch), 0.08 to 0.11 s (96); Python 0.18 to 0.22 s, 0.28 to 0.32 s | D-190 to D-192 |
| Flank rates, where the frames are lost (L4, C++, default buffer, 4 s queue) | frames 1 to 5 only, every ping reported, worst delay after the start 1.2 to 3.4 ms; with D-188's rule 40 of 40 runs passed | D-187, D-188 (jobs `6b0666a6d0582cfbbefda036`, `6b0693c6d0582cfbbefdf55e`) |
| Flank rates: reports of the pings that came through against the direct chain on the same pings | equal (largest difference 0.0) | the test, job `6b064e8e1460ffe1d5e9a072` |
| Flank rates, per-board streams (`--per-board`, 8 ch/board, 102.4 kHz, L4) | 4-board (`1x32`, `1024 frames/s`): `4/4` pings reported, `0.089 ms` median delay (`0.625 ms` worst after start); 8- and 12-board: refused by `LinuxReceiverOp` `pages <= 4096` cap (`sonar-sjvq`) | D-285 (job `6b0e96446c5d61fff192f809`) |

### 2.6 Throughput per GPU

**What is wrong or stale first:**

- **None of these is a DGX Spark or a Jetson.** Nothing has run on either.
- The **`minefield_sas` echo-synthesis row** (14.30 s host, 0.337 s CUDA, 42.4 times) is
  of the old scene with 14,870 scatterers; the scene now has 20,558 (D-171, D-174; issue
  `sonar-egj`).
- In the same table the **live-chain row (0.0095 s a ping)** is the first run's, with the
  earlier detector; the current figure is the first table below.
- The power-law fit against GFLOPS is poor (R² 0.34 to 0.44) and the GFLOPS values are
  recalled, not verified: do not use it to predict a new GPU.
- CPU times in `SCENARIOS.md`'s scene table are from a much older tree.
- Motion estimation has no GPU code; CUDA delay estimation is slower than the host
  (issue `sonar-b6r`).

The live chain on the device, C++ engine, per ping, as deployed but with ideal clocks: the
benchmark leaves the board synchronisation stage out. Source: `RESULTS.md`,
"Performance"; `docs/benchmarks/live_chain_ablation_l4_b2a918e.json`
(L4, D-150). With board synchronisation, on the Flank trials' pings (L4, after the first, median;
D-192, D-195): C++ 0.048 / 0.054 / 0.065 s and Python 0.084 / 0.18 / 0.25 s at 32 / 64 / 96
channels. **With the Doppler options, on the scenes' pings (L4, C++ chain, bank off -> `max` -> `cfar`, s a
ping, `tools/live_chain_timing.py`, D-287 job `6b0e96446c5d61fff192f809`, `sonar-j1f9` closed):** `flank_patrol` **`0.113 -> 0.213 -> 0.250`**, `flank_far_mover` **`0.059 -> 0.152 -> 0.188`**, `flank_face_2x32` **`0.056 -> 0.053 -> 0.057`** (stacked-row batching), host `2 s` LFM filter cache **`354.0 -> 0.10 ms`** — improved from `0.115 -> 0.393 -> 0.418`, `0.062 -> 0.349 -> 0.374`, `0.019 -> 0.097 -> 0.108` after D-242 (job `6b090cd56c5d61fff1888217`), and `3.558 / 3.935`, `2.410 / 2.766`, `0.372 / 0.532` before it (job `6b08c9d954072e8b71685cd6`,
D-241); `RESULTS.md`, "Performance". Analytic `WaveformType::Hfm = 4` (`D-283`) also removes the `5x–17x` CPU synthesis slowdown of `{type: sampled, source: hfm}`.

| Rows | ms a ping | With `cell_statistic: mean` |
| --- | --- | --- |
| 1 | 12.73 | 9.92 |
| 2 | 25.92 | 22.88 |
| 3 | 37.52 | 33.94 |

A full-rate ping (0.5 to 13 km at 102.4 kHz, no decimation) takes 0.48 / 1.03 / 1.49 s for
one, two and three rows on an L4 against a 17.9 s ping interval, timed on a loaded machine
(`docs/design/flank_stage2.json`, `decimation.timing.cuda`).

Backprojection, one-shot calls, current kernel. Source: `RESULTS.md`, "Performance";
`docs/benchmarks/bench_{t4,l4,a10g,a100}.json` (`tools/benchmark.py`, scale 2):

| GPU | SAS 2560 x 1200 at 5 cm, no culling | Culled | SAS real-time factor (culled) | FLS fan, 6.4 Mpixel | Flank map, 7.7 Mpixel | Flank real-time factor |
| --- | --- | --- | --- | --- | --- | --- |
| Tesla T4 | 1.48 s | 1.26 s | 64x | 0.20 s | 0.27 s | 54x |
| L4 | 0.81 s | 0.68 s | 118x | 0.09 s | 0.16 s | 90x |
| A10G | 0.80 s | 0.69 s | 116x | 0.10 s | 0.17 s | 82x |
| A100 (80 GB) | 0.86 s | 0.68 s | 118x | 0.13 s | 0.15 s | 96x |

With samples kept on the device (sessions, culled; `docs/benchmarks/session_*.json`): SAS
at 5 cm 0.80 s (T4), 0.36 s (L4), 0.33 s (A10G), 0.19 s (A100); two A10G 0.19 s (1.71
times one). Conditioning on the device: 6.2 ms a ping on a T4 and 3.4 ms on an A10G
against 217 and 165 ms on the host (`conditioning_{t4,a10g}.json`).

Every stage with a CUDA backend, L4, host against CUDA. Source: `RESULTS.md`, "Every stage
with a CUDA backend on an L4"; `docs/benchmarks/gpu_benchmark_all_l4_15f1121.md` and
`gpu_benchmark_all_l4_batched.md`:

| Stage, case | Host, s | CUDA, s | Speed-up | Current? |
| --- | --- | --- | --- | --- |
| Echo synthesis, `fls_120k_transit` | 5.62 | 0.559 | 10.0x | yes |
| Echo synthesis, `minefield_sas` | 14.30 | 0.337 | 42.4x | **stale: old scene** |
| Backprojection, SAS, 200 pings, 1.5 Mpixel (one call / session) | 11.91 / 11.75 | 0.346 / 0.184 | 34.5x / 64.0x | yes |
| Backprojection, FLS, 1.6 Mpixel | 1.19 | 0.0434 | 27.4x | yes |
| Baseband conversion, `sas_auv` raw | 0.954 | 0.0155 | 61.5x | yes |
| CFAR, 241 bearings x 8,000 cells | 0.0620 | 0.0083 | 7.5x | yes |
| Far-field beamformer, 1 / 2 / 3 rows, per ping | 0.192 / 0.402 / 0.586 | 0.0127 / 0.0281 / 0.0415 | 15.1x / 14.3x / 14.1x | yes |
| MVDR beamformer, 1 / 2 / 3 rows, per ping | 1.67 / 3.48 / 5.17 | 0.200 / 0.406 / 0.608 | 8.4x / 8.6x / 8.5x | yes |
| Whole scenario `flank_12km` (Bellhop) | 117 | 29.3 | 4.0x | not rerun since |
| Live chain, one row, backprojection map, per ping | 0.149 | 0.0095 | 15.6x | **stale: first run; now 12.7 ms** |

"Yes" means no later change to that stage is recorded in `DECISIONS.md`; none of these
rows was rerun at HEAD.

### 2.7 Simulator validation

**What is wrong first:** there is no comparison with our own measured data. Neither worked
example of TR 0702 is a numerical reproduction of its figures (the report does not print
the parameters; ours are marked `unconfirmed`). TR 9407 is distribution-limited and
unread. The measured-channel data sets state no sea state, so every sea parameter is
fitted or assumed. The surface model lies above Gallaudet's (2001) 68 kHz data at 3 m/s wind by 3.4
and 13.0 dB (D-193). The 1 to 2.5 dB between our Bellhop 2-D runs and Bellhop3D's N × 2-D mode is
explained (D-197, corrected by D-199): the oracle's elevation beam count on a level bed, and
Bellhop's arrivals over a piecewise-linear bed over relief. Over relief our shipped tiers are N × 2-D
(3 to 4 dB too loud on bearings over a seamount's flanks); the opt-in `eigenray3d` tier is within
1.2 dB of Bellhop3D's 3-D field there (`docs/tasks/PROPAGATION_3D.md` P4). The committed `sst_validation` matrix and figures were first made before the
reverberation Doppler fix (D-80); they were regenerated after it on 2026-11-19 (`26586a3`)
and 2026-11-20 (`1debe6d`), as `RESULTS.md` now records.

Against Bellhop and KRAKEN (run as separate programs). Source: `RESULTS.md`, "Propagation,
reverberation and noise" and "Rays against normal modes at 8 kHz"
(`tests/python/test_propagation.py`, `test_kraken_crosscheck.py`):

| Check | Result |
| --- | --- |
| Image-source provider against Bellhop, Pekeris waveguide, 1 kHz, coherent loss 0.1 to 3 km | 0.06 dB median, 0.4 dB worst |
| Same, incoherent loss at 1 and 8 kHz | 0.1 dB median, 0.7 dB worst |
| Same, delays of the first four arrivals | within 2 microseconds |
| Bellhop's own rays (`run_bellhop`, not our provider) minus KRAKEN modes, 8 kHz, 1 to 10 km | at most 0.21 dB as measured when RES was written; no test asserts 0.21: the test bounds it at 0.5 dB, and 0.1 dB from 2 km |
| Eigenray provider with 80 arrivals against modes | within 0.5 dB at every range (with 8 arrivals: 4.9 dB too much loss at 10 km, a fault this check found) |
| Bottom and surface reverberation level against the analytic prediction | within 2 dB in every range bin |
| Generated ambient noise against the requested spectrum, 0.5 to 30 kHz | within 1 dB |

Against TR 0702: 61 rows, section by section, in
[`figures/sst_validation.md`](../figures/sst_validation.md) (`tools/sst_validation.py`).

![sst_pursuit](../figures/sst_pursuit.png)

The Pursuit example of TR 0702 Sec. 3 with our parameters. Left: the reverberation's
spectrum against time with the closed-form Doppler curves (surface direct; one leg by the
bottom) and the circle where the target echo should fall. Right: level against time for
the total, the reverberation, the echoes and the noise. Every comparison is with a closed
form for our geometry, not with the report's figure.

Against measured channel soundings (data fetched at test time, never committed). Source:
`RESULTS.md`, "Time spreading against measured channels";
`docs/figures/channel_validation_{purple,sites,watermark,smartocean}.md`:

| Data | Quantity | Result |
| --- | --- | --- |
| UACR "Purple", 12.5 kHz | Cross-arrival Doppler width, measured over closed form | median 0.96, scatter x1.18, 45 arrivals |
| same | Doppler spectrum shape: Gaussian option inside the measured spread | 13 of 18 arrivals in width, 15 of 18 in shape (Lorentzian: 4 and 7) |
| same | Measured over model decay time, grazing above 12 degrees | facet rule 1.26, rule of thumb 0.76 |
| same | Scintillation at 200 m in the rough recording | **fails**: measured 0.8 to 0.9 against 2.2 to 5.7 |
| Watermark NOF1 / NCS1 / BCH1 | Doppler shape w90/w50 (a Gaussian has 2.44) | 2.50 / 2.48 / 2.94 |

![channel_validation_watermark](../figures/channel_validation_watermark.png)

Measured Watermark channels, nothing fitted. Left: Doppler width against the coherent
share of each arrival, with the model's curve per channel. Middle: scintillation index of
fully scattered arrivals (the line at 1 is complex Gaussian). Right: Doppler width of the
upper over the lower half of the band (dashed: the frequency ratio). Look at how far BCH1
(the harbour channel) sits from the other two.

## 3. What a live-chain report looks like

**No report could be produced at HEAD for this page.** The worktree has no built module,
and the main checkout's built module (dated 2026-11-22) is older than its Python sources:
`tools/sonar_live.py configs/deploy/flank_testauv_1row.yaml --scenario
flank_testauv_trial_1row` simulated its pings and then failed at the first one with
`KeyError: 'classify_max_fit_rms_bearing'`. The example below is therefore a committed
test fixture, not a fresh run.

**The example is not what the chain reports today.** It is an old line made with
`cfar.range_estimate: centroid`; the default is now the leading edge (`first`, D-160), so
`range_m` and the track positions differ in a current report. Use it to learn the fields,
not the values. **Current examples: [EXAMPLES.md](EXAMPLES.md)** (worked examples run on
the CPU at the present tree, with real report lines; written with this set, after this
page).

One real report line, the last of six pings from the C++ engine. Source:
`tests/python/data/centroid_d158.json`, key `flank.cpp[5]`, written by
`tests/python/data/make_centroid_d158.py` from the tree `42d4539`:
`flank_32`, ownship making 1.5 m/s, one target crossing at 3 m/s and one standing still,
host backend. **It was made with the range as the centroid**, which was the default then;
`tests/python/test_detector.py::test_range_estimate_centroid_given_is_the_output_from_before_d158`
holds today's code to this line byte for byte when `cfar.range_estimate: centroid` is
given. With today's default (`first`, D-160) `range_m` would be the leading edge
(`first_range_m` here) and the track positions would move with it. The fixture stores
each line with its keys sorted and without `processing_seconds` (it differs run to run);
a line from the programs has the same fields in the chain's own order.

```json
{"detections": [{"arrivals": [[328.25, 57.94938079], [328.625, 60.91392294], [329.5, 81.9349447], [330.25, 64.22129862], [330.625, 59.9791797]], "bearing_deg": -13.23500405, "extent_m": 3, "first_range_m": 328.4375, "range_m": 329.5247285, "snr_db": 81.9349447}, {"arrivals": [[249.25, 63.7531439], [249.625, 68.03845553], [250.125, 87.69856953], [250.625, 69.74648575], [251, 63.88503434], [251.375, 60.17828776], [251.625, 58.01773766]], "bearing_deg": -1.155278494, "extent_m": 3, "first_range_m": 249.4375, "range_m": 250.1423119, "snr_db": 87.69856953}], "ownship_xyz": [15, 0, 0], "ping": 5, "pings_without_nav": 0, "sequence": 5, "sync": null, "time_ns": 10000000000, "tracks": [{"id": 1, "kind": "static", "mean_snr_db": 82.74179079, "parent": null, "range_m": 329.518222, "seen": 1, "speed_m_s": 0.04951029824, "vx": 0.04422617907, "vy": 0.02225566707, "x": -60.72558087, "y": 320.6990724}, {"id": 2, "kind": "mover", "mean_snr_db": 87.56557704, "parent": null, "range_m": 250.1205352, "seen": 1, "speed_m_s": 2.955803617, "vx": -2.955264713, "vy": 0.05644019557, "x": 10.19775347, "y": 250.07443}]}
```

Reading it, with the tables of [`docs/DEPLOYMENT.md`](../DEPLOYMENT.md), section "The
report line":

| Field in the example | Value | See DEPLOYMENT.md |
| --- | --- | --- |
| `ping`, `sequence` | 5, 5 | base fields: pings processed before this one; the source's counter |
| `time_ns` | 10000000000 | base fields: the transmit instant |
| `ownship_xyz` | [15, 0, 0] | base fields: the array's reference point, world north-east-down, metres |
| `pings_without_nav` | 0 | base fields; `pings_without_velocity` and `pings_without_time` appear only once above 0 (D-158, D-175) |
| `sync` | null | base fields: one board, nothing to synchronise |
| `detections[].range_m`, `bearing_deg`, `snr_db` | 329.5 m, -13.2 degrees, 81.9 dB | detection table; `snr_db` is explained in "What `snr_db` is, and how it relates to the link budget" |
| `detections[].first_range_m`, `extent_m` | 328.4 m, 3 m | detection table: where the cluster starts and its extent (multiscale detector) |
| `detections[].arrivals` | five [range, SNR] pairs | detection table: arrivals along range |
| `tracks[].id`, `kind`, `parent` | 1 `static`, 2 `mover`; `parent` null | track table: `parent` is set for `multipath` |
| `tracks[].x`, `y`, `vx`, `vy`, `speed_m_s` | the mover: 10.2, 250.1 m; -2.96, 0.06 m/s; 2.96 m/s (true 3 m/s) | track table: the fitted line at `time_ns`, world north and east |
| `tracks[].range_m`, `mean_snr_db`, `seen` | 250.1 m, 87.6 dB, 1 | track table |

Not in this example, present only when switched on or when something happened:
`blanking`, `rows` and
the elevation and depth fields (stacked rows), `profile`, `sbl_fallback`, `part`,
`multipath_depth`, `coverage` (DEPLOYMENT.md, end of "The report line", and "The staged
build").

What the programs print besides the report file (read from the code at HEAD; not run):

- `tools/sonar_live.py` prints one line per ping to the terminal (`ping_line`):
  `ping <n>  detections <count>  tracks {"mover": 1, ...}  <ms> ms`, and once, on stderr,
  `chain settings {...}`: what the first ping resolved of the sizes the configuration
  leaves to the sonar. At the end it prints `sonar_live: {...}` on stderr only if a counter
  is non-zero (`dropped_blocks`, `overrun_pings`, `bad_blocks`, `reports_split`,
  `sbl_fallbacks`).
- `build/bin/sonar_live` ends with one summary line on stderr (`apps/sonar_live.cpp`):
  `sonar_live: N pings, N dropped, N samples lost, N bad blocks, N blocks late (N too
  late), N blocks repeated, N restarts, N pings discarded at stop, N pings without
  navigation, N pings without velocity, N blocks dropped at the full queue, N reports
  split, N report datagrams refused`. The counters are those of D-158 and D-161.
- `tools/sonar_live_hsb.py receive` prints its transport statistics, including `reports`,
  `stopped` ("pings" or "idle") and `chain_omp_threads`, and exits with status 3 after a
  `receive: stopped short (...)` line when fewer pings were reported than asked (D-163).

## 4. How to regenerate each output

`PYTHONPATH=python` and a built module are assumed (`docs/HANDOFF.md`, section 3). GPU
means a Hugging Face job through `tools/gpu_job.sh` (`docs/HANDOFF.md`, section 4).
Runtimes are given only where a document records one.

| Output | Committed? | Command | Where | Runtime |
| --- | --- | --- | --- | --- |
| Gallery: `docs/figures/<scene>.png`, `.gif`, `gallery.json`, `*_leg1_full.png` | yes (regenerated whole on an L4 with `FLANK_MULTIPATH = True` and `RANGE_DOPPLER = "full"` under D-272 `exp_plus_iwt`, job `6b0d19b56c5d61fff190b8fd`; D-279) | `tools/gallery.py --backend cuda`, as job mode `gallery` with `GPUSONAR_ORACLES=1 GPUSONAR_CERES=1`; then copy the uploaded folder into `docs/figures/` | GPU | 628 s for the 26 scenes on an L4 (`gallery.json`; 625 s in D-273, 639 s in D-262, 498 s in D-253), about 20 min for the job with its builds |
| The same on a CPU, full size | would overwrite the committed gallery: pass `--out` | `tools/gallery.py --backend host [--only a,b] --out <dir>` | CPU; Flank scenes need `GPUSONAR_BELLHOP` | seconds to 14 min a scene on four cores (older run, `SCENARIOS.md`) |
| Thinned gallery for a quick look | no (`build/gallery_quick/`) | `tools/gallery.py --quick` | CPU | not recorded; `tests/python/test_realistic_scenes.py` runs the same thinned scenes |
| Geometry + SSP/TL diagrams `docs/scenarios/<name>.png` | yes (**102 of 102** scenarios, D-290) | `tools/scenario_diagrams.py [--only a,b]` | CPU; Bellhop scenes need the oracle | not recorded |
| Environment overview, TL comparison and ambient-noise figures `docs/figures/environment/*.png` (illustrative sites; sonar-z5oc) | three of five (`environment_overview_shallow.png`, `environment_overview_deep.png`, `ambient_noise.png`; 167 kB, 80 dpi) | `GPUSONAR_BELLHOP=<path> tools/environment_overview.py --out docs/figures/environment` | CPU (+ Bellhop) | 7.8 s (2026-12-04, this machine) |
| Hydrophone layouts & 3-D beam explorer `docs/layouts/*.png`, `beams_3d_viewer.html` | yes (D-290) | `tools/hydrophone_layout_diagrams.py` | CPU | seconds |
| Architecture diagrams `docs/architecture/*.png` | yes (`how_it_works`, `simulation_chain`, `real_chains`, `backends`, `dataflow`, `live_chain`; D-290) | `tools/architecture_diagrams.py` | CPU | seconds |
| Build diagrams `docs/design/build_*.png` | yes (including `build_face_3x32_ss5_{hardware,timing}.png`; D-290) | `tools/build_diagrams.py` | CPU | seconds |
| `docs/DESIGN.md`, `docs/design/derived.json`, design figures | yes (regenerated in `6e1c97d`, D-284, carrying `reach_limited_by`) | `tools/design_report.py` (`--check` fails if a requirement is not met) | CPU | not recorded |
| `docs/design/flank_12km.json` | yes (regenerated for D-349 on an L4, job `6b13f316dccc34da94529b2d`, tree `e1a452f`, the deployment files' detector at 2e-4 a ping; before: D-272 / D-273, job `6b0c0bef6c5d61fff18f23ba`) | `tools/flank_12km_study.py` with `GPUSONAR_BELLHOP` set (`--quick` for a short run) | CPU / GPU | long: the Bellhop cases take 220 to 770 s each on CPU (`simulate_seconds` in the file) |
| `docs/design/flank_range_study.json`, `.png` | yes | `tools/flank_range_study.py` | CPU | not recorded |
| `docs/design/flank_trade_study.json`, `.md` (D-233) | yes (every section and the `.md` run again for D-349 in cpu-xl job `6b13f315dccc34da94529b28` on tree `e1a452f`; before: D-272 / D-273, `1c9399c0`, job `6b0c63cf6c5d61fff18f9556`) | `tools/flank_trade_study.py --grid`, then `--sensitivity`, `--coverage`, `--transmit` (each merged into the JSON), then `--report` for the `.md` (`--measure-rows` and `--crosscheck` are pre-D-256 1 s LFM); the profile sites need `GPUSONAR_BELLHOP`; `OMP_NUM_THREADS=1` advised | CPU / GPU | ~34 min parallelised across 8 workers on L4 (`6b0c63cf6c5d61fff18f9556`) |
| `docs/tasks/depth_range_sweep.json` (D-266, D-280) | yes (90-case 2 s HFM sweep refreshed in `3c32d61`, L4 job `6b0d455854072e8b717244ad`, D-280) | job mode `depthrange` (`tools/depth_range_sweep.py --backend cuda`) | GPU | ~25 min on L4 |
| `docs/tasks/doppler_bank_eval.json`, `doppler_bank_threshold.json` (D-232) | yes (`doppler_bank_eval.json` refreshed under D-272 in job `6b0c0bef6c5d61fff18f23ba`, D-273) | `tools/doppler_bank_eval.py SCENE --background 4` per scene, the scenes gathered under `scenes` (the file's `tool` line; Bellhop for the eigenray scenes); `tools/doppler_bank_threshold.py [--reverb SCENE] --json FILE` | CPU / GPU | not recorded; the bank costs 22 to 51 times the chain a ping on the scenes on CPU (`1.9–3.2x` on L4 since D-287) |
| `docs/tasks/doppler_d3_eval.json` (D-237) | yes (refreshed under D-272 in job `6b0c0bef6c5d61fff18f23ba`, D-273) | the commands in its `commands` block: `tools/doppler_bank_threshold.py --chain cfar ...`, `tools/doppler_bank_eval.py SCENE --combine cfar --background 4`, `tools/doppler_tone_eval.py` (`--alternate 10.5e+3` on `flank_patrol`; `flank_12km_doppler`); Bellhop for the eigenray scenes | CPU / GPU | `flank_patrol_doppler_tone` did not finish in 4 h 40 min on CPU (its block `not_measured`); measured since in the `doppler` GPU job (D-241), its JSON in the approved dataset, not committed |
| `docs/tasks/doppler_large_submerged_eval.json` (D-243) | yes (refreshed under D-272 in job `6b0c0bef6c5d61fff18f23ba`, D-273) | its commands: `tools/doppler_bank_eval.py flank_12km_large_submerged` and `tools/doppler_tone_eval.py` with `--max-rate 8 --truth-at reflection --gate-range-m 100` (`docs/tasks/DOPPLER.md` LS.5); Bellhop | CPU / GPU | the sweep scene 6 pings in 27 min on CPU, the tone scene 58 min a ping (LS.1) |
| Chain views `docs/figures/scenes/chain/` (D-253) | 2 scenes only (section 1.11) | `tools/scenario_view.py NAME --chain --3d --three cdn --out DIR` (`--chain-engine both`, `--chain-full`) | CPU for the quick forms; full runs a GPU-job item | not stated per page |
| Scene pages `docs/figures/scenes/<name>.png`, `<name>.html` and static 3-D beam/scene figures `<name>_3d.png` (D-248, D-290) | **all 132 of 132** scenarios across `.png`, `*_3d.png` and `.html` (section 1.11; audio committed for `flank_trial_100m.audio/` only) | `tools/scenario_view.py --all --3d --three cdn --out docs/figures/scenes` (`.png` and `.html`); `tools/scenario_beams_3d.py` (`*_3d.png`) | CPU (Bellhop, Bellhop3D for their tiers); the four tone-and-sweep scenes need CUDA synthesis for rays/sound | 3.0 h for every 2-D page on this CPU; 3-D pages from cached traces 3.0 min; the sound 1 h 49 min |
| `docs/tasks/hfm_doppler_eval.json` (D-247) | yes | `tools/hfm_doppler_eval.py --pulses 1 2 4 8 --pings 3 --ts-offset-db 20` (and the bank's `--pulses 2 4 --waveforms lfm --pings 1 --ts-offset-db 20 --bank --engines cpp --bank-engines cpp`; the file's commands) | CPU | not recorded here (a plain ping 0.9 to 1.2 s, the 1 s bank 42.5 s, `docs/tasks/DOPPLER.md` HFM.4) |
| Transmit options by sea state and section 0a of `docs/design/flank_trade_study.md` (D-247) | yes (in the study's `.json` and `.md`) | `tools/flank_trade_study.py --transmit`, then `--report` (old sections byte-identical; `test_flank_trade_study.py` compares the committed `.md` with a regeneration) | CPU | not recorded |
| `docs/tasks/doppler_deep12_eval.json` (D-260, D-275) | yes (28 cases merged in `10d0c5b`, D-275, including `ss3_baseline`, `ss4_baseline`, `ss5_baseline` from job `6b0a8a7854072e8b716cb7a8`, closing `sonar-n8ho`; free-field deep-site cases have no bottom bounce so D-272 leaves them unchanged) | the `doppler` job's `deep12` sub-run (`GPUSONAR_DOPPLER_RUNS=deep12`, cases by `GPUSONAR_DOPPLER_DEEP12_CASES`), its case JSONs gathered into one folder, then `tools/deep12_eval.py DIR --json docs/tasks/doppler_deep12_eval.json --source SOURCE` (`--predict-cases` writes predictions before a run: `docs/tasks/deep12_round3_predictions.json`) | GPU (a 4 s hyperbolic case's 6 pings in 27 s on an L4; 567 s a ping on this CPU) | the case's limit 45 min |
| The stale parts of the Doppler task JSONs and `docs/design/flank_12km.json` (D-260, D-273) | yes (regenerated on L4 under D-251 in D-260, and again under D-272 in D-273 job `6b0c0bef6c5d61fff18f23ba`) | the `doppler` job's `regen` sub-run (`tools/regen_stale.py`; `--list` names the parts, their commands and what is kept) | GPU | a part's limit 60 min |
| The `doppler` job's outputs: `doppler_tone_eval.json`, `doppler_bank_at_default.json`, `timing_*.json`, `ls12_*.json` (D-241, D-243; since D-246 `ls12_tone_train_lobe_off.json` too; since D-258 the range-rate passes `doppler_tone_eval_rate.json`, `ls12_tone_train_rate.json`, `ls12_tone_alternate12_rate.json`), `hfm12_*.json` (D-247), `deep12_<case>.json` (D-260) | no; the approved dataset's folders `doppler_tone`, `doppler_fa`, `doppler_timing`, `doppler_ls12` (where the `hfm12` run's files went is not recorded in the documents); the numbers in `DECISIONS.md` D-241 to D-243, D-246, D-247 and `RESULTS.md` | job mode `doppler` with `GPUSONAR_ORACLES=1` (`GPUSONAR_DOPPLER_RUNS`, `bash tools/doppler_gpu_runs.sh --help`) | GPU | sub-run limits 80, 30, 40 and 80 min; the bank's false-alarm rows stopped at their one-hour limit (D-241) |
| Ten-seed evaluation: `classify_rules_eval.json`, `.md`, `captures/` | only the JSON of some runs, as `docs/benchmarks/classify_rules_eval_<commit>.json`; captures stay in the dataset | job mode `clseval` with `GPUSONAR_ORACLES=1`, `GPUSONAR_CLSEVAL_ARGS="--seeds 10 --commit <hash>"` | GPU | about 50 min for 12 scenes x 10 seeds on an L4 |
| False-alarm count `at_default.json` | no; the table is in `RESULTS.md` | job mode `falsealarm` (`GPUSONAR_FA_ARGS`, e.g. `--maps long_range --pings 100000`) | GPU | long: the three-row static map timed out at about 43 000 pings |
| `docs/benchmarks/bench_*`, `session_*`, `conditioning_*` | yes | job mode `benchmark` (`docs/benchmarks/README.md` has each file's exact settings); the job prints one `BENCHMARK_JSON {...}` line to save | GPU | not recorded; a rerun is a new measurement, not a regeneration |
| `docs/benchmarks/gpu_benchmark_all_l4*.json`, `.md` | yes | job mode `benchall` with `GPUSONAR_ORACLES=1 GPUSONAR_CERES=1` | GPU | timeout 150 min used |
| `docs/benchmarks/live_chain_ablation_l4_*.json` | yes | job mode `liveablate` | GPU | not recorded |
| `docs/design/flank_stage2.json` (`decimation.timing.cuda`) | yes | job mode `elevbench` | GPU | timeout 60 min used |
| `docs/figures/sst_validation.md`, `.json`, `sst_*.png` | yes | `tools/sst_validation.py --out docs/figures/sst_validation.md --json docs/figures/sst_validation.json --figures docs/figures` | CPU | about 2 minutes |
| `docs/figures/channel_validation_*.md`, `.png` | yes (tables and figures only) | `tools/channel_validation.py --data <dir> --sites all --seeds 2 --receivers 4 --figures docs/figures --out docs/figures/channel_validation_purple.md`, `tools/channel_watermark.py`, `tools/channel_smartocean.py`; data from `tools/fetch_channels.py` | CPU; the data are licensed and never committed | not recorded |
| Motion-estimation timing and lambda sweep | no (log only) | `tools/motion_study.py timing` / `sweep`; job mode `motion` with `GPUSONAR_CERES=1` | CPU or GPU | not recorded |
| A live-chain run: `recording.h5`, `report.jsonl`, `taps/` | no (`*.h5` is ignored by git) | `tools/sonar_live.py <deploy file> --scenario <name> --out <dir> [--engine cpp]`; replay with `--replay <dir>/recording.h5` | CPU, or GPU with a CUDA build | 0.55 s of processing a ping on four cores for `flank_far_mover` (`DEPLOYMENT.md`); simulation with Bellhop takes minutes |
| A build's files and self-tests | sonar and deploy files yes (`--check-shipped` verifies them); self-test output no | `tools/build_from_spec.py <spec> --out <dir> --self-test` | CPU | not recorded |

After regenerating the gallery, run
`tests/python/test_realistic_scenes.py::test_documented_full_size_classes` (it reads
`docs/figures/gallery.json`) and update `docs/SCENARIOS.md`'s tables, which quote it.
