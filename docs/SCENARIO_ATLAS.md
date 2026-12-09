# Scenario Visual Atlas (All 177 Scenarios)

Complete visual catalogue of all **177** scenarios in `configs/scenarios/*.yaml`, grouped by the twelve scenario families of `python/gpusonar/viz/catalogue.py` (`docs/handoff/SIMULATION.md` section 4) and cross-linked with [`SCENARIOS.md`](SCENARIOS.md) and the interactive browser index [`figures/scenes/index.html`](figures/scenes/index.html).

## Four visual artefacts per scenario

| Artefact | Path | Generator | What it shows |
| --- | --- | --- | --- |
| **2-D Geometry, Bathymetry, SSP & TL** | `docs/scenarios/<name>.png` (`177 / 177`) | `tools/scenario_diagrams.py` | Plan view (look sector, short-range window, targets, one-way sources, mirror walls, 3-D bathymetry contours) and vertical profile; Bellhop scenarios add sound-speed profile(s) and transmission-loss curtain (`docs/scenarios/transmission_loss.json`); `refracted` scenarios add their depth profile (since the 2026-12-04 sweep). |
| **3-D Scene, Multipath & Volumetric Beam** | `docs/figures/scenes/<name>_3d.png` (`177 / 177`; the 45 of sonar-umqd and wave 10 drawn on the host 2026-12-09) | `tools/scenario_beams_3d.py` | 3-D perspective of the water column, sea surface, flat/tilted/3-D seabed and walls, depth drop-lines, 3-D specular surface/bottom bounce paths, target velocity vectors, in-situ steered 3-D volumetric RX beam lobe, 3-D hydrophone geometry, and 2-D Az × El `-3 dB` pattern. |
| **GPU-Simulated 2-D Rays, Beams & Signal** | `docs/figures/scenes/<name>.png` (132 of the 177 committed: the nine twins of sonar-umqd and the 36 scenes of wave 10 owed to the GPU job below) | `tools/scenario_view.py --all --quick --backend cuda` | Simulated ping record on CUDA/host with the run's own provider (closed form, the `refracted` solver, the own 2-D tracer of `paths: own` since D-361, Bellhop3D for `eigenray3d`): traced eigenrays and bounces, array beam cuts, active water/boundary/scattering laws with provenance, and received channel time series / spectrogram (`docs/figures/scenes/index.json`). The committed pages predate D-361 and `sonar-0wl2`: see "The 3-D pages" below. |
| **Interactive 3-D WebGL Scene & Beam Explorer** | `docs/figures/scenes/<name>.html` (132 of the 177 committed: the same 45 owed) | `tools/scenario_view.py --3d --three cdn` | Orbitable Three.js WebGL scene with 3-D eigenrays (including Bellhop3D out-of-plane rays), animated ping timeline, layer toggles, 3-D projector lobe, and a live-steerable 3-D volumetric receive beam lobe (`#bsteer`). The same page can be saved from any run (`gpusonar.viz.run_scenario_with_view`, `docs/handoff/EXAMPLES.md` section 15). |

## The 3-D pages: what they show, what is missing, what is owed (`sonar-0wl2`, 2026-12-08)

Checked by opening the committed `_3d.png` renders and the data inside all 132 committed `.html` pages (worst first):

1. **The 13 `refracted` scenes' pages draw no ray at all** (`fls_120k_thermocline*`, `fls_120k_cross_narrow_thermocline*`,
   `fls_330k_3d_thermocline*`, `sas_auv_thermocline*`): the trace had no path for that tier, and the bed and the
   profile were shown as "no bottom in the propagation" and isovelocity although the tier reflects from the bed and
   bends rays in the profile. Fixed in the code (`viz/trace.py` `refracted_polylines`: the tier's own curved paths,
   bounce points exact; the bed and the profile from the provider). Redrawn on the host: `fls_120k_thermocline` and
   `sas_auv_thermocline` (2-D and 3-D pages); the other 11 are owed.
2. **The 35 `eigenray` pages say "Bellhop ray file" and their 2-D pages list Bellhop as the propagation**, although
   every shipped `eigenray` scene runs the own 2-D tracer (`paths: own`) since D-361; with Bellhop installed the
   trace also mixed Bellhop's rays with the own tracer's. Fixed in the code (own-tracer rays only, labelled so; the
   page and its model table name the program that made the rays, read from the provider). Redrawn on the host:
   `flank_target_1km`; the other 34 are owed. 47 committed PNGs still carry the names before D-364 (`popoto_*`) in
   their titles and cite a deployment file that no longer exists (the visual review, `sonar-9b1v`): the seven
   long-range gallery pictures (`docs/figures/flank_*.png`, `tools/gallery.py` on the GPU job,
   `GPUSONAR_JOB=gallery`), 37 long-range 2-D scene pages (the second command below; `flank_passive_moving_ships`
   redrawn here), `docs/design/flank_range_study.png` and `docs/design/flank_depth_planner.png`
   (`tools/flank_range_study.py`, `tools/flank_depth_planner.py`), and
   `docs/handoff/examples/live_flank_12km_beam.png` (`docs/handoff/EXAMPLES.md` section 5b). The code names them
   `flank_*` already: a redraw is right.
3. **No page said what the viewer is looking at**: no frame or units, no family counts, no program. Every page made
   from now on carries a "what you are looking at" panel (`viz/view.py` `explain_trace`), the frame (x north, y east,
   z down, z = 0 at the sea surface, metres, seconds), the program that made the rays, a family legend with counts
   and a hover readout of delay, level and bounces per ray.
4. The static `_3d.png` figures (`tools/scenario_beams_3d.py`) draw geometric direct, surface and bottom paths to
   the primary target (not the simulator's eigenrays), without a legend; labels of close targets overlap (e.g.
   `fls_120k_thermocline_3d.png`); the formed beam lobe dominates the scene. Not changed here.
5. Three scenes have no echo legs by design (`asiaex_dahl_2004`, `flank_passive_moving_ships`, `sst_asiaex`: one-way
   sources only; their one-way rays are drawn), and `sst_sediment_reverb` (free field) has no target ray.
6. Every committed page loads three.js from the CDN (none embedded): they need the network to open.

Owed (not regenerated here: GPU-made pages, and about an hour of CPU for the eigenray scenes), the exact command,
then remove the `.trace.json` and `.facts.json` files it leaves (`tests/python/test_scenario_diagrams_all.py`):

```bash
PYTHONPATH=python python3 tools/scenario_view.py --3d --three cdn --audio none --quick --backend cuda --out docs/figures/scenes \
  fls_120k_thermocline_iso fls_120k_thermocline_line fls_120k_thermocline_mesh fls_120k_thermocline_mesh_iso \
  fls_120k_thermocline_obj fls_120k_thermocline_obj_iso fls_120k_cross_narrow_thermocline fls_120k_cross_narrow_thermocline_iso \
  fls_330k_3d_thermocline fls_330k_3d_thermocline_iso sas_auv_thermocline_iso
PYTHONPATH=python python3 tools/scenario_view.py --all --3d --three cdn --audio none --quick --backend cuda --out docs/figures/scenes --index
```

(the second line: all 177 pages and the index, the GPU job's form; `--audio none` keeps the committed
`flank_trial_100m.audio/` as it is). The nine realistic-environment twins of sonar-umqd (2026-12-08) and the 36 scenes of wave 10 have their geometry diagram
and 3-D figure (drawn on the host, 2026-12-09) but no scene page or WebGL page yet; the second line above draws them with
the index (the lines below were the umqd twins' alone):

```bash
PYTHONPATH=python python3 tools/scenario_beams_3d.py --only fls_120k_transit_realenv,fls_170k_traffic_realenv,sas_auv_multipath_realenv,sas_auv_mesh_multipath_realenv,flank_target_1km_realenv,flank_target_5km_realenv,flank_trial_1000m_realenv,flank_passive_moving_ships_realenv,asiaex_dahl_2004_realenv
PYTHONPATH=python python3 tools/scenario_view.py --3d --three cdn --audio none --quick --backend cuda --out docs/figures/scenes \
  fls_120k_transit_realenv fls_170k_traffic_realenv sas_auv_multipath_realenv sas_auv_mesh_multipath_realenv \
  flank_target_1km_realenv flank_target_5km_realenv flank_trial_1000m_realenv flank_passive_moving_ships_realenv asiaex_dahl_2004_realenv
``` Saving the same page from a run of your own: `docs/handoff/EXAMPLES.md` section 15.

## 3-D Kirchhoff/SBR Triangle-Mesh Shipwreck & Multi-Band Showcase (D-303)

Rendered on NVIDIA A10G CUDA (`a10g-large`, Hugging Face job `6b10aaf52568543f63de1ad7`) via `tools/mesh_scenarios_showcase.py --backend cuda` (`python/gpusonar/sim/mesh_targets.py`: 1-bounce Helmholtz-Kirchhoff physical optics, 2-bounce shooting-and-bouncing rays on 90° deckhouse/coaming/quay dihedral corners, 3-bounce trihedral retroreflectors, and exact LBVH ray-traced seabed shadows; `ours`):

- **SAS Shipwreck Progression (`330 kHz` legacy point cloud vs `330 kHz` `sas_minsas120` `1.50 cm` px vs `600 kHz` `sas_uhf_600k` `0.75 cm` px):** [3-Panel Comparison](figures/mesh_showcase/sas_shipwreck_comparison.png) · [`sas_minsas_mesh_shipwreck` Full + 3 ROIs](figures/mesh_showcase/sas_minsas_mesh_shipwreck.png) · [`sas_uhf_mesh_shipwreck` Full + 3 ROIs](figures/mesh_showcase/sas_uhf_mesh_shipwreck.png)
- **Multi-Band FLS Progression (`120 kHz` -> `330 kHz` -> `400 kHz` 256-el -> `750 kHz` harbour):** [2×2 Multi-Band Comparison](figures/mesh_showcase/fls_multiband_mesh_comparison.png) · [`fls_120k_mesh_shipwreck`](figures/mesh_showcase/fls_120k_mesh_shipwreck.png) · [`fls_330k_mesh_shipwreck`](figures/mesh_showcase/fls_330k_mesh_shipwreck.png) · [`fls_400k_mesh_shipwreck`](figures/mesh_showcase/fls_400k_mesh_shipwreck.png) · [`fls_750k_mesh_harbour_hull`](figures/mesh_showcase/fls_750k_mesh_harbour_hull.png)

| SAS Progression: Point Cloud vs 330 kHz & 600 kHz Kirchhoff/SBR Meshes | Multi-Band FLS Progression: 120 kHz, 330 kHz, 400 kHz (256-el) & 750 kHz |
| :---: | :---: |
| [![SAS Shipwreck Comparison](figures/mesh_showcase/sas_shipwreck_comparison.png)](figures/mesh_showcase/sas_shipwreck_comparison.png) | [![Multi-Band FLS Mesh Comparison](figures/mesh_showcase/fls_multiband_mesh_comparison.png)](figures/mesh_showcase/fls_multiband_mesh_comparison.png) |

## Families

1. [Point targets (`point_targets`, 14 scenarios)](#1-point-targets)
2. [Forward-looking sonar (`fls`, 38 scenarios)](#2-forward-looking-sonar)
3. [Synthetic aperture sonar and buried objects (`sas`, 19 scenarios)](#3-synthetic-aperture-sonar-and-buried-objects)
4. [Flank array, 32 hydrophones (`flank`, 24 scenarios)](#4-flank-array-32-hydrophones)
5. [TR 0702 validation and ASIAEX (`validation`, 6 scenarios)](#5-tr-0702-validation-and-asiaex)
6. [Flank 27.5 kHz trials and the first long-range design (`flank_trials`, 6 scenarios)](#6-flank-275-khz-trials-and-the-first-long-range-design)
7. [The 12 km design (`design_12km`, 50 scenarios)](#7-the-12-km-design)
8. [Stacked rows (`rows`, 5 scenarios)](#8-stacked-rows)
9. [Staged builds (`staged`, 6 scenarios)](#9-staged-builds)
10. [Direct sound and overload (`direct`, 3 scenarios)](#10-direct-sound-and-overload)
11. [Fjord-type water (`fjord`, 3 scenarios)](#11-fjord-type-water)
12. [Water that changes with range (`ssp_range`, 3 scenarios)](#12-water-that-changes-with-range)

## 1. Point targets

| Scenario | Sonar & Band | Tier | Pings | Environment & Scene | Views |
| --- | --- | --- | --- | --- | --- |
| [`point_grid_l12_5d`](#point_grid_l12_5d) | `l12_5d` (fls, 128 ch, 3.75–6.25 MHz) | `free_field` | 2 | free field, 1 scene item | [Geometry](scenarios/point_grid_l12_5d.png) · [3-D](figures/scenes/point_grid_l12_5d_3d.png) · [Page](figures/scenes/point_grid_l12_5d.png) · [WebGL](figures/scenes/point_grid_l12_5d.html) |
| [`point_grid_p4_2v`](#point_grid_p4_2v) | `p4_2v` (fls, 64 ch, 1.71–3.73 MHz) | `free_field` | 1 | free field, 1 scene item | [Geometry](scenarios/point_grid_p4_2v.png) · [3-D](figures/scenes/point_grid_p4_2v_3d.png) · [Page](figures/scenes/point_grid_p4_2v.png) · [WebGL](figures/scenes/point_grid_p4_2v.html) |
| [`point_grid_fls_300k`](#point_grid_fls_300k) | `fls_300k_cross` (fls, 128 ch, 270–330 kHz) | `free_field` | 1 | free field, 1 scene item | [Geometry](scenarios/point_grid_fls_300k.png) · [3-D](figures/scenes/point_grid_fls_300k_3d.png) · [Page](figures/scenes/point_grid_fls_300k.png) · [WebGL](figures/scenes/point_grid_fls_300k.html) |
| [`point_grid_fls_750k`](#point_grid_fls_750k) | `fls_750k_cross` (fls, 64 ch, 650–850 kHz) | `free_field` | 1 | free field, 1 scene item | [Geometry](scenarios/point_grid_fls_750k.png) · [3-D](figures/scenes/point_grid_fls_750k_3d.png) · [Page](figures/scenes/point_grid_fls_750k.png) · [WebGL](figures/scenes/point_grid_fls_750k.html) |
| [`point_grid_sas_auv`](#point_grid_sas_auv) | `sas_minsas120` (sas, 48 ch, 310–350 kHz) | `free_field` | 1 | free field, 1 scene item | [Geometry](scenarios/point_grid_sas_auv.png) · [3-D](figures/scenes/point_grid_sas_auv_3d.png) · [Page](figures/scenes/point_grid_sas_auv.png) · [WebGL](figures/scenes/point_grid_sas_auv.html) |
| [`point_grid_sas_rail`](#point_grid_sas_rail) | `sas_rail` (sas, 64 ch, 1.71–3.73 MHz) | `free_field` | 1 | free field, 1 scene item | [Geometry](scenarios/point_grid_sas_rail.png) · [3-D](figures/scenes/point_grid_sas_rail_3d.png) · [Page](figures/scenes/point_grid_sas_rail.png) · [WebGL](figures/scenes/point_grid_sas_rail.html) |
| [`point_grid_flank_32`](#point_grid_flank_32) | `flank_32` (flank, 32 ch, 6–10 kHz) | `free_field` | 1 | free field, 1 scene item | [Geometry](scenarios/point_grid_flank_32.png) · [3-D](figures/scenes/point_grid_flank_32_3d.png) · [Page](figures/scenes/point_grid_flank_32.png) · [WebGL](figures/scenes/point_grid_flank_32.html) |
| [`point_grid_flank_8`](#point_grid_flank_8) | `flank_8` (flank, 8 ch, 20–35 kHz) | `free_field` | 1 | free field, 1 scene item | [Geometry](scenarios/point_grid_flank_8.png) · [3-D](figures/scenes/point_grid_flank_8_3d.png) · [Page](figures/scenes/point_grid_flank_8.png) · [WebGL](figures/scenes/point_grid_flank_8.html) |
| [`point_grid_flank_8_low`](#point_grid_flank_8_low) | `flank_8_low` (flank, 8 ch, 6–10 kHz) | `free_field` | 1 | free field, 1 scene item | [Geometry](scenarios/point_grid_flank_8_low.png) · [3-D](figures/scenes/point_grid_flank_8_low_3d.png) · [Page](figures/scenes/point_grid_flank_8_low.png) · [WebGL](figures/scenes/point_grid_flank_8_low.html) |
| [`point_grid_flank_4x8`](#point_grid_flank_4x8) | `flank_4x8` (flank, 32 ch, 20–35 kHz) | `free_field` | 1 | free field, 1 scene item | [Geometry](scenarios/point_grid_flank_4x8.png) · [3-D](figures/scenes/point_grid_flank_4x8_3d.png) · [Page](figures/scenes/point_grid_flank_4x8.png) · [WebGL](figures/scenes/point_grid_flank_4x8.html) |
| [`pool_wires_l12_5d`](#pool_wires_l12_5d) | `l12_5d` (fls, 128 ch, 3.75–6.25 MHz) | `free_field` | 2 | free field, 3 scene items | [Geometry](scenarios/pool_wires_l12_5d.png) · [3-D](figures/scenes/pool_wires_l12_5d_3d.png) · [Page](figures/scenes/pool_wires_l12_5d.png) · [WebGL](figures/scenes/pool_wires_l12_5d.html) |
| [`stripmap_points`](#stripmap_points) | `sas_minsas120` (sas, 48 ch, 310–350 kHz) | `free_field` | 53 | free field, 1 scene item | [Geometry](scenarios/stripmap_points.png) · [3-D](figures/scenes/stripmap_points_3d.png) · [Page](figures/scenes/stripmap_points.png) · [WebGL](figures/scenes/stripmap_points.html) |
| [`rail_points`](#rail_points) | `sas_rail` (sas, 64 ch, 1.71–3.73 MHz) | `free_field` | 151 | free field, 1 scene item | [Geometry](scenarios/rail_points.png) · [3-D](figures/scenes/rail_points_3d.png) · [Page](figures/scenes/rail_points.png) · [WebGL](figures/scenes/rail_points.html) |
| [`rail_position_errors`](#rail_position_errors) | `sas_rail` (sas, 64 ch, 1.71–3.73 MHz) | `free_field` | 151 | free field, 1 scene item | [Geometry](scenarios/rail_position_errors.png) · [3-D](figures/scenes/rail_position_errors_3d.png) · [Page](figures/scenes/rail_position_errors.png) · [WebGL](figures/scenes/rail_position_errors.html) |

### `point_grid_l12_5d`

Point grid for the L12-5 probe (5 MHz), pool water; two pings, one per multiplexer half.

- **Sonar:** `l12_5d` (fls, 128 ch, 3.75–6.25 MHz) · **Tier:** `free_field` · **Pings:** 2 · **Scene:** free field, 1 scene item · **Simulated (`scenes/index.json`):** 12 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/point_grid_l12_5d.html) · [2-D Geometry PNG](scenarios/point_grid_l12_5d.png) · [3-D Scene & Beam PNG](figures/scenes/point_grid_l12_5d_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/point_grid_l12_5d.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![point_grid_l12_5d geometry](scenarios/point_grid_l12_5d.png)](scenarios/point_grid_l12_5d.png) | [![point_grid_l12_5d 3-D scene and beam](figures/scenes/point_grid_l12_5d_3d.png)](figures/scenes/point_grid_l12_5d_3d.png) | [![point_grid_l12_5d 2-D rays and signal](figures/scenes/point_grid_l12_5d.png)](figures/scenes/point_grid_l12_5d.png) |

### `point_grid_p4_2v`

Point grid for the P4-2v phased array (2.7 MHz), pool water.

- **Sonar:** `p4_2v` (fls, 64 ch, 1.71–3.73 MHz) · **Tier:** `free_field` · **Pings:** 1 · **Scene:** free field, 1 scene item · **Simulated (`scenes/index.json`):** 12 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/point_grid_p4_2v.html) · [2-D Geometry PNG](scenarios/point_grid_p4_2v.png) · [3-D Scene & Beam PNG](figures/scenes/point_grid_p4_2v_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/point_grid_p4_2v.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![point_grid_p4_2v geometry](scenarios/point_grid_p4_2v.png)](scenarios/point_grid_p4_2v.png) | [![point_grid_p4_2v 3-D scene and beam](figures/scenes/point_grid_p4_2v_3d.png)](figures/scenes/point_grid_p4_2v_3d.png) | [![point_grid_p4_2v 2-D rays and signal](figures/scenes/point_grid_p4_2v.png)](figures/scenes/point_grid_p4_2v.png) |

### `point_grid_fls_300k`

Point grid for the 300 kHz, 128-element forward-looking sonar.

- **Sonar:** `fls_300k_cross` (fls, 128 ch, 270–330 kHz) · **Tier:** `free_field` · **Pings:** 1 · **Scene:** free field, 1 scene item · **Simulated (`scenes/index.json`):** 12 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/point_grid_fls_300k.html) · [2-D Geometry PNG](scenarios/point_grid_fls_300k.png) · [3-D Scene & Beam PNG](figures/scenes/point_grid_fls_300k_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/point_grid_fls_300k.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![point_grid_fls_300k geometry](scenarios/point_grid_fls_300k.png)](scenarios/point_grid_fls_300k.png) | [![point_grid_fls_300k 3-D scene and beam](figures/scenes/point_grid_fls_300k_3d.png)](figures/scenes/point_grid_fls_300k_3d.png) | [![point_grid_fls_300k 2-D rays and signal](figures/scenes/point_grid_fls_300k.png)](figures/scenes/point_grid_fls_300k.png) |

### `point_grid_fls_750k`

Point grid for the 750 kHz sonar (the plan's Phase 3; every value a placeholder), 5 to 45 m.

- **Sonar:** `fls_750k_cross` (fls, 64 ch, 650–850 kHz) · **Tier:** `free_field` · **Pings:** 1 · **Scene:** free field, 1 scene item · **Simulated (`scenes/index.json`):** 12 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/point_grid_fls_750k.html) · [2-D Geometry PNG](scenarios/point_grid_fls_750k.png) · [3-D Scene & Beam PNG](figures/scenes/point_grid_fls_750k_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/point_grid_fls_750k.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![point_grid_fls_750k geometry](scenarios/point_grid_fls_750k.png)](scenarios/point_grid_fls_750k.png) | [![point_grid_fls_750k 3-D scene and beam](figures/scenes/point_grid_fls_750k_3d.png)](figures/scenes/point_grid_fls_750k_3d.png) | [![point_grid_fls_750k 2-D rays and signal](figures/scenes/point_grid_fls_750k.png)](figures/scenes/point_grid_fls_750k.png) |

### `point_grid_sas_auv`

Point grid for the 200 kHz SAS array.

- **Sonar:** `sas_minsas120` (sas, 48 ch, 310–350 kHz) · **Tier:** `free_field` · **Pings:** 1 · **Scene:** free field, 1 scene item · **Simulated (`scenes/index.json`):** 12 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/point_grid_sas_auv.html) · [2-D Geometry PNG](scenarios/point_grid_sas_auv.png) · [3-D Scene & Beam PNG](figures/scenes/point_grid_sas_auv_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/point_grid_sas_auv.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![point_grid_sas_auv geometry](scenarios/point_grid_sas_auv.png)](scenarios/point_grid_sas_auv.png) | [![point_grid_sas_auv 3-D scene and beam](figures/scenes/point_grid_sas_auv_3d.png)](figures/scenes/point_grid_sas_auv_3d.png) | [![point_grid_sas_auv 2-D rays and signal](figures/scenes/point_grid_sas_auv.png)](figures/scenes/point_grid_sas_auv.png) |

### `point_grid_sas_rail`

Point grid for the P4-2v on the rail, pool water.

- **Sonar:** `sas_rail` (sas, 64 ch, 1.71–3.73 MHz) · **Tier:** `free_field` · **Pings:** 1 · **Scene:** free field, 1 scene item · **Simulated (`scenes/index.json`):** 12 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/point_grid_sas_rail.html) · [2-D Geometry PNG](scenarios/point_grid_sas_rail.png) · [3-D Scene & Beam PNG](figures/scenes/point_grid_sas_rail_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/point_grid_sas_rail.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![point_grid_sas_rail geometry](scenarios/point_grid_sas_rail.png)](scenarios/point_grid_sas_rail.png) | [![point_grid_sas_rail 3-D scene and beam](figures/scenes/point_grid_sas_rail_3d.png)](figures/scenes/point_grid_sas_rail_3d.png) | [![point_grid_sas_rail 2-D rays and signal](figures/scenes/point_grid_sas_rail.png)](figures/scenes/point_grid_sas_rail.png) |

### `point_grid_flank_32`

Point grid for the 32-hydrophone flank array.

- **Sonar:** `flank_32` (flank, 32 ch, 6–10 kHz) · **Tier:** `free_field` · **Pings:** 1 · **Scene:** free field, 1 scene item · **Simulated (`scenes/index.json`):** 12 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/point_grid_flank_32.html) · [2-D Geometry PNG](scenarios/point_grid_flank_32.png) · [3-D Scene & Beam PNG](figures/scenes/point_grid_flank_32_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/point_grid_flank_32.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![point_grid_flank_32 geometry](scenarios/point_grid_flank_32.png)](scenarios/point_grid_flank_32.png) | [![point_grid_flank_32 3-D scene and beam](figures/scenes/point_grid_flank_32_3d.png)](figures/scenes/point_grid_flank_32_3d.png) | [![point_grid_flank_32 2-D rays and signal](figures/scenes/point_grid_flank_32.png)](figures/scenes/point_grid_flank_32.png) |

### `point_grid_flank_8`

Point grid for eight Flank hydrophones at 27.5 kHz.

- **Sonar:** `flank_8` (flank, 8 ch, 20–35 kHz) · **Tier:** `free_field` · **Pings:** 1 · **Scene:** free field, 1 scene item · **Simulated (`scenes/index.json`):** 12 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/point_grid_flank_8.html) · [2-D Geometry PNG](scenarios/point_grid_flank_8.png) · [3-D Scene & Beam PNG](figures/scenes/point_grid_flank_8_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/point_grid_flank_8.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![point_grid_flank_8 geometry](scenarios/point_grid_flank_8.png)](scenarios/point_grid_flank_8.png) | [![point_grid_flank_8 3-D scene and beam](figures/scenes/point_grid_flank_8_3d.png)](figures/scenes/point_grid_flank_8_3d.png) | [![point_grid_flank_8 2-D rays and signal](figures/scenes/point_grid_flank_8.png)](figures/scenes/point_grid_flank_8.png) |

### `point_grid_flank_8_low`

The same in the board's low band.

- **Sonar:** `flank_8_low` (flank, 8 ch, 6–10 kHz) · **Tier:** `free_field` · **Pings:** 1 · **Scene:** free field, 1 scene item · **Simulated (`scenes/index.json`):** 12 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/point_grid_flank_8_low.html) · [2-D Geometry PNG](scenarios/point_grid_flank_8_low.png) · [3-D Scene & Beam PNG](figures/scenes/point_grid_flank_8_low_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/point_grid_flank_8_low.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![point_grid_flank_8_low geometry](scenarios/point_grid_flank_8_low.png)](scenarios/point_grid_flank_8_low.png) | [![point_grid_flank_8_low 3-D scene and beam](figures/scenes/point_grid_flank_8_low_3d.png)](figures/scenes/point_grid_flank_8_low_3d.png) | [![point_grid_flank_8_low 2-D rays and signal](figures/scenes/point_grid_flank_8_low.png)](figures/scenes/point_grid_flank_8_low.png) |

### `point_grid_flank_4x8`

Point grid for four Flank boards of eight (32 hydrophones).

- **Sonar:** `flank_4x8` (flank, 32 ch, 20–35 kHz) · **Tier:** `free_field` · **Pings:** 1 · **Scene:** free field, 1 scene item · **Simulated (`scenes/index.json`):** 12 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/point_grid_flank_4x8.html) · [2-D Geometry PNG](scenarios/point_grid_flank_4x8.png) · [3-D Scene & Beam PNG](figures/scenes/point_grid_flank_4x8_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/point_grid_flank_4x8.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![point_grid_flank_4x8 geometry](scenarios/point_grid_flank_4x8.png)](scenarios/point_grid_flank_4x8.png) | [![point_grid_flank_4x8 3-D scene and beam](figures/scenes/point_grid_flank_4x8_3d.png)](figures/scenes/point_grid_flank_4x8_3d.png) | [![point_grid_flank_4x8 2-D rays and signal](figures/scenes/point_grid_flank_4x8.png)](figures/scenes/point_grid_flank_4x8.png) |

### `pool_wires_l12_5d`

Thin wires on a frame at 0.5, 1 and 2 m: beam width and range resolution of the L12-5 probe.

- **Sonar:** `l12_5d` (fls, 128 ch, 3.75–6.25 MHz) · **Tier:** `free_field` · **Pings:** 2 · **Scene:** free field, 3 scene items · **Simulated (`scenes/index.json`):** 12 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/pool_wires_l12_5d.html) · [2-D Geometry PNG](scenarios/pool_wires_l12_5d.png) · [3-D Scene & Beam PNG](figures/scenes/pool_wires_l12_5d_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/pool_wires_l12_5d.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![pool_wires_l12_5d geometry](scenarios/pool_wires_l12_5d.png)](scenarios/pool_wires_l12_5d.png) | [![pool_wires_l12_5d 3-D scene and beam](figures/scenes/pool_wires_l12_5d_3d.png)](figures/scenes/pool_wires_l12_5d_3d.png) | [![pool_wires_l12_5d 2-D rays and signal](figures/scenes/pool_wires_l12_5d.png)](figures/scenes/pool_wires_l12_5d.png) |

### `stripmap_points`

Stripmap SAS with known navigation past three point targets, 90 pings.

- **Sonar:** `sas_minsas120` (sas, 48 ch, 310–350 kHz) · **Tier:** `free_field` · **Pings:** 53 · **Scene:** free field, 1 scene item · **Simulated (`scenes/index.json`):** 6 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/stripmap_points.html) · [2-D Geometry PNG](scenarios/stripmap_points.png) · [3-D Scene & Beam PNG](figures/scenes/stripmap_points_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/stripmap_points.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![stripmap_points geometry](scenarios/stripmap_points.png)](scenarios/stripmap_points.png) | [![stripmap_points 3-D scene and beam](figures/scenes/stripmap_points_3d.png)](figures/scenes/stripmap_points_3d.png) | [![stripmap_points 2-D rays and signal](figures/scenes/stripmap_points.png)](figures/scenes/stripmap_points.png) |

### `rail_points`

Rail SAS past point targets with the P4-2v stepped along a motorised rail.

- **Sonar:** `sas_rail` (sas, 64 ch, 1.71–3.73 MHz) · **Tier:** `free_field` · **Pings:** 151 · **Scene:** free field, 1 scene item · **Simulated (`scenes/index.json`):** 4 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/rail_points.html) · [2-D Geometry PNG](scenarios/rail_points.png) · [3-D Scene & Beam PNG](figures/scenes/rail_points_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/rail_points.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![rail_points geometry](scenarios/rail_points.png)](scenarios/rail_points.png) | [![rail_points 3-D scene and beam](figures/scenes/rail_points_3d.png)](figures/scenes/rail_points_3d.png) | [![rail_points 2-D rays and signal](figures/scenes/rail_points.png)](figures/scenes/rail_points.png) |

### `rail_position_errors`

`rail_points` with the carriage a fraction of a millimetre off its commanded position.

- **Sonar:** `sas_rail` (sas, 64 ch, 1.71–3.73 MHz) · **Tier:** `free_field` · **Pings:** 151 · **Scene:** free field, 1 scene item · **Simulated (`scenes/index.json`):** 4 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/rail_position_errors.html) · [2-D Geometry PNG](scenarios/rail_position_errors.png) · [3-D Scene & Beam PNG](figures/scenes/rail_position_errors_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/rail_position_errors.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![rail_position_errors geometry](scenarios/rail_position_errors.png)](scenarios/rail_position_errors.png) | [![rail_position_errors 3-D scene and beam](figures/scenes/rail_position_errors_3d.png)](figures/scenes/rail_position_errors_3d.png) | [![rail_position_errors 2-D rays and signal](figures/scenes/rail_position_errors.png)](figures/scenes/rail_position_errors.png) |

## 2. Forward-looking sonar

| Scenario | Sonar & Band | Tier | Pings | Environment & Scene | Views |
| --- | --- | --- | --- | --- | --- |
| [`pool_fls_l12_5d`](#pool_fls_l12_5d) | `l12_5d` (fls, 128 ch, 3.75–6.25 MHz) | `free_field` | 2 | free field, 7 scene items | [Geometry](scenarios/pool_fls_l12_5d.png) · [3-D](figures/scenes/pool_fls_l12_5d_3d.png) · [Page](figures/scenes/pool_fls_l12_5d.png) · [WebGL](figures/scenes/pool_fls_l12_5d.html) · [Gallery](figures/pool_fls_l12_5d.png) |
| [`pool_fls_p4_2v`](#pool_fls_p4_2v) | `p4_2v` (fls, 64 ch, 1.71–3.73 MHz) | `free_field` | 1 | free field, 12 scene items | [Geometry](scenarios/pool_fls_p4_2v.png) · [3-D](figures/scenes/pool_fls_p4_2v_3d.png) · [Page](figures/scenes/pool_fls_p4_2v.png) · [WebGL](figures/scenes/pool_fls_p4_2v.html) · [Gallery](figures/pool_fls_p4_2v.png) |
| [`harbour_fls_750k`](#harbour_fls_750k) | `fls_750k_cross` (fls, 64 ch, 650–850 kHz) | `free_field` | 1 | free field, 10 scene items | [Geometry](scenarios/harbour_fls_750k.png) · [3-D](figures/scenes/harbour_fls_750k_3d.png) · [Page](figures/scenes/harbour_fls_750k.png) · [WebGL](figures/scenes/harbour_fls_750k.html) · [Gallery](figures/harbour_fls_750k.png) |
| [`seafloor_objects_fls`](#seafloor_objects_fls) | `fls_300k_cross` (fls, 128 ch, 270–330 kHz) | `free_field` | 1 | free field, 4 scene items | [Geometry](scenarios/seafloor_objects_fls.png) · [3-D](figures/scenes/seafloor_objects_fls_3d.png) · [Page](figures/scenes/seafloor_objects_fls.png) · [WebGL](figures/scenes/seafloor_objects_fls.html) · [Gallery](figures/seafloor_objects_fls.png) |
| [`fls_120k_transit`](#fls_120k_transit) | `fls_120k_cross` (fls, 128 ch, 110–130 kHz) | `image_source` | 10 | depth 60 m, 4 scene items | [Geometry](scenarios/fls_120k_transit.png) · [3-D](figures/scenes/fls_120k_transit_3d.png) · [Page](figures/scenes/fls_120k_transit.png) · [WebGL](figures/scenes/fls_120k_transit.html) · [Gallery](figures/fls_120k_transit.png) |
| [`fls_120k_transit_realenv`](#fls_120k_transit_realenv) | `fls_120k_cross` (fls, 128 ch, 110–130 kHz) | `refracted` | 10 | depth 60 m, 4 scene items, depth profile, bed relief | [Geometry](scenarios/fls_120k_transit_realenv.png) · [3-D](figures/scenes/fls_120k_transit_realenv_3d.png) · [Page](figures/scenes/fls_120k_transit_realenv.png) · [WebGL](figures/scenes/fls_120k_transit_realenv.html) |
| [`fls_170k_transit`](#fls_170k_transit) | `fls_170k_cross` (fls, 128 ch, 160–180 kHz) | `image_source` | 10 | depth 60 m, 4 scene items | [Geometry](scenarios/fls_170k_transit.png) · [3-D](figures/scenes/fls_170k_transit_3d.png) · [Page](figures/scenes/fls_170k_transit.png) · [WebGL](figures/scenes/fls_170k_transit.html) · [Gallery](figures/fls_170k_transit.png) |
| [`fls_330k_transit`](#fls_330k_transit) | `fls_330k_cross` (fls, 128 ch, 315–345 kHz) | `image_source` | 10 | depth 60 m, 4 scene items | [Geometry](scenarios/fls_330k_transit.png) · [3-D](figures/scenes/fls_330k_transit_3d.png) · [Page](figures/scenes/fls_330k_transit.png) · [WebGL](figures/scenes/fls_330k_transit.html) · [Gallery](figures/fls_330k_transit.png) |
| [`fls_120k_cluttered_seabed`](#fls_120k_cluttered_seabed) | `fls_120k_cross` (fls, 128 ch, 110–130 kHz) | `free_field` | 8 | depth 40 m, 6 scene items | [Geometry](scenarios/fls_120k_cluttered_seabed.png) · [3-D](figures/scenes/fls_120k_cluttered_seabed_3d.png) · [Page](figures/scenes/fls_120k_cluttered_seabed.png) · [WebGL](figures/scenes/fls_120k_cluttered_seabed.html) · [Gallery](figures/fls_120k_cluttered_seabed.png) |
| [`fls_120k_rough_surface`](#fls_120k_rough_surface) | `fls_120k_cross` (fls, 128 ch, 110–130 kHz) | `free_field` | 8 | depth 60 m, 4 scene items | [Geometry](scenarios/fls_120k_rough_surface.png) · [3-D](figures/scenes/fls_120k_rough_surface_3d.png) · [Page](figures/scenes/fls_120k_rough_surface.png) · [WebGL](figures/scenes/fls_120k_rough_surface.html) · [Gallery](figures/fls_120k_rough_surface.png) |
| [`fls_170k_traffic`](#fls_170k_traffic) | `fls_170k_cross` (fls, 128 ch, 160–180 kHz) | `image_source` | 8 | depth 60 m, 3 scene items | [Geometry](scenarios/fls_170k_traffic.png) · [3-D](figures/scenes/fls_170k_traffic_3d.png) · [Page](figures/scenes/fls_170k_traffic.png) · [WebGL](figures/scenes/fls_170k_traffic.html) · [Gallery](figures/fls_170k_traffic.png) |
| [`fls_170k_traffic_realenv`](#fls_170k_traffic_realenv) | `fls_170k_cross` (fls, 128 ch, 160–180 kHz) | `refracted` | 8 | depth 60 m, 3 scene items, depth profile, bed relief | [Geometry](scenarios/fls_170k_traffic_realenv.png) · [3-D](figures/scenes/fls_170k_traffic_realenv_3d.png) · [Page](figures/scenes/fls_170k_traffic_realenv.png) · [WebGL](figures/scenes/fls_170k_traffic_realenv.html) |
| [`fls_glints_on_sediment`](#fls_glints_on_sediment) | `fls_300k_cross` (fls, 128 ch, 270–330 kHz) | `free_field` | 1 | free field, 3 scene items | [Geometry](scenarios/fls_glints_on_sediment.png) · [3-D](figures/scenes/fls_glints_on_sediment_3d.png) · [Page](figures/scenes/fls_glints_on_sediment.png) · [WebGL](figures/scenes/fls_glints_on_sediment.html) |
| [`fls_highlight_target_aspect`](#fls_highlight_target_aspect) | `fls_120k_cross` (fls, 128 ch, 110–130 kHz) | `free_field` | 8 | free field, 1 scene item | [Geometry](scenarios/fls_highlight_target_aspect.png) · [3-D](figures/scenes/fls_highlight_target_aspect_3d.png) · [Page](figures/scenes/fls_highlight_target_aspect.png) · [WebGL](figures/scenes/fls_highlight_target_aspect.html) |
| [`fls_120k_quay_multipath`](#fls_120k_quay_multipath) | `fls_120k_cross` (fls, 128 ch, 110–130 kHz) | `image_source` | 6 | depth 12 m, 1 wall, 4 scene items | [Geometry](scenarios/fls_120k_quay_multipath.png) · [3-D](figures/scenes/fls_120k_quay_multipath_3d.png) · [Page](figures/scenes/fls_120k_quay_multipath.png) · [WebGL](figures/scenes/fls_120k_quay_multipath.html) |
| [`pool_fls_p4_2v_walls`](#pool_fls_p4_2v_walls) | `p4_2v` (fls, 64 ch, 1.71–3.73 MHz) | `image_source` | 1 | deep (no bottom), 3 walls, 9 scene items | [Geometry](scenarios/pool_fls_p4_2v_walls.png) · [3-D](figures/scenes/pool_fls_p4_2v_walls_3d.png) · [Page](figures/scenes/pool_fls_p4_2v_walls.png) · [WebGL](figures/scenes/pool_fls_p4_2v_walls.html) |
| [`fls_120k_mesh_shipwreck`](#fls_120k_mesh_shipwreck) | `fls_120k_cross` (fls, 128 ch, 110–130 kHz) | `free_field` | 12 | free field, 4 scene items | [Geometry](scenarios/fls_120k_mesh_shipwreck.png) · [3-D](figures/scenes/fls_120k_mesh_shipwreck_3d.png) · [Page](figures/scenes/fls_120k_mesh_shipwreck.png) · [WebGL](figures/scenes/fls_120k_mesh_shipwreck.html) · [Showcase](figures/mesh_showcase/fls_120k_mesh_shipwreck.png) |
| [`fls_330k_mesh_shipwreck`](#fls_330k_mesh_shipwreck) | `fls_330k_cross` (fls, 128 ch, 315–345 kHz) | `free_field` | 12 | free field, 5 scene items | [Geometry](scenarios/fls_330k_mesh_shipwreck.png) · [3-D](figures/scenes/fls_330k_mesh_shipwreck_3d.png) · [Page](figures/scenes/fls_330k_mesh_shipwreck.png) · [WebGL](figures/scenes/fls_330k_mesh_shipwreck.html) · [Showcase](figures/mesh_showcase/fls_330k_mesh_shipwreck.png) |
| [`fls_400k_mesh_shipwreck`](#fls_400k_mesh_shipwreck) | `fls_400k_cross` (fls, 256 ch, 370–430 kHz) | `free_field` | 12 | free field, 5 scene items | [Geometry](scenarios/fls_400k_mesh_shipwreck.png) · [3-D](figures/scenes/fls_400k_mesh_shipwreck_3d.png) · [Page](figures/scenes/fls_400k_mesh_shipwreck.png) · [WebGL](figures/scenes/fls_400k_mesh_shipwreck.html) · [Showcase](figures/mesh_showcase/fls_400k_mesh_shipwreck.png) |
| [`fls_750k_mesh_harbour_hull`](#fls_750k_mesh_harbour_hull) | `fls_750k_cross` (fls, 64 ch, 650–850 kHz) | `free_field` | 12 | free field, 5 scene items | [Geometry](scenarios/fls_750k_mesh_harbour_hull.png) · [3-D](figures/scenes/fls_750k_mesh_harbour_hull_3d.png) · [Page](figures/scenes/fls_750k_mesh_harbour_hull.png) · [WebGL](figures/scenes/fls_750k_mesh_harbour_hull.html) · [Showcase](figures/mesh_showcase/fls_750k_mesh_harbour_hull.png) |
| [`fls_170k_ship_wake_curtain`](#fls_170k_ship_wake_curtain) | `fls_170k_cross` (fls, 128 ch, 160–180 kHz) | `free_field` | 4 | depth 40 m, crossing wake curtain + 2 buoys | [Geometry](scenarios/fls_170k_ship_wake_curtain.png) · [3-D](figures/scenes/fls_170k_ship_wake_curtain_3d.png) · [Page](figures/scenes/fls_170k_ship_wake_curtain.png) · [WebGL](figures/scenes/fls_170k_ship_wake_curtain.html) |
| [`fls_330k_3d_avoidance`](#fls_330k_3d_avoidance) | `fls_330k_3d` (fls, 1024 ch, 310–350 kHz) | `free_field` | 4 | depth 24 m, surface/midwater/seabed triad | [Geometry](scenarios/fls_330k_3d_avoidance.png) · [3-D](figures/scenes/fls_330k_3d_avoidance_3d.png) · [Page](figures/scenes/fls_330k_3d_avoidance.png) · [WebGL](figures/scenes/fls_330k_3d_avoidance.html) |
| [`fls_120k_thermocline`](#fls_120k_thermocline) | `fls_120k_cross` (fls, 128 ch, 110–130 kHz) | `refracted` | 3 | depth 60 m, illustrative thermocline, 3 spheres | [Geometry](scenarios/fls_120k_thermocline.png) · [3-D](figures/scenes/fls_120k_thermocline_3d.png) · [Page](figures/scenes/fls_120k_thermocline.png) · [WebGL](figures/scenes/fls_120k_thermocline.html) |
| [`fls_120k_thermocline_iso`](#fls_120k_thermocline_iso) | `fls_120k_cross` (fls, 128 ch, 110–130 kHz) | `refracted` | 3 | depth 60 m, isovelocity 1499.443 m/s, 3 spheres | [Geometry](scenarios/fls_120k_thermocline_iso.png) · [3-D](figures/scenes/fls_120k_thermocline_iso_3d.png) · [Page](figures/scenes/fls_120k_thermocline_iso.png) · [WebGL](figures/scenes/fls_120k_thermocline_iso.html) |
| [`fls_120k_thermocline_mesh`](#fls_120k_thermocline_mesh) | `fls_120k_cross` (fls, 128 ch, 110–130 kHz) | `refracted` | 2 | depth 60 m, thermocline, 2 meshes + seabed | [Geometry](scenarios/fls_120k_thermocline_mesh.png) · [3-D](figures/scenes/fls_120k_thermocline_mesh_3d.png) · [Page](figures/scenes/fls_120k_thermocline_mesh.png) · [WebGL](figures/scenes/fls_120k_thermocline_mesh.html) |
| [`fls_120k_thermocline_mesh_iso`](#fls_120k_thermocline_mesh_iso) | `fls_120k_cross` (fls, 128 ch, 110–130 kHz) | `refracted` | 2 | depth 60 m, isovelocity, 2 meshes + seabed | [Geometry](scenarios/fls_120k_thermocline_mesh_iso.png) · [3-D](figures/scenes/fls_120k_thermocline_mesh_iso_3d.png) · [Page](figures/scenes/fls_120k_thermocline_mesh_iso.png) · [WebGL](figures/scenes/fls_120k_thermocline_mesh_iso.html) |
| [`fls_120k_thermocline_obj`](#fls_120k_thermocline_obj) | `fls_120k_cross` (fls, 128 ch, 110–130 kHz) | `refracted` | 2 | depth 60 m, thermocline, OBJ mesh + seabed | [Geometry](scenarios/fls_120k_thermocline_obj.png) · [3-D](figures/scenes/fls_120k_thermocline_obj_3d.png) · [Page](figures/scenes/fls_120k_thermocline_obj.png) · [WebGL](figures/scenes/fls_120k_thermocline_obj.html) |
| [`fls_120k_thermocline_obj_iso`](#fls_120k_thermocline_obj_iso) | `fls_120k_cross` (fls, 128 ch, 110–130 kHz) | `refracted` | 2 | depth 60 m, isovelocity, OBJ mesh + seabed | [Geometry](scenarios/fls_120k_thermocline_obj_iso.png) · [3-D](figures/scenes/fls_120k_thermocline_obj_iso_3d.png) · [Page](figures/scenes/fls_120k_thermocline_obj_iso.png) · [WebGL](figures/scenes/fls_120k_thermocline_obj_iso.html) |
| [`fls_330k_3d_thermocline`](#fls_330k_3d_thermocline) | `fls_330k_3d` (fls, 1024 ch, 310–350 kHz) | `refracted` | 2 | depth 60 m, illustrative thermocline, 3 spheres | [Geometry](scenarios/fls_330k_3d_thermocline.png) · [3-D](figures/scenes/fls_330k_3d_thermocline_3d.png) · [Page](figures/scenes/fls_330k_3d_thermocline.png) · [WebGL](figures/scenes/fls_330k_3d_thermocline.html) |
| [`fls_330k_3d_thermocline_iso`](#fls_330k_3d_thermocline_iso) | `fls_330k_3d` (fls, 1024 ch, 310–350 kHz) | `refracted` | 2 | depth 60 m, isovelocity 1499.443 m/s, 3 spheres | [Geometry](scenarios/fls_330k_3d_thermocline_iso.png) · [3-D](figures/scenes/fls_330k_3d_thermocline_iso_3d.png) · [Page](figures/scenes/fls_330k_3d_thermocline_iso.png) · [WebGL](figures/scenes/fls_330k_3d_thermocline_iso.html) |
| [`fls_120k_transit_line`](#fls_120k_transit_line) | `fls_120k` (fls, 128 ch, 110–130 kHz) | `image_source` | 10 | depth 60 m, 4 scene items | [Geometry](scenarios/fls_120k_transit_line.png) · [3-D](figures/scenes/fls_120k_transit_line_3d.png) · [Page](figures/scenes/fls_120k_transit_line.png) · [WebGL](figures/scenes/fls_120k_transit_line.html) |
| [`fls_120k_cluttered_seabed_line`](#fls_120k_cluttered_seabed_line) | `fls_120k` (fls, 128 ch, 110–130 kHz) | `free_field` | 8 | free field, as `fls_120k_cluttered_seabed` | [Geometry](scenarios/fls_120k_cluttered_seabed_line.png) · [3-D](figures/scenes/fls_120k_cluttered_seabed_line_3d.png) · [Page](figures/scenes/fls_120k_cluttered_seabed_line.png) · [WebGL](figures/scenes/fls_120k_cluttered_seabed_line.html) |
| [`fls_120k_thermocline_line`](#fls_120k_thermocline_line) | `fls_120k` (fls, 128 ch, 110–130 kHz) | `refracted` | 3 | depth 60 m, illustrative thermocline, 3 spheres | [Geometry](scenarios/fls_120k_thermocline_line.png) · [3-D](figures/scenes/fls_120k_thermocline_line_3d.png) · [Page](figures/scenes/fls_120k_thermocline_line.png) · [WebGL](figures/scenes/fls_120k_thermocline_line.html) |
| [`fls_120k_cross_narrow_avoidance`](#fls_120k_cross_narrow_avoidance) | `fls_120k_cross` (fls, 128 ch, 110–130 kHz) | `free_field` | 4 | depth 40 m, 3 points 0.2 m apart in slant range | [Geometry](scenarios/fls_120k_cross_narrow_avoidance.png) · [3-D](figures/scenes/fls_120k_cross_narrow_avoidance_3d.png) · [Page](figures/scenes/fls_120k_cross_narrow_avoidance.png) · [WebGL](figures/scenes/fls_120k_cross_narrow_avoidance.html) |
| [`fls_120k_cross_narrow_thermocline`](#fls_120k_cross_narrow_thermocline) | `fls_120k_cross` (fls, 128 ch, 110–130 kHz) | `refracted` | 4 | depth 60 m, illustrative thermocline, 3 spheres | [Geometry](scenarios/fls_120k_cross_narrow_thermocline.png) · [3-D](figures/scenes/fls_120k_cross_narrow_thermocline_3d.png) · [Page](figures/scenes/fls_120k_cross_narrow_thermocline.png) · [WebGL](figures/scenes/fls_120k_cross_narrow_thermocline.html) |
| [`fls_120k_cross_narrow_thermocline_iso`](#fls_120k_cross_narrow_thermocline_iso) | `fls_120k_cross` (fls, 128 ch, 110–130 kHz) | `refracted` | 4 | depth 60 m, isovelocity 1499.443 m/s, 3 spheres | [Geometry](scenarios/fls_120k_cross_narrow_thermocline_iso.png) · [3-D](figures/scenes/fls_120k_cross_narrow_thermocline_iso_3d.png) · [Page](figures/scenes/fls_120k_cross_narrow_thermocline_iso.png) · [WebGL](figures/scenes/fls_120k_cross_narrow_thermocline_iso.html) |
| [`fls_120k_thermocline_terrace`](#fls_120k_thermocline_terrace) | `fls_120k_cross` (fls, 128 ch, 110–130 kHz) | `refracted` | 3 | depth 60 m, 3 scene items, depth profile, bed relief | [Geometry](scenarios/fls_120k_thermocline_terrace.png) · [3-D](figures/scenes/fls_120k_thermocline_terrace_3d.png) · [Page](figures/scenes/fls_120k_thermocline_terrace.png) · [WebGL](figures/scenes/fls_120k_thermocline_terrace.html) |

### `pool_fls_l12_5d`

Phase 1 pool: far wall, side wall, cinder block, pipe, rope, wires.

- **Sonar:** `l12_5d` (fls, 128 ch, 3.75–6.25 MHz) · **Tier:** `free_field` · **Pings:** 2 · **Scene:** free field, 7 scene items · **Simulated (`scenes/index.json`):** 12 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/pool_fls_l12_5d.html) · [2-D Geometry PNG](scenarios/pool_fls_l12_5d.png) · [3-D Scene & Beam PNG](figures/scenes/pool_fls_l12_5d_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/pool_fls_l12_5d.png) · [Gallery Output PNG](figures/pool_fls_l12_5d.png) · [Gallery GIF](figures/pool_fls_l12_5d.gif)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![pool_fls_l12_5d geometry](scenarios/pool_fls_l12_5d.png)](scenarios/pool_fls_l12_5d.png) | [![pool_fls_l12_5d 3-D scene and beam](figures/scenes/pool_fls_l12_5d_3d.png)](figures/scenes/pool_fls_l12_5d_3d.png) | [![pool_fls_l12_5d 2-D rays and signal](figures/scenes/pool_fls_l12_5d.png)](figures/scenes/pool_fls_l12_5d.png) |

### `pool_fls_p4_2v`

Phase 2 pool or dock, 5 to 10 m: wall, steps, ladder, lane floats.

- **Sonar:** `p4_2v` (fls, 64 ch, 1.71–3.73 MHz) · **Tier:** `free_field` · **Pings:** 1 · **Scene:** free field, 12 scene items · **Simulated (`scenes/index.json`):** 12 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/pool_fls_p4_2v.html) · [2-D Geometry PNG](scenarios/pool_fls_p4_2v.png) · [3-D Scene & Beam PNG](figures/scenes/pool_fls_p4_2v_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/pool_fls_p4_2v.png) · [Gallery Output PNG](figures/pool_fls_p4_2v.png) · [Gallery GIF](figures/pool_fls_p4_2v.gif)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![pool_fls_p4_2v geometry](scenarios/pool_fls_p4_2v.png)](scenarios/pool_fls_p4_2v.png) | [![pool_fls_p4_2v 3-D scene and beam](figures/scenes/pool_fls_p4_2v_3d.png)](figures/scenes/pool_fls_p4_2v_3d.png) | [![pool_fls_p4_2v 2-D rays and signal](figures/scenes/pool_fls_p4_2v.png)](figures/scenes/pool_fls_p4_2v.png) |

### `harbour_fls_750k`

Phase 3 harbour: sandy floor, quay wall, six pilings, mooring block, rocks.

- **Sonar:** `fls_750k_cross` (fls, 64 ch, 650–850 kHz) · **Tier:** `free_field` · **Pings:** 1 · **Scene:** free field, 10 scene items · **Simulated (`scenes/index.json`):** 12 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/harbour_fls_750k.html) · [2-D Geometry PNG](scenarios/harbour_fls_750k.png) · [3-D Scene & Beam PNG](figures/scenes/harbour_fls_750k_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/harbour_fls_750k.png) · [Gallery Output PNG](figures/harbour_fls_750k.png) · [Gallery GIF](figures/harbour_fls_750k.gif)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![harbour_fls_750k geometry](scenarios/harbour_fls_750k.png)](scenarios/harbour_fls_750k.png) | [![harbour_fls_750k 3-D scene and beam](figures/scenes/harbour_fls_750k_3d.png)](figures/scenes/harbour_fls_750k_3d.png) | [![harbour_fls_750k 2-D rays and signal](figures/scenes/harbour_fls_750k.png)](figures/scenes/harbour_fls_750k.png) |

### `seafloor_objects_fls`

A sphere, a box and rocks on a flat seafloor, with shadows.

- **Sonar:** `fls_300k_cross` (fls, 128 ch, 270–330 kHz) · **Tier:** `free_field` · **Pings:** 1 · **Scene:** free field, 4 scene items · **Simulated (`scenes/index.json`):** 6 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/seafloor_objects_fls.html) · [2-D Geometry PNG](scenarios/seafloor_objects_fls.png) · [3-D Scene & Beam PNG](figures/scenes/seafloor_objects_fls_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/seafloor_objects_fls.png) · [Gallery Output PNG](figures/seafloor_objects_fls.png) · [Gallery GIF](figures/seafloor_objects_fls.gif)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![seafloor_objects_fls geometry](scenarios/seafloor_objects_fls.png)](scenarios/seafloor_objects_fls.png) | [![seafloor_objects_fls 3-D scene and beam](figures/scenes/seafloor_objects_fls_3d.png)](figures/scenes/seafloor_objects_fls_3d.png) | [![seafloor_objects_fls 2-D rays and signal](figures/scenes/seafloor_objects_fls.png)](figures/scenes/seafloor_objects_fls.png) |

### `fls_120k_transit`

The 120 kHz design under way at 2 m/s: boat under way, boat at anchor, buoy, pinnacle; reverberation with ownship Doppler; 10 pings.

- **Sonar:** `fls_120k_cross` (fls, 128 ch, 110–130 kHz) · **Tier:** `image_source` · **Pings:** 10 · **Scene:** depth 60 m, 4 scene items · **Simulated (`scenes/index.json`):** 24 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_120k_transit.html) · [2-D Geometry PNG](scenarios/fls_120k_transit.png) · [3-D Scene & Beam PNG](figures/scenes/fls_120k_transit_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_120k_transit.png) · [Gallery Output PNG](figures/fls_120k_transit.png) · [Gallery GIF](figures/fls_120k_transit.gif)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_120k_transit geometry](scenarios/fls_120k_transit.png)](scenarios/fls_120k_transit.png) | [![fls_120k_transit 3-D scene and beam](figures/scenes/fls_120k_transit_3d.png)](figures/scenes/fls_120k_transit_3d.png) | [![fls_120k_transit 2-D rays and signal](figures/scenes/fls_120k_transit.png)](figures/scenes/fls_120k_transit.png) |

### `fls_120k_transit_realenv`

Realistic-environment twin of `fls_120k_transit` (sonar-umqd, 2026-12-08; a new file, the base unchanged): late-summer thermocline (ours, Mackenzie from an illustrative cast), a 4 m sand-wave crest 150 m ahead under bistatic bottom reverberation; `refracted`. Illustrative (ours): no site was measured.

- **Sonar:** `fls_120k_cross` (fls, 128 ch, 110–130 kHz) · **Tier:** `refracted` · **Pings:** 10 · **Scene:** depth 60 m, 4 scene items, depth profile, bed relief · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_120k_transit_realenv.html) · [2-D Geometry PNG](scenarios/fls_120k_transit_realenv.png) · [3-D Scene & Beam PNG](figures/scenes/fls_120k_transit_realenv_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_120k_transit_realenv.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_120k_transit_realenv geometry](scenarios/fls_120k_transit_realenv.png)](scenarios/fls_120k_transit_realenv.png) | [![fls_120k_transit_realenv 3-D scene and beam](figures/scenes/fls_120k_transit_realenv_3d.png)](figures/scenes/fls_120k_transit_realenv_3d.png) | [![fls_120k_transit_realenv 2-D rays and signal](figures/scenes/fls_120k_transit_realenv.png)](figures/scenes/fls_120k_transit_realenv.png) |

### `fls_170k_transit`

The same objects with the 170 kHz design out to 450 m.

- **Sonar:** `fls_170k_cross` (fls, 128 ch, 160–180 kHz) · **Tier:** `image_source` · **Pings:** 10 · **Scene:** depth 60 m, 4 scene items · **Simulated (`scenes/index.json`):** 24 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_170k_transit.html) · [2-D Geometry PNG](scenarios/fls_170k_transit.png) · [3-D Scene & Beam PNG](figures/scenes/fls_170k_transit_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_170k_transit.png) · [Gallery Output PNG](figures/fls_170k_transit.png) · [Gallery GIF](figures/fls_170k_transit.gif)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_170k_transit geometry](scenarios/fls_170k_transit.png)](scenarios/fls_170k_transit.png) | [![fls_170k_transit 3-D scene and beam](figures/scenes/fls_170k_transit_3d.png)](figures/scenes/fls_170k_transit_3d.png) | [![fls_170k_transit 2-D rays and signal](figures/scenes/fls_170k_transit.png)](figures/scenes/fls_170k_transit.png) |

### `fls_330k_transit`

The same with the 330 kHz design out to 300 m. Its surface reverberation is Chapman-Harris at 330 kHz: fitted at 0.4-6.4 kHz, so an extrapolation that no read source covers (`docs/references/CONFORMANCE.md`).

- **Sonar:** `fls_330k_cross` (fls, 128 ch, 315–345 kHz) · **Tier:** `image_source` · **Pings:** 10 · **Scene:** depth 60 m, 4 scene items · **Simulated (`scenes/index.json`):** 24 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_330k_transit.html) · [2-D Geometry PNG](scenarios/fls_330k_transit.png) · [3-D Scene & Beam PNG](figures/scenes/fls_330k_transit_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_330k_transit.png) · [Gallery Output PNG](figures/fls_330k_transit.png) · [Gallery GIF](figures/fls_330k_transit.gif)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_330k_transit geometry](scenarios/fls_330k_transit.png)](scenarios/fls_330k_transit.png) | [![fls_330k_transit 3-D scene and beam](figures/scenes/fls_330k_transit_3d.png)](figures/scenes/fls_330k_transit_3d.png) | [![fls_330k_transit 2-D rays and signal](figures/scenes/fls_330k_transit.png)](figures/scenes/fls_330k_transit.png) |

### `fls_120k_cluttered_seabed`

Boat with keel, propeller and wake over sand, boulders, debris and a pipeline.

- **Sonar:** `fls_120k_cross` (fls, 128 ch, 110–130 kHz) · **Tier:** `free_field` · **Pings:** 8 · **Scene:** depth 40 m, 6 scene items · **Simulated (`scenes/index.json`):** 12 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_120k_cluttered_seabed.html) · [2-D Geometry PNG](scenarios/fls_120k_cluttered_seabed.png) · [3-D Scene & Beam PNG](figures/scenes/fls_120k_cluttered_seabed_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_120k_cluttered_seabed.png) · [Gallery Output PNG](figures/fls_120k_cluttered_seabed.png) · [Gallery GIF](figures/fls_120k_cluttered_seabed.gif)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_120k_cluttered_seabed geometry](scenarios/fls_120k_cluttered_seabed.png)](scenarios/fls_120k_cluttered_seabed.png) | [![fls_120k_cluttered_seabed 3-D scene and beam](figures/scenes/fls_120k_cluttered_seabed_3d.png)](figures/scenes/fls_120k_cluttered_seabed_3d.png) | [![fls_120k_cluttered_seabed 2-D rays and signal](figures/scenes/fls_120k_cluttered_seabed.png)](figures/scenes/fls_120k_cluttered_seabed.png) |

### `fls_120k_rough_surface`

A wind sea of wave facets at 10 m/s, boat with wake, kayak, buoy.

- **Sonar:** `fls_120k_cross` (fls, 128 ch, 110–130 kHz) · **Tier:** `free_field` · **Pings:** 8 · **Scene:** depth 60 m, 4 scene items · **Simulated (`scenes/index.json`):** 12 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_120k_rough_surface.html) · [2-D Geometry PNG](scenarios/fls_120k_rough_surface.png) · [3-D Scene & Beam PNG](figures/scenes/fls_120k_rough_surface_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_120k_rough_surface.png) · [Gallery Output PNG](figures/fls_120k_rough_surface.png) · [Gallery GIF](figures/fls_120k_rough_surface.gif)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_120k_rough_surface geometry](scenarios/fls_120k_rough_surface.png)](scenarios/fls_120k_rough_surface.png) | [![fls_120k_rough_surface 3-D scene and beam](figures/scenes/fls_120k_rough_surface_3d.png)](figures/scenes/fls_120k_rough_surface_3d.png) | [![fls_120k_rough_surface 2-D rays and signal](figures/scenes/fls_120k_rough_surface.png)](figures/scenes/fls_120k_rough_surface.png) |

### `fls_170k_traffic`

Three boats: closing, crossing, at anchor. Its thinned test form carries the loosened anchored-boat limit (D-121).

- **Sonar:** `fls_170k_cross` (fls, 128 ch, 160–180 kHz) · **Tier:** `image_source` · **Pings:** 8 · **Scene:** depth 60 m, 3 scene items · **Simulated (`scenes/index.json`):** 36 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_170k_traffic.html) · [2-D Geometry PNG](scenarios/fls_170k_traffic.png) · [3-D Scene & Beam PNG](figures/scenes/fls_170k_traffic_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_170k_traffic.png) · [Gallery Output PNG](figures/fls_170k_traffic.png) · [Gallery GIF](figures/fls_170k_traffic.gif)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_170k_traffic geometry](scenarios/fls_170k_traffic.png)](scenarios/fls_170k_traffic.png) | [![fls_170k_traffic 3-D scene and beam](figures/scenes/fls_170k_traffic_3d.png)](figures/scenes/fls_170k_traffic_3d.png) | [![fls_170k_traffic 2-D rays and signal](figures/scenes/fls_170k_traffic.png)](figures/scenes/fls_170k_traffic.png) |

### `fls_170k_traffic_realenv`

Realistic-environment twin of `fls_170k_traffic` (sonar-umqd, 2026-12-08; a new file, the base unchanged): winter mixed water (ours, 1488.0 to 1489.0 m/s), a bed shoaling 1 % ahead under bistatic bottom reverberation; `refracted`. Illustrative (ours): no site was measured.

- **Sonar:** `fls_170k_cross` (fls, 128 ch, 160–180 kHz) · **Tier:** `refracted` · **Pings:** 8 · **Scene:** depth 60 m, 3 scene items, depth profile, bed relief · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_170k_traffic_realenv.html) · [2-D Geometry PNG](scenarios/fls_170k_traffic_realenv.png) · [3-D Scene & Beam PNG](figures/scenes/fls_170k_traffic_realenv_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_170k_traffic_realenv.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_170k_traffic_realenv geometry](scenarios/fls_170k_traffic_realenv.png)](scenarios/fls_170k_traffic_realenv.png) | [![fls_170k_traffic_realenv 3-D scene and beam](figures/scenes/fls_170k_traffic_realenv_3d.png)](figures/scenes/fls_170k_traffic_realenv_3d.png) | [![fls_170k_traffic_realenv 2-D rays and signal](figures/scenes/fls_170k_traffic_realenv.png)](figures/scenes/fls_170k_traffic_realenv.png) |

### `fls_glints_on_sediment`

A smooth sphere and cylinder that glint, on a seabed whose scatterers follow the bottom scattering model.

- **Sonar:** `fls_300k_cross` (fls, 128 ch, 270–330 kHz) · **Tier:** `free_field` · **Pings:** 1 · **Scene:** free field, 3 scene items · **Simulated (`scenes/index.json`):** 12 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_glints_on_sediment.html) · [2-D Geometry PNG](scenarios/fls_glints_on_sediment.png) · [3-D Scene & Beam PNG](figures/scenes/fls_glints_on_sediment_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_glints_on_sediment.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_glints_on_sediment geometry](scenarios/fls_glints_on_sediment.png)](scenarios/fls_glints_on_sediment.png) | [![fls_glints_on_sediment 3-D scene and beam](figures/scenes/fls_glints_on_sediment_3d.png)](figures/scenes/fls_glints_on_sediment_3d.png) | [![fls_glints_on_sediment 2-D rays and signal](figures/scenes/fls_glints_on_sediment.png)](figures/scenes/fls_glints_on_sediment.png) |

### `fls_highlight_target_aspect`

A five-highlight target crossing ahead while turning, strength against aspect from an illustrative table.

- **Sonar:** `fls_120k_cross` (fls, 128 ch, 110–130 kHz) · **Tier:** `free_field` · **Pings:** 8 · **Scene:** free field, 1 scene item · **Simulated (`scenes/index.json`):** 10 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_highlight_target_aspect.html) · [2-D Geometry PNG](scenarios/fls_highlight_target_aspect.png) · [3-D Scene & Beam PNG](figures/scenes/fls_highlight_target_aspect_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_highlight_target_aspect.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_highlight_target_aspect geometry](scenarios/fls_highlight_target_aspect.png)](scenarios/fls_highlight_target_aspect.png) | [![fls_highlight_target_aspect 3-D scene and beam](figures/scenes/fls_highlight_target_aspect_3d.png)](figures/scenes/fls_highlight_target_aspect_3d.png) | [![fls_highlight_target_aspect 2-D rays and signal](figures/scenes/fls_highlight_target_aspect.png)](figures/scenes/fls_highlight_target_aspect.png) |

### `fls_120k_quay_multipath`

The 120 kHz design along a quay wall over a bed sloping 5 degrees across the look direction (image sources off the wall and the tilted bed, `sonar-0nsi`): a moored sphere and its ghosts, a block on the bed; truth entries for the ghosts.

- **Sonar:** `fls_120k_cross` (fls, 128 ch, 110–130 kHz) · **Tier:** `image_source` · **Pings:** 6 · **Scene:** depth 12 m, 1 wall, 4 scene items · **Simulated (`scenes/index.json`):** 38 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_120k_quay_multipath.html) · [2-D Geometry PNG](scenarios/fls_120k_quay_multipath.png) · [3-D Scene & Beam PNG](figures/scenes/fls_120k_quay_multipath_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_120k_quay_multipath.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_120k_quay_multipath geometry](scenarios/fls_120k_quay_multipath.png)](scenarios/fls_120k_quay_multipath.png) | [![fls_120k_quay_multipath 3-D scene and beam](figures/scenes/fls_120k_quay_multipath_3d.png)](figures/scenes/fls_120k_quay_multipath_3d.png) | [![fls_120k_quay_multipath 2-D rays and signal](figures/scenes/fls_120k_quay_multipath.png)](figures/scenes/fls_120k_quay_multipath.png) |

### `pool_fls_p4_2v_walls`

The P4-2v in a 4 m pool lane whose side and far walls are mirrors (`sonar-0nsi`): ghost floats in the side walls; truth entries for them.

- **Sonar:** `p4_2v` (fls, 64 ch, 1.71–3.73 MHz) · **Tier:** `image_source` · **Pings:** 1 · **Scene:** deep (no bottom), 3 walls, 9 scene items · **Simulated (`scenes/index.json`):** 48 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/pool_fls_p4_2v_walls.html) · [2-D Geometry PNG](scenarios/pool_fls_p4_2v_walls.png) · [3-D Scene & Beam PNG](figures/scenes/pool_fls_p4_2v_walls_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/pool_fls_p4_2v_walls.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![pool_fls_p4_2v_walls geometry](scenarios/pool_fls_p4_2v_walls.png)](scenarios/pool_fls_p4_2v_walls.png) | [![pool_fls_p4_2v_walls 3-D scene and beam](figures/scenes/pool_fls_p4_2v_walls_3d.png)](figures/scenes/pool_fls_p4_2v_walls_3d.png) | [![pool_fls_p4_2v_walls 2-D rays and signal](figures/scenes/pool_fls_p4_2v_walls.png)](figures/scenes/pool_fls_p4_2v_walls.png) |

### `fls_120k_mesh_shipwreck`

120 kHz long-range FLS (`fls_120k`, 128 ch, 20 kHz BW, 3.75 cm range res, 0.83° beam) approaching an 18 m × 4.5 m × 3.0 m faceted `ship_hull` (`sbr_bounces: 2`, `cast_shadow: true`) and two proud `manta_mine`s from ~95 m down to ~56 m over 12 pings at 14 m altitude (D-303; `ours`).

- **Sonar:** `fls_120k_cross` (fls, 128 ch, 110–130 kHz) · **Tier:** `free_field` · **Pings:** 12 · **Scene:** free field, 4 scene items (240,558 scatterers) · **Simulated (`scenes/index.json`):** 12 eigenrays · **CUDA showcase (`a10g-large`, job `6b10aaf52568543f63de1ad7`):** close-in peak `+71.2 dB` re sunlit seabed, `13` confirmed `LiveChain` tracks (`deploy/fls_120k.yaml`), `0` warnings
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_120k_mesh_shipwreck.html) · [2-D Geometry PNG](scenarios/fls_120k_mesh_shipwreck.png) · [3-D Scene & Beam PNG](figures/scenes/fls_120k_mesh_shipwreck_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_120k_mesh_shipwreck.png) · [CUDA FLS Showcase PNG](figures/mesh_showcase/fls_120k_mesh_shipwreck.png) · [Multi-Band FLS Comparison PNG](figures/mesh_showcase/fls_multiband_mesh_comparison.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_120k_mesh_shipwreck geometry](scenarios/fls_120k_mesh_shipwreck.png)](scenarios/fls_120k_mesh_shipwreck.png) | [![fls_120k_mesh_shipwreck 3-D scene and beam](figures/scenes/fls_120k_mesh_shipwreck_3d.png)](figures/scenes/fls_120k_mesh_shipwreck_3d.png) | [![fls_120k_mesh_shipwreck 2-D rays and signal](figures/scenes/fls_120k_mesh_shipwreck.png)](figures/scenes/fls_120k_mesh_shipwreck.png) |

### `fls_330k_mesh_shipwreck`

330 kHz medium-range FLS (`fls_330k`, 128 ch, 30 kHz BW, 2.50 cm range res, 0.92° beam) approaching the 18 m faceted `ship_hull`, two proud `manta_mine`s, and a 90° `dihedral` corner reflector from ~65 m down to ~38 m over 12 pings at 10 m altitude (D-303; `ours`).

- **Sonar:** `fls_330k_cross` (fls, 128 ch, 315–345 kHz) · **Tier:** `free_field` · **Pings:** 12 · **Scene:** free field, 5 scene items (250,006 scatterers) · **Simulated (`scenes/index.json`):** 12 eigenrays · **CUDA showcase (`a10g-large`, job `6b10aaf52568543f63de1ad7`):** close-in peak `+76.8 dB` re sunlit seabed, `10` confirmed `LiveChain` tracks (`deploy/fls_330k.yaml`), `0` warnings
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_330k_mesh_shipwreck.html) · [2-D Geometry PNG](scenarios/fls_330k_mesh_shipwreck.png) · [3-D Scene & Beam PNG](figures/scenes/fls_330k_mesh_shipwreck_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_330k_mesh_shipwreck.png) · [CUDA FLS Showcase PNG](figures/mesh_showcase/fls_330k_mesh_shipwreck.png) · [Multi-Band FLS Comparison PNG](figures/mesh_showcase/fls_multiband_mesh_comparison.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_330k_mesh_shipwreck geometry](scenarios/fls_330k_mesh_shipwreck.png)](scenarios/fls_330k_mesh_shipwreck.png) | [![fls_330k_mesh_shipwreck 3-D scene and beam](figures/scenes/fls_330k_mesh_shipwreck_3d.png)](figures/scenes/fls_330k_mesh_shipwreck_3d.png) | [![fls_330k_mesh_shipwreck 2-D rays and signal](figures/scenes/fls_330k_mesh_shipwreck.png)](figures/scenes/fls_330k_mesh_shipwreck.png) |

### `fls_400k_mesh_shipwreck`

400 kHz 256-element multibeam inspection FLS (`fls_400k`, 256 ch, 60 kHz BW, 1.25 cm range res, 0.43° beam) approaching the 18 m faceted `ship_hull`, two proud `manta_mine`s, and a 3-bounce `trihedral` calibration marker from ~50 m down to ~28 m over 12 pings at 8 m altitude (D-303; `ours`).

- **Sonar:** `fls_400k_cross` (fls, 256 ch, 370–430 kHz) · **Tier:** `free_field` · **Pings:** 12 · **Scene:** free field, 5 scene items (294,078 scatterers) · **Simulated (`scenes/index.json`):** 12 eigenrays · **CUDA showcase (`a10g-large`, job `6b10aaf52568543f63de1ad7`):** close-in peak `+83.3 dB` re sunlit seabed, `92` confirmed `LiveChain` tracks (`deploy/fls_400k.yaml`), `0` warnings
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_400k_mesh_shipwreck.html) · [2-D Geometry PNG](scenarios/fls_400k_mesh_shipwreck.png) · [3-D Scene & Beam PNG](figures/scenes/fls_400k_mesh_shipwreck_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_400k_mesh_shipwreck.png) · [CUDA FLS Showcase PNG](figures/mesh_showcase/fls_400k_mesh_shipwreck.png) · [Multi-Band FLS Comparison PNG](figures/mesh_showcase/fls_multiband_mesh_comparison.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_400k_mesh_shipwreck geometry](scenarios/fls_400k_mesh_shipwreck.png)](scenarios/fls_400k_mesh_shipwreck.png) | [![fls_400k_mesh_shipwreck 3-D scene and beam](figures/scenes/fls_400k_mesh_shipwreck_3d.png)](figures/scenes/fls_400k_mesh_shipwreck_3d.png) | [![fls_400k_mesh_shipwreck 2-D rays and signal](figures/scenes/fls_400k_mesh_shipwreck.png)](figures/scenes/fls_400k_mesh_shipwreck.png) |

### `fls_750k_mesh_harbour_hull`

750 kHz harbour inspection FLS (`fls_750k`, 64 ch, 200 kHz BW, 0.375 cm range res, 1.60° beam) approaching (~28 m down to ~16 m over 12 pings at 4 m altitude) a 14 m × 3.6 m × 2.2 m faceted `ship_hull` (`sbr_bounces: 2`, `cast_shadow: true`) beside a 90° `dihedral` harbour quay corner (`sbr_bounces: 2`) and two harbour pilings on high-density harbour mud (D-303; `ours`).

- **Sonar:** `fls_750k_cross` (fls, 64 ch, 650–850 kHz) · **Tier:** `free_field` · **Pings:** 12 · **Scene:** free field, 5 scene items (288,070 scatterers) · **Simulated (`scenes/index.json`):** 12 eigenrays · **CUDA showcase (`a10g-large`, job `6b10aaf52568543f63de1ad7`):** mid-approach peak `+74.8 dB`, close-in `+57.4 dB`, `39` confirmed `LiveChain` tracks (`deploy/fls_750k.yaml`), `0` warnings
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_750k_mesh_harbour_hull.html) · [2-D Geometry PNG](scenarios/fls_750k_mesh_harbour_hull.png) · [3-D Scene & Beam PNG](figures/scenes/fls_750k_mesh_harbour_hull_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_750k_mesh_harbour_hull.png) · [CUDA FLS Showcase PNG](figures/mesh_showcase/fls_750k_mesh_harbour_hull.png) · [Multi-Band FLS Comparison PNG](figures/mesh_showcase/fls_multiband_mesh_comparison.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_750k_mesh_harbour_hull geometry](scenarios/fls_750k_mesh_harbour_hull.png)](scenarios/fls_750k_mesh_harbour_hull.png) | [![fls_750k_mesh_harbour_hull 3-D scene and beam](figures/scenes/fls_750k_mesh_harbour_hull_3d.png)](figures/scenes/fls_750k_mesh_harbour_hull_3d.png) | [![fls_750k_mesh_harbour_hull 2-D rays and signal](figures/scenes/fls_750k_mesh_harbour_hull.png)](figures/scenes/fls_750k_mesh_harbour_hull.png) |

### `fls_170k_ship_wake_curtain`

170 kHz forward-looking sonar encountering a crossing vessel trailing a 3-D aerated microbubble `ShipWake` (`Hall 1989` / `Trevorrow et al. 1994` / `Medwin & Clay 1998`): volumetric wake backscatter plus `60.6 dB` two-way excess bubble wake-curtain attenuation on a target behind the wake (D-308; `ours`).

- **Sonar:** `fls_170k_cross` (fls, 128 ch, 160–180 kHz) · **Tier:** `free_field` · **Pings:** 4 · **Scene:** depth 40 m, crossing vessel + `ShipWake` + shadowed & clear reference targets
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_170k_ship_wake_curtain.html) · [2-D Geometry PNG](scenarios/fls_170k_ship_wake_curtain.png) · [3-D Scene & Beam PNG](figures/scenes/fls_170k_ship_wake_curtain_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_170k_ship_wake_curtain.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_170k_ship_wake_curtain geometry](scenarios/fls_170k_ship_wake_curtain.png)](scenarios/fls_170k_ship_wake_curtain.png) | [![fls_170k_ship_wake_curtain 3-D scene and beam](figures/scenes/fls_170k_ship_wake_curtain_3d.png)](figures/scenes/fls_170k_ship_wake_curtain_3d.png) | [![fls_170k_ship_wake_curtain 2-D rays and signal](figures/scenes/fls_170k_ship_wake_curtain.png)](figures/scenes/fls_170k_ship_wake_curtain.png) |

### `fls_330k_3d_avoidance`

Steerable-elevation 3-D forward-looking sonar (`fls_330k_3d`, `16 × 64` = `1024 ch`, `2.20 mm` pitch) approaching three co-bearing (`0°`), equal-slant-range (`~45 m`) obstacles — a moving surface craft (`z = 0.5 m`), a mid-water mine (`z = 12.0 m`), and a proud seabed boulder (`z = 23.5 m`) — disambiguating all three vertically while removing `+h^2/2R` slant-range bias (D-304, `sonar-m1r`; `ours`).

- **Sonar:** `fls_330k_3d` (fls, 1024 ch, 310–350 kHz) · **Tier:** `free_field` · **Pings:** 4 · **Scene:** depth 24 m, 3 co-bearing vertical triad targets
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_330k_3d_avoidance.html) · [2-D Geometry PNG](scenarios/fls_330k_3d_avoidance.png) · [3-D Scene & Beam PNG](figures/scenes/fls_330k_3d_avoidance_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_330k_3d_avoidance.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_330k_3d_avoidance geometry](scenarios/fls_330k_3d_avoidance.png)](scenarios/fls_330k_3d_avoidance.png) | [![fls_330k_3d_avoidance 3-D scene and beam](figures/scenes/fls_330k_3d_avoidance_3d.png)](figures/scenes/fls_330k_3d_avoidance_3d.png) | [![fls_330k_3d_avoidance 2-D rays and signal](figures/scenes/fls_330k_3d_avoidance.png)](figures/scenes/fls_330k_3d_avoidance.png) |

### `fls_120k_thermocline`

120 kHz FLS at 24 m in the base of an illustrative thermocline (ours; `sonar-xp9i`): spheres below it, above it and at its own depth in the shadow zone beyond 183 m (no direct path; Bellhop agrees); curved paths by the `refracted` tier (both simulator engines).

- **Sonar:** `fls_120k_cross` (fls, 128 ch, 110–130 kHz) · **Tier:** `refracted` · **Pings:** 3 · **Scene:** depth 60 m, illustrative thermocline, 3 spheres
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_120k_thermocline.html) · [2-D Geometry PNG](scenarios/fls_120k_thermocline.png) · [3-D Scene & Beam PNG](figures/scenes/fls_120k_thermocline_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_120k_thermocline.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_120k_thermocline geometry](scenarios/fls_120k_thermocline.png)](scenarios/fls_120k_thermocline.png) | [![fls_120k_thermocline 3-D scene and beam](figures/scenes/fls_120k_thermocline_3d.png)](figures/scenes/fls_120k_thermocline_3d.png) | [![fls_120k_thermocline 2-D rays and signal](figures/scenes/fls_120k_thermocline.png)](figures/scenes/fls_120k_thermocline.png) |

### `fls_120k_thermocline_iso`

Isovelocity twin of `fls_120k_thermocline` (the speed at its sonar everywhere).

- **Sonar:** `fls_120k_cross` (fls, 128 ch, 110–130 kHz) · **Tier:** `refracted` · **Pings:** 3 · **Scene:** depth 60 m, isovelocity 1499.443 m/s, 3 spheres
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_120k_thermocline_iso.html) · [2-D Geometry PNG](scenarios/fls_120k_thermocline_iso.png) · [3-D Scene & Beam PNG](figures/scenes/fls_120k_thermocline_iso_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_120k_thermocline_iso.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_120k_thermocline_iso geometry](scenarios/fls_120k_thermocline_iso.png)](scenarios/fls_120k_thermocline_iso.png) | [![fls_120k_thermocline_iso 3-D scene and beam](figures/scenes/fls_120k_thermocline_iso_3d.png)](figures/scenes/fls_120k_thermocline_iso_3d.png) | [![fls_120k_thermocline_iso 2-D rays and signal](figures/scenes/fls_120k_thermocline_iso.png)](figures/scenes/fls_120k_thermocline_iso.png) |

### `fls_120k_thermocline_mesh`

The thermocline water with a Manta-shaped mine on the bed and a drifting box (Kirchhoff PO, 2-bounce SBR, MeshBVH shadows on the bed walked along the curved paths; `sonar-xp9i`).

- **Sonar:** `fls_120k_cross` (fls, 128 ch, 110–130 kHz) · **Tier:** `refracted` · **Pings:** 2 · **Scene:** depth 60 m, thermocline, 2 meshes + seabed
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_120k_thermocline_mesh.html) · [2-D Geometry PNG](scenarios/fls_120k_thermocline_mesh.png) · [3-D Scene & Beam PNG](figures/scenes/fls_120k_thermocline_mesh_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_120k_thermocline_mesh.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_120k_thermocline_mesh geometry](scenarios/fls_120k_thermocline_mesh.png)](scenarios/fls_120k_thermocline_mesh.png) | [![fls_120k_thermocline_mesh 3-D scene and beam](figures/scenes/fls_120k_thermocline_mesh_3d.png)](figures/scenes/fls_120k_thermocline_mesh_3d.png) | [![fls_120k_thermocline_mesh 2-D rays and signal](figures/scenes/fls_120k_thermocline_mesh.png)](figures/scenes/fls_120k_thermocline_mesh.png) |

### `fls_120k_thermocline_mesh_iso`

Isovelocity twin of `fls_120k_thermocline_mesh`.

- **Sonar:** `fls_120k_cross` (fls, 128 ch, 110–130 kHz) · **Tier:** `refracted` · **Pings:** 2 · **Scene:** depth 60 m, isovelocity, 2 meshes + seabed
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_120k_thermocline_mesh_iso.html) · [2-D Geometry PNG](scenarios/fls_120k_thermocline_mesh_iso.png) · [3-D Scene & Beam PNG](figures/scenes/fls_120k_thermocline_mesh_iso_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_120k_thermocline_mesh_iso.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_120k_thermocline_mesh_iso geometry](scenarios/fls_120k_thermocline_mesh_iso.png)](scenarios/fls_120k_thermocline_mesh_iso.png) | [![fls_120k_thermocline_mesh_iso 3-D scene and beam](figures/scenes/fls_120k_thermocline_mesh_iso_3d.png)](figures/scenes/fls_120k_thermocline_mesh_iso_3d.png) | [![fls_120k_thermocline_mesh_iso 2-D rays and signal](figures/scenes/fls_120k_thermocline_mesh_iso.png)](figures/scenes/fls_120k_thermocline_mesh_iso.png) |

### `fls_120k_thermocline_obj`

The thermocline water with a mesh read from a Wavefront file, `configs/meshes/finned_cylinder.obj` (1464 triangles, ours; the loader reads vertices and faces only), hanging at 40 m, its shadow on the bed (`sonar-xp9i`; the owner's addition).

- **Sonar:** `fls_120k_cross` (fls, 128 ch, 110–130 kHz) · **Tier:** `refracted` · **Pings:** 2 · **Scene:** depth 60 m, thermocline, OBJ mesh + seabed
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_120k_thermocline_obj.html) · [2-D Geometry PNG](scenarios/fls_120k_thermocline_obj.png) · [3-D Scene & Beam PNG](figures/scenes/fls_120k_thermocline_obj_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_120k_thermocline_obj.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_120k_thermocline_obj geometry](scenarios/fls_120k_thermocline_obj.png)](scenarios/fls_120k_thermocline_obj.png) | [![fls_120k_thermocline_obj 3-D scene and beam](figures/scenes/fls_120k_thermocline_obj_3d.png)](figures/scenes/fls_120k_thermocline_obj_3d.png) | [![fls_120k_thermocline_obj 2-D rays and signal](figures/scenes/fls_120k_thermocline_obj.png)](figures/scenes/fls_120k_thermocline_obj.png) |

### `fls_120k_thermocline_obj_iso`

Isovelocity twin of `fls_120k_thermocline_obj`.

- **Sonar:** `fls_120k_cross` (fls, 128 ch, 110–130 kHz) · **Tier:** `refracted` · **Pings:** 2 · **Scene:** depth 60 m, isovelocity, OBJ mesh + seabed
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_120k_thermocline_obj_iso.html) · [2-D Geometry PNG](scenarios/fls_120k_thermocline_obj_iso.png) · [3-D Scene & Beam PNG](figures/scenes/fls_120k_thermocline_obj_iso_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_120k_thermocline_obj_iso.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_120k_thermocline_obj_iso geometry](scenarios/fls_120k_thermocline_obj_iso.png)](scenarios/fls_120k_thermocline_obj_iso.png) | [![fls_120k_thermocline_obj_iso 3-D scene and beam](figures/scenes/fls_120k_thermocline_obj_iso_3d.png)](figures/scenes/fls_120k_thermocline_obj_iso_3d.png) | [![fls_120k_thermocline_obj_iso 2-D rays and signal](figures/scenes/fls_120k_thermocline_obj_iso.png)](figures/scenes/fls_120k_thermocline_obj_iso.png) |

### `fls_330k_3d_thermocline`

The 16 × 64 elevation-measuring FLS (`fls_330k_3d`) at 24 m in the base of `fls_120k_thermocline`'s illustrative thermocline (ours; `sonar-cto5`): spheres below it (45 m, 100 m ahead), above it (8 m, 80 m) and in it (21 m, 110 m); curved paths by the `refracted` tier. With elevation measured, the imaging correction needs no assumed depth (`docs/tasks/FLS_REFRACTION.md`).

- **Sonar:** `fls_330k_3d` (fls, 1024 ch, 310–350 kHz) · **Tier:** `refracted` · **Pings:** 2 · **Scene:** depth 60 m, illustrative thermocline, 3 spheres
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_330k_3d_thermocline.html) · [2-D Geometry PNG](scenarios/fls_330k_3d_thermocline.png) · [3-D Scene & Beam PNG](figures/scenes/fls_330k_3d_thermocline_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_330k_3d_thermocline.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_330k_3d_thermocline geometry](scenarios/fls_330k_3d_thermocline.png)](scenarios/fls_330k_3d_thermocline.png) | [![fls_330k_3d_thermocline 3-D scene and beam](figures/scenes/fls_330k_3d_thermocline_3d.png)](figures/scenes/fls_330k_3d_thermocline_3d.png) | [![fls_330k_3d_thermocline 2-D rays and signal](figures/scenes/fls_330k_3d_thermocline.png)](figures/scenes/fls_330k_3d_thermocline.png) |

### `fls_330k_3d_thermocline_iso`

Isovelocity twin of `fls_330k_3d_thermocline` (the speed at its sonar everywhere).

- **Sonar:** `fls_330k_3d` (fls, 1024 ch, 310–350 kHz) · **Tier:** `refracted` · **Pings:** 2 · **Scene:** depth 60 m, isovelocity 1499.443 m/s, 3 spheres
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_330k_3d_thermocline_iso.html) · [2-D Geometry PNG](scenarios/fls_330k_3d_thermocline_iso.png) · [3-D Scene & Beam PNG](figures/scenes/fls_330k_3d_thermocline_iso_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_330k_3d_thermocline_iso.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_330k_3d_thermocline_iso geometry](scenarios/fls_330k_3d_thermocline_iso.png)](scenarios/fls_330k_3d_thermocline_iso.png) | [![fls_330k_3d_thermocline_iso 3-D scene and beam](figures/scenes/fls_330k_3d_thermocline_iso_3d.png)](figures/scenes/fls_330k_3d_thermocline_iso_3d.png) | [![fls_330k_3d_thermocline_iso 2-D rays and signal](figures/scenes/fls_330k_3d_thermocline_iso.png)](figures/scenes/fls_330k_3d_thermocline_iso.png) |

### `fls_120k_transit_line`

Line-array twin of `fls_120k_transit` (`sonar-v3at`): the same scene on `fls_120k`, the horizontal receive line with one projector, as before the scenes moved to the Mills cross; the cross's default beam makes the same records.

- **Sonar:** `fls_120k` (fls, 128 ch, 110–130 kHz) · **Tier:** `image_source` · **Pings:** 10 · **Scene:** depth 60 m, 4 scene items
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_120k_transit_line.html) · [2-D Geometry PNG](scenarios/fls_120k_transit_line.png) · [3-D Scene & Beam PNG](figures/scenes/fls_120k_transit_line_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_120k_transit_line.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_120k_transit_line geometry](scenarios/fls_120k_transit_line.png)](scenarios/fls_120k_transit_line.png) | [![fls_120k_transit_line 3-D scene and beam](figures/scenes/fls_120k_transit_line_3d.png)](figures/scenes/fls_120k_transit_line_3d.png) | [![fls_120k_transit_line 2-D rays and signal](figures/scenes/fls_120k_transit_line.png)](figures/scenes/fls_120k_transit_line.png) |

### `fls_120k_cluttered_seabed_line`

Line-array twin of `fls_120k_cluttered_seabed` (`sonar-v3at`).

- **Sonar:** `fls_120k` (fls, 128 ch, 110–130 kHz) · **Tier:** `free_field` · **Pings:** 8 · **Scene:** free field, as `fls_120k_cluttered_seabed`
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_120k_cluttered_seabed_line.html) · [2-D Geometry PNG](scenarios/fls_120k_cluttered_seabed_line.png) · [3-D Scene & Beam PNG](figures/scenes/fls_120k_cluttered_seabed_line_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_120k_cluttered_seabed_line.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_120k_cluttered_seabed_line geometry](scenarios/fls_120k_cluttered_seabed_line.png)](scenarios/fls_120k_cluttered_seabed_line.png) | [![fls_120k_cluttered_seabed_line 3-D scene and beam](figures/scenes/fls_120k_cluttered_seabed_line_3d.png)](figures/scenes/fls_120k_cluttered_seabed_line_3d.png) | [![fls_120k_cluttered_seabed_line 2-D rays and signal](figures/scenes/fls_120k_cluttered_seabed_line.png)](figures/scenes/fls_120k_cluttered_seabed_line.png) |

### `fls_120k_thermocline_line`

Line-array twin of `fls_120k_thermocline` (`sonar-v3at`).

- **Sonar:** `fls_120k` (fls, 128 ch, 110–130 kHz) · **Tier:** `refracted` · **Pings:** 3 · **Scene:** depth 60 m, illustrative thermocline, 3 spheres
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_120k_thermocline_line.html) · [2-D Geometry PNG](scenarios/fls_120k_thermocline_line.png) · [3-D Scene & Beam PNG](figures/scenes/fls_120k_thermocline_line_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_120k_thermocline_line.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_120k_thermocline_line geometry](scenarios/fls_120k_thermocline_line.png)](scenarios/fls_120k_thermocline_line.png) | [![fls_120k_thermocline_line 3-D scene and beam](figures/scenes/fls_120k_thermocline_line_3d.png)](figures/scenes/fls_120k_thermocline_line_3d.png) | [![fls_120k_thermocline_line 2-D rays and signal](figures/scenes/fls_120k_thermocline_line.png)](figures/scenes/fls_120k_thermocline_line.png) |

### `fls_120k_cross_narrow_avoidance`

Narrow mode of the Mills cross (`sonar-v3at`, opt-in): the whole transmit line's 5° beam steered −7.5, −2.5, +2.5, +7.5° across four pings; three obstacles dead ahead, 0.2 m apart in slant range, at 7.5° up, level and 7.5° down, which the receive line alone puts in one 0.48 m chain cell; `recon/mills_cross.py` gives each its elevation.

- **Sonar:** `fls_120k_cross` (fls, 128 ch, 110–130 kHz) · **Tier:** `free_field` · **Pings:** 4 · **Scene:** depth 40 m, 3 points 0.2 m apart in slant range
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_120k_cross_narrow_avoidance.html) · [2-D Geometry PNG](scenarios/fls_120k_cross_narrow_avoidance.png) · [3-D Scene & Beam PNG](figures/scenes/fls_120k_cross_narrow_avoidance_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_120k_cross_narrow_avoidance.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_120k_cross_narrow_avoidance geometry](scenarios/fls_120k_cross_narrow_avoidance.png)](scenarios/fls_120k_cross_narrow_avoidance.png) | [![fls_120k_cross_narrow_avoidance 3-D scene and beam](figures/scenes/fls_120k_cross_narrow_avoidance_3d.png)](figures/scenes/fls_120k_cross_narrow_avoidance_3d.png) | [![fls_120k_cross_narrow_avoidance 2-D rays and signal](figures/scenes/fls_120k_cross_narrow_avoidance.png)](figures/scenes/fls_120k_cross_narrow_avoidance.png) |

### `fls_120k_cross_narrow_thermocline`

Narrow mode on `fls_120k_thermocline` (`sonar-v3at`): one steer cycle; the measured elevation gives the profile correction a depth (`tools/fls_refraction_study.py narrow`).

- **Sonar:** `fls_120k_cross` (fls, 128 ch, 110–130 kHz) · **Tier:** `refracted` · **Pings:** 4 · **Scene:** depth 60 m, illustrative thermocline, 3 spheres
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_120k_cross_narrow_thermocline.html) · [2-D Geometry PNG](scenarios/fls_120k_cross_narrow_thermocline.png) · [3-D Scene & Beam PNG](figures/scenes/fls_120k_cross_narrow_thermocline_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_120k_cross_narrow_thermocline.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_120k_cross_narrow_thermocline geometry](scenarios/fls_120k_cross_narrow_thermocline.png)](scenarios/fls_120k_cross_narrow_thermocline.png) | [![fls_120k_cross_narrow_thermocline 3-D scene and beam](figures/scenes/fls_120k_cross_narrow_thermocline_3d.png)](figures/scenes/fls_120k_cross_narrow_thermocline_3d.png) | [![fls_120k_cross_narrow_thermocline 2-D rays and signal](figures/scenes/fls_120k_cross_narrow_thermocline.png)](figures/scenes/fls_120k_cross_narrow_thermocline.png) |

### `fls_120k_cross_narrow_thermocline_iso`

Isovelocity twin of `fls_120k_cross_narrow_thermocline`.

- **Sonar:** `fls_120k_cross` (fls, 128 ch, 110–130 kHz) · **Tier:** `refracted` · **Pings:** 4 · **Scene:** depth 60 m, isovelocity 1499.443 m/s, 3 spheres
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_120k_cross_narrow_thermocline_iso.html) · [2-D Geometry PNG](scenarios/fls_120k_cross_narrow_thermocline_iso.png) · [3-D Scene & Beam PNG](figures/scenes/fls_120k_cross_narrow_thermocline_iso_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_120k_cross_narrow_thermocline_iso.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_120k_cross_narrow_thermocline_iso geometry](scenarios/fls_120k_cross_narrow_thermocline_iso.png)](scenarios/fls_120k_cross_narrow_thermocline_iso.png) | [![fls_120k_cross_narrow_thermocline_iso 3-D scene and beam](figures/scenes/fls_120k_cross_narrow_thermocline_iso_3d.png)](figures/scenes/fls_120k_cross_narrow_thermocline_iso_3d.png) | [![fls_120k_cross_narrow_thermocline_iso 2-D rays and signal](figures/scenes/fls_120k_cross_narrow_thermocline_iso.png)](figures/scenes/fls_120k_cross_narrow_thermocline_iso.png) |

### `fls_120k_thermocline_terrace`

`fls_120k_thermocline` over a terraced bed (sonar-mrjd; `base:` the scene): a scarp rising to a terrace at 46 m by 130 m, then a step down to 52 m (ILLUSTRATIVE, ours); the `refracted` tier's curved paths reflect from a bed that is not level (N x 2-D sections, `sim/refraction_bed.py`).

- **Sonar:** `fls_120k_cross` (fls, 128 ch, 110–130 kHz) · **Tier:** `refracted` · **Pings:** 3 · **Scene:** depth 60 m, 3 scene items, depth profile, bed relief · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_120k_thermocline_terrace.html) · [2-D Geometry PNG](scenarios/fls_120k_thermocline_terrace.png) · [3-D Scene & Beam PNG](figures/scenes/fls_120k_thermocline_terrace_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_120k_thermocline_terrace.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_120k_thermocline_terrace geometry](scenarios/fls_120k_thermocline_terrace.png)](scenarios/fls_120k_thermocline_terrace.png) | [![fls_120k_thermocline_terrace 3-D scene and beam](figures/scenes/fls_120k_thermocline_terrace_3d.png)](figures/scenes/fls_120k_thermocline_terrace_3d.png) | [![fls_120k_thermocline_terrace 2-D rays and signal](figures/scenes/fls_120k_thermocline_terrace.png)](figures/scenes/fls_120k_thermocline_terrace.png) |

## 3. Synthetic aperture sonar and buried objects

| Scenario | Sonar & Band | Tier | Pings | Environment & Scene | Views |
| --- | --- | --- | --- | --- | --- |
| [`wreck_sas`](#wreck_sas) | `sas_minsas120` (sas, 48 ch, 310–350 kHz) | `free_field` | 47 | free field, 2 scene items | [Geometry](scenarios/wreck_sas.png) · [3-D](figures/scenes/wreck_sas_3d.png) · [Page](figures/scenes/wreck_sas.png) · [WebGL](figures/scenes/wreck_sas.html) · [Gallery](figures/wreck_sas.png) |
| [`minefield_sas`](#minefield_sas) | `sas_minsas120` (sas, 48 ch, 310–350 kHz) | `free_field` | 47 | free field, 5 scene items | [Geometry](scenarios/minefield_sas.png) · [3-D](figures/scenes/minefield_sas_3d.png) · [Page](figures/scenes/minefield_sas.png) · [WebGL](figures/scenes/minefield_sas.html) · [Gallery](figures/minefield_sas.png) |
| [`sas_minsas_survey`](#sas_minsas_survey) | `sas_minsas120` (sas, 48 ch, 310–350 kHz) | `free_field` | 160 | free field, 7 scene items | [Geometry](scenarios/sas_minsas_survey.png) · [3-D](figures/scenes/sas_minsas_survey_3d.png) · [Page](figures/scenes/sas_minsas_survey.png) · [WebGL](figures/scenes/sas_minsas_survey.html) · [Gallery](figures/sas_minsas_survey.png) |
| [`sas_minsas_boulder_field`](#sas_minsas_boulder_field) | `sas_minsas120` (sas, 48 ch, 310–350 kHz) | `free_field` | 64 | free field, 2 scene items | [Geometry](scenarios/sas_minsas_boulder_field.png) · [3-D](figures/scenes/sas_minsas_boulder_field_3d.png) · [Page](figures/scenes/sas_minsas_boulder_field.png) · [WebGL](figures/scenes/sas_minsas_boulder_field.html) · [Gallery](figures/sas_minsas_boulder_field.png) |
| [`sas_minsas_rocky_ripples`](#sas_minsas_rocky_ripples) | `sas_minsas120` (sas, 48 ch, 310–350 kHz) | `free_field` | 64 | free field, 4 scene items | [Geometry](scenarios/sas_minsas_rocky_ripples.png) · [3-D](figures/scenes/sas_minsas_rocky_ripples_3d.png) · [Page](figures/scenes/sas_minsas_rocky_ripples.png) · [WebGL](figures/scenes/sas_minsas_rocky_ripples.html) · [Gallery](figures/sas_minsas_rocky_ripples.png) |
| [`sas_minsas_speckle`](#sas_minsas_speckle) | `sas_minsas120` (sas, 48 ch, 310–350 kHz) | `free_field` | 44 | free field, 5 scene items | [Geometry](scenarios/sas_minsas_speckle.png) · [3-D](figures/scenes/sas_minsas_speckle_3d.png) · [Page](figures/scenes/sas_minsas_speckle.png) · [WebGL](figures/scenes/sas_minsas_speckle.html) · [Gallery](figures/sas_minsas_speckle.png) |
| [`rail_objects`](#rail_objects) | `sas_rail` (sas, 64 ch, 1.71–3.73 MHz) | `free_field` | 151 | free field, 5 scene items | [Geometry](scenarios/rail_objects.png) · [3-D](figures/scenes/rail_objects_3d.png) · [Page](figures/scenes/rail_objects.png) · [WebGL](figures/scenes/rail_objects.html) · [Gallery](figures/rail_objects.png) |
| [`rail_cylinder_glint`](#rail_cylinder_glint) | `sas_rail` (sas, 64 ch, 1.71–3.73 MHz) | `free_field` | 151 | free field, 1 scene item | [Geometry](scenarios/rail_cylinder_glint.png) · [3-D](figures/scenes/rail_cylinder_glint_3d.png) · [Page](figures/scenes/rail_cylinder_glint.png) · [WebGL](figures/scenes/rail_cylinder_glint.html) |
| [`buried_cylinder`](#buried_cylinder) | `subbottom` (sas, 4 ch, 10–30 kHz) | `sediment` | 625 | deep (no bottom), 1 scene item | [Geometry](scenarios/buried_cylinder.png) · [3-D](figures/scenes/buried_cylinder_3d.png) · [Page](figures/scenes/buried_cylinder.png) · [WebGL](figures/scenes/buried_cylinder.html) |
| [`buried_objects`](#buried_objects) | `subbottom` (sas, 4 ch, 10–30 kHz) | `sediment` | 625 | deep (no bottom), 4 scene items | [Geometry](scenarios/buried_objects.png) · [3-D](figures/scenes/buried_objects_3d.png) · [Page](figures/scenes/buried_objects.png) · [WebGL](figures/scenes/buried_objects.html) · [Gallery](figures/buried_objects.png) |
| [`sas_auv_multipath`](#sas_auv_multipath) | `sas_minsas120` (sas, 48 ch, 310–350 kHz) | `image_source` | 53 | depth 25 m, 5 scene items | [Geometry](scenarios/sas_auv_multipath.png) · [3-D](figures/scenes/sas_auv_multipath_3d.png) · [Page](figures/scenes/sas_auv_multipath.png) · [WebGL](figures/scenes/sas_auv_multipath.html) |
| [`sas_auv_multipath_realenv`](#sas_auv_multipath_realenv) | `sas_minsas120` (sas, 48 ch, 310–350 kHz) | `refracted` | 53 | depth 25 m, 5 scene items, depth profile, bed relief | [Geometry](scenarios/sas_auv_multipath_realenv.png) · [3-D](figures/scenes/sas_auv_multipath_realenv_3d.png) · [Page](figures/scenes/sas_auv_multipath_realenv.png) · [WebGL](figures/scenes/sas_auv_multipath_realenv.html) |
| [`sas_auv_multipath_free`](#sas_auv_multipath_free) | `sas_minsas120` (sas, 48 ch, 310–350 kHz) | `free_field` | 53 | depth 25 m, 5 scene items | [Geometry](scenarios/sas_auv_multipath_free.png) · [3-D](figures/scenes/sas_auv_multipath_free_3d.png) · [Page](figures/scenes/sas_auv_multipath_free.png) · [WebGL](figures/scenes/sas_auv_multipath_free.html) |
| [`sas_minsas_mesh_shipwreck`](#sas_minsas_mesh_shipwreck) | `sas_minsas120` (sas, 48 ch, 310–350 kHz) | `free_field` | 64 | free field, 5 scene items | [Geometry](scenarios/sas_minsas_mesh_shipwreck.png) · [3-D](figures/scenes/sas_minsas_mesh_shipwreck_3d.png) · [Page](figures/scenes/sas_minsas_mesh_shipwreck.png) · [WebGL](figures/scenes/sas_minsas_mesh_shipwreck.html) · [Showcase](figures/mesh_showcase/sas_minsas_mesh_shipwreck.png) |
| [`sas_uhf_mesh_shipwreck`](#sas_uhf_mesh_shipwreck) | `sas_uhf_600k` (sas, 96 ch, 550–650 kHz) | `free_field` | 64 | free field, 5 scene items | [Geometry](scenarios/sas_uhf_mesh_shipwreck.png) · [3-D](figures/scenes/sas_uhf_mesh_shipwreck_3d.png) · [Page](figures/scenes/sas_uhf_mesh_shipwreck.png) · [WebGL](figures/scenes/sas_uhf_mesh_shipwreck.html) · [Showcase](figures/mesh_showcase/sas_uhf_mesh_shipwreck.png) |
| [`sas_auv_thermocline`](#sas_auv_thermocline) | `sas_minsas120` (sas, 48 ch, 310–350 kHz) | `refracted` | 53 | depth 25 m, illustrative thermocline 12-18 m, 3 scene items | [Geometry](scenarios/sas_auv_thermocline.png) · [3-D](figures/scenes/sas_auv_thermocline_3d.png) · [Page](figures/scenes/sas_auv_thermocline.png) · [WebGL](figures/scenes/sas_auv_thermocline.html) |
| [`sas_auv_thermocline_iso`](#sas_auv_thermocline_iso) | `sas_minsas120` (sas, 48 ch, 310–350 kHz) | `refracted` | 53 | depth 25 m, isovelocity 1505.1 m/s, 3 scene items | [Geometry](scenarios/sas_auv_thermocline_iso.png) · [3-D](figures/scenes/sas_auv_thermocline_iso_3d.png) · [Page](figures/scenes/sas_auv_thermocline_iso.png) · [WebGL](figures/scenes/sas_auv_thermocline_iso.html) |

### `wreck_sas`

Stripmap past a 3 m box with sway and heave that navigation does not report; motion estimation.

- **Sonar:** `sas_minsas120` (sas, 48 ch, 310–350 kHz) · **Tier:** `free_field` · **Pings:** 47 · **Scene:** free field, 2 scene items · **Simulated (`scenes/index.json`):** 2 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/wreck_sas.html) · [2-D Geometry PNG](scenarios/wreck_sas.png) · [3-D Scene & Beam PNG](figures/scenes/wreck_sas_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/wreck_sas.png) · [Gallery Output PNG](figures/wreck_sas.png) · [Gallery GIF](figures/wreck_sas.gif)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![wreck_sas geometry](scenarios/wreck_sas.png)](scenarios/wreck_sas.png) | [![wreck_sas 3-D scene and beam](figures/scenes/wreck_sas_3d.png)](figures/scenes/wreck_sas_3d.png) | [![wreck_sas 2-D rays and signal](figures/scenes/wreck_sas.png)](figures/scenes/wreck_sas.png) |

### `minefield_sas`

Rippled sand, two 2 m cylinders, a sphere, rocks; unknown motion.

- **Sonar:** `sas_minsas120` (sas, 48 ch, 310–350 kHz) · **Tier:** `free_field` · **Pings:** 47 · **Scene:** free field, 5 scene items · **Simulated (`scenes/index.json`):** 8 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/minefield_sas.html) · [2-D Geometry PNG](scenarios/minefield_sas.png) · [3-D Scene & Beam PNG](figures/scenes/minefield_sas_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/minefield_sas.png) · [Gallery Output PNG](figures/minefield_sas.png) · [Gallery GIF](figures/minefield_sas.gif)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![minefield_sas geometry](scenarios/minefield_sas.png)](scenarios/minefield_sas.png) | [![minefield_sas 3-D scene and beam](figures/scenes/minefield_sas_3d.png)](figures/scenes/minefield_sas_3d.png) | [![minefield_sas 2-D rays and signal](figures/scenes/minefield_sas.png)](figures/scenes/minefield_sas.png) |

### `sas_minsas_survey`

The MINSAS-class design, two opposite legs over a wreck, a cable, rocks and a calibration cube.

- **Sonar:** `sas_minsas120` (sas, 48 ch, 310–350 kHz) · **Tier:** `free_field` · **Pings:** 160 · **Scene:** free field, 7 scene items · **Simulated (`scenes/index.json`):** 12 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/sas_minsas_survey.html) · [2-D Geometry PNG](scenarios/sas_minsas_survey.png) · [3-D Scene & Beam PNG](figures/scenes/sas_minsas_survey_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/sas_minsas_survey.png) · [Gallery Output PNG](figures/sas_minsas_survey.png) · [Gallery GIF](figures/sas_minsas_survey.gif)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![sas_minsas_survey geometry](scenarios/sas_minsas_survey.png)](scenarios/sas_minsas_survey.png) | [![sas_minsas_survey 3-D scene and beam](figures/scenes/sas_minsas_survey_3d.png)](figures/scenes/sas_minsas_survey_3d.png) | [![sas_minsas_survey 2-D rays and signal](figures/scenes/sas_minsas_survey.png)](figures/scenes/sas_minsas_survey.png) |

### `sas_minsas_boulder_field`

45 boulders of 15 to 90 cm radius on sand.

- **Sonar:** `sas_minsas120` (sas, 48 ch, 310–350 kHz) · **Tier:** `free_field` · **Pings:** 64 · **Scene:** free field, 2 scene items · **Simulated (`scenes/index.json`):** 2 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/sas_minsas_boulder_field.html) · [2-D Geometry PNG](scenarios/sas_minsas_boulder_field.png) · [3-D Scene & Beam PNG](figures/scenes/sas_minsas_boulder_field_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/sas_minsas_boulder_field.png) · [Gallery Output PNG](figures/sas_minsas_boulder_field.png) · [Gallery GIF](figures/sas_minsas_boulder_field.gif)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![sas_minsas_boulder_field geometry](scenarios/sas_minsas_boulder_field.png)](scenarios/sas_minsas_boulder_field.png) | [![sas_minsas_boulder_field 3-D scene and beam](figures/scenes/sas_minsas_boulder_field_3d.png)](figures/scenes/sas_minsas_boulder_field_3d.png) | [![sas_minsas_boulder_field 2-D rays and signal](figures/scenes/sas_minsas_boulder_field.png)](figures/scenes/sas_minsas_boulder_field.png) |

### `sas_minsas_rocky_ripples`

Rippled sand, a rock outcrop, stones, a cable.

- **Sonar:** `sas_minsas120` (sas, 48 ch, 310–350 kHz) · **Tier:** `free_field` · **Pings:** 64 · **Scene:** free field, 4 scene items · **Simulated (`scenes/index.json`):** 6 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/sas_minsas_rocky_ripples.html) · [2-D Geometry PNG](scenarios/sas_minsas_rocky_ripples.png) · [3-D Scene & Beam PNG](figures/scenes/sas_minsas_rocky_ripples_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/sas_minsas_rocky_ripples.png) · [Gallery Output PNG](figures/sas_minsas_rocky_ripples.png) · [Gallery GIF](figures/sas_minsas_rocky_ripples.gif)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![sas_minsas_rocky_ripples geometry](scenarios/sas_minsas_rocky_ripples.png)](scenarios/sas_minsas_rocky_ripples.png) | [![sas_minsas_rocky_ripples 3-D scene and beam](figures/scenes/sas_minsas_rocky_ripples_3d.png)](figures/scenes/sas_minsas_rocky_ripples_3d.png) | [![sas_minsas_rocky_ripples 2-D rays and signal](figures/scenes/sas_minsas_rocky_ripples.png)](figures/scenes/sas_minsas_rocky_ripples.png) |

### `sas_minsas_speckle`

A seabed of 5000 scatterers per square metre (2.6 per resolution cell).

- **Sonar:** `sas_minsas120` (sas, 48 ch, 310–350 kHz) · **Tier:** `free_field` · **Pings:** 44 · **Scene:** free field, 5 scene items · **Simulated (`scenes/index.json`):** 8 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/sas_minsas_speckle.html) · [2-D Geometry PNG](scenarios/sas_minsas_speckle.png) · [3-D Scene & Beam PNG](figures/scenes/sas_minsas_speckle_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/sas_minsas_speckle.png) · [Gallery Output PNG](figures/sas_minsas_speckle.png) · [Gallery GIF](figures/sas_minsas_speckle.gif)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![sas_minsas_speckle geometry](scenarios/sas_minsas_speckle.png)](scenarios/sas_minsas_speckle.png) | [![sas_minsas_speckle 3-D scene and beam](figures/scenes/sas_minsas_speckle_3d.png)](figures/scenes/sas_minsas_speckle_3d.png) | [![sas_minsas_speckle 2-D rays and signal](figures/scenes/sas_minsas_speckle.png)](figures/scenes/sas_minsas_speckle.png) |

### `rail_objects`

Rail SAS in the pool: ball, pipe, brick, pebbles on the floor.

- **Sonar:** `sas_rail` (sas, 64 ch, 1.71–3.73 MHz) · **Tier:** `free_field` · **Pings:** 151 · **Scene:** free field, 5 scene items · **Simulated (`scenes/index.json`):** 8 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/rail_objects.html) · [2-D Geometry PNG](scenarios/rail_objects.png) · [3-D Scene & Beam PNG](figures/scenes/rail_objects_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/rail_objects.png) · [Gallery Output PNG](figures/rail_objects.png) · [Gallery GIF](figures/rail_objects.gif)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![rail_objects geometry](scenarios/rail_objects.png)](scenarios/rail_objects.png) | [![rail_objects 3-D scene and beam](figures/scenes/rail_objects_3d.png)](figures/scenes/rail_objects_3d.png) | [![rail_objects 2-D rays and signal](figures/scenes/rail_objects.png)](figures/scenes/rail_objects.png) |

### `rail_cylinder_glint`

A smooth rigid rod parallel to the rail, a specular target seen as one glint per ping.

- **Sonar:** `sas_rail` (sas, 64 ch, 1.71–3.73 MHz) · **Tier:** `free_field` · **Pings:** 151 · **Scene:** free field, 1 scene item · **Simulated (`scenes/index.json`):** 12 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/rail_cylinder_glint.html) · [2-D Geometry PNG](scenarios/rail_cylinder_glint.png) · [3-D Scene & Beam PNG](figures/scenes/rail_cylinder_glint_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/rail_cylinder_glint.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![rail_cylinder_glint geometry](scenarios/rail_cylinder_glint.png)](scenarios/rail_cylinder_glint.png) | [![rail_cylinder_glint 3-D scene and beam](figures/scenes/rail_cylinder_glint_3d.png)](figures/scenes/rail_cylinder_glint_3d.png) | [![rail_cylinder_glint 2-D rays and signal](figures/scenes/rail_cylinder_glint.png)](figures/scenes/rail_cylinder_glint.png) |

### `buried_cylinder`

3D near-field imaging of one cylinder 0.3 m below a flat sediment interface, with refraction.

- **Sonar:** `subbottom` (sas, 4 ch, 10–30 kHz) · **Tier:** `sediment` · **Pings:** 625 · **Scene:** deep (no bottom), 1 scene item · **Simulated (`scenes/index.json`):** 12 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/buried_cylinder.html) · [2-D Geometry PNG](scenarios/buried_cylinder.png) · [3-D Scene & Beam PNG](figures/scenes/buried_cylinder_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/buried_cylinder.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![buried_cylinder geometry](scenarios/buried_cylinder.png)](scenarios/buried_cylinder.png) | [![buried_cylinder 3-D scene and beam](figures/scenes/buried_cylinder_3d.png)](figures/scenes/buried_cylinder_3d.png) | [![buried_cylinder 2-D rays and signal](figures/scenes/buried_cylinder.png)](figures/scenes/buried_cylinder.png) |

### `buried_objects`

A buried cylinder and sphere under a rough interface with sediment clutter.

- **Sonar:** `subbottom` (sas, 4 ch, 10–30 kHz) · **Tier:** `sediment` · **Pings:** 625 · **Scene:** deep (no bottom), 4 scene items · **Simulated (`scenes/index.json`):** 4 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/buried_objects.html) · [2-D Geometry PNG](scenarios/buried_objects.png) · [3-D Scene & Beam PNG](figures/scenes/buried_objects_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/buried_objects.png) · [Gallery Output PNG](figures/buried_objects.png) · [Gallery GIF](figures/buried_objects.gif)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![buried_objects geometry](scenarios/buried_objects.png)](scenarios/buried_objects.png) | [![buried_objects 3-D scene and beam](figures/scenes/buried_objects_3d.png)](figures/scenes/buried_objects_3d.png) | [![buried_objects 2-D rays and signal](figures/scenes/buried_objects.png)](figures/scenes/buried_objects.png) |

### `sas_auv_multipath`

Stripmap SAS 15 m above a flat bed of medium sand under a flat surface (image sources, energy rule; `sonar-0nsi`): point targets 1, 3 and 8 m above the bed, a sphere on it, a Lambert seabed; truth entries for the multipath copies.

- **Sonar:** `sas_minsas120` (sas, 48 ch, 310–350 kHz) · **Tier:** `image_source` · **Pings:** 53 · **Scene:** depth 25 m, 5 scene items · **Simulated (`scenes/index.json`):** 56 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/sas_auv_multipath.html) · [2-D Geometry PNG](scenarios/sas_auv_multipath.png) · [3-D Scene & Beam PNG](figures/scenes/sas_auv_multipath_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/sas_auv_multipath.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![sas_auv_multipath geometry](scenarios/sas_auv_multipath.png)](scenarios/sas_auv_multipath.png) | [![sas_auv_multipath 3-D scene and beam](figures/scenes/sas_auv_multipath_3d.png)](figures/scenes/sas_auv_multipath_3d.png) | [![sas_auv_multipath 2-D rays and signal](figures/scenes/sas_auv_multipath.png)](figures/scenes/sas_auv_multipath.png) |

### `sas_auv_multipath_realenv`

Realistic-environment twin of `sas_auv_multipath` (sonar-umqd, 2026-12-08; a new file, the base unchanged): late-summer thermocline between the sonar and the bed (ours), the scatterer seabed on a 1 degree across-track slope; `refracted`. Illustrative (ours): no site was measured.

- **Sonar:** `sas_minsas120` (sas, 48 ch, 310–350 kHz) · **Tier:** `refracted` · **Pings:** 53 · **Scene:** depth 25 m, 5 scene items, depth profile, bed relief · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/sas_auv_multipath_realenv.html) · [2-D Geometry PNG](scenarios/sas_auv_multipath_realenv.png) · [3-D Scene & Beam PNG](figures/scenes/sas_auv_multipath_realenv_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/sas_auv_multipath_realenv.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![sas_auv_multipath_realenv geometry](scenarios/sas_auv_multipath_realenv.png)](scenarios/sas_auv_multipath_realenv.png) | [![sas_auv_multipath_realenv 3-D scene and beam](figures/scenes/sas_auv_multipath_realenv_3d.png)](figures/scenes/sas_auv_multipath_realenv_3d.png) | [![sas_auv_multipath_realenv 2-D rays and signal](figures/scenes/sas_auv_multipath_realenv.png)](figures/scenes/sas_auv_multipath_realenv.png) |

### `sas_auv_multipath_free`

The same in free field (`base: sas_auv_multipath`), for the difference.

- **Sonar:** `sas_minsas120` (sas, 48 ch, 310–350 kHz) · **Tier:** `free_field` · **Pings:** 53 · **Scene:** depth 25 m, 5 scene items · **Simulated (`scenes/index.json`):** 8 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/sas_auv_multipath_free.html) · [2-D Geometry PNG](scenarios/sas_auv_multipath_free.png) · [3-D Scene & Beam PNG](figures/scenes/sas_auv_multipath_free_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/sas_auv_multipath_free.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![sas_auv_multipath_free geometry](scenarios/sas_auv_multipath_free.png)](scenarios/sas_auv_multipath_free.png) | [![sas_auv_multipath_free 3-D scene and beam](figures/scenes/sas_auv_multipath_free_3d.png)](figures/scenes/sas_auv_multipath_free_3d.png) | [![sas_auv_multipath_free 2-D rays and signal](figures/scenes/sas_auv_multipath_free.png)](figures/scenes/sas_auv_multipath_free.png) |

### `sas_minsas_mesh_shipwreck`

High-resolution stripmap SAS pass (`sas_minsas120`, 330 kHz, 40 kHz LFM, ~2.1 × 1.9 cm resolution, 1.50 cm pixel grid) past a faceted 18 m × 4.5 m × 3.0 m `ship_hull` (`sbr_bounces: 2`, `cast_shadow: true`), two proud truncated-cone `manta_mine`s (`sbr_bounces: 2`), and a 16 cm 3-bounce `trihedral` calibration corner (`sbr_bounces: 3`) on a 300 pt/m² speckle seabed (D-303; `ours`).

- **Sonar:** `sas_minsas120` (sas, 48 ch, 310–350 kHz) · **Tier:** `free_field` · **Pings:** 64 · **Scene:** free field, 5 scene items (390,149 scatterers) · **Simulated (`scenes/index.json`):** 12 eigenrays · **CUDA showcase (`a10g-large`, job `6b10aaf52568543f63de1ad7`):** wreck peak `+83.7 dB`, shadow median `-17.2 dB` re sunlit seabed (`0.66 s` CUDA backprojection)
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/sas_minsas_mesh_shipwreck.html) · [2-D Geometry PNG](scenarios/sas_minsas_mesh_shipwreck.png) · [3-D Scene & Beam PNG](figures/scenes/sas_minsas_mesh_shipwreck_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/sas_minsas_mesh_shipwreck.png) · [CUDA SAS Showcase PNG](figures/mesh_showcase/sas_minsas_mesh_shipwreck.png) · [3-Panel SAS Comparison PNG](figures/mesh_showcase/sas_shipwreck_comparison.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![sas_minsas_mesh_shipwreck geometry](scenarios/sas_minsas_mesh_shipwreck.png)](scenarios/sas_minsas_mesh_shipwreck.png) | [![sas_minsas_mesh_shipwreck 3-D scene and beam](figures/scenes/sas_minsas_mesh_shipwreck_3d.png)](figures/scenes/sas_minsas_mesh_shipwreck_3d.png) | [![sas_minsas_mesh_shipwreck 2-D rays and signal](figures/scenes/sas_minsas_mesh_shipwreck.png)](figures/scenes/sas_minsas_mesh_shipwreck.png) |

### `sas_uhf_mesh_shipwreck`

Ultra-high-frequency sub-centimetre stripmap SAS pass (`sas_uhf_600k`, 600 kHz, 100 kHz LFM, 1.0 × 0.75 cm resolution, 0.75 cm pixel grid) over the identical 18 m × 4.5 m × 3.0 m faceted `ship_hull`, proud `manta_mine`s, and 3-bounce `trihedral` corner on a 420 pt/m² speckle seabed for 1-to-1 resolution comparison against `sas_minsas_mesh_shipwreck` (D-303; `ours`).

- **Sonar:** `sas_uhf_600k` (sas, 96 ch, 550–650 kHz) · **Tier:** `free_field` · **Pings:** 64 · **Scene:** free field, 5 scene items (527,591 scatterers) · **Simulated (`scenes/index.json`):** 12 eigenrays · **CUDA showcase (`a10g-large`, job `6b10aaf52568543f63de1ad7`):** wreck peak `+100.9 dB`, shadow median `-5.8 dB` re sunlit seabed (`3.91 s` CUDA backprojection across 14.8M pixels)
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/sas_uhf_mesh_shipwreck.html) · [2-D Geometry PNG](scenarios/sas_uhf_mesh_shipwreck.png) · [3-D Scene & Beam PNG](figures/scenes/sas_uhf_mesh_shipwreck_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/sas_uhf_mesh_shipwreck.png) · [CUDA UHF SAS Showcase PNG](figures/mesh_showcase/sas_uhf_mesh_shipwreck.png) · [3-Panel SAS Comparison PNG](figures/mesh_showcase/sas_shipwreck_comparison.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![sas_uhf_mesh_shipwreck geometry](scenarios/sas_uhf_mesh_shipwreck.png)](scenarios/sas_uhf_mesh_shipwreck.png) | [![sas_uhf_mesh_shipwreck 3-D scene and beam](figures/scenes/sas_uhf_mesh_shipwreck_3d.png)](figures/scenes/sas_uhf_mesh_shipwreck_3d.png) | [![sas_uhf_mesh_shipwreck 2-D rays and signal](figures/scenes/sas_uhf_mesh_shipwreck.png)](figures/scenes/sas_uhf_mesh_shipwreck.png) |

### `sas_auv_thermocline`

Stripmap SAS at 10 m over an illustrative thermocline (12-18 m, -10 m/s; ours) to points 1 m and 3 m above a medium-sand bed (`sonar-xp9i`): the focus SAS loses when one sound speed is assumed.

- **Sonar:** `sas_minsas120` (sas, 48 ch, 310–350 kHz) · **Tier:** `refracted` · **Pings:** 53 · **Scene:** depth 25 m, illustrative thermocline 12-18 m, 3 scene items
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/sas_auv_thermocline.html) · [2-D Geometry PNG](scenarios/sas_auv_thermocline.png) · [3-D Scene & Beam PNG](figures/scenes/sas_auv_thermocline_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/sas_auv_thermocline.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![sas_auv_thermocline geometry](scenarios/sas_auv_thermocline.png)](scenarios/sas_auv_thermocline.png) | [![sas_auv_thermocline 3-D scene and beam](figures/scenes/sas_auv_thermocline_3d.png)](figures/scenes/sas_auv_thermocline_3d.png) | [![sas_auv_thermocline 2-D rays and signal](figures/scenes/sas_auv_thermocline.png)](figures/scenes/sas_auv_thermocline.png) |

### `sas_auv_thermocline_iso`

Isovelocity twin of `sas_auv_thermocline`.

- **Sonar:** `sas_minsas120` (sas, 48 ch, 310–350 kHz) · **Tier:** `refracted` · **Pings:** 53 · **Scene:** depth 25 m, isovelocity 1505.1 m/s, 3 scene items
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/sas_auv_thermocline_iso.html) · [2-D Geometry PNG](scenarios/sas_auv_thermocline_iso.png) · [3-D Scene & Beam PNG](figures/scenes/sas_auv_thermocline_iso_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/sas_auv_thermocline_iso.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![sas_auv_thermocline_iso geometry](scenarios/sas_auv_thermocline_iso.png)](scenarios/sas_auv_thermocline_iso.png) | [![sas_auv_thermocline_iso 3-D scene and beam](figures/scenes/sas_auv_thermocline_iso_3d.png)](figures/scenes/sas_auv_thermocline_iso_3d.png) | [![sas_auv_thermocline_iso 2-D rays and signal](figures/scenes/sas_auv_thermocline_iso.png)](figures/scenes/sas_auv_thermocline_iso.png) |

## 4. Flank array, 32 hydrophones

| Scenario | Sonar & Band | Tier | Pings | Environment & Scene | Views |
| --- | --- | --- | --- | --- | --- |
| [`flank_target_1km`](#flank_target_1km) | `flank_32` (flank, 32 ch, 6–10 kHz) | `eigenray` | 1 | depth 100 m, 1 scene item | [Geometry](scenarios/flank_target_1km.png) · [3-D](figures/scenes/flank_target_1km_3d.png) · [Page](figures/scenes/flank_target_1km.png) · [WebGL](figures/scenes/flank_target_1km.html) |
| [`flank_target_1km_realenv`](#flank_target_1km_realenv) | `flank_32` (flank, 32 ch, 6–10 kHz) | `eigenray` | 1 | depth 100 m, 1 scene item, depth profile, bed relief | [Geometry](scenarios/flank_target_1km_realenv.png) · [3-D](figures/scenes/flank_target_1km_realenv_3d.png) · [Page](figures/scenes/flank_target_1km_realenv.png) · [WebGL](figures/scenes/flank_target_1km_realenv.html) |
| [`flank_target_5km`](#flank_target_5km) | `flank_32` (flank, 32 ch, 6–10 kHz) | `eigenray` | 1 | depth 100 m, 1 scene item | [Geometry](scenarios/flank_target_5km.png) · [3-D](figures/scenes/flank_target_5km_3d.png) · [Page](figures/scenes/flank_target_5km.png) · [WebGL](figures/scenes/flank_target_5km.html) |
| [`flank_target_5km_realenv`](#flank_target_5km_realenv) | `flank_32` (flank, 32 ch, 6–10 kHz) | `eigenray` | 1 | depth 100 m, 1 scene item, depth profile, bed relief | [Geometry](scenarios/flank_target_5km_realenv.png) · [3-D](figures/scenes/flank_target_5km_realenv_3d.png) · [Page](figures/scenes/flank_target_5km_realenv.png) · [WebGL](figures/scenes/flank_target_5km_realenv.html) |
| [`flank_target_10km`](#flank_target_10km) | `flank_32` (flank, 32 ch, 6–10 kHz) | `eigenray` | 1 | depth 100 m, 1 scene item | [Geometry](scenarios/flank_target_10km.png) · [3-D](figures/scenes/flank_target_10km_3d.png) · [Page](figures/scenes/flank_target_10km.png) · [WebGL](figures/scenes/flank_target_10km.html) |
| [`flank_seamount_3d`](#flank_seamount_3d) | `flank_32` (flank, 32 ch, 6–10 kHz) | `eigenray3d` | 1 | 3-D `grid` bed, 1 scene item | [Geometry](scenarios/flank_seamount_3d.png) · [3-D](figures/scenes/flank_seamount_3d_3d.png) · [Page](figures/scenes/flank_seamount_3d.png) · [WebGL](figures/scenes/flank_seamount_3d.html) |
| [`flank_patrol`](#flank_patrol) | `flank_32` (flank, 32 ch, 6–10 kHz) | `eigenray` | 6 | depth 100 m, 3 scene items | [Geometry](scenarios/flank_patrol.png) · [3-D](figures/scenes/flank_patrol_3d.png) · [Page](figures/scenes/flank_patrol.png) · [WebGL](figures/scenes/flank_patrol.html) · [Gallery](figures/flank_patrol.png) |
| [`flank_patrol_doppler`](#flank_patrol_doppler) | `flank_32` (flank, 32 ch, 6–10 kHz) | `eigenray` | 6 | depth 100 m, 3 scene items | [Geometry](scenarios/flank_patrol_doppler.png) · [3-D](figures/scenes/flank_patrol_doppler_3d.png) · [Page](figures/scenes/flank_patrol_doppler.png) · [WebGL](figures/scenes/flank_patrol_doppler.html) |
| [`flank_patrol_doppler_underway`](#flank_patrol_doppler_underway) | `flank_32` (flank, 32 ch, 6–10 kHz) | `eigenray` | 6 | depth 100 m, 3 scene items | [Geometry](scenarios/flank_patrol_doppler_underway.png) · [3-D](figures/scenes/flank_patrol_doppler_underway_3d.png) · [Page](figures/scenes/flank_patrol_doppler_underway.png) · [WebGL](figures/scenes/flank_patrol_doppler_underway.html) |
| [`flank_patrol_doppler_tone`](#flank_patrol_doppler_tone) | `flank_32` (flank, 32 ch, 6–10.6 kHz) | `eigenray` | 6 | depth 100 m, 3 scene items | [Geometry](scenarios/flank_patrol_doppler_tone.png) · [3-D](figures/scenes/flank_patrol_doppler_tone_3d.png) · [Page](figures/scenes/flank_patrol_doppler_tone.png) · [WebGL](figures/scenes/flank_patrol_doppler_tone.html) |
| [`flank_sst_shallow`](#flank_sst_shallow) | `flank_32` (flank, 32 ch, 6–10 kHz) | `image_source` | 4 | depth 100 m, 1 scene item | [Geometry](scenarios/flank_sst_shallow.png) · [3-D](figures/scenes/flank_sst_shallow_3d.png) · [Page](figures/scenes/flank_sst_shallow.png) · [WebGL](figures/scenes/flank_sst_shallow.html) |
| [`flank_sst_spread`](#flank_sst_spread) | `flank_32` (flank, 32 ch, 6–10 kHz) | `image_source` | 4 | depth 100 m, 1 scene item | [Geometry](scenarios/flank_sst_spread.png) · [3-D](figures/scenes/flank_sst_spread_3d.png) · [Page](figures/scenes/flank_sst_spread.png) · [WebGL](figures/scenes/flank_sst_spread.html) |
| [`flank_seamount_3d_opening`](#flank_seamount_3d_opening) | `flank_32` (flank, 32 ch, 6–10 kHz) | `eigenray3d` | 4 | 3-D `grid` bed, 1 scene item | [Geometry](scenarios/flank_seamount_3d_opening.png) · [3-D](figures/scenes/flank_seamount_3d_opening_3d.png) · [Page](figures/scenes/flank_seamount_3d_opening.png) · [WebGL](figures/scenes/flank_seamount_3d_opening.html) |
| [`flank_seamount_3d_opening_nx2d`](#flank_seamount_3d_opening_nx2d) | `flank_32` (flank, 32 ch, 6–10 kHz) | `eigenray` | 4 | depth 200 m, 1 scene item | [Geometry](scenarios/flank_seamount_3d_opening_nx2d.png) · [3-D](figures/scenes/flank_seamount_3d_opening_nx2d_3d.png) · [Page](figures/scenes/flank_seamount_3d_opening_nx2d.png) · [WebGL](figures/scenes/flank_seamount_3d_opening_nx2d.html) |
| [`flank_level_3d`](#flank_level_3d) | `flank_32` (flank, 32 ch, 6–10 kHz) | `eigenray3d` | 1 | 3-D `grid` bed, 3 scene items | [Geometry](scenarios/flank_level_3d.png) · [3-D](figures/scenes/flank_level_3d_3d.png) · [Page](figures/scenes/flank_level_3d.png) · [WebGL](figures/scenes/flank_level_3d.html) |
| [`flank_bank_3d`](#flank_bank_3d) | `flank_32` (flank, 32 ch, 6–10 kHz) | `eigenray3d` | 1 | 3-D `grid` bed, 3 scene items | [Geometry](scenarios/flank_bank_3d.png) · [3-D](figures/scenes/flank_bank_3d_3d.png) · [Page](figures/scenes/flank_bank_3d.png) · [WebGL](figures/scenes/flank_bank_3d.html) |
| [`flank_level_nx2d`](#flank_level_nx2d) | `flank_32` (flank, 32 ch, 6–10 kHz) | `eigenray` | 1 | depth 100 m, 3 scene items | [Geometry](scenarios/flank_level_nx2d.png) · [3-D](figures/scenes/flank_level_nx2d_3d.png) · [Page](figures/scenes/flank_level_nx2d.png) · [WebGL](figures/scenes/flank_level_nx2d.html) |
| [`flank_ridge_3d`](#flank_ridge_3d) | `flank_32` (flank, 32 ch, 6–10 kHz) | `eigenray3d` | 1 | 3-D `grid` bed, 1 scene item | [Geometry](scenarios/flank_ridge_3d.png) · [3-D](figures/scenes/flank_ridge_3d_3d.png) · [Page](figures/scenes/flank_ridge_3d.png) · [WebGL](figures/scenes/flank_ridge_3d.html) |
| [`flank_ridge_nx2d`](#flank_ridge_nx2d) | `flank_32` (flank, 32 ch, 6–10 kHz) | `eigenray` | 1 | depth 120 m, 1 scene item | [Geometry](scenarios/flank_ridge_nx2d.png) · [3-D](figures/scenes/flank_ridge_nx2d_3d.png) · [Page](figures/scenes/flank_ridge_nx2d.png) · [WebGL](figures/scenes/flank_ridge_nx2d.html) |
| [`flank_canyon_3d`](#flank_canyon_3d) | `flank_32` (flank, 32 ch, 6–10 kHz) | `eigenray3d` | 1 | 3-D `grid` bed, 1 scene item | [Geometry](scenarios/flank_canyon_3d.png) · [3-D](figures/scenes/flank_canyon_3d_3d.png) · [Page](figures/scenes/flank_canyon_3d.png) · [WebGL](figures/scenes/flank_canyon_3d.html) |
| [`flank_canyon_nx2d`](#flank_canyon_nx2d) | `flank_32` (flank, 32 ch, 6–10 kHz) | `eigenray` | 1 | depth 250 m, 1 scene item | [Geometry](scenarios/flank_canyon_nx2d.png) · [3-D](figures/scenes/flank_canyon_nx2d_3d.png) · [Page](figures/scenes/flank_canyon_nx2d.png) · [WebGL](figures/scenes/flank_canyon_nx2d.html) |
| [`flank_patrol_wind`](#flank_patrol_wind) | `flank_32` (flank, 32 ch, 6–10 kHz) | `eigenray` | 6 | depth 100 m, 3 scene items | [Geometry](scenarios/flank_patrol_wind.png) · [3-D](figures/scenes/flank_patrol_wind_3d.png) · [Page](figures/scenes/flank_patrol_wind.png) · [WebGL](figures/scenes/flank_patrol_wind.html) |
| [`flank_seamount_3d_own3d`](#flank_seamount_3d_own3d) | `flank_32` (flank, 32 ch, 6–10 kHz) | `eigenray3d` | 1 | depth 200 m, 1 scene item, bed relief | [Geometry](scenarios/flank_seamount_3d_own3d.png) · [3-D](figures/scenes/flank_seamount_3d_own3d_3d.png) · [Page](figures/scenes/flank_seamount_3d_own3d.png) · [WebGL](figures/scenes/flank_seamount_3d_own3d.html) |

### `flank_target_1km`

One target in noise in shallow water at each range; the link-budget cases.

- **Sonar:** `flank_32` (flank, 32 ch, 6–10 kHz) · **Tier:** `eigenray` · **Pings:** 1 · **Scene:** depth 100 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 52.1 dB at 1000 m, 50 m depth · **Simulated (`scenes/index.json`):** 44 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_target_1km.html) · [2-D Geometry PNG](scenarios/flank_target_1km.png) · [3-D Scene & Beam PNG](figures/scenes/flank_target_1km_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_target_1km.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_target_1km geometry](scenarios/flank_target_1km.png)](scenarios/flank_target_1km.png) | [![flank_target_1km 3-D scene and beam](figures/scenes/flank_target_1km_3d.png)](figures/scenes/flank_target_1km_3d.png) | [![flank_target_1km 2-D rays and signal](figures/scenes/flank_target_1km.png)](figures/scenes/flank_target_1km.png) |

### `flank_target_1km_realenv`

Realistic-environment twin of `flank_target_1km` (sonar-umqd, 2026-12-08; a new file, the base unchanged): late-summer shelf thermocline (ours, downward refracting), a 12 m sand bank across the line of sight at 600 m, N x 2-D paths and bistatic reverberation over it; `eigenray`. Illustrative (ours): no site was measured.

- **Sonar:** `flank_32` (flank, 32 ch, 6–10 kHz) · **Tier:** `eigenray` · **Pings:** 1 · **Scene:** depth 100 m, 1 scene item, depth profile, bed relief · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_target_1km_realenv.html) · [2-D Geometry PNG](scenarios/flank_target_1km_realenv.png) · [3-D Scene & Beam PNG](figures/scenes/flank_target_1km_realenv_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_target_1km_realenv.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_target_1km_realenv geometry](scenarios/flank_target_1km_realenv.png)](scenarios/flank_target_1km_realenv.png) | [![flank_target_1km_realenv 3-D scene and beam](figures/scenes/flank_target_1km_realenv_3d.png)](figures/scenes/flank_target_1km_realenv_3d.png) | [![flank_target_1km_realenv 2-D rays and signal](figures/scenes/flank_target_1km_realenv.png)](figures/scenes/flank_target_1km_realenv.png) |

### `flank_target_5km`

One target in noise in shallow water at each range; the link-budget cases.

- **Sonar:** `flank_32` (flank, 32 ch, 6–10 kHz) · **Tier:** `eigenray` · **Pings:** 1 · **Scene:** depth 100 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 61.5 dB at 5000 m, 50 m depth · **Simulated (`scenes/index.json`):** 86 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_target_5km.html) · [2-D Geometry PNG](scenarios/flank_target_5km.png) · [3-D Scene & Beam PNG](figures/scenes/flank_target_5km_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_target_5km.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_target_5km geometry](scenarios/flank_target_5km.png)](scenarios/flank_target_5km.png) | [![flank_target_5km 3-D scene and beam](figures/scenes/flank_target_5km_3d.png)](figures/scenes/flank_target_5km_3d.png) | [![flank_target_5km 2-D rays and signal](figures/scenes/flank_target_5km.png)](figures/scenes/flank_target_5km.png) |

### `flank_target_5km_realenv`

Realistic-environment twin of `flank_target_5km` (sonar-umqd, 2026-12-08; a new file, the base unchanged): the same summer water, a 15 m sand bank at 2.5 km, N x 2-D paths and bistatic reverberation over it; `eigenray`. Illustrative (ours): no site was measured.

- **Sonar:** `flank_32` (flank, 32 ch, 6–10 kHz) · **Tier:** `eigenray` · **Pings:** 1 · **Scene:** depth 100 m, 1 scene item, depth profile, bed relief · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_target_5km_realenv.html) · [2-D Geometry PNG](scenarios/flank_target_5km_realenv.png) · [3-D Scene & Beam PNG](figures/scenes/flank_target_5km_realenv_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_target_5km_realenv.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_target_5km_realenv geometry](scenarios/flank_target_5km_realenv.png)](scenarios/flank_target_5km_realenv.png) | [![flank_target_5km_realenv 3-D scene and beam](figures/scenes/flank_target_5km_realenv_3d.png)](figures/scenes/flank_target_5km_realenv_3d.png) | [![flank_target_5km_realenv 2-D rays and signal](figures/scenes/flank_target_5km_realenv.png)](figures/scenes/flank_target_5km_realenv.png) |

### `flank_target_10km`

One target in noise in shallow water at each range; the link-budget cases.

- **Sonar:** `flank_32` (flank, 32 ch, 6–10 kHz) · **Tier:** `eigenray` · **Pings:** 1 · **Scene:** depth 100 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 66.1 dB at 10000 m, 50 m depth · **Simulated (`scenes/index.json`):** 156 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_target_10km.html) · [2-D Geometry PNG](scenarios/flank_target_10km.png) · [3-D Scene & Beam PNG](figures/scenes/flank_target_10km_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_target_10km.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_target_10km geometry](scenarios/flank_target_10km.png)](scenarios/flank_target_10km.png) | [![flank_target_10km 3-D scene and beam](figures/scenes/flank_target_10km_3d.png)](figures/scenes/flank_target_10km_3d.png) | [![flank_target_10km 2-D rays and signal](figures/scenes/flank_target_10km.png)](figures/scenes/flank_target_10km.png) |

### `flank_seamount_3d`

ILLUSTRATIVE (unconfirmed relief). The flank array over a 180 m seamount in 200 m of water, a target 4 km out over its flank, at the opt-in `eigenray3d` tier (Bellhop3D: needs `GPUSONAR_BELLHOP3D`; about 4 minutes on the CPU: four Bellhop3D runs of about a...

- **Sonar:** `flank_32` (flank, 32 ch, 6–10 kHz) · **Tier:** `eigenray3d` · **Pings:** 1 · **Scene:** 3-D `grid` bed, 1 scene item · **Simulated (`scenes/index.json`):** 9 eigenrays (9 3-D Bellhop3D rays)
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_seamount_3d.html) · [2-D Geometry PNG](scenarios/flank_seamount_3d.png) · [3-D Scene & Beam PNG](figures/scenes/flank_seamount_3d_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_seamount_3d.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_seamount_3d geometry](scenarios/flank_seamount_3d.png)](scenarios/flank_seamount_3d.png) | [![flank_seamount_3d 3-D scene and beam](figures/scenes/flank_seamount_3d_3d.png)](figures/scenes/flank_seamount_3d_3d.png) | [![flank_seamount_3d 2-D rays and signal](figures/scenes/flank_seamount_3d.png)](figures/scenes/flank_seamount_3d.png) |

### `flank_patrol`

Six pings 12 s apart in 100 m of water: a 56 m target crossing near 3 km, a small vehicle near 2.2 km (−3 dB: below the scene's reverberation, never detected, left as a hard target on purpose, D-198), a wreck.

- **Sonar:** `flank_32` (flank, 32 ch, 6–10 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 100 m, 3 scene items · **Bellhop 1-way TL (`transmission_loss.json`):** 58.1 dB at 2857 m, 62 m depth · **Simulated (`scenes/index.json`):** 379 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_patrol.html) · [2-D Geometry PNG](scenarios/flank_patrol.png) · [3-D Scene & Beam PNG](figures/scenes/flank_patrol_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_patrol.png) · [Gallery Output PNG](figures/flank_patrol.png) · [Gallery GIF](figures/flank_patrol.gif)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_patrol geometry](scenarios/flank_patrol.png)](scenarios/flank_patrol.png) | [![flank_patrol 3-D scene and beam](figures/scenes/flank_patrol_3d.png)](figures/scenes/flank_patrol_3d.png) | [![flank_patrol 2-D rays and signal](figures/scenes/flank_patrol.png)](figures/scenes/flank_patrol.png) |

### `flank_patrol_doppler`

`flank_patrol` with a Doppler-resolving ping (`docs/tasks/DOPPLER.md` option C, package D2): a 1 s Hann tone at 8 kHz, then the 6-10 kHz sweep, back to back (a 2 s ping); `flank_patrol`'s energy, half to each segment (`energy_share`), so the sweep has 3 dB...

- **Sonar:** `flank_32` (flank, 32 ch, 6–10 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 100 m, 3 scene items · **Bellhop 1-way TL (`transmission_loss.json`):** 58.1 dB at 2857 m, 62 m depth · **Simulated (`scenes/index.json`):** 379 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_patrol_doppler.html) · [2-D Geometry PNG](scenarios/flank_patrol_doppler.png) · [3-D Scene & Beam PNG](figures/scenes/flank_patrol_doppler_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_patrol_doppler.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_patrol_doppler geometry](scenarios/flank_patrol_doppler.png)](scenarios/flank_patrol_doppler.png) | [![flank_patrol_doppler 3-D scene and beam](figures/scenes/flank_patrol_doppler_3d.png)](figures/scenes/flank_patrol_doppler_3d.png) | [![flank_patrol_doppler 2-D rays and signal](figures/scenes/flank_patrol_doppler.png)](figures/scenes/flank_patrol_doppler.png) |

### `flank_patrol_doppler_underway`

The same with the platform at 1.5 m/s along the array (the baseline's under-way case: the bottom's ridge on the small vehicle's beam at −0.62 m/s).

- **Sonar:** `flank_32` (flank, 32 ch, 6–10 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 100 m, 3 scene items · **Bellhop 1-way TL (`transmission_loss.json`):** 58.1 dB at 2857 m, 62 m depth · **Simulated (`scenes/index.json`):** 379 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_patrol_doppler_underway.html) · [2-D Geometry PNG](scenarios/flank_patrol_doppler_underway.png) · [3-D Scene & Beam PNG](figures/scenes/flank_patrol_doppler_underway_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_patrol_doppler_underway.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_patrol_doppler_underway geometry](scenarios/flank_patrol_doppler_underway.png)](scenarios/flank_patrol_doppler_underway.png) | [![flank_patrol_doppler_underway 3-D scene and beam](figures/scenes/flank_patrol_doppler_underway_3d.png)](figures/scenes/flank_patrol_doppler_underway_3d.png) | [![flank_patrol_doppler_underway 2-D rays and signal](figures/scenes/flank_patrol_doppler_underway.png)](figures/scenes/flank_patrol_doppler_underway.png) |

### `flank_patrol_doppler_tone`

`flank_patrol_doppler` with the tone at 10.5 kHz, above the 6-10 kHz sweep (D3; D2's control as a scene: the tone there reached 37.7 dB over its background where the tone at 8 kHz gave 10.9 dB).

- **Sonar:** `flank_32` (flank, 32 ch, 6–10.6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 100 m, 3 scene items · **Bellhop 1-way TL (`transmission_loss.json`):** 58.1 dB at 2857 m, 62 m depth · **Simulated (`scenes/index.json`):** 364 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_patrol_doppler_tone.html) · [2-D Geometry PNG](scenarios/flank_patrol_doppler_tone.png) · [3-D Scene & Beam PNG](figures/scenes/flank_patrol_doppler_tone_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_patrol_doppler_tone.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_patrol_doppler_tone geometry](scenarios/flank_patrol_doppler_tone.png)](scenarios/flank_patrol_doppler_tone.png) | [![flank_patrol_doppler_tone 3-D scene and beam](figures/scenes/flank_patrol_doppler_tone_3d.png)](figures/scenes/flank_patrol_doppler_tone_3d.png) | [![flank_patrol_doppler_tone 2-D rays and signal](figures/scenes/flank_patrol_doppler_tone.png)](figures/scenes/flank_patrol_doppler_tone.png) |

### `flank_sst_shallow`

A target at 1 km in 100 m of water with time-spread bounce paths, sediment and surface reverberation and a volume layer; placeholders throughout.

- **Sonar:** `flank_32` (flank, 32 ch, 6–10 kHz) · **Tier:** `image_source` · **Pings:** 4 · **Scene:** depth 100 m, 1 scene item · **Simulated (`scenes/index.json`):** 10 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_sst_shallow.html) · [2-D Geometry PNG](scenarios/flank_sst_shallow.png) · [3-D Scene & Beam PNG](figures/scenes/flank_sst_shallow_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_sst_shallow.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_sst_shallow geometry](scenarios/flank_sst_shallow.png)](scenarios/flank_sst_shallow.png) | [![flank_sst_shallow 3-D scene and beam](figures/scenes/flank_sst_shallow_3d.png)](figures/scenes/flank_sst_shallow_3d.png) | [![flank_sst_shallow 2-D rays and signal](figures/scenes/flank_sst_shallow.png)](figures/scenes/flank_sst_shallow.png) |

### `flank_sst_spread`

The same channel with angle spreading, Doppler spreading within the pulse and convolved multi-bounce tails.

- **Sonar:** `flank_32` (flank, 32 ch, 6–10 kHz) · **Tier:** `image_source` · **Pings:** 4 · **Scene:** depth 100 m, 1 scene item · **Simulated (`scenes/index.json`):** 10 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_sst_spread.html) · [2-D Geometry PNG](scenarios/flank_sst_spread.png) · [3-D Scene & Beam PNG](figures/scenes/flank_sst_spread_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_sst_spread.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_sst_spread geometry](scenarios/flank_sst_spread.png)](scenarios/flank_sst_spread.png) | [![flank_sst_spread 3-D scene and beam](figures/scenes/flank_sst_spread_3d.png)](figures/scenes/flank_sst_spread_3d.png) | [![flank_sst_spread 2-D rays and signal](figures/scenes/flank_sst_spread.png)](figures/scenes/flank_sst_spread.png) |

### `flank_seamount_3d_opening`

ILLUSTRATIVE (`sonar-d7sw`). The same seamount, a target opening along the flank bearing from 1.5 to 6 km over four pings, at `eigenray3d` and its N × 2-D twin at `eigenray` (the bearing's profile).

- **Sonar:** `flank_32` (flank, 32 ch, 6–10 kHz) · **Tier:** `eigenray3d` · **Pings:** 4 · **Scene:** 3-D `grid` bed, 1 scene item · **Simulated (`scenes/index.json`):** 18 eigenrays (16 3-D Bellhop3D rays)
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_seamount_3d_opening.html) · [2-D Geometry PNG](scenarios/flank_seamount_3d_opening.png) · [3-D Scene & Beam PNG](figures/scenes/flank_seamount_3d_opening_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_seamount_3d_opening.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_seamount_3d_opening geometry](scenarios/flank_seamount_3d_opening.png)](scenarios/flank_seamount_3d_opening.png) | [![flank_seamount_3d_opening 3-D scene and beam](figures/scenes/flank_seamount_3d_opening_3d.png)](figures/scenes/flank_seamount_3d_opening_3d.png) | [![flank_seamount_3d_opening 2-D rays and signal](figures/scenes/flank_seamount_3d_opening.png)](figures/scenes/flank_seamount_3d_opening.png) |

### `flank_seamount_3d_opening_nx2d`

ILLUSTRATIVE (`sonar-d7sw`). The same seamount, a target opening along the flank bearing from 1.5 to 6 km over four pings, at `eigenray3d` and its N × 2-D twin at `eigenray` (the bearing's profile).

- **Sonar:** `flank_32` (flank, 32 ch, 6–10 kHz) · **Tier:** `eigenray` · **Pings:** 4 · **Scene:** depth 200 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 56.4 dB at 1500 m, 50 m depth · **Simulated (`scenes/index.json`):** 20 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_seamount_3d_opening_nx2d.html) · [2-D Geometry PNG](scenarios/flank_seamount_3d_opening_nx2d.png) · [3-D Scene & Beam PNG](figures/scenes/flank_seamount_3d_opening_nx2d_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_seamount_3d_opening_nx2d.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_seamount_3d_opening_nx2d geometry](scenarios/flank_seamount_3d_opening_nx2d.png)](scenarios/flank_seamount_3d_opening_nx2d.png) | [![flank_seamount_3d_opening_nx2d 3-D scene and beam](figures/scenes/flank_seamount_3d_opening_nx2d_3d.png)](figures/scenes/flank_seamount_3d_opening_nx2d_3d.png) | [![flank_seamount_3d_opening_nx2d 2-D rays and signal](figures/scenes/flank_seamount_3d_opening_nx2d.png)](figures/scenes/flank_seamount_3d_opening_nx2d.png) |

### `flank_level_3d`

ILLUSTRATIVE (`sonar-d7sw`). Three targets at 5 km over a level 100 m bed (control: the tiers agree within 0.003 dB) and over a bed sloping 1° across the look (arrivals 0.4° up-slope, no level change), and their level-bed `eigenray` twin.

- **Sonar:** `flank_32` (flank, 32 ch, 6–10 kHz) · **Tier:** `eigenray3d` · **Pings:** 1 · **Scene:** 3-D `grid` bed, 3 scene items · **Simulated (`scenes/index.json`):** 222 eigenrays (48 3-D Bellhop3D rays)
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_level_3d.html) · [2-D Geometry PNG](scenarios/flank_level_3d.png) · [3-D Scene & Beam PNG](figures/scenes/flank_level_3d_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_level_3d.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_level_3d geometry](scenarios/flank_level_3d.png)](scenarios/flank_level_3d.png) | [![flank_level_3d 3-D scene and beam](figures/scenes/flank_level_3d_3d.png)](figures/scenes/flank_level_3d_3d.png) | [![flank_level_3d 2-D rays and signal](figures/scenes/flank_level_3d.png)](figures/scenes/flank_level_3d.png) |

### `flank_bank_3d`

ILLUSTRATIVE (`sonar-d7sw`). Three targets at 5 km over a level 100 m bed (control: the tiers agree within 0.003 dB) and over a bed sloping 1° across the look (arrivals 0.4° up-slope, no level change), and their level-bed `eigenray` twin.

- **Sonar:** `flank_32` (flank, 32 ch, 6–10 kHz) · **Tier:** `eigenray3d` · **Pings:** 1 · **Scene:** 3-D `grid` bed, 3 scene items · **Simulated (`scenes/index.json`):** 240 eigenrays (48 3-D Bellhop3D rays)
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_bank_3d.html) · [2-D Geometry PNG](scenarios/flank_bank_3d.png) · [3-D Scene & Beam PNG](figures/scenes/flank_bank_3d_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_bank_3d.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_bank_3d geometry](scenarios/flank_bank_3d.png)](scenarios/flank_bank_3d.png) | [![flank_bank_3d 3-D scene and beam](figures/scenes/flank_bank_3d_3d.png)](figures/scenes/flank_bank_3d_3d.png) | [![flank_bank_3d 2-D rays and signal](figures/scenes/flank_bank_3d.png)](figures/scenes/flank_bank_3d.png) |

### `flank_level_nx2d`

ILLUSTRATIVE (`sonar-d7sw`). Three targets at 5 km over a level 100 m bed (control: the tiers agree within 0.003 dB) and over a bed sloping 1° across the look (arrivals 0.4° up-slope, no level change), and their level-bed `eigenray` twin.

- **Sonar:** `flank_32` (flank, 32 ch, 6–10 kHz) · **Tier:** `eigenray` · **Pings:** 1 · **Scene:** depth 100 m, 3 scene items · **Bellhop 1-way TL (`transmission_loss.json`):** 61.4 dB at 4927 m, 50 m depth · **Simulated (`scenes/index.json`):** 228 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_level_nx2d.html) · [2-D Geometry PNG](scenarios/flank_level_nx2d.png) · [3-D Scene & Beam PNG](figures/scenes/flank_level_nx2d_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_level_nx2d.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_level_nx2d geometry](scenarios/flank_level_nx2d.png)](scenarios/flank_level_nx2d.png) | [![flank_level_nx2d 3-D scene and beam](figures/scenes/flank_level_nx2d_3d.png)](figures/scenes/flank_level_nx2d_3d.png) | [![flank_level_nx2d 2-D rays and signal](figures/scenes/flank_level_nx2d.png)](figures/scenes/flank_level_nx2d.png) |

### `flank_ridge_3d`

ILLUSTRATIVE (`sonar-d7sw`). A sill crossing the bearing at 45° (`bathymetry.ridge`), a target 5 km behind it: 3-D adds −0.2 dB; the twin is 1.9 dB louder for its own reasons.

- **Sonar:** `flank_32` (flank, 32 ch, 6–10 kHz) · **Tier:** `eigenray3d` · **Pings:** 1 · **Scene:** 3-D `grid` bed, 1 scene item · **Simulated (`scenes/index.json`):** 34 eigenrays (16 3-D Bellhop3D rays)
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_ridge_3d.html) · [2-D Geometry PNG](scenarios/flank_ridge_3d.png) · [3-D Scene & Beam PNG](figures/scenes/flank_ridge_3d_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_ridge_3d.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_ridge_3d geometry](scenarios/flank_ridge_3d.png)](scenarios/flank_ridge_3d.png) | [![flank_ridge_3d 3-D scene and beam](figures/scenes/flank_ridge_3d_3d.png)](figures/scenes/flank_ridge_3d_3d.png) | [![flank_ridge_3d 2-D rays and signal](figures/scenes/flank_ridge_3d.png)](figures/scenes/flank_ridge_3d.png) |

### `flank_ridge_nx2d`

ILLUSTRATIVE (`sonar-d7sw`). A sill crossing the bearing at 45° (`bathymetry.ridge`), a target 5 km behind it: 3-D adds −0.2 dB; the twin is 1.9 dB louder for its own reasons.

- **Sonar:** `flank_32` (flank, 32 ch, 6–10 kHz) · **Tier:** `eigenray` · **Pings:** 1 · **Scene:** depth 120 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 60.5 dB at 5000 m, 30 m depth · **Simulated (`scenes/index.json`):** 88 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_ridge_nx2d.html) · [2-D Geometry PNG](scenarios/flank_ridge_nx2d.png) · [3-D Scene & Beam PNG](figures/scenes/flank_ridge_nx2d_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_ridge_nx2d.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_ridge_nx2d geometry](scenarios/flank_ridge_nx2d.png)](scenarios/flank_ridge_nx2d.png) | [![flank_ridge_nx2d 3-D scene and beam](figures/scenes/flank_ridge_nx2d_3d.png)](figures/scenes/flank_ridge_nx2d_3d.png) | [![flank_ridge_nx2d 2-D rays and signal](figures/scenes/flank_ridge_nx2d.png)](figures/scenes/flank_ridge_nx2d.png) |

### `flank_canyon_3d`

ILLUSTRATIVE (`sonar-d7sw`). A canyon along the look direction (a trough, `bathymetry.ridge` with negative height), a target 5 km down its axis: 3-D is 6.2 dB louder one-way than N × 2-D; the cross-slope warning does not flag it.

- **Sonar:** `flank_32` (flank, 32 ch, 6–10 kHz) · **Tier:** `eigenray3d` · **Pings:** 1 · **Scene:** 3-D `grid` bed, 1 scene item · **Simulated (`scenes/index.json`):** 20 eigenrays (16 3-D Bellhop3D rays)
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_canyon_3d.html) · [2-D Geometry PNG](scenarios/flank_canyon_3d.png) · [3-D Scene & Beam PNG](figures/scenes/flank_canyon_3d_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_canyon_3d.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_canyon_3d geometry](scenarios/flank_canyon_3d.png)](scenarios/flank_canyon_3d.png) | [![flank_canyon_3d 3-D scene and beam](figures/scenes/flank_canyon_3d_3d.png)](figures/scenes/flank_canyon_3d_3d.png) | [![flank_canyon_3d 2-D rays and signal](figures/scenes/flank_canyon_3d.png)](figures/scenes/flank_canyon_3d.png) |

### `flank_canyon_nx2d`

ILLUSTRATIVE (`sonar-d7sw`). A canyon along the look direction (a trough, `bathymetry.ridge` with negative height), a target 5 km down its axis: 3-D is 6.2 dB louder one-way than N × 2-D; the cross-slope warning does not flag it.

- **Sonar:** `flank_32` (flank, 32 ch, 6–10 kHz) · **Tier:** `eigenray` · **Pings:** 1 · **Scene:** depth 250 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 63.9 dB at 5000 m, 50 m depth · **Simulated (`scenes/index.json`):** 36 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_canyon_nx2d.html) · [2-D Geometry PNG](scenarios/flank_canyon_nx2d.png) · [3-D Scene & Beam PNG](figures/scenes/flank_canyon_nx2d_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_canyon_nx2d.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_canyon_nx2d geometry](scenarios/flank_canyon_nx2d.png)](scenarios/flank_canyon_nx2d.png) | [![flank_canyon_nx2d 3-D scene and beam](figures/scenes/flank_canyon_nx2d_3d.png)](figures/scenes/flank_canyon_nx2d_3d.png) | [![flank_canyon_nx2d 2-D rays and signal](figures/scenes/flank_canyon_nx2d.png)](figures/scenes/flank_canyon_nx2d.png) |

### `flank_patrol_wind`

Wind twin of `flank_patrol` (sonar-h8wx): the 3 km patrol in 100 m with the site's wind on its surface bounces (the most surface-bounce loss of the 100 m scenes); the base stays the flat-surface control.

- **Sonar:** `flank_32` (flank, 32 ch, 6–10 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 100 m, 3 scene items · **Bellhop 1-way TL (`transmission_loss.json`):** 58.1 dB at 2857 m, 61.8 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_patrol_wind.html) · [2-D Geometry PNG](scenarios/flank_patrol_wind.png) · [3-D Scene & Beam PNG](figures/scenes/flank_patrol_wind_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_patrol_wind.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_patrol_wind geometry](scenarios/flank_patrol_wind.png)](scenarios/flank_patrol_wind.png) | [![flank_patrol_wind 3-D scene and beam](figures/scenes/flank_patrol_wind_3d.png)](figures/scenes/flank_patrol_wind_3d.png) | [![flank_patrol_wind 2-D rays and signal](figures/scenes/flank_patrol_wind.png)](figures/scenes/flank_patrol_wind.png) |

### `flank_seamount_3d_own3d`

ILLUSTRATIVE relief: `flank_seamount_3d` with the eigenrays from our own clean-room 3-D tracer (`propagation.paths: own3d`, sonar-0r95, opt-in) in place of Bellhop3D; the target's one-way level differs from Bellhop3D's by -0.16 dB (`docs/tasks/OWN_RAYS_3D.md` section 5.1).

- **Sonar:** `flank_32` (flank, 32 ch, 6–10 kHz) · **Tier:** `eigenray3d` · **Pings:** 1 · **Scene:** depth 200 m, 1 scene item, bed relief · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_seamount_3d_own3d.html) · [2-D Geometry PNG](scenarios/flank_seamount_3d_own3d.png) · [3-D Scene & Beam PNG](figures/scenes/flank_seamount_3d_own3d_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_seamount_3d_own3d.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_seamount_3d_own3d geometry](scenarios/flank_seamount_3d_own3d.png)](scenarios/flank_seamount_3d_own3d.png) | [![flank_seamount_3d_own3d 3-D scene and beam](figures/scenes/flank_seamount_3d_own3d_3d.png)](figures/scenes/flank_seamount_3d_own3d_3d.png) | [![flank_seamount_3d_own3d 2-D rays and signal](figures/scenes/flank_seamount_3d_own3d.png)](figures/scenes/flank_seamount_3d_own3d.png) |

## 5. TR 0702 validation and ASIAEX

| Scenario | Sonar & Band | Tier | Pings | Environment & Scene | Views |
| --- | --- | --- | --- | --- | --- |
| [`sst_pursuit`](#sst_pursuit) | `flank_32` (flank, 5 ch, 9.9 kHz) | `image_source` | 1 | depth 1275 m, 1 scene item | [Geometry](scenarios/sst_pursuit.png) · [3-D](figures/scenes/sst_pursuit_3d.png) · [Page](figures/scenes/sst_pursuit.png) · [WebGL](figures/scenes/sst_pursuit.html) · [Gallery](figures/sst_pursuit.png) |
| [`sst_asiaex`](#sst_asiaex) | `flank_32` (flank, 1 ch, 8 kHz) | `image_source` | 20 | depth 100 m, 1 one-way src | [Geometry](scenarios/sst_asiaex.png) · [3-D](figures/scenes/sst_asiaex_3d.png) · [Page](figures/scenes/sst_asiaex.png) · [WebGL](figures/scenes/sst_asiaex.html) · [Gallery](figures/sst_asiaex.png) |
| [`sst_echo_level`](#sst_echo_level) | `flank_32` (flank, 4 ch, 7–9 kHz) | `image_source` | 1 | depth 600 m, 1 scene item | [Geometry](scenarios/sst_echo_level.png) · [3-D](figures/scenes/sst_echo_level_3d.png) · [Page](figures/scenes/sst_echo_level.png) · [WebGL](figures/scenes/sst_echo_level.html) |
| [`sst_sediment_reverb`](#sst_sediment_reverb) | `flank_8` (flank, 8 ch, 20 kHz) | `free_field` | 6 | depth 20 m, reverb/noise only | [Geometry](scenarios/sst_sediment_reverb.png) · [3-D](figures/scenes/sst_sediment_reverb_3d.png) · [Page](figures/scenes/sst_sediment_reverb.png) · [WebGL](figures/scenes/sst_sediment_reverb.html) |
| [`asiaex_dahl_2004`](#asiaex_dahl_2004) | `flank_32` (flank, 1 ch, 8 kHz) | `image_source` | 20 | depth 105 m, 1 one-way src | [Geometry](scenarios/asiaex_dahl_2004.png) · [3-D](figures/scenes/asiaex_dahl_2004_3d.png) · [Page](figures/scenes/asiaex_dahl_2004.png) · [WebGL](figures/scenes/asiaex_dahl_2004.html) |
| [`asiaex_dahl_2004_realenv`](#asiaex_dahl_2004_realenv) | `flank_32` (flank, 1 ch, 8 kHz) | `eigenray` | 20 | depth 105 m, 1 one-way src, depth profile | [Geometry](scenarios/asiaex_dahl_2004_realenv.png) · [3-D](figures/scenes/asiaex_dahl_2004_realenv_3d.png) · [Page](figures/scenes/asiaex_dahl_2004_realenv.png) · [WebGL](figures/scenes/asiaex_dahl_2004_realenv.html) |

### `sst_pursuit`

The report's "Pursuit" example as far as it is described: a vehicle at 20 m/s chasing a three-highlight target; our own parameters.

- **Sonar:** `flank_32` (flank, 5 ch, 9.9 kHz) · **Tier:** `image_source` · **Pings:** 1 · **Scene:** depth 1275 m, 1 scene item · **Simulated (`scenes/index.json`):** 30 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/sst_pursuit.html) · [2-D Geometry PNG](scenarios/sst_pursuit.png) · [3-D Scene & Beam PNG](figures/scenes/sst_pursuit_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/sst_pursuit.png) · [Gallery Output PNG](figures/sst_pursuit.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![sst_pursuit geometry](scenarios/sst_pursuit.png)](scenarios/sst_pursuit.png) | [![sst_pursuit 3-D scene and beam](figures/scenes/sst_pursuit_3d.png)](figures/scenes/sst_pursuit_3d.png) | [![sst_pursuit 2-D rays and signal](figures/scenes/sst_pursuit.png)](figures/scenes/sst_pursuit.png) |

### `sst_asiaex`

The report's forward-scatter example: a 3 ms pulse at 8 kHz over about 500 m, now by a one-way source (`sources:`), no longer a relay point.

- **Sonar:** `flank_32` (flank, 1 ch, 8 kHz) · **Tier:** `image_source` · **Pings:** 20 · **Scene:** depth 100 m, 1 one-way src
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/sst_asiaex.html) · [2-D Geometry PNG](scenarios/sst_asiaex.png) · [3-D Scene & Beam PNG](figures/scenes/sst_asiaex_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/sst_asiaex.png) · [Gallery Output PNG](figures/sst_asiaex.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![sst_asiaex geometry](scenarios/sst_asiaex.png)](scenarios/sst_asiaex.png) | [![sst_asiaex 3-D scene and beam](figures/scenes/sst_asiaex_3d.png)](figures/scenes/sst_asiaex_3d.png) | [![sst_asiaex 2-D rays and signal](figures/scenes/sst_asiaex.png)](figures/scenes/sst_asiaex.png) |

### `sst_echo_level`

One highlight of known strength with one bounce per leg: the compressed echo against the sonar equation.

- **Sonar:** `flank_32` (flank, 4 ch, 7–9 kHz) · **Tier:** `image_source` · **Pings:** 1 · **Scene:** depth 600 m, 1 scene item · **Simulated (`scenes/index.json`):** 6 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/sst_echo_level.html) · [2-D Geometry PNG](scenarios/sst_echo_level.png) · [3-D Scene & Beam PNG](figures/scenes/sst_echo_level_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/sst_echo_level.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![sst_echo_level geometry](scenarios/sst_echo_level.png)](scenarios/sst_echo_level.png) | [![sst_echo_level 3-D scene and beam](figures/scenes/sst_echo_level_3d.png)](figures/scenes/sst_echo_level_3d.png) | [![sst_echo_level 2-D rays and signal](figures/scenes/sst_echo_level.png)](figures/scenes/sst_echo_level.png) |

### `sst_sediment_reverb`

Bottom reverberation from `medium_sand` against the integral of its scattering strength.

- **Sonar:** `flank_8` (flank, 8 ch, 20 kHz) · **Tier:** `free_field` · **Pings:** 6 · **Scene:** depth 20 m, reverb/noise only
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/sst_sediment_reverb.html) · [2-D Geometry PNG](scenarios/sst_sediment_reverb.png) · [3-D Scene & Beam PNG](figures/scenes/sst_sediment_reverb_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/sst_sediment_reverb.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![sst_sediment_reverb geometry](scenarios/sst_sediment_reverb.png)](scenarios/sst_sediment_reverb.png) | [![sst_sediment_reverb 3-D scene and beam](figures/scenes/sst_sediment_reverb_3d.png)](figures/scenes/sst_sediment_reverb_3d.png) | [![sst_sediment_reverb 2-D rays and signal](figures/scenes/sst_sediment_reverb.png)](figures/scenes/sst_sediment_reverb.png) |

### `asiaex_dahl_2004`

Dahl (2004)'s 2001 ASIAEX layout as printed: source 25 m, a hydrophone at 52 m, 467 m, 105 m of water, 3 ms CW at 8 kHz (20 kHz by override), wind 7 m/s, rms wave height 0.3 m.

- **Sonar:** `flank_32` (flank, 1 ch, 8 kHz) · **Tier:** `image_source` · **Pings:** 20 · **Scene:** depth 105 m, 1 one-way src
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/asiaex_dahl_2004.html) · [2-D Geometry PNG](scenarios/asiaex_dahl_2004.png) · [3-D Scene & Beam PNG](figures/scenes/asiaex_dahl_2004_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/asiaex_dahl_2004.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![asiaex_dahl_2004 geometry](scenarios/asiaex_dahl_2004.png)](scenarios/asiaex_dahl_2004.png) | [![asiaex_dahl_2004 3-D scene and beam](figures/scenes/asiaex_dahl_2004_3d.png)](figures/scenes/asiaex_dahl_2004_3d.png) | [![asiaex_dahl_2004 2-D rays and signal](figures/scenes/asiaex_dahl_2004.png)](figures/scenes/asiaex_dahl_2004.png) |

### `asiaex_dahl_2004_realenv`

Realistic-environment twin of `asiaex_dahl_2004` (sonar-umqd, 2026-12-08; a new file, the base unchanged): a profile of our shape inside Dahl's Fig. 3a range, 1528 to 1521 m/s (read from figure), flat printed 105 m bed; `eigenray`. Illustrative (ours): no site was measured.

- **Sonar:** `flank_32` (flank, 1 ch, 8 kHz) · **Tier:** `eigenray` · **Pings:** 20 · **Scene:** depth 105 m, 1 one-way src, depth profile · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/asiaex_dahl_2004_realenv.html) · [2-D Geometry PNG](scenarios/asiaex_dahl_2004_realenv.png) · [3-D Scene & Beam PNG](figures/scenes/asiaex_dahl_2004_realenv_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/asiaex_dahl_2004_realenv.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![asiaex_dahl_2004_realenv geometry](scenarios/asiaex_dahl_2004_realenv.png)](scenarios/asiaex_dahl_2004_realenv.png) | [![asiaex_dahl_2004_realenv 3-D scene and beam](figures/scenes/asiaex_dahl_2004_realenv_3d.png)](figures/scenes/asiaex_dahl_2004_realenv_3d.png) | [![asiaex_dahl_2004_realenv 2-D rays and signal](figures/scenes/asiaex_dahl_2004_realenv.png)](figures/scenes/asiaex_dahl_2004_realenv.png) |

## 6. Flank 27.5 kHz trials and the first long-range design

| Scenario | Sonar & Band | Tier | Pings | Environment & Scene | Views |
| --- | --- | --- | --- | --- | --- |
| [`flank_trial_100m`](#flank_trial_100m) | `flank_8` (flank, 8 ch, 20–35 kHz) | `eigenray` | 1 | depth 30 m, 1 scene item | [Geometry](scenarios/flank_trial_100m.png) · [3-D](figures/scenes/flank_trial_100m_3d.png) · [Page](figures/scenes/flank_trial_100m.png) · [WebGL](figures/scenes/flank_trial_100m.html) |
| [`flank_trial_1000m`](#flank_trial_1000m) | `flank_8` (flank, 8 ch, 20–35 kHz) | `eigenray` | 1 | depth 30 m, 1 scene item | [Geometry](scenarios/flank_trial_1000m.png) · [3-D](figures/scenes/flank_trial_1000m_3d.png) · [Page](figures/scenes/flank_trial_1000m.png) · [WebGL](figures/scenes/flank_trial_1000m.html) · [Gallery](figures/flank_trial_1000m.png) |
| [`flank_trial_1000m_realenv`](#flank_trial_1000m_realenv) | `flank_8` (flank, 8 ch, 20–35 kHz) | `eigenray` | 1 | depth 30 m, 1 scene item, depth profile, bed relief | [Geometry](scenarios/flank_trial_1000m_realenv.png) · [3-D](figures/scenes/flank_trial_1000m_realenv_3d.png) · [Page](figures/scenes/flank_trial_1000m_realenv.png) · [WebGL](figures/scenes/flank_trial_1000m_realenv.html) |
| [`flank_trial_2000m`](#flank_trial_2000m) | `flank_8` (flank, 8 ch, 20–35 kHz) | `eigenray` | 1 | depth 30 m, 1 scene item | [Geometry](scenarios/flank_trial_2000m.png) · [3-D](figures/scenes/flank_trial_2000m_3d.png) · [Page](figures/scenes/flank_trial_2000m.png) · [WebGL](figures/scenes/flank_trial_2000m.html) |
| [`flank_far_mover`](#flank_far_mover) | `flank_array` (flank, 32 ch, 6–10 kHz) | `eigenray` | 6 | depth 100 m, 1 scene item | [Geometry](scenarios/flank_far_mover.png) · [3-D](figures/scenes/flank_far_mover_3d.png) · [Page](figures/scenes/flank_far_mover.png) · [WebGL](figures/scenes/flank_far_mover.html) · [Gallery](figures/flank_far_mover.png) |
| [`flank_far_mover_doppler`](#flank_far_mover_doppler) | `flank_array` (flank, 32 ch, 6–10 kHz) | `eigenray` | 6 | depth 100 m, 1 scene item | [Geometry](scenarios/flank_far_mover_doppler.png) · [3-D](figures/scenes/flank_far_mover_doppler_3d.png) · [Page](figures/scenes/flank_far_mover_doppler.png) · [WebGL](figures/scenes/flank_far_mover_doppler.html) |

### `flank_trial_100m`

Eight hydrophones, 190 dB, a +10 dB target at each range in shallow water.

- **Sonar:** `flank_8` (flank, 8 ch, 20–35 kHz) · **Tier:** `eigenray` · **Pings:** 1 · **Scene:** depth 30 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 35.7 dB at 100 m, 15 m depth · **Simulated (`scenes/index.json`):** 32 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_trial_100m.html) · [2-D Geometry PNG](scenarios/flank_trial_100m.png) · [3-D Scene & Beam PNG](figures/scenes/flank_trial_100m_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_trial_100m.png) · [Hydrophone Audio Dir](figures/scenes/flank_trial_100m.audio)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_trial_100m geometry](scenarios/flank_trial_100m.png)](scenarios/flank_trial_100m.png) | [![flank_trial_100m 3-D scene and beam](figures/scenes/flank_trial_100m_3d.png)](figures/scenes/flank_trial_100m_3d.png) | [![flank_trial_100m 2-D rays and signal](figures/scenes/flank_trial_100m.png)](figures/scenes/flank_trial_100m.png) |

### `flank_trial_1000m`

Eight hydrophones, 190 dB, a +10 dB target at each range in shallow water.

- **Sonar:** `flank_8` (flank, 8 ch, 20–35 kHz) · **Tier:** `eigenray` · **Pings:** 1 · **Scene:** depth 30 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 48.5 dB at 1000 m, 15 m depth · **Simulated (`scenes/index.json`):** 64 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_trial_1000m.html) · [2-D Geometry PNG](scenarios/flank_trial_1000m.png) · [3-D Scene & Beam PNG](figures/scenes/flank_trial_1000m_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_trial_1000m.png) · [Gallery Output PNG](figures/flank_trial_1000m.png) · [Gallery GIF](figures/flank_trial_1000m.gif)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_trial_1000m geometry](scenarios/flank_trial_1000m.png)](scenarios/flank_trial_1000m.png) | [![flank_trial_1000m 3-D scene and beam](figures/scenes/flank_trial_1000m_3d.png)](figures/scenes/flank_trial_1000m_3d.png) | [![flank_trial_1000m 2-D rays and signal](figures/scenes/flank_trial_1000m.png)](figures/scenes/flank_trial_1000m.png) |

### `flank_trial_1000m_realenv`

Realistic-environment twin of `flank_trial_1000m` (sonar-umqd, 2026-12-08; a new file, the base unchanged): winter mixed water (ours, 1481.8 to 1482.3 m/s), a bed shoaling from 30 to 26 m towards the target, N x 2-D paths and bistatic reverberation over it; `eigenray`. Illustrative (ours): no site was measured.

- **Sonar:** `flank_8` (flank, 8 ch, 20–35 kHz) · **Tier:** `eigenray` · **Pings:** 1 · **Scene:** depth 30 m, 1 scene item, depth profile, bed relief · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_trial_1000m_realenv.html) · [2-D Geometry PNG](scenarios/flank_trial_1000m_realenv.png) · [3-D Scene & Beam PNG](figures/scenes/flank_trial_1000m_realenv_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_trial_1000m_realenv.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_trial_1000m_realenv geometry](scenarios/flank_trial_1000m_realenv.png)](scenarios/flank_trial_1000m_realenv.png) | [![flank_trial_1000m_realenv 3-D scene and beam](figures/scenes/flank_trial_1000m_realenv_3d.png)](figures/scenes/flank_trial_1000m_realenv_3d.png) | [![flank_trial_1000m_realenv 2-D rays and signal](figures/scenes/flank_trial_1000m_realenv.png)](figures/scenes/flank_trial_1000m_realenv.png) |

### `flank_trial_2000m`

Eight hydrophones, 190 dB, a +10 dB target at each range in shallow water.

- **Sonar:** `flank_8` (flank, 8 ch, 20–35 kHz) · **Tier:** `eigenray` · **Pings:** 1 · **Scene:** depth 30 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 52.9 dB at 2000 m, 15 m depth · **Simulated (`scenes/index.json`):** 96 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_trial_2000m.html) · [2-D Geometry PNG](scenarios/flank_trial_2000m.png) · [3-D Scene & Beam PNG](figures/scenes/flank_trial_2000m_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_trial_2000m.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_trial_2000m geometry](scenarios/flank_trial_2000m.png)](scenarios/flank_trial_2000m.png) | [![flank_trial_2000m 3-D scene and beam](figures/scenes/flank_trial_2000m_3d.png)](figures/scenes/flank_trial_2000m_3d.png) | [![flank_trial_2000m 2-D rays and signal](figures/scenes/flank_trial_2000m.png)](figures/scenes/flank_trial_2000m.png) |

### `flank_far_mover`

32 hydrophones in the 6 to 10 kHz band against a ship-sized mover at 6 km, ownship at 1.5 m/s.

- **Sonar:** `flank_array` (flank, 32 ch, 6–10 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 100 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 62.7 dB at 6053 m, 4 m depth · **Simulated (`scenes/index.json`):** 320 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_far_mover.html) · [2-D Geometry PNG](scenarios/flank_far_mover.png) · [3-D Scene & Beam PNG](figures/scenes/flank_far_mover_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_far_mover.png) · [Gallery Output PNG](figures/flank_far_mover.png) · [Gallery GIF](figures/flank_far_mover.gif)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_far_mover geometry](scenarios/flank_far_mover.png)](scenarios/flank_far_mover.png) | [![flank_far_mover 3-D scene and beam](figures/scenes/flank_far_mover_3d.png)](figures/scenes/flank_far_mover_3d.png) | [![flank_far_mover 2-D rays and signal](figures/scenes/flank_far_mover.png)](figures/scenes/flank_far_mover.png) |

### `flank_far_mover_doppler`

`flank_far_mover` with the train of `flank_patrol_doppler` (8 kHz Hann tone, then the 6-10 kHz sweep; half the energy each; peak 1.0 dB higher).

- **Sonar:** `flank_array` (flank, 32 ch, 6–10 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 100 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 62.7 dB at 6053 m, 4 m depth · **Simulated (`scenes/index.json`):** 320 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_far_mover_doppler.html) · [2-D Geometry PNG](scenarios/flank_far_mover_doppler.png) · [3-D Scene & Beam PNG](figures/scenes/flank_far_mover_doppler_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_far_mover_doppler.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_far_mover_doppler geometry](scenarios/flank_far_mover_doppler.png)](scenarios/flank_far_mover_doppler.png) | [![flank_far_mover_doppler 3-D scene and beam](figures/scenes/flank_far_mover_doppler_3d.png)](figures/scenes/flank_far_mover_doppler_3d.png) | [![flank_far_mover_doppler 2-D rays and signal](figures/scenes/flank_far_mover_doppler.png)](figures/scenes/flank_far_mover_doppler.png) |

## 7. The 12 km design

**Array and projector (2026-12-03; D-320 to D-322).** The three-row scenes here run the **default** face, `flank_long_range_3row` (3 x 32 at 0.15 m, 96 channels; build `flank_face_3x32`). The **alternate** 3 x 40 face (40 at 0.09 m, 3.6 m rows, 120 channels; builds `flank_face_3x40`, `_2ring`, `_4ring`, `_8k`, `_ss5`) has no scenario of its own: it was measured on `flank_12km_deep_sea_state_5` by putting a build's sonar in place of the scene's (`docs/tasks/FACE_3X40_STUDY.md`, `docs/tasks/face3x40_deep12_eval.json`). The projector is a Neptune T170 free-flooded ring (D-320; one ring 197 dB on the baseline, a vertical stack of two on the sea-state-5 alternate; level via secondary, unconfirmed), at the bottom centre of the face, lever arm `[0, 0, 1]` m (D-321; the owner's statement, the exact offset unconfirmed). The scene figures of the ten scenes on the face sonars (`flank_12km_2row`, `flank_12km_3row`, `flank_12km_deep`, `flank_12km_deep_sea_state_5`, `flank_elevation_free`, `flank_elevation_rehearsal`, `flank_elevation_shallow`, `flank_elevation_short_range`, `flank_face_2row_shallow`, `flank_passive_moving_ships`) were redrawn on 2026-12-03 with the projector at `[0, 0, 1]` m (`tools/scenario_beams_3d.py`, `tools/scenario_view.py --3d --three cdn --audio none`, on a CPU; their 2-D pages are about 10 px narrower than the GPU job's for font metrics alone); before, they drew it at the old placeholder `[4, 0, 0]` m. The geometry diagrams (`docs/scenarios/`) do not draw the projector and are unchanged. The one-row scenes on `flank_long_range` keep that base file's own lever arm `[0, 0, 1.5]` m.

| Scenario | Sonar & Band | Tier | Pings | Environment & Scene | Views |
| --- | --- | --- | --- | --- | --- |
| [`flank_12km`](#flank_12km) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 100 m, 1 scene item | [Geometry](scenarios/flank_12km.png) · [3-D](figures/scenes/flank_12km_3d.png) · [Page](figures/scenes/flank_12km.png) · [WebGL](figures/scenes/flank_12km.html) · [Gallery](figures/flank_12km.png) |
| [`flank_12km_2row`](#flank_12km_2row) | `flank_long_range_2row` (flank, 64 ch, 4–6 kHz) | `eigenray` | 6 | depth 100 m, 1 scene item | [Geometry](scenarios/flank_12km_2row.png) · [3-D](figures/scenes/flank_12km_2row_3d.png) · [Page](figures/scenes/flank_12km_2row.png) · [WebGL](figures/scenes/flank_12km_2row.html) |
| [`flank_12km_3row`](#flank_12km_3row) | `flank_long_range_3row` (flank, 96 ch, 4–6 kHz) | `eigenray` | 6 | depth 100 m, 1 scene item | [Geometry](scenarios/flank_12km_3row.png) · [3-D](figures/scenes/flank_12km_3row_3d.png) · [Page](figures/scenes/flank_12km_3row.png) · [WebGL](figures/scenes/flank_12km_3row.html) |
| [`flank_12km_doppler`](#flank_12km_doppler) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 100 m, 1 scene item | [Geometry](scenarios/flank_12km_doppler.png) · [3-D](figures/scenes/flank_12km_doppler_3d.png) · [Page](figures/scenes/flank_12km_doppler.png) · [WebGL](figures/scenes/flank_12km_doppler.html) |
| [`flank_12km_two_ships`](#flank_12km_two_ships) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 100 m, 2 scene items | [Geometry](scenarios/flank_12km_two_ships.png) · [3-D](figures/scenes/flank_12km_two_ships_3d.png) · [Page](figures/scenes/flank_12km_two_ships.png) · [WebGL](figures/scenes/flank_12km_two_ships.html) |
| [`flank_12km_large_submerged`](#flank_12km_large_submerged) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 100 m, 3 scene items | [Geometry](scenarios/flank_12km_large_submerged.png) · [3-D](figures/scenes/flank_12km_large_submerged_3d.png) · [Page](figures/scenes/flank_12km_large_submerged.png) · [WebGL](figures/scenes/flank_12km_large_submerged.html) |
| [`flank_12km_large_submerged_tone`](#flank_12km_large_submerged_tone) | `flank_long_range` (flank, 32 ch, 4–6.6 kHz) | `eigenray` | 6 | depth 100 m, 3 scene items | [Geometry](scenarios/flank_12km_large_submerged_tone.png) · [3-D](figures/scenes/flank_12km_large_submerged_tone_3d.png) · [Page](figures/scenes/flank_12km_large_submerged_tone.png) · [WebGL](figures/scenes/flank_12km_large_submerged_tone.html) |
| [`flank_12km_deep`](#flank_12km_deep) | `flank_long_range_3row` (flank, 96 ch, 4–6 kHz) | `image_source` | 6 | deep (no bottom), 5 scene items | [Geometry](scenarios/flank_12km_deep.png) · [3-D](figures/scenes/flank_12km_deep_3d.png) · [Page](figures/scenes/flank_12km_deep.png) · [WebGL](figures/scenes/flank_12km_deep.html) |
| [`flank_12km_deep_sea_state_5`](#flank_12km_deep_sea_state_5) | `flank_long_range_3row` (flank, 96 ch, 4–6 kHz) | `image_source` | 6 | deep (no bottom), 5 scene items | [Geometry](scenarios/flank_12km_deep_sea_state_5.png) · [3-D](figures/scenes/flank_12km_deep_sea_state_5_3d.png) · [Page](figures/scenes/flank_12km_deep_sea_state_5.png) · [WebGL](figures/scenes/flank_12km_deep_sea_state_5.html) |
| [`flank_env_winter_sand_200m`](#flank_env_winter_sand_200m) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 200 m, 1 scene item | [Geometry](scenarios/flank_env_winter_sand_200m.png) · [3-D](figures/scenes/flank_env_winter_sand_200m_3d.png) · [Page](figures/scenes/flank_env_winter_sand_200m.png) · [WebGL](figures/scenes/flank_env_winter_sand_200m.html) · [Gallery](figures/flank_env_winter_sand_200m.png) |
| [`flank_env_summer_mud_60m`](#flank_env_summer_mud_60m) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 60 m, 1 scene item | [Geometry](scenarios/flank_env_summer_mud_60m.png) · [3-D](figures/scenes/flank_env_summer_mud_60m_3d.png) · [Page](figures/scenes/flank_env_summer_mud_60m.png) · [WebGL](figures/scenes/flank_env_summer_mud_60m.html) · [Gallery](figures/flank_env_summer_mud_60m.png) |
| [`flank_env_gravel_30m`](#flank_env_gravel_30m) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 30 m, 1 scene item | [Geometry](scenarios/flank_env_gravel_30m.png) · [3-D](figures/scenes/flank_env_gravel_30m_3d.png) · [Page](figures/scenes/flank_env_gravel_30m.png) · [WebGL](figures/scenes/flank_env_gravel_30m.html) · [Gallery](figures/flank_env_gravel_30m.png) |
| [`flank_env_deep_silt_1000m`](#flank_env_deep_silt_1000m) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 1000 m, 1 scene item | [Geometry](scenarios/flank_env_deep_silt_1000m.png) · [3-D](figures/scenes/flank_env_deep_silt_1000m_3d.png) · [Page](figures/scenes/flank_env_deep_silt_1000m.png) · [WebGL](figures/scenes/flank_env_deep_silt_1000m.html) · [Gallery](figures/flank_env_deep_silt_1000m.png) |
| [`flank_short_range_mode`](#flank_short_range_mode) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `free_field` | 10 (alt. short) | free field, 3 scene items | [Geometry](scenarios/flank_short_range_mode.png) · [3-D](figures/scenes/flank_short_range_mode_3d.png) · [Page](figures/scenes/flank_short_range_mode.png) · [WebGL](figures/scenes/flank_short_range_mode.html) |
| [`flank_12km_ocean_front`](#flank_12km_ocean_front) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 4 | depth 160 m, 2.5-D NE ocean front + GM internal waves | [Geometry](scenarios/flank_12km_ocean_front.png) · [3-D](figures/scenes/flank_12km_ocean_front_3d.png) · [Page](figures/scenes/flank_12km_ocean_front.png) · [WebGL](figures/scenes/flank_12km_ocean_front.html) |
| [`flank_passive_moving_ships`](#flank_passive_moving_ships) | `flank_long_range_3row` (flank, 96 ch, 4–6 kHz) | `free_field` (passive) | 4 | passive (`transmit: false`), 2 moving ship radiators | [Geometry](scenarios/flank_passive_moving_ships.png) · [3-D](figures/scenes/flank_passive_moving_ships_3d.png) · [Page](figures/scenes/flank_passive_moving_ships.png) · [WebGL](figures/scenes/flank_passive_moving_ships.html) |
| [`flank_passive_moving_ships_realenv`](#flank_passive_moving_ships_realenv) | `flank_long_range_3row` (flank, 96 ch, 4–6 kHz) | `eigenray` | 4 | passive (`transmit: false`), 2 moving ship radiators, depth profile, bed relief | [Geometry](scenarios/flank_passive_moving_ships_realenv.png) · [3-D](figures/scenes/flank_passive_moving_ships_realenv_3d.png) · [Page](figures/scenes/flank_passive_moving_ships_realenv.png) · [WebGL](figures/scenes/flank_passive_moving_ships_realenv.html) |
| [`flank_12km_wind`](#flank_12km_wind) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 100 m, 1 scene item | [Geometry](scenarios/flank_12km_wind.png) · [3-D](figures/scenes/flank_12km_wind_3d.png) · [Page](figures/scenes/flank_12km_wind.png) · [WebGL](figures/scenes/flank_12km_wind.html) |
| [`flank_12km_ocean_front_wind`](#flank_12km_ocean_front_wind) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 4 | depth 400 m, 2 scene items, depth profile | [Geometry](scenarios/flank_12km_ocean_front_wind.png) · [3-D](figures/scenes/flank_12km_ocean_front_wind_3d.png) · [Page](figures/scenes/flank_12km_ocean_front_wind.png) · [WebGL](figures/scenes/flank_12km_ocean_front_wind.html) |
| [`flank_env_winter_sand_200m_wind`](#flank_env_winter_sand_200m_wind) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 200 m, 1 scene item, depth profile | [Geometry](scenarios/flank_env_winter_sand_200m_wind.png) · [3-D](figures/scenes/flank_env_winter_sand_200m_wind_3d.png) · [Page](figures/scenes/flank_env_winter_sand_200m_wind.png) · [WebGL](figures/scenes/flank_env_winter_sand_200m_wind.html) |
| [`flank_env_summer_mud_60m_wind`](#flank_env_summer_mud_60m_wind) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 60 m, 1 scene item, depth profile | [Geometry](scenarios/flank_env_summer_mud_60m_wind.png) · [3-D](figures/scenes/flank_env_summer_mud_60m_wind_3d.png) · [Page](figures/scenes/flank_env_summer_mud_60m_wind.png) · [WebGL](figures/scenes/flank_env_summer_mud_60m_wind.html) |
| [`flank_env_gravel_30m_wind`](#flank_env_gravel_30m_wind) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 30 m, 1 scene item | [Geometry](scenarios/flank_env_gravel_30m_wind.png) · [3-D](figures/scenes/flank_env_gravel_30m_wind_3d.png) · [Page](figures/scenes/flank_env_gravel_30m_wind.png) · [WebGL](figures/scenes/flank_env_gravel_30m_wind.html) |
| [`flank_env_deep_silt_1000m_wind`](#flank_env_deep_silt_1000m_wind) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 1000 m, 1 scene item, depth profile | [Geometry](scenarios/flank_env_deep_silt_1000m_wind.png) · [3-D](figures/scenes/flank_env_deep_silt_1000m_wind_3d.png) · [Page](figures/scenes/flank_env_deep_silt_1000m_wind.png) · [WebGL](figures/scenes/flank_env_deep_silt_1000m_wind.html) |
| [`flank_12km_summer_profile`](#flank_12km_summer_profile) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 100 m, 1 scene item, depth profile | [Geometry](scenarios/flank_12km_summer_profile.png) · [3-D](figures/scenes/flank_12km_summer_profile_3d.png) · [Page](figures/scenes/flank_12km_summer_profile.png) · [WebGL](figures/scenes/flank_12km_summer_profile.html) |
| [`flank_12km_winter_profile`](#flank_12km_winter_profile) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 100 m, 1 scene item, depth profile | [Geometry](scenarios/flank_12km_winter_profile.png) · [3-D](figures/scenes/flank_12km_winter_profile_3d.png) · [Page](figures/scenes/flank_12km_winter_profile.png) · [WebGL](figures/scenes/flank_12km_winter_profile.html) |
| [`flank_bottom_chalk`](#flank_bottom_chalk) | `flank_face_1row` (flank, 32 ch, 4–6 kHz) | `image_source` | 1 | depth 60 m, 1 scene item | [Geometry](scenarios/flank_bottom_chalk.png) · [3-D](figures/scenes/flank_bottom_chalk_3d.png) · [Page](figures/scenes/flank_bottom_chalk.png) · [WebGL](figures/scenes/flank_bottom_chalk.html) |
| [`flank_bottom_moraine`](#flank_bottom_moraine) | `flank_face_1row` (flank, 32 ch, 4–6 kHz) | `image_source` | 1 | depth 60 m, 1 scene item | [Geometry](scenarios/flank_bottom_moraine.png) · [3-D](figures/scenes/flank_bottom_moraine_3d.png) · [Page](figures/scenes/flank_bottom_moraine.png) · [WebGL](figures/scenes/flank_bottom_moraine.html) |
| [`flank_rain_25mmh`](#flank_rain_25mmh) | `flank_face_1row` (flank, 32 ch, 4–6 kHz) | `image_source` | 1 | depth 100 m, 1 scene item, rain 25 mm/h | [Geometry](scenarios/flank_rain_25mmh.png) · [3-D](figures/scenes/flank_rain_25mmh_3d.png) · [Page](figures/scenes/flank_rain_25mmh.png) · [WebGL](figures/scenes/flank_rain_25mmh.html) |
| [`flank_rain_100mmh`](#flank_rain_100mmh) | `flank_face_1row` (flank, 32 ch, 4–6 kHz) | `image_source` | 1 | depth 100 m, 1 scene item, rain 100 mm/h | [Geometry](scenarios/flank_rain_100mmh.png) · [3-D](figures/scenes/flank_rain_100mmh_3d.png) · [Page](figures/scenes/flank_rain_100mmh.png) · [WebGL](figures/scenes/flank_rain_100mmh.html) |
| [`flank_deep_chen_millero`](#flank_deep_chen_millero) | `flank_face_1row` (flank, 32 ch, 4–6 kHz) | `eigenray` | 1 | depth 1000 m, 1 scene item, depth profile | [Geometry](scenarios/flank_deep_chen_millero.png) · [3-D](figures/scenes/flank_deep_chen_millero_3d.png) · [Page](figures/scenes/flank_deep_chen_millero.png) · [WebGL](figures/scenes/flank_deep_chen_millero.html) |
| [`flank_12km_woa_boston_mass_bay_summer`](#flank_12km_woa_boston_mass_bay_summer) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 80 m, 1 scene item, depth profile | [Geometry](scenarios/flank_12km_woa_boston_mass_bay_summer.png) · [3-D](figures/scenes/flank_12km_woa_boston_mass_bay_summer_3d.png) · [Page](figures/scenes/flank_12km_woa_boston_mass_bay_summer.png) · [WebGL](figures/scenes/flank_12km_woa_boston_mass_bay_summer.html) |
| [`flank_12km_woa_boston_mass_bay_winter`](#flank_12km_woa_boston_mass_bay_winter) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 80 m, 1 scene item, depth profile | [Geometry](scenarios/flank_12km_woa_boston_mass_bay_winter.png) · [3-D](figures/scenes/flank_12km_woa_boston_mass_bay_winter_3d.png) · [Page](figures/scenes/flank_12km_woa_boston_mass_bay_winter.png) · [WebGL](figures/scenes/flank_12km_woa_boston_mass_bay_winter.html) |
| [`flank_12km_woa_giuk_denmark_strait_summer`](#flank_12km_woa_giuk_denmark_strait_summer) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 600 m, 1 scene item, depth profile | [Geometry](scenarios/flank_12km_woa_giuk_denmark_strait_summer.png) · [3-D](figures/scenes/flank_12km_woa_giuk_denmark_strait_summer_3d.png) · [Page](figures/scenes/flank_12km_woa_giuk_denmark_strait_summer.png) · [WebGL](figures/scenes/flank_12km_woa_giuk_denmark_strait_summer.html) |
| [`flank_12km_woa_giuk_denmark_strait_winter`](#flank_12km_woa_giuk_denmark_strait_winter) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 600 m, 1 scene item, depth profile | [Geometry](scenarios/flank_12km_woa_giuk_denmark_strait_winter.png) · [3-D](figures/scenes/flank_12km_woa_giuk_denmark_strait_winter_3d.png) · [Page](figures/scenes/flank_12km_woa_giuk_denmark_strait_winter.png) · [WebGL](figures/scenes/flank_12km_woa_giuk_denmark_strait_winter.html) |
| [`flank_12km_woa_giuk_iceland_faroe_summer`](#flank_12km_woa_giuk_iceland_faroe_summer) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 450 m, 1 scene item, depth profile | [Geometry](scenarios/flank_12km_woa_giuk_iceland_faroe_summer.png) · [3-D](figures/scenes/flank_12km_woa_giuk_iceland_faroe_summer_3d.png) · [Page](figures/scenes/flank_12km_woa_giuk_iceland_faroe_summer.png) · [WebGL](figures/scenes/flank_12km_woa_giuk_iceland_faroe_summer.html) |
| [`flank_12km_woa_giuk_iceland_faroe_winter`](#flank_12km_woa_giuk_iceland_faroe_winter) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 450 m, 1 scene item, depth profile | [Geometry](scenarios/flank_12km_woa_giuk_iceland_faroe_winter.png) · [3-D](figures/scenes/flank_12km_woa_giuk_iceland_faroe_winter_3d.png) · [Page](figures/scenes/flank_12km_woa_giuk_iceland_faroe_winter.png) · [WebGL](figures/scenes/flank_12km_woa_giuk_iceland_faroe_winter.html) |
| [`flank_12km_woa_med_east_levantine_summer`](#flank_12km_woa_med_east_levantine_summer) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 120 m, 1 scene item, depth profile | [Geometry](scenarios/flank_12km_woa_med_east_levantine_summer.png) · [3-D](figures/scenes/flank_12km_woa_med_east_levantine_summer_3d.png) · [Page](figures/scenes/flank_12km_woa_med_east_levantine_summer.png) · [WebGL](figures/scenes/flank_12km_woa_med_east_levantine_summer.html) |
| [`flank_12km_woa_med_east_levantine_winter`](#flank_12km_woa_med_east_levantine_winter) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 120 m, 1 scene item, depth profile | [Geometry](scenarios/flank_12km_woa_med_east_levantine_winter.png) · [3-D](figures/scenes/flank_12km_woa_med_east_levantine_winter_3d.png) · [Page](figures/scenes/flank_12km_woa_med_east_levantine_winter.png) · [WebGL](figures/scenes/flank_12km_woa_med_east_levantine_winter.html) |
| [`flank_12km_woa_med_west_gulf_of_lion_summer`](#flank_12km_woa_med_west_gulf_of_lion_summer) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 90 m, 1 scene item, depth profile | [Geometry](scenarios/flank_12km_woa_med_west_gulf_of_lion_summer.png) · [3-D](figures/scenes/flank_12km_woa_med_west_gulf_of_lion_summer_3d.png) · [Page](figures/scenes/flank_12km_woa_med_west_gulf_of_lion_summer.png) · [WebGL](figures/scenes/flank_12km_woa_med_west_gulf_of_lion_summer.html) |
| [`flank_12km_woa_med_west_gulf_of_lion_winter`](#flank_12km_woa_med_west_gulf_of_lion_winter) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 90 m, 1 scene item, depth profile | [Geometry](scenarios/flank_12km_woa_med_west_gulf_of_lion_winter.png) · [3-D](figures/scenes/flank_12km_woa_med_west_gulf_of_lion_winter_3d.png) · [Page](figures/scenes/flank_12km_woa_med_west_gulf_of_lion_winter.png) · [WebGL](figures/scenes/flank_12km_woa_med_west_gulf_of_lion_winter.html) |
| [`flank_12km_woa_sydney_shelf_summer`](#flank_12km_woa_sydney_shelf_summer) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 120 m, 1 scene item, depth profile | [Geometry](scenarios/flank_12km_woa_sydney_shelf_summer.png) · [3-D](figures/scenes/flank_12km_woa_sydney_shelf_summer_3d.png) · [Page](figures/scenes/flank_12km_woa_sydney_shelf_summer.png) · [WebGL](figures/scenes/flank_12km_woa_sydney_shelf_summer.html) |
| [`flank_12km_woa_sydney_shelf_winter`](#flank_12km_woa_sydney_shelf_winter) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 120 m, 1 scene item, depth profile | [Geometry](scenarios/flank_12km_woa_sydney_shelf_winter.png) · [3-D](figures/scenes/flank_12km_woa_sydney_shelf_winter_3d.png) · [Page](figures/scenes/flank_12km_woa_sydney_shelf_winter.png) · [WebGL](figures/scenes/flank_12km_woa_sydney_shelf_winter.html) |
| [`flank_env_winter_sand_200m_woa`](#flank_env_winter_sand_200m_woa) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 200 m, 1 scene item, depth profile | [Geometry](scenarios/flank_env_winter_sand_200m_woa.png) · [3-D](figures/scenes/flank_env_winter_sand_200m_woa_3d.png) · [Page](figures/scenes/flank_env_winter_sand_200m_woa.png) · [WebGL](figures/scenes/flank_env_winter_sand_200m_woa.html) |
| [`flank_env_summer_mud_60m_woa`](#flank_env_summer_mud_60m_woa) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 75 m, 1 scene item, depth profile | [Geometry](scenarios/flank_env_summer_mud_60m_woa.png) · [3-D](figures/scenes/flank_env_summer_mud_60m_woa_3d.png) · [Page](figures/scenes/flank_env_summer_mud_60m_woa.png) · [WebGL](figures/scenes/flank_env_summer_mud_60m_woa.html) |
| [`flank_env_gravel_30m_woa`](#flank_env_gravel_30m_woa) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 30 m, 1 scene item, depth profile | [Geometry](scenarios/flank_env_gravel_30m_woa.png) · [3-D](figures/scenes/flank_env_gravel_30m_woa_3d.png) · [Page](figures/scenes/flank_env_gravel_30m_woa.png) · [WebGL](figures/scenes/flank_env_gravel_30m_woa.html) |
| [`flank_env_deep_silt_1000m_woa`](#flank_env_deep_silt_1000m_woa) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 1000 m, 1 scene item, depth profile | [Geometry](scenarios/flank_env_deep_silt_1000m_woa.png) · [3-D](figures/scenes/flank_env_deep_silt_1000m_woa_3d.png) · [Page](figures/scenes/flank_env_deep_silt_1000m_woa.png) · [WebGL](figures/scenes/flank_env_deep_silt_1000m_woa.html) |
| [`flank_12km_gaussbeam`](#flank_12km_gaussbeam) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 100 m, 1 scene item | [Geometry](scenarios/flank_12km_gaussbeam.png) · [3-D](figures/scenes/flank_12km_gaussbeam_3d.png) · [Page](figures/scenes/flank_12km_gaussbeam.png) · [WebGL](figures/scenes/flank_12km_gaussbeam.html) |
| [`flank_12km_txpattern`](#flank_12km_txpattern) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 100 m, 1 scene item | [Geometry](scenarios/flank_12km_txpattern.png) · [3-D](figures/scenes/flank_12km_txpattern_3d.png) · [Page](figures/scenes/flank_12km_txpattern.png) · [WebGL](figures/scenes/flank_12km_txpattern.html) |
| [`flank_env_summer_mud_60m_spline`](#flank_env_summer_mud_60m_spline) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 60 m, 1 scene item, depth profile | [Geometry](scenarios/flank_env_summer_mud_60m_spline.png) · [3-D](figures/scenes/flank_env_summer_mud_60m_spline_3d.png) · [Page](figures/scenes/flank_env_summer_mud_60m_spline.png) · [WebGL](figures/scenes/flank_env_summer_mud_60m_spline.html) |
| [`flank_12km_summer_profile_unmeasured`](#flank_12km_summer_profile_unmeasured) | `flank_long_range` (flank, 32 ch, 4–6 kHz) | `eigenray` | 6 | depth 100 m, 1 scene item, depth profile | [Geometry](scenarios/flank_12km_summer_profile_unmeasured.png) · [3-D](figures/scenes/flank_12km_summer_profile_unmeasured_3d.png) · [Page](figures/scenes/flank_12km_summer_profile_unmeasured.png) · [WebGL](figures/scenes/flank_12km_summer_profile_unmeasured.html) |

### `flank_12km`

A ship-sized mover (+25 dB, a placeholder) at 12 km in 100 m of isovelocity water over sand; one row.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 100 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 67.2 dB at 12027 m, 4 m depth · **Simulated (`scenes/index.json`):** 640 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km.html) · [2-D Geometry PNG](scenarios/flank_12km.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km.png) · [Gallery Output PNG](figures/flank_12km.png) · [Gallery GIF](figures/flank_12km.gif)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km geometry](scenarios/flank_12km.png)](scenarios/flank_12km.png) | [![flank_12km 3-D scene and beam](figures/scenes/flank_12km_3d.png)](figures/scenes/flank_12km_3d.png) | [![flank_12km 2-D rays and signal](figures/scenes/flank_12km.png)](figures/scenes/flank_12km.png) |

### `flank_12km_2row`

The same with two stacked rows on the face (outer rows 1.5 m apart); the ship 4 m deep.

- **Sonar:** `flank_long_range_2row` (flank, 64 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 100 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 67.2 dB at 12027 m, 4 m depth · **Simulated (`scenes/index.json`):** 640 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_2row.html) · [2-D Geometry PNG](scenarios/flank_12km_2row.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_2row_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_2row.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_2row geometry](scenarios/flank_12km_2row.png)](scenarios/flank_12km_2row.png) | [![flank_12km_2row 3-D scene and beam](figures/scenes/flank_12km_2row_3d.png)](figures/scenes/flank_12km_2row_3d.png) | [![flank_12km_2row 2-D rays and signal](figures/scenes/flank_12km_2row.png)](figures/scenes/flank_12km_2row.png) |

### `flank_12km_3row`

The same with three rows. Needs Bellhop.

- **Sonar:** `flank_long_range_3row` (flank, 96 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 100 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 67.2 dB at 12027 m, 4 m depth · **Simulated (`scenes/index.json`):** 640 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_3row.html) · [2-D Geometry PNG](scenarios/flank_12km_3row.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_3row_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_3row.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_3row geometry](scenarios/flank_12km_3row.png)](scenarios/flank_12km_3row.png) | [![flank_12km_3row 3-D scene and beam](figures/scenes/flank_12km_3row_3d.png)](figures/scenes/flank_12km_3row_3d.png) | [![flank_12km_3row 2-D rays and signal](figures/scenes/flank_12km_3row.png)](figures/scenes/flank_12km_3row.png) |

### `flank_12km_doppler`

`flank_12km` with a 1 s Hann tone at 5 kHz, then the 4-6 kHz sweep (half the energy each; peak 1.0 dB higher; the ping 2 s: twice the duty the 1 s sweep was sized for, an owner question; since D-262 the baseline's own pulse is 2 s too).

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 100 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 67.2 dB at 12027 m, 4 m depth · **Simulated (`scenes/index.json`):** 640 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_doppler.html) · [2-D Geometry PNG](scenarios/flank_12km_doppler.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_doppler_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_doppler.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_doppler geometry](scenarios/flank_12km_doppler.png)](scenarios/flank_12km_doppler.png) | [![flank_12km_doppler 3-D scene and beam](figures/scenes/flank_12km_doppler_3d.png)](figures/scenes/flank_12km_doppler_3d.png) | [![flank_12km_doppler 2-D rays and signal](figures/scenes/flank_12km_doppler.png)](figures/scenes/flank_12km_doppler.png) |

### `flank_12km_two_ships`

`flank_12km` with a second ship beyond the first, at one bearing and one velocity, 850 m apart in range: the test scene of echo grouping's reach (a group reaches no farther than one gate from its object, D-172).

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 100 m, 2 scene items · **Bellhop 1-way TL (`transmission_loss.json`):** 67.4 dB at 12453 m, 4 m depth · **Simulated (`scenes/index.json`):** 768 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_two_ships.html) · [2-D Geometry PNG](scenarios/flank_12km_two_ships.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_two_ships_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_two_ships.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_two_ships geometry](scenarios/flank_12km_two_ships.png)](scenarios/flank_12km_two_ships.png) | [![flank_12km_two_ships 3-D scene and beam](figures/scenes/flank_12km_two_ships_3d.png)](figures/scenes/flank_12km_two_ships_3d.png) | [![flank_12km_two_ships 2-D rays and signal](figures/scenes/flank_12km_two_ships.png)](figures/scenes/flank_12km_two_ships.png) |

### `flank_12km_large_submerged`

`flank_12km`'s water, array, platform and seed with three `large_submerged` targets (the class the owner set the 12 km requirement for first, D-235) at its low +25 dB (five +18.01 dB highlights along a 100 m hull), 50 m deep: closing at 6 m/s bow-on (range...

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 100 m, 3 scene items · **Bellhop 1-way TL (`transmission_loss.json`):** 67.0 dB at 11792 m, 50 m depth · **Simulated (`scenes/index.json`):** 768 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_large_submerged.html) · [2-D Geometry PNG](scenarios/flank_12km_large_submerged.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_large_submerged_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_large_submerged.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_large_submerged geometry](scenarios/flank_12km_large_submerged.png)](scenarios/flank_12km_large_submerged.png) | [![flank_12km_large_submerged 3-D scene and beam](figures/scenes/flank_12km_large_submerged_3d.png)](figures/scenes/flank_12km_large_submerged_3d.png) | [![flank_12km_large_submerged 2-D rays and signal](figures/scenes/flank_12km_large_submerged.png)](figures/scenes/flank_12km_large_submerged.png) |

### `flank_12km_large_submerged_tone`

The same with a 1 s Hann tone at 6.5 kHz (0.5 kHz above the 4-6 kHz sweep, the rule of `flank_patrol_doppler_tone`), then the sweep, in one 2 s ping; half the energy each.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6.6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 100 m, 3 scene items · **Bellhop 1-way TL (`transmission_loss.json`):** 67.0 dB at 11792 m, 50 m depth · **Simulated (`scenes/index.json`):** 768 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_large_submerged_tone.html) · [2-D Geometry PNG](scenarios/flank_12km_large_submerged_tone.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_large_submerged_tone_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_large_submerged_tone.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_large_submerged_tone geometry](scenarios/flank_12km_large_submerged_tone.png)](scenarios/flank_12km_large_submerged_tone.png) | [![flank_12km_large_submerged_tone 3-D scene and beam](figures/scenes/flank_12km_large_submerged_tone_3d.png)](figures/scenes/flank_12km_large_submerged_tone_3d.png) | [![flank_12km_large_submerged_tone 2-D rays and signal](figures/scenes/flank_12km_large_submerged_tone.png)](figures/scenes/flank_12km_large_submerged_tone.png) |

### `flank_12km_deep`

The trade study's noise-limited planning site `deep_no_bottom_return` (configs/builds/environments/illustrative.yaml) by name: no bottom, isovelocity, 5 m/s, no bubble law, with the planner's water (Ainslie-McColm at 12 C and 50 m).

- **Sonar:** `flank_long_range_3row` (flank, 96 ch, 4–6 kHz) · **Tier:** `image_source` · **Pings:** 6 · **Scene:** deep (no bottom), 5 scene items · **Simulated (`scenes/index.json`):** 24 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_deep.html) · [2-D Geometry PNG](scenarios/flank_12km_deep.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_deep_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_deep.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_deep geometry](scenarios/flank_12km_deep.png)](scenarios/flank_12km_deep.png) | [![flank_12km_deep 3-D scene and beam](figures/scenes/flank_12km_deep_3d.png)](figures/scenes/flank_12km_deep_3d.png) | [![flank_12km_deep 2-D rays and signal](figures/scenes/flank_12km_deep.png)](figures/scenes/flank_12km_deep.png) |

### `flank_12km_deep_sea_state_5`

The same at the planning site `deep_no_bottom_return_sea_state_5` (12.6 m/s, the apl_1994 bubble law at each surface bounce); sea states 3 and 4 by `--set environment.sea_state=N`.

- **Sonar:** `flank_long_range_3row` (flank, 96 ch, 4–6 kHz) · **Tier:** `image_source` · **Pings:** 6 · **Scene:** deep (no bottom), 5 scene items · **Simulated (`scenes/index.json`):** 24 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_deep_sea_state_5.html) · [2-D Geometry PNG](scenarios/flank_12km_deep_sea_state_5.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_deep_sea_state_5_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_deep_sea_state_5.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_deep_sea_state_5 geometry](scenarios/flank_12km_deep_sea_state_5.png)](scenarios/flank_12km_deep_sea_state_5.png) | [![flank_12km_deep_sea_state_5 3-D scene and beam](figures/scenes/flank_12km_deep_sea_state_5_3d.png)](figures/scenes/flank_12km_deep_sea_state_5_3d.png) | [![flank_12km_deep_sea_state_5 2-D rays and signal](figures/scenes/flank_12km_deep_sea_state_5.png)](figures/scenes/flank_12km_deep_sea_state_5.png) |

### `flank_env_winter_sand_200m`

The same ship at 8 km in winter water over sand (a surface duct).

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 200 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 64.2 dB at 8040 m, 4 m depth · **Simulated (`scenes/index.json`):** 500 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_env_winter_sand_200m.html) · [2-D Geometry PNG](scenarios/flank_env_winter_sand_200m.png) · [3-D Scene & Beam PNG](figures/scenes/flank_env_winter_sand_200m_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_env_winter_sand_200m.png) · [Gallery Output PNG](figures/flank_env_winter_sand_200m.png) · [Gallery GIF](figures/flank_env_winter_sand_200m.gif)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_env_winter_sand_200m geometry](scenarios/flank_env_winter_sand_200m.png)](scenarios/flank_env_winter_sand_200m.png) | [![flank_env_winter_sand_200m 3-D scene and beam](figures/scenes/flank_env_winter_sand_200m_3d.png)](figures/scenes/flank_env_winter_sand_200m_3d.png) | [![flank_env_winter_sand_200m 2-D rays and signal](figures/scenes/flank_env_winter_sand_200m.png)](figures/scenes/flank_env_winter_sand_200m.png) |

### `flank_env_summer_mud_60m`

At 4 km under a summer thermocline over mud: not detected.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 60 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 88.8 dB at 4079 m, 4 m depth · **Simulated (`scenes/index.json`):** 130 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_env_summer_mud_60m.html) · [2-D Geometry PNG](scenarios/flank_env_summer_mud_60m.png) · [3-D Scene & Beam PNG](figures/scenes/flank_env_summer_mud_60m_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_env_summer_mud_60m.png) · [Gallery Output PNG](figures/flank_env_summer_mud_60m.png) · [Gallery GIF](figures/flank_env_summer_mud_60m.gif)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_env_summer_mud_60m geometry](scenarios/flank_env_summer_mud_60m.png)](scenarios/flank_env_summer_mud_60m.png) | [![flank_env_summer_mud_60m 3-D scene and beam](figures/scenes/flank_env_summer_mud_60m_3d.png)](figures/scenes/flank_env_summer_mud_60m_3d.png) | [![flank_env_summer_mud_60m 2-D rays and signal](figures/scenes/flank_env_summer_mud_60m.png)](figures/scenes/flank_env_summer_mud_60m.png) |

### `flank_env_gravel_30m`

At 3 km in 30 m over gravel. Needs Bellhop.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 30 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 52.9 dB at 3105 m, 3 m depth · **Simulated (`scenes/index.json`):** 640 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_env_gravel_30m.html) · [2-D Geometry PNG](scenarios/flank_env_gravel_30m.png) · [3-D Scene & Beam PNG](figures/scenes/flank_env_gravel_30m_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_env_gravel_30m.png) · [Gallery Output PNG](figures/flank_env_gravel_30m.png) · [Gallery GIF](figures/flank_env_gravel_30m.gif)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_env_gravel_30m geometry](scenarios/flank_env_gravel_30m.png)](scenarios/flank_env_gravel_30m.png) | [![flank_env_gravel_30m 3-D scene and beam](figures/scenes/flank_env_gravel_30m_3d.png)](figures/scenes/flank_env_gravel_30m_3d.png) | [![flank_env_gravel_30m 2-D rays and signal](figures/scenes/flank_env_gravel_30m.png)](figures/scenes/flank_env_gravel_30m.png) |

### `flank_env_deep_silt_1000m`

At 10 km in 1000 m over silt. Needs Bellhop.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 1000 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 72.6 dB at 10032 m, 4 m depth · **Simulated (`scenes/index.json`):** 140 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_env_deep_silt_1000m.html) · [2-D Geometry PNG](scenarios/flank_env_deep_silt_1000m.png) · [3-D Scene & Beam PNG](figures/scenes/flank_env_deep_silt_1000m_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_env_deep_silt_1000m.png) · [Gallery Output PNG](figures/flank_env_deep_silt_1000m.png) · [Gallery GIF](figures/flank_env_deep_silt_1000m.gif)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_env_deep_silt_1000m geometry](scenarios/flank_env_deep_silt_1000m.png)](scenarios/flank_env_deep_silt_1000m.png) | [![flank_env_deep_silt_1000m 3-D scene and beam](figures/scenes/flank_env_deep_silt_1000m_3d.png)](figures/scenes/flank_env_deep_silt_1000m_3d.png) | [![flank_env_deep_silt_1000m 2-D rays and signal](figures/scenes/flank_env_deep_silt_1000m.png)](figures/scenes/flank_env_deep_silt_1000m.png) |

### `flank_short_range_mode`

The short-range mode (opt-in; `docs/design/short_range_mode.md`): the shipped 2 s hyperbolic sweep (blind inside 1.5 km) alternating with the same sweep cut to 0.25 s (blind inside 187.5 m), stated in `sonar_overrides.short_range`; free field and ambient no...

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `free_field` · **Pings:** 10 (alt. short) · **Scene:** free field, 3 scene items · **Simulated (`scenes/index.json`):** 6 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_short_range_mode.html) · [2-D Geometry PNG](scenarios/flank_short_range_mode.png) · [3-D Scene & Beam PNG](figures/scenes/flank_short_range_mode_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_short_range_mode.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_short_range_mode geometry](scenarios/flank_short_range_mode.png)](scenarios/flank_short_range_mode.png) | [![flank_short_range_mode 3-D scene and beam](figures/scenes/flank_short_range_mode_3d.png)](figures/scenes/flank_short_range_mode_3d.png) | [![flank_short_range_mode 2-D rays and signal](figures/scenes/flank_short_range_mode.png)](figures/scenes/flank_short_range_mode.png) |

### `flank_12km_ocean_front`

12 km Flank long-range design across a 2.5-D North-East shelf-break ocean thermal front (`OceanFront`) with stochastic Garrett–Munk internal-wave sound-speed perturbations (`InternalWaveField`), routing per-bearing `.ssp` sections into `BellhopProvider` (`sonar-pup`; `ours`).

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` (`front` + `internal_waves`) · **Pings:** 4 · **Scene:** depth 160 m, 2 targets (across front & clear reference bearing)
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_ocean_front.html) · [2-D Geometry PNG](scenarios/flank_12km_ocean_front.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_ocean_front_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_ocean_front.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_ocean_front geometry](scenarios/flank_12km_ocean_front.png)](scenarios/flank_12km_ocean_front.png) | [![flank_12km_ocean_front 3-D scene and beam](figures/scenes/flank_12km_ocean_front_3d.png)](figures/scenes/flank_12km_ocean_front_3d.png) | [![flank_12km_ocean_front 2-D rays and signal](figures/scenes/flank_12km_ocean_front.png)](figures/scenes/flank_12km_ocean_front.png) |

### `flank_passive_moving_ships`

96-channel stacked-row passive listening (`flank_long_range_3row`, `transmit: false`) against two closing vessels (`freighter`: `4` blades @ `120 RPM`, `8.0 Hz` BPF; `patrol_vessel`: `5` blades @ `150 RPM`, `12.5 Hz` BPF) radiating `Wales–Heitmeyer` (2002) + `Ross` (1976) cavitation spectra, `DEMON` blade-rate envelopes, and machinery harmonics (D-305; `ours`).

- **Sonar:** `flank_long_range_3row` (flank, 96 ch, 4–6 kHz) · **Tier:** `free_field` (passive `sources:`) · **Pings:** 4 · **Scene:** 2 moving `ship_signature` radiators
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_passive_moving_ships.html) · [2-D Geometry PNG](scenarios/flank_passive_moving_ships.png) · [3-D Scene & Beam PNG](figures/scenes/flank_passive_moving_ships_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_passive_moving_ships.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_passive_moving_ships geometry](scenarios/flank_passive_moving_ships.png)](scenarios/flank_passive_moving_ships.png) | [![flank_passive_moving_ships 3-D scene and beam](figures/scenes/flank_passive_moving_ships_3d.png)](figures/scenes/flank_passive_moving_ships_3d.png) | [![flank_passive_moving_ships 2-D rays and signal](figures/scenes/flank_passive_moving_ships.png)](figures/scenes/flank_passive_moving_ships.png) |

### `flank_passive_moving_ships_realenv`

Realistic-environment twin of `flank_passive_moving_ships` (sonar-umqd, 2026-12-08; a new file, the base unchanged): late-summer shelf, 150 m of water over sand shoaling 1 % towards the ships, in place of the base's no-bottom water; `eigenray`. Illustrative (ours): no site was measured.

- **Sonar:** `flank_long_range_3row` (flank, 96 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 4 · **Scene:** passive (`transmit: false`), 2 moving ship radiators, depth profile, bed relief · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_passive_moving_ships_realenv.html) · [2-D Geometry PNG](scenarios/flank_passive_moving_ships_realenv.png) · [3-D Scene & Beam PNG](figures/scenes/flank_passive_moving_ships_realenv_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_passive_moving_ships_realenv.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_passive_moving_ships_realenv geometry](scenarios/flank_passive_moving_ships_realenv.png)](scenarios/flank_passive_moving_ships_realenv.png) | [![flank_passive_moving_ships_realenv 3-D scene and beam](figures/scenes/flank_passive_moving_ships_realenv_3d.png)](figures/scenes/flank_passive_moving_ships_realenv_3d.png) | [![flank_passive_moving_ships_realenv 2-D rays and signal](figures/scenes/flank_passive_moving_ships_realenv.png)](figures/scenes/flank_passive_moving_ships_realenv.png) |

### `flank_12km_wind`

Wind twin of `flank_12km` (sonar-h8wx): the base's stated flat-surface override (`propagation.wind_speed: 0.0`) dropped, so its surface bounces take the site's wind (`time_spread.surface`, D-351's default: the coherent part on the ray, the rest as taps spread after it); `flank_12km` stays the control. About 30 times the base's CPU time (the taps; the file's header).

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 100 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 67.2 dB at 12027 m, 4 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_wind.html) · [2-D Geometry PNG](scenarios/flank_12km_wind.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_wind_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_wind.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_wind geometry](scenarios/flank_12km_wind.png)](scenarios/flank_12km_wind.png) | [![flank_12km_wind 3-D scene and beam](figures/scenes/flank_12km_wind_3d.png)](figures/scenes/flank_12km_wind_3d.png) | [![flank_12km_wind 2-D rays and signal](figures/scenes/flank_12km_wind.png)](figures/scenes/flank_12km_wind.png) |

### `flank_12km_ocean_front_wind`

Wind twin of `flank_12km_ocean_front` (sonar-h8wx): the site's wind on the surface bounces of a range-dependent front in which every arrival touches the surface; the base stays the flat-surface control.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 4 · **Scene:** depth 400 m, 2 scene items, depth profile · **Bellhop 1-way TL (`transmission_loss.json`):** 66.7 dB at 9704 m, 6 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_ocean_front_wind.html) · [2-D Geometry PNG](scenarios/flank_12km_ocean_front_wind.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_ocean_front_wind_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_ocean_front_wind.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_ocean_front_wind geometry](scenarios/flank_12km_ocean_front_wind.png)](scenarios/flank_12km_ocean_front_wind.png) | [![flank_12km_ocean_front_wind 3-D scene and beam](figures/scenes/flank_12km_ocean_front_wind_3d.png)](figures/scenes/flank_12km_ocean_front_wind_3d.png) | [![flank_12km_ocean_front_wind 2-D rays and signal](figures/scenes/flank_12km_ocean_front_wind.png)](figures/scenes/flank_12km_ocean_front_wind.png) |

### `flank_env_winter_sand_200m_wind`

Wind twin of `flank_env_winter_sand_200m` (sonar-h8wx): the site's wind on the surface bounces of the 200 m winter duct.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 200 m, 1 scene item, depth profile · **Bellhop 1-way TL (`transmission_loss.json`):** 63.9 dB at 8040 m, 4 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_env_winter_sand_200m_wind.html) · [2-D Geometry PNG](scenarios/flank_env_winter_sand_200m_wind.png) · [3-D Scene & Beam PNG](figures/scenes/flank_env_winter_sand_200m_wind_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_env_winter_sand_200m_wind.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_env_winter_sand_200m_wind geometry](scenarios/flank_env_winter_sand_200m_wind.png)](scenarios/flank_env_winter_sand_200m_wind.png) | [![flank_env_winter_sand_200m_wind 3-D scene and beam](figures/scenes/flank_env_winter_sand_200m_wind_3d.png)](figures/scenes/flank_env_winter_sand_200m_wind_3d.png) | [![flank_env_winter_sand_200m_wind 2-D rays and signal](figures/scenes/flank_env_winter_sand_200m_wind.png)](figures/scenes/flank_env_winter_sand_200m_wind.png) |

### `flank_env_summer_mud_60m_wind`

Wind twin of `flank_env_summer_mud_60m` (sonar-h8wx): the site's wind on the surface bounces of 60 m of summer water over mud.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 60 m, 1 scene item, depth profile · **Bellhop 1-way TL (`transmission_loss.json`):** 88.8 dB at 4079 m, 4 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_env_summer_mud_60m_wind.html) · [2-D Geometry PNG](scenarios/flank_env_summer_mud_60m_wind.png) · [3-D Scene & Beam PNG](figures/scenes/flank_env_summer_mud_60m_wind_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_env_summer_mud_60m_wind.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_env_summer_mud_60m_wind geometry](scenarios/flank_env_summer_mud_60m_wind.png)](scenarios/flank_env_summer_mud_60m_wind.png) | [![flank_env_summer_mud_60m_wind 3-D scene and beam](figures/scenes/flank_env_summer_mud_60m_wind_3d.png)](figures/scenes/flank_env_summer_mud_60m_wind_3d.png) | [![flank_env_summer_mud_60m_wind 2-D rays and signal](figures/scenes/flank_env_summer_mud_60m_wind.png)](figures/scenes/flank_env_summer_mud_60m_wind.png) |

### `flank_env_gravel_30m_wind`

Wind twin of `flank_env_gravel_30m` (sonar-h8wx): the site's wind on the surface bounces of 30 m over gravel (many bounces).

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 30 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 52.8 dB at 3105 m, 3 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_env_gravel_30m_wind.html) · [2-D Geometry PNG](scenarios/flank_env_gravel_30m_wind.png) · [3-D Scene & Beam PNG](figures/scenes/flank_env_gravel_30m_wind_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_env_gravel_30m_wind.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_env_gravel_30m_wind geometry](scenarios/flank_env_gravel_30m_wind.png)](scenarios/flank_env_gravel_30m_wind.png) | [![flank_env_gravel_30m_wind 3-D scene and beam](figures/scenes/flank_env_gravel_30m_wind_3d.png)](figures/scenes/flank_env_gravel_30m_wind_3d.png) | [![flank_env_gravel_30m_wind 2-D rays and signal](figures/scenes/flank_env_gravel_30m_wind.png)](figures/scenes/flank_env_gravel_30m_wind.png) |

### `flank_env_deep_silt_1000m_wind`

Wind twin of `flank_env_deep_silt_1000m` (sonar-h8wx): the site's wind on the surface bounces in 1000 m over silt.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 1000 m, 1 scene item, depth profile · **Bellhop 1-way TL (`transmission_loss.json`):** 72.6 dB at 10032 m, 4 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_env_deep_silt_1000m_wind.html) · [2-D Geometry PNG](scenarios/flank_env_deep_silt_1000m_wind.png) · [3-D Scene & Beam PNG](figures/scenes/flank_env_deep_silt_1000m_wind_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_env_deep_silt_1000m_wind.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_env_deep_silt_1000m_wind geometry](scenarios/flank_env_deep_silt_1000m_wind.png)](scenarios/flank_env_deep_silt_1000m_wind.png) | [![flank_env_deep_silt_1000m_wind 3-D scene and beam](figures/scenes/flank_env_deep_silt_1000m_wind_3d.png)](figures/scenes/flank_env_deep_silt_1000m_wind_3d.png) | [![flank_env_deep_silt_1000m_wind 2-D rays and signal](figures/scenes/flank_env_deep_silt_1000m_wind.png)](figures/scenes/flank_env_deep_silt_1000m_wind.png) |

### `flank_12km_summer_profile`

`flank_12km` with a depth-varying summer thermocline (1522 m/s above 15 m, 1492 m/s at 30 m, 1490 m/s at the bed; ILLUSTRATIVE, ours): downward-refracting, the hard case for a hull array near the surface (sonar-h8wx). Everything else is `flank_12km`'s, which stays the constant-speed control.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 100 m, 1 scene item, depth profile · **Bellhop 1-way TL (`transmission_loss.json`):** 69.7 dB at 12027 m, 4 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_summer_profile.html) · [2-D Geometry PNG](scenarios/flank_12km_summer_profile.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_summer_profile_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_summer_profile.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_summer_profile geometry](scenarios/flank_12km_summer_profile.png)](scenarios/flank_12km_summer_profile.png) | [![flank_12km_summer_profile 3-D scene and beam](figures/scenes/flank_12km_summer_profile_3d.png)](figures/scenes/flank_12km_summer_profile_3d.png) | [![flank_12km_summer_profile 2-D rays and signal](figures/scenes/flank_12km_summer_profile.png)](figures/scenes/flank_12km_summer_profile.png) |

### `flank_12km_winter_profile`

`flank_12km` with a winter mixed layer (1480.0 m/s at the surface rising to 1481.7 m/s at the bed by pressure; ILLUSTRATIVE, ours): upward-refracting, a surface duct (sonar-h8wx).

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 100 m, 1 scene item, depth profile · **Bellhop 1-way TL (`transmission_loss.json`):** 62.7 dB at 12027 m, 4 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_winter_profile.html) · [2-D Geometry PNG](scenarios/flank_12km_winter_profile.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_winter_profile_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_winter_profile.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_winter_profile geometry](scenarios/flank_12km_winter_profile.png)](scenarios/flank_12km_winter_profile.png) | [![flank_12km_winter_profile 3-D scene and beam](figures/scenes/flank_12km_winter_profile_3d.png)](figures/scenes/flank_12km_winter_profile_3d.png) | [![flank_12km_winter_profile 2-D rays and signal](figures/scenes/flank_12km_winter_profile.png)](figures/scenes/flank_12km_winter_profile.png) |

### `flank_bottom_chalk`

A bottom-bottom echo over chalk (sonar-z25q; Jensen, Kuperman, Porter and Schmidt 2011 Table 1.3, confirmed) at about 39.8 deg grazing: the elastic coefficient loses about 9 dB a bounce where the same row as a fluid loses 0.04 dB. One ping, 0.25 s pulse.

- **Sonar:** `flank_face_1row` (flank, 32 ch, 4–6 kHz) · **Tier:** `image_source` · **Pings:** 1 · **Scene:** depth 60 m, 1 scene item · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_bottom_chalk.html) · [2-D Geometry PNG](scenarios/flank_bottom_chalk.png) · [3-D Scene & Beam PNG](figures/scenes/flank_bottom_chalk_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_bottom_chalk.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_bottom_chalk geometry](scenarios/flank_bottom_chalk.png)](scenarios/flank_bottom_chalk.png) | [![flank_bottom_chalk 3-D scene and beam](figures/scenes/flank_bottom_chalk_3d.png)](figures/scenes/flank_bottom_chalk_3d.png) | [![flank_bottom_chalk 2-D rays and signal](figures/scenes/flank_bottom_chalk.png)](figures/scenes/flank_bottom_chalk.png) |

### `flank_bottom_moraine`

The same over moraine (sonar-z25q; Jensen et al. 2011 Table 1.3, confirmed): about 1.1 dB a bounce against 0.9 dB as a fluid.

- **Sonar:** `flank_face_1row` (flank, 32 ch, 4–6 kHz) · **Tier:** `image_source` · **Pings:** 1 · **Scene:** depth 60 m, 1 scene item · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_bottom_moraine.html) · [2-D Geometry PNG](scenarios/flank_bottom_moraine.png) · [3-D Scene & Beam PNG](figures/scenes/flank_bottom_moraine_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_bottom_moraine.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_bottom_moraine geometry](scenarios/flank_bottom_moraine.png)](scenarios/flank_bottom_moraine.png) | [![flank_bottom_moraine 3-D scene and beam](figures/scenes/flank_bottom_moraine_3d.png)](figures/scenes/flank_bottom_moraine_3d.png) | [![flank_bottom_moraine 2-D rays and signal](figures/scenes/flank_bottom_moraine.png)](figures/scenes/flank_bottom_moraine.png) |

### `flank_rain_25mmh`

Rain noise (sonar-z25q; Ma, Nystuen and Lien 2005, confirmed): `receiver.ambient_noise.rain_rate_mm_hr: 25` at 5 m/s wind raises the 5 kHz noise from the Wenz 51.5 dB to about 64.0 dB re 1 uPa^2/Hz.

- **Sonar:** `flank_face_1row` (flank, 32 ch, 4–6 kHz) · **Tier:** `image_source` · **Pings:** 1 · **Scene:** depth 100 m, 1 scene item, rain 25 mm/h · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_rain_25mmh.html) · [2-D Geometry PNG](scenarios/flank_rain_25mmh.png) · [3-D Scene & Beam PNG](figures/scenes/flank_rain_25mmh_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_rain_25mmh.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_rain_25mmh geometry](scenarios/flank_rain_25mmh.png)](scenarios/flank_rain_25mmh.png) | [![flank_rain_25mmh 3-D scene and beam](figures/scenes/flank_rain_25mmh_3d.png)](figures/scenes/flank_rain_25mmh_3d.png) | [![flank_rain_25mmh 2-D rays and signal](figures/scenes/flank_rain_25mmh.png)](figures/scenes/flank_rain_25mmh.png) |

### `flank_rain_100mmh`

The same at 100 mm/h: about 74.8 dB re 1 uPa^2/Hz at 5 kHz (sonar-z25q).

- **Sonar:** `flank_face_1row` (flank, 32 ch, 4–6 kHz) · **Tier:** `image_source` · **Pings:** 1 · **Scene:** depth 100 m, 1 scene item, rain 100 mm/h · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_rain_100mmh.html) · [2-D Geometry PNG](scenarios/flank_rain_100mmh.png) · [3-D Scene & Beam PNG](figures/scenes/flank_rain_100mmh_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_rain_100mmh.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_rain_100mmh geometry](scenarios/flank_rain_100mmh.png)](scenarios/flank_rain_100mmh.png) | [![flank_rain_100mmh 3-D scene and beam](figures/scenes/flank_rain_100mmh_3d.png)](figures/scenes/flank_rain_100mmh_3d.png) | [![flank_rain_100mmh 2-D rays and signal](figures/scenes/flank_rain_100mmh.png)](figures/scenes/flank_rain_100mmh.png) |

### `flank_deep_chen_millero`

A deep-water echo through a profile from the Chen-Millero / UNESCO equation (Wong and Zhu 1995 form, confirmed) for an ILLUSTRATIVE cast to 1000 m (ours) (sonar-z25q); one ping.

- **Sonar:** `flank_face_1row` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 1 · **Scene:** depth 1000 m, 1 scene item, depth profile · **Bellhop 1-way TL (`transmission_loss.json`):** 63.2 dB at 2000 m, 300 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_deep_chen_millero.html) · [2-D Geometry PNG](scenarios/flank_deep_chen_millero.png) · [3-D Scene & Beam PNG](figures/scenes/flank_deep_chen_millero_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_deep_chen_millero.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_deep_chen_millero geometry](scenarios/flank_deep_chen_millero.png)](scenarios/flank_deep_chen_millero.png) | [![flank_deep_chen_millero 3-D scene and beam](figures/scenes/flank_deep_chen_millero_3d.png)](figures/scenes/flank_deep_chen_millero_3d.png) | [![flank_deep_chen_millero 2-D rays and signal](figures/scenes/flank_deep_chen_millero.png)](figures/scenes/flank_deep_chen_millero.png) |

### `flank_12km_woa_boston_mass_bay_summer`

`flank_12km` at a real place (sonar-pavk): Massachusetts Bay off Boston, summer, WOA23 climatological water written by `tools/woa_site_profile.py`; the water depth and the bed (sand) are ours, WOA gives neither.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 80 m, 1 scene item, depth profile · **Bellhop 1-way TL (`transmission_loss.json`):** 71.5 dB at 12027 m, 4 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_woa_boston_mass_bay_summer.html) · [2-D Geometry PNG](scenarios/flank_12km_woa_boston_mass_bay_summer.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_woa_boston_mass_bay_summer_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_woa_boston_mass_bay_summer.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_woa_boston_mass_bay_summer geometry](scenarios/flank_12km_woa_boston_mass_bay_summer.png)](scenarios/flank_12km_woa_boston_mass_bay_summer.png) | [![flank_12km_woa_boston_mass_bay_summer 3-D scene and beam](figures/scenes/flank_12km_woa_boston_mass_bay_summer_3d.png)](figures/scenes/flank_12km_woa_boston_mass_bay_summer_3d.png) | [![flank_12km_woa_boston_mass_bay_summer 2-D rays and signal](figures/scenes/flank_12km_woa_boston_mass_bay_summer.png)](figures/scenes/flank_12km_woa_boston_mass_bay_summer.png) |

### `flank_12km_woa_boston_mass_bay_winter`

`flank_12km` at a real place (sonar-pavk): Massachusetts Bay off Boston, winter, WOA23 climatological water written by `tools/woa_site_profile.py`; the water depth and the bed (sand) are ours, WOA gives neither.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 80 m, 1 scene item, depth profile · **Bellhop 1-way TL (`transmission_loss.json`):** 62.6 dB at 12027 m, 4 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_woa_boston_mass_bay_winter.html) · [2-D Geometry PNG](scenarios/flank_12km_woa_boston_mass_bay_winter.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_woa_boston_mass_bay_winter_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_woa_boston_mass_bay_winter.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_woa_boston_mass_bay_winter geometry](scenarios/flank_12km_woa_boston_mass_bay_winter.png)](scenarios/flank_12km_woa_boston_mass_bay_winter.png) | [![flank_12km_woa_boston_mass_bay_winter 3-D scene and beam](figures/scenes/flank_12km_woa_boston_mass_bay_winter_3d.png)](figures/scenes/flank_12km_woa_boston_mass_bay_winter_3d.png) | [![flank_12km_woa_boston_mass_bay_winter 2-D rays and signal](figures/scenes/flank_12km_woa_boston_mass_bay_winter.png)](figures/scenes/flank_12km_woa_boston_mass_bay_winter.png) |

### `flank_12km_woa_giuk_denmark_strait_summer`

`flank_12km` at a real place (sonar-pavk): the Denmark Strait (Greenland-Iceland gap), summer, WOA23 climatological water written by `tools/woa_site_profile.py`; the water depth and the bed (sand) are ours, WOA gives neither.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 600 m, 1 scene item, depth profile · **Bellhop 1-way TL (`transmission_loss.json`):** 70.4 dB at 12027 m, 4 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_woa_giuk_denmark_strait_summer.html) · [2-D Geometry PNG](scenarios/flank_12km_woa_giuk_denmark_strait_summer.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_woa_giuk_denmark_strait_summer_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_woa_giuk_denmark_strait_summer.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_woa_giuk_denmark_strait_summer geometry](scenarios/flank_12km_woa_giuk_denmark_strait_summer.png)](scenarios/flank_12km_woa_giuk_denmark_strait_summer.png) | [![flank_12km_woa_giuk_denmark_strait_summer 3-D scene and beam](figures/scenes/flank_12km_woa_giuk_denmark_strait_summer_3d.png)](figures/scenes/flank_12km_woa_giuk_denmark_strait_summer_3d.png) | [![flank_12km_woa_giuk_denmark_strait_summer 2-D rays and signal](figures/scenes/flank_12km_woa_giuk_denmark_strait_summer.png)](figures/scenes/flank_12km_woa_giuk_denmark_strait_summer.png) |

### `flank_12km_woa_giuk_denmark_strait_winter`

`flank_12km` at a real place (sonar-pavk): the Denmark Strait (Greenland-Iceland gap), winter, WOA23 climatological water written by `tools/woa_site_profile.py`; the water depth and the bed (sand) are ours, WOA gives neither.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 600 m, 1 scene item, depth profile · **Bellhop 1-way TL (`transmission_loss.json`):** 64.8 dB at 12027 m, 4 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_woa_giuk_denmark_strait_winter.html) · [2-D Geometry PNG](scenarios/flank_12km_woa_giuk_denmark_strait_winter.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_woa_giuk_denmark_strait_winter_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_woa_giuk_denmark_strait_winter.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_woa_giuk_denmark_strait_winter geometry](scenarios/flank_12km_woa_giuk_denmark_strait_winter.png)](scenarios/flank_12km_woa_giuk_denmark_strait_winter.png) | [![flank_12km_woa_giuk_denmark_strait_winter 3-D scene and beam](figures/scenes/flank_12km_woa_giuk_denmark_strait_winter_3d.png)](figures/scenes/flank_12km_woa_giuk_denmark_strait_winter_3d.png) | [![flank_12km_woa_giuk_denmark_strait_winter 2-D rays and signal](figures/scenes/flank_12km_woa_giuk_denmark_strait_winter.png)](figures/scenes/flank_12km_woa_giuk_denmark_strait_winter.png) |

### `flank_12km_woa_giuk_iceland_faroe_summer`

`flank_12km` at a real place (sonar-pavk): the Iceland-Faroe Ridge, summer, WOA23 climatological water written by `tools/woa_site_profile.py`; the water depth and the bed (sand) are ours, WOA gives neither.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 450 m, 1 scene item, depth profile · **Bellhop 1-way TL (`transmission_loss.json`):** 68.9 dB at 12027 m, 4 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_woa_giuk_iceland_faroe_summer.html) · [2-D Geometry PNG](scenarios/flank_12km_woa_giuk_iceland_faroe_summer.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_woa_giuk_iceland_faroe_summer_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_woa_giuk_iceland_faroe_summer.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_woa_giuk_iceland_faroe_summer geometry](scenarios/flank_12km_woa_giuk_iceland_faroe_summer.png)](scenarios/flank_12km_woa_giuk_iceland_faroe_summer.png) | [![flank_12km_woa_giuk_iceland_faroe_summer 3-D scene and beam](figures/scenes/flank_12km_woa_giuk_iceland_faroe_summer_3d.png)](figures/scenes/flank_12km_woa_giuk_iceland_faroe_summer_3d.png) | [![flank_12km_woa_giuk_iceland_faroe_summer 2-D rays and signal](figures/scenes/flank_12km_woa_giuk_iceland_faroe_summer.png)](figures/scenes/flank_12km_woa_giuk_iceland_faroe_summer.png) |

### `flank_12km_woa_giuk_iceland_faroe_winter`

`flank_12km` at a real place (sonar-pavk): the Iceland-Faroe Ridge, winter, WOA23 climatological water written by `tools/woa_site_profile.py`; the water depth and the bed (sand) are ours, WOA gives neither.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 450 m, 1 scene item, depth profile · **Bellhop 1-way TL (`transmission_loss.json`):** 66.2 dB at 12027 m, 4 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_woa_giuk_iceland_faroe_winter.html) · [2-D Geometry PNG](scenarios/flank_12km_woa_giuk_iceland_faroe_winter.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_woa_giuk_iceland_faroe_winter_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_woa_giuk_iceland_faroe_winter.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_woa_giuk_iceland_faroe_winter geometry](scenarios/flank_12km_woa_giuk_iceland_faroe_winter.png)](scenarios/flank_12km_woa_giuk_iceland_faroe_winter.png) | [![flank_12km_woa_giuk_iceland_faroe_winter 3-D scene and beam](figures/scenes/flank_12km_woa_giuk_iceland_faroe_winter_3d.png)](figures/scenes/flank_12km_woa_giuk_iceland_faroe_winter_3d.png) | [![flank_12km_woa_giuk_iceland_faroe_winter 2-D rays and signal](figures/scenes/flank_12km_woa_giuk_iceland_faroe_winter.png)](figures/scenes/flank_12km_woa_giuk_iceland_faroe_winter.png) |

### `flank_12km_woa_med_east_levantine_summer`

`flank_12km` at a real place (sonar-pavk): the Levantine shelf off Israel, summer, WOA23 climatological water written by `tools/woa_site_profile.py`; the water depth and the bed (sand) are ours, WOA gives neither.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 120 m, 1 scene item, depth profile · **Bellhop 1-way TL (`transmission_loss.json`):** 68.4 dB at 12027 m, 4 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_woa_med_east_levantine_summer.html) · [2-D Geometry PNG](scenarios/flank_12km_woa_med_east_levantine_summer.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_woa_med_east_levantine_summer_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_woa_med_east_levantine_summer.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_woa_med_east_levantine_summer geometry](scenarios/flank_12km_woa_med_east_levantine_summer.png)](scenarios/flank_12km_woa_med_east_levantine_summer.png) | [![flank_12km_woa_med_east_levantine_summer 3-D scene and beam](figures/scenes/flank_12km_woa_med_east_levantine_summer_3d.png)](figures/scenes/flank_12km_woa_med_east_levantine_summer_3d.png) | [![flank_12km_woa_med_east_levantine_summer 2-D rays and signal](figures/scenes/flank_12km_woa_med_east_levantine_summer.png)](figures/scenes/flank_12km_woa_med_east_levantine_summer.png) |

### `flank_12km_woa_med_east_levantine_winter`

`flank_12km` at a real place (sonar-pavk): the Levantine shelf off Israel, winter, WOA23 climatological water written by `tools/woa_site_profile.py`; the water depth and the bed (sand) are ours, WOA gives neither.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 120 m, 1 scene item, depth profile · **Bellhop 1-way TL (`transmission_loss.json`):** 63.5 dB at 12027 m, 4 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_woa_med_east_levantine_winter.html) · [2-D Geometry PNG](scenarios/flank_12km_woa_med_east_levantine_winter.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_woa_med_east_levantine_winter_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_woa_med_east_levantine_winter.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_woa_med_east_levantine_winter geometry](scenarios/flank_12km_woa_med_east_levantine_winter.png)](scenarios/flank_12km_woa_med_east_levantine_winter.png) | [![flank_12km_woa_med_east_levantine_winter 3-D scene and beam](figures/scenes/flank_12km_woa_med_east_levantine_winter_3d.png)](figures/scenes/flank_12km_woa_med_east_levantine_winter_3d.png) | [![flank_12km_woa_med_east_levantine_winter 2-D rays and signal](figures/scenes/flank_12km_woa_med_east_levantine_winter.png)](figures/scenes/flank_12km_woa_med_east_levantine_winter.png) |

### `flank_12km_woa_med_west_gulf_of_lion_summer`

`flank_12km` at a real place (sonar-pavk): the Gulf of Lion shelf, summer, WOA23 climatological water written by `tools/woa_site_profile.py`; the water depth and the bed (sand) are ours, WOA gives neither.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 90 m, 1 scene item, depth profile · **Bellhop 1-way TL (`transmission_loss.json`):** 164.6 dB at 12027 m, 4 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_woa_med_west_gulf_of_lion_summer.html) · [2-D Geometry PNG](scenarios/flank_12km_woa_med_west_gulf_of_lion_summer.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_woa_med_west_gulf_of_lion_summer_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_woa_med_west_gulf_of_lion_summer.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_woa_med_west_gulf_of_lion_summer geometry](scenarios/flank_12km_woa_med_west_gulf_of_lion_summer.png)](scenarios/flank_12km_woa_med_west_gulf_of_lion_summer.png) | [![flank_12km_woa_med_west_gulf_of_lion_summer 3-D scene and beam](figures/scenes/flank_12km_woa_med_west_gulf_of_lion_summer_3d.png)](figures/scenes/flank_12km_woa_med_west_gulf_of_lion_summer_3d.png) | [![flank_12km_woa_med_west_gulf_of_lion_summer 2-D rays and signal](figures/scenes/flank_12km_woa_med_west_gulf_of_lion_summer.png)](figures/scenes/flank_12km_woa_med_west_gulf_of_lion_summer.png) |

### `flank_12km_woa_med_west_gulf_of_lion_winter`

`flank_12km` at a real place (sonar-pavk): the Gulf of Lion shelf, winter, WOA23 climatological water written by `tools/woa_site_profile.py`; the water depth and the bed (sand) are ours, WOA gives neither.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 90 m, 1 scene item, depth profile · **Bellhop 1-way TL (`transmission_loss.json`):** 69.2 dB at 12027 m, 4 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_woa_med_west_gulf_of_lion_winter.html) · [2-D Geometry PNG](scenarios/flank_12km_woa_med_west_gulf_of_lion_winter.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_woa_med_west_gulf_of_lion_winter_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_woa_med_west_gulf_of_lion_winter.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_woa_med_west_gulf_of_lion_winter geometry](scenarios/flank_12km_woa_med_west_gulf_of_lion_winter.png)](scenarios/flank_12km_woa_med_west_gulf_of_lion_winter.png) | [![flank_12km_woa_med_west_gulf_of_lion_winter 3-D scene and beam](figures/scenes/flank_12km_woa_med_west_gulf_of_lion_winter_3d.png)](figures/scenes/flank_12km_woa_med_west_gulf_of_lion_winter_3d.png) | [![flank_12km_woa_med_west_gulf_of_lion_winter 2-D rays and signal](figures/scenes/flank_12km_woa_med_west_gulf_of_lion_winter.png)](figures/scenes/flank_12km_woa_med_west_gulf_of_lion_winter.png) |

### `flank_12km_woa_sydney_shelf_summer`

`flank_12km` at a real place (sonar-pavk): the NSW shelf off Sydney, summer, WOA23 climatological water written by `tools/woa_site_profile.py`; the water depth and the bed (sand) are ours, WOA gives neither.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 120 m, 1 scene item, depth profile · **Bellhop 1-way TL (`transmission_loss.json`):** 67.6 dB at 12027 m, 4 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_woa_sydney_shelf_summer.html) · [2-D Geometry PNG](scenarios/flank_12km_woa_sydney_shelf_summer.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_woa_sydney_shelf_summer_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_woa_sydney_shelf_summer.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_woa_sydney_shelf_summer geometry](scenarios/flank_12km_woa_sydney_shelf_summer.png)](scenarios/flank_12km_woa_sydney_shelf_summer.png) | [![flank_12km_woa_sydney_shelf_summer 3-D scene and beam](figures/scenes/flank_12km_woa_sydney_shelf_summer_3d.png)](figures/scenes/flank_12km_woa_sydney_shelf_summer_3d.png) | [![flank_12km_woa_sydney_shelf_summer 2-D rays and signal](figures/scenes/flank_12km_woa_sydney_shelf_summer.png)](figures/scenes/flank_12km_woa_sydney_shelf_summer.png) |

### `flank_12km_woa_sydney_shelf_winter`

`flank_12km` at a real place (sonar-pavk): the NSW shelf off Sydney, winter, WOA23 climatological water written by `tools/woa_site_profile.py`; the water depth and the bed (sand) are ours, WOA gives neither.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 120 m, 1 scene item, depth profile · **Bellhop 1-way TL (`transmission_loss.json`):** 67.4 dB at 12027 m, 4 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_woa_sydney_shelf_winter.html) · [2-D Geometry PNG](scenarios/flank_12km_woa_sydney_shelf_winter.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_woa_sydney_shelf_winter_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_woa_sydney_shelf_winter.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_woa_sydney_shelf_winter geometry](scenarios/flank_12km_woa_sydney_shelf_winter.png)](scenarios/flank_12km_woa_sydney_shelf_winter.png) | [![flank_12km_woa_sydney_shelf_winter 3-D scene and beam](figures/scenes/flank_12km_woa_sydney_shelf_winter_3d.png)](figures/scenes/flank_12km_woa_sydney_shelf_winter_3d.png) | [![flank_12km_woa_sydney_shelf_winter 2-D rays and signal](figures/scenes/flank_12km_woa_sydney_shelf_winter.png)](figures/scenes/flank_12km_woa_sydney_shelf_winter.png) |

### `flank_env_winter_sand_200m_woa`

`flank_env_winter_sand_200m` with the WOA23 water of an analogue place (sonar-pavk): the Celtic Sea outer shelf, winter; the analogue is ours (`configs/sites.yaml`); every other line the base's.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 200 m, 1 scene item, depth profile · **Bellhop 1-way TL (`transmission_loss.json`):** 65.4 dB at 8040 m, 4 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_env_winter_sand_200m_woa.html) · [2-D Geometry PNG](scenarios/flank_env_winter_sand_200m_woa.png) · [3-D Scene & Beam PNG](figures/scenes/flank_env_winter_sand_200m_woa_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_env_winter_sand_200m_woa.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_env_winter_sand_200m_woa geometry](scenarios/flank_env_winter_sand_200m_woa.png)](scenarios/flank_env_winter_sand_200m_woa.png) | [![flank_env_winter_sand_200m_woa 3-D scene and beam](figures/scenes/flank_env_winter_sand_200m_woa_3d.png)](figures/scenes/flank_env_winter_sand_200m_woa_3d.png) | [![flank_env_winter_sand_200m_woa 2-D rays and signal](figures/scenes/flank_env_winter_sand_200m_woa.png)](figures/scenes/flank_env_winter_sand_200m_woa.png) |

### `flank_env_summer_mud_60m_woa`

`flank_env_summer_mud_60m` with the WOA23 water of an analogue place (sonar-pavk): the New England Mud Patch, summer; the analogue is ours (`configs/sites.yaml`); every other line the base's.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 75 m, 1 scene item, depth profile · **Bellhop 1-way TL (`transmission_loss.json`):** 92.7 dB at 4079 m, 4 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_env_summer_mud_60m_woa.html) · [2-D Geometry PNG](scenarios/flank_env_summer_mud_60m_woa.png) · [3-D Scene & Beam PNG](figures/scenes/flank_env_summer_mud_60m_woa_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_env_summer_mud_60m_woa.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_env_summer_mud_60m_woa geometry](scenarios/flank_env_summer_mud_60m_woa.png)](scenarios/flank_env_summer_mud_60m_woa.png) | [![flank_env_summer_mud_60m_woa 3-D scene and beam](figures/scenes/flank_env_summer_mud_60m_woa_3d.png)](figures/scenes/flank_env_summer_mud_60m_woa_3d.png) | [![flank_env_summer_mud_60m_woa 2-D rays and signal](figures/scenes/flank_env_summer_mud_60m_woa.png)](figures/scenes/flank_env_summer_mud_60m_woa.png) |

### `flank_env_gravel_30m_woa`

`flank_env_gravel_30m` with the WOA23 water of an analogue place (sonar-pavk): the Dover Strait approaches, winter; the analogue is ours (`configs/sites.yaml`); every other line the base's.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 30 m, 1 scene item, depth profile · **Bellhop 1-way TL (`transmission_loss.json`):** 52.9 dB at 3105 m, 3 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_env_gravel_30m_woa.html) · [2-D Geometry PNG](scenarios/flank_env_gravel_30m_woa.png) · [3-D Scene & Beam PNG](figures/scenes/flank_env_gravel_30m_woa_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_env_gravel_30m_woa.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_env_gravel_30m_woa geometry](scenarios/flank_env_gravel_30m_woa.png)](scenarios/flank_env_gravel_30m_woa.png) | [![flank_env_gravel_30m_woa 3-D scene and beam](figures/scenes/flank_env_gravel_30m_woa_3d.png)](figures/scenes/flank_env_gravel_30m_woa_3d.png) | [![flank_env_gravel_30m_woa 2-D rays and signal](figures/scenes/flank_env_gravel_30m_woa.png)](figures/scenes/flank_env_gravel_30m_woa.png) |

### `flank_env_deep_silt_1000m_woa`

`flank_env_deep_silt_1000m` with the WOA23 water of an analogue place (sonar-pavk): the Tasman slope off Sydney, summer; the analogue is ours (`configs/sites.yaml`); every other line the base's.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 1000 m, 1 scene item, depth profile · **Bellhop 1-way TL (`transmission_loss.json`):** 70.7 dB at 10032 m, 4 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_env_deep_silt_1000m_woa.html) · [2-D Geometry PNG](scenarios/flank_env_deep_silt_1000m_woa.png) · [3-D Scene & Beam PNG](figures/scenes/flank_env_deep_silt_1000m_woa_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_env_deep_silt_1000m_woa.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_env_deep_silt_1000m_woa geometry](scenarios/flank_env_deep_silt_1000m_woa.png)](scenarios/flank_env_deep_silt_1000m_woa.png) | [![flank_env_deep_silt_1000m_woa 3-D scene and beam](figures/scenes/flank_env_deep_silt_1000m_woa_3d.png)](figures/scenes/flank_env_deep_silt_1000m_woa_3d.png) | [![flank_env_deep_silt_1000m_woa 2-D rays and signal](figures/scenes/flank_env_deep_silt_1000m_woa.png)](figures/scenes/flank_env_deep_silt_1000m_woa.png) |

### `flank_12km_gaussbeam`

`flank_12km` with one option on (sonar-pygu): geometric Gaussian beams in our own tracer (`propagation.own_construction: gaussian`, opt-in) in place of the hat beams; in this smooth water the target's level stays within 0.5 dB of the hat beams'.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 100 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 67.3 dB at 12027 m, 4 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_gaussbeam.html) · [2-D Geometry PNG](scenarios/flank_12km_gaussbeam.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_gaussbeam_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_gaussbeam.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_gaussbeam geometry](scenarios/flank_12km_gaussbeam.png)](scenarios/flank_12km_gaussbeam.png) | [![flank_12km_gaussbeam 3-D scene and beam](figures/scenes/flank_12km_gaussbeam_3d.png)](figures/scenes/flank_12km_gaussbeam_3d.png) | [![flank_12km_gaussbeam 2-D rays and signal](figures/scenes/flank_12km_gaussbeam.png)](figures/scenes/flank_12km_gaussbeam.png) |

### `flank_12km_txpattern`

`flank_12km` with one option on (sonar-pygu): a source beam pattern applied to every eigenray by its launch angle (`propagation.own_source_pattern`, opt-in; ILLUSTRATIVE pattern, ours: -3 dB at +-10 deg to -30 dB beyond +-40 deg); steep bottom-bounce paths lose level.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 100 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 68.4 dB at 12027 m, 4 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_txpattern.html) · [2-D Geometry PNG](scenarios/flank_12km_txpattern.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_txpattern_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_txpattern.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_txpattern geometry](scenarios/flank_12km_txpattern.png)](scenarios/flank_12km_txpattern.png) | [![flank_12km_txpattern 3-D scene and beam](figures/scenes/flank_12km_txpattern_3d.png)](figures/scenes/flank_12km_txpattern_3d.png) | [![flank_12km_txpattern 2-D rays and signal](figures/scenes/flank_12km_txpattern.png)](figures/scenes/flank_12km_txpattern.png) |

### `flank_env_summer_mud_60m_spline`

`flank_env_summer_mud_60m` with one option on (sonar-pygu): the 4-point summer profile interpolated by a not-a-knot cubic spline (`propagation.environment.ssp_interpolation: S`, opt-in), which overshoots to 1526 m/s at 5 m and dips to 1471 m/s at 50 m.

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 60 m, 1 scene item, depth profile · **Bellhop 1-way TL (`transmission_loss.json`):** 100.6 dB at 4079 m, 4 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_env_summer_mud_60m_spline.html) · [2-D Geometry PNG](scenarios/flank_env_summer_mud_60m_spline.png) · [3-D Scene & Beam PNG](figures/scenes/flank_env_summer_mud_60m_spline_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_env_summer_mud_60m_spline.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_env_summer_mud_60m_spline geometry](scenarios/flank_env_summer_mud_60m_spline.png)](scenarios/flank_env_summer_mud_60m_spline.png) | [![flank_env_summer_mud_60m_spline 3-D scene and beam](figures/scenes/flank_env_summer_mud_60m_spline_3d.png)](figures/scenes/flank_env_summer_mud_60m_spline_3d.png) | [![flank_env_summer_mud_60m_spline 2-D rays and signal](figures/scenes/flank_env_summer_mud_60m_spline.png)](figures/scenes/flank_env_summer_mud_60m_spline.png) |

### `flank_12km_summer_profile_unmeasured`

`flank_12km_summer_profile` with the vehicle not told the profile (sonar-iiql; `profile_known: false`): the chain maps echo time to range with the record's one speed and places the bottom-bounced ship about 200 m too far at 12 km (`docs/tasks/PROFILE_RANGE.md`).

- **Sonar:** `flank_long_range` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 6 · **Scene:** depth 100 m, 1 scene item, depth profile · **Bellhop 1-way TL (`transmission_loss.json`):** 69.7 dB at 12027 m, 4 m depth · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_12km_summer_profile_unmeasured.html) · [2-D Geometry PNG](scenarios/flank_12km_summer_profile_unmeasured.png) · [3-D Scene & Beam PNG](figures/scenes/flank_12km_summer_profile_unmeasured_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_12km_summer_profile_unmeasured.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_12km_summer_profile_unmeasured geometry](scenarios/flank_12km_summer_profile_unmeasured.png)](scenarios/flank_12km_summer_profile_unmeasured.png) | [![flank_12km_summer_profile_unmeasured 3-D scene and beam](figures/scenes/flank_12km_summer_profile_unmeasured_3d.png)](figures/scenes/flank_12km_summer_profile_unmeasured_3d.png) | [![flank_12km_summer_profile_unmeasured 2-D rays and signal](figures/scenes/flank_12km_summer_profile_unmeasured.png)](figures/scenes/flank_12km_summer_profile_unmeasured.png) |

## 8. Stacked rows

| Scenario | Sonar & Band | Tier | Pings | Environment & Scene | Views |
| --- | --- | --- | --- | --- | --- |
| [`flank_elevation_free`](#flank_elevation_free) | `flank_long_range_3row` (flank, 96 ch, 4–6 kHz) | `free_field` | 5 | free field, 3 scene items | [Geometry](scenarios/flank_elevation_free.png) · [3-D](figures/scenes/flank_elevation_free_3d.png) · [Page](figures/scenes/flank_elevation_free.png) · [WebGL](figures/scenes/flank_elevation_free.html) |
| [`flank_elevation_shallow`](#flank_elevation_shallow) | `flank_long_range_3row` (flank, 96 ch, 4–6 kHz) | `image_source` | 4 | depth 100 m, 1 scene item | [Geometry](scenarios/flank_elevation_shallow.png) · [3-D](figures/scenes/flank_elevation_shallow_3d.png) · [Page](figures/scenes/flank_elevation_shallow.png) · [WebGL](figures/scenes/flank_elevation_shallow.html) |
| [`flank_elevation_rehearsal`](#flank_elevation_rehearsal) | `flank_long_range_3row_clocks` (flank, 96 ch, 4–6 kHz) | `image_source` | 3 | depth 100 m, 2 scene items | [Geometry](scenarios/flank_elevation_rehearsal.png) · [3-D](figures/scenes/flank_elevation_rehearsal_3d.png) · [Page](figures/scenes/flank_elevation_rehearsal.png) · [WebGL](figures/scenes/flank_elevation_rehearsal.html) |
| [`flank_face_2row_shallow`](#flank_face_2row_shallow) | `flank_long_range_2row` (flank, 64 ch, 4–6 kHz) | `image_source` | 4 | depth 100 m, 1 scene item | [Geometry](scenarios/flank_face_2row_shallow.png) · [3-D](figures/scenes/flank_face_2row_shallow_3d.png) · [Page](figures/scenes/flank_face_2row_shallow.png) · [WebGL](figures/scenes/flank_face_2row_shallow.html) |
| [`flank_elevation_short_range`](#flank_elevation_short_range) | `flank_long_range_3row` (flank, 96 ch, 4–6 kHz) | `free_field` | 6 (alt. short) | free field, 3 scene items | [Geometry](scenarios/flank_elevation_short_range.png) · [3-D](figures/scenes/flank_elevation_short_range_3d.png) · [Page](figures/scenes/flank_elevation_short_range.png) · [WebGL](figures/scenes/flank_elevation_short_range.html) |

### `flank_elevation_free`

Three rows on the face, rolled 3 degrees, three targets near 1 km above, level with and below the vehicle, free field: the reported depths must be the targets'.

- **Sonar:** `flank_long_range_3row` (flank, 96 ch, 4–6 kHz) · **Tier:** `free_field` · **Pings:** 5 · **Scene:** free field, 3 scene items · **Simulated (`scenes/index.json`):** 6 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_elevation_free.html) · [2-D Geometry PNG](scenarios/flank_elevation_free.png) · [3-D Scene & Beam PNG](figures/scenes/flank_elevation_free_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_elevation_free.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_elevation_free geometry](scenarios/flank_elevation_free.png)](scenarios/flank_elevation_free.png) | [![flank_elevation_free 3-D scene and beam](figures/scenes/flank_elevation_free_3d.png)](figures/scenes/flank_elevation_free_3d.png) | [![flank_elevation_free 2-D rays and signal](figures/scenes/flank_elevation_free.png)](figures/scenes/flank_elevation_free.png) |

### `flank_elevation_shallow`

Three rows at 30 m in 100 m of water over sand, a target at 50 m depth 1 km away; image-source multipath to second order.

- **Sonar:** `flank_long_range_3row` (flank, 96 ch, 4–6 kHz) · **Tier:** `image_source` · **Pings:** 4 · **Scene:** depth 100 m, 1 scene item · **Simulated (`scenes/index.json`):** 10 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_elevation_shallow.html) · [2-D Geometry PNG](scenarios/flank_elevation_shallow.png) · [3-D Scene & Beam PNG](figures/scenes/flank_elevation_shallow_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_elevation_shallow.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_elevation_shallow geometry](scenarios/flank_elevation_shallow.png)](scenarios/flank_elevation_shallow.png) | [![flank_elevation_shallow 3-D scene and beam](figures/scenes/flank_elevation_shallow_3d.png)](figures/scenes/flank_elevation_shallow_3d.png) | [![flank_elevation_shallow 2-D rays and signal](figures/scenes/flank_elevation_shallow.png)](figures/scenes/flank_elevation_shallow.png) |

### `flank_elevation_rehearsal`

The full stacked-row system as it would run: raw 102.4 kHz samples on twelve boards with their own clocks, the vehicle rolled and rolling, a deep and a shallow target near 1 km.

- **Sonar:** `flank_long_range_3row_clocks` (flank, 96 ch, 4–6 kHz) · **Tier:** `image_source` · **Pings:** 3 · **Scene:** depth 100 m, 2 scene items · **Simulated (`scenes/index.json`):** 12 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_elevation_rehearsal.html) · [2-D Geometry PNG](scenarios/flank_elevation_rehearsal.png) · [3-D Scene & Beam PNG](figures/scenes/flank_elevation_rehearsal_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_elevation_rehearsal.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_elevation_rehearsal geometry](scenarios/flank_elevation_rehearsal.png)](scenarios/flank_elevation_rehearsal.png) | [![flank_elevation_rehearsal 3-D scene and beam](figures/scenes/flank_elevation_rehearsal_3d.png)](figures/scenes/flank_elevation_rehearsal_3d.png) | [![flank_elevation_rehearsal 2-D rays and signal](figures/scenes/flank_elevation_rehearsal.png)](figures/scenes/flank_elevation_rehearsal.png) |

### `flank_face_2row_shallow`

Two rows on the face, 100 m over sand, a target at 60 m depth 3 km away.

- **Sonar:** `flank_long_range_2row` (flank, 64 ch, 4–6 kHz) · **Tier:** `image_source` · **Pings:** 4 · **Scene:** depth 100 m, 1 scene item · **Simulated (`scenes/index.json`):** 58 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_face_2row_shallow.html) · [2-D Geometry PNG](scenarios/flank_face_2row_shallow.png) · [3-D Scene & Beam PNG](figures/scenes/flank_face_2row_shallow_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_face_2row_shallow.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_face_2row_shallow geometry](scenarios/flank_face_2row_shallow.png)](scenarios/flank_face_2row_shallow.png) | [![flank_face_2row_shallow 3-D scene and beam](figures/scenes/flank_face_2row_shallow_3d.png)](figures/scenes/flank_face_2row_shallow_3d.png) | [![flank_face_2row_shallow 2-D rays and signal](figures/scenes/flank_face_2row_shallow.png)](figures/scenes/flank_face_2row_shallow.png) |

### `flank_elevation_short_range`

`flank_elevation_free`'s three targets near 1 km with the shipped 2 s sweep and the short-range mode (the same sweep at 0.25 s in turn): the targets are inside the long pulse's blind range, the short pings give each its depth within 2 m in both engines.

- **Sonar:** `flank_long_range_3row` (flank, 96 ch, 4–6 kHz) · **Tier:** `free_field` · **Pings:** 6 (alt. short) · **Scene:** free field, 3 scene items · **Simulated (`scenes/index.json`):** 6 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_elevation_short_range.html) · [2-D Geometry PNG](scenarios/flank_elevation_short_range.png) · [3-D Scene & Beam PNG](figures/scenes/flank_elevation_short_range_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_elevation_short_range.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_elevation_short_range geometry](scenarios/flank_elevation_short_range.png)](scenarios/flank_elevation_short_range.png) | [![flank_elevation_short_range 3-D scene and beam](figures/scenes/flank_elevation_short_range_3d.png)](figures/scenes/flank_elevation_short_range_3d.png) | [![flank_elevation_short_range 2-D rays and signal](figures/scenes/flank_elevation_short_range.png)](figures/scenes/flank_elevation_short_range.png) |

## 9. Staged builds

| Scenario | Sonar & Band | Tier | Pings | Environment & Scene | Views |
| --- | --- | --- | --- | --- | --- |
| [`flank_testauv_trial_1row`](#flank_testauv_trial_1row) | `flank_testauv_1row_clocks` (flank, 32 ch, 4–6 kHz) | `image_source` | 4 | depth 30 m, 1 scene item | [Geometry](scenarios/flank_testauv_trial_1row.png) · [3-D](figures/scenes/flank_testauv_trial_1row_3d.png) · [Page](figures/scenes/flank_testauv_trial_1row.png) · [WebGL](figures/scenes/flank_testauv_trial_1row.html) |
| [`flank_static_trial_2row`](#flank_static_trial_2row) | `flank_static_2row_clocks` (flank, 64 ch, 4–6 kHz) | `image_source` | 4 | depth 100 m, 1 scene item | [Geometry](scenarios/flank_static_trial_2row.png) · [3-D](figures/scenes/flank_static_trial_2row_3d.png) · [Page](figures/scenes/flank_static_trial_2row.png) · [WebGL](figures/scenes/flank_static_trial_2row.html) |
| [`flank_static_trial_3row`](#flank_static_trial_3row) | `flank_static_3row_clocks` (flank, 96 ch, 4–6 kHz) | `image_source` | 4 | depth 30 m, 1 scene item | [Geometry](scenarios/flank_static_trial_3row.png) · [3-D](figures/scenes/flank_static_trial_3row_3d.png) · [Page](figures/scenes/flank_static_trial_3row.png) · [WebGL](figures/scenes/flank_static_trial_3row.html) |
| [`flank_static_free`](#flank_static_free) | `flank_static_3row` (flank, 96 ch, 4–6 kHz) | `free_field` | 4 | free field, 3 scene items | [Geometry](scenarios/flank_static_free.png) · [3-D](figures/scenes/flank_static_free_3d.png) · [Page](figures/scenes/flank_static_free.png) · [WebGL](figures/scenes/flank_static_free.html) |
| [`flank_static_passing`](#flank_static_passing) | `flank_static_3row` (flank, 96 ch, 4–6 kHz) | `image_source` | 8 | depth 30 m, 1 scene item | [Geometry](scenarios/flank_static_passing.png) · [3-D](figures/scenes/flank_static_passing_3d.png) · [Page](figures/scenes/flank_static_passing.png) · [WebGL](figures/scenes/flank_static_passing.html) |

### `flank_testauv_trial_1row`

Stage 1: the one-row prototype on the test AUV at 10 m in 30 m of water, a +10 dB target at 500 m, 15 m deep.

- **Sonar:** `flank_testauv_1row_clocks` (flank, 32 ch, 4–6 kHz) · **Tier:** `image_source` · **Pings:** 4 · **Scene:** depth 30 m, 1 scene item · **Simulated (`scenes/index.json`):** 38 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_testauv_trial_1row.html) · [2-D Geometry PNG](scenarios/flank_testauv_trial_1row.png) · [3-D Scene & Beam PNG](figures/scenes/flank_testauv_trial_1row_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_testauv_trial_1row.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_testauv_trial_1row geometry](scenarios/flank_testauv_trial_1row.png)](scenarios/flank_testauv_trial_1row.png) | [![flank_testauv_trial_1row 3-D scene and beam](figures/scenes/flank_testauv_trial_1row_3d.png)](figures/scenes/flank_testauv_trial_1row_3d.png) | [![flank_testauv_trial_1row 2-D rays and signal](figures/scenes/flank_testauv_trial_1row.png)](figures/scenes/flank_testauv_trial_1row.png) |

### `flank_static_trial_2row`

Stage 2: the two-row static frame against a target 2.6 km away, 30 m below it.

- **Sonar:** `flank_static_2row_clocks` (flank, 64 ch, 4–6 kHz) · **Tier:** `image_source` · **Pings:** 4 · **Scene:** depth 100 m, 1 scene item · **Simulated (`scenes/index.json`):** 50 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_static_trial_2row.html) · [2-D Geometry PNG](scenarios/flank_static_trial_2row.png) · [3-D Scene & Beam PNG](figures/scenes/flank_static_trial_2row_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_static_trial_2row.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_static_trial_2row geometry](scenarios/flank_static_trial_2row.png)](scenarios/flank_static_trial_2row.png) | [![flank_static_trial_2row 3-D scene and beam](figures/scenes/flank_static_trial_2row_3d.png)](figures/scenes/flank_static_trial_2row_3d.png) | [![flank_static_trial_2row 2-D rays and signal](figures/scenes/flank_static_trial_2row.png)](figures/scenes/flank_static_trial_2row.png) |

### `flank_static_trial_3row`

Stage 3: the three-row static frame against a target at 150 m, 8 m below it.

- **Sonar:** `flank_static_3row_clocks` (flank, 96 ch, 4–6 kHz) · **Tier:** `image_source` · **Pings:** 4 · **Scene:** depth 30 m, 1 scene item · **Simulated (`scenes/index.json`):** 22 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_static_trial_3row.html) · [2-D Geometry PNG](scenarios/flank_static_trial_3row.png) · [3-D Scene & Beam PNG](figures/scenes/flank_static_trial_3row_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_static_trial_3row.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_static_trial_3row geometry](scenarios/flank_static_trial_3row.png)](scenarios/flank_static_trial_3row.png) | [![flank_static_trial_3row 3-D scene and beam](figures/scenes/flank_static_trial_3row_3d.png)](figures/scenes/flank_static_trial_3row_3d.png) | [![flank_static_trial_3row 2-D rays and signal](figures/scenes/flank_static_trial_3row.png)](figures/scenes/flank_static_trial_3row.png) |

### `flank_static_free`

The three-row static frame in free field, three targets about 400 m off at known depths.

- **Sonar:** `flank_static_3row` (flank, 96 ch, 4–6 kHz) · **Tier:** `free_field` · **Pings:** 4 · **Scene:** free field, 3 scene items · **Simulated (`scenes/index.json`):** 6 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_static_free.html) · [2-D Geometry PNG](scenarios/flank_static_free.png) · [3-D Scene & Beam PNG](figures/scenes/flank_static_free_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_static_free.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_static_free geometry](scenarios/flank_static_free.png)](scenarios/flank_static_free.png) | [![flank_static_free 3-D scene and beam](figures/scenes/flank_static_free_3d.png)](figures/scenes/flank_static_free_3d.png) | [![flank_static_free 2-D rays and signal](figures/scenes/flank_static_free.png)](figures/scenes/flank_static_free.png) |

### `flank_static_passing`

A target passing the three-row frame 400 m off at 3 m/s, eight pings, 30 m of water over sand.

- **Sonar:** `flank_static_3row` (flank, 96 ch, 4–6 kHz) · **Tier:** `image_source` · **Pings:** 8 · **Scene:** depth 30 m, 1 scene item · **Simulated (`scenes/index.json`):** 6 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_static_passing.html) · [2-D Geometry PNG](scenarios/flank_static_passing.png) · [3-D Scene & Beam PNG](figures/scenes/flank_static_passing_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_static_passing.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_static_passing geometry](scenarios/flank_static_passing.png)](scenarios/flank_static_passing.png) | [![flank_static_passing 3-D scene and beam](figures/scenes/flank_static_passing_3d.png)](figures/scenes/flank_static_passing_3d.png) | [![flank_static_passing 2-D rays and signal](figures/scenes/flank_static_passing.png)](figures/scenes/flank_static_passing.png) |

## 10. Direct sound and overload

| Scenario | Sonar & Band | Tier | Pings | Environment & Scene | Views |
| --- | --- | --- | --- | --- | --- |
| [`flank_testauv_direct_overload`](#flank_testauv_direct_overload) | `flank_testauv_1row` (flank, 32 ch, 4–6 kHz) | `image_source` | 2 | depth 30 m, 2 scene items | [Geometry](scenarios/flank_testauv_direct_overload.png) · [3-D](figures/scenes/flank_testauv_direct_overload_3d.png) · [Page](figures/scenes/flank_testauv_direct_overload.png) · [WebGL](figures/scenes/flank_testauv_direct_overload.html) |
| [`flank_testauv_direct_overload_fast`](#flank_testauv_direct_overload_fast) | `flank_testauv_1row` (flank, 32 ch, 4–6 kHz) | `image_source` | 2 | depth 30 m, 2 scene items | [Geometry](scenarios/flank_testauv_direct_overload_fast.png) · [3-D](figures/scenes/flank_testauv_direct_overload_fast_3d.png) · [Page](figures/scenes/flank_testauv_direct_overload_fast.png) · [WebGL](figures/scenes/flank_testauv_direct_overload_fast.html) |
| [`flank_testauv_direct_overload_gain_switch`](#flank_testauv_direct_overload_gain_switch) | `flank_testauv_1row` (flank, 32 ch, 4–6 kHz) | `image_source` | 2 | depth 30 m, 2 scene items | [Geometry](scenarios/flank_testauv_direct_overload_gain_switch.png) · [3-D](figures/scenes/flank_testauv_direct_overload_gain_switch_3d.png) · [Page](figures/scenes/flank_testauv_direct_overload_gain_switch.png) · [WebGL](figures/scenes/flank_testauv_direct_overload_gain_switch.html) |

### `flank_testauv_direct_overload`

The one-row prototype with a 0.1 s pulse, targets at 150 m and 350 m, and a front end that overloads on the projector's direct sound and recovers slowly.

- **Sonar:** `flank_testauv_1row` (flank, 32 ch, 4–6 kHz) · **Tier:** `image_source` · **Pings:** 2 · **Scene:** depth 30 m, 2 scene items · **Simulated (`scenes/index.json`):** 12 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_testauv_direct_overload.html) · [2-D Geometry PNG](scenarios/flank_testauv_direct_overload.png) · [3-D Scene & Beam PNG](figures/scenes/flank_testauv_direct_overload_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_testauv_direct_overload.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_testauv_direct_overload geometry](scenarios/flank_testauv_direct_overload.png)](scenarios/flank_testauv_direct_overload.png) | [![flank_testauv_direct_overload 3-D scene and beam](figures/scenes/flank_testauv_direct_overload_3d.png)](figures/scenes/flank_testauv_direct_overload_3d.png) | [![flank_testauv_direct_overload 2-D rays and signal](figures/scenes/flank_testauv_direct_overload.png)](figures/scenes/flank_testauv_direct_overload.png) |

### `flank_testauv_direct_overload_fast`

The same with a front end that is dead for 5 ms after it last clipped and recovers with a 2 ms time constant.

- **Sonar:** `flank_testauv_1row` (flank, 32 ch, 4–6 kHz) · **Tier:** `image_source` · **Pings:** 2 · **Scene:** depth 30 m, 2 scene items · **Simulated (`scenes/index.json`):** 12 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_testauv_direct_overload_fast.html) · [2-D Geometry PNG](scenarios/flank_testauv_direct_overload_fast.png) · [3-D Scene & Beam PNG](figures/scenes/flank_testauv_direct_overload_fast_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_testauv_direct_overload_fast.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_testauv_direct_overload_fast geometry](scenarios/flank_testauv_direct_overload_fast.png)](scenarios/flank_testauv_direct_overload_fast.png) | [![flank_testauv_direct_overload_fast 3-D scene and beam](figures/scenes/flank_testauv_direct_overload_fast_3d.png)](figures/scenes/flank_testauv_direct_overload_fast_3d.png) | [![flank_testauv_direct_overload_fast 2-D rays and signal](figures/scenes/flank_testauv_direct_overload_fast.png)](figures/scenes/flank_testauv_direct_overload_fast.png) |

### `flank_testauv_direct_overload_gain_switch`

The same with the gain held 40 dB down while the projector transmits; nothing clips.

- **Sonar:** `flank_testauv_1row` (flank, 32 ch, 4–6 kHz) · **Tier:** `image_source` · **Pings:** 2 · **Scene:** depth 30 m, 2 scene items · **Simulated (`scenes/index.json`):** 12 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_testauv_direct_overload_gain_switch.html) · [2-D Geometry PNG](scenarios/flank_testauv_direct_overload_gain_switch.png) · [3-D Scene & Beam PNG](figures/scenes/flank_testauv_direct_overload_gain_switch_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_testauv_direct_overload_gain_switch.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_testauv_direct_overload_gain_switch geometry](scenarios/flank_testauv_direct_overload_gain_switch.png)](scenarios/flank_testauv_direct_overload_gain_switch.png) | [![flank_testauv_direct_overload_gain_switch 3-D scene and beam](figures/scenes/flank_testauv_direct_overload_gain_switch_3d.png)](figures/scenes/flank_testauv_direct_overload_gain_switch_3d.png) | [![flank_testauv_direct_overload_gain_switch 2-D rays and signal](figures/scenes/flank_testauv_direct_overload_gain_switch.png)](figures/scenes/flank_testauv_direct_overload_gain_switch.png) |

## 11. Fjord-type water

| Scenario | Sonar & Band | Tier | Pings | Environment & Scene | Views |
| --- | --- | --- | --- | --- | --- |
| [`fjord_testauv_trial_1row`](#fjord_testauv_trial_1row) | `flank_testauv_1row_clocks` (flank, 32 ch, 4–6 kHz) | `eigenray` | 4 | depth 50 m, 1 scene item | [Geometry](scenarios/fjord_testauv_trial_1row.png) · [3-D](figures/scenes/fjord_testauv_trial_1row_3d.png) · [Page](figures/scenes/fjord_testauv_trial_1row.png) · [WebGL](figures/scenes/fjord_testauv_trial_1row.html) |
| [`fjord_static_trial_2row`](#fjord_static_trial_2row) | `flank_static_2row_clocks` (flank, 64 ch, 4–6 kHz) | `eigenray` | 4 | depth 50 m, 1 scene item | [Geometry](scenarios/fjord_static_trial_2row.png) · [3-D](figures/scenes/fjord_static_trial_2row_3d.png) · [Page](figures/scenes/fjord_static_trial_2row.png) · [WebGL](figures/scenes/fjord_static_trial_2row.html) |
| [`fjord_static_trial_3row`](#fjord_static_trial_3row) | `flank_static_3row_clocks` (flank, 96 ch, 4–6 kHz) | `eigenray` | 4 | depth 50 m, 1 scene item | [Geometry](scenarios/fjord_static_trial_3row.png) · [3-D](figures/scenes/fjord_static_trial_3row_3d.png) · [Page](figures/scenes/fjord_static_trial_3row.png) · [WebGL](figures/scenes/fjord_static_trial_3row.html) |

### `fjord_testauv_trial_1row`

`flank_testauv_trial_1row` in the fjord's water: target at 500 m.

- **Sonar:** `flank_testauv_1row_clocks` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 4 · **Scene:** depth 50 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 50.5 dB at 500 m, 15 m depth · **Simulated (`scenes/index.json`):** 24 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fjord_testauv_trial_1row.html) · [2-D Geometry PNG](scenarios/fjord_testauv_trial_1row.png) · [3-D Scene & Beam PNG](figures/scenes/fjord_testauv_trial_1row_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fjord_testauv_trial_1row.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fjord_testauv_trial_1row geometry](scenarios/fjord_testauv_trial_1row.png)](scenarios/fjord_testauv_trial_1row.png) | [![fjord_testauv_trial_1row 3-D scene and beam](figures/scenes/fjord_testauv_trial_1row_3d.png)](figures/scenes/fjord_testauv_trial_1row_3d.png) | [![fjord_testauv_trial_1row 2-D rays and signal](figures/scenes/fjord_testauv_trial_1row.png)](figures/scenes/fjord_testauv_trial_1row.png) |

### `fjord_static_trial_2row`

The two-row static frame against a target 2.6 km away; a 53 m sill blocks the direct path.

- **Sonar:** `flank_static_2row_clocks` (flank, 64 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 4 · **Scene:** depth 50 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 56.1 dB at 2600 m, 60 m depth · **Simulated (`scenes/index.json`):** 24 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fjord_static_trial_2row.html) · [2-D Geometry PNG](scenarios/fjord_static_trial_2row.png) · [3-D Scene & Beam PNG](figures/scenes/fjord_static_trial_2row_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fjord_static_trial_2row.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fjord_static_trial_2row geometry](scenarios/fjord_static_trial_2row.png)](scenarios/fjord_static_trial_2row.png) | [![fjord_static_trial_2row 3-D scene and beam](figures/scenes/fjord_static_trial_2row_3d.png)](figures/scenes/fjord_static_trial_2row_3d.png) | [![fjord_static_trial_2row 2-D rays and signal](figures/scenes/fjord_static_trial_2row.png)](figures/scenes/fjord_static_trial_2row.png) |

### `fjord_static_trial_3row`

The three-row static frame against a target at 150 m.

- **Sonar:** `flank_static_3row_clocks` (flank, 96 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 4 · **Scene:** depth 50 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 41.4 dB at 150 m, 18 m depth · **Simulated (`scenes/index.json`):** 24 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fjord_static_trial_3row.html) · [2-D Geometry PNG](scenarios/fjord_static_trial_3row.png) · [3-D Scene & Beam PNG](figures/scenes/fjord_static_trial_3row_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fjord_static_trial_3row.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fjord_static_trial_3row geometry](scenarios/fjord_static_trial_3row.png)](scenarios/fjord_static_trial_3row.png) | [![fjord_static_trial_3row 3-D scene and beam](figures/scenes/fjord_static_trial_3row_3d.png)](figures/scenes/fjord_static_trial_3row_3d.png) | [![fjord_static_trial_3row 2-D rays and signal](figures/scenes/fjord_static_trial_3row.png)](figures/scenes/fjord_static_trial_3row.png) |

## 12. Water that changes with range

| Scenario | Sonar & Band | Tier | Pings | Environment & Scene | Views |
| --- | --- | --- | --- | --- | --- |
| [`ssp_front_static_trial_2row`](#ssp_front_static_trial_2row) | `flank_static_2row_clocks` (flank, 64 ch, 4–6 kHz) | `eigenray` | 4 | depth 100 m, 1 scene item | [Geometry](scenarios/ssp_front_static_trial_2row.png) · [3-D](figures/scenes/ssp_front_static_trial_2row_3d.png) · [Page](figures/scenes/ssp_front_static_trial_2row.png) · [WebGL](figures/scenes/ssp_front_static_trial_2row.html) |
| [`ssp_front_testauv_trial_1row`](#ssp_front_testauv_trial_1row) | `flank_testauv_1row_clocks` (flank, 32 ch, 4–6 kHz) | `eigenray` | 4 | depth 30 m, 1 scene item | [Geometry](scenarios/ssp_front_testauv_trial_1row.png) · [3-D](figures/scenes/ssp_front_testauv_trial_1row_3d.png) · [Page](figures/scenes/ssp_front_testauv_trial_1row.png) · [WebGL](figures/scenes/ssp_front_testauv_trial_1row.html) |
| [`ssp_thermocline_static_trial_3row`](#ssp_thermocline_static_trial_3row) | `flank_static_3row_clocks` (flank, 96 ch, 4–6 kHz) | `eigenray` | 4 | depth 100 m, 1 scene item | [Geometry](scenarios/ssp_thermocline_static_trial_3row.png) · [3-D](figures/scenes/ssp_thermocline_static_trial_3row_3d.png) · [Page](figures/scenes/ssp_thermocline_static_trial_3row.png) · [WebGL](figures/scenes/ssp_thermocline_static_trial_3row.html) |

### `ssp_front_static_trial_2row`

The two-row static frame against a target at 2.6 km, 60 m deep, with a front 1.2 to 1.4 km out.

- **Sonar:** `flank_static_2row_clocks` (flank, 64 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 4 · **Scene:** depth 100 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 57.9 dB at 2600 m, 60 m depth · **Simulated (`scenes/index.json`):** 24 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/ssp_front_static_trial_2row.html) · [2-D Geometry PNG](scenarios/ssp_front_static_trial_2row.png) · [3-D Scene & Beam PNG](figures/scenes/ssp_front_static_trial_2row_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/ssp_front_static_trial_2row.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![ssp_front_static_trial_2row geometry](scenarios/ssp_front_static_trial_2row.png)](scenarios/ssp_front_static_trial_2row.png) | [![ssp_front_static_trial_2row 3-D scene and beam](figures/scenes/ssp_front_static_trial_2row_3d.png)](figures/scenes/ssp_front_static_trial_2row_3d.png) | [![ssp_front_static_trial_2row 2-D rays and signal](figures/scenes/ssp_front_static_trial_2row.png)](figures/scenes/ssp_front_static_trial_2row.png) |

### `ssp_front_testauv_trial_1row`

The one-row prototype against a target at 500 m, 15 m deep, in 30 m of water, with a front 200 to 300 m out.

- **Sonar:** `flank_testauv_1row_clocks` (flank, 32 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 4 · **Scene:** depth 30 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 45.9 dB at 500 m, 15 m depth · **Simulated (`scenes/index.json`):** 24 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/ssp_front_testauv_trial_1row.html) · [2-D Geometry PNG](scenarios/ssp_front_testauv_trial_1row.png) · [3-D Scene & Beam PNG](figures/scenes/ssp_front_testauv_trial_1row_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/ssp_front_testauv_trial_1row.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![ssp_front_testauv_trial_1row geometry](scenarios/ssp_front_testauv_trial_1row.png)](scenarios/ssp_front_testauv_trial_1row.png) | [![ssp_front_testauv_trial_1row 3-D scene and beam](figures/scenes/ssp_front_testauv_trial_1row_3d.png)](figures/scenes/ssp_front_testauv_trial_1row_3d.png) | [![ssp_front_testauv_trial_1row 2-D rays and signal](figures/scenes/ssp_front_testauv_trial_1row.png)](figures/scenes/ssp_front_testauv_trial_1row.png) |

### `ssp_thermocline_static_trial_3row`

The three-row static frame against the same target under a mixed layer that deepens from 15 m at the array to 45 m at 3 km.

- **Sonar:** `flank_static_3row_clocks` (flank, 96 ch, 4–6 kHz) · **Tier:** `eigenray` · **Pings:** 4 · **Scene:** depth 100 m, 1 scene item · **Bellhop 1-way TL (`transmission_loss.json`):** 57.4 dB at 2600 m, 60 m depth · **Simulated (`scenes/index.json`):** 24 eigenrays
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/ssp_thermocline_static_trial_3row.html) · [2-D Geometry PNG](scenarios/ssp_thermocline_static_trial_3row.png) · [3-D Scene & Beam PNG](figures/scenes/ssp_thermocline_static_trial_3row_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/ssp_thermocline_static_trial_3row.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![ssp_thermocline_static_trial_3row geometry](scenarios/ssp_thermocline_static_trial_3row.png)](scenarios/ssp_thermocline_static_trial_3row.png) | [![ssp_thermocline_static_trial_3row 3-D scene and beam](figures/scenes/ssp_thermocline_static_trial_3row_3d.png)](figures/scenes/ssp_thermocline_static_trial_3row_3d.png) | [![ssp_thermocline_static_trial_3row 2-D rays and signal](figures/scenes/ssp_thermocline_static_trial_3row.png)](figures/scenes/ssp_thermocline_static_trial_3row.png) |

## Equivalence scenes (`sonar-kvjc`)

The four scenes added for the equivalence fixes (the owner, 2026-12-04): each shows a fix acting that is on by default since then (`tests/python/test_equivalence_scenes.py`). They also sit in their families' lists of `docs/handoff/SIMULATION.md` section 4.

| Scenario | Sonar | Tier | Pings | Scene | Views |
| --- | --- | --- | --- | --- | --- |
| [`fls_120k_sea_state_mine`](#fls_120k_sea_state_mine) | `fls_120k_cross` (fls, 128 ch, 110–130 kHz) | `image_source` | 2 | depth 30 m, 3 scene items, sea state 4 | [Geometry](scenarios/fls_120k_sea_state_mine.png) · [3-D](figures/scenes/fls_120k_sea_state_mine_3d.png) · [Page](figures/scenes/fls_120k_sea_state_mine.png) · [WebGL](figures/scenes/fls_120k_sea_state_mine.html) |
| [`sas_auv_mesh_multipath`](#sas_auv_mesh_multipath) | `sas_minsas120` (sas, 48 ch, 310–350 kHz) | `image_source` | 7 | depth 25 m, 2 scene items, sea state 3 | [Geometry](scenarios/sas_auv_mesh_multipath.png) · [3-D](figures/scenes/sas_auv_mesh_multipath_3d.png) · [Page](figures/scenes/sas_auv_mesh_multipath.png) · [WebGL](figures/scenes/sas_auv_mesh_multipath.html) |
| [`sas_auv_mesh_multipath_realenv`](#sas_auv_mesh_multipath_realenv) | `sas_minsas120` (sas, 48 ch, 310–350 kHz) | `refracted` | 7 | depth 25 m, 2 scene items, sea state 3, depth profile | [Geometry](scenarios/sas_auv_mesh_multipath_realenv.png) · [3-D](figures/scenes/sas_auv_mesh_multipath_realenv_3d.png) · [Page](figures/scenes/sas_auv_mesh_multipath_realenv.png) · [WebGL](figures/scenes/sas_auv_mesh_multipath_realenv.html) |
| [`flank_trial_sea_state_bubble`](#flank_trial_sea_state_bubble) | `flank_testauv_1row` (flank) | `image_source` | 2 | depth 40 m, 1 mesh, sea state 5, bubble law | [Geometry](scenarios/flank_trial_sea_state_bubble.png) · [3-D](figures/scenes/flank_trial_sea_state_bubble_3d.png) · [Page](figures/scenes/flank_trial_sea_state_bubble.png) · [WebGL](figures/scenes/flank_trial_sea_state_bubble.html) |
| [`flank_elastic_layered_bottom`](#flank_elastic_layered_bottom) | `flank_32` (flank, 32 ch, 6–10 kHz) | `eigenray` | 1 | depth 60 m, elastic layered inline bottom | [Geometry](scenarios/flank_elastic_layered_bottom.png) · [3-D](figures/scenes/flank_elastic_layered_bottom_3d.png) · [Page](figures/scenes/flank_elastic_layered_bottom.png) · [WebGL](figures/scenes/flank_elastic_layered_bottom.html) |

### `fls_120k_sea_state_mine`

- **Sonar:** `fls_120k_cross` (fls, 128 ch, 110–130 kHz) · **Tier:** `image_source` · **Pings:** 2 · **Scene:** depth 30 m, 3 scene items, sea state 4
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/fls_120k_sea_state_mine.html) · [2-D Geometry PNG](scenarios/fls_120k_sea_state_mine.png) · [3-D Scene & Beam PNG](figures/scenes/fls_120k_sea_state_mine_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/fls_120k_sea_state_mine.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![fls_120k_sea_state_mine geometry](scenarios/fls_120k_sea_state_mine.png)](scenarios/fls_120k_sea_state_mine.png) | [![fls_120k_sea_state_mine 3-D scene and beam](figures/scenes/fls_120k_sea_state_mine_3d.png)](figures/scenes/fls_120k_sea_state_mine_3d.png) | [![fls_120k_sea_state_mine 2-D rays and signal](figures/scenes/fls_120k_sea_state_mine.png)](figures/scenes/fls_120k_sea_state_mine.png) |

### `sas_auv_mesh_multipath`

- **Sonar:** `sas_minsas120` (sas, 48 ch, 310–350 kHz) · **Tier:** `image_source` · **Pings:** 7 · **Scene:** depth 25 m, 2 scene items, sea state 3
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/sas_auv_mesh_multipath.html) · [2-D Geometry PNG](scenarios/sas_auv_mesh_multipath.png) · [3-D Scene & Beam PNG](figures/scenes/sas_auv_mesh_multipath_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/sas_auv_mesh_multipath.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![sas_auv_mesh_multipath geometry](scenarios/sas_auv_mesh_multipath.png)](scenarios/sas_auv_mesh_multipath.png) | [![sas_auv_mesh_multipath 3-D scene and beam](figures/scenes/sas_auv_mesh_multipath_3d.png)](figures/scenes/sas_auv_mesh_multipath_3d.png) | [![sas_auv_mesh_multipath 2-D rays and signal](figures/scenes/sas_auv_mesh_multipath.png)](figures/scenes/sas_auv_mesh_multipath.png) |

### `sas_auv_mesh_multipath_realenv`

Realistic-environment twin of `sas_auv_mesh_multipath` (sonar-umqd, 2026-12-08; a new file, the base unchanged): winter mixed water (ours, 1488.0 to 1488.4 m/s), bed flat (nothing in the scene for relief to act on); `refracted`. Illustrative (ours): no site was measured.

- **Sonar:** `sas_minsas120` (sas, 48 ch, 310–350 kHz) · **Tier:** `refracted` · **Pings:** 7 · **Scene:** depth 25 m, 2 scene items, sea state 3, depth profile · **Views:** the geometry diagram and the 3-D figure are drawn; the scene page and the WebGL page are owed to the next GPU gallery run
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/sas_auv_mesh_multipath_realenv.html) · [2-D Geometry PNG](scenarios/sas_auv_mesh_multipath_realenv.png) · [3-D Scene & Beam PNG](figures/scenes/sas_auv_mesh_multipath_realenv_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/sas_auv_mesh_multipath_realenv.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![sas_auv_mesh_multipath_realenv geometry](scenarios/sas_auv_mesh_multipath_realenv.png)](scenarios/sas_auv_mesh_multipath_realenv.png) | [![sas_auv_mesh_multipath_realenv 3-D scene and beam](figures/scenes/sas_auv_mesh_multipath_realenv_3d.png)](figures/scenes/sas_auv_mesh_multipath_realenv_3d.png) | [![sas_auv_mesh_multipath_realenv 2-D rays and signal](figures/scenes/sas_auv_mesh_multipath_realenv.png)](figures/scenes/sas_auv_mesh_multipath_realenv.png) |

### `flank_trial_sea_state_bubble`

- **Sonar:** `flank_testauv_1row` (flank) · **Tier:** `image_source` · **Pings:** 2 · **Scene:** depth 40 m, 1 mesh, sea state 5, bubble law
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_trial_sea_state_bubble.html) · [2-D Geometry PNG](scenarios/flank_trial_sea_state_bubble.png) · [3-D Scene & Beam PNG](figures/scenes/flank_trial_sea_state_bubble_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_trial_sea_state_bubble.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_trial_sea_state_bubble geometry](scenarios/flank_trial_sea_state_bubble.png)](scenarios/flank_trial_sea_state_bubble.png) | [![flank_trial_sea_state_bubble 3-D scene and beam](figures/scenes/flank_trial_sea_state_bubble_3d.png)](figures/scenes/flank_trial_sea_state_bubble_3d.png) | [![flank_trial_sea_state_bubble 2-D rays and signal](figures/scenes/flank_trial_sea_state_bubble.png)](figures/scenes/flank_trial_sea_state_bubble.png) |

### `flank_elastic_layered_bottom`

- **Sonar:** `flank_32` (flank, 32 ch, 6–10 kHz) · **Tier:** `eigenray` · **Pings:** 1 · **Scene:** depth 60 m, elastic layered inline bottom
- **Interactive & full-size views:** [Interactive 3-D WebGL Scene & Volumetric Beam Explorer](figures/scenes/flank_elastic_layered_bottom.html) · [2-D Geometry PNG](scenarios/flank_elastic_layered_bottom.png) · [3-D Scene & Beam PNG](figures/scenes/flank_elastic_layered_bottom_3d.png) · [2-D Rays & Signal Page PNG](figures/scenes/flank_elastic_layered_bottom.png)

| 2-D Geometry, Bathymetry, SSP & TL | 3-D Scene, Multipath & Volumetric Beam | GPU-Simulated 2-D Rays, Beams & Signal |
| :---: | :---: | :---: |
| [![flank_elastic_layered_bottom geometry](scenarios/flank_elastic_layered_bottom.png)](scenarios/flank_elastic_layered_bottom.png) | [![flank_elastic_layered_bottom 3-D scene and beam](figures/scenes/flank_elastic_layered_bottom_3d.png)](figures/scenes/flank_elastic_layered_bottom_3d.png) | [![flank_elastic_layered_bottom 2-D rays and signal](figures/scenes/flank_elastic_layered_bottom.png)](figures/scenes/flank_elastic_layered_bottom.png) |
