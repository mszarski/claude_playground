# Handoff: FLS receiver noise, self-noise and shadow fill (`sonar-lhd7`), paused 2026-12-09

Branch `pkg/w10-flsnoise`: `pkg/w10-refs2` and `pkg/w10-int` (39d3f06) merged in; `pkg/w10-tsrefs` NOT merged (it
has C++, no build). No C++ changed here; the module used was a copy of the w10-int build (libs unchanged since).

## Done and measured
- Wave-1 receiver noise on the FLS scenes: Wenz (calibrated sonars), link-budget white `noise_rms` (`fls_300k` and
  `fls_750k`), pool levels (probes). `point_grid_p4_2v` stays silent: its targets were lost at the probe's bare gain.
- The thermal term is Mellen (1952) Eq. (3): `docs/references/thermal_noise_mellen_1952.md`, test.
- Option `receiver.self_noise` (`sim/noise.py` `self_noise_level_db`, `sim/simulator.py` `_self_noise`):
  {noise_figure_db, efficiency} or {level_db}, plus `reference_source_level_db` for uncalibrated chains. It is NumPy,
  so both engines get it. It draws from its own generator, so switching it on re-draws nothing else (test).
- Default (owner): every FLS and SAS sonar file has `receive.self_noise: {level_db: 36.0}`. Ours: Butler's
  20 nV/sqrt(Hz) over -190 dB. Total noise against F/eta: -3.0 dB (120 kHz) to -12.9 dB (2.72 MHz).
- Every sea FLS scene sets `self_noise: true` except `fls_170k_traffic` and `_realenv`, which await the small-craft
  hull (`sonar-ba7d`, `pkg/w10-hull`; do not touch the boats).
- `fls_120k_cluttered_seabed`: the anchored-speed bound is now a five-seed criterion (owner-approved relaxation).
- Re-pinned:
  - seafloor noise test: (-40, -30) / (-44, -34)
  - SAS level test: `== 36.0`
  - harbour object-over-median bounds: > 40 / > 40 / > 25
- The calibration tests drop `self_noise` from their template.
- Scratch results: `/tmp/claude-0/-home-user-claude-playground/32e65dcd-82ae-5f75-a363-7372d2e7f847/scratchpad/w10/flsnoise/`
  (`results_ab.jsonl`, `shadow_study.txt`, `quick36.txt`, `boat_ts.txt`).

## Half done (commit 2379a05, WIP, tests NOT run)
- `fls_330k_3d_avoidance` to multiscale (owner's choice). `configs/deploy/fls_330k_3d.yaml`: `cell_statistic:
  multiscale`, `cfar: {guard_m: 3.2, train_m: 12.0, range_estimate: centroid}`. Its scene sets `self_noise: true`.
  Measured, both engines equal, one detection each: 44.98 / 44.73 / 45.00 / 45.20 m (1-row, -15, 0, +15). These are
  inside the test's existing bounds.
- The opt-in sidelobe envelope on the mean path: not started (follow-up).

## Shadow fill (nothing switched)
Shadow re adjacent bed, ping 0, ours.
- Now: beamformer and range sidelobes, about -30 dB at short range; noise on the mesh wrecks.
- `image_source` with a flat lossless surface and the illustrative sand:

  | scene | before -> after (dB) | run-time factor |
  | --- | --- | --- |
  | `seafloor_objects_fls` | -30.0 -> -24.2 | 3.5x |
  | `fls_glints_on_sediment` | -30.8 -> -28.2 | 4x |
  | `harbour_fls_750k` | -12.1 -> -7.4 | 8x |
  | `fls_750k_mesh_harbour_hull` | -15.4 -> -5.4 | 9x |
  | `fls_330k_mesh_shipwreck` | -25.3 -> -6.8 | 10x |
  | `fls_120k_mesh_shipwreck` | -23.8 -> -12.6 | 26x |

- `fls_330k_mesh_shipwreck` by path: surface alone -3.7, bottom alone -20.9. The fill is surface multipath lighting the
  bed behind the 3 m wreck (30 m water, sonar 16 m, about 95 m).
- `seafloor_objects_fls`: the fill is the bottom image only.
- The 5 m/s wind check is OPEN. The first run typed the wrong key and no wind reached the paths. The fixed run (it
  gives `time_spread.surface`) was stopped at the pause. This decides whether -6.8 dB is the lossless-mirror artefact.
- Volume: no sourced Sv; stays opt-in.
- Missing from the tree: forward diffraction/penumbra, and the diffuse layer on moving meshes.
- Anchor: no measured shadow contrast exists. The owner is to supply an image; not yet written into
  `docs/tasks/VISUAL_REVIEW.md` or `docs/tasks/SAS_IMAGE_QUALITY.md`.
- Smooth `ship_hull` boats at 170 kHz, seen 7.6° from below: -10 to -57 dB, against the Lambert boats' +3 to +11 dB
  (`boat_ts.txt`; for `sonar-ba7d`).

## Next steps
1. Run the four test files below at 2379a05 and fix what fails.
2. Wind check: `<fix>/slot.sh python3 <scratch>/shadow_study.py fls_330k_mesh_shipwreck --ping 0 --variants is_wind`
   (and harbour, 750k hull).
3. If the fill holds with wind: give the seven bed scenes `fidelity: image_source`,
   `propagation: {surface_z: 0.0, max_order: 1}`, the sand bed and the wind; drop their `environment_overrides`.
   Measure, test, re-pin plainly, and give GPU job lines for the mesh scenes.
4. Docs: `VISUAL_REVIEW.md` item 6, `SAS_IMAGE_QUALITY.md`, `SIMULATION.md`, `CONFIGURATION.md` (the 36 dB default,
   the avoidance file).

Test command:

    PYTHONPATH=<wt>/python OMP_NUM_THREADS=1 <fix>/slot.sh python3 -m pytest tests/python/test_fls3d.py \
      tests/python/test_fls_deploy.py tests/python/test_live_imaging_profile.py tests/python/test_fls_receiver_noise.py -q

## Tests
- Passed at 36 dB (before 2379a05):

  | file | passed |
  | --- | --- |
  | `test_sas_scene_realism` | 23 |
  | `test_fls_deploy` | 17 |
  | `test_mesh_showcase_scenarios` | 10 |
  | `test_scene_objects` | 18 |
  | `test_scene_targets` | 19 |
  | `test_equivalence_scenes` | 9 |
  | `test_fls3d_profile` | 6 |
  | `test_sim` | 48 |
  | `test_simcal` | 7 |
  | `test_box_calibration_pipeline` | 23 |
  | `test_sas_image_quality` | 5 |
  | `test_mills_cross` | 86 |
  | `test_refraction_sim` | 35 |
  | `test_realistic_scenes` transit tests | all |

- Not run: the five-seed cluttered test and the avoidance set.
- Fails by design until `sonar-ba7d` lands: `test_fls_170k_closing_boat_is_held_on_five_seeds_with_receiver_self_noise`.
  Mark it xfail if merging without the hull.
- Known failure, not ours: `test_overview_docs` future-work labels.
