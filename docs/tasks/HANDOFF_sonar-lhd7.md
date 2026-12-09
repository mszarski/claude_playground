# Handoff: receiver noise, self-noise and shadow fill on the FLS scenes (`sonar-lhd7`), paused 2026-12-09

Branch `pkg/w10-flsnoise`. It has merged `pkg/w10-refs2` and `pkg/w10-int` at 39d3f06; `pkg/w10-tsrefs` is NOT merged
(it carries C++ and there was no build of it). The module used here was a copy of the w10-int build of 05:31
(`libs` unchanged since); this branch changes no C++.

## Done and measured
- Receiver noise on the FLS scenes (wave 1): Wenz on the calibrated sonars, link-budget white `noise_rms` on
  `fls_300k`/`fls_750k`, pool levels on the probes. `point_grid_p4_2v` stays silent (targets lost at its bare gain).
- The thermal term is Mellen (1952) Eq. (3) (`docs/references/thermal_noise_mellen_1952.md`; test).
- Option `receiver.self_noise` (`sim/noise.py` `self_noise_level_db`, `sim/simulator.py` `_self_noise`): the factor
  form {noise_figure_db, efficiency} or {level_db}, plus `reference_source_level_db` for uncalibrated chains. It is
  NumPy, so both engines get it. It has its own generator (seed, 0x534E), so switching it on re-draws nothing else.
- Default (owner, 2026-12-09): every FLS and SAS sonar file has `receive.self_noise: {level_db: 36.0}`. This is ours:
  Butler 2018's 20 nV/sqrt(Hz) over -190 dB. Change in total noise against F/eta: -3.0 dB (120 kHz) to -12.9 dB
  (2.72 MHz).
- FLS scenes with `receiver.self_noise: true`: every sea scene except `fls_170k_traffic` and its `_realenv` twin.
  That pair awaits the small-craft hull (`sonar-ba7d`, branch `pkg/w10-hull`); do not touch its boats.
- `fls_120k_cluttered_seabed`: the anchored-speed bound is now a criterion over 5 seeds (owner-approved relaxation,
  `test_fls_cluttered_seabed_anchored_boat_reads_still_over_seeds`).
- Re-pinned (all from the 36 dB default):
  - seafloor noise test: (-40, -30) / (-44, -34), measured -34.2 / -38.1.
  - SAS level test: `== 36.0`.
  - harbour object-over-median bounds: > 40 / > 40 / > 25 (from the F/eta step; still hold).
- Calibration tests (`test_simcal`, `test_box_calibration_pipeline`) drop `self_noise` from their template.
- Measurements (scratch, not committed): `/tmp/claude-0/-home-user-claude-playground/32e65dcd-82ae-5f75-a363-7372d2e7f847/scratchpad/w10/flsnoise/`
  (`results_ab.jsonl`, `shadow_study.txt`, `quick36.txt`, `boat_ts.txt`).

## Half done (uncommitted at the last step; committed WIP with this file)
- `fls_330k_3d_avoidance` to the multiscale detector (owner's choice). `configs/deploy/fls_330k_3d.yaml` has
  `cell_statistic: multiscale` and `cfar: {guard_m: 3.2, train_m: 12.0, range_estimate: centroid}`. The scene sets
  `self_noise: true`; `NO_SELF_NOISE` in `tests/python/test_fls_receiver_noise.py` no longer lists it.
  - Measured with self-noise, both engines equal: one detection each.
    - 1-row: 44.98 m
    - steer -15: 44.73 m
    - steer 0: 45.00 m
    - steer +15: 45.20 m
  - These are within the test's existing bounds; no re-pin is needed.
  - NOT YET RUN as tests: `test_fls3d.py`, `test_fls_deploy.py`, `test_live_imaging_profile.py`,
    `test_fls_receiver_noise.py`. Their run was stopped with no output.
- Opt-in sidelobe envelope on the mean path: not started (follow-up; the owner chose multiscale instead).

## Shadow fill (owner: build it from physics; nothing switched yet)
Shadow mean re adjacent bed, ping 0, ours:
- What fills now: beamformer and range sidelobes, about -30 dB on the short-range scenes; noise on the mesh wrecks.
- `fidelity: image_source`, flat lossless surface, illustrative sand:

  | scene | before -> after (dB) | run-time factor |
  | --- | --- | --- |
  | `seafloor_objects_fls` | -30.0 -> -24.2 | 3.5x |
  | `fls_glints_on_sediment` | -30.8 -> -28.2 | 4x |
  | `harbour_fls_750k` | -12.1 -> -7.4 | 8x |
  | `fls_750k_mesh_harbour_hull` | -15.4 -> -5.4 | 9x |
  | `fls_330k_mesh_shipwreck` | -25.3 -> -6.8 | 10x |
  | `fls_120k_mesh_shipwreck` | -23.8 -> -12.6 | 26x |

- Separated by path:
  - `fls_330k_mesh_shipwreck`: surface alone -3.7, bottom alone -20.9. The fill is surface multipath: the bed behind
    the wreck is lit from above, and mixed-path echoes land in the shadow's cells. Geometry: 30 m water, sonar 16 m,
    3 m wreck, about 95 m.
  - `seafloor_objects_fls`: bottom alone -24.2, surface alone -30.0 (the surface paths fall outside the window).
- First wind run was not a valid check: the variant typed `wind_speed_m_s` into an expanded environment, so no wind
  reached the paths.
- Fixed run (`wind_speed` 5 m/s, giving `time_spread.surface`): started, then stopped at the pause. NO RESULT. This is
  the key open check: is -6.8 dB the lossless-mirror artefact?
- Volume: no sourced Sv at 100 kHz-3 MHz in the repo; a stated -80 dB changes nothing. Stays opt-in.
- Edge diffraction (Svensson) is target backscatter, not forward diffraction onto the bed. Missing from the tree:
  forward diffraction/penumbra, and the diffuse layer on moving meshes.
- Anchor: no measured FLS/SAS shadow contrast in the references. Open anchor: the owner is to supply a real FLS/SAS
  image. Not yet written into `docs/tasks/VISUAL_REVIEW.md` or `docs/tasks/SAS_IMAGE_QUALITY.md`.

## Open owner decisions
1. Shadow fill: switch the free-field bed scenes to `image_source` (with site wind), once the wind check is in.
2. Small-craft hull: `sonar-ba7d`. The smooth `ship_hull` mesh boats measured -10 to -57 dB at 170 kHz from 7.6° below,
   against the Lambert boats' +3 to +11 dB (`boat_ts.txt`).

## Next steps
1. Run the four test files for the avoidance change (command below) and fix any failure.
2. Re-run the wind check:
   `PYTHONPATH=<wt>/python OMP_NUM_THREADS=1 <fix>/slot.sh python3 <scratch>/shadow_study.py fls_330k_mesh_shipwreck --ping 0 --variants is_wind`
   (and harbour, 750k hull).
3. If the fill holds with wind: put `fidelity: image_source` + `propagation: {surface_z: 0.0, max_order: 1}` + a sand
   bed + a wind on the seven bed scenes. Drop their `environment_overrides`. Measure, run their tests, re-pin plainly.
   Give the GPU job lines for the mesh scenes.
4. Docs: `VISUAL_REVIEW.md` item 6, `SAS_IMAGE_QUALITY.md` (open anchor, 36 dB default), `SIMULATION.md` (the 36 dB,
   the avoidance file), `CONFIGURATION.md` (`level_db` default).

Test command:

    PYTHONPATH=<wt>/python OMP_NUM_THREADS=1 <fix>/slot.sh python3 -m pytest tests/python/test_fls3d.py \
      tests/python/test_fls_deploy.py tests/python/test_live_imaging_profile.py tests/python/test_fls_receiver_noise.py -q

## Tests at the head
Last run at 36 dB, all passing:

| file | result |
| --- | --- |
| `test_sas_scene_realism` | 23 passed after the re-pin |
| `test_fls_deploy` | 17 passed |
| `test_mesh_showcase_scenarios` | 10 passed |
| `test_scene_objects` | 18 passed |
| `test_scene_targets` | 19 passed |
| `test_wakes_and_fronts` | 3 passed |
| `test_equivalence_scenes` | 9 passed |
| `test_fls3d_profile` | 6 passed |
| `test_backproject` | 12 passed |
| `test_sim` | 48 passed |
| `test_simcal` | 7 passed |
| `test_box_calibration_pipeline` | 23 passed |
| `test_sas_image_quality` | 5 passed |
| `test_mills_cross` | 86 passed |
| `test_refraction_sim` | 35 passed |
| `test_realistic_scenes`, transit/high-frequency tests | passed |

Not run at the head:
- the new five-seed cluttered test;
- `test_fls_170k_closing_boat_is_held_on_five_seeds_with_receiver_self_noise`. It FAILS by design until `sonar-ba7d`
  lands, so mark it xfail or remove it when merging if the hull is not in.
- the avoidance set.

Known failure not ours: `test_overview_docs` future-work labels.
