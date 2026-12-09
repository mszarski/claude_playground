# Hand-off: sonar-v6rn, the MINSAS 120 swap of the `sas_auv` scenes (2026-12-09, not finished)

Branch `pkg/w10-sasambig`, head b791fb1. It merged `pkg/w10-int` at 39d3f06, not yet b1ae611.

## Done (committed)
- The along-track ambiguity weight is the default, with its guard (`max_widening` 1.2). The adaptive blend is opt-in.
  Docs: `docs/tasks/SAS_IMAGE_QUALITY.md` sections 12 and 14.
- The sonar swap in config: `sonar: sas_minsas120` on `stripmap_points`, `point_grid_sas_auv`, `wreck_sas`,
  `minefield_sas`, `sas_auv_multipath`, `sas_auv_mesh_multipath`, `sas_auv_thermocline` and `sas_auv_thermocline_iso`.
  The twins `sas_auv_multipath_free`, `sas_auv_multipath_realenv` and `sas_auv_mesh_multipath_realenv` inherit it
  through `base:`, and their headers now say so.
- What changed in each scene:
  - pulse 2.5 ms;
  - 0.544 m per ping (0.408 m in the motion scenes), with the ping count cut to keep the same track length;
  - Wenz receiver noise;
  - `stripmap_points` recorded at baseband;
  - the mesh mine's sagitta set to λ/8 at 330 kHz;
  - `correlation_pings` 8 → 4.7 in `wreck_sas` and `minefield_sas`;
  - the gallery's SAS pixel 2.5 cm → 1 cm.
- `configs/sonars/sas_auv.yaml` is labelled as a generic array for unit tests only.
- Docs updated: `SAS_IMAGE_QUALITY.md` section 15 (the before → after table), `SCENARIO_ATLAS.md` rows,
  `SCENARIOS.md` rows, `docs/handoff/SIMULATION.md` rows, and `docs/HANDOFF.md` section 2 (the owner's decision).
- Tests re-pinned:
  - `tests/python/test_sas.py`: D 0.04 → 0.042 m, measured with `ambiguity_suppression="none"`; peak-position bound
    3 → 4 mm (3 mm measured: the LFM range-Doppler coupling at 2.72 m/s).
  - `tests/python/test_sas_ambiguity.py`: the generic-array tests now set `sonar: sas_auv` explicitly.
  - Earlier: `tests/python/test_minsas_resolution.py` and `tests/python/test_multigpu.py` (see section 12).

## Half-done
- Test batch `test_sas`, `test_sas_ambiguity`, `test_multipath_scenes`, `test_surface_frame`, `test_scene_views`,
  `test_sas_multipath`, `test_realistic_scenes`, `test_recon_profile`, `test_pipeline`, `test_taps`, `test_multigpu`,
  `test_sas_scene_realism`, `test_equivalence_scenes`, `test_scene_objects`, `test_mesh_quality`,
  `test_hardcoded_defaults`, `test_scene_view_api`, `test_scene_audio`:
  - It was still running at hand-off, with at least 9 failures not yet read (log: `<scratchpad>/w10/sasambig/b2.out`).
  - Expected movers: `test_multipath_scenes` (levels in the MINSAS elevation beam), `test_recon_profile`
    (thermocline pins), `test_equivalence_scenes` and `test_scene_views` (scene contents),
    `test_sas_scene_realism` (scene counts, already failing on the base).
- `docs/SCENARIOS.md` multipath table (section "Surface and bottom multipath") still shows the generic array's
  numbers.
- `point_grid_sas_auv`: not measured. Its 140 m row loses about 25 dB more to absorption at 330 kHz.

## The batch's result (finished after hand-off: 11 failed, 652 passed, 14 skipped)
None of the 11 failures has been read or fixed yet. Fix or re-pin each one, giving before -> after:
- `test_sas.py::test_resolution_does_not_depend_on_range`
- `test_scene_views.py::test_sas_pages_show_the_middle_ping_and_say_so`
- `test_sas_multipath.py`: the 1-row subaperture test and the 2-row insas_gate test (both use the `sas_auv` scenes)
- `test_realistic_scenes.py::test_every_mode_has_a_realistic_scenario` (it probably expects a `sas_auv` scene)
- `test_pipeline.py::test_processing_log_has_timings_choices_and_the_config` and `test_taps.py`, two tests
  (`stripmap_points` is now at baseband)
- `test_hardcoded_defaults.py`: the two TVG-step tests (the same baseband cause is likely)
- `test_sas_scene_realism.py::test_every_minsas_seabed_is_at_least_the_owners_5000_per_square_metre`: `wreck_sas` and
  `minefield_sas` are MINSAS scenes now. Either their seabeds are counted, or the test's scene list needs the owner.

## Next steps
1. Merge `pkg/w10-int` (b1ae611 or later). Read each failure in `b2.out`. Re-pin only what the swap moves, giving
   before → after, and fix any real fault. Rerun the 18 files above plus `test_overview_docs`, `test_config_keys`
   and `test_state_documents`.
2. Measure the full scenes on GPU, then re-render the gallery and scene pages (job lines in the report).
