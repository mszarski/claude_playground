# Handoff: hull forms (sonar-ba7d), paused 2026-12-09

Paused by the coordinator (the owner's usage quota). Branch `pkg/w10-hull`, one WIP commit on 7ae509e.
**No test of this package has run to completion**: the shared CPU slots were full for the whole session; the pytest run
of `tests/python/test_hull_forms.py` was queued and then stopped. Geometry was checked by hand only (below).

## What is built (committed, WIP, opt-in; no shipped scene changes)
- `python/gpusonar/sim/hull_forms.py`: `small_craft_hull` (hard chine, deadrise, flare, raked stem, sheer, transom; skeg,
  shaft, propeller disc/bladed, rudder, cabin; `waterline_cut` keeps the wetted part and closes it with a lid of
  reflection 0) and `displacement_hull` (round bilge, bow flare, raked stem, sheer, transom; deckhouse, hold, mast laid
  out as `ship_hull`). Built from station tables (PCHIP), refined by `max_sagitta_m`; skeg and rudder are extruded
  NACA 00xx foils (not plates). `TriangleMesh.small_craft_hull` / `displacement_hull`, `mesh_from_config` shapes.
  `ship_hull` is untouched (its code is not in the diff).
- `configs/meshes/hull_forms.yaml`: forms `small_craft`, `displacement`, `wigley` (all numbers `ours, unconfirmed`).
- Source: the Wigley parent form, Buttle et al. 2022, arXiv:2205.01870, eq. (2.14), `confirmed` (read); Wigley 1934
  `via secondary`; NACA 00xx thickness form `unconfirmed` (not read). Row added to `docs/REFERENCES.md`.
- `sim/scene.py`: `type: boat` + `hull_mesh: {...}` puts a moving small-craft mesh in place of the Lambert hull/keel/
  propeller and keeps the wake (`boat_mesh_item`, `_add_boat_mesh`, `_add_boat_wake`, `_add_mesh_item`: moved code).
  Diffuse layer on a moving mesh now allowed when it only translates (points carry its velocity); turning still refused.
  `mesh_surface_points` puts no points on reflection-0 facets.
- Keys registered (`config_keys.py`: `form`, `keel`, `rudder`, `shaft`, `propeller`, `cabin`, `waterline_cut`,
  `draft_m`, `n_girth`, `hull_form`, boat `hull_mesh`) and documented in `docs/CONFIGURATION.md`.
- `tools/hull_form_ts.py` (cases boat / beam / wreck); `tools/mesh_scenarios_showcase.py --hull-form displacement`.
- Tests written, NOT RUN: `tests/python/test_hull_forms.py` (new), `test_mesh_quality.py` (boat hulls included;
  `small_craft_hull` CLOSED, `displacement_hull` OPEN), `test_tools_help.py` (tool listed).

## Measured (ours, one core; logs in the scratchpad: w10/logs/hull_beam.txt, hull_wreck_partial.txt)
- Hand check: all small-craft variants and the bare displacement hull closed, every directed edge paired, positive
  volume; Wigley form volume 0.0030 = beta (2/3)(2 delta/3).
- FLS boat case, 12 m boat at beam aspect, 7.6 deg below, 170 kHz: `ship_hull` -15.4 dB, new form +4.4 dB,
  with appendages +4.6 dB (scene intent +5; no small-craft TS above 100 kHz has a source).
- Exact horizontal beam, far field, PO+SBR (dB re 1 m; Urick ships +24.2): wreck hulls at 25 kHz old 36.8-45.9 ->
  new 36.0-44.4: **the displacement form does not cure the beam-aspect excess** (vertical parallel middle body);
  at band old 59.2-75.0 -> new 51.7-77.6 (worse at 400/600/750 kHz). Boats (foil appendages): bare -14 to -3 dB at
  170 kHz; with skeg/keel 16.8 / 32.4 / 30.9 dB at 170 kHz, 3.9 / 23.1 / 21.3 dB at 25 kHz (closing/crossing/anchor).
- Wreck scenes in-scene (9 positions): only the harbour hull done: 3.44 -> 4.92 dB, SBR share 86 -> 83 %.

## Half-done
- Traffic scene (part C): patch in `docs/tasks/hull_pending/traffic_scene.diff` (hull_mesh on the three boats, header,
  five-seed self-noise test). Not applied: its before -> after per seed was never run.
- Part B tables and the new section 14 of `docs/tasks/SAS_IMAGE_QUALITY.md`: not written (needs the runs below).
- Wreck proposal (part D): beam numbers above; in-scene rows for five scenes and the aspect sweeps not run.

## Open questions for the owner
1. Wall-sided midships is real for ships; the Urick excess stays unless the side flares. Accept, or a midship flare?
2. Boat reflection 0.85 and the foil thicknesses (skeg t/c 0.04, rudder 0.12) are ours: acceptable?

## Next steps (in a built checkout of this branch; CPU slots: `scratchpad/fix/slot.sh`)
1. `python3 -m pytest tests/python/test_hull_forms.py tests/python/test_mesh_quality.py tests/python/test_config_keys.py -q -p no:cacheprovider`
2. `python3 tools/hull_form_ts.py boat --json boat.json` (about 20 min); `... beam --json beam.json` (2 min, boats
   need re-running after the foil change); `... wreck --json wreck.json` (about 1-2 h; or on the GPU box).
3. `git apply docs/tasks/hull_pending/traffic_scene.diff`; per seed 63-67, Lambert vs mesh, self-noise on/off:
   quick form as in `tests/python/test_realistic_scenes.py`; then run that file and `test_fls_receiver_noise.py`.
4. GPU job (formed wreck images with the new form): `python3 tools/mesh_scenarios_showcase.py --backend cuda --only
   sas_minsas_mesh_shipwreck,sas_uhf_mesh_shipwreck,fls_120k_mesh_shipwreck,fls_330k_mesh_shipwreck,fls_400k_mesh_shipwreck,fls_750k_mesh_harbour_hull
   --hull-form displacement --out-dir /work/hullform --json /work/hullform.json` and once without `--hull-form`.
5. Write section 14 (tables, worst first) and the DECISIONS text; delete `docs/tasks/hull_pending/` when applied.
