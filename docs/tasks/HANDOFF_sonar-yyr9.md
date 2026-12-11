# Handoff: D-419 broken steel wreck form (`sonar-yyr9`, paused 2026-12-10)

Branch `pkg/w11-wreck`, WIP commit `deb38633` (based on `09b3a883`). Worktree `.claude/worktrees/w11-wreck`.
Owner request (2026-12-10): a `broken_wreck` hull form so the SAS wreck scenes look like a real MINSAS-class image of an
upright steel wreck (two bright side lines, open collapsed deck with ribs, broken comb-like shadow, partial burial,
debris field, hull brighter than bed). The owner's reference screenshot is not committed.

## What failed first

- GPU job `6b1b48ed7e960a4a63359a51` (the WIP tree before the last edits): 2 failed, 567 passed, 5 skipped.
  1. `test_scene_objects` D-414 wreck motion-estimation test: est sharpness 4485, required > 1.5 x nav 6481.
  2. `test_realistic_scenes[wreck_sas]`: nav 7148, required < 0.6 x true 5327.
  In both the navigation-only image is sharper than the true-motion image.
- Cause narrowed on CPU (source: ours): hull mesh alone focuses correctly (nav 94 / true 177); adding debris changes
  nothing (94 / 177); switching on the mesh diffuse layer (300 points/m^2) inverts it (nav 69 / true 59). The fault is
  in the diffuse layer (`python/gpusonar/sim/scene.py` `_add_mesh`, `add_surface` with normals) under unknown motion,
  or the sharpness metric breaks on that diffuse return. Not found.

## Done in the WIP commit

- `broken_wreck` form and generator (displacement base, ribs, seeded side gaps, burial, debris, optional diffuse),
  parameters in `configs/meshes/hull_forms.yaml` (ours, unconfirmed); wreck scenes switched to it on `sas_minsas120`.
- `test_broken_wreck`: generator determinism and features; comb-shadow check now counts dark-column fraction and runs
  (CPU: dark 0.80, lit 0.15, 14 runs; the old percentile ratio divided by zero).

## Left to do, in order

1. Diffuse-only run (reflection 0) with images (script in the paused agent's scratch, `focus.py`; recreate if gone)
   to tell a motion bug in the diffuse layer from a metric failure. Fix the cause; if it is the metric, ask the owner
   before changing a test bound.
   Fallback for the owner to decide: diffuse layer off in `wreck_sas` only.
2. GPU renders: gallery `wreck_sas`, showcase `sas_minsas_mesh_shipwreck`, scene pages.
3. Before -> after metrics (peak, hull/bed contrast, shadow contrast, sharpness), worst first; before numbers are in
   gallery job `6b1b3bf11d2c2e31c0b34f1e` and dataset folder `hullrough-w11/baseline`.
4. `### D-419` in `docs/DECISIONS.md` (worse first), the Since line in the five docs, `tools/system_summary.py`.
5. Full affected GPU tests with zero failures; merge after the combined suite.
