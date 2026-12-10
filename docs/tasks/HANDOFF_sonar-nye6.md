# Handoff: the arrival share of refracting scenes against Bellhop (sonar-nye6, continued as sonar-qp1m)

Update (sonar-qp1m, 2026-12-09, the owner: "do that"): carried out. `tools/own_rays_vs_bellhop.py` `BELLHOP_STEP_BY_SCENE`
gives Bellhop a fixed 2 m STEP on eleven refracting scenes (numbers there; `tools/bellhop_step_ladder.py` measures them);
eight of the nine open or inherited entries of `tests/python/test_own_rays_vs_bellhop.py` left the expected-failure
list; `flank_12km_woa_med_west_gulf_of_lion_summer` stays with its cause (Bellhop's arrivals end at 3 bottom bounces,
none reach the target node) and an exact-closed-form verdict. Owed: the 5, 1, 0.5 m rungs of the ladder, the whole
table at 2 m (no row worse) and the regenerated rows (GPU-box CPU jobs). The text below is the first part, as written.

Stopped on 2026-12-09 by the owner's schedule. No code from this investigation was merged at first: the harness change
below was measured but not run through the whole gate and the committed table, so it was taken out again.

## The question

`flank_12km_summer_profile` (arrival clusters 0.215), `flank_12km_ocean_front_wind` (0.743), `flank_12km_ocean_front`
(0.742, xfailed) and `flank_env_deep_silt_1000m` (0.751, xfailed) meet the target and grid gates against Bellhop but not
the 95 % arrival share (`tools/own_rays_vs_bellhop.py` `compare_arrivals`: same bounce counts, within a tenth of a period,
20 us at 5 kHz, and 1 dB).

## Found (this machine, 2026-12-09; ours; Bellhop as a separate program)

The low share is Bellhop's automatic STEP: its arrival DELAYS are tens of microseconds off while its levels agree. Own
minus Bellhop delay, summer profile: median 34.7 us, p95 57.1 us; levels p50 0.05 dB. Against the exact closed form of
the water (sim/refraction.py `solve` via tests/python/test_own_rays_vs_bellhop.py `_closed_form_cluster_share`, 40
random wet nodes, seed 7):

| Scene (Bellhop beams) | ours vs exact | Bellhop automatic step | Bellhop fixed STEP | own vs Bellhop clusters, automatic -> fixed |
| --- | --- | --- | --- | --- |
| flank_12km_summer_profile (26402) | 98.6 % | 27.1 % | 98.8 % at 2 m, 98.6 % at 0.5 m | 0.215 -> 0.989 (delay p50 34.7 -> 1.0 us) |
| flank_env_deep_silt_1000m (automatic count) | 100.0 % | 75.4 % | 100.0 % at 5 m | 0.751 -> 0.998 |
| flank_12km_ocean_front_wind (8040), by bearing section | 99.3 % (local water) | 99.1 % (local) | 99.3 % | 0 / 90 deg 0.744 / 0.745 -> 0.997 / 0.997; 180 / 270 deg 0.983 / 0.992 -> 0.994 / 0.996 |

So: not the matching rule, not missing or duplicated arrivals in our tracer (ours matches the exact arrivals as well as
Bellhop at a fixed step does). With STEP 2 m given to Bellhop (`propagation.environment.bellhop_step`, opt-in, on this
branch), `test_gate_against_converged_bellhop` passed on: flank_12km_summer_profile (target +0.09 dB, grid p90 0.11 dB,
share 0.989, 26402 beams), flank_12km_ocean_front_wind (-0.02 dB, 0.02 dB, 0.996, 32160), flank_12km_ocean_front (+0.006
dB, 0.05 dB, 0.994, 8040: its strict xfail then XPASSes). flank_env_deep_silt_1000m's gate was not run with a step.

## Open

- Whether every rung of the beam ladder moves at a fixed step (the reference beam counts were chosen with the
  automatic step); a step ladder (automatic, 5, 2, 1 m) per scene to show the delay converged.
- Which other eigenray scenes' rows change with a fixed Bellhop step (none should get worse; not run).

## Next steps

1. Put back in `tools/own_rays_vs_bellhop.py` `BELLHOP_STEP_BY_SCENE`: flank_12km_summer_profile 2.0,
   flank_12km_ocean_front 2.0, flank_12km_ocean_front_wind 2.0, flank_env_deep_silt_1000m 5.0 (`build` already applies
   the table to every Bellhop provider of a scene, so the gate test uses it).
2. Remove the GATE_XFAIL entries of flank_12km_ocean_front and flank_env_deep_silt_1000m once their gate passes; add
   flank_12km_summer_profile to `test_where_bellhop_is_wrong_ours_meets_the_gate_against_the_exact_closed_form`.
3. Regenerate those rows of docs/own_rays_vs_bellhop.json on the GPU box:
   `GPUSONAR_BELLHOP=/opt/at/Bellhop/bellhop.exe python3 tools/own_rays_vs_bellhop.py --scenarios
   flank_12km_summer_profile,flank_12km_ocean_front,flank_12km_ocean_front_wind,flank_env_deep_silt_1000m --engine cpp
   --out rows_step.json`
4. Write the DECISIONS entry: the gate's definition is unchanged; the reference is Bellhop at a converged step.
