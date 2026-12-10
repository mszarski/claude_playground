# Handoff: sonar-emsw (arrival cap; selection after the wind's loss), paused 2026-12-09

Paused by the owner (usage quota). Branch `pkg/w10-cap`. Not yet merged with `pkg/w10-int`: the dry run conflicted
in `docs/CONFIGURATION.md`, `docs/SCENARIOS.md` and `docs/own_rays_vs_bellhop.json`. For the table, take the
integration branch's file: this branch's copy is the base commit's again.

## Done and measured
- **The arrival cap is 64, in one place.** `python/gpusonar/sim/bellhop.py` `DEFAULT_MAX_ARRIVALS_CAP = 64` is the
  default of `BellhopProvider` (`paths: bellhop`), `OwnRaysProvider` (`paths: own`, both engines; the cap is applied in
  the shared Python lookup) and `Bellhop3DProvider` (`eigenray3d`). No C++, CUDA or Metal buffer assumes a count.
- **128 was tried, measured, and not kept.** The owner asked for 128; after the timings below he said "lets just set
  64 everywhere". The tables are in `docs/RESULTS.md`, "The arrival cap: 128 tried, 64 kept":
  - At 128 the target level rose (one-way): gravel ship +0.74 dB (+0.81 dB for `_woa`), 12 km ship +0.05 dB.
  - A10G run time per ping, 64 -> 128: gravel x2.1 to x3.5, the 12 km family x1.3 to x1.5. GPU jobs cap-t0, cap-t1
    and cap-t2, logs in the scratchpad `w10/logs`.
- **Records are unchanged.** One CPU ping, SHA-256 of the samples, this branch against base `028af0e`: identical for
  `flank_12km`, `flank_env_gravel_30m`, `flank_env_summer_mud_60m`, `flank_env_deep_silt_1000m`,
  `flank_env_summer_mud_60m_wind`, `flank_env_deep_silt_1000m_wind`, `asiaex_dahl_2004_realenv` and
  `flank_passive_moving_ships_realenv`.
- **`docs/own_rays_vs_bellhop.json` is back to the base commit's rows.**
- **The 14 scenes that state `max_arrivals_cap: 128` are untouched.** These are the twelve `flank_12km_woa_*` scenes
  and `flank_12km_summer_profile` / `_winter_profile`, written by `python/gpusonar/woa_profiles.py`. What 128 costs
  them against 64 is not measured: GPU job owed.

## Half done: ranking the floor and the cap after the wind's loss (off by default)
- **The flaw.** The lookup takes the number of arrivals to keep (floor and cap) from the flat-surface amplitudes. Only
  the order within that number comes after the wind's coherent surface loss (`propagation.wind_speed`).
- **Two effects of the flaw:**
  - A windy scene keeps arrivals the wind has emptied: `flank_env_gravel_30m_wind` keeps 64 at its ship where 29 carry
    the energy.
  - A strong arrival that the wind empties can hide the rest below the floor.
- **Losses applied after the selection today:**
  - the time-spread surface (`sim/timespread.py`): it splits energy into coherent and incoherent parts and conserves
    it, so it is not a loss;
  - its `bubble_loss_db` absorption: a real loss, but no shipped eigenray scene uses it.
- **Code, written in these files:**
  - `sim/bellhop.py`: `BellhopProvider._carried`, `rank_after_loss` (False), `selection_surface_intensity`;
  - `sim/bellhop3d.py`: the same in its copy of the rule;
  - `sim/timespread.py`: `BubbleIntensity`; `TimeSpreadProvider` hands its bubble absorption to the inner provider.
- **Off by default.** With `rank_after_loss` False the records are those of the base commit, bit for bit. Turning it on
  is a provider attribute; there is no scenario key yet.
- **Tests:** `tests/python/test_propagation_defaults.py`.
  - The windy-keeps-strongest, emptied-strong-arrival, bubble and 3-D tests each set `rank_after_loss = True`.
  - Those tests failed on the old code (7 failures) and passed once written.
  - `test_the_selection_after_loss_is_off_by_default` holds the default.
- **Measured so far (provider only, at the ships, before -> after):**
  - Arrivals kept: `flank_12km_wind` 64 -> 30, `flank_env_gravel_30m_wind` 64 -> 29, `flank_env_winter_sand_200m_wind`
    46 -> 22, `flank_12km_ocean_front_wind` 24 -> 10, `flank_env_deep_silt_1000m_wind` 8 -> 4. Levels move -0.003 to
    -0.012 dB.
  - The records of `flank_env_summer_mud_60m_wind` and `flank_env_deep_silt_1000m_wind` did not change: over a ping
    the lookup keeps the largest count any call needed (`arrivals_used` only grows), so the targets keep the
    reverberation's count.
- **Why `flank_env_gravel_30m_wind` is slow** (259 s against 11 s for the plain scene, A10G, cap 64): the time is in
  the echo series (`series_cpp.accumulate` inside `synthesize_into`). The time-spread taps multiply each surface-bounce
  arrival into several rays, and the pairs grow as the square. Whether the new ranking cuts this depends on the
  over-a-ping count, which was not finished: a one-ping CPU run of the wind twin exceeds 40 minutes.

## Next steps
1. Merge `pkg/w10-int` (resolve as above). Rerun `test_propagation_defaults`, `test_bellhop_reader_speed` (with
   `GPUSONAR_BELLHOP`), `test_config_keys`, `test_overview_docs`, `test_state_documents`, `test_yaml_numbers`.
2. GPU job, before (base tree) and after with `rank_after_loss` True, on the wind scenes: `GPUSONAR_JOB=simtiming`,
   `GPUSONAR_SIMTIMING_TREES=base:<checkout of 028af0e>`, one ping, `--digest`, on `flank_env_gravel_30m_wind`,
   `flank_12km_wind`, `flank_env_winter_sand_200m_wind`, `flank_12km_ocean_front_wind`,
   `flank_env_summer_mud_60m_wind`, `flank_env_deep_silt_1000m_wind`, `asiaex_dahl_2004_realenv`,
   `flank_passive_moving_ships_realenv`. `flank_patrol_wind` states `max_arrivals: 32`, so it does not move.
   Turning it on needs a switch: add a scenario key or flip the class default in a scratch tree.
3. Bring the before -> after (target level, arrivals over a ping, record energy, time), worst first. The owner has
   approved the change: make `rank_after_loss` True by default, re-pin what moves, update `docs/CONFIGURATION.md` and
   `docs/handoff/SIMULATION.md`.
4. Consider also basing `arrivals_used` per call (not only growing): that is what would let the targets of the wind
   scenes drop the emptied arrivals. It is a separate default move; ask first.
5. Measure what 128 costs the 14 scenes that state it, for the owner's decision on them.

## Measured 2026-12-10 (measurement only; no default, test or library code changed)
Method: one ping of each scene on a GPU job (L40S, cuda backend, own_rays, cap 64), `rank_after_loss` False -> True set on
every `BellhopProvider` by a monkeypatch in a throwaway script (`tools/emsw_measure.py`, branch `diag/emsw`, deleted
after). Per scene: the record's samples, total energy, provider `arrivals_used` / `truncation` / `dropped_energy`, wall time.
Target echo level is not separated from the reverberation in a record, so record energy and the peak stand in for it.

| Scene (worst first by wall) | arrivals_used off -> on | record bit for bit | energy dB off -> on | peak off -> on | wall s off -> on |
| --- | --- | --- | --- | --- | --- |
| `flank_env_gravel_30m_wind` | 64 -> 64 (cap binds, dropped 0.215 -> 0.215) | identical | 23.676 -> 23.676 | 0.1025 -> 0.1025 | 75.5 -> 75.1 |
| `flank_12km_wind` | 64 -> 64 (cap binds, dropped 0.018 -> 0.018) | identical | -8.606 -> -8.606 | 1.385e-3 -> 1.385e-3 | 72.4 -> 72.1 |
| `flank_env_winter_sand_200m_wind` | 51 -> 51 | identical | -5.090 -> -5.090 | 2.384e-3 -> 2.384e-3 | 39.4 -> 38.7 |
| `flank_12km_ocean_front_wind` | 38 -> 38 | identical | -7.243 -> -7.243 | 1.375e-3 -> 1.375e-3 | 22.5 -> 22.5 |
| `flank_env_deep_silt_1000m_wind` | 12 -> 12 | identical | -8.864 -> -8.864 | 1.400e-3 -> 1.400e-3 | 4.48 -> 4.46 |
| `flank_env_summer_mud_60m_wind` | 10 -> 10 | identical | -8.974 -> -8.974 | 1.428e-3 -> 1.428e-3 | 1.54 -> 1.64 |

- **Result: over a ping the switch moves nothing.** Records are bit for bit the same with it on, on all six scenes, and run
  time does not drop. This is the handoff's step-4 mechanism: `arrivals_used` only grows over a ping, so the largest count any
  call needs (the reverberation's) is what the targets keep; the per-ship drops (64 -> 29 etc., provider only) do not reach the
  record. Only making `arrivals_used` per call would change records or time, and that is a separate default move (ask first).
- **Engines with the switch on** (host, C++ vs NumPy, one ping): `flank_env_deep_silt_1000m_wind` max |diff| / peak 9.3e-8,
  `flank_12km_ocean_front_wind` 2.5e-7: float32 rounding, not bit for bit, as without the switch. 243 s C++ vs 341 s NumPy on
  the second.
- **Found on the way:** the key table (`config_keys.py` `_propagation_keys`) reads the providers' `__init__` signatures, so
  patching `BellhopProvider.__init__` before the first scenario load makes `propagation.n_beams` an unknown key. Not a defect of
  the shipped scenes.
- GPU jobs (HF, namespace mszarski): `6b1a6f6f27757469b9725c1c` (gravel, 12km; two later scenes of it failed on the patch above),
  `6b1a780527757469b972692d` (the other four and the ocean-front engine check); the deep-silt engine check is in the first.
  Failed attempts: `6b1a7334521aa6716e070497`, `6b1a763227757469b97266df`.
- Not measured: `asiaex_dahl_2004_realenv`, `flank_passive_moving_ships_realenv`, the 14 scenes that state 128, the time-spread
  twins (gravel's 259 s on an A10G was 75 s here on an L40S).
