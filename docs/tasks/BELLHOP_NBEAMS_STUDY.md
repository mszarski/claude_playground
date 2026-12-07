# Task: Before -> after convergence study for the 10 unconverged shipped Bellhop scenes (`sonar-k1gh`)

Written 2026-12-05 (`sonar-k1gh`, follow-up to `sonar-1b94`) before any scenario `.yaml` moved; **applied in `D-361`**:
all 35 shipped `eigenray` scenarios now set `propagation.paths: own`, and all 10 previously unconverged scenarios below
carry their converged `n_beams` (`8040`, `1172`, `11200`, `600`, `42560`, `5320`, `20804`, `18402`, `21682`, `5320`) for
`paths: bellhop` (`tests/python/test_bellhop_nbeams_study.py::test_shipped_eigenray_scenarios_use_own_paths_and_converged_nbeams`).

- **Tool & data (`ours`):** `tools/bellhop_nbeams_study.py` (tested by `tests/python/test_bellhop_nbeams_study.py`),
  full measurements in `docs/benchmarks/bellhop_nbeams_before_after.json` (run on NVIDIA L4 GPU with `--backend cuda --engine cpp`,
  HF jobs `mszarski/6b14b93edccc34da94562589` and `mszarski/6b14c7e75f905d98005e1e53`).
- **Convergence rule (as in `sonar-1b94`, `docs/own_rays_vs_bellhop.json`, `ours`):** a beam count is converged when a
  `4x` (or `>= 2.5x` at the top of the ladder) increase AND comparison to the finest ladder rung move one-way target
  incoherent level by `<= 0.20 dB`, grid median incoherent level by `<= 0.10 dB`, and grid 90th-percentile absolute
  incoherent difference by `<= 0.50 dB`.

## 0. What gets worse or moves first (worst first)

1. **`popoto_12km_ocean_front` misses a confirmed ship track at its shipped `n_beams: 201`.** Across the 45 deg
   shelf-break warm front (`angles: [-30, 30] deg`), `201` beams space launches by `0.30 deg` and under-predict
   one-way incoherent target level on `ship_across_front` by **`3.61 dB`** (`7.23 dB` two-way; coherent `+14.60 dB`,
   grid median `+1.68 dB`, grid p90 `2.29 dB`). Through `LiveChain` (`configs/deploy/popoto_vehicle.yaml`, 4 pings):
   - **Shipped (`201` beams):** `ship_across_front` is detected on only **`2/4` pings** (`14.17 dB` median SNR) and
     **fails to confirm a track** (`1` confirmed track total: `ship_cold_sector` only; `6` detections across 4 pings).
   - **Converged Bellhop (`8,040` beams, `40x`):** `ship_across_front` is detected on **`4/4` pings** (`15.86 dB`
     median SNR) and **both ships confirm tracks (`1 -> 2` tracks; `6 -> 9` detections)**, at the cost of `45.66 s` vs
     `20.64 s` for 4 pings on L4 CUDA (`8.34 s` vs `3.35 s` for 4 front sectors).
   - **`paths: own` (`cpp`):** `ship_across_front` is detected on **`4/4` pings** (`15.82 dB` median SNR, `-0.04 dB`
     from converged Bellhop; one-way target `+0.08 dB`, grid p90 `0.10 dB`) and **both ships confirm tracks (`2` tracks;
     `10` detections)** in **`28.67 s`** (`1.59x` faster than converged Bellhop).
2. **`ssp_front_testauv_trial_1row` target SNR jumps `+2.78 dB` (`57.84 -> 60.63 dB`, `own` `60.56 dB`).** Bellhop's
   automatic `586` beams under-predict one-way target incoherent level by **`1.61 dB`** (grid p90 `1.11 dB`); doubling
   to `1,172` beams (`2x`) converges it (`1,172 -> 18,752` moves target by `+0.075 dB`) with no runtime penalty
   (`1.46 -> 1.39 s`; `own` `1.23 s`, target `+0.006 dB` vs converged).
3. **Spurious multipath detections and extra tracks drop on three relief / thermocline trial scenes** when beams
   converge (and under `paths: own`), while primary target detections (`4/4` pings) stay intact:
   - `fjord_testauv_trial_1row`: total tracks on ping 4 move **`4 -> 2`** (`own`: `2`), primary target `4/4`, median
     SNR `33.98 -> 33.46 dB` (`own`: `33.61 dB`). Extending the ladder past `5,600` (`[560, 1120, 2240, 5600, 11200,
     22400, 44800, 89600]`) resolves `sonar-1b94`'s open question: **`fjord_testauv_trial_1row` converges at `11,200`
     beams (`20x`)** (`11,200 -> 44,800` moves target by `+0.116 dB`, `11,200 -> 89,600` by `+0.088 dB`, grid p90
     `<= 0.086 dB`). At `2,240 -> 5,600` (`-0.315 dB`) a bed-vertex shadow edge still straddled a `0.071 deg` beam.
   - `fjord_static_trial_2row`: total detections move **`9 -> 6`** (`own`: `5`) and confirmed tracks **`2 -> 1`**
     (`own`: `1`), SNR `51.23 -> 50.98 -> 50.84 dB`. Across `[2660, 5320, 10640, 21280, 26600, 42560]`, `10,640 -> 42,560`
     (`4x`) has target diff `-0.198 dB` (`<= 0.20 dB`) and grid p90 `0.451 dB` (`<= 0.50 dB`) while grid median is
     `+0.1014 dB` (`0.0014 dB` over `0.10 dB`; `21,280 -> 42,560` is `-0.010 dB` target, `+0.056 dB` median, `0.26 dB` p90).
   - `ssp_thermocline_static_trial_3row`: total detections move **`7 -> 4`** (`own`: `4`), confirmed tracks **`2 -> 1`**
     (`own`: `1`), SNR `41.66 -> 41.72 dB` (`own`: `45.92 dB`; coherent target interference differs by `+0.55 dB` one-way
     at the 3-row array), and median multipath depth error improves **`+23.97 -> -4.45 m`** (`own`: `+9.75 m`).
4. **Other movements:** `fjord_static_trial_3row` (`300 -> 600` beams, grid p90 `1.69 dB`) adds one late multipath track
   on ping 4 (`4 -> 5`, `own`: `5`, primary `4/4`, SNR `29.06 -> 28.98 -> 29.01 dB`). `flank_ridge_nx2d` (`10,841 ->
   21,682`, `1` ping) moves target SNR `42.74 -> 39.76 dB` (`own`: `41.10 dB`; over the piecewise-linear sill crest
   both codes are within `0.40 dB` of converged `PyRAM` water-column energy). `popoto_env_winter_sand_200m` (`9,201 ->
   18,402`), `ssp_front_static_trial_2row` (`2,660 -> 5,320`), and `popoto_env_summer_mud_60m` (`5,201 -> 20,804`,
   `0/6` detections on all three under `-88.9 dB` one-way summer-mud loss) keep identical detection and track counts,
   moving SNR by `-0.38 dB`, `+0.64 dB`, and `n/a`.
5. **Runtime cost of raising Bellhop `n_beams` vs `paths: own`.** Raising Bellhop to converged `n_beams` increases total
   4–6 ping L4 CUDA simulation time across the 10 scenes from `124.8 s -> 159.5 s` (`+27.7 %`, worst
   `popoto_12km_ocean_front` `20.6 -> 45.7 s` and `fjord_static_trial_2row` `24.3 -> 29.3 s`), and arrival-grid time
   from `10.1 s -> 20.4 s` (`2.0x`). Switching the same 10 scenes to `paths: own` (`cpp`) cuts arrival-grid time to
   **`5.6 s`** (`3.6x` faster than converged Bellhop; `4x` to `20x` faster on single-sector scenes) and total 10-scene
   L4 CUDA simulation time to **`123.6 s`** (slightly faster than unconverged shipped Bellhop).

## 1. Arrival-grid convergence & one-way TL table (sorted worst-first)

Source: `docs/benchmarks/bellhop_nbeams_before_after.json` (`ours`, L4 GPU host CPU for ray grids, `--engine cpp`).
`ΔTarget inc` and `ΔTarget coh` are `converged - shipped` (or `own - converged`) one-way level in dB (`+` means shipped
Bellhop was weaker / higher TL).

| # | Scenario | Shipped -> Converged beams | Conv - Ship ΔTarget inc / coh (dB) | Conv - Ship Grid med / p90 (dB) | Own - Conv ΔTarget inc (dB) | Own - Conv Grid p90 (dB) | Grid time Ship / Conv / Own (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `popoto_12km_ocean_front` | `201 -> 8,040` (`40x`) | **`+3.61`** / `+14.60` | `+1.68` / **`2.29`** | `+0.08` | `0.10` | `3.35` / `8.34` / `3.62` |
| 2 | `ssp_front_testauv_trial_1row` | `586 -> 1,172` (`2x`) | **`+1.61`** / `-0.94` | `+0.84` / **`1.11`** | `+0.01` | `0.12` | `0.16` / `0.13` / `0.05` |
| 3 | `fjord_testauv_trial_1row` | `560 -> 11,200` (`20x`) | **`+0.80`** / `+2.67` | `+0.81` / **`1.44`** | `+0.06` | `0.22` | `0.37` / `0.61` / `0.08` |
| 4 | `fjord_static_trial_3row` | `300 -> 600` (`2x`) | `+0.27` / `-0.10` | `+0.82` / **`1.69`** | `+0.03` | `0.23` | `0.16` / `0.12` / `0.06` |
| 5 | `fjord_static_trial_2row` | `2,660 -> 21,280..42,560` (`8x..16x`)* | `-0.06` / `-0.14` | `+0.57` / **`1.67`** | `+0.09` | `1.05`† | `0.71` / `3.40` / `0.17` |
| 6 | `ssp_thermocline_static_trial_3row` | `2,660 -> 5,320` (`2x`) | **`+0.62`** / `+10.19` | `+0.12` / `0.47` | `-0.00` | `0.27` | `0.59` / `0.71` / `0.14` |
| 7 | `popoto_env_summer_mud_60m` | `5,201 -> 20,804` (`4x`) | `+0.09` / `-0.57` | `+0.14` / **`1.38`** | `+0.03` | `0.31` | `0.52` / `0.91` / `0.19` |
| 8 | `popoto_env_winter_sand_200m` | `9,201 -> 18,402` (`2x`) | **`+0.33`** / `+0.08` | `+0.00` / `0.04` | `-0.03` | `0.02` | `2.15` / `2.57` / `0.73` |
| 9 | `flank_ridge_nx2d` | `10,841 -> 21,682` (`2x`)‡ | `+0.15` / `+0.17` | `+0.01` / `0.41` | `-0.54`† | `0.81`† | `1.51` / `1.94` / `0.43` |
| 10 | `ssp_front_static_trial_2row` | `2,660 -> 5,320` (`2x`) | `+0.09` / `-0.21` | **`+0.13`** / `0.28` | `-0.02` | `0.11` | `0.58` / `0.70` / `0.14` |

\* On `fjord_static_trial_2row`, `10,640 -> 42,560` (`4x`) has `ΔTarget = -0.198 dB` (`<= 0.20`) and `grid p90 = 0.451 dB`
(`<= 0.50`), missing `grid_median <= 0.10 dB` by `0.0014 dB` (`+0.1014 dB`); `21,280 -> 42,560` (`2x`) moves target by
`-0.010 dB`, median by `+0.056 dB`, and p90 by `0.26 dB`.
† Piecewise-linear sill relief (`fjord_static_trial_2row`, `flank_ridge_nx2d`): against converged `PyRAM` (`dr <= 3.5 * dz / max_slope`),
`own` matches the wave-equation column energy within `0.40 dB` and `0.32 dB` in every 500 m window (`docs/tasks/OWN_RAYS.md` Sec. 4).
‡ On `flank_ridge_nx2d`, `10,841 -> 43,364` (`4x`) moved target incoherent level by `+0.328 dB` (`-60.469 -> -60.141 dB`),
which failed `shipped_converged`; `21,682 -> 108,410` (`5x`) moves target by `+0.067 dB` (`-60.315 -> -60.248 dB`).

## 2. End-to-end simulation & `LiveChain` (`engine="cpp"`, `backend="cuda"`) before -> after -> `own`

Source: `docs/benchmarks/bellhop_nbeams_before_after.json` (`ours`, NVIDIA L4 GPU, shipped ping counts and seeds).

| # | Scenario (pings, deploy) | Total dets Ship / Conv / Own | Primary target dets Ship / Conv / Own | Confirmed tracks (target) Ship / Conv / Own | Median target SNR Ship / Conv / Own (dB) | Median range err Ship / Conv / Own (m) | Median bearing err Ship / Conv / Own (deg) | Sim time Ship / Conv / Own (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `popoto_12km_ocean_front` (4, `popoto_vehicle`) | `6 / 9 / 10` | **`2 / 4 / 4`** (`ship_cold`: `4/4/4`) | **`1 (1) / 2 (2) / 2 (2)`** | **`14.17 / 15.86 / 15.82`** | `+181.8 / +278.5 / +277.7` | `-1.00 / -1.06 / -0.87` | `20.64 / 45.66 / 28.67` |
| 2 | `ssp_front_testauv_trial_1row` (4, `popoto_testauv_1row`) | `4 / 4 / 4` | `4 / 4 / 4` | `1 (1) / 1 (1) / 1 (1)` | **`57.84 / 60.63 / 60.56`** | `+2.98 / +2.99 / +2.99` | `-0.15 / -0.23 / -0.21` | `1.46 / 1.39 / 1.23` |
| 3 | `fjord_testauv_trial_1row` (4, `popoto_testauv_1row`) | `19 / 19 / 20` | `4 / 4 / 4` | **`4 (4) / 2 (2) / 2 (2)`** | `33.98 / 33.46 / 33.61` | `-0.72 / -0.73 / -0.72` | `-1.30 / -1.33 / -1.35` | `12.46 / 13.02 / 11.97` |
| 4 | `fjord_static_trial_3row` (4, `popoto_static_3row`) | `20 / 20 / 20` | `4 / 4 / 4` | `4 (4) / 5 (5) / 5 (5)` | `29.06 / 28.98 / 29.01` | `-0.22 / -0.22 / -0.22` | `-0.39 / -0.39 / -0.38` | `23.23 / 22.79 / 22.56` |
| 5 | `fjord_static_trial_2row` (4, `popoto_static_2row`) | **`9 / 6 / 5`** | `4 / 4 / 4` | **`2 (2) / 1 (1) / 1 (1)`** | `51.23 / 50.98 / 50.84` | `+8.20 / +8.20 / +8.20` | `-0.18 / -0.19 / -0.20` | `24.25 / 29.26 / 22.61` |
| 6 | `ssp_thermocline_static_trial_3row` (4, `popoto_static_3row`) | **`7 / 4 / 4`** | `4 / 4 / 4` | **`2 (1) / 1 (1) / 1 (1)`** | `41.66 / 41.72 / 45.92` | `+10.41 / +14.23 / +14.23` | `-0.08 / -0.08 / -0.07` | `6.78 / 6.96 / 5.94` |
| 7 | `popoto_env_summer_mud_60m` (6, `popoto_vehicle`) | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0 / 0` | `n/a` | `n/a` | `n/a` | `4.05 / 5.14 / 3.38` |
| 8 | `popoto_env_winter_sand_200m` (6, `popoto_vehicle`) | `6 / 6 / 6` | `6 / 6 / 6` | `1 (1) / 1 (1) / 1 (1)` | `34.89 / 34.51 / 34.57` | `-8.51 / -8.51 / -8.51` | `-0.29 / -0.29 / -0.29` | `21.98 / 24.38 / 20.15` |
| 9 | `flank_ridge_nx2d` (1, `DEFAULTS`) | `1 / 1 / 1` | `1 / 1 / 1` | `0 / 0 / 0` (1 ping) | `42.74 / 39.76 / 41.10` | `+0.15 / +0.15 / +0.15` | `+0.00 / +0.00 / +0.01` | `4.55 / 5.14 / 2.43` |
| 10 | `ssp_front_static_trial_2row` (4, `popoto_static_2row`) | `4 / 4 / 4` | `4 / 4 / 4` | `1 (1) / 1 (1) / 1 (1)` | `42.76 / 43.40 / 43.21` | `+19.57 / +21.51 / +19.57` | `-0.12 / -0.12 / -0.12` | `5.43 / 5.74 / 4.67` |

## 3. Options for the project owner

1. **Raise `n_beams` on `popoto_12km_ocean_front` (`201 -> 8040`) and the 9 auto-beam scenes (to their converged counts
   in Table 1), keeping `paths: bellhop` default:** fixes `popoto_12km_ocean_front`'s missing `ship_across_front` track
   (`1 -> 2` tracks) and `ssp_front_testauv_trial_1row`'s `-2.78 dB` SNR bias, at `+25 s` on `popoto_12km_ocean_front`
   (`+35 s` across all 10 scenes on L4 CUDA).
2. **Switch `eigenray` default (or selected scenes) to `propagation.paths: own`:** `paths: own` now meets the parity
   gate on **35 of 35** shipped `eigenray` scenes (`docs/tasks/OWN_RAYS.md`), reproduces converged Bellhop's `LiveChain`
   tracks on all 10 scenes above (including `2` tracks on `popoto_12km_ocean_front` and `60.56 dB` vs `60.63 dB` on
   `ssp_front_testauv_trial_1row`), removes the runtime penalty (`123.6 s` vs `159.5 s` across the 10 scenes), and runs
   without an external GPL-3 process while keeping `paths: bellhop` as the permanent oracle.
3. **Keep shipped `.yaml` defaults unchanged until gallery / pin regeneration is scheduled:** superseded by `D-361`
   (options 1 + 2 applied: all 35 `eigenray` scenes set `paths: own` and all 10 scenes above set converged `n_beams`).
