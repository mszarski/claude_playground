# Batch 8 GPU Evidence (`sonar-sd4e`)

Recorded 2026-12-06 against commit `94a31c70` (`ours`, simulated, NVIDIA L4 `l4x1` Hugging Face Jobs). Every number below is read from the committed JSONs (`docs/figures/gallery.json`, `docs/benchmarks/equivalence_kvjc.json`, `docs/figures/scenes/index.json`) or the job logs named below. No test bound was loosened.

## Hugging Face GPU Jobs (`l4x1`, tree `94a31c70`)

| Item | Job ID | Command / Mode | Outcome & Wall Time |
| --- | --- | --- | --- |
| 1. Full-size CUDA gallery | `6b14a7dfdccc34da9455c85b` | `GPUSONAR_JOB=gallery GPUSONAR_ORACLES=1 GPUSONAR_CERES=1` (`tools/gallery.py --backend cuda`) | `JOB_EXIT 0`, 57 files (`gallery.json` + PNGs/GIFs/full-res), 520.2 s across all 22 scenes (was 714.4 s) |
| 2 & 3. D-351 record evidence & 33 scene pages | `6b14a8265f905d98005d7bf6` | `tools/scenario_view.py <33 scenes> --3d --three cdn --audio none --backend cuda` + `tools/equivalence_evidence.py --full popoto_static_trial_2row sst_pursuit --per-path` | `JOB_EXIT 0`, 33 `.png` + 33 `.html` + `index.{json,html}` updated; `docs/benchmarks/equivalence_kvjc.json` (`31` table rows, `15` end-to-end record runs) |
| 4. Whole-scene Mills cross | `6b14a7e05f905d98005d7aec` | `GPUSONAR_ORACLES=1 GPUSONAR_MILLS_ALL=1 GPUSONAR_ONLY=tests/python/test_mills_cross.py` | `JOB_EXIT 0`, **`132 passed, 0 skipped, 0 failed` in `4064.91 s` (`1 h 07 min 45 s`)** |

---

## 1. Full-Size CUDA Gallery (`docs/figures/gallery.json`, Before -> After)

Compared scene by scene against the previously committed full-size L4 gallery (D-279, job `6b0d19b56c5d61fff190b8fd`). `tests/python/test_realistic_scenes.py::test_documented_full_size_classes` passes unchanged without loosening any assertion.

### What got worse, first (all four are `image_source` FLS scenes moved by D-351's default-on wind `time_spread.surface` and `per_path` rigid-hull aspect)

1. **`fls_330k_transit` (`19.4 -> 25.1 s`):**
   - `boat_at_anchor` classification moved **`static -> uncertain`**: fitted speed `0.228 ± 0.147 -> 0.954 ± 0.137 m/s` (`track_speed_m_s` `0.198 -> 0.924 m/s`; centroid error `1.199 -> 1.108 m`, outline error `0.00 -> 0.00 m`).
   - Confirmed tracks `4 -> 3` (`mover: 1 -> 1`, `static: 2 -> 1`, `uncertain: 1 -> 1`, `movers_not_on_a_moving_object: 0 -> 0`); detections per ping `[3,3,3,3,4,4,4,4,3,3] -> [2,2,2,2,4,3,2,2,3,2]`.
   - `boat_under_way` centroid error `0.570 -> 0.778 m` (`mover`, speed `4.010 ± 0.050 -> 4.004 ± 0.097 m/s`, `track_speed_m_s` `4.000 -> 3.986 m/s`, outline error `0.00 m`).
   - `mooring_buoy` position error `0.602 -> 0.760 m` (`static`, `track_speed_m_s` `0.058 -> 0.115 m/s`).
2. **`fls_170k_transit` (`22.7 -> 34.1 s`):**
   - `boat_at_anchor` `track_speed_m_s` `0.119 -> 0.524 m/s` (still `static`, `0.124 ± 0.075 -> 0.557 ± 0.193 m/s`), centroid error `2.262 -> 2.661 m` (outline error `0.00 m`).
   - `mooring_buoy` position error `0.214 -> 0.435 m` (`static`, `track_speed_m_s` `0.052 -> 0.015 m/s`).
   - `boat_under_way` centroid error `0.839 -> 1.047 m` (`mover`, `track_speed_m_s` `4.206 -> 3.841 m/s` against true `4.00 m/s`; outline error `0.00 m`).
   - Confirmed tracks `4 -> 4` (`mover: 1 -> 1`, `static: 2 -> 3`, `uncertain: 1 -> 0`, `movers_not_on_a_moving_object: 0 -> 0`).
3. **`fls_120k_transit` (`14.5 -> 19.8 s`):**
   - Confirmed tracks `5 -> 7`: `uncertain` tracks `0 -> 2` (`mover: 1 -> 1`, `static: 4 -> 4`, `movers_not_on_a_moving_object: 0 -> 0`); detections per ping `[5,5,8,5,5,7,5,5,5,6] -> [7,6,8,6,6,7,6,7,6,7]`.
   - `mooring_buoy` position error `0.773 -> 0.895 m` (`static`, `track_speed_m_s` `0.123 -> 0.068 m/s`).
   - `boat_under_way` `track_speed_m_s` `3.787 -> 3.679 m/s` (`mover` at `3.694 ± 0.065 m/s`, centroid error `0.446 -> 0.394 m`); `boat_at_anchor` `static` (`0.030 -> 0.053 m/s`, centroid error `0.864 -> 0.834 m`); `pinnacle` `static` (`0.042 -> 0.049 m/s`, position error `0.010 -> 0.059 m`).
4. **`fls_170k_traffic` (`18.3 -> 27.9 s`):**
   - Classification counts: confirmed tracks `13 -> 11` (`mover: 4 -> 3`, `static: 5 -> 3`, `line: 1 -> 0`, `uncertain: 3 -> 5`; `movers_not_on_a_moving_object: 1 -> 1`, unchanged).
   - `boat_at_anchor` centroid error `1.336 -> 1.606 m` (`static`, `track_speed_m_s` `0.137 -> 0.175 m/s`); `boat_closing` centroid error `5.848 -> 5.900 m` (`mover`, `5.993 -> 5.990 m/s`); `boat_crossing` centroid error `0.360 -> 0.443 m` (`mover`, `track_speed_m_s` `4.264 -> 3.895 m/s`, closer to true `3.995 m/s`).

### What stayed equal (within float32 / CUDA rounding) or improved

- **All 10 re-framed scenes of D-352** (`seafloor_objects_fls`, `harbour_fls_750k`, `wreck_sas`, `minefield_sas`, `sas_minsas_survey`, `sas_minsas_boulder_field`, `sas_minsas_rocky_ripples`, `sas_minsas_speckle`, `rail_objects`, `buried_objects`): **0 metric changes above `1e-4`**, confirming D-352's z-translation invariance on the full-size CUDA images and Ceres motion estimates (`wreck_sas` sway/heave `0.0527 / 0.0443` wavelengths, `minefield_sas` `0.0224 / 0.0435` wavelengths, `buried_objects` cylinder/sphere tops `0.26 / 0.14 m`, `sas_minsas_speckle` contrast `1.2077`), while replacing the 10 stale-frame PNGs/GIFs.
- **Pool & free-field FLS scenes** (`pool_fls_l12_5d`, `pool_fls_p4_2v`, `fls_120k_cluttered_seabed`, `fls_120k_rough_surface`): unchanged to `< 1e-5` (`fls_120k_cluttered_seabed`: `1` mover at `5.04 m/s`, `53` static, `2` line, `10` uncertain, `0` false movers).
- **All 8 long-range Bellhop scenes** (`flank_patrol`, `popoto_far_mover`, `popoto_12km`, `popoto_env_summer_mud_60m`, `popoto_env_winter_sand_200m`, `popoto_env_gravel_30m`, `popoto_env_deep_silt_1000m`, `popoto_trial_1000m`): every detection count, track count, class, and position error is unchanged (`track_velocity` differs by at most `7e-7 m/s` from CUDA atomic-add order and D-338's HFM re-seed interval `8`). Note: `tools/gallery.py` calls `gpusonar.detect` directly with its own gallery parameters rather than loading the `configs/deploy/popoto_face_*` files updated in D-349, and the Bellhop scenes state `wind_speed: 0` on paths under `environment_overrides`.
- **Total gallery runtime on `l4x1`:** `714.4 -> 520.2 s` (`-27.2 %`), led by D-330 and D-338 (`popoto_12km` `98.5 -> 44.3 s`, `popoto_env_gravel_30m` `68.0 -> 36.1 s`, `popoto_env_winter_sand_200m` `51.8 -> 24.3 s`, `sas_minsas_speckle` `152.8 -> 92.7 s`), while the four windy `image_source` FLS scenes grew by `+5.3` to `+11.4 s` from the surface time-spread taps.

---

## 2. Record-Level Before -> After of D-351 (`docs/benchmarks/equivalence_kvjc.json`)

Generated at commit `94a31c70` (`ours`, simulated, one ping end to end on `Backend.Host` via `tools/equivalence_evidence.py --full popoto_static_trial_2row sst_pursuit --per-path`; commit SHA stamped after extraction from the `HEAD` archive).

### 2.1 `wind_on_image_source` (end-to-end record RMS, peak, and max sample change on the two extreme target-level cases)

| Scenario | Target level change (all pairs, dB) | Record RMS change (dB) | Record peak change (dB) | Largest sample `|on - off| / peak_off` |
| --- | --- | --- | --- | --- |
| `popoto_static_trial_2row` (worst negative target level) | `-1.072` | **`-0.054`** | **`-0.463`** | **`0.339671`** (`34.0 %`) |
| `sst_pursuit` (worst positive target level) | `+0.788` | **`-0.000`** | **`+0.036`** | **`0.028059`** (`2.81 %`) |

Why the whole-record RMS moves much less than the target-only path sum: both records contain Wenz ambient noise (and in `popoto_static_trial_2row`, the electrical sync chirp; in `sst_pursuit`, boundary reverberation), which dominate whole-window RMS while the target pulse window moves peak and local samples by up to `34.0 %` of peak (`-0.463 dB`).

### 2.2 `per_path` (`sim/perpath.py` rigid-target aspect and unfolded-leg shadows across all 13 `per_path_scenes()`, worst first)

| Scenario | Tier | Record RMS change (dB) | Record peak change (dB) | Largest sample `|on - off| / peak_off` |
| --- | --- | --- | --- | --- |
| `sas_auv_mesh_multipath` | `image_source` | **`-0.015`** | `0.000` | **`0.086958`** (`8.70 %`) |
| `fls_120k_sea_state_mine` | `image_source` | **`-0.001`** | `0.000` | **`0.024301`** (`2.43 %`) |
| `popoto_trial_sea_state_bubble` | `image_source` | **`-0.001`** | `0.000` | **`0.018901`** (`1.89 %`) |
| `fls_120k_transit` | `image_source` | `-0.000` | `0.000` | **`0.011506`** (`1.15 %`) |
| `fls_120k_transit_line` | `image_source` | `-0.000` | `0.000` | **`0.011506`** (`1.15 %`) |
| `sas_auv_multipath` | `image_source` | `-0.000` | `-0.000` | **`0.002869`** (`0.29 %`) |
| `fls_330k_transit` | `image_source` | `-0.000` | `0.000` | **`0.000487`** (`0.049 %`) |
| `fls_170k_transit` | `image_source` | `0.000` | `0.000` | **`0.000322`** (`0.032 %`) |
| `buried_objects` | `sediment` | `0.000` | `0.000` | `0.000000` |
| `fls_120k_quay_multipath` | `image_source` (tilted/wall planes) | `0.000` | `0.000` | `0.000000` |
| `pool_fls_p4_2v_walls` | `image_source` (wall planes) | `0.000` | `0.000` | `0.000000` |
| `sst_echo_level` | `image_source` | `0.000` | `0.000` | `0.000000` |
| `sst_pursuit` | `image_source` | `0.000` | `0.000` | `0.000000` |

Why five `per_path` scenes read exact `0.0`: `fls_120k_quay_multipath` and `pool_fls_p4_2v_walls` use general 3-D wall planes where `perpath.boundaries` leaves straight-line evaluation unchanged; `buried_objects` (`sediment`) has one refracted leg per scatterer; and `sst_echo_level` / `sst_pursuit` evaluate a symmetric target at ping 0 with no occluders.

---

## 3. Re-Rendered 2-D and 3-D Scene Pages (`docs/figures/scenes/`)

Re-rendered on `l4x1` (`--backend cuda --3d --three cdn --audio none`, full scene density, updating `<name>.png`, `<name>.html`, `docs/figures/scenes/index.json`, and `docs/figures/scenes/index.html`):

- **20 wind-surface `image_source` scenes** (the 19 target-bearing scenes of `equivalence_kvjc.json` plus `popoto_passive_moving_ships`, whose one-way surface paths also gained `time_spread.surface` in D-351):
  `fls_120k_sea_state_mine`, `fls_120k_transit`, `fls_120k_transit_line`, `fls_170k_ship_wake_curtain`, `fls_170k_traffic`, `fls_170k_transit`, `fls_330k_transit`, `popoto_elevation_rehearsal`, `popoto_elevation_shallow`, `popoto_face_2row_shallow`, `popoto_passive_moving_ships`, `popoto_static_passing`, `popoto_static_trial_2row`, `popoto_static_trial_3row`, `popoto_testauv_direct_overload`, `popoto_testauv_direct_overload_fast`, `popoto_testauv_direct_overload_gain_switch`, `popoto_testauv_trial_1row`, `sas_auv_mesh_multipath`, `sst_pursuit`.
- **13 `refracted` scenes** (`docs/SYSTEM_SUMMARY.md` finding 12 — replacing the stale `"NumPy only"` model description in both the 2-D PNGs and the embedded 3-D HTML traces with `"NumPy and C++, D-332"`):
  `fls_120k_cross_narrow_thermocline`, `fls_120k_cross_narrow_thermocline_iso`, `fls_120k_thermocline`, `fls_120k_thermocline_iso`, `fls_120k_thermocline_line`, `fls_120k_thermocline_mesh`, `fls_120k_thermocline_mesh_iso`, `fls_120k_thermocline_obj`, `fls_120k_thermocline_obj_iso`, `fls_330k_3d_thermocline`, `fls_330k_3d_thermocline_iso`, `sas_auv_thermocline`, `sas_auv_thermocline_iso`.
- **D-352 re-framed scenes check:** all 22 re-framed scenes of D-352 already had their geometry (`docs/scenarios/<name>.png`), static 3-D (`docs/figures/scenes/<name>_3d.png`), 2-D ray page (`.png`), and 3-D HTML (`.html`) views regenerated in commit `39eeb35d`; auditing all 132 HTML traces in `docs/figures/scenes/` confirms `0` scenes missing `time_spread` and `0` scenes carrying `"NumPy only"`.

---

## 4. Whole-Scene Mills-Cross Comparison (`GPUSONAR_MILLS_ALL=1`)

Run on `l4x1` (job `6b14a7e05f905d98005d7aec`, `GPUSONAR_ORACLES=1 GPUSONAR_MILLS_ALL=1` on `tests/python/test_mills_cross.py`):

- **Result:** **`132 passed, 0 skipped, 0 failed` in `4064.91 s` (`1 h 07 min 45 s`)** (`1` pytest warning).
- **Why `132` instead of Batch 7's `129`:** `sonar-kvjc` (D-351) added `fls_120k_sea_state_mine` (`sonar: fls_120k_cross`), increasing `MOVED` from `24` to `25` cross scenes and adding `3` parametrized test cases (`1` record-template check + `2` end-to-end simulation checks in `cpp` and `numpy`, `2` pings each, bit for bit).
- Every one of the `25` moved FLS cross scenes simulated up to `3` pings on `Backend.Host` bit-for-bit equal to its `fls_*` line-array counterpart in both the `cpp` and `numpy` engines, including the windy `time_spread.surface` scenes (`fls_120k_sea_state_mine`, `fls_120k_transit`, `fls_170k_ship_wake_curtain`, `fls_170k_traffic`, `fls_170k_transit`, `fls_330k_transit`) and the D-352 re-framed mesh scenes (`fls_120k_mesh_shipwreck`, `fls_330k_mesh_shipwreck`, `fls_400k_mesh_shipwreck`, `fls_750k_mesh_harbour_hull`, `harbour_fls_750k`, `seafloor_objects_fls`, `fls_glints_on_sediment`).
- Slowest single cases (`Backend.Host`): `fls_400k_mesh_shipwreck` (`345.4 s` numpy, `345.2 s` cpp), `fls_170k_traffic` (`244.9 s` numpy, `168.8 s` cpp), `fls_170k_transit` (`231.0 s` numpy, `153.6 s` cpp), `fls_330k_transit` (`183.4 s` numpy, `107.5 s` cpp).

---

## 5. Verification Executed

- `tests/python/test_figure_labels.py`: passed (`12 passed`)
- `tests/python/test_both_options_docs.py`: passed (`34 passed`)
- `tests/python/test_scenario_diagrams_all.py`: passed (`6 passed`, all 132 x 4 views, `index.json`, `index.html`, no stray sidecars)
- `tests/python/test_yaml_numbers.py`: passed
- `tests/python/test_site_equivalence.py`: passed
- `tests/python/test_system_summary.py`: passed
- `tests/python/test_realistic_scenes.py::test_documented_full_size_classes` and D-352 scene slices (`pool_fls_*`, `seafloor_objects_fls`, `harbour_fls_750k`, `rail_objects`, `buried_objects`, `sas_minsas_survey`, `sas_minsas_boulder_field`, `sas_minsas_rocky_ripples`, `sas_minsas_speckle`): passed (`0` loosened assertions)
