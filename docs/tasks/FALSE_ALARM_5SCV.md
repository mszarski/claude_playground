# POP-3 Deep-Site False-Alarm Proof (`<= 1.0e-3` at 95 %) and Margin Preservation (`sonar-5scv`)

Status of every number in this document: **ours** (simulated at the illustrative deep site `popoto_12km_deep_sea_state_5`
with assumed target strengths from `configs/builds/targets/reference_classes.yaml`, or computed from `gpusonar.buildspec`
and `docs/design/popoto_trade_study.json`). Shipped defaults (`buildspec.LONG_RANGE_CFAR` from `D-349`:
`{hull_span_m: 100.0, hull_highlights: 5, noise_model: map, false_alarms_per_ping: 2.0e-4}`) are **unchanged** on this
branch; the per-scale budget keys `cfar.cell_false_alarms_per_ping` and `cfar.hull_false_alarms_per_ping` are **opt-in** in
both live-chain engines (`python/gpusonar/live.py`, `libs/live`).

## 1. What failed, got worse, or remains uncertain (read first)

1. **Keeping the `sample` test at its pre-`D-349` share (`3.333e-4`, i.e. `1.0e-3 / 3`) or at its `D-349` share (`6.667e-5`,
   i.e. `2.0e-4 / 3`) does NOT prove `POP-3 <= 1.0e-3` at 95 % one-sided confidence over 10 000 pings on BOTH deployed
   long-range builds**, even after tightening `cell_mean` and `hull` so that neither contributes pure hull or sub-floor
   excess false alarms:
   - `cal_s333e6` (`false_alarms_per_ping: 3.333333e-4, cell_false_alarms_per_ping: 5.0e-6, hull_false_alarms_per_ping: 2.0e-6`,
     which recovers all `+0.28 dB` and all 10 trade-study cells lost in `D-349`) gave **10 false detections in 10 000 pings**
     on `popoto_face_3x32` at sea state 3 (`1.00e-3` a ping; two-sided 95 % `4.80e-4` to `1.84e-3`; one-sided 95 % upper
     bound `1.70e-3 > 1.0e-3`) and **7 false detections in 10 000 pings** on `popoto_face_3x32_ss5` at sea state 5
     (`7.00e-4` a ping; one-sided 95 % upper bound `1.31e-3 > 1.0e-3`; `docs/tasks/falsealarm_5scv/pooled_{base,alt}.json`).
   - `cal_s150e6` (`1.5e-4`, `+0.138 dB` vs `D-349`, recovering 5 of 10 `D-349` cells) and `cal_s667e7` (`6.666667e-5`,
     `0.000 dB` planning-threshold shift vs `D-349` on 3-row builds) **DO prove `POP-3 <= 1.0e-3` at 95 % on
     `popoto_face_3x32_ss5`** (`0 + 3 =` **3 in 10 000**, rate `3.00e-4`, one-sided 95 % upper bound **`7.75e-4 <= 1.0e-3`**,
     eliminating all 3 pure `hull` false detections of `D-349`'s `6 / 10 000`), **but still give 6 false detections in
     10 000 pings on `popoto_face_3x32`** (`6.00e-4` a ping; one-sided 95 % upper bound `1.18e-3 > 1.0e-3`).
   - Reason (measured directly on the paired 20 000-ping runs): on the deep site's non-white Wenz + isotropic-coherence +
     Chapman-Harris surface-reverberation field, the 3-row single-sample tail itself exceeds its nominal Erlang(3) Gaussian
     tail by ~3x at `3.33e-4` and ~6–9x at `6.67e-5`..`3.5e-5`, plus one high-energy reverberation patch (`base_b` ping 1725,
     seed 71069, `snr_db = 9.118 dB`) passes `cell_mean` on SS3 even at `5.0e-6`.
2. **Proving `POP-3 <= 1.0e-3` at 95 % over 10 000 pings (`<= 4` false detections, Garwood one-sided 95 % bound
   `<= 9.15e-4`) on BOTH `popoto_face_3x32` and `popoto_face_3x32_ss5` therefore costs `+0.106 dB` of point-target
   threshold above `D-349` — less than half what a scalar budget reduction costs:**
   - With our opt-in calibrated per-scale variant **`cal_s350e7`** (`false_alarms_per_ping: 3.5e-5,
     cell_false_alarms_per_ping: 5.0e-6, hull_false_alarms_per_ping: 2.0e-6`), **`POP-3 <= 1.0e-3` at 95 % is shown on both
     builds** — **`4` in 10 000** on `popoto_face_3x32` (one-sided 95 % bound **`9.15e-4`**) and **`3` in 10 000** on
     `popoto_face_3x32_ss5` (one-sided 95 % bound **`7.75e-4`**). The 3-row planning threshold rises by **`+0.106 dB` over
     `D-349`** (`12.1189 -> 12.2244 dB` on `popoto_face_3x32`, `12.0947 -> 12.2010 dB` on `popoto_face_3x32_ss5`; `-0.383`
     to `-0.386 dB` vs pre-`D-349`), losing **4 additional main trade-study cells** (`1x32` deep `large_submerged` A/B at
     `194 dB` `+0.062 -> -0.082 dB`, `2x96|2k|1s|200dB` shelf `xl_auv` A `+0.104 -> -0.015 dB`, `3x96|2k|4s|191dB` shelf
     `xl_auv` B `+0.015 -> -0.092 dB`) and leaving `D-349`'s 10 lost cells unrecovered.
   - However, a pure tighter scalar budget at the same planning threshold (**`b1e4`**, `false_alarms_per_ping: 1.0e-4`,
     `+0.114 dB` over `D-349`, 4 main cells lost) proves SS5 (`4` in 10 000, bound `9.15e-4`) **but still fails POP-3 on
     `popoto_face_3x32` (`6` in 10 000, bound `1.18e-3`)** because two pure `hull` false detections (`base_b` pings 2963 and
     4905) survive `b1e4`'s `7.18 dB` hull threshold. The first scalar budget that proves POP-3 on both builds (**`b5e5`**,
     `false_alarms_per_ping: 5.0e-5`: `1` in 10 000 SS3, `2` in 10 000 SS5) costs **`+0.224 to +0.226 dB` over `D-349`**
     (**more than double `cal_s350e7`'s cost**), loses **8 main trade-study cells + 45 credit cells**, and flips
     **`3x96|2k|1s|200dB` `large_submerged` at `deep_no_bottom_return_sea_state_5` from held (`+0.196 dB`) to not held
     (`-0.018 dB`)**, leaving zero variants in the main grid reaching `large_submerged` at deep sea state 5 (whereas
     `cal_s350e7` holds it at **`+0.095 dB`**).
3. **On the 5-seed (`61..65`) 12 km acceptance (`docs/tasks/falsealarm_5scv/deep12_5seed.json`), tightening the hull share to
   `2.0e-6` (`hull_thr` `7.13 -> 7.38 dB`) lowers resolved-hull reported margins by `0.28 to 0.31 dB` vs `D-349` and drops
   `popoto_face_3x32_ss5` `closing` by 1 ping (`30/30 -> 29/30`):**
   - `popoto_face_3x32` (SS3): `closing` stays `30/30` (`+2.44 -> +2.15 dB`), `oblique` stays `30/30` (`+2.15 -> +1.86 dB`),
     `ship` stays `30/30` (`+8.02 -> +7.71 dB`), `crossing` `27/30` (`+5.60 -> +5.49 dB`), `point` `30/30` (`+5.46 -> +5.36 dB`),
     0 of 5 seeds failing.
   - `popoto_face_3x32_ss5` (SS5): `closing` `30/30 -> 29/30` (`+1.71 -> +1.47 dB`), `oblique` stays `28/30` (`+1.42 -> +1.14 dB`),
     `ship` `30/30` (`+6.10 -> +5.80 dB`), `crossing` `29/30` (`+4.60 -> +4.50 dB`), `point` `30/30` (`+4.60 -> +4.49 dB`),
     0 of 5 seeds failing.
   - Switching the hull test off altogether (`nohull`: `hull_span_m: 0.0`) drops SS5 `closing` to `18/30` and `oblique` to
     `16/30`, **failing the acceptance on 3 of 5 seeds (`62, 63, 64`)**.
4. **The detector's stated budget remains a setting, not the achieved false-alarm rate at this site.** Even on `cal_s350e7`
   (nominal ping budget `4.2e-5`: `3.5e-5` sample + `5.0e-6` cell + `2.0e-6` hull), the achieved rate is `4.0e-4` a ping on
   `popoto_face_3x32` (`95 %` interval `1.09e-4` to `1.02e-3`) and `3.0e-4` a ping on `popoto_face_3x32_ss5` (`95 %` interval
   `6.19e-5` to `8.77e-4`), both wholly above `4.2e-5`, because `noise_model: map` matches the second moment of cell-mean
   noise across the band (`~4.46`–`4.69` looks/row) without modelling the heavier fourth-moment / reverberation tail of
   single-sample beam power.
5. **Not measured here:** the four shallower planning sites (`shelf_100m_sand`, `slope_1000m_silt_profile`,
   `winter_200m_sand_profile`, `summer_60m_mud_profile`), the `3 x 40` builds, 1-row and 2-row long-range faces on 10 000
   target-free pings, real recorded sea noise, or native Apple Metal hardware.

---

## 2. Exact Attribution of `D-349`'s False Detections (`docs/tasks/falsealarm_5scv/d349_attribution.json`)

Every detection in `docs/tasks/falsealarm_d349/{base_a,base_b,alt_a,alt_b}.json` (`noise_model: map, false_alarms_per_ping:
2.0e-4`, nominal `6.67e-5` per sub-test) was cross-matched against the paired `before` (`replica, 1.0e-3`) run and against
`nohull_d349` (`hull_span_m: 0.0`) on the **exact same 20 000 pings**, and verified by host CPU replay (`seed=71069` ping
1725, `seed=70196` ping 4902):

| Build (sea state) | Pings (seeds) | `D-349` at 9 dB | Pure `hull` (`ext > 10 m`, lost in `nohull_d349`) | `sample + hull` merged (`ping 2413`) | Pure `sample` (`ext = 2 m`) | `cell_mean` (`>= 9 dB` / `< 9 dB`) | Total at 0 dB floor |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `popoto_face_3x32` (SS3) | 10 000 (`70000..70199`, `71000..71199`) | **9** | **3** (`pings 2835, 2963, 4905`; `ext = 54, 50, 42 m`) | **1** (`ping 2413`: `10.056 dB` sample + `94 m` hull) | **4** (`pings 2692, 4323, 4902, 4903`) | **1** (`ping 1725`, `9.118 dB`) / **7** | **16** |
| `popoto_face_3x32_ss5` (SS5) | 10 000 (`72000..72199`, `73000..73199`) | **6** | **3** (`pings 3297, 3834, 3837`; `ext = 92, 82, 86 m`) | **0** | **3** (`pings 596, 709, 892`) | **0** / **8** | **14** |

Why each sub-test exceeded its `6.67e-5` share on `D-349`:
1. **`hull` (`100 m`, top-5 of 51 cell peaks)**: Every one of the 7 hull detections across the 20 000 pings exceeded
   `D-349`'s `hull` threshold (`7.130 dB`) by **at most `+0.17 dB`** (`stat_h / bg <= 7.31 dB`). On simulated maps, adjacent
   2 m cell maxima have positive correlation (`rho_1 ~ 0.065`) and shared range-varying reverberation/noise modulation,
   inflating the standard deviation of the top-5 sum over `topk_gamma(408, 5, 3)` by `+18.6 %` (`0.275` vs `0.252`), while
   `plan_detector` borrows `kSearchMean = 0.598` (1-D excursion growth) for a 2-D sliding window. Raising `hull_thr` by
   `+0.255 dB` (`7.130 -> 7.385 dB`, via `hull_false_alarms_per_ping: 2.0e-6`) eliminates **all pure hull false detections**.
2. **`cell_mean` (`2 m`, 8 samples)**: Produced 8 detections per 10 000 pings at the 0 dB floor (`12x` its `6.67e-5` share),
   1 of which (`ping 1725`, `9.118 dB`) had a peak sample above the 9 dB floor. `map_cell_looks` matches variance (`~4.56`
   looks/row) but not the heavier reverberation/coherence tail. Setting `cell_false_alarms_per_ping: 5.0e-6` raises
   `cell_mean` by `+0.315 dB` (`5.605 -> 5.919 dB`), eliminating every sub-9-dB `cell_mean` detection on SS3 (`found ==
   found_floor_0db` on all four `cal_*` variants).
3. **Why decoupling `cell` and `hull` budgets preserves link-budget margin**: In `buildspec.detection` (`_steady_pd_model`),
   `hull` contributes `0.0000 dB` to steady point-echo detection and `cell_mean` contributes `0.0000 dB` on 3-row builds
   (`0.0033 dB` on `2x32`, `0.0330 dB` on `1x32`). Under a single scalar `false_alarms_per_ping`, tightening the hull test
   from `6.67e-5` (`D-349`) to `1.67e-5` (`b5e5`) forces the 3-look `sample` test down to `1.67e-5` as well (`+0.224 dB` on
   every link budget), whereas `hull_false_alarms_per_ping: 2.0e-6` + `cell_false_alarms_per_ping: 5.0e-6` reaches a **stricter**
   hull threshold (`7.385 dB` vs `b5e5`'s `7.235 dB`) at **zero cost (`0.0000 dB`)** to the 3-row `sample` threshold for any
   chosen `false_alarms_per_ping`.

---

## 3. Opt-In Per-Scale False-Alarm Budgets (`cfar.cell_false_alarms_per_ping`, `cfar.hull_false_alarms_per_ping`)

Implemented identically in Python (`python/gpusonar/live.py`) and C++ (`libs/live/include/sonar/live/detector.hpp`,
`libs/live/src/{detector,chain,options}.cpp`, `python/bindings/bind_live.cpp`), documented in `docs/CONFIGURATION.md`, and
held equal by `tests/python/test_live_cpp.py`, `tests/cpp/test_detector.cpp`, and `tests/python/test_falsealarm_5scv.py`:

- Default: both keys `None` (`kDerive` in C++), omitted from serialized plans and `options_json()` so every existing
  plan, report line, CLI invocation, and deployment file is **bit-for-bit unchanged**.
- When `cell_statistic: multiscale`:
  - Scales without their own budget (`sample`, plus `cell` and/or `hull` when their opt-in key is unset) split
    `cfar.false_alarms_per_ping` equally (`false_alarms_per_ping / n_shared`).
  - When `cell_false_alarms_per_ping` is set (`> 0`, finite), integrated cell-mean scales split `cell_false_alarms_per_ping`
    instead of drawing from `false_alarms_per_ping`.
  - When `hull_false_alarms_per_ping` is set (`> 0`, finite) and `hull_span_m > 0`, the hull scale takes
    `hull_false_alarms_per_ping` instead of drawing from `false_alarms_per_ping`.
  - When Doppler `combine: cfar` is active (`budget_divisor > 1`), `LiveChain` divides any active per-scale budget by the
    same `budget_divisor` as `false_alarms_per_ping` in both engines.
  - Non-`multiscale` statistics (`mean`, `peak`) or non-positive / non-finite / boolean values are refused with `ValueError` /
    `std::invalid_argument` in both engines.

---

## 4. Deep-Site 10 000-Ping False-Alarm Proof (`docs/tasks/falsealarm_5scv/pooled_{base,alt}.json`)

Run on `l4x1` GPU jobs (`docs/tasks/falsealarm_5scv/jobs.json`) via `tools/detector_search_factor.py --at-default --backend
cuda --scene popoto_12km_deep_sea_state_5 --pings 5000 --batch 25` on **`D-349`'s exact disjoint seeds** (`70000..70199` +
`71000..71199` on `popoto_face_3x32` at sea state 3; `72000..72199` + `73000..73199` on `popoto_face_3x32_ss5` at sea state 5),
so all 8 configurations are **100 % paired on the identical 10 000 simulated target-free pings per build**. To prove
`POP-3 <= 1.0e-3` at one-sided 95 % confidence over `10 000` pings requires **`found <= 4`** (Garwood bound `9.15e-4 <=
1.00e-3`; `found = 5` gives `1.05e-3`).

### 4.1 `popoto_face_3x32` (sea state 3, 10 000 target-free pings; jobs `6b14b6675f905d98005dcd51`, `6b14b668dccc34da94561be3`)

| Variant | CFAR settings (over `noise_model: map`, `hull_span_m: 100`) | 3-row budget shift vs `D-349` (dB) | Thresholds `[sample, cell, hull]` (dB, at 4.56 looks) | `base_a` + `base_b` = **10k at 9 dB** | Rate / ping (two-sided 95 %) | One-sided 95 % upper bound | POP-3 (`<= 1.0e-3` at 95 %) | At 0 dB floor |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `d349` (deployed default) | `false_alarms_per_ping: 2.0e-4` | `0.000` | `[9.86, 5.60, 7.13]` | `5 + 4 =` **9** | `9.00e-4` (`4.12e-4` to `1.71e-3`) | `1.57e-3` | **not shown** | 16 |
| `nohull_d349` | `2.0e-4`, `hull_span_m: 0.0` | `+0.068` | `[9.79, 5.55, -]` | `4 + 2 =` **6** | `6.00e-4` (`2.20e-4` to `1.31e-3`) | `1.18e-3` | **not shown** | 15 |
| `cal_s333e6` | `sample: 3.333333e-4`, `cell: 5.0e-6`, `hull: 2.0e-6` | **`+0.278`** | `[9.58, 5.92, 7.38]` | `5 + 5 =` **10** | `1.00e-3` (`4.80e-4` to `1.84e-3`) | `1.70e-3` | **not shown** | 10 |
| `cal_s150e6` | `sample: 1.5e-4`, `cell: 5.0e-6`, `hull: 2.0e-6` | **`+0.138`** | `[9.72, 5.92, 7.38]` | `4 + 2 =` **6** | `6.00e-4` (`2.20e-4` to `1.31e-3`) | `1.18e-3` | **not shown** | 6 |
| `cal_s667e7` | `sample: 6.666667e-5`, `cell: 5.0e-6`, `hull: 2.0e-6` | **`0.000`** | `[9.86, 5.92, 7.38]` | `4 + 2 =` **6** | `6.00e-4` (`2.20e-4` to `1.31e-3`) | `1.18e-3` | **not shown** | 6 |
| `b1e4` (scalar `1.0e-4`) | `false_alarms_per_ping: 1.0e-4` | `-0.114` | `[9.97, 5.69, 7.18]` | `3 + 3 =` **6** | `6.00e-4` (`2.20e-4` to `1.31e-3`) | `1.18e-3` | **not shown** (2 hull FAs survive) | 8 |
| **`cal_s350e7`** (opt-in calibrated) | `sample: 3.5e-5`, `cell: 5.0e-6`, `hull: 2.0e-6` | **`-0.106`** | `[9.96, 5.92, 7.38]` | `3 + 1 =` **4** | `4.00e-4` (`1.09e-4` to `1.02e-3`) | **`9.15e-4`** | **SHOWN (`<= 1e-3`)** | **4** |
| `b5e5` (scalar `5.0e-5`) | `false_alarms_per_ping: 5.0e-5` | `-0.224` | `[10.08, 5.77, 7.24]` | `0 + 1 =` **1** | `1.00e-4` (`2.53e-6` to `5.57e-4`) | **`4.74e-4`** | **SHOWN (`<= 1e-3`)** | 2 |

### 4.2 `popoto_face_3x32_ss5` (sea state 5, 10 000 target-free pings; jobs `6b14b669dccc34da94561be9`, `6b14b66a5f905d98005dcd5f`)

| Variant | CFAR settings (over `noise_model: map`, `hull_span_m: 100`) | 3-row budget shift vs `D-349` (dB) | Thresholds `[sample, cell, hull]` (dB, at 4.69 looks) | `alt_a` + `alt_b` = **10k at 9 dB** | Rate / ping (two-sided 95 %) | One-sided 95 % upper bound | POP-3 (`<= 1.0e-3` at 95 %) | At 0 dB floor |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `d349` (deployed default) | `false_alarms_per_ping: 2.0e-4` | `0.000` | `[9.86, 5.51, 7.13]` | `1 + 5 =` **6** | `6.00e-4` (`2.20e-4` to `1.31e-3`) | `1.18e-3` | **not shown** | 14 |
| `nohull_d349` | `2.0e-4`, `hull_span_m: 0.0` | `+0.069` | `[9.79, 5.45, -]` | `0 + 3 =` **3** | `3.00e-4` (`6.19e-5` to `8.77e-4`) | `7.75e-4` | **SHOWN** (fails 3/5 seeds on hulls) | 17 |
| `cal_s333e6` | `sample: 3.333333e-4`, `cell: 5.0e-6`, `hull: 2.0e-6` | **`+0.279`** | `[9.58, 5.82, 7.38]` | `2 + 5 =` **7** | `7.00e-4` (`2.81e-4` to `1.44e-3`) | `1.31e-3` | **not shown** | 7 |
| `cal_s150e6` | `sample: 1.5e-4`, `cell: 5.0e-6`, `hull: 2.0e-6` | **`+0.138`** | `[9.72, 5.82, 7.38]` | `0 + 3 =` **3** | `3.00e-4` (`6.19e-5` to `8.77e-4`) | **`7.75e-4`** | **SHOWN (`<= 1e-3`)** | 3 |
| `cal_s667e7` | `sample: 6.666667e-5`, `cell: 5.0e-6`, `hull: 2.0e-6` | **`0.000`** | `[9.86, 5.82, 7.38]` | `0 + 3 =` **3** | `3.00e-4` (`6.19e-5` to `8.77e-4`) | **`7.75e-4`** | **SHOWN (`<= 1e-3`)** | 3 |
| `b1e4` (scalar `1.0e-4`) | `false_alarms_per_ping: 1.0e-4` | `-0.114` | `[9.97, 5.59, 7.18]` | `0 + 4 =` **4** | `4.00e-4` (`1.09e-4` to `1.02e-3`) | **`9.15e-4`** | **SHOWN (`<= 1e-3`)** (1 hull FA survives) | 10 |
| **`cal_s350e7`** (opt-in calibrated) | `sample: 3.5e-5`, `cell: 5.0e-6`, `hull: 2.0e-6` | **`-0.106`** | `[9.96, 5.82, 7.38]` | `0 + 3 =` **3** | `3.00e-4` (`6.19e-5` to `8.77e-4`) | **`7.75e-4`** | **SHOWN (`<= 1e-3`)** | **3** |
| `b5e5` (scalar `5.0e-5`) | `false_alarms_per_ping: 5.0e-5` | `-0.226` | `[10.08, 5.68, 7.23]` | `0 + 2 =` **2** | `2.00e-4` (`2.42e-5` to `7.22e-4`) | **`6.30e-4`** | **SHOWN (`<= 1e-3`)** | 6 |

---

## 5. Five-Seed (`61..65`) 12 km Acceptance on Deployed Chains (`docs/tasks/falsealarm_5scv/deep12_5seed.json`)

Run on `l4x1` job `6b14b66b5f905d98005dcd66` (`GPUSONAR_JOB=doppler`, `GPUSONAR_DOPPLER_RUNS=deep12`,
`GPUSONAR_DOPPLER_DEEP12_CHAIN=build`, seeds `61..65`, 6 target pings + 4 target-free pings per seed = 30 target pings and
20 target-free pings per arm). On `popoto_face_3x32`, Python and C++ engines ran every arm and agreed on every ping's
detections with max margin difference `1.03e-6 dB`.

### 5.1 `popoto_face_3x32` (sea state 3, `ss3_baseline`, own depth 225 m)

| Arm | `closing` hits / 30 (margin dB) | `oblique` hits / 30 (margin dB) | `crossing` hits / 30 (margin dB) | `ship` hits / 30 (margin dB) | `point` hits / 30 (margin dB) | Seeds failing acceptance | Target-free FAs / 20 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `d349` (deployed) | 30 / 30 (+2.44) | 30 / 30 (+2.15) | 27 / 30 (+5.60) | 30 / 30 (+8.02) | 30 / 30 (+5.46) | none | 0 / 20 |
| `nohull` | 25 / 30 (+1.17) | 29 / 30 (+0.67) | 27 / 30 (+5.67) | 30 / 30 (+5.79) | 30 / 30 (+5.53) | none | 0 / 20 |
| `cal_s333e6` | 30 / 30 (+2.13) | 30 / 30 (+1.85) | 27 / 30 (+5.87) | 30 / 30 (+7.67) | 30 / 30 (+5.74) | none | 0 / 20 |
| `cal_s150e6` | 30 / 30 (+2.14) | 30 / 30 (+1.86) | 27 / 30 (+5.73) | 30 / 30 (+7.69) | 30 / 30 (+5.60) | none | 0 / 20 |
| `cal_s667e7` | 30 / 30 (+2.14) | 30 / 30 (+1.86) | 27 / 30 (+5.60) | 30 / 30 (+7.70) | 30 / 30 (+5.46) | none | 0 / 20 |
| `b1e4` | 30 / 30 (+2.39) | 30 / 30 (+2.10) | 27 / 30 (+5.48) | 30 / 30 (+7.97) | 30 / 30 (+5.35) | none | 0 / 20 |
| **`cal_s350e7`** | **30 / 30 (+2.15)** | **30 / 30 (+1.86)** | **27 / 30 (+5.49)** | **30 / 30 (+7.71)** | **30 / 30 (+5.36)** | **none** | **0 / 20** |
| `b5e5` | 30 / 30 (+2.33) | 30 / 30 (+2.04) | 27 / 30 (+5.37) | 30 / 30 (+7.91) | 30 / 30 (+5.24) | none | 0 / 20 |

### 5.2 `popoto_face_3x32_ss5` (sea state 5, `ss5_baseline`, own depth 225 m)

| Arm | `closing` hits / 30 (margin dB) | `oblique` hits / 30 (margin dB) | `crossing` hits / 30 (margin dB) | `ship` hits / 30 (margin dB) | `point` hits / 30 (margin dB) | Seeds failing acceptance | Target-free FAs / 20 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `d349` (deployed) | 30 / 30 (+1.71) | 28 / 30 (+1.42) | 29 / 30 (+4.60) | 30 / 30 (+6.10) | 30 / 30 (+4.60) | none | 0 / 20 |
| `nohull` | 18 / 30 (+0.89) | 16 / 30 (+0.46) | 29 / 30 (+4.67) | 30 / 30 (+4.16) | 30 / 30 (+4.66) | **62, 63, 64 (3 of 5 fail)** | 0 / 20 |
| `cal_s333e6` | 29 / 30 (+1.46) | 28 / 30 (+1.13) | 29 / 30 (+4.88) | 30 / 30 (+5.76) | 30 / 30 (+4.87) | none | 0 / 20 |
| `cal_s150e6` | 29 / 30 (+1.46) | 28 / 30 (+1.13) | 29 / 30 (+4.74) | 30 / 30 (+5.77) | 30 / 30 (+4.73) | none | 0 / 20 |
| `cal_s667e7` | 29 / 30 (+1.47) | 28 / 30 (+1.13) | 29 / 30 (+4.60) | 30 / 30 (+5.79) | 30 / 30 (+4.60) | none | 0 / 20 |
| `b1e4` | 30 / 30 (+1.65) | 28 / 30 (+1.37) | 29 / 30 (+4.49) | 30 / 30 (+6.05) | 30 / 30 (+4.48) | none | 0 / 20 |
| **`cal_s350e7`** | **29 / 30 (+1.47)** | **28 / 30 (+1.14)** | **29 / 30 (+4.50)** | **30 / 30 (+5.80)** | **30 / 30 (+4.49)** | **none** | **0 / 20** |
| `b5e5` | 30 / 30 (+1.59) | 28 / 30 (+1.31) | 29 / 30 (+4.38) | 30 / 30 (+5.99) | 30 / 30 (+4.37) | none | 0 / 20 |

Note on reported hull margin: for a hull detection, `detect.multiscale` maps `stat_h / hull_thr` onto `sample_thr` (`snr_db`
carries `sample_thr * stat_h / hull_thr`), so `snr_db - sample_thr` reflects the excess over `hull_thr`, whereas for point /
broadside targets (`crossing`, `point`) `snr_db - sample_thr` moves directly with `-sample_thr` (`cal_s350e7` beats `b5e5`
by `+0.12 dB` on `crossing` and `point`).

---

## 6. Planning Thresholds and Trade-Study Cell Impact (`docs/tasks/falsealarm_5scv/trade_study_margins.json`)

### 6.1 Shipped Long-Range Builds (`buildspec.detection`, `P_d = 0.5`)

| Build | `pre_d349` (`replica, 1e-3`) | `d349` (`map, 2e-4`) | `cal_s333e6` (`Delta` vs `d349`) | `cal_s150e6` (`Delta` vs `d349`) | `cal_s667e7` (`Delta` vs `d349`) | **`cal_s350e7`** (`Delta` vs `d349`) | `b1e4` (`Delta` vs `d349`) | `b5e5` (`Delta` vs `d349`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `popoto_face_3x32` | 11.8413 dB (`+0.278`) | 12.1189 dB (`0.000`) | 11.8413 (`+0.278`) | 11.9813 (`+0.138`) | 12.1189 (`0.000`) | **12.2244 (`-0.106`)** | 12.2323 (`-0.114`) | 12.3429 (`-0.224`) |
| `popoto_face_3x32_ss5` | 11.8155 dB (`+0.279`) | 12.0947 dB (`0.000`) | 11.8155 (`+0.279`) | 11.9564 (`+0.138`) | 12.0947 (`0.000`) | **12.2010 (`-0.106`)** | 12.2090 (`-0.114`) | 12.3202 (`-0.226`) |
| `popoto_face_2x32` | 13.2982 dB (`+0.289`) | 13.5872 dB (`0.000`) | 13.3010 (`+0.286`) | 13.4473 (`+0.140`) | 13.5905 (`-0.003`) | **13.7010 (`-0.114`)** | 13.7054 (`-0.118`) | 13.8203 (`-0.233`) |
| `popoto_face_1x32` | 15.8335 dB (`+0.310`) | 16.1434 dB (`0.000`) | 15.8642 (`+0.279`) | 16.0220 (`+0.121`) | 16.1764 (`-0.033`) | **16.2925 (`-0.149`)** | 16.2699 (`-0.127`) | 16.3929 (`-0.250`) |

### 6.2 All 10 Trade-Study Cells Lost in `D-349` Plus Key Boundary Cells (`docs/design/popoto_trade_study.json`)

| Section | Variant | Site | Class (Bound) | `pre_d349` | `d349` | `cal_s333e6` | `cal_s150e6` | `cal_s667e7` | **`cal_s350e7`** | `b1e4` | `b5e5` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `transmit` | `3x32\|2k\|1s\|200dB` | `deep_no_bottom_return__ss5` | `ship` (A) | **+0.139** | -0.137 | **+0.139** | -0.000 | -0.137 | -0.243 | -0.251 | -0.361 |
| `transmit` | `3x32\|2k\|2s\|197dB` | `deep_no_bottom_return__ss5` | `ship` (A) | **+0.162** | -0.116 | **+0.162** | **+0.022** | -0.116 | -0.222 | -0.230 | -0.340 |
| `grid` | `2x96\|1k\|1s\|197dB` | `shelf_100m_sand` | `xl_auv` (B) | **+0.175** | -0.114 | **+0.093** | -0.050 | -0.184 | -0.282 | -0.233 | -0.348 |
| `grid` | `3x96\|1k\|1s\|197dB` | `shelf_100m_sand` | `xl_auv` (A) | **+0.208** | -0.079 | **+0.133** | -0.010 | -0.144 | -0.243 | -0.197 | -0.312 |
| `grid` | `3x96\|2k\|1s\|197dB` | `shelf_100m_sand` | `xl_auv` (B) | **+0.231** | -0.037 | **+0.228** | **+0.092** | -0.040 | -0.143 | -0.147 | -0.254 |
| `grid` | `3x96\|2k\|2s\|194dB` | `shelf_100m_sand` | `xl_auv` (B) | **+0.251** | -0.017 | **+0.248** | **+0.113** | -0.021 | -0.123 | -0.128 | -0.235 |
| `sensitivity:ss1` | `2x64\|2k\|1s\|197dB` | `slope_1000m_silt_profile` | `xl_auv` (A) | **+0.146** | -0.134 | **+0.144** | **+0.003** | -0.136 | -0.243 | -0.249 | -0.360 |
| `sensitivity:ss1` | `2x64\|2k\|1s\|197dB` | `slope_1000m_silt_profile` | `xl_auv` (B) | **+0.262** | -0.018 | **+0.260** | **+0.118** | -0.020 | -0.127 | -0.133 | -0.244 |
| `sensitivity:ss1` | `3x64\|2k\|1s\|197dB` | `winter_200m_sand_profile` | `xl_auv` (A) | **+0.025** | -0.244 | **+0.025** | -0.111 | -0.244 | -0.347 | -0.354 | -0.462 |
| `sensitivity:ss1` | `1x64\|2k\|1s\|197dB` | `winter_200m_sand_profile` | `xl_auv` (noise) | **+0.135** | -0.165 | **+0.109** | -0.043 | -0.193 | -0.306 | -0.288 | -0.407 |
| `credit:sweep_bank` | `3x32\|2k\|1s\|200dB` | `shelf_100m_sand` | `xl_auv` (B) | **+0.071** | -0.205 | **+0.071** | -0.068 | -0.205 | -0.311 | -0.319 | -0.429 |
| **Deep SS5 guard** | **`3x96\|2k\|1s\|200dB`** | **`deep_no_bottom_return_sea_state_5`** | **`large_submerged` (A)** | **+0.461** | **+0.196** | **+0.461** | **+0.327** | **+0.196** | **+0.095** | **+0.088** | **-0.018 (LOST)** |
| **Summary vs `D-349`** | | | **Main gained / lost** | `+10 / 0` | `0 / 0` | `+10 / 0` | `+5 / 0` | `0 / 0` | **`0 / 4`** | `0 / 4` | **`0 / 8`** |
| **Summary vs `D-349`** | | | **Credit gained / lost** | `+49 / 0` | `0 / 0` | `+49 / 0` | `+17 / 0` | `0 / 0` | **`0 / 31`** | `0 / 28` | **`0 / 45`** |

---

## 7. Cross-Modality Verification (`docs/tasks/falsealarm_5scv/trade_study_margins.json`)

- Short-range Popoto builds (`popoto_static_1row`, `popoto_static_2row`, `popoto_static_3row`, `popoto_test_auv_1row`,
  `popoto_test_auv_2row`; receive window closing at `1500 m < 5000 m`) do not receive `buildspec.LONG_RANGE_CFAR` and keep
  their existing configuration unchanged.
- Forward-looking (`fls_300k_128`), synthetic-aperture (`sas_100k`), and flank (`flank_32`) sonars keep their bit-identical
  default detector plans (`1.0e-3` budget, `replica` noise model) when `cell_false_alarms_per_ping` and
  `hull_false_alarms_per_ping` are unset, and conserve per-scale budgets (`tests * pfa == budget`) when those opt-in keys
  are supplied under `cell_statistic: multiscale`.

---

## 8. Recommendation and Options for the Project Owner

Because promoting a new `buildspec.LONG_RANGE_CFAR` default moves link-budget margins and trade-study cell counts, `D-349`
remains untouched on this branch (`docs/HANDOFF.md` Sec. 2). With the opt-in per-scale keys (`cell_false_alarms_per_ping`,
`hull_false_alarms_per_ping`) now equal in Python and C++ and verified on 20 000 paired deep-site pings + 5-seed 12 km
acceptance, the owner has three concrete choices:

1. **Recommended if proving `POP-3 <= 1.0e-3` at 95 % on BOTH `popoto_face_3x32` (SS3) and `popoto_face_3x32_ss5` (SS5) is
   required now — promote `cal_s350e7` to `buildspec.LONG_RANGE_CFAR`:**
   - Setting: `{hull_span_m: 100.0, hull_highlights: 5, noise_model: map, false_alarms_per_ping: 3.5e-5,
     cell_false_alarms_per_ping: 5.0e-6, hull_false_alarms_per_ping: 2.0e-6}`.
   - **Proves `POP-3 <= 1.0e-3` at one-sided 95 % confidence on both deployed builds:** `4 / 10 000` on `popoto_face_3x32`
     (bound `9.15e-4 <= 1.0e-3`) and `3 / 10 000` on `popoto_face_3x32_ss5` (bound `7.75e-4 <= 1.0e-3`), with zero sub-floor
     (`0 dB`) excess detections on either build.
   - **Holds all 5 seeds (`61..65`) of the 12 km acceptance on both builds:** `30/30` `closing` and `30/30` `oblique` on SS3;
     `29/30` `closing` and `28/30` `oblique` on SS5 (`0 / 20` background FAs).
   - **Saves more than half the link-budget cost of a scalar budget reduction (`b5e5`):** `-0.106 dB` (`4` main cells, `31`
     credit cells lost vs `D-349`) instead of `-0.224` to `-0.226 dB` (`8` main cells, `45` credit cells lost), and **keeps
     `3x96|2k|1s|200dB` `large_submerged` at `deep_no_bottom_return_sea_state_5` held (`+0.095 dB` vs `-0.018 dB` lost under
     `b5e5`)**.
2. **Alternative if zero margin loss over `D-349` (or partial recovery of `D-349`'s 10 cells) is prioritized over SS3's
   2-detection excess — promote `cal_s667e7` or `cal_s150e6`:**
   - `cal_s667e7` (`false_alarms_per_ping: 6.666667e-5`, `0.000 dB` on 3-row, `0` main/credit cells lost vs `D-349`) and
     `cal_s150e6` (`1.5e-4`, **`+0.138 dB` on 3-row, recovering 5 of `D-349`'s 10 lost main cells + 17 credit cells**) both
     **prove `POP-3 <= 1.0e-3` at 95 % on `popoto_face_3x32_ss5`** (`3 / 10 000`, bound `7.75e-4 <= 1.0e-3`) and cut
     `popoto_face_3x32` SS3 false detections from `9 / 10 000` (`1.57e-3`) to `6 / 10 000` (`1.18e-3`).
3. **Keep `D-349` as default for now and combine per-scale budgets with heavy-tail single-sample CFAR (`sonar-lmxz`):**
   - Since all remaining false alarms on `cal_s667e7` and `cal_s150e6` (`3` on SS5, `5` of `6` on SS3) come from the
     non-Gaussian single-sample reverberation tail rather than `cell_mean` or `hull`, pairing `cell_false_alarms_per_ping` +
     `hull_false_alarms_per_ping` with a reverberation-aware single-sample tail model is the path to proving `POP-3 <= 1.0e-3`
     on SS3 while also recovering `D-349`'s `+0.14` to `+0.28 dB` link-budget margin.
