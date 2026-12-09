# Rain noise: Ma, Nystuen and Lien (2005), extracted for the simulator

**[MNL05]** B. B. Ma, J. A. Nystuen and R.-C. Lien, "Prediction of underwater sound levels from rain and wind",
J. Acoust. Soc. Am. 117 (6), 3555-3565 (June 2005), doi:10.1121/1.1910283 (pages and DOI as printed on p. 3555).
Supplied by the owner (2026-12-08); not in the repository; read on the page images, all 11 pages. Work package
`sonar-z25q`; code `python/gpusonar/sim/noise.py` (`ma_rain_spectrum_db`, `with_rain`), the scenario key
`receiver.ambient_noise.rain_rate_mm_hr` (`sim/simulator.py` `_noise_spectrum`); tests
`tests/python/test_rain_noise.py`, `tests/python/test_new_physics_examples.py`.

Status words as in `docs/REFERENCES.md`: **confirmed** = read on the page image; **ours** = our reading or computation;
**read from figure** = a value read off a printed curve (none is used in the code).

## 0. What is wrong, missing or risky (read first)

1. **One cell of Table IV looks misprinted.** 50-70 mm/h at 6-8 m/s (log A 2.4050, log lc -0.2254, hc 1.3341, lslope
   1.1233, hslope -1.4518) gives 52.9 dB at 10 kHz, 17.0 dB below eqs. (6)-(8) at the bin's equivalent rate and below
   every other wind row of the bin (69.0-70.5 dB); Fig. 11's 6-8 m/s panel shows about 69 dB there (read from figure);
   its hslope repeats the 30-50 mm/h cell beside it. Used as printed, with `RainNoiseSuspectWarning` (ours).
2. **"Equivalent rainfall rates" are our reading.** Sec. V.E: "In order to match the predicted sound levels at 10 kHz,
   discrete equivalent rainfall rates are used. The equivalent rainfall rate for each discrete rainfall rate bin is
   estimated by Eq. (5) for the frequency band 1-10 kHz (Table V)." We evaluate eqs. (6)-(8) at the Table V rate of the
   bin below 10 kHz (default `equivalent_rate=True`). With it the two bands meet at 10 kHz within 1.9 dB in every cell
   but item 1 (ours), which supports the reading; the conclusion (Sec. VII) calls 1-10 kHz "a continuous function",
   which is eqs. (6)-(8) at R itself (`equivalent_rate=False`).
3. **The log in Table IV is base 10 (ours).** Table IV prints "Log(A)" and "Log(lc)". Base 10 gives 45-75 dB, the
   levels of Figs. 10-11; base e gives single digits. All other logs of the paper are base 10 (eq. (5) "dBR =
   10 log10(R)").
4. **Gaps the paper leaves:** rain below 2 mm/h is "not modeled" (Sec. VII, limitation 3), above 200 mm/h not fitted;
   wind above 14 m/s outside the model and Table IV's rows stop at 10-12 m/s; Table IV prints "..." for 2-5 mm/h at
   10-12 m/s. We raise `ValueError` in all of these (nothing extrapolated). Outside 1-50 kHz no rain is added
   (`RainNoiseBandWarning`): an FLS at 120 kHz hears none of it from this model.
5. **Tropical-Pacific fit.** ITCZ data (8-12 N, 95 W), tested at 0 N, 165 E; ARG hydrophones at 20-98 m (Table II).
   Other oceans and depths are not validated by the paper.
6. **Wind with rain:** the paper's own wind term is eqs. (2)-(4) (Vagle et al. 1990 at 8 kHz, -15.7 dB/decade); the tree
   keeps its Wenz fit (Coates 1990) as the wind term and adds the rain term to it by eq. (11). At 5 m/s, 5 kHz the two
   wind terms differ (Wenz 51.5 dB; eqs. (3)-(4) give 44.4 dB at 8 kHz and 47.6 dB at 5 kHz: ours), so "rain +
   wind" here is not exactly the paper's total; `ma_wind_db` gives eqs. (3)-(4) for comparison. The paper also adds a
   28 dB floor below 2 m/s wind (the instrument's limit, Sec. V.E): not added.

## 1. What was read

| Pages | Content | Read |
|---|---|---|
| 3555-3556 | abstract (1-50 kHz, 2-200 mm/h, 2-14 m/s); Sec. II physics, eq. (1) bubble resonance; Table I drop sizes | page images |
| 3557-3558 | Sec. III data (ARGs, Table II deployments); Figs. 1-3 summary and binned spectra; Sec. IV.A wind influence on drizzle | page images |
| 3559-3560 | Figs. 4-8; Secs. IV.B-C; Sec. V intro; eq. (2) (Vagle); Fig. 8 slope against rain rate | page images |
| 3561 | eqs. (3)-(4) wind-only; Sec. V.B eqs. (5)-(8) rain 1-10 kHz, "valid for rainfall rates from 2 to 200 mm/h in the frequency band 1-10 kHz"; Table III (eq. (9)) | page image |
| 3562 | Table IV (a)-(e), eq. (10)'s five coefficients by rain bin (2-5 ... 100-200 mm/h) and wind row (0-2 ... 10-12 m/s); Sec. V.C eq. (9) | page image |
| 3563 | Fig. 11; eq. (10) and f0 = 15.5 kHz; Sec. V.D; Sec. V.E eq. (11) power summation; the 28 dB floor | page image |
| 3564-3565 | Table V equivalent rates; Sec. VI comparison with observations (Figs. 12-13); Sec. VII limitations; references | page images |

## 2. The relations as implemented (f in kHz, R in mm/h, U in m/s, levels dB re 1 uPa^2/Hz)

| Band | Relation (equation, page) | Coefficients |
|---|---|---|
| 1-10 kHz | SPL = [log f - log 5] slope_rain + SPL_5kHz, eq. (6); SPL_5kHz = 15.4 log R + 42.4, eq. (7); slope_rain = 8.33 log R - 14.3, eq. (8), p. 3561 | as printed |
| 10-50 kHz | SPL = A / ([1 + lc (f/f0)^lslope] [1 + hc (f/f0)^hslope]), eq. (10), p. 3563, f0 = 15.5 kHz | Table IV, p. 3562, all 47 printed cells (`MA2005_TABLE_IV`) |
| combination | SPL_w,r = 10 log10(10^(SPL_wind/10) + 10^(SPL_rain/10)), eq. (11), p. 3563 | the tree's Wenz term as SPL_wind |
| equivalent rates | one per bin: 3.096, 7.210, 13.480, 24.259, 38.801, 59.560, 79.344, 126.086 mm/h, Table V, p. 3564 | as printed |
| wind only (comparison) | SPL = slope_wind [log f - log 8] + SPL_8kHz, eq. (3); slope -15.7 dB/decade; SPL_8kHz = 20 log(53.91 U - 104.5), eq. (4) | `ma_wind_db`, not used by the simulator |

Bins: rain [2, 5), [5, 10), ..., [70, 100), [100, 200]; wind [0, 2), ..., [8, 10), [10, 12] (ours: the lower edge
belongs to the bin; the paper prints ranges only).

## 3. Checks

| Check | Expected (source) | Got (ours) | Tolerance |
|---|---|---|---|
| eq. (7) inverse of eq. (5), eq. (8) slope per decade, eq. (4) inverse of eq. (2), -15.7 dB/decade | algebra of the printed equations | exact | 1e-12 |
| eq. (10) at f0 for two Table IV cells typed again | A / ((1 + lc)(1 + hc)) | exact | 1e-12 |
| the bands meet at 10 kHz (all cells but item 0.1) | Sec. V.E's purpose for Table V | worst 1.9 dB | 2.5 dB |
| monotonic in R, 1-10 kHz; 10-20 kHz above 10 mm/h | Secs. IV, V.D | yes; yes except the 6-8 m/s row (item 0.1) | sign |
| rain 0, absent or null: spectrum and record bit-identical | opt-in | equal | bits |
| record noise spectrum level, flank_rain_25mmh without target, 1.6-8.4 kHz, both engines | the model | worst 0.110 dB (both engines) | 0.4 dB |
| SNR drop against noise rise in the pulse band, 25 and 100 mm/h | equal | 12.55 / 12.41 dB, 23.27 / 23.18 dB | 1 dB |

## 4. Not used

- Eq. (9) with Table III (light rain to 25 kHz): read; superseded by eq. (10), whose Table IV has the same two bins
  and is the paper's fit above 25 kHz (Sec. V.C). Not implemented.
- Fig. 6's three fitted slopes (-16.17, -15.85, -15.09 dB/decade): read; the model uses the printed -15.7.
- Every level read off a figure: none enters the code (item 0.1 uses Fig. 11 only to flag the cell).
