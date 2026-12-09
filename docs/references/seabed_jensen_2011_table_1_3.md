# Shelf and slope bottom types: Jensen, Kuperman, Porter and Schmidt (2011), Table 1.3

**[JKPS]** F. B. Jensen, W. A. Kuperman, M. B. Porter and H. Schmidt, *Computational Ocean Acoustics*, 2nd ed.,
Springer (2011), Table 1.3 "Geoacoustic properties of continental shelf and slope environments". Read on a photograph
of the table supplied by the owner (2026-12-08); not in the repository. The photograph shows the table and its
footnotes only: **the page number and the text around it (what z~ is, where the values come from) were not seen.**
Work package `sonar-z25q`; rows `jensen_2011_*` of `configs/sediments.yaml`; tests
`tests/python/test_jensen_seabed_rows.py`, `tests/python/test_new_physics_examples.py`.

## 0. What is wrong, missing or risky (read first)

1. **The low-shear rows reflect weakly at middle angles, as the physics says.** Chalk (c_s 1000 m/s) and limestone
   (1500 m/s) have shear no faster than the water: the shear wave takes energy at every angle. Per bounce, chalk loses
   12.5 dB at 20 deg and 16.0 dB at 30 deg, limestone 10.9 and 10.0 dB, where each as a fluid would lose under 0.05 dB
   (ours: J&R (9.34)-(9.40) in `bottom.reflection`, held to a closed form written independently and to BOUNCE). A
   "harder bed reflects more" intuition is wrong for these rows below their compressional critical angles.
2. **Four rows carry no shear.** Clay prints c_s "< 100" m/s (a bound) and silt, sand, gravel print footnotes
   c_s = 80, 110, 180 z~^0.3 m/s (depth dependent). The table machinery holds one constant shear speed per row, so
   these four are fluid rows and the shear is recorded in their notes only. What z~ is (depth below the sea floor in
   metres, by the form) is not on the photograph: `unconfirmed`.
3. **The tree's own rows disagree with the table** (not edited; `test_catalogue_names_and_the_rows_left_alone`):

   | Name | Tree row | rho, c_p/c_w (tree) | rho, c_p/c_w (Table 1.3) |
   |---|---|---|---|
   | clay | `clay` (APL via UnderwaterAcoustics.jl) | 1.145, 0.980 | 1.5, 1.00 |
   | silt | `medium_silt` | 1.149, 0.988 | 1.7, 1.05 |
   | sand | `medium_sand` (arXiv:1809.08459) | 1.845, 1.178 | 1.9, 1.1 |
   | gravel | `sandy_gravel` | 2.492, 1.337 | 2.0, 1.2 |
   | basalt | `crust1_oceanic_basalt` (CRUST1.0) | 2.55, 3.333 (5000 m/s), shear 2500 | 2.7, 3.5 (5250 m/s), shear 2500 |

   The catalogue names `clay`, `silt`, `sand`, `gravel`, `basalt` keep the tree's rows; the Table 1.3 values are the
   `jensen_2011_*` rows beside them.
4. **The illustrative bottoms of two environments are Table 1.3's rows.** `configs/environments/coastal_12c_sand.yaml`
   (1650 m/s, 1.9, 0.8 dB/wavelength, "typical textbook values ... not measurements") is the Sand row and
   `flank_env_gravel_30m` (1800 m/s, 2.0, 0.6) the Gravel row, number for number (ours: compared). They now have a
   source; their comments were not changed (follow-up).

## 1. The table (as read)

Columns: porosity p (%), rho_b/rho_w, c_p/c_w, c_p (m/s), c_s (m/s), alpha_p (dB/lambda_p), alpha_s (dB/lambda_s);
footnotes c_w = 1500 m/s, rho_w = 1000 kg/m3, c_s(1) = 80 z~^0.3, c_s(2) = 110 z~^0.3, c_s(3) = 180 z~^0.3.

| Bottom type | p | rho_b/rho_w | c_p/c_w | c_p | c_s | alpha_p | alpha_s |
|---|---|---|---|---|---|---|---|
| Clay | 70 | 1.5 | 1.00 | 1500 | < 100 | 0.2 | 1.0 |
| Silt | 55 | 1.7 | 1.05 | 1575 | c_s(1) | 1.0 | 1.5 |
| Sand | 45 | 1.9 | 1.1 | 1650 | c_s(2) | 0.8 | 2.5 |
| Gravel | 35 | 2.0 | 1.2 | 1800 | c_s(3) | 0.6 | 1.5 |
| Moraine | 25 | 2.1 | 1.3 | 1950 | 600 | 0.4 | 1.0 |
| Chalk | - | 2.2 | 1.6 | 2400 | 1000 | 0.2 | 0.5 |
| Limestone | - | 2.4 | 2.0 | 3000 | 1500 | 0.1 | 0.2 |
| Basalt | - | 2.7 | 3.5 | 5250 | 2500 | 0.1 | 0.2 |

The orchestrator's transcription of the photograph was checked against it value by value: they agree.

## 2. How the rows are stored (configs/sediments.yaml)

`reflection: {density = ratio x 1000, sound_speed = c_p, delta, water_density 1000, water_sound_speed 1500,
[shear_speed = c_s, shear_delta]}`, `reflection_only: true`, `status: confirmed`. The loss parameter is the tree's
(J&R (9.23)): delta = alpha / (40 pi / ln 10), alpha in dB per wavelength (ours: the conversion as the CRUST1.0 rows
make it): 0.1 -> 0.0018323, 0.2 -> 0.0036647, 0.4 -> 0.0073294, 0.5 -> 0.0091617, 0.6 -> 0.0109940, 0.8 -> 0.0146587,
1.0 -> 0.0183234. Porosity is not stored (nothing reads it).

## 3. Checks (worst first in the package report)

| Check | Expected | Tolerance |
|---|---|---|
| stored values against the table typed again in the test | equal | 1e-12 (ratios), 5e-6 dB/lambda |
| `bottom.reflection`, `propagation.rayleigh_reflection`, `core.sim_rayleigh_reflection` against a closed form (impedances, written in the test), 0.05-90 deg, all eight rows and three tree rows | equal | 1e-10 |
| critical angles of lossless versions: acos(c_w/c_p); total reflection below it for fluid rows and basalt (shear critical 53.13 deg); |R| < 1 everywhere for shear <= c_w | as stated | 1e-9 |
| BOUNCE (Acoustics Toolbox, separate process, `GPUSONAR_KRAKEN_DIR`), 1 kHz, 1-89 deg, AT's attenuation convention matched | equal | 1e-4 complex |
| the same with the row's speeds as they are (the two conventions differ by O(delta^2)) | ||R| difference| < 2e-3 (rock: < 3e-2) | measured 1.7e-3 / 2.8e-2 |
| one-element record over each row, both engines: direct-direct, direct-bottom and bottom-bottom matched-filter peaks against the sonar equation with |R| | equal | 0.05 dB |
| Flank scene over four beds: bottom-echo differences between beds against 20 log10 |R R| | equal | 0.3 dB |
