# Hydrophone & Transducer Array Layouts, Wiring, and 3-D Beam Patterns

**Status first (`docs/STATUS.md`, `docs/handoff/HARDWARE.md`):** Nothing described here is built, and nothing has run on a vehicle, capture board, hydrophone, or projector. Every coordinate, element count, pitch, frequency band, beamwidth, projector offset, board channel map, and overload figure in this document and its figures is computed programmatically from `configs/sonars/*.yaml` (`gpusonar.sonar.SonarModel.load`) and `configs/builds/*.yaml` (`gpusonar.buildspec.describe_shipped`) by `tools/hydrophone_layout_diagrams.py` and `tools/build_diagrams.py`.

Source status words follow `docs/REFERENCES.md`: **confirmed** (stated by the owner or read directly in the primary source, e.g. `32` hydrophones per row, `9 m x 2 m` vertical vehicle face, `500 m` maximum operating depth, and the `64`-channel `50 MSPS` converter in the ultrasound reference source), **via secondary** (quoted by `docs/plan/GPU-FLS-Phased-Plan.pdf` from the Popoto PMM6081 interface document or published Kraken MINSAS sheets), **ours** (derived design choices and software contracts), and **unconfirmed** (typed assumptions in config carrying `unconfirmed:` flags). For an intuitive first-principles guide to 3-D beams, sidelobes/grating lobes, Vernier elevation, sound-speed refraction, convergence zones, and HFM Doppler, see [POPOTO_PHYSICS_PRIMER.md](POPOTO_PHYSICS_PRIMER.md).

## 1. What Is At Risk in the Array & Front-End Designs

- **Two array options for the vehicle face (`D-322`, `sonar-qr88`; ours):** the **default** stays `popoto_face_3x32` (`3 x 32` at `0.15 m`, `96` channels on `12` boards); the **alternate** is the `popoto_face_3x40` family (`_2ring`, `_4ring`, `_8k`, `_ss5`: `3 x 40` at `0.09 m`, `3.6 m` rows, `120` channels on `15` boards), documented and tested beside it (the owner, 2026-12-03: "leave both options documented and tested so we dont have to run again"). Measured at 12 km (`docs/tasks/FACE_3X40_STUDY.md`, `docs/tasks/face3x40_deep12_eval.json`): one ring at `197 dB` does not hold the resolved hulls on the 3 x 40; two or four rings do. Its pitch is free of grating lobes up to `8 kHz`; the 3 x 32's is not above `6 kHz` (next item).
- **Projector (`D-320`, `D-321`; via secondary sheet, unconfirmed level):** `Neptune T170` free-flooded ring; one ring on the baseline builds, a vertical stack of two on the sea-state-5 alternates and the `_2ring` build, `4 x Neptune T170 (vertical stack)` on `popoto_face_3x40_4ring`. On the face builds it sits at the bottom centre of the face, `[0, 0, 1]` m (the owner's statement; the exact offset is unconfirmed).
- **Azimuth grating lobe at the top of the band (`sonar-68e`, `S-31`; ours):** On the `long_4p8m` row module (`32` hydrophones at `d = 0.15 m`, `4.65 m` center-to-center span), `d = 0.50 lambda` at `5 kHz` (`c = 1500 m/s`) but `d = 0.60 lambda` at `6 kHz` (`lambda_min = 0.25 m`). Narrowband steering is free of grating lobes only within `+-41.8 deg` of starboard broadside at `6 kHz`, whereas the shipped deployment files steer `[-60.0, +60.0] deg`.
- **Direct-path overload from the projector (`S-4`, `VA-7`; ours, point source):** On the staged Popoto builds and the 3 x 40 alternates (`197 / 203 / 210 dB` rms), direct sound at the nearest hydrophone (`0.25 m` to `1.00 m`) exceeds the PMM6081's `37 mVpp` (`173.3 dB re 1 uPa` at `-208 dB re 1 V/uPa`) input full scale by `+26.7 dB` to `+51.6 dB` (`all` channels overloaded during transmit; the default 3 x 32 face `+38.3 dB` at `0.26 m`, `docs/design/direct_sound_study.json`). A point source overstates this for a vertical-axis ring below the rows by an amount not on record. Input damage limits, overload recovery time and preamp protection are open hardware questions (`docs/handoff/HARDWARE.md`).
- **4–6 kHz receive band and 12-board free-running clock batching (`S-2`, `S-3`, `VA-6`; unconfirmed):** The plan quotes PMM6081 inputs for `10–100 kHz` (`via secondary`), while the long-range builds operate at `4–6 kHz` and batch `4`, `8`, or `12` boards (`15` on the 3 x 40 alternate) (`8.33 us` within-row tolerance; `0.87 us` between-row tolerance for `0.05 deg` elevation at `1.50 m` outer baseline).
- **Cross-bow FLS `look` convention (`D-257`, `sonar-tpex`; ours):** In `LiveChain`, `look: starboard` rotates the array's own horizontal `span` vector clockwise by `90 deg` (`(-span_y, span_x)`). For an along-hull flank array (`span = +x`), that points `+y` (starboard); for an athwartships cross-bow FLS (`span = +y`), `(-span_y, span_x) = (-1, 0)` points **`-x` (astern)**. All FLS deployment configs therefore require `chain.look: boresight`.

## 2. Coordinate Frames, Array Layouts, and Element Directivity

All element positions (`SonarModel.positions`, record `geometry/rx_lever_arm`) and projector offsets (`transmit.lever_arm`, record `geometry/tx_lever_arm`) are expressed in metres in the **vehicle/platform body-NED frame** (`docs/RECORD_FORMAT.md`):
- **`+x`:** forward (aft-to-bow along the hull or rail).
- **`+y`:** starboard (port-to-starboard athwartships).
- **`+z`:** down towards the seabed (**up is `-z`**; in `stacked_lines`, each row's `up` height maps to `z_NED = -up`).
- **Separable aperture directivity (`libs/core/include/sonar/core/directivity.hpp`):** Shared identically by echo synthesis and backprojection. Given element or projector boresight `b`, `element_axes(b)` constructs orthonormal `(b, az, el)` and evaluates:
  `D(dir) = sinc(0.886 * (f / f_c) * (dir . az) / bw_az) * sinc(0.886 * (f / f_c) * (dir . el) / bw_el)` for `dir . b > 0` (`0` in the back hemisphere when directional; `1` over `4 pi` when both `bw_az` and `bw_el` are `NaN` / omnidirectional).

## 3. Master Comparison of All Base Sonars in `configs/sonars/`

There are **51** YAML files under `configs/sonars/`: **39** base sonar configurations and **12** `*_clocks.yaml` board-clock rehearsal variants.

![Overview of all base sonar configurations](layouts/overview_all_sonars.png)

| Sonar | Mode | Hyd (Ch) | Rows | Pitch `d` (`d/λ_top`) | Span `W x H` | Band (`f_c`) | WF, Pulse | Az x El `-3 dB` | Alias-Free | TX Lever Arm (m) | SL (RMS) | ADC (`fs`, bits) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `l12_5d` | `fls` | 128 | 1 | 0.30 mm (`1.27`) | 38.1 mm | 3.75–6.25 MHz (5.00 MHz) | GAUSSIAN, 0.002 ms | 0.39° x 3.8° | 0° (gated) | `[0, 0, 0]` | uncal. | 50 MHz, 12b |
| `p4_2v` | `fls` | 64 | 1 | 0.30 mm (`0.76`) | 18.9 mm | 1.71–3.73 MHz (2.72 MHz) | GAUSSIAN, 0.003 ms | 1.44° x 2.0° | ±18.9° | `[0, 0, 0]` | uncal. | 50 MHz, 12b |
| `fls_750k` | `fls` | 64 | 1 | 1.00 mm (`0.57`) | 63.0 mm | 650–850 kHz (750 kHz) | LFM, 0.5 ms | 1.59° x 10.2° | ±49.9° | `[0, 0, 0.03]` | uncal. | 3 MHz, 12b |
| `fls_400k` | `fls` | 256 | 1 | 1.75 mm (`0.50`) | 0.45 m | 370–430 kHz (400 kHz) | LFM, 2 ms | 0.42° x 20.0° | ±83.4° | `[0, 0, 0.06]` | 210 dB | 2 MHz, 16b |
| `fls_330k` | `fls` | 128 | 1 | 2.20 mm (`0.51`) | 0.28 m | 315–345 kHz (330 kHz) | LFM, 10 ms | 0.82° x 5.0° | ±77.5° | `[0, 0, 0.1]` | 210 dB | 1.5 MHz, 16b |
| `fls_330k_3d` | `fls` | 1024 | 16 | 2.20 mm (`0.51`) | 0.14 m x 33.0 mm | 310–350 kHz (330 kHz) | LFM, 2 ms | 1.64° x 6.6° | ±71.5° | `[0, 0, 0.05]` | 210 dB | 1.5 MHz, 16b |
| `fls_300k` | `fls` | 128 | 1 | 2.50 mm (`0.55`) | 0.32 m | 270–330 kHz (300 kHz) | LFM, 1 ms | 0.79° x 12.7° | ±54.9° | `[0, 0, 0.05]` | uncal. | 1.25 MHz, 16b |
| `fls_170k` | `fls` | 128 | 1 | 4.20 mm (`0.50`) | 0.53 m | 160–180 kHz (170 kHz) | LFM, 20 ms | 0.83° x 5.0° | ±79.8° | `[0, 0, 0.1]` | 210 dB | 750 kHz, 16b |
| `fls_120k` | `fls` | 128 | 1 | 6.00 mm (`0.52`) | 0.76 m | 110–130 kHz (120 kHz) | LFM, 10 ms | 0.83° x 20.0° | ±67.4° | `[0, 0, 0.1]` | 210 dB | 500 kHz, 16b |
| `fls_120k_cross` | `fls` | 128 | 1 | 6.00 mm (`0.52`) | 0.76 m | 110–130 kHz (120 kHz) | LFM, 10 ms | 0.83° x 20.0° | ±67.4° | `[0, 0, 0.1]` | 210 dB | 500 kHz, 16b |
| `fls_170k_cross` | `fls` | 128 | 1 | 4.20 mm (`0.50`) | 0.53 m | 160–180 kHz (170 kHz) | LFM, 20 ms | 0.83° x 5.0° | ±79.8° | `[0, 0, 0.1]` | 210 dB | 750 kHz, 16b |
| `fls_300k_cross` | `fls` | 128 | 1 | 2.50 mm (`0.55`) | 0.32 m | 270–330 kHz (300 kHz) | LFM, 1 ms | 0.79° x 12.7° | ±54.9° | `[0, 0, 0.05]` | uncal. | 1.25 MHz, 16b |
| `fls_330k_cross` | `fls` | 128 | 1 | 2.20 mm (`0.51`) | 0.28 m | 315–345 kHz (330 kHz) | LFM, 10 ms | 0.82° x 5.0° | ±77.5° | `[0, 0, 0.1]` | 210 dB | 1.5 MHz, 16b |
| `fls_400k_cross` | `fls` | 256 | 1 | 1.75 mm (`0.50`) | 0.45 m | 370–430 kHz (400 kHz) | LFM, 2 ms | 0.42° x 20.0° | ±83.4° | `[0, 0, 0.06]` | 210 dB | 2 MHz, 16b |
| `fls_750k_cross` | `fls` | 64 | 1 | 1.00 mm (`0.57`) | 63.0 mm | 650–850 kHz (750 kHz) | LFM, 0.5 ms | 1.59° x 10.2° | ±49.9° | `[0, 0, 0.03]` | uncal. | 3 MHz, 12b |
| `sas_rail` | `sas` | 64 | 1 | 0.30 mm (`0.76`) | 18.9 mm | 1.71–3.73 MHz (2.72 MHz) | GAUSSIAN, 0.003 ms | 1.44° x 2.0° | ±18.9° | `[0, 0, 0]` | uncal. | 50 MHz, 12b |
| `sas_uhf_600k` | `sas` | 96 | 1 | 11.3 mm (`4.91`) | 1.08 m | 550–650 kHz (600 kHz) | LFM, 4 ms | 0.12° x 15.9° | 0° (gated) | `[0, 0, 0]` | 214 dB | 2.5 MHz, 16b |
| `sas_minsas120` | `sas` | 48 | 1 | 22.7 mm (`5.29`) | 1.07 m | 310–350 kHz (330 kHz) | LFM, 5 ms | 0.21° x 19.2° | 0° (gated) | `[0, 0, 0]` | 215 dB | 1.5 MHz, 16b |
| `sas_auv` | `sas` | 16 | 1 | 40.0 mm (`5.87`) | 0.60 m | 180–220 kHz (200 kHz) | LFM, 2 ms | 0.59° x 12.7° | 0° (gated) | `[0, 0, 0]` | uncal. | 1 MHz, 16b |
| `subbottom` | `sas` | 4 | 1 | 50.0 mm (`1.00`) | 0.15 m | 10–30 kHz (20 kHz) | GAUSSIAN, 0.3 ms | 19.04° x omni | 0° (gated) | `[0, 0, 0]` | uncal. | 100 kHz, 16b |
| `popoto_8` | `flank` | 8 | 1 | 27.0 mm (`0.63`) | 0.19 m | 20–35 kHz (27.5 kHz) | LFM, 0.5 s | 12.82° x omni | ±36.0° | `[0, 0, 0.3]` | 190 dB | 102.4 kHz, 24b |
| `popoto_array` | `flank` | 8 | 1 | 27.0 mm (`0.63`) | 0.19 m | 20–35 kHz (27.5 kHz) | LFM, 0.5 s | 12.82° x omni | ±36.0° | `[0, 0, 0.3]` | 190 dB | 102.4 kHz, 24b |
| `popoto_8_low` | `flank` | 8 | 1 | sparse >=0.10 m (`0.67`) | 3.00 m | 6–10 kHz (8 kHz) | LFM, 0.5 s | 3.17° x omni | ±30.0° | `[0, 0, 1]` | 175 dB | 102.4 kHz, 24b |
| `popoto_4x7` | `flank` | 28 (32) | 1 | 0.11 m (`2.59`) | 3.00 m | 20–35 kHz (27.5 kHz) | LFM, 0.5 s | 0.89° x omni | 0° (gated) | `[0, 0, 0.3]` | 190 dB | 102.4 kHz, 24b |
| `popoto_4x8` | `flank` | 32 | 1 | 94.0 mm (`2.19`) | 2.91 m | 20–35 kHz (27.5 kHz) | LFM, 0.5 s | 0.92° x omni | 0° (gated) | `[0, 0, 0.3]` | 190 dB | 102.4 kHz, 24b |
| `flank_32` | `flank` | 32 | 1 | 94.0 mm (`0.63`) | 2.91 m | 6–10 kHz (8 kHz) | LFM, 1 s | 3.16° x omni | ±36.6° | `[0, 0, 0.5]` | 200 dB | 64 kHz, 24b |
| `popoto_testauv_1row` | `flank` | 32 | 1 | 90.0 mm (`0.36`) | 2.79 m | 4–6 kHz (5 kHz) | LFM, 0.1 s | 5.29° x omni | ±90° | `[0, 0, 0.3]` | 197 dB | 102.4 kHz, 24b |
| `popoto_long_range` | `flank` | 32 | 1 | 0.15 m (`0.60`) | 4.65 m | 4–6 kHz (5 kHz) | HFM, 2 s | 3.17° x omni | ±41.8° | `[0, 0, 1.5]` | 197 dB | 102.4 kHz, 24b |
| `popoto_face_1row` | `flank` | 32 | 1 | 0.15 m (`0.60`) | 4.65 m | 4–6 kHz (5 kHz) | HFM, 2 s | 3.17° x omni | ±41.8° | `[0, 0, 1]` | 197 dB | 102.4 kHz, 24b |
| `popoto_static_2row` | `flank` | 64 | 2 | 0.15 m (`0.60`) | 4.65 m x 1.50 m | 4–6 kHz (5 kHz) | LFM, 0.1 s | 3.17° x 5.7° | ±41.8° | `[0, 0, 1]` | 197 dB | 102.4 kHz, 24b |
| `popoto_long_range_2row` | `flank` | 64 | 2 | 0.15 m (`0.60`) | 4.65 m x 1.50 m | 4–6 kHz (5 kHz) | HFM, 2 s | 3.17° x 5.7° | ±41.8° | `[0, 0, 1]` | 197 dB | 102.4 kHz, 24b |
| `popoto_static_3row` | `flank` | 96 | 3 | 0.15 m (`0.60`) | 4.65 m x 1.50 m | 4–6 kHz (5 kHz) | LFM, 0.1 s | 3.17° x 7.0° | ±41.8° | `[0, 0, 1]` | 197 dB | 102.4 kHz, 24b |
| `popoto_long_range_3row` | `flank` | 96 | 3 | 0.15 m (`0.60`) | 4.65 m x 1.50 m | 4–6 kHz (5 kHz) | HFM, 2 s | 3.17° x 7.0° | ±41.8° | `[0, 0, 1]` | 197 dB | 102.4 kHz, 24b |
| `popoto_long_range_3row_ss5` | `flank` | 96 | 3 | 0.15 m (`0.60`) | 4.65 m x 1.50 m | 4–6 kHz (5 kHz) | HFM, 4 s | 3.17° x 7.0° | ±41.8° | `[0, 0, 1]` | 203 dB | 102.4 kHz, 24b |
| `popoto_long_range_3x40` | `flank` | 120 | 3 | 90.0 mm (`0.36`) | 3.51 m x 1.50 m | 4–6 kHz (5 kHz) | HFM, 2 s | 4.23° x 7.0° | ±90° | `[0, 0, 1]` | 197 dB | 102.4 kHz, 24b |
| `popoto_long_range_3x40_2ring` | `flank` | 120 | 3 | 90.0 mm (`0.36`) | 3.51 m x 1.50 m | 4–6 kHz (5 kHz) | HFM, 2 s | 4.23° x 7.0° | ±90° | `[0, 0, 1]` | 203 dB | 102.4 kHz, 24b |
| `popoto_long_range_3x40_4ring` | `flank` | 120 | 3 | 90.0 mm (`0.48`) | 3.51 m x 1.50 m | 5–8 kHz (6.5 kHz) | HFM, 2 s | 3.25° x 5.4° | ±90° | `[0, 0, 1]` | 210 dB | 102.4 kHz, 24b |
| `popoto_long_range_3x40_8k` | `flank` | 120 | 3 | 90.0 mm (`0.54`) | 3.51 m x 1.50 m | 7–9 kHz (8 kHz) | HFM, 2 s | 2.64° x 4.4° | ±58.4° | `[0, 0, 1]` | 197 dB | 102.4 kHz, 24b |
| `popoto_long_range_3x40_ss5` | `flank` | 120 | 3 | 90.0 mm (`0.36`) | 3.51 m x 1.50 m | 4–6 kHz (5 kHz) | HFM, 4 s | 4.23° x 7.0° | ±90° | `[0, 0, 1]` | 203 dB | 102.4 kHz, 24b |

### 3.1 Rehearsal Variants with Simulated Free-Running Board Clocks (`*_clocks.yaml`)

Each of the seven Popoto builds generates a companion `<sonar>_clocks.yaml` file (`tools/build_from_spec.py`) with identical 3-D hydrophone coordinates and waveform parameters, adding per-board simulated clock offsets, drift rates, jitter, and the shared electrical synchronisation burst summed into each board's first channel.

| Clocks Variant | Base Sonar | Boards x Inputs | Sync Burst Band & Duration | Summed Channels | Offset Range (µs) | Drift Range (ppm) |
| --- | --- | --- | --- | --- | --- | --- |
| `popoto_face_1row_clocks` | `popoto_face_1row` | 4 x 8 | 38–48 kHz, 4 ms | `[0, 8, 16, 24]` | -224 to +272 µs | -7.5 to +16.3 ppm |
| `popoto_long_range_2row_clocks` | `popoto_long_range_2row` | 8 x 8 | 38–48 kHz, 4 ms | `[0, 8, ..., 56]` (8) | -236 to +222 µs | -15.3 to +24.4 ppm |
| `popoto_long_range_3row_clocks` | `popoto_long_range_3row` | 12 x 8 | 38–48 kHz, 4 ms | `[0, 8, ..., 88]` (12) | -298 to +238 µs | -19.2 to +22.3 ppm |
| `popoto_long_range_3row_ss5_clocks` | `popoto_long_range_3row_ss5` | 12 x 8 | 38–48 kHz, 4 ms | `[0, 8, ..., 88]` (12) | -298 to +238 µs | -19.2 to +22.3 ppm |
| `popoto_long_range_3x40_2ring_clocks` | `popoto_long_range_3x40_2ring` | 15 x 8 | 38–48 kHz, 4 ms | `[0, 8, ..., 112]` (15) | -298 to +238 µs | -20.5 to +22.3 ppm |
| `popoto_long_range_3x40_4ring_clocks` | `popoto_long_range_3x40_4ring` | 15 x 8 | 38–48 kHz, 4 ms | `[0, 8, ..., 112]` (15) | -298 to +238 µs | -20.5 to +22.3 ppm |
| `popoto_long_range_3x40_8k_clocks` | `popoto_long_range_3x40_8k` | 15 x 8 | 38–48 kHz, 4 ms | `[0, 8, ..., 112]` (15) | -298 to +238 µs | -20.5 to +22.3 ppm |
| `popoto_long_range_3x40_clocks` | `popoto_long_range_3x40` | 15 x 8 | 38–48 kHz, 4 ms | `[0, 8, ..., 112]` (15) | -298 to +238 µs | -20.5 to +22.3 ppm |
| `popoto_long_range_3x40_ss5_clocks` | `popoto_long_range_3x40_ss5` | 15 x 8 | 38–48 kHz, 4 ms | `[0, 8, ..., 112]` (15) | -298 to +238 µs | -20.5 to +22.3 ppm |
| `popoto_static_2row_clocks` | `popoto_static_2row` | 8 x 8 | 38–48 kHz, 4 ms | `[0, 8, ..., 56]` (8) | -236 to +222 µs | -15.3 to +24.4 ppm |
| `popoto_static_3row_clocks` | `popoto_static_3row` | 12 x 8 | 38–48 kHz, 4 ms | `[0, 8, ..., 88]` (12) | -298 to +238 µs | -19.2 to +22.3 ppm |
| `popoto_testauv_1row_clocks` | `popoto_testauv_1row` | 4 x 8 | 38–48 kHz, 4 ms | `[0, 8, 16, 24]` | +0 to +286 µs | -21.0 to +0.6 ppm |

## 4. Forward-Looking Sonar (FLS) Layouts (`fls_arrays.png`)

The eight line-array FLS configurations place a uniform linear receive array athwartships along body `+y` (`axis: [0, 1, 0]`) looking forward along `+x` (`fls_170k` tilts `+2.0 deg` up and `fls_330k` tilts `+3.5 deg` up via `fov.tilt_up_deg`); `fls_330k_3d` is a `16 x 64` plane (D-304). Since D-344 every FLS scene that used a line-array sonar runs its Mills cross (`fls_*_cross`, Sec. 4.1): the same receive line crossed with a vertical transmit line, drawn in `fls_arrays.png` as the orange column about the transmit lever arm (filled: the elements the default beam drives).
- **Pool ultrasound reference probes (`l12_5d`, `p4_2v`):** `50 MSPS`, `12-bit`, `64` receive channels per transmit (`confirmed` in the ultrasound reference source; `docs/HOLOSCAN_NOTES.md`). Because `l12_5d` has `128` elements (`0.30 mm` pitch, `38.1 mm` span), `receive.mux.groups` captures `0–63` and `64–127` on alternating transmits.
- **AUV design FLS (`fls_120k`, `fls_170k`, `fls_330k`, `fls_400k`) and plan steps (`fls_300k`, `fls_750k`):** Half-wavelength pitch at the top of the band (`d / lambda_top = 0.50` to `0.57`) keeps the `+-60 deg` (`120 deg` horizontal) sector free of grating lobes (`fls_400k` packs `256` elements at `1.75 mm` pitch = `0.45 m` for a `0.43 deg` azimuth beam and `1.25 cm` range resolution across `370–430 kHz`). Every FLS array, projector, and converter parameter on the sonar-frequency files is a design value (`ours`, `unconfirmed`).

![Forward-looking sonar physical layouts](layouts/fls_arrays.png)

### 4.1 Mills-Cross FLS: Vertical Transmit Lines (`sonar-v3at`)

Each `fls_*_cross` sonar is its line-array sonar's horizontal receive line (`base:`, unchanged) crossed with a vertical transmit line (`transmit.line`) that sends one of its `transmit.beams` a ping, in the order of `transmit.schedule` (`docs/FLS_3D_DESIGN.md` Sec. 7). The default schedule is one unsteered beam with the line-array sonar's vertical field (`beamwidth_el_deg: transmit`): records the same as the line-array sonar's. Narrow mode (opt-in) steers the whole line across pings; a steered line's pattern is a cone about its axis (`core/directivity.hpp` `line_directivity`). Line lengths: `0.886 lambda / L = 5 deg` at the band centre (ours); every value `unconfirmed`. Every cross offers `v20` (the centre 6 elements, 20 deg) and `v5` (all 24, 5 deg), unsteered (`sonar-z7v9`; D-344's `wide` and `full` are aliases of them); `n1`.. steer the whole line. The configured source level is the default beam's (`transmit.default_beam`); another beam's is `20 log10(n / n_default)` dB from it at equal per-element drive (ours; a beam's `level_re_default_db` overrides it). Beams: id, steer (positive up) / FWHM at the band centre and 1500 m/s, driven elements, level relative to the default beam.

| Sonar | Receive line of | Transmit line | Beams | Default beam: schedule |
| --- | --- | --- | --- | --- |
| `fls_120k_cross` | `fls_120k` | 24 x 5.29 mm = 0.13 m | `v20` (alias `wide`) +0° / 20.00° (6 el., +0.00 dB); `v5` +0° / 5.00° (24 el., +12.04 dB); `n1` -7.5° / 5.00° (24 el., +12.04 dB); `n2` -2.5° / 5.00° (24 el., +12.04 dB); `n3` +2.5° / 5.00° (24 el., +12.04 dB); `n4` +7.5° / 5.00° (24 el., +12.04 dB) | `v20`: `[v20]` |
| `fls_170k_cross` | `fls_170k` | 24 x 3.73 mm = 89.6 mm | `v5` (alias `full`) +0° / 5.00° (24 el., +0.00 dB); `v20` (alias `wide`) +0° / 20.00° (6 el., -12.04 dB); `n1` -7.5° / 5.00° (24 el., +0.00 dB); `n2` -2.5° / 5.00° (24 el., +0.00 dB); `n3` +2.5° / 5.00° (24 el., +0.00 dB); `n4` +7.5° / 5.00° (24 el., +0.00 dB) | `v5`: `[v5]` |
| `fls_300k_cross` | `fls_300k` | 24 x 2.12 mm = 50.8 mm | `today` +0° / 12.69° (9 el., +0.00 dB); `v20` +0° / 20.00° (6 el., -3.52 dB); `v5` +0° / 5.00° (24 el., +8.52 dB); `n1` -5° / 5.00° (24 el., +8.52 dB); `n2` +0° / 5.00° (24 el., +8.52 dB); `n3` +5° / 5.00° (24 el., +8.52 dB) | `today`: `[today]` |
| `fls_330k_cross` | `fls_330k` | 24 x 1.92 mm = 46.2 mm | `v5` (alias `full`) +0° / 5.00° (24 el., +0.00 dB); `v20` (alias `wide`) +0° / 20.00° (6 el., -12.04 dB); `n1` -7.5° / 5.00° (24 el., +0.00 dB); `n2` -2.5° / 5.00° (24 el., +0.00 dB); `n3` +2.5° / 5.00° (24 el., +0.00 dB); `n4` +7.5° / 5.00° (24 el., +0.00 dB) | `v5`: `[v5]` |
| `fls_400k_cross` | `fls_400k` | 24 x 1.59 mm = 38.1 mm | `v20` (alias `wide`) +0° / 20.00° (6 el., +0.00 dB); `v5` +0° / 5.00° (24 el., +12.04 dB); `n1` -7.5° / 5.00° (24 el., +12.04 dB); `n2` -2.5° / 5.00° (24 el., +12.04 dB); `n3` +2.5° / 5.00° (24 el., +12.04 dB); `n4` +7.5° / 5.00° (24 el., +12.04 dB) | `v20`: `[v20]` |
| `fls_750k_cross` | `fls_750k` | 24 x 0.85 mm = 20.3 mm | `today` +0° / 10.15° (12 el., +0.00 dB); `v20` +0° / 20.00° (6 el., -6.02 dB); `v5` +0° / 5.00° (24 el., +6.02 dB); `n1` -2.5° / 5.00° (24 el., +6.02 dB); `n2` +2.5° / 5.00° (24 el., +6.02 dB) | `today`: `[today]` |

## 5. Synthetic Aperture Sonar (SAS) & Sub-bottom Layouts (`sas_and_subbottom_arrays.png`)

- **`sas_minsas120` (`330 kHz`, `40 kHz` LFM):** `48` receive elements along `+x` at `d = 22.67 mm` (`1.09 m` effective length, `via secondary` from published MINSAS 120 sheets; element count and pitch `ours`, `D-50`). Although `d = 5.29 lambda_min` produces real-stave grating lobes every `~11.5 deg`, they sit near the nulls of the `22 mm` RX element (`10.5 deg` FWHM) × `42 mm` TX aperture (`5.5 deg` FWHM) envelope (`<-35 dB` single-ping, `-47` to `-54 dB` in synthetic aperture images) provided platform advance per ping satisfies `v * T_ping <= L / 2 = 0.544 m` (`0.54 m` in `sas_minsas_survey`).
- **`sas_uhf_600k` (`600 kHz`, `100 kHz` LFM):** `96` receive elements along `+x` at `d = 11.33 mm` (`1.09 m` effective length, paired 1-to-1 with `sas_minsas120` at half the pitch for the same `0.544 m`/ping half-array advance; `ours`, `unconfirmed`), with a `20 mm` TX aperture yielding `1.0 cm` along-track × `0.75 cm` slant-range resolution (`~-50 dB` grating suppression).
- **`sas_auv` (`200 kHz`, `16` el at `40 mm` = `0.64 m`) and `sas_rail` (`2.72 MHz` `p4_2v` probe stepped `0.50 mm`/ping along `+x`):** Look starboard depressed `20 deg` below horizontal (`boresight: [0, 0.940, 0.342]`).
- **`subbottom` (`20 kHz` Gaussian, `4` el at `50 mm` along `+y`):** Looks straight down (`boresight: [0, 0, +1]`) with omnidirectional elements (`ours`, `unconfirmed`), raster-scanned `1–3 m` above the seabed to form a 3-D sub-bottom synthetic aperture.

![SAS and sub-bottom physical layouts](layouts/sas_and_subbottom_arrays.png)

## 6. Flank & Popoto Family and Staged Builds (`popoto_and_flank_arrays.png`)

**Clarifying `popoto_4x7` and `popoto_4x8` vs Multi-Row Stacked Arrays:**
- `popoto_8` (`8` el uniform `27 mm` `dense`, plus an `8`-el `3.0 m` minimum-redundancy `sparse` layout used by `popoto_8_low`), `popoto_array` (scalable `1`-D template), `popoto_4x7`, `popoto_4x8`, and `flank_32` are all **`1`-D single-row horizontal line arrays** along body `+x` (`z = 0`). In `popoto_4x7`, **`4x7` means `4` boards × `7` hydrophones = `28` acoustic hydrophones** over `3.0 m`, with channels `[7, 15, 23, 31]` dedicated to an in-band (`22–32 kHz`) electrical sync chirp (`receive.reference.dedicated: true`). In `popoto_4x8`, **`4x8` means `4` boards × `8` hydrophones = `32` hydrophones** at `94 mm` pitch (`2.91 m`), summing an out-of-band (`38–48 kHz`) sync burst into channels `[0, 8, 16, 24]`.
- True **`2`-D multi-row planar arrays** (`stacked_lines` in `(x, z)`) are the static and vehicle builds: `popoto_static_2row` (`2x32`), `popoto_static_3row` (`3x32`), `popoto_long_range_2row` (`2x32`), `popoto_long_range_3row` (`3x32` baseline, the default face), `popoto_long_range_3row_ss5` (`3x32` sea-state-5 alternate: `4 s` HFM, `203 dB`, two stacked T170 rings), and the five `popoto_long_range_3x40*` files of the `3x40` alternate face (`D-322`; Section 6.1).

![Popoto and flank physical layouts](layouts/popoto_and_flank_arrays.png)

### 6.1 Staged Popoto Builds & Hardware/Timing Diagrams (`configs/builds/*.yaml`)

| Stage | Build Spec | Sonar Config | Deploy Config | Array (`up = -z` heights) | Face / Frame (`usable`) | Waveform & SL | Window & Ping Interval | Nearest Direct Sound | Diagrams |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1: test AUV, 1 x 32 (short row) | `popoto_testauv_1x32` | `popoto_testauv_1row` | `popoto_testauv_1row` | `1x32=32` @ 9 cm (0.00 m) | 3x0.4 m (3x0.4 m) | 0.1 s LFM, 197 dB | 75–2000 m, 2.77 s | 0.30 m: 207 dB (`+37 dB` FS) | [hardware](design/build_testauv_1x32_hardware.png), [timing](design/build_testauv_1x32_timing.png) |
| 2: static array, 2 x 32 | `popoto_static_2x32` | `popoto_static_2row` | `popoto_static_2row` | `2x32=64` @ 15 cm (-0.75, +0.75 m) | 5.4x1.6 m (4.8x1.6 m) | 0.1 s LFM, 197 dB | 75–3000 m, 4.10 s | 0.26 m: 209 dB (`+38 dB` FS) | [hardware](design/build_static_2x32_hardware.png), [timing](design/build_static_2x32_timing.png) |
| 3: static array, 3 x 32 | `popoto_static_3x32` | `popoto_static_3row` | `popoto_static_3row` | `3x32=96` @ 15 cm (-0.75, -0.20, +0.75 m) | 5.4x1.6 m (4.8x1.6 m) | 0.1 s LFM, 197 dB | 75–3000 m, 4.10 s | 0.26 m: 209 dB (`+38 dB` FS) | [hardware](design/build_static_3x32_hardware.png), [timing](design/build_static_3x32_timing.png) |
| 4: full face, 1 x 32 | `popoto_face_1x32` | `popoto_face_1row` | `popoto_face_1row` | `1x32=32` @ 15 cm (0.00 m) | 9x2 m (7x2 m) | 2 s HFM, 197 dB | 1500–12700 m, 18.93 s | 1.00 m: 197 dB (`+27 dB` FS) | [hardware](design/build_face_1x32_hardware.png), [timing](design/build_face_1x32_timing.png) |
| 5: full face, 2 x 32 | `popoto_face_2x32` | `popoto_long_range_2row` | `popoto_face_2row` | `2x32=64` @ 15 cm (-0.75, +0.75 m) | 9x2 m (7x2 m) | 2 s HFM, 197 dB | 1500–12700 m, 18.93 s | 0.26 m: 209 dB (`+38 dB` FS) | [hardware](design/build_face_2x32_hardware.png), [timing](design/build_face_2x32_timing.png) |
| 6: full face, 3 x 32 | `popoto_face_3x32` | `popoto_long_range_3row` | `popoto_vehicle_elevation` | `3x32=96` @ 15 cm (-0.75, -0.20, +0.75 m) | 9x2 m (7x2 m) | 2 s HFM, 197 dB | 1500–12700 m, 18.93 s | 0.26 m: 209 dB (`+38 dB` FS) | [hardware](design/build_face_3x32_hardware.png), [timing](design/build_face_3x32_timing.png) |
| 6b: full face, 3 x 32 (SS5 alternate) | `popoto_face_3x32_ss5` | `popoto_long_range_3row_ss5` | `popoto_vehicle_elevation_ss5` | `3x32=96` @ 15 cm (-0.75, -0.20, +0.75 m) | 9x2 m (7x2 m) | 4 s HFM, 203 dB | 3000–12700 m, 20.93 s | 0.26 m: 215 dB (`+44 dB` FS) | [hardware](design/build_face_3x32_ss5_hardware.png), [timing](design/build_face_3x32_ss5_timing.png) |

**The 3 x 40 alternate face (`D-322`; not the default; no hardware or timing diagrams drawn).** Rows at the 3 x 32's heights; the projector at the bottom centre of the face. Results at 12 km: `docs/tasks/FACE_3X40_STUDY.md`.

| Build Spec | Sonar Config | Deploy Config | Array (`up = -z` heights) | Boards | Projector | Waveform & SL | Window & Ping Interval | Nearest Direct Sound |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `popoto_face_3x40` | `popoto_long_range_3x40` | `popoto_vehicle_3x40` | `3x40=120` @ 9 cm (-0.75, -0.20, +0.75 m) | 15 | Neptune T170 at `[0, 0, 1]` | 4–6 kHz 2 s HFM, 197 dB | 1500–12700 m, 18.93 s | 0.25 m: 209 dB (`+39 dB` FS) |
| `popoto_face_3x40_2ring` | `popoto_long_range_3x40_2ring` | `popoto_vehicle_3x40_2ring` | `3x40=120` @ 9 cm (-0.75, -0.20, +0.75 m) | 15 | 2 x Neptune T170 (vertical stack) at `[0, 0, 1]` | 4–6 kHz 2 s HFM, 203 dB | 1500–12700 m, 18.93 s | 0.25 m: 215 dB (`+45 dB` FS) |
| `popoto_face_3x40_4ring` | `popoto_long_range_3x40_4ring` | `popoto_vehicle_3x40_4ring` | `3x40=120` @ 9 cm (-0.75, -0.20, +0.75 m) | 15 | 4 x Neptune T170 (vertical stack) at `[0, 0, 1]` | 5–8 kHz 2 s HFM, 210 dB | 1500–12700 m, 18.93 s | 0.25 m: 222 dB (`+52 dB` FS) |
| `popoto_face_3x40_8k` | `popoto_long_range_3x40_8k` | `popoto_vehicle_3x40_8k` | `3x40=120` @ 9 cm (-0.75, -0.20, +0.75 m) | 15 | Neptune T170 at `[0, 0, 1]` | 7–9 kHz 2 s HFM, 197 dB | 1500–12700 m, 18.93 s | 0.25 m: 209 dB (`+39 dB` FS) |
| `popoto_face_3x40_ss5` | `popoto_long_range_3x40_ss5` | `popoto_vehicle_3x40_ss5` | `3x40=120` @ 9 cm (-0.75, -0.20, +0.75 m) | 15 | 2 x Neptune T170 (vertical stack) at `[0, 0, 1]` | 4–6 kHz 4 s HFM, 203 dB | 3000–12700 m, 20.93 s | 0.25 m: 215 dB (`+45 dB` FS) |

### 6.2 Capture-Board Channel Wiring on the 3x32 Recommended Face (`row_by_row`)

Channels run aft-to-forward (`-2.325 m` to `+2.325 m` along `+x`) within each row, lowest row first (`row 0` at `up = -0.75 m` / `z_NED = +0.75 m`, `row 1` at `up = -0.20 m` / `z_NED = +0.20 m`, `row 2` at `up = +0.75 m` / `z_NED = -0.75 m`):

| Board | Row (`up = -z`, `z_NED`) | Channels | Body `x` Span (m) | Summed Sync Input | Board Data Rate |
| --- | --- | --- | --- | --- | --- |
| Board 1 (`id 0`) | Row 0 (`-0.75 m`, `+0.75 m`) | `0–7` | `-2.325` to `-1.275` | `ch 0` | 19.7 Mbit/s |
| Board 2 (`id 1`) | Row 0 (`-0.75 m`, `+0.75 m`) | `8–15` | `-1.125` to `-0.075` | `ch 8` | 19.7 Mbit/s |
| Board 3 (`id 2`) | Row 0 (`-0.75 m`, `+0.75 m`) | `16–23` | `+0.075` to `+1.125` | `ch 16` | 19.7 Mbit/s |
| Board 4 (`id 3`) | Row 0 (`-0.75 m`, `+0.75 m`) | `24–31` | `+1.275` to `+2.325` | `ch 24` | 19.7 Mbit/s |
| Board 5 (`id 4`) | Row 1 (`-0.20 m`, `+0.20 m`) | `32–39` | `-2.325` to `-1.275` | `ch 32` | 19.7 Mbit/s |
| Board 6 (`id 5`) | Row 1 (`-0.20 m`, `+0.20 m`) | `40–47` | `-1.125` to `-0.075` | `ch 40` | 19.7 Mbit/s |
| Board 7 (`id 6`) | Row 1 (`-0.20 m`, `+0.20 m`) | `48–55` | `+0.075` to `+1.125` | `ch 48` | 19.7 Mbit/s |
| Board 8 (`id 7`) | Row 1 (`-0.20 m`, `+0.20 m`) | `56–63` | `+1.275` to `+2.325` | `ch 56` | 19.7 Mbit/s |
| Board 9 (`id 8`) | Row 2 (`+0.75 m`, `-0.75 m`) | `64–71` | `-2.325` to `-1.275` | `ch 64` | 19.7 Mbit/s |
| Board 10 (`id 9`) | Row 2 (`+0.75 m`, `-0.75 m`) | `72–79` | `-1.125` to `-0.075` | `ch 72` | 19.7 Mbit/s |
| Board 11 (`id 10`) | Row 2 (`+0.75 m`, `-0.75 m`) | `80–87` | `+0.075` to `+1.125` | `ch 80` | 19.7 Mbit/s |
| Board 12 (`id 11`) | Row 2 (`+0.75 m`, `-0.75 m`) | `88–95` | `+1.275` to `+2.325` | `ch 88` | 19.7 Mbit/s |

## 7. 2-D & 3-D Beam Patterns, Vernier Elevation Spacing, and Interactive 3-D Explorer

### 7.1 Azimuth Grating-Lobe Physics and Unequal 3-Row Vernier Cancellation

- **Horizontal azimuth (`0.15 m` pitch across `4–6 kHz`):** At `5 kHz` (`lambda = 0.30 m`), `32` elements give a `3.2 deg` uniform (`5.4 deg` Hann) `-3 dB` mainlobe. At `6 kHz` (`lambda = 0.25 m`), `d / lambda = 0.60`: steering past `+41.8 deg` brings a `0 dB` narrowband grating lobe into real space in the opposite aft-starboard hemisphere (`az_gl = arcsin(sin(az_0) - lambda / d)`, e.g. `-57.9 deg` when steered to `+55 deg`, `-61.6 deg` at `+52 deg`). Over the full `4–6 kHz` `2 s` HFM band, the mainlobe remains stationary while the dispersive grating cone smears across angle.
- **Vertical elevation (`up = [-0.75, -0.20, +0.75] m`):** Two rows `1.50 m` (`5 lambda` at `5 kHz`) apart repeat at `0 dB` (`-0.6 dB` wideband) every `11.5 deg`. A uniform `3`-row array (`[-0.75, 0.00, +0.75] m`, `0.75 m = 2.5 lambda` spacing) still suffers full `0 dB` grating lobes at `arcsin(n / 2.5) = +-23.6 deg` and `+-53.1 deg`. Placing the middle row at `up = -0.20 m` creates coprime-like vertical baselines of **`0.55 m`, `0.95 m`, and `1.50 m`**, reducing the highest wideband elevation repeat across `4–6 kHz` to **`-4.2 dB`**.

![2-D beam patterns and grating lobes](layouts/beam_patterns_and_grating_lobes.png)

### 7.2 How Formed Receive Beam Banks Cover Targets (`formed_beams_3d.png`)

Digital beamforming forms **all sector beams simultaneously** from the same multi-channel `PingRecord` on every ping (e.g., `241` beams across `[-60, +60] deg` in `0.5 deg` steps on Popoto and FLS — nothing scans mechanically, and adjacent `0.5 deg` beams overlap by `> 90 %` with zero blind gaps). On `3x32` stacked arrays, Stage 1 forms `241` wide-elevation (`180 deg`) azimuth fans per row and sums their powers incoherently (`0` vertical blind spots), and Stage 2 coherently steers `121` elevation beams (`[-30, +30] deg` in `0.5 deg` steps; `7.0 deg` FWHM, `+-739 m` at `12 km`, from the rows' array factor at `5 kHz`; narrowband, a repeat stands near `+-37 deg` only `0.4 dB` down) on each detection to measure target depth:

![Simultaneous formed receive beam banks across Popoto 1x32, 3x32, FLS, and SAS](layouts/formed_beams_3d.png)

### 7.3 3-D Spherical Polar Beam Gallery (`beams_3d_gallery.png`)

Each 3-D polar surface maps normalized logarithmic response `R(az, el) = max(0, (B_dB(az, el) + D) / D)` of **one selected beam** in common vehicle body coordinates (`+x` forward, `+y` starboard, `-z` up), overlaid with translucent cyan ribs showing the full simultaneous multi-beam bank formed on every ping:

![3-D spherical polar beam gallery](layouts/beams_3d_gallery.png)

### 7.4 3-D Uniform vs Unequal Vernier Spacing & Narrowband vs Broadband HFM Steering (`beams_3d_steered_and_vernier.png`)

![3-D steered and Vernier elevation beam comparison](layouts/beams_3d_steered_and_vernier.png)

### 7.5 Interactive Offline 3-D WebGL Beam Explorer (`beams_3d_viewer.html`)

- **Interactive Explorer:** [layouts/beams_3d_viewer.html](layouts/beams_3d_viewer.html) (self-contained offline HTML/WebGL1 application, `< 80 KB`, zero network dependencies; works directly via `file://` or any static HTTP server).
- **Capabilities:** Live selection of all `39` base sonars in `configs/sonars/`, pattern mode (`RX array`, `Two-way TX x RX`, `TX projector`), continuous frequency slider (`f_start` to `f_stop`) plus `Band-averaged` wideband quadrature (`1/f^2`-weighted for HFM), azimuth steering (`-60..+60 deg`), elevation steering (`-45..+45 deg`), `Hann` / `Uniform` shading, dynamic range (`-20` to `-50 dB`), `-3 dB` 3-D contour overlay, board-coloured 3-D hydrophone & projector markers, and live `-3 dB` azimuth/elevation FWHM readout.

## 8. Unconfirmed Hardware Flags Register Across `configs/sonars/`

| Sonar | Declared `unconfirmed` Keys (accumulated through `base:`) |
| --- | --- |
| `l12_5d` | `array.element_width`, `array.element_height`, `transmit.waveform`, `transmit.beamwidth_az`, `receive.adc_full_scale` |
| `p4_2v` | `array.element_width`, `array.element_height`, `transmit.waveform`, `transmit.beamwidth_az`, `receive.adc_full_scale` |
| `fls_750k` | `array`, `transmit`, `receive` |
| `fls_400k` | `array`, `transmit`, `fov`, `receive` |
| `fls_330k` | `array`, `transmit.lever_arm`, `transmit.waveform`, `fov.tilt_up_deg`, `receive` |
| `fls_330k_3d` | `array`, `transmit`, `receive`, `fov` |
| `fls_300k` | `array`, `transmit`, `receive.sample_rate`, `receive.adc_bits`, `receive.adc_full_scale`, `receive.tvg` |
| `fls_170k` | `array`, `transmit.lever_arm`, `transmit.waveform`, `fov.tilt_up_deg`, `receive` |
| `fls_120k` | `array`, `transmit.lever_arm`, `transmit.waveform`, `fov.tilt_up_deg`, `receive` |
| `fls_120k_cross` | `array`, `transmit.lever_arm`, `transmit.waveform`, `fov.tilt_up_deg`, `receive`, `transmit.line`, `transmit.beams`, `transmit.schedule`, `transmit.default_beam` |
| `fls_170k_cross` | `array`, `transmit.lever_arm`, `transmit.waveform`, `fov.tilt_up_deg`, `receive`, `transmit.line`, `transmit.beams`, `transmit.schedule`, `transmit.default_beam` |
| `fls_300k_cross` | `array`, `transmit`, `receive.sample_rate`, `receive.adc_bits`, `receive.adc_full_scale`, `receive.tvg`, `transmit.line`, `transmit.beams`, `transmit.schedule`, `transmit.default_beam` |
| `fls_330k_cross` | `array`, `transmit.lever_arm`, `transmit.waveform`, `fov.tilt_up_deg`, `receive`, `transmit.line`, `transmit.beams`, `transmit.schedule`, `transmit.default_beam` |
| `fls_400k_cross` | `array`, `transmit`, `fov`, `receive`, `transmit.line`, `transmit.beams`, `transmit.schedule`, `transmit.default_beam` |
| `fls_750k_cross` | `array`, `transmit`, `receive`, `transmit.line`, `transmit.beams`, `transmit.schedule`, `transmit.default_beam` |
| `sas_rail` | `array.element_width`, `array.element_height`, `transmit.waveform`, `transmit.beamwidth_az`, `receive.adc_full_scale`, `array.axis`, `array.boresight`, `transmit.boresight`, `rail.step` |
| `sas_uhf_600k` | `array`, `transmit`, `receive` |
| `sas_minsas120` | `array`, `transmit`, `receive` |
| `sas_auv` | `array`, `transmit`, `receive.sample_rate`, `receive.adc_bits`, `receive.adc_full_scale` |
| `subbottom` | `array`, `transmit`, `receive` |
| `popoto_8` | `receive.sample_rate`, `receive.adc_bits`, `receive.sensitivity_db`, `receive.simultaneous_sampling`, `transmit.waveform.duration` |
| `popoto_array` | `receive.sample_rate`, `receive.adc_bits`, `receive.sensitivity_db`, `receive.simultaneous_sampling`, `transmit.waveform.duration` |
| `popoto_8_low` | `receive.sample_rate`, `receive.adc_bits`, `receive.sensitivity_db`, `receive.simultaneous_sampling`, `transmit.waveform.duration`, `transmit.waveform.source_level_db_rms` |
| `popoto_4x7` | `receive.sample_rate`, `receive.adc_bits`, `receive.sensitivity_db`, `receive.simultaneous_sampling`, `transmit.waveform.duration`, `receive.boards`, `receive.reference` |
| `popoto_4x8` | `receive.sample_rate`, `receive.adc_bits`, `receive.sensitivity_db`, `receive.simultaneous_sampling`, `transmit.waveform.duration`, `receive.boards`, `receive.reference` |
| `flank_32` | `array`, `transmit`, `receive` |
| `popoto_testauv_1row` | `receive.sample_rate`, `receive.adc_bits`, `receive.sensitivity_db`, `receive.simultaneous_sampling`, `transmit.waveform.duration`, `transmit`, `array.pitch`, `platform.span_m`, `platform.height_m`, `receive.window`, `hardware.hydrophone.model`, `hardware.hydrophone.noise_db`, `hardware.hydrophone.band_hz`, `hardware.boards.overload_damage_vpp`, `hardware.boards.gain_switchable`, `hardware.boards.highpass_hz`, `hardware.projector.model`, `hardware.projector.amplifier`, `hardware.projector.blanking_after_s`, `hardware.navigation.unit`, `hardware.navigation.rate_hz`, `hardware.navigation.timestamp_sigma_s`, `hardware.compute.unit` |
| `popoto_long_range` | `receive.sample_rate`, `receive.adc_bits`, `receive.sensitivity_db`, `receive.simultaneous_sampling`, `transmit.waveform.duration`, `transmit`, `array.pitch` |
| `popoto_face_1row` | `receive.sample_rate`, `receive.adc_bits`, `receive.sensitivity_db`, `receive.simultaneous_sampling`, `transmit.waveform.duration`, `transmit`, `array.pitch`, `platform.usable_span_m`, `receive.window`, `hardware.hydrophone.model`, `hardware.hydrophone.noise_db`, `hardware.hydrophone.band_hz`, `hardware.boards.overload_damage_vpp`, `hardware.boards.gain_switchable`, `hardware.boards.highpass_hz`, `hardware.projector.model`, `hardware.projector.amplifier`, `hardware.projector.blanking_after_s`, `hardware.navigation.rate_hz`, `hardware.navigation.timestamp_sigma_s`, `hardware.compute.unit` |
| `popoto_static_2row` | `receive.sample_rate`, `receive.adc_bits`, `receive.sensitivity_db`, `receive.simultaneous_sampling`, `transmit.waveform.duration`, `transmit`, `array.pitch`, `platform.span_m`, `platform.height_m`, `platform.usable_span_m`, `platform.depth_m`, `array.layouts.two_rows.rows`, `platform.row_baseline_m`, `receive.window`, `hardware.hydrophone.model`, `hardware.hydrophone.noise_db`, `hardware.hydrophone.band_hz`, `hardware.boards.overload_damage_vpp`, `hardware.boards.gain_switchable`, `hardware.boards.highpass_hz`, `hardware.projector.model`, `hardware.projector.amplifier`, `hardware.projector.blanking_after_s`, `hardware.navigation.unit`, `hardware.navigation.rate_hz`, `hardware.navigation.timestamp_sigma_s`, `hardware.compute.unit` |
| `popoto_long_range_2row` | `receive.sample_rate`, `receive.adc_bits`, `receive.sensitivity_db`, `receive.simultaneous_sampling`, `transmit.waveform.duration`, `transmit`, `array.pitch`, `platform.usable_span_m`, `array.layouts.two_rows.rows`, `platform.row_baseline_m`, `receive.window`, `hardware.hydrophone.model`, `hardware.hydrophone.noise_db`, `hardware.hydrophone.band_hz`, `hardware.boards.overload_damage_vpp`, `hardware.boards.gain_switchable`, `hardware.boards.highpass_hz`, `hardware.projector.model`, `hardware.projector.amplifier`, `hardware.projector.blanking_after_s`, `hardware.navigation.rate_hz`, `hardware.navigation.timestamp_sigma_s`, `hardware.compute.unit` |
| `popoto_static_3row` | `receive.sample_rate`, `receive.adc_bits`, `receive.sensitivity_db`, `receive.simultaneous_sampling`, `transmit.waveform.duration`, `transmit`, `array.pitch`, `platform.span_m`, `platform.height_m`, `platform.usable_span_m`, `platform.depth_m`, `array.layouts.three_rows.rows`, `platform.row_baseline_m`, `receive.window`, `hardware.hydrophone.model`, `hardware.hydrophone.noise_db`, `hardware.hydrophone.band_hz`, `hardware.boards.overload_damage_vpp`, `hardware.boards.gain_switchable`, `hardware.boards.highpass_hz`, `hardware.projector.model`, `hardware.projector.amplifier`, `hardware.projector.blanking_after_s`, `hardware.navigation.unit`, `hardware.navigation.rate_hz`, `hardware.navigation.timestamp_sigma_s`, `hardware.compute.unit` |
| `popoto_long_range_3row` | `receive.sample_rate`, `receive.adc_bits`, `receive.sensitivity_db`, `receive.simultaneous_sampling`, `transmit.waveform.duration`, `transmit`, `array.pitch`, `platform.usable_span_m`, `array.layouts.three_rows.rows`, `platform.row_baseline_m`, `receive.window`, `hardware.hydrophone.model`, `hardware.hydrophone.noise_db`, `hardware.hydrophone.band_hz`, `hardware.boards.overload_damage_vpp`, `hardware.boards.gain_switchable`, `hardware.boards.highpass_hz`, `hardware.projector.model`, `hardware.projector.amplifier`, `hardware.projector.blanking_after_s`, `hardware.navigation.rate_hz`, `hardware.navigation.timestamp_sigma_s`, `hardware.compute.unit` |
| `popoto_long_range_3row_ss5` | `receive.sample_rate`, `receive.adc_bits`, `receive.sensitivity_db`, `receive.simultaneous_sampling`, `transmit.waveform.duration`, `transmit`, `array.pitch`, `platform.usable_span_m`, `array.layouts.three_rows.rows`, `platform.row_baseline_m`, `receive.window`, `hardware.hydrophone.model`, `hardware.hydrophone.noise_db`, `hardware.hydrophone.band_hz`, `hardware.boards.overload_damage_vpp`, `hardware.boards.gain_switchable`, `hardware.boards.highpass_hz`, `hardware.projector.model`, `hardware.projector.amplifier`, `hardware.projector.blanking_after_s`, `hardware.navigation.rate_hz`, `hardware.navigation.timestamp_sigma_s`, `hardware.compute.unit` |
| `popoto_long_range_3x40` | `receive.sample_rate`, `receive.adc_bits`, `receive.sensitivity_db`, `receive.simultaneous_sampling`, `transmit.waveform.duration`, `transmit`, `platform.usable_span_m`, `array.layouts.three_rows.rows`, `platform.row_baseline_m`, `receive.window`, `hardware.hydrophone.model`, `hardware.hydrophone.noise_db`, `hardware.hydrophone.band_hz`, `hardware.boards.overload_damage_vpp`, `hardware.boards.gain_switchable`, `hardware.boards.highpass_hz`, `hardware.projector.model`, `hardware.projector.amplifier`, `hardware.projector.blanking_after_s`, `hardware.navigation.rate_hz`, `hardware.navigation.timestamp_sigma_s`, `hardware.compute.unit` |
| `popoto_long_range_3x40_2ring` | `receive.sample_rate`, `receive.adc_bits`, `receive.sensitivity_db`, `receive.simultaneous_sampling`, `transmit.waveform.duration`, `transmit`, `platform.usable_span_m`, `array.layouts.three_rows.rows`, `platform.row_baseline_m`, `receive.window`, `hardware.hydrophone.model`, `hardware.hydrophone.noise_db`, `hardware.hydrophone.band_hz`, `hardware.boards.overload_damage_vpp`, `hardware.boards.gain_switchable`, `hardware.boards.highpass_hz`, `hardware.projector.model`, `hardware.projector.amplifier`, `hardware.projector.blanking_after_s`, `hardware.navigation.rate_hz`, `hardware.navigation.timestamp_sigma_s`, `hardware.compute.unit` |
| `popoto_long_range_3x40_4ring` | `receive.sample_rate`, `receive.adc_bits`, `receive.sensitivity_db`, `receive.simultaneous_sampling`, `transmit.waveform.duration`, `transmit`, `platform.usable_span_m`, `array.layouts.three_rows.rows`, `platform.row_baseline_m`, `receive.window`, `hardware.hydrophone.model`, `hardware.hydrophone.noise_db`, `hardware.hydrophone.band_hz`, `hardware.boards.overload_damage_vpp`, `hardware.boards.gain_switchable`, `hardware.boards.highpass_hz`, `hardware.projector.model`, `hardware.projector.amplifier`, `hardware.projector.blanking_after_s`, `hardware.navigation.rate_hz`, `hardware.navigation.timestamp_sigma_s`, `hardware.compute.unit` |
| `popoto_long_range_3x40_8k` | `receive.sample_rate`, `receive.adc_bits`, `receive.sensitivity_db`, `receive.simultaneous_sampling`, `transmit.waveform.duration`, `transmit`, `platform.usable_span_m`, `array.layouts.three_rows.rows`, `platform.row_baseline_m`, `receive.window`, `hardware.hydrophone.model`, `hardware.hydrophone.noise_db`, `hardware.hydrophone.band_hz`, `hardware.boards.overload_damage_vpp`, `hardware.boards.gain_switchable`, `hardware.boards.highpass_hz`, `hardware.projector.model`, `hardware.projector.amplifier`, `hardware.projector.blanking_after_s`, `hardware.navigation.rate_hz`, `hardware.navigation.timestamp_sigma_s`, `hardware.compute.unit` |
| `popoto_long_range_3x40_ss5` | `receive.sample_rate`, `receive.adc_bits`, `receive.sensitivity_db`, `receive.simultaneous_sampling`, `transmit.waveform.duration`, `transmit`, `platform.usable_span_m`, `array.layouts.three_rows.rows`, `platform.row_baseline_m`, `receive.window`, `hardware.hydrophone.model`, `hardware.hydrophone.noise_db`, `hardware.hydrophone.band_hz`, `hardware.boards.overload_damage_vpp`, `hardware.boards.gain_switchable`, `hardware.boards.highpass_hz`, `hardware.projector.model`, `hardware.projector.amplifier`, `hardware.projector.blanking_after_s`, `hardware.navigation.rate_hz`, `hardware.navigation.timestamp_sigma_s`, `hardware.compute.unit` |
