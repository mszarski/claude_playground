# Task Plan: End-to-End Real Open-Data Calibration (`4`-ch, `27–55`-ch `HLA`, Multi-Frequency `FLS`, and `SAS`)

**Epic (`bd`):** `sonar-izl7` (**Completed in `D-313`**)  
**Work Packages (`bd`):** `sonar-4h5q` (`W5-1`, `da2d786`), `sonar-t6rm` (`W5-2`, `b1f57ab`), `sonar-jyob` (`W5-3`, `791002d`), `sonar-eohx` (`W5-4`, `8c85515`)  
**Completed:** 2026-12-03 on `claude/gpu-sonar-suite-u289p5` (`D-313`)

---

**Limits of the executed runs (added 2026-12-03; the numbers in `docs/calibration/*.json` are real and unchanged, the
interpretation was corrected; see `docs/OPEN_DATASETS_FOR_CALIBRATION.md` Sec. 5 and each JSON's `notes_2026_12_03`):**

- *Arrays (`W5-1`).* The data are `27` (`HLA North`) and `28` (`HLA South`) channels. The "`32`-ch" set is the `27` North
  elements plus `5` South elements about `2.97 km` away: not a contiguous array. The 1 kHz noise agreement (`70.90` vs
  `69.88 dB`) is set by choosing the simulation's wind and shipping; the slope (`-19.52` real vs `-6.28 dB/decade`) and the
  band-centre level (`87.43` vs `75.19 dB`) do not agree. Bearings against the GPS bearing from each array: North `174°` vs
  `178.88°`; South `-27°` (plane wave) and `-137°` (500 m focus) vs `-93.47°`; the `55` together `-179°` vs `-173.6°`. All
  arrays are inside their near field (`2L²/λ` about `23 km`); `-137°` is not a resolved bearing. The active `32`-ch beam-space
  check is synthetic.
- *Hydrophones (`W5-2`).* Watermark (`BCH1`, `KAU1`) and `UACR` are one-way channel soundings: the fit calibrates the
  reverberation model's decay to multipath delay spread, not to sonar echoes, and "Range (m)" is a delay mapped to range.
  The `EK80` fit (`23.82 -> 5.89 dB`) misses the sphere's peak.
- *FLS (`W5-3`).* Range profiles fit; target widths do not (real `0.521 / 0.189 / 0.119 / 0.032 m` vs simulated
  `0.191 / 0.171 / 0.134 / 0.091 m`, `750 kHz` to `3.0 MHz`; the real `0.032 m` is below the `10.5 cm` target and unexplained).
  ARIS: `96 x 96` display crops with an assumed `60 dB` span; real highlight-to-shadow `36.6 dB` vs `27.8 dB` simulated.
- *SAS (`W5-4`).* InSAS scintillation index `1.13` real vs `2.69` simulated; cell `54.9` (block) / `56.5 cm^2` (ACF) real
  vs `39.2 cm^2` simulated. `PICMUS` is medical ultrasound, filed under SAS for its backprojection.

## 1. Purpose & Continuation Handoff (For Any Agent Picking Up)

Up to `D-311`, `python/gpusonar/simcal.py` and `tools/calibrate_sim.py` were verified only against **synthetic** `.oculus`, `.aris`, `.wav`, and `.mat` fixtures, and lacked **beam-space `[range, bearing]` / BTR calibration** for horizontal flank arrays (`16–64+` channels).

This workstream closes that software gap AND runs **actual downloaded public open datasets** end-to-end across all four requested modalities, leaving repeatable `--fetch` + `--calibrate` scripts in `tools/`, derived calibration JSON/YAML/PNG artefacts in `docs/calibration/` and `docs/figures/calibration/`, and fast offline unit/regression tests in `tests/python/`:

1. **`W5-1` (`sonar-4h5q`, branch `feat/w5-array32`) — Flank Beam-Space Gap Fix + Real `27`-ch (`HLA North`) & `28`-ch (`HLA South`) Horizontal Line Array Calibration (a `32` set of 27 + 5 elements `2.97 km` apart, and all `55`) (`SWellEx-96` `HLA North` + `HLA South` + Real CTD + Event S5 R/V *Sproul* GPS Track)**
2. **`W5-2` (`sonar-t6rm`, branch `feat/w5-hydro4`) — Real `4`-Hydrophone & `16`-Hydrophone Active/Passive Calibration (`FFI Watermark BCH1` `35 kHz` 4-ch & `KAU1` `4–8 kHz` 16-ch + `UACR SPACE'08` `12.5 kHz` & Multi-Channel Ocean Noise)**
3. **`W5-3` (`sonar-jyob`, branch `feat/w5-fls`) — Real Multi-Frequency (`750 kHz`, `1.2 MHz`, `2.1 MHz`, `3.0 MHz`), Panned/Steered & Calibrated-Target `FLS` (`Curtin/Parnum 2024` Raw `.oculus` Pool Logs + `Heriot-Watt Marine Debris` `ARIS 3.0 MHz` Watertank & `360°` Turntable)**
4. **`W5-4` (`sonar-eohx`, branch `feat/w5-sas`) — Real `3 cm` Seabed `InSAS` + `25 cm` Bathymetry (`Schmidt Ocean FKt231024`) & Real Experimental `128`-ch RF/IQ Array (`PICMUS`) Calibration**

### Binding Repository Rules (`AGENTS.md`)
- **NEVER commit downloaded raw dataset files** (`.sio`, `.mat`, `.oculus`, `.hdf5`, `.tiff`, `.zip`) to git. Download exclusively into `/tmp/open_data_cal/<pkg>` (or `--cache-dir`), extract derived JSON/YAML/PNG summaries, and delete `/tmp/open_data_cal/<pkg>` (`--cleanup`) before finishing.
- **Offline CI tests (`tests/python/test_open_*_cal.py`) MUST pass without network access**: tests validate both (a) the committed real-data derived JSON/YAML/PNG results and (b) the parser/calibration code on tiny synthetic byte-accurate fixtures in `tmp_path` (`--help` must exit `0` with zero side effects for `test_tools_help.py`).
- **YAML floats**: always format scientific notation with explicit sign (`1.0e+3`, `1.0e-5`, never `1e3`) so `test_yaml_numbers.py` passes.
- **CPU/RAM limits**: copy the main checkout's built module (`<main checkout>/python/gpusonar/_gpusonar*.so`) into `<worktree>/python/gpusonar/` for local testing (`OMP_NUM_THREADS=1`, one `pytest` at a time), and `rm -f python/gpusonar/_gpusonar*.so` before `git -c core.hooksPath=/dev/null commit`.
- **How to resume if interrupted**:
  1. Run `bd list --status in_progress --json` and `git worktree list` + `git branch -a`.
  2. Check which of `docs/calibration/open_*.json` already exist on `feat/w5-*` branches.
  3. Complete any remaining `W5-*` branch, merge all four onto `claude/gpu-sonar-suite-u289p5` (re-exporting `simcal_array` and `fls_open_cal` in `python/gpusonar/simcal.py`), run targeted local + CUDA `l4x1` tests, append `D-313` in `docs/DECISIONS.md` + `docs/STATUS.md` + `docs/OPEN_SOURCE.md`, close `sonar-izl7`..`sonar-eohx`, and push.

---

## 2. Verified Live `HTTP 200` Open Dataset Sources & Formats

Every URL below was verified reachable (`HTTP 200`, no login/CAPTCHA) from this environment on 2026-12-03:

| Package | Dataset & Licence | Verified Direct URL(s) | Exact Format & Size |
| --- | --- | --- | --- |
| **`W5-1` (`32+` ch Array)** | **SWellEx-96** (`MPL / Scripps`, public academic release) | `https://swellex96.ucsd.edu/downloads/positions_hlanorth.txt` (`736 B`), `positions_hlasouth.txt` (`828 B`), `ctds.tar.gz` (`261 KB`), `gps.tar.gz` (`1.9 MB`), `J1312340.hla.north.sio.gz` (`378 MB`, `27` ch), `J1312340.hla.south.sio.gz` (`392 MB`, `28` ch -> **`55` synchronized horizontal channels**; `fs = 1500 Hz`) | Scripps `.sio` binary (`32`-bit big-endian header at offset `0`: `id`, `nr`, `rl` bytes/rec, `nc` channels, `sl` bytes/sample = `4` float32 big-endian, `ftype`, `np` total points/ch, `bs = 0`; data starts after `rl`-byte header record, interleaved by record `nr` across `nc` channels — verify endianness via `sl == 4` and `nc in (27, 28, 21, 22)`!) |
| **`W5-2` (`4`-ch Monostatic + `4/16`-ch Soundings)** | **Simrad `EK80` Split-Beam Monostatic Calibration Trial** (`Zenodo 14617117` `2022-03_cal.zip` / `7463348`, **`CC0` Public Domain**), **FFI Watermark v1.0** (`BCH1` `4`-ch, `KAU1` `16`-ch), & **UACR v1.0** (`zenodo.21287414`, `CC BY 4.0`) | `https://zenodo.org/records/14617117/files/2022-03_cal.zip?download=1` (`202.5 MB`, true **monostatic short-range** `3/4`-sector split-beam `EK80` `.raw` complex I/Q waveforms + calibration target!) + `https://zenodo.org/records/7463348/files/Mission%20Plan%20ES200-7CDK-split-PolarFront-Phase0-D20210516-T213719-1.raw?download=1` (`71.2 MB`); plus `tools/fetch_channels.py --set noise` (`< 3 MB`), `--files purple_5.mat` (`354 MB`), and `--watermark` (`BCH1` `4` ch `35 kHz`, `KAU1` `16` ch `4–8 kHz`) | Simrad `EK80` `.raw` datagrams (`XML0` config/calibration + `RAW3` multi-sector `complex64` / power+angle short-range monostatic echoes) + MATLAB v5 `.mat` (`Watermark` / `UACR`) |
| **`W5-3` (Multi-Freq `FLS`)** | **Curtin Multi-Freq Oculus Pool** (`Parnum et al. 2024`, `Zenodo 10830407`, **`CC0` Public Domain**) & **Marine Debris ARIS 3000** (`Zenodo 15101686`, `CC BY-NC-SA 4.0`) | Stream byte `0..N` of `https://zenodo.org/records/10830407/files/Data_from_the_Parnum_et_al_2024.zip?download=1` (`Oculus.zip` is entry #0 in the ZIP stream — abort HTTP read as soon as `Oculus.zip` ends so `SR8.zip` video is never fetched!) + `README.md`; plus `https://zenodo.org/records/15101686/files/marine-debris-watertank-classification-96x96.hdf5?download=1` (`27.5 MB`) & `marine-debris-turntable-classification-object_classes-platform-96x96.hdf5?download=1` (`23.1 MB`) | Raw `.oculus` (`0x4f53` `OculusSimplePingResult` v1/v2 across **`750 kHz`, `1.2 MHz`, `2.1 MHz`, `3.0 MHz`**, `1–15.5 m` range, panned bearings, `10.5 / 19.5 / 100.5 cm` targets) + `h5py` `.hdf5` (`ARIS 3.0 MHz` tank & `360°` turntable) |
| **`W5-4` (`SAS` + `128`-ch)** | **Schmidt Ocean `FKt231024` InSAS** (`Zenodo 17393662`, **`CC BY 4.0`**) & **PICMUS Experimental `128`-ch** (`zeahub/picmus`) | `https://zenodo.org/records/17393662/files/S0609_TempusFugit_Vertical_i3cm.tiff?download=1` (`256.7 MB`, `3 cm` SAS backscatter) + `S0609_TempusFugit_Vertical_b25cm.tiff?download=1` (`2.2 MB`, `25 cm` paired bathymetry); plus `python3 tools/fetch_picmus.py /tmp/open_data_cal/w5_sas` (`experimental` contrast/resolution `.hdf5`) | GeoTIFF (`rasterio`, `3 cm` SAS intensity + `25 cm` DEM) + `zea` HDF5 (`128`-ch experimental RF/IQ) |

*(Note: when calling `zenodo.org` from Python `urllib`, pass `"User-Agent": "curl/8.5.0"` or `"gpusonar-open-cal/1.0"` — Zenodo's WAF returns `403` to bare `"Mozilla/5.0"`.)*

---

## 3. Strict Disjoint File Ownership Per Package

| Package (`bd`) | Worktree / Branch | Allowed Files (Touch NOTHING Else!) |
| --- | --- | --- |
| **`W5-1` (`sonar-4h5q`)** | `.claude/worktrees/wt_w5_array32` (`feat/w5-array32`) | `python/gpusonar/simcal_array.py`, `tools/calibrate_open_arrays_32plus.py`, `docs/calibration/open_array_32plus_swellex96.json`, `docs/calibration/open_array_32plus_swellex96.yaml`, `docs/figures/calibration/open_array_32plus_swellex96.png`, `tests/python/test_open_array_32plus_cal.py` |
| **`W5-2` (`sonar-t6rm`)** | `.claude/worktrees/wt_w5_hydro4` (`feat/w5-hydro4`) | `tools/calibrate_open_4hydrophone.py`, `docs/calibration/open_4hydrophone_watermark_uacr.json`, `docs/calibration/open_4hydrophone_watermark_uacr.yaml`, `docs/figures/calibration/open_4hydrophone_watermark_uacr.png`, `tests/python/test_open_4hydrophone_cal.py` |
| **`W5-3` (`sonar-jyob`)** | `.claude/worktrees/wt_w5_fls` (`feat/w5-fls`) | `python/gpusonar/fls_open_cal.py`, `tools/calibrate_open_fls.py`, `docs/calibration/open_fls_multifreq_oculus_aris.json`, `docs/calibration/open_fls_multifreq_oculus_aris.yaml`, `docs/figures/calibration/open_fls_multifreq_oculus_aris.png`, `tests/python/test_open_fls_cal.py` |
| **`W5-4` (`sonar-eohx`)** | `.claude/worktrees/wt_w5_sas` (`feat/w5-sas`) | `tools/calibrate_open_sas.py`, `docs/calibration/open_sas_insas_picmus.json`, `docs/calibration/open_sas_insas_picmus.yaml`, `docs/figures/calibration/open_sas_insas_picmus.png`, `tests/python/test_open_sas_cal.py` |

Central files (`python/gpusonar/simcal.py` re-exports, `tools/calibrate_sim.py` subcommands, `docs/OPEN_DATASETS_FOR_CALIBRATION.md`, `docs/REAL_DATA_CALIBRATION_PLAYBOOK.md`, `docs/DECISIONS.md`, `docs/STATUS.md`, `docs/OPEN_SOURCE.md`) are updated **once** by the orchestrator after merging the four branches.

---

## 4. Detailed Acceptance Criteria Per Package

### `W5-1` (`sonar-4h5q`): Flank Beam-Space Calibration Gap + Real `27` & `55`-Hydrophone (`32+` ch) `SWellEx-96` Array
1. **`python/gpusonar/simcal_array.py`**:
   - `read_sio_array(path, max_seconds=None)`: clean-room parser for Scripps `.sio` (and `.sio.gz` streamed/gunzipped) multi-channel float32/int16 files, returning `(samples_ch_time, fs_hz, meta)`.
   - `calibrate_flank_beamspace(records, scenario_cfg, ...)`: closes the `16–64+` channel active flank-array calibration gap by forming horizontal beams (`LiveChain` / `flank.backprojection_map` or broadband delay-and-sum `[range, bearing]`) on both observed and simulated basis runs, fitting NNLS `reverberation[*].offset_db`, `ambient_noise.level_db`, AND azimuthal sidelobe/clutter spread!
   - `calibrate_passive_array_btr(samples, fs_hz, rx_positions_m, sound_speed_m_s, ...)`: forms broadband / narrowband horizontal Bearing-Time Records (`BTR`, `DAS` & diagonally-loaded `MVDR`) across arbitrary 2-D/3-D `(x, y, z)` element coordinates (`27`-ch `HLA North`, `32`-ch subarray, and **`55`-ch** combined `HLA North + HLA South`!), extracts multi-tone (`Goertzel`) + broadband vessel bearing tracks, projects out directional interference to fit ambient noise PSD & pairwise coherence across up to $\binom{55}{2} = 1,485$ baselines, and outputs ready-to-run `gpusonar` `scenario_overrides` (`environment.sound_speed_profile` from real CTD, `ambient_noise`, `sources:` `ship_signature` / tones).
2. **`tools/calibrate_open_arrays_32plus.py`**:
   - `--help` exits `0` cleanly.
   - `--fetch-and-run --work-dir /tmp/open_data_cal/w5_arr --cleanup`: fetches `positions_hlanorth.txt`, `positions_hlasouth.txt`, `ctds.tar.gz`, `gps.tar.gz`, and streams the first `90 s` of `J1312340.hla.north.sio.gz` (`27` ch) + `J1312340.hla.south.sio.gz` (`28` ch = **`55` ch total**, plus a **`32`-ch** contiguous horizontal slice matching `popoto_long_range`!), runs CTD sound-speed extraction, `55`-ch & `32`-ch BTR + tonal/DEMON + noise calibration, compares acoustic bearing against R/V *Sproul* GPS bearing, runs a matched `gpusonar` 32-ch simulation comparison, saves `docs/calibration/open_array_32plus_swellex96.{json,yaml}` + 4-panel figure `docs/figures/calibration/open_array_32plus_swellex96.png`, and deletes `/tmp/open_data_cal/w5_arr`!

### `W5-2` (`sonar-t6rm`): Real `4`-Hydrophone & `16`-Hydrophone Active/Passive Calibration (`Watermark` + `UACR`)
1. **`tools/calibrate_open_4hydrophone.py`**:
   - `--help` exits `0` cleanly.
   - `--fetch-and-run --work-dir /tmp/open_data_cal/w5_h4 --cleanup`:
     - Uses `tools/fetch_channels.py` to pull **UACR real multi-channel ocean noise** (`purple_noise_1.mat`, `purple_noise_3.mat`, `blue_noise.mat`, `red_noise.mat`) + **`purple_5.mat`** (`SPACE'08`, Martha's Vineyard `15 m` water, `12.5 kHz`, `12` ch — evaluated on both **`4` hydrophones** and `12` hydrophones!) AND **FFI `Watermark`** (`BCH1`: **`4` hydrophones** at `3, 4, 5, 6 m` depth, `32.5–37.5 kHz`, `800 m` range in `20 m` Brest harbour water; `KAU1`: **`16` hydrophones** at **`4–8 kHz`**, exact `popoto_long_range` `4–6 kHz` band, evaluated on both `4`-ch subset and all `16` channels!).
     - Convolves `gpusonar` active chirps (`33–37 kHz` LFM on `BCH1`, `4–6 kHz` Popoto HFM/LFM on `KAU1`, `10–15 kHz` LFM on `SPACE'08`) with the real measured ocean impulse responses + real UACR multi-channel ambient noise, runs `simcal.calibrate_hydrophones` (active) and `simcal.calibrate_passive_hydrophones` (passive on real `4`-ch UACR noise), records uncalibrated vs calibrated `rms_residual_db`, multipath depth check, and 6-pair coherence in `docs/calibration/open_4hydrophone_watermark_uacr.{json,yaml}` + 4-panel figure `docs/figures/calibration/open_4hydrophone_watermark_uacr.png`, and deletes `/tmp/open_data_cal/w5_h4`!

### `W5-3` (`sonar-jyob`): Real Multi-Frequency (`750 kHz – 3.0 MHz`), Panned & Target-Truth `FLS` Calibration
1. **`python/gpusonar/fls_open_cal.py`**:
   - Streaming ZIP extractor for Entry #0 (`Oculus.zip`) + `.xlsx` metadata of `Zenodo 10830407` (`CC0` Parnum et al. 2024) that stops reading the HTTP stream as soon as `Oculus.zip` completes (never downloading the `7.5 GB` `SR8.zip` video!).
   - Robust `.oculus` log scanner handling ViewPoint log prefixes and extracting `OculusSimplePingResult` v1/v2 polar `[n_ranges, n_beams]` pings grouped by operating frequency (`750 kHz`, `1.2 MHz`, `2.1 MHz`, `3.0 MHz`), range (`1–15.5 m`), pan bearing, and target (`10.5 cm`, `19.5 cm`, `100.5 cm`).
   - `measure_fls_target_extent_and_snr(...)`: measures apparent cross-range target width (testing Parnum et al.'s beamwidth broadening across `750 kHz` vs `1.2 MHz` vs `2.1/3.0 MHz` and off-boresight pan angles!) + target-to-reverberation SNR, alongside `simcal.calibrate_fls(..., levels="relative")` range-profile calibration!
2. **`tools/calibrate_open_fls.py`**:
   - `--help` exits `0` cleanly.
   - `--fetch-and-run --work-dir /tmp/open_data_cal/w5_fls --cleanup`: runs multi-frequency Oculus calibration (`750 kHz`, `1.2 MHz`, `2.1 MHz`, `3.0 MHz`) + Heriot-Watt `Marine Debris ARIS 3.0 MHz` watertank & `360°` turntable (`Zenodo 15101686`) aspect/contrast calibration against `gpusonar` (`fls_750k` + multi-frequency overrides + `MeshBVH` target), writes `docs/calibration/open_fls_multifreq_oculus_aris.{json,yaml}` + 4-panel figure `docs/figures/calibration/open_fls_multifreq_oculus_aris.png`, and deletes `/tmp/open_data_cal/w5_fls`!

### `W5-4` (`sonar-eohx`): Real `3 cm` Seabed `InSAS` + `25 cm` Bathymetry & Experimental `128`-ch `PICMUS` Calibration
1. **`tools/calibrate_open_sas.py`**:
   - `--help` exits `0` cleanly.
   - `--fetch-and-run --work-dir /tmp/open_data_cal/w5_sas --cleanup`:
     - Downloads Schmidt Ocean `FKt231024` (`Zenodo 17393662`, `CC BY 4.0`) `S0609_TempusFugit_Vertical_i3cm.tiff` (`3 cm` real SAS backscatter) + `S0609_TempusFugit_Vertical_b25cm.tiff` (`25 cm` paired bathymetry DEM), extracts flat sediment, rough volcanic slope, and acoustic shadow ROIs, runs `simcal.calibrate_sas_image` (`scintillation_index`, `cell_area_m2`, `density_per_m2`, `shadow_below_seabed_db`), builds a matching `gpusonar` `sas_minsas120` simulation over the real `25 cm` DEM patch with the calibrated speckle/shadow parameters, and quantifies real vs calibrated-sim PDF/ACF/shadow match!
     - Downloads real **experimental** `128`-channel RF/IQ water-phantom data from `zeahub/picmus` (`tools/fetch_picmus.py`), backprojects with `gpusonar` C++ `BpKernel`, runs `calibrate_sas_image` on experimental speckle + anechoic cyst shadow floor, writes `docs/calibration/open_sas_insas_picmus.{json,yaml}` + 4-panel figure `docs/figures/calibration/open_sas_insas_picmus.png`, and deletes `/tmp/open_data_cal/w5_sas`!
