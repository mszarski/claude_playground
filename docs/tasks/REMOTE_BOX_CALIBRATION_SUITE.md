# Task Specification: Turnkey Remote-Box Real-Data Calibration & Validation Suite (`CAL-1` – `CAL-3`)

This document specifies:
1. **What coding agents should build in this repository right now (`CAL-1` – `CAL-3`)** so that calibrating `gpusonar` against real recordings on a separate air-gapped or remote box is turnkey, automated, self-validating, and privacy-safe.
2. **Exact step-by-step instructions for an agent (or engineer) running on that other box** once real trial recordings are present.

Read [`docs/tasks/AGENT_EXECUTION_PLAYBOOK.md`](AGENT_EXECUTION_PLAYBOOK.md) Section 0, [`docs/REAL_DATA_CALIBRATION_PLAYBOOK.md`](../REAL_DATA_CALIBRATION_PLAYBOOK.md), [`docs/SIM_CALIBRATION.md`](../SIM_CALIBRATION.md), and [`docs/tasks/REAL_DATA.md`](REAL_DATA.md) first.

**Hard Privacy & Git Hygiene Rules (`docs/HANDOFF.md` Section 2):**
- **Never** copy raw trial recordings (`.wav`, `.h5`, `.oculus`, `.aris`, `.raw`, `.sio`, `.tdms`), proprietary sonar datasheets, or private GPS/AIS trial coordinates into the git working tree or commit them.
- Note that `.gitignore` ignores `*.h5` **only** — it does **not** ignore `.wav`, `.npz`, `.npy`, `.oculus`, `.aris`, `.yaml`, or `.png`. Always keep raw and intermediate files under an external path (e.g. `GPUSONAR_REAL_DATA_DIR=/data/trials`) and export **only** sanitized derived tables/overrides via `CAL-3`'s exporter.
- **Never** invent unknown source levels, hydrophone sensitivities, preamp gains, or firmware TVG curves and call the calibration `--levels absolute`: when end-to-end voltage-to-$\mu\text{Pa}$ gain is unconfirmed, run `--levels relative --anchor noise` (or `boundary:0`) and mark unconfirmed hardware keys `unconfirmed` in YAML.

---

## 1. Repository Tooling to Build Now (`CAL-1` – `CAL-3`)

| Package | Scope | Primary Target Files |
| --- | --- | --- |
| **`CAL-1`** | Offline bundle packer & strict pre-flight sidecar/geometry/coherence validator (catches wrong channel wiring, ADC clipping, bad sound speed, or wrong water depth *before* fitting) | `tools/pack_calibration_bundle.sh`, `tools/validate_real_sidecar.py`, `python/gpusonar/simcal.py`, `tests/python/test_validate_real_sidecar.py` |
| **`CAL-2`** | Universal raw DAQ + vehicle INS/DVL/CTD log -> non-stop-and-hop `PingRecord` `.h5` / `.wav`+sidecar ingestion pipeline + TX monitor replica deconvolution | `python/gpusonar/trial_ingest.py`, `tools/ingest_trial_log.py`, `tools/nav_adapter.py`, `tests/python/test_trial_ingest.py` |
| **`CAL-3`** | Automated 5-stage calibration orchestrator (element trim -> noise `.h5` -> NNLS boundary + sediment + compound K-clutter `k_shape`/`texture_corr_m` fit -> dual-engine `LiveChain` audit -> sanitized git-safe summary exporter) | `python/gpusonar/k_clutter_fit.py`, `tools/run_box_calibration.py`, `tests/python/test_box_calibration_pipeline.py` |

---

### Package `CAL-1`: Offline Air-Gapped Bundle Packer & Pre-Flight Sidecar / Geometry Validator

#### Step 1.1 — Offline Bundle Packer (`tools/pack_calibration_bundle.sh`)
- Create `tools/pack_calibration_bundle.sh --out /tmp/gpusonar_cal_bundle.tar.gz` (and cover `--help` in `tests/python/test_tools_help.py`):
  - Packages a clean git archive of the repository **plus** (optionally via `--with-acoustics-toolbox`) the pinned Acoustics Toolbox Fortran source tarball (`tools/build_oracles.sh` commit) and a `BOOTSTRAP.md` / `install_offline.sh` script that configures CMake with `-DSONAR_BELLHOP_SOURCE_DIR=<bundled_at>` (`D-333`) and `-DSONAR_CERES_DIR=...` so the remote box builds C++20 core, Python bindings, and `bellhop.exe` / `bellhop3d.exe` with **zero outbound internet access**.

#### Step 1.2 — Pre-Flight Recording & Sidecar Validator (`tools/validate_real_sidecar.py`)
- Build `tools/validate_real_sidecar.py` (`--wav` / `--log` / `--oculus` / `--aris` / `--raw` + `--sidecar` + optional `--nav` + `--json <report.json>`):
  1. **Header & schema consistency:** Verify `sidecar["fs"] == wav_sample_rate`, `len(sidecar["rx_positions"]) == n_channels`, right-handed SI body-frame vectors (`boresight` unit norm within `1e-4`), valid scientific-notation floats (`config._Loader`), and explicit `levels_mode` (`"absolute"` allowed **only** when `source_level_db_rms`, `sensitivity_db`, `gain_db`, and `scale` are all finite numbers and not marked `unconfirmed`).
  2. **ADC clipping & direct-path overload recovery measurement:** Scan `[t_tx, t_tx + window_s]` across all pings:
     - Measure rail-clipping fraction (`|pcm| >= 0.999 * full_scale`), saturation recovery time $t_{\text{recover}}$ after each transmit (comparing against `blanking_after_s` / `D-321` bottom-centre direct sound), DC offset per channel, and 50/60 Hz hum lines.
     - Flag dead or shorted channels (RMS `> 12 dB` below or `> 20 dB` above array median).
  3. **Acoustic geometry cross-check:**
     - On active hydrophone/flank logs: run `simcal.estimate_hydrophone_multipath_geometry` (`r_surf + r_bot` vs. stated `environment.water_depth`) and fail/warn loudly if `|H_acoustic - H_stated| > max(2.0 m, 0.08 * H_stated)`.
     - On FLS logs: run `simcal.check_fls_bottom_onset` against stated altitude and tilt.
  4. **Pairwise diffuse-noise $\operatorname{sinc}(2 f d_{ij} / c)$ spatial coherence & channel-order audit:**
     - Using silent/tail windows across all $\binom{M}{2}$ channel pairs (or adjacent/row pairs when $M > 16$), fit the first zero crossing $f_{0,ij} = c / (2 d_{ij})$ of $\operatorname{Re}\gamma_{ij}(f)$:
       - Detect **permuted/reversed ADC cables** (e.g., if channel `k` has higher coherence with channel `k+4` than `k+1`, report the exact suspected permutation!).
       - Estimate acoustic sound speed $\hat{c}_{\text{coh}}$ from array baselines and warn if `|\hat{c}_{\text{coh}} - sidecar["sound_speed"]| > 15 m/s`.

---

### Package `CAL-2`: Universal Trial Log + Sub-Ping INS/DVL/CTD Ingest & TX Monitor Replica Extraction

Create `python/gpusonar/trial_ingest.py` and CLI `tools/ingest_trial_log.py`:

1. **Multi-format clean-room DAQ reader (`trial_ingest.py`):**
   - Support:
     - Multi-channel `.wav` (16/24/32-bit PCM & IEEE float32) or directory of per-board `.wav` files (merging boards via `BoardMerger` / `pps_sample` / `reference_channel` sync tone in `libs/live/src/board_merge.cpp` and `python/gpusonar/sources/board_merge.py`!).
     - Raw interleaved binary dumps (`.bin` / `.raw_pcm` described by `{dtype: int24_le | int16_le | float32_le, header_bytes, n_channels, fs}`).
     - Existing vendor formats (`.oculus`, `.aris`, Simrad `EK80` `.raw`, Scripps `.sio`, and `GSFB` UDP packet captures).
2. **Non-stop-and-hop sub-ping navigation & CTD fusion (`tools/nav_adapter.py` integration):**
   - Accept a vehicle navigation log (`CSV`, `JSONL`, or `HDF5` mapped by a `configs/nav/<vehicle>.yaml` spec: `timestamp_ns` or `t_s`, `lat/lon/depth` or `NED`, `roll/pitch/yaw`, `NED` or body `DVL velocity`, angular `rates`, and local `sound_speed` / `CTD`).
   - **Critical for non-stop-and-hop processing:** Slice all `10–100 Hz` INS, DVL, GPS, and depth samples falling inside `[t_tx, t_tx + window_duration_s]` into `PingRecord.navigation.ins`, `.dvl`, `.gps`, `.depth` (`record.hpp` L147–L173), and set `tx_pose` at $t_{\text{tx}}$ (`omega x L` lever-arm velocity active, `D-291`)! That ensures `LiveChain`, 3-D FLS, and SAS `BpKernel` + DPCA motion autofocus run **full non-stop-and-hop sub-ping trajectory compensation** on real recordings out of the box.
   - If a CTD cast file (`depth_m, temperature_c, salinity_psu` or `speed_m_s`) is provided, convert via 75-term `TEOS-10` (`environment_feeds.teos10_sound_speed`), blend with local SVS (`cast_anchor_local`), and populate `PingRecord.environment.profile_depth` / `profile_speed` so `LiveChain` `imaging_profile: {mode: scene}` (`D-362`, `D-370`) images through the real water column automatically!
3. **Recorded TX voltage/current monitor replica extraction (`extract_tx_replica`):**
   - Real power amplifiers and Neptune T170 / piezo rings exhibit band-edge droop, phase ripple, and ring-down that cost `0.5–3 dB` of matched-filter peak SNR and raise range sidelobes if correlated against an ideal mathematical chirp.
   - When `sidecar["transmit"]["monitor_channel"]` names a dedicated ADC loopback channel, extract `[t_tx, t_tx + T + ringdown_s]`, apply optional transducer TVR pre-emphasis $H_{\text{TVR}}(f)$, normalize energy, and store as `WaveformType::Arbitrary` (`record.transmit.waveform.replica`) alongside the nominal sweep metadata!

---

### Package `CAL-3`: Automated 5-Stage Calibration Orchestrator & K-Clutter Estimator (`tools/run_box_calibration.py`)

1. **Empirical Compound K-Distribution Shape & Correlation Estimator (`python/gpusonar/k_clutter_fit.py`):**
   - `D-371` added world-frame correlated K-distributed reverberation (`k_shape` $\nu$, `texture_corr_m` $\ell_c$, `texture_tau_s` $\tau_c$), but `simcal.py` previously fitted only mean boundary `offset_db` and SAS scatterer density.
   - Implement `fit_k_clutter_texture(records_or_frames, ranges_m, bearings_rad, *, exclude_targets_mask=None)` (`confirmed` Abraham & Lyons 2002 IEEE JOE 27(4) normalized intensity moments & Blacknell 1994 log-intensity `$U$-statistic`):
     - De-trend range-dependent mean reverberation power $\bar{I}(r)$ via local median/annular windowing so propagation TL slope does not masquerade as heavy-tailed clutter.
     - Estimate effective shape $\hat{\nu}$ (`k_shape`) via both fourth-order normalized intensity moment $\frac{\langle I^2\rangle}{\langle I\rangle^2} = 2\bigl(1 + \frac{1}{\nu}\bigr)$ and log-intensity variance $\operatorname{Var}(\ln I) - \psi'(1) = \psi'(\nu)$ (with bootstrap 95% confidence interval and Kolmogorov–Smirnov $D_{\text{KS}}$ goodness-of-fit against exact $K_\nu$ CDF, capping $\hat{\nu} > 30$ as Rayleigh `k_shape: null`).
     - Estimate spatial correlation length `texture_corr_m` from the $e^{-1}$ lag of the 2-D world-projected `(x, y)` de-trended envelope autocorrelation, and temporal `texture_tau_s` from cross-ping lag-1 correlation at fixed world patches!
2. **End-to-End Orchestrator (`tools/run_box_calibration.py`):**
   - Single command running all 5 stages into `--work-dir /outside/repo/cal_run_01`:
     - **Stage 1 (Pre-flight & optional element array trim):** Runs `validate_real_sidecar.py`; if `--transponder-truth <truth.yaml>` supplies $\ge 3$ known target bearings, runs `gpusonar.calibrate.estimate_channel_errors` and saves per-channel gain/phase/delay trim.
     - **Stage 2 (Ambient noise & passive tonals):** Runs `fit_noise` on passive/pre-ping windows -> writes `noise_model.h5` + `ambient_noise.level_db`.
     - **Stage 3 (Boundary reverberation, time-spread decay & K-clutter fit):** Runs `simcal.calibrate_fls` / `calibrate_hydrophones` / `calibrate_flank_beamspace` / `calibrate_sas_image` + `fit_k_clutter_texture` (using `--backend cuda` automatically when a GPU is present on the box!).
       - *As built (`sonar-s9mc`):* the texture is fitted on the longest range run where the first boundary carries `>= 80 %` of the fitted profile; when that fit finds a K shape $\nu$, the boundary fit is redone on the same simulated bases with `calibrate_fls(..., k_shapes={0: nu})`. The profile is a median over bearings, and the median of unit-mean K intensity is `k_clutter_fit.k_median_ratio(nu)` times ln 2 (`0.7834` at $\nu = 2.5$, `-1.06 dB`; ours, from the exact K exceedance), so against Rayleigh bases a K bed reads low by that much; the refit raises the first boundary's offset by `-10 log10` of the ratio (`+1.06 dB` at 2.5) and writes `k_shape` beside it in the overrides. `--no-k-median-correction` keeps the Rayleigh-basis offset. A Rayleigh log (`k_shape: null`) is not refitted; `calibrate_fls` without `k_shapes` is unchanged bit for bit. The summary's boundary 0 carries `k_median_correction_db` when the correction was applied. The texture fit is given each band row's fitted share s of the first boundary (`k_clutter_fit.fit_k_clutter_texture(..., row_share=)`): the Rayleigh rest of a row makes the texture read as s tau + 1 - s, about nu / s^2, so the shape is solved with that model (`nu_from_log_variance_mixed`, ours) and the summary keeps `k_shape_uncorrected` and `mean_share_squared` beside it; on the hidden-K scene this moves the mean of five seeds from 2.96 to 2.51 (truth 2.5). Its 95 % interval is a block bootstrap over tiles four texture correlation lengths wide, all pings together (with one-length tiles it missed the truth at two of five seeds; the width stops growing at 3-4 lengths). The correction is exact where that boundary dominates and approximate where it mixes with another term.
     - **Stage 4 (Dual-engine `LiveChain` & Recon validation):** Replays the ingested `.h5` records through **both** Python (`gpusonar.live.LiveChain`) and C++ (`build/bin/sonar_live --replay`), verifying Python == C++ agreement, counting empirical false alarms/ping on target-free segments against `FLK-3`, and scoring range/bearing/depth residuals against any supplied AIS/GPS truth.
     - **Stage 5 (Sanitized Git-Safe Export, `--export-safe <dir>`):** Emits **only** `<trial_slug>_overrides.yaml` and `<trial_slug>_summary.json` containing dimensionless/aggregate physical constants (`offset_db`, `fit_rms_db`, `noise_level_db`, `k_shape`, `texture_corr_m`, `false_alarms_per_ping`, `track_rmse_m`, `levels_mode`), explicitly stripping all file paths, timestamps, raw sample arrays, and `lat/lon` coordinates, and running an automated assertion that zero raw/PII fields exist in the exported JSON/YAML!

#### Fitting `receive.element_errors` from Real Data (`D-421`)
- **Single point target or calibration sphere (1+ pings, 1+ positions):** Pass ingested `PingRecord`(s) and the known `[x, y, z]` world target position(s) to `gpusonar.calibrate.estimate_element_gain_phase(records, target_positions)` (least-squares rank-1 SVD of `channel_responses` against the ideal two-way steering vector). The returned `ElementGainPhase` exposes per-channel `gain`/`phase` (for `calibrate.store_calibration`) and `est.to_element_errors_config(seed=...)` giving `{gain_db_rms, phase_deg_rms, seed}` for `sonar_overrides.receive.element_errors`.
- **Multi-bearing position separation (`>= 3` bearings):** When `--transponder-truth` supplies three or more bearings, `calibrate.estimate_channel_errors(records, source_positions, planar=...)` jointly separates `gain`, `phase`, and body-frame `position`; take `[sx, sy, sz] = np.std(est.position, axis=0, ddof=1)` for `position_m_rms`.
- Keep fitted `receive.element_errors` values flagged `ours` / `unconfirmed` in YAML overrides until confirmed across multiple deployments, and export only the aggregate RMS figures (never raw trial records or coordinates).

---

## 2. Step-by-Step Runbook for the Agent Executing on the Remote Data Box

When running on the machine that holds the real recordings:

```bash
# 1. Stage paths strictly OUTSIDE the git checkout
export GPUSONAR_REAL_DATA_DIR=/data/field_trials/run_01
export CAL_WORK_DIR=/data/field_trials/run_01_work
mkdir -p "$CAL_WORK_DIR"

# 2. Build C++20 core + Python module (enable CUDA if NVIDIA GPU is present on the box)
cmake -S . -B /tmp/build-cal -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSONAR_BUILD_PYTHON=ON -DSONAR_BUILD_TESTS=ON \
  -DSONAR_ENABLE_CUDA=AUTO -DSONAR_BUILD_HOLOSCAN=OFF
cmake --build /tmp/build-cal -j4
export PYTHONPATH="$PWD/python"

# 3. Validate raw recording + sidecar + nav BEFORE fitting anything
python3 tools/validate_real_sidecar.py \
  --wav "$GPUSONAR_REAL_DATA_DIR/capture.wav" \
  --sidecar "$GPUSONAR_REAL_DATA_DIR/capture.yaml" \
  --nav "$GPUSONAR_REAL_DATA_DIR/vehicle_nav.csv" \
  --json "$CAL_WORK_DIR/preflight.json"
# STOP if preflight.json reports channel_permutation, dead_channels, clipping > 1% in window, or water_depth mismatch!

# 4. Ingest raw capture + 10-100 Hz INS/DVL/CTD into non-stop-and-hop PingRecord .h5
python3 tools/ingest_trial_log.py \
  --wav "$GPUSONAR_REAL_DATA_DIR/capture.wav" \
  --sidecar "$GPUSONAR_REAL_DATA_DIR/capture.yaml" \
  --nav "$GPUSONAR_REAL_DATA_DIR/vehicle_nav.csv" \
  --nav-map configs/nav/sprint_nav.yaml \
  --ctd "$GPUSONAR_REAL_DATA_DIR/cast01.csv" \
  --out "$CAL_WORK_DIR/trial_records.h5"

# 5. Run the 5-stage calibration, K-clutter fit, and dual-engine LiveChain audit
ln -s /tmp/build-cal build
python3 tools/run_box_calibration.py \
  --records "$CAL_WORK_DIR/trial_records.h5" \
  --scenario flank_patrol \
  --levels relative --anchor noise \
  --work-dir "$CAL_WORK_DIR" \
  --export-safe "$CAL_WORK_DIR/git_safe_export"
rm build

# 6. Verify git tree is 100% clean of raw trial files before copying back ONLY git_safe_export/*.{json,yaml}
git status --short
```

---

## 3. Mandatory Verification & Synthetic Fixture Tests (In Repo, No Real Data Required)

All tools built in `CAL-1`–`CAL-3` **must** be tested on synthetic fixtures generated on the fly in `tmp_path` so the full test suite runs in CI without private datasets:
1. **`tests/python/test_validate_real_sidecar.py`:**
   - Generate a 4-channel `.wav` + sidecar where channels `1` and `3` are swapped, channel `2` is dead (`-40 dB`), early samples clip at `1.0`, and stated `water_depth` is `50 m` while acoustic multipath bounces sum to `32 m`: assert `validate_real_sidecar.py` catches **all four** faults with exact diagnostic codes, and passes cleanly once corrected.
2. **`tests/python/test_trial_ingest.py`:**
   - Simulate a curved yawing AUV trajectory (`0.4 deg/s` yaw + `1.5 m/s` surge) into raw 24-bit interleaved PCM + `50 Hz` INS/DVL CSV + CTD cast + loopback TX monitor channel with `-2 dB` band-edge droop; ingest via `ingest_trial_log.py` into `PingRecord` `.h5`; assert `record.navigation.ins` preserves sub-ping poses, TX monitor replica recovers `+1.4 dB` matched-filter SNR over ideal chirp, and Python == C++ `LiveChain` track error stays `< 0.5 m`.
3. **`tests/python/test_box_calibration_pipeline.py`:**
   - Simulate a 6-ping cluttered FLS/Flank scenario with hidden truth (`bottom offset_db = +4.5 dB`, `noise = 42.0 dB`, `k_shape = 2.5`, `texture_corr_m = 10.0 m`); run `run_box_calibration.py` end-to-end; assert recovered `offset_db` within `±0.6 dB`, `noise` within `±0.6 dB`, `k_shape` within `[1.8, 3.5]`, `fit_rms_db < 0.5 dB`, Python == C++ `LiveChain` report equality, and zero paths/coordinates in `git_safe_export/`.
   - *As built:* the Rayleigh run (`test_hidden_strengths_and_noise_come_back`, 6 pings, seabed and surface items) carries the live-chain and export checks; the K run (`test_hidden_k_texture_comes_back`, passing since `sonar-s9mc`) runs five seeds, uses the seabed as its only boundary item and 10 pings 6 s apart (12 m of track per ping), because with the Rayleigh surface item the surface dominates the texture band and with 6 pings 1 m apart one realisation of a 10 m texture leaves a fit RMS of 1.15 dB (measured). Separating a Rayleigh surface from a K bed where both overlap is not done.
