# Real-Data Simulator Calibration Playbook

Actionable runbook for calibrating `gpusonar` scenarios to real field recordings on a machine
with access to real data (`python/gpusonar/simcal.py`, `tools/calibrate_sim.py`; companion task
specification: `docs/tasks/REAL_DATA.md`).

**Hard rules before touching real data (`docs/HANDOFF.md` Sec. 2, `docs/tasks/REAL_DATA.md`):**
- Keep all raw recordings, vendor logs, private sonar configs, and output plots **outside** the
  repository (e.g. referenced via an environment variable such as `GPUSONAR_REAL_DATA_DIR`).
  Check `git status` before every commit: `.gitignore` ignores `*.h5` but **not** `.wav`,
  `.npz`, `.npy`, `.oculus`, `.aris`, `.png`, or `.yaml`.
- Never guess unknown gains, sensitivities, or dive depths and call the resulting offsets
  `absolute`: use `--levels relative` whenever end-to-end voltage-to-pressure calibration is
  unconfirmed (`unconfirmed` keys belong in config, never in code).
- Write scientific-notation numbers in YAML with a decimal point and signed exponent
  (`20.0e+3`, `4.0e-3`, never `20.0e3` or `4e-3`; `tests/python/test_yaml_numbers.py`).

---

## 1. Decision Tree: What Real Data Do You Have?

| Data in hand | Mode & command | Levels | What is calibrated |
| --- | --- | --- | --- |
| **1a. Raw FLS element records** (`.h5` `PingRecord` container with known gains, SL, sensitivity) | `tools/calibrate_sim.py fls --log FILE.h5 --scenario SCEN --levels absolute` | `absolute` (or `relative` if gains unconfirmed) | Per-boundary `reverberation[*].offset_db` + `receiver.ambient_noise.level_db` + bottom-onset altitude check |
| **1b. Vendor FLS binary log** (Blueprint `.oculus` or SoundMetrics `.aris`) | `tools/calibrate_sim.py fls --oculus FILE.oculus ...` or `--aris FILE.aris ...` | `relative` (`--anchor boundary:0` or `noise`) | Relative boundary/noise offsets after clean-room polar decode + optional firmware TVG inversion |
| **1c. Exported FLS fan frames** (`.npz` `[frame, range, bearing]`, linear, dB, or `uint8_db` + firmware TVG) | `tools/calibrate_sim.py fls --frames FILE.npz --input-scale ... --undo-tvg-spreading X --undo-tvg-alpha-db-per-m A` | `relative` | Relative boundary/noise offsets after inverting display dB span and $X\log_{10} r + 2\alpha r$ TVG |
| **2. Sparse `1..N` hydrophone active pings** (e.g. **4 hydrophones** in `.wav` + sidecar `.yaml`, or `.h5` container) | `tools/calibrate_sim.py hydrophones --wav REC.wav --sidecar REC.yaml --scenario SCEN` (optional `--channels 0,1,2,3`) | `absolute` if SL + `sensitivity_db` + `gain_db` + `scale` confirmed, else `relative` | Per-channel matched-filter envelope NNLS (`reverberation[*].offset_db`, `ambient_noise.level_db`), early-multipath depth check, 6-pair `sinc(2fd/c)` coherence & echo bearing |
| **3. Sparse `1..N` hydrophone passive recording** (e.g. **4 hydrophones** `.wav` + sidecar `.yaml`, no transmit) | `tools/calibrate_sim.py hydrophones --wav REC.wav --sidecar REC.yaml --scenario SCEN --passive` | `absolute` if `sensitivity_db` + `gain_db` + `scale` confirmed, else `relative` | Ambient noise (`spectral_level_db_1khz`, slope, coherence model, fitted `.h5` `NoiseModel`) + 6-baseline `GCC-PHAT` vessel bearing & `ship_signature` (`D-305`) `level_offset_db` |
| **4. Exported SAS image / mosaic** (`.npy` linear power, or `.png`/`.tif` with `--display-db MIN MAX`) | `tools/calibrate_sim.py sas --image IMG --pixel DX [DY]` | `relative` (texture only) | Bare-seabed `seafloor.density` (from scintillation index & speckle correlation cell) + `shadow_below_seabed_db` |

---

## 2. YAML Sidecar Template for a 4-Hydrophone `.wav` Log

When you have a 4-channel `.wav` recorder (either standalone or 4 channels tapped from a larger
flank/Popoto array), create a sidecar `.yaml` beside the `.wav` file. Body-frame axes follow
`docs/RECORD_FORMAT.md`: `x` forward, `y` starboard, `z` down, units in SI (`m`, `s`, `Hz`, `rad`).

```yaml
# Sidecar for a 4-hydrophone WAV recording (active or passive).
# Keep outside the git worktree alongside the .wav recording.
array_id: field_quad_hydrophones
mode: flank

file: dive04_4ch.wav
fs: 96.0e+3                       # Hz; must match the WAV header sample rate
scale: 2.61                       # Volts peak corresponding to +/-1.0 full-scale PCM
sensitivity_db: -208.0            # dB re 1 V/uPa (hydrophone sensitivity before preamp)
gain_db: 43.0                     # dB fixed analogue preamp gain (or channel_gain_db: [43.0, 43.1, 42.9, 43.0])

# Exact 4-hydrophone lever arms [x, y, z] in metres in the body frame:
rx_positions:
  - [-0.0405, 0.0, 0.0]
  - [-0.0135, 0.0, 0.0]
  - [ 0.0135, 0.0, 0.0]
  - [ 0.0405, 0.0, 0.0]
boresight: [0.0, 1.0, 0.0]        # starboard look (+y); [1.0, 0.0, 0.0] for forward (+x)

pose:
  position: [0.0, 0.0, 10.0]      # NED (m): sonar at 10.0 m depth below sea surface
  rpy: [0.0, 0.0, 0.0]            # roll, pitch, yaw (rad)
  velocity: [0.0, 0.0, 0.0]

sound_speed: 1495.0               # m/s from local CTD / thermistor
environment:
  sound_speed: 1495.0
  temperature: 12.0
  salinity: 34.5
  water_depth: 35.0               # m total water depth

# Required for active pings (`calibrate_hydrophones`); omit for purely passive recordings:
transmit:
  lever_arm: [0.0, 0.0, 0.30]     # projector offset [x, y, z] (m) in body frame
  waveform:
    type: lfm                     # lfm | cw | hfm | gaussian | sampled
    f_start: 20.0e+3
    f_stop: 35.0e+3
    duration: 10.0e-3
    window_alpha: 0.1
    source_level_db_rms: 190.0    # dB re 1 uPa at 1 m, RMS (omit or use --levels relative if unknown)

pings:
  times: {first: 0.10, interval: 2.0, count: 20}   # or explicit list [0.10, 2.10, 4.10, ...]
  window: [0.0, 0.40]             # [start_after_tx_s, window_duration_s]
```

---

## 3. Four-Step Calibration Workflow

### Step 1: Geometry, Clock, and Element Sanity Checks (Before Fitting!)

Fitting scattering offsets on wrong dive geometry produces confident wrong numbers
(`docs/tasks/REAL_DATA.md` Sec. 0). Verify geometry and channel integrity first:

1. **Inspect raw tap statistics and clipping** (`tools/inspect_tap.py`):
   Verify sample rate, channel count, absence of ADC rail clipping (`|x| >= adc_full_scale`),
   and board reference sync bursts if multi-board hardware was used.
2. **FLS first-bottom-return onset (`simcal.check_fls_bottom_onset`)**:
   `calibrate_fls` automatically detects the sharp rising edge $r_{\text{onset}}$ in
   `observed_db` and compares it against the scenario's slant seafloor intercept
   $h_{\text{alt}} / \sin\theta_{\text{max\_grazing}}$. If `cal.geometry_warning` is non-empty,
   fix `environment.water_depth_m`, `platform.position[2]`, or `fov.tilt_up_deg` in your
   scenario copy **before** trusting any `offset_db`.
3. **Active hydrophone early-multipath bounce ranges (`simcal.estimate_hydrophone_multipath_geometry`)**:
   On omnidirectional hydrophones, the first surface return arrives at $r_{\text{surf}} \approx z_{\text{sonar}}$
   and the first bottom return at $r_{\text{bot}} \approx H - z_{\text{sonar}}$ (so
   $r_{\text{surf}} + r_{\text{bot}} = H$). `calibrate_hydrophones` runs this check automatically
   and populates `cal.geometry_warning` and `cal.diagnostics["multipath_geometry"]`. If
   `estimated_water_depth_m` disagrees with the scenario's `water_depth_m`, pass
   `--water-depth <measured_m>` or update the scenario YAML.
4. **Pairwise inter-hydrophone diffuse coherence (`simcal.compute_pairwise_coherence`)**:
   For $M = 4$ hydrophones ($\binom{4}{2} = 6$ pairs), the tail window's real coherence should
   follow isotropic diffuse noise $\operatorname{sinc}(2 f d_{ij} / c)$ (typically
   `isotropic_rms_residual < 0.25`).
   - If one channel has near-zero coherence with all others: dead/disconnected preamp channel
     (exclude it via `--channels`).
   - If the zero crossings of $\operatorname{Re}\gamma_{ij}(f)$ are systematically stretched:
     element spacing $d_{ij}$ or channel ordering in `rx_positions` is wrong, or `sound_speed`
     needs `--fit-sound-speed`.
5. **Element gain/phase/position trim (`python/gpusonar/calibrate.py`, optional)**:
   If the trial includes pings against a strong transponder or corner reflector at three or
   more known bearings, run `calibrate.estimate_channel_errors(records, source_positions)` and
   `calibrate.store_calibration(rec, errors)` prior to beamforming.

---

### Step 2: Run `tools/calibrate_sim.py`

Always run a synthetic self-check on your copied scenario first (simulate hidden offsets and
confirm `calibrate_sim.py` recovers them within ~1 dB), then run on the real log:

```bash
# Branch 1a: Raw FLS container (.h5)
python3 tools/calibrate_sim.py fls \
  --log "$GPUSONAR_REAL_DATA_DIR/dive12.h5" \
  --scenario "$GPUSONAR_REAL_DATA_DIR/my_fls_dive.yaml" \
  --levels absolute \
  --out-overrides "$GPUSONAR_REAL_DATA_DIR/dive12_overrides.yaml" \
  --plot "$GPUSONAR_REAL_DATA_DIR/dive12_fit.png"

# Branch 1b: Blueprint Subsea .oculus or SoundMetrics .aris vendor log
# (clean-room binary parsers: liboculus BSD-3 spec / SoundMetrics ARIS SDK spec, via secondary)
python3 tools/calibrate_sim.py fls \
  --oculus "$GPUSONAR_REAL_DATA_DIR/dive12.oculus" \
  --scenario "$GPUSONAR_REAL_DATA_DIR/my_oculus_dive.yaml" \
  --anchor boundary:0 \
  --undo-tvg-spreading 20.0 \
  --undo-tvg-alpha-db-per-m 0.22 \
  --out-overrides "$GPUSONAR_REAL_DATA_DIR/dive12_overrides.yaml" \
  --plot "$GPUSONAR_REAL_DATA_DIR/dive12_fit.png"

python3 tools/calibrate_sim.py fls \
  --aris "$GPUSONAR_REAL_DATA_DIR/inspection.aris" \
  --scenario "$GPUSONAR_REAL_DATA_DIR/my_aris_dive.yaml" \
  --display-db-span 80.0 \
  --anchor boundary:0 \
  --out-overrides "$GPUSONAR_REAL_DATA_DIR/aris_overrides.yaml"

# Branch 1c: Exported 8-bit dB fan frames (.npz) with firmware TVG baked in
python3 tools/calibrate_sim.py fls \
  --frames "$GPUSONAR_REAL_DATA_DIR/exported_fan.npz" \
  --scenario "$GPUSONAR_REAL_DATA_DIR/my_fls_dive.yaml" \
  --input-scale uint8_db --display-db-span 45.0 \
  --undo-tvg-spreading 30.0 --undo-tvg-alpha-db-per-m 0.04 \
  --anchor boundary:0 \
  --out-overrides "$GPUSONAR_REAL_DATA_DIR/fan_overrides.yaml"

# Branch 2: Active 4-hydrophone recording (.wav + sidecar .yaml, or 4-ch subset of 8-ch .h5)
python3 tools/calibrate_sim.py hydrophones \
  --wav "$GPUSONAR_REAL_DATA_DIR/dive04_4ch.wav" \
  --sidecar "$GPUSONAR_REAL_DATA_DIR/dive04_4ch.yaml" \
  --scenario "$GPUSONAR_REAL_DATA_DIR/my_popoto_dive.yaml" \
  --channels 0,1,2,3 \
  --out-overrides "$GPUSONAR_REAL_DATA_DIR/dive04_overrides.yaml" \
  --out-diagnostics "$GPUSONAR_REAL_DATA_DIR/dive04_diag.json" \
  --plot "$GPUSONAR_REAL_DATA_DIR/dive04_fit.png"

# Branch 3: Passive 4-hydrophone recording (ambient noise + vessel radiator bearing/excess)
python3 tools/calibrate_sim.py hydrophones \
  --wav "$GPUSONAR_REAL_DATA_DIR/passive_4ch.wav" \
  --sidecar "$GPUSONAR_REAL_DATA_DIR/passive_4ch.yaml" \
  --scenario popoto_passive_moving_ships \
  --passive \
  --noise-model-out "$GPUSONAR_REAL_DATA_DIR/fitted_noise.h5" \
  --out-overrides "$GPUSONAR_REAL_DATA_DIR/passive_overrides.yaml" \
  --out-diagnostics "$GPUSONAR_REAL_DATA_DIR/passive_diag.json" \
  --plot "$GPUSONAR_REAL_DATA_DIR/passive_psd.png"

# Branch 4: SAS image texture & shadow floor
python3 tools/calibrate_sim.py sas \
  --image "$GPUSONAR_REAL_DATA_DIR/mosaic.png" \
  --pixel 0.03 \
  --display-db -15.0 25.0 \
  --out-overrides "$GPUSONAR_REAL_DATA_DIR/sas_overrides.yaml"
```

---

### Step 3: Inspect Residuals & Diagnostics

Do not accept `--out-overrides` blindly; read the console report, `--plot`, and `--out-diagnostics`:

| Symptom in fit / plot | Physical root cause | Action to take |
| --- | --- | --- |
| `rms_residual_db < 2.0 dB`, `geometry_warning: null`, smooth residual across range | Good physical match: boundary scattering model + noise floor explain the observed decay | Proceed to Step 4 |
| `WARNING (geometry)` or sharp step between observed and fitted curve at near range | Scenario `water_depth_m`, `platform.position[2]` (sonar depth), or FLS `tilt_up_deg` / pitch disagrees with true altitude | Update dive geometry (or pass `--water-depth`) and re-run Step 2 |
| Observed profile is much flatter in range than simulated basis (`rms_residual_db > 4 dB`, monotonic tilt) | Firmware receiver TVG ($X\log_{10} r + 2\alpha r$) is still baked into the frames, or water absorption (`temperature_c`, `salinity_psu`) is wrong | Pass `--undo-tvg-spreading` (try `20`, `30`, or `40` per vendor manual) and `--undo-tvg-alpha-db-per-m`, or fix CTD temperature/salinity |
| Near-grazing slope differs from steep-grazing slope even with true geometry & no TVG | Seafloor scattering does not follow `lambert` $\sin^2\theta$ (e.g. silt volume scattering or rough sand critical angle) | Switch `reverberation[0]` to `{model: fluid_sediment, sediment: fine_sand}` (or fit backscatter vs grazing with `tools/fit_sediment.py`) |
| Boundary or `ambient noise: not constrained by this log` (`share < 10%`) | That term never reaches 10% of total power at any range in the window | Expected when reverberation masks noise everywhere (or vice versa); `overrides()` leaves unconstrained terms unchanged. Calibrate noise from a passive stretch instead |
| Passive `directional_source_detected: true` with `dominant_source_bearing_deg` and `excess_tonal_or_ship_db > 3 dB` | A localized vessel or machinery source dominates raw PSD; `calibrate_passive_hydrophones` automatically projected `P_perp` orthogonal to that steering vector so `ambient_noise` was fitted to the clean ocean background | Copy `diagnostics["suggested_ship_source"]` into your scenario's `sources:` list (`type: ship_signature`, `D-305`; note 1-D line arrays have port/starboard cone ambiguity `port_starboard_ambiguous: true`, whereas 2-D/3-D 4-hydrophone arrays resolve $360^\circ$) |

---

### Step 4: Apply `--out-overrides` and Validate Downstream Chain

1. **Load calibrated scenario and verify closed-loop background match**:
   ```python
   from gpusonar.config import load_scenario_config, load_yaml
   from gpusonar.sim import run_scenario

   overrides = load_yaml("dive04_overrides.yaml")
   cfg = load_scenario_config("my_popoto_dive.yaml", overrides)
   sim_records = run_scenario(cfg).records
   ```
   Re-observe `sim_records` with `simcal.observe_records` (FLS) or
   `simcal.observe_hydrophone_records` (hydrophones) and confirm the simulated profile tracks
   the real background within `rms_residual_db` (~1–2 dB).
2. **Validate live detector/tracker parity (`tools/sonar_live.py`)**:
   For Popoto / flank recordings, run `tools/sonar_live.py` with **both** `--engine python` and
   `--engine cpp` (`docs/tasks/REAL_DATA.md` Sec. 4 item 7) and compare:
   - `report.jsonl` parity between Python and C++ engines (`tests/python/test_live_cpp.py`),
   - background false-alarm rate per ping against `chain.cfar.false_alarms_per_ping`,
   - known-target `snr_db`, range, and bearing against the calibrated scenario rehearsal.

---

## 4. What Scalar Offsets Cannot Calibrate (Engineering Limits)

`calibrate_fls` and `calibrate_hydrophones` solve a non-negative linear combination of boundary
scattering strengths (`offset_db`) and stationary noise (`level_db`). They **cannot** fix:

1. **Unknown dynamic AGC or proprietary non-linear display compression**: if vendor software
   applied frame-adaptive histogram equalisation, local contrast stretching, or undocumented
   time-varying gain, linear-in-power superposition breaks. Export raw/linear acoustic data or
   known-span dB frames instead.
2. **Clipped ADCs and transmit-overload recovery transients**: saturated samples lose energy
   non-linearly. Drop overloaded near-range samples via `blanking_m` during calibration, and
   configure `receive.overload` (`python/gpusonar/sim/receiver.py`) in the sonar YAML to
   simulate front-end saturation explicitly.
3. **3-D bathymetric ridges, wrecks, and sloping seafloors**: `reverberation` basis runs assume
   horizontally uniform boundaries at `boundary_z`. A rising shoal or quay wall creates a
   localized range hump that scalar `offset_db` should **not** fit; model known topography via
   a scenario `bathymetry:` grid or `scene:` `seafloor` item (`docs/SIM_CALIBRATION.md`).
4. **Non-Lambert angular scattering laws**: a scalar `offset_db` shifts a boundary's curve up
   or down uniformly in dB; it does not bend the grazing-angle law. When residual tilt persists
   after confirming geometry and TVG, choose a physical `fluid_sediment` or
   `bubble_layer_surface` model (`tools/fit_sediment.py`).
5. **Heavy-tailed impulsive noise in active fits**: active range-profile calibration sets
   Gaussian `level_db`. When snapping shrimp or ice cracking skews CFAR tails, fit a passive
   recording with `tools/fit_noise.py RECORDING --tail auto --out noise_model.h5` (or
   `calibrate_sim.py hydrophones --passive --noise-model-out noise_model.h5`) so the simulator
   replays the empirical K / alpha-stable tail (`receiver.ambient_noise: {model: fitted, ...}`).
6. **Unlogged platform motion on under-way recordings**: a WAV sidecar carries a single static
   `pose`; under-way recordings with turn/pitch manoeuvres require per-ping poses stamped in
   an `.h5` container (`docs/tasks/REAL_DATA.md` Sec. 2.2).


---

## 5. `16–64+` Channel Flank Arrays (`flank`) & Repeatable Open-Data Reference Scripts (`D-313`)

When a horizontal flank or bottom array has enough elements (`16–64+` channels, such as `popoto_long_range` `1×32` / `3×32` or `SWellEx-96` `27`-ch `HLA North` / `55`-ch dual `HLA`) to form narrow horizontal beams, calibrate in **`[range, bearing]` beam space** in addition to element space. (What the `SWellEx-96` run did and did not show, 2026-12-03: the 1 kHz noise level agrees because the simulation's wind and shipping were chosen to match it, the slope and band-centre level do not; every array was inside its near field and `HLA South`'s bearings disagree with the GPS by `44` to `66°`; the active beam-space check is synthetic. `docs/OPEN_DATASETS_FOR_CALIBRATION.md` Sec. 5.)

```bash
# Active 16..64+ ch beam-space reverberation + noise + azimuthal clutter anisotropy fit:
PYTHONPATH=python python3 tools/calibrate_sim.py flank \
  --log /path/to/flank_pings.h5 --scenario configs/scenarios/popoto_12km.yaml \
  --n-beams 61 --fov-deg 120 --out /tmp/flank_overrides.yaml --plot /tmp/flank_fit.png
```

For passive `16–64+` channel arrays (`.sio`, `.sio.gz`, `.wav`, or `.h5`), call `gpusonar.simcal.calibrate_passive_array_btr(...)` (`python/gpusonar/simcal_array.py`), which forms conventional `DAS` and diagonally-loaded `MVDR` Bearing-Time Records (with optional spherical near-field `range_focus_m`), tracks narrowband tonal combs, projects out rank-$K$ ship interferers, and fits ambient noise PSD + pairwise $\operatorname{sinc}(2fd_{ij}/c)$ coherence across all $\binom{M}{2}$ baselines.

### Repeatable End-to-End Real Open-Data Reference Runs

To reproduce our four real-data calibration benchmarks from scratch on any machine with internet access (each script downloads into `/tmp/open_data_cal/...` and cleans up raw files automatically with `--cleanup`):

```bash
PYTHONPATH=python OMP_NUM_THREADS=1 python3 tools/calibrate_open_arrays_32plus.py --fetch-and-run --cleanup
PYTHONPATH=python OMP_NUM_THREADS=1 python3 tools/calibrate_open_4hydrophone.py   --fetch-and-run --cleanup
PYTHONPATH=python OMP_NUM_THREADS=1 python3 tools/calibrate_open_fls.py           --fetch-and-run --cleanup
PYTHONPATH=python OMP_NUM_THREADS=1 python3 tools/calibrate_open_sas.py           --fetch-and-run --cleanup
```
