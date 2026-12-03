# Calibrating the simulator to real data

So that a simulated scene has the background of a real one: the right seabed and surface
strengths, the right noise, the right speckle. This is separate from calibrating a real
array's channels (`calibrate.py`).

For a step-by-step field runbook (decision tree, 4-hydrophone `.wav` sidecar template,
geometry checks, residual diagnostics, and engineering limits), read
`docs/REAL_DATA_CALIBRATION_PLAYBOOK.md`.

![Method](architecture/sim_calibration.png)

Code: `python/gpusonar/simcal.py`. Tool: `tools/calibrate_sim.py`. Tests:
`tests/python/test_simcal.py` and `tests/python/test_simcal_hydrophones_and_vendor.py`, where
logs are simulated or packed in vendor formats with hidden settings and the calibration has
to find them.

## A forward-looking sonar log

```bash
# raw element data as ping records, true gains: absolute levels
tools/calibrate_sim.py fls --log dive12.h5 --scenario my_dive --levels absolute --out my_dive_cal.yaml --plot fit.png

# frames beamformed by the sonar's own software (.npz with intensity [frame, range, bearing], ranges, bearings_deg)
tools/calibrate_sim.py fls --frames dive12.npz --scenario my_dive --anchor boundary:0 --out my_dive_cal.yaml

# clean-room vendor FLS binary logs (Blueprint Subsea .oculus or SoundMetrics ARIS .aris) + firmware TVG inversion
tools/calibrate_sim.py fls --oculus dive12.oculus --scenario my_dive --anchor boundary:0 --undo-tvg-spreading 20.0 --out my_dive_cal.yaml
tools/calibrate_sim.py fls --aris dive12.aris --scenario my_dive --display-db-span 80.0 --anchor boundary:0 --out my_dive_cal.yaml
```

`--scenario` is a scenario file describing the dive: which sonar, at what depth and
attitude, in how much water, and which boundaries scatter (its `reverberation` list).
Copy the nearest shipped one and set those first; the calibration fits strengths, not
geometry.

**Automatic bottom-onset geometry check (`check_fls_bottom_onset`).** Before trusting fitted
offsets, `calibrate_fls` detects the rising edge of the first seafloor return in the observed
profile and compares it with the scenario's implied slant onset range
$h_{\text{alt}} / \sin\theta_{\text{max\_grazing}}$. When they disagree significantly,
`FlsCalibration.geometry_warning` (and `report()`) flags the altitude/tilt mismatch so wrong
metadata is never silently absorbed into `-15 dB` strength offsets (`docs/tasks/REAL_DATA.md`
Sec. 0).

**Vendor binary logs and display/TVG inversion.**
- `read_oculus_frames(path)` parses Blueprint Subsea `.oculus` logs (`oculusId == 0x4f53`
  synchronization, `OculusSimplePingResult` `msgId == 0x23` v1 and v2 polar `uint8`/`uint16`/`uint32`
  frames, `int16 * 0.01 deg` bearings; our own parser of the packet layout as described for UW-APL `liboculus` `BSD-3`,
  `via secondary`; what of `liboculus` was opened is not recorded in the tree: provenance not recorded).
- `read_aris_frames(path)` parses SoundMetrics `ARIS` `.aris` logs (`0x00534c46` = `"FLS\0"`
  1024-byte `DFH` header, 1024-byte frame headers, `48/64/96/128`-beam `uint8` dB polar samples;
  our own parser of the layout in the SoundMetrics public ARIS SDK specification, `via secondary`; what of the SDK was
  opened is not recorded in the tree: provenance not recorded).
- `observe_tvg_corrected_frames` inverts 8-bit/16-bit display dB curves (`--input-scale
  uint8_db --display-db-span SPAN`) and firmware-applied receiver TVG
  $X \log_{10} r + 2\alpha r$ (`--undo-tvg-spreading X --undo-tvg-alpha-db-per-m A`) before
  NNLS fitting.

**How.** The simulator is linear in each contribution: twice the bottom strength gives
twice the bottom's power at every range. Each boundary and the noise are simulated alone,
imaged exactly as the log is, and reduced to a range profile (median over bearings, which
ignores targets). The log's profile is then fitted as a non-negative sum of them. The
factors, in dB, are how far each term must move.

**Absolute or relative.**

| The log has | What comes out |
| --- | --- |
| Absolute levels: raw samples in volts with the true front-end gains, and the sonar config's source level and sensitivity are the real ones | `offset_db` for each boundary and the ambient noise level, each absolute |
| Relative levels: an unknown overall gain (exported frames, `.oculus`/`.aris` logs, images, a log with unknown gains) | Only the differences between terms. One term is held where the scenario has it (`--anchor noise` or `--anchor boundary:0`) and the rest are placed relative to it |

Frames from another system's beamformer are always treated as relative: its processing
gain is not known.

**What it does not guess.** A term that never reaches a tenth of the profile at any range
is reported as not constrained and left as the scenario has it. A log taken where noise
never shows cannot set the noise.

**Check (simulated log; `test_simcal.py`).** A log made with the bottom 6 dB stronger, the
surface 4 dB weaker and noise at 38 dB, with targets in it, six pings:

| Quantity | Hidden | Found |
| --- | --- | --- |
| Bottom strength offset | +6.0 dB | +5.9 dB |
| Surface strength offset | −4.0 dB | −4.0 dB |
| Ambient noise level | 38.0 dB re 1 µPa²/Hz | 38.6 dB |
| Misfit of the fitted profile | — | 0.16 dB RMS |

(As the test prints at the tree of D-181, CPU, 2026-11-24: `pytest tests/python/test_simcal.py -s`. This table
read +6.1 dB, 38.0 dB and 0.17 dB RMS when first written; which change moved it was not traced.)

With the same log multiplied by an unknown 37 dB, the difference between bottom and
surface offsets is still found to within 1.5 dB. This is the method checking itself: the
"real" log came from the same simulator, so model error (a seabed that is not Lambert, a
beam pattern that is not the config's) is not in these numbers. On a real log the misfit
curve (`--plot`) is where that shows.

**Using the result.**

```python
from gpusonar.config import load_scenario_config, load_yaml

cfg = load_scenario_config("my_dive", load_yaml("my_dive_cal.yaml"))
```

## Sparse `1..N` hydrophone logs (active & passive)

When a real trial only records a handful of hydrophones (for instance a **4-hydrophone**
`.wav` + sidecar `.yaml` or a 4-channel subset of a flank/Popoto `.h5` container), narrow
horizontal fan beamforming (`recon.fan_image`) is unavailable (`docs/tasks/REAL_DATA.md`
Sec. 2.1). `calibrate_hydrophones` and `calibrate_passive_hydrophones` calibrate directly on
`1..N` channels:

```bash
# Active 4-hydrophone .wav + sidecar .yaml (or --log FILE.h5 --channels 0,1,2,3)
tools/calibrate_sim.py hydrophones --wav rec4ch.wav --sidecar rec4ch.yaml \
  --scenario popoto_trial_100m --out-overrides hydro_cal.yaml --plot hydro_fit.png

# Passive 4-hydrophone .wav + sidecar .yaml (ambient noise + vessel radiator TDOA)
tools/calibrate_sim.py hydrophones --wav passive4ch.wav --sidecar passive4ch.yaml \
  --scenario popoto_passive_moving_ships --passive \
  --noise-model-out fitted_noise.h5 --out-overrides passive_cal.yaml
```

- **Active mode (`calibrate_hydrophones`)**: slices the simulated sonar array to the exact
  `M_real` hydrophone lever arms (`rx_positions`), matched-filters each channel (`LFM`, `HFM`,
  `CW`, or `sampled`) without spatial beamforming, computes the Rayleigh-unbiased multi-ping
  multi-channel median intensity curve $I_{\text{obs}}(r) = \operatorname{median}(|y|^2) / \ln 2$,
  checks early surface/bottom bounce arrival ranges (`estimate_hydrophone_multipath_geometry`)
  and $\binom{M}{2}$-pair isotropic `sinc(2 f d / c)` coherence + GCC-PHAT echo bearing
  (`compute_pairwise_coherence`), and fits `reverberation[*].offset_db` and
  `receiver.ambient_noise.level_db` via spike-filtered NNLS (`ours`).
- **Passive mode (`calibrate_passive_hydrophones`)**: wraps `gpusonar.sim.noise_fit.fit`,
  solves broadband `GCC-PHAT` delays across all $\binom{M}{2}$ baselines ($\mathbf{d}_{ij}\cdot\hat{\mathbf{u}}/c = \tau_{ij}$)
  to detect any dominant directional radiator (`dominant_source_bearing_deg`,
  `tdoa_consistency_rms_s`), projects the cross-spectral matrix orthogonal to a detected
  radiator so `spectral_level_db_1khz` and `spectral_slope_db_per_decade` remain unbiased, and
  emits excess ship/tonal level for `sources:` `ship_signature` (`D-305`) placement (`ours`).

## A SAS image

```bash
tools/calibrate_sim.py sas --image mosaic.npy --pixel 0.03                       # linear power
tools/calibrate_sim.py sas --image mosaic.png --pixel 0.03 --display-db -15 25   # a picture linear in dB over that range
```

Exported SAS images are relative and usually flattened in range, so there is no range
profile to fit. The texture is still there:

| Measured on bare seabed | Gives |
| --- | --- |
| Scintillation index (variance of intensity over mean squared) | scatterers per resolution cell, 2 / (SI − 1): 1.0 is fully developed speckle |
| Width of the speckle's autocorrelation | the resolution cell's area, so a density per square metre |
| Mean of the darkest small tiles against the seabed | how far shadows lie below the seabed: the noise and sidelobe floor |

Bare seabed is found automatically: blocks at the median level with ordinary statistics.

**Check (simulated images).** Seabeds of 400 and 6000 scatterers per square metre imaged
with the MINSAS-class sonar: densities found 620 and 8000, cell area 5.6 to 6.6 cm²
(design 5.2 cm²). Within a factor of 1.6. Developed speckle only says "a few per cell or
more"; the tool caps the density it asks of the simulator at 5000 per square metre.

**Limits.**
- A picture that was clipped or compressed for display has lost part of its statistics;
  the tool says when the darkest pixels sit at the floor.
- Speckle statistics need the image at close to full resolution. A mosaic resampled to
  coarse pixels averages speckle away and reads as developed whatever the seabed.
- Nothing here sets absolute levels from a SAS image, by design.
