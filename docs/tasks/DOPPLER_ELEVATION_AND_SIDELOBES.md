# Task: Winning-Hypothesis 3-D Doppler Elevation, SBL DOA, and Sidelobe Prominence Guards

Package `D-369` (issue `sonar-7ub7`, resolving `sonar-itzy`, `sonar-ef64`, and `sonar-wntj`), implemented equally in
Python (`python/gpusonar/live.py`, `detect.py`, `doppler.py`, `elevation.py`) and C++ (`libs/live` across
`Backend::Host`, `Backend::Cuda`, and `Backend::Metal`, plus `sonar_live` CLI option parity).

## 1. What got worse, is traded off, or remains unconfirmed (read first)

1. **Per-ping pulse-compression cost on pings with multiple distinct radial-velocity detections (`sonar-itzy`, ours).**
   When `doppler.mode: sweep_bank` runs together with stacked-row `elevation` or `doa: sbl`, each unique winning
   Doppler hypothesis index $h^*$ among the ping's surviving detections (and $\pm 1$ adjacent hypothesis gates in SBL)
   compresses a cached copy of the raw multi-row record through `compress_with_cached_filter(..., h^*, backend)`. On a
   single-mover ping ($1$ unique $h^*$) this adds one bank-cached FFT compression pass; on a multi-mover ping with $K$
   distinct radial speeds it adds $K$ cached passes (bounded by `elevation.max_detections` and `sbl.max_gates`). When
   `doppler.mode: off`, zero extra passes run and all outputs remain bit-for-bit unchanged.
2. **Close, much weaker contacts inside a dominant echo's range-bearing-Doppler sidelobe skirt (`sonar-ef64`,
   `doppler.sidelobe_veto_db: 20.0`, ours).** A genuine second contact that lies simultaneously inside a stronger
   contact's mismatched LFM Fresnel range skirt ($\Delta R \le 1.5 |\Delta r| T + 2 \Delta R_{\text{cell}}$ on the
   mainlobe, or $\Delta R \le \max(f_{\max} T / B, 1.5 T)|\Delta r| + \frac{1}{2} L_{\text{ap}} |\Delta \sin b| +
   2 \Delta R_{\text{cell}}$ off-beam) **and** sits more than `sidelobe_veto_db` (`20.0 dB` off-beam;
   $\max(-20\log_{10} M(\pi B T \Delta r / c) - 6\text{ dB}, 15\text{ dB})$ on-beam) below that dominant peak is
   suppressed together with chirp and cross-beam sidelobes. Weaker contacts outside that skirt (such as a `26.5 dB`
   weaker mover at `16 deg`, `1030 m`, `+2.0 m/s` alongside a `+64.6 dB` mover at `0 deg`, `860 m`, `-8.0 m/s`) are
   retained without loss. Set `doppler.sidelobe_veto_db: 0.0` (or `false`) to disable.
3. **Weak CW tone movers within `< 12 dB` of local far-sidelobe reverberation leakage (`sonar-wntj`,
   `doppler.tone_ridge_veto_db: 12.0`, ours).** Under platform horizontal motion ($|\mathbf{v}_{\text{horiz}}| > 0$)
   with `tone_lobe_notch: auto`, step 4c of `tone_stage` calibrates each lag's stationary backscatter density from the
   steered beams' own-ship ridge powers and vetoes candidate tone groups whose peak power sits less than `12.0 dB`
   above the $2\pi$-integrated array-factor $\times$ tone-window reverberation prediction. A genuine mover at the same
   lag whose cell power is `< 12 dB` above integrated sidelobe reverberation leakage can be suppressed. Still-platform
   runs ($|\mathbf{v}_{\text{horiz}}| = 0$) and explicit `tone_lobe_notch: off` runs are untouched bit-for-bit. Set
   `doppler.tone_ridge_veto_db: 0.0` (or `false`) to disable.
4. **Native Apple Silicon Metal execution (`Backend::Metal`, unconfirmed).** `compress_with_cached_filter_metal` in
   `libs/live/src/live_metal.mm` and shader/dispatch contract tests (`tests/cpp/test_metal.cpp`, `7/7` passed;
   `tests/python/test_metal_backend.py`, `17/17` passed) are verified on Linux host fallback, while execution on
   physical Apple Silicon hardware remains `unconfirmed` (`D-296`, `D-315`).

## 2. Signal Models and Architecture

### 2.1 Winning-Hypothesis Complex Demodulation (`sonar-itzy`)

An LFM sweep of bandwidth $B = |f_1 - f_0|$, duration $T$, and center frequency $f_c = \frac{1}{2}(f_0 + f_1)$
reflected from a contact with radial range rate $r$ (opening positive) arrives time-scaled by

$$\eta(r) = \frac{c - r}{c + r}$$

(`confirmed` in `libs/sim/include/sonar/sim/synth_kernel.hpp` and `libs/live/src/doppler.cpp`). Correlating a fast
mover ($B T |r| / c \gg 1$) against the unstretched $0\text{ m/s}$ replica leaves a quadratic phase error
$\phi = \pi B T |r| / c$ whose peak amplitude loss $-20 \log_{10} M(\phi)$ exceeds `15–45 dB` on `0.5–1.0 s`,
`2–4 kHz` flank sweeps (`ours`, Fresnel mismatch `sweep_mismatch`).

Previously, `sweep_bank` formed the combined detection map `fine[b, r]` and winning hypothesis index `which[b, r]`,
but both stacked-row 3-D `elevation` and `doa: sbl` read the $0\text{ m/s}$ compressed record:

- **Detection hypothesis retention**: `Detection` (`libs/live/include/sonar/live/detections.hpp`,
  `python/gpusonar/detect.py`) records `doppler_hypothesis` ($h^*$, `-1` when not from `sweep_bank`) alongside
  `range_rate` ($r_{h^*}$).
- **Backend-agnostic cached hypothesis decompression**: `compress_with_cached_filter` (`doppler_batched.{hpp,cpp}`,
  `doppler_cuda.cu`, `live_metal.{hpp,mm}`) pulse-compresses all channels of a multi-row `PingRecord` with the cached
  Doppler transfer function $H_{h^*}^*(\omega)$ on `Backend::Host`, `Backend::Cuda`, or `Backend::Metal`. Per ping,
  `LiveChain` (`libs/live/src/chain.cpp`, `python/gpusonar/live.py`) caches compressed records by $h^*$ across both SBL
  DOA and stacked-row elevation.
- **SBL DOA gate scaling (`libs/live/src/doa.cpp`, `python/bindings/bind_live.cpp`)**: Gates group detections by range
  and $|h_j - h_{\text{leader}}| \le 1$, extract complex snapshots from `record_for_hypothesis(h_{\text{leader}})`,
  and pass `doppler_scale = \eta(r_{h^*})` to `gate_frame`, scaling the FFT active band
  $[\eta f_{\text{lo}}, \eta f_{\text{hi}}]$ and steering phases $2\pi (\eta f_k)\tau_{m,g}$.
- **Stacked-row 3-D elevation (`libs/live/src/elevation.cpp`, `python/gpusonar/elevation.py`)**: `ElevationHit`
  carries `doppler_scale = \eta(r_{h^*})`, `estimate_elevation` batches `recon::backproject` per unique hypothesis
  `PingRecord*` across all stacked rows on the active backend, and `rms_wavenumber(\eta f_{\text{low}},
  \eta f_{\text{high}}, c)` scales the vertical interferometric phase-to-elevation CRB variance so `elevation_deg`,
  `elevation_sigma_deg`, and `depth_m` account for the Doppler-shifted carrier.

### 2.2 `sweep_bank` Cross-Doppler & Fresnel Chirp Sidelobe Prominence Guard (`sonar-ef64`)

`filter_sweep_bank_sidelobes` (`libs/live/src/doppler.cpp`, `python/gpusonar/doppler.py`; default
`doppler.sidelobe_veto_db = 20.0`, CLI `doppler_sidelobe_veto_db`) sorts detections strongest-first by `snr_db` and
checks each weaker detection $q$ ($\Delta\text{SNR} = \text{SNR}_0 - \text{SNR}_q > 0$, range gap $\Delta R \ge 0$,
sine-bearing separation $\Delta u = |\sin b_q - \sin b_0|$, rate difference $\Delta r = |r_q - r_0|$) against the
detector plan's bearing sidelobe envelope $e_b(\Delta u)$ (`ours`):

1. **Mainlobe residual-chirp skirt ($e_b(\Delta u) \ge 1$, $\Delta r > 0$)**: within
   $\Delta R \le 1.5\,\Delta r\,T + 2\,\Delta R_{\text{cell}}$, veto $q$ when
   $\Delta\text{SNR} \ge \max\!\left(-20\log_{10} M(\pi B T \Delta r / c) - 6.0,\; 0.75\,\text{veto}_{\text{dB}}\right)$.
2. **Off-beam Doppler-coupled sidelobe skirt ($e_b(\Delta u) < 1$)**: within
   $\Delta R \le \max(f_{\max} T / B,\; 1.5 T)\Delta r + \frac{1}{2} L_{\text{ap}}\Delta u + 2\,\Delta R_{\text{cell}}$,
   veto $q$ when $\Delta\text{SNR} \ge \max\!\left(-10\log_{10}(e_b(\Delta u)\cdot\text{margin}),\;
   \text{veto}_{\text{dB}}\right)$.

### 2.3 CW Tone Reverberation-Ridge Prominence Guard (`sonar-wntj`)

Step 4c of `tone_stage` (`libs/live/src/doppler.cpp`; default `doppler.tone_ridge_veto_db = 12.0`, CLI
`doppler_tone_ridge_veto_db`, active when $|\mathbf{v}_{\text{horiz}}| > 0$ and `tone_lobe_notch: auto`) models
far-sidelobe leakage of stationary 360-degree reverberation into Doppler rates $r_k \in [-|\mathbf{v}|, +|\mathbf{v}|]$
(`ours`):

$$P_{\text{leak}}(b, r_k, l) = \int_{-\pi}^{\pi} \hat{I}(\theta, l)\,|AF(\sin\theta - \sin b)|^2\,W_{\text{tone}}\!\left(|r_k - r_{\text{still}}(\theta)|\right)\,d\theta$$

where $r_{\text{still}}(\theta) = -(v_f \cos\theta + v_a \sin\theta)$, $|AF(\Delta s)|^2$ is the aperture-weighted
array factor, $W_{\text{tone}}(|\Delta r|)$ is the monotone power envelope of the tone window, and $\hat{I}(\theta, l)$
is calibrated at each lag $l$ from the steered beams' own-ship ridge powers $P_{\text{own}}(b, l) / C_{\text{own}}(b)$
(with median isotropic fallback outside the steered fan). A candidate tone group is vetoed when
$P(b, k, l) < 10^{\text{ridge\_veto\_db}/10}\,P_{\text{leak}}(b, r_k, l)$.

## 3. Measured Benchmarks (`ours`)

All numbers below were measured in this worktree across Python and C++ host runs (`tests/python/test_doppler_elevation_sbl.py`,
`tests/cpp/test_doppler.cpp`, and `examples/doppler_bank_3d_elevation.py`).

| Case | Before (`0 m/s` row demod / vetoes `False`) | After (default winning-hypothesis demod + vetoes `20 / 12 dB`) | Python vs C++ parity |
| --- | --- | --- | --- |
| 3-row flank (`3 x 32`, `6–10 kHz`, `1.0 s` LFM), closing mover `v_r = -8.0 m/s`, `bearing = 4.50 deg`, `depth = 135.0 m` (`examples/doppler_bank_3d_elevation.py`) | `0 m/s` replica: `13.3 dB` SNR (`0` dets at `15 dB` gate); `sweep_bank` without veto: `5` dets (`4` sidelobe ghosts) | `1` detection, `59.4 dB` SNR (`+46.1 dB` recovered), `v_r = -8.00 m/s`, map bearing `4.50 deg` / SBL bearing `4.47 deg`, 3-D depth `134.04 m` (`q = 1.00`) | Equal (`134.04 m` depth, `-8.00 m/s` rate) |
| 3-row flank (`0.5 s` `6–10 kHz` LFM, $B T |v_r| / c = 10.7$), closing mover `v_r = -8.0 m/s`, `depth = 130.0 m` (`test_doppler_elevation_sbl.py`) | `0 m/s` row demod loses `> 15 dB` (`12.1 dB` vs `37.6 dB`) and corrupts depth | `37.6 dB` SNR, `v_r = -8.00 m/s`, 3-D depth within `< 2.5 m` of `130.0 m` (`batched: on` and `off`) | Equal (`< 0.05 m` range/depth, exact rate) |
| 3-row flank multi-velocity ping (`-8.0 m/s` at `95 m` depth + `+7.0 m/s` at `138 m` depth) | Single-hypothesis demodulation fails on at least one mover | Both contacts recovered at `-8.0 m/s` (`95 m` depth) and `+7.0 m/s` (`138 m` depth) | Equal across Python & C++ |
| 3-row flank close dual movers (`-1.4 deg` & `+1.4 deg`, both `-8.0 m/s` at `120 m` depth) with `doa: sbl` | `0 m/s` SBL gate resolves `< 2` peaks | `2` SBL contacts resolved at `-1.4 deg` & `+1.4 deg`, `-8.0 m/s`, `120 m` depth | Verified end-to-end |
| `sweep_bank` strong-echo + weak-mover ping (`+22 dB` TS at `0 deg, 860 m, -8 m/s` + `-2 dB` TS at `16 deg, 1030 m, +2 m/s`) | `6` detections (`4` cross-Doppler sidelobe ghosts at `15–19 dB`) | `2` detections (`0` false ghosts; both true movers kept at `-0.02 deg` and `16.02 deg`) | Equal (`0.00 m/s` rate diff, `< 0.01 deg` bearing diff) |
| `tone` 32-element `0.15 m` flank line (`6.5 kHz` 1 s Hann CW, platform `1.8 m/s`, 450 still scatterers at `-22 dB` TS + `-16 dB` mover at `+1.2 m/s`) | Clutter-only ping: `1` false mover detection | Clutter-only ping: `0` false movers; clutter + mover ping: `1` mover at `1.204 m/s` (`38.6 dB` SNR) | Equal across Python & C++ |
| Existing shipped Doppler & Metal suites (`test_doppler_bank.py`, `test_doppler_tone_lobes.py`, `test_metal_backend.py`, `ctest -R "Doppler\|Live\|Metal"`) | Baseline recall | `100%` target recall preserved (`17/17` CPU `test_doppler_bank`, `13/13` `test_doppler_tone_lobes`, `17/17` `test_metal_backend`, `35/35` CTest `Doppler\|Live\|Metal`) | Held |

## 4. Verification Commands

```bash
# C++ unit & integration suites (Doppler, LiveChain, Metal shaders & cached hypothesis filter)
OMP_NUM_THREADS=1 ctest --test-dir <build-dir> -E pytest -R "Doppler|Live|Metal" --output-on-failure

# Python + C++ parity tests for winning-hypothesis 3-D elevation, SBL DOA, and sidelobe/ridge vetoes
PYTHONPATH=python OMP_NUM_THREADS=1 pytest tests/python/test_doppler_elevation_sbl.py -q -p no:cacheprovider
PYTHONPATH=python OMP_NUM_THREADS=1 pytest tests/python/test_live_cpp.py -k "every_chain_option" -q -p no:cacheprovider
PYTHONPATH=python OMP_NUM_THREADS=1 pytest tests/python/test_metal_backend.py -q -p no:cacheprovider

# Runnable 3-row flank fast-mover 3-D elevation + SBL example
PYTHONPATH=python OMP_NUM_THREADS=1 python3 examples/doppler_bank_3d_elevation.py
```
