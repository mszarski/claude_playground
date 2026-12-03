# Airborne Linear Stripmap SAR (`imSAR` Class) & Linear Inverse SAR (`ISAR`)

This note documents how `gpusonar` simulates and focuses airborne single-polarization X/Ku-band linear stripmap synthetic aperture radar (`SAR`, compact UAV `imSAR` geometry) and linear translational inverse SAR (`ISAR`) using the **unmodified** C++20 / CUDA kernels (`SynthKernel`, `pulse_compress`, and `BpKernel`; the Metal versions exist as source but have never been compiled by Apple's Metal toolchain or run, and their `ds_float` arithmetic is tested only as C++ on the host, `docs/METAL.md`; nothing in this note ran on Metal), via the opt-in helper module `python/gpusonar/airborne_sar.py` and the ~55-line end-to-end script `examples/airborne_sar_isar.py`.

---

## 1. Boundaries & What Is Not Modelled (Read First)

1. **Scalar field amplitude — no vector polarimetry or edge diffraction (`ours` scope boundary).** `SynthKernel` (`libs/sim/include/sonar/sim/synth_kernel.hpp`), `BpKernel` (`libs/recon/include/sonar/recon/backproject_kernel.hpp`), and 3-D mesh Kirchhoff/SBR targets (`python/gpusonar/sim/mesh_targets.py`) propagate a single scalar complex envelope in `exp(+i omega t)` (`confirmed` convention, `APL-UW TR 0702` Sec. 4.1). Co-polarized (`VV` or `HH`) isotropic scatterers, flat specular plates, dihedrals, and trihedral corner reflectors share the high-frequency physical-optics surface integral (`Lavia et al. 2018` Eq. 1, `confirmed`), whereas full `2x2` Sinclair / `4x4` Stokes polarimetry (`HH/HV/VH/VV`), dielectric Fresnel polarization splitting, and Physical Theory of Diffraction (`PTD`) edge currents are not modelled.
2. **Local tangent-plane `NED` geometry — linear/aircraft passes, not orbital SAR (`ours`).** Positions and velocities live in a local flat-Earth North-East-Down (`NED`) frame (`docs/PAPER_NOTES.md` Eq. 2, `confirmed`) with homogeneous per-ping propagation speed `BpGroup::sound_speed`. This matches straight-line or local-manoeuvre aircraft / UAV stripmap SAR and tower/shipboard linear ISAR (`0.1–10 km` slant range), not `7.6 km/s` LEO orbital Keplerian mechanics, WGS-84 Earth curvature, or dispersive ionospheric `TEC` group delay.
3. **Relative RCS scaling rather than `dBW` radar link calibration (`ours`).** `SonarModel` metadata uses underwater acoustic `uPa` conventions (`source_level_db_rms`). `airborne_sar.rcs_to_target_amplitude` maps monostatic radar cross section $\sigma$ (`m^2` or `dBsm`) to the `1 m` spherical-spreading ratio $\sqrt{\sigma / (4\pi)}$ (`TS_dB = sigma_dBsm - 10 log10(4 pi)`, matching `MeshShape` in `sim/mesh_targets.py`), preserving relative RCS, two-way $1/(R_{\text{tx}} R_{\text{rx}})$ field spreading (`1 / R^4` power), matched-filter compression gain, and coherent synthetic-aperture array gain.

---

## 2. Why Unmodified `BpKernel` and `SynthKernel` Preserve Millimetre X-Band Phase

Coherent X-band backprojection (`f_c = 9.6–10.0 GHz`, $\lambda \approx 3.0\text{–}3.12\text{ cm}$) at slant range $R = 350\text{–}1500\text{ m}$ spans $2R/\lambda \approx 2.2 \times 10^4\text{–}1.0 \times 10^5$ carrier cycles. Single-precision `float32` (`24` mantissa bits) has `ULP_32(10^5) = 0.0078` cycles (`2.8 deg`) and degrades rapidly with range, but `gpusonar` already separates delay/phase reduction from sample accumulation:

| Stage & File | Precision of Two-Way Delay $\tau$ & Carrier Phase | Residual Error at `f_c = 10 GHz`, `R = 1 km` (`66,733` cycles) |
| --- | --- | --- |
| Echo synthesis (`libs/sim/include/sonar/sim/synth_kernel.hpp`, lines `13–32`, `150–155`) | 4-pass arrival-time solver & `cyc - std::floor(cyc)` in **IEEE-754 `double`** (`53` bits) on CPU & CUDA | `ULP_64(6.7e4) = 1.45e-11 cycles` (`5.2e-9 deg`, `ours`) |
| Backprojection CPU & CUDA (`libs/recon/include/sonar/recon/backproject_kernel.hpp`, lines `81–123`) | 3-pass `reference_delay`, `(tau - start_time) * sample_rate`, and `cyc = carrier * tau; phase0 = float(cyc - floor(cyc))` in **IEEE-754 `double`** | `1.45e-11 cycles` before `float32` sin/cos (`~1e-7 cycles` after `float32` cast, `ours`) |
| Backprojection Apple Silicon Metal 3 (`libs/core/include/sonar/core/ds_float.hpp`, `docs/METAL.md`) | **48-bit double-single `ds_float`** (`two_sum` + hardware FMA `two_prod`, `ds_frac_cycles`) | `< 1e-8 cycles` (`< 1e-5 cycles` up to `8e7` cycles), measured by running `ds_float.hpp` as C++ on an x86 host against `double`, not on an Apple GPU (`docs/METAL.md`, `ours`) |

Verified in `tests/python/test_airborne_sar_isar.py`: displacing a point scatterer at `R = 1000 m`, `f_c = 10.0 GHz` by $\Delta R = \lambda / 8 = 3.746\text{ mm}$ along slant range rotates the focused complex `sas_image` pixel phase by `-89.96 deg` against the exact plane-wave `-90.00 deg` (`0.04 deg` aperture-cosine difference across the finite azimuth beam).

---

## 3. Four Physical Parameter Differences Handled by `airborne_sar.py`

1. **Tropospheric speed of light & intra-pulse $v/c$ (`tropospheric_light_speed`, `nyquist_prf_hz`).**
   - Vacuum speed of light is `C0_VACUUM_M_S = 299,792,458.0 m/s` (`confirmed`, 2019 SI exact definition).
   - Clear-air radio refractivity $N$ is computed from Recommendation `ITU-R P.453-14` (`08/2019`, Annex 1, Eqs. `1–9`, pp. `3–5`, `confirmed`, valid within `< 0.5%` in $N$ up to `100 GHz`):
     $$N = 77.6 \frac{P_d}{T} + 72 \frac{e}{T} + 3.75 \times 10^5 \frac{e}{T^2}, \qquad c = \frac{c_0}{1 + N \times 10^{-6}}$$
     At `15 °C`, `1013.25 hPa`, `50% RH`, $N = 311.4\text{ N-units}$ and $c = 299,699,128\text{ m/s}$ (`0.31 m` one-way range delay per km relative to vacuum).
   - Because $v / c \approx 1.3 \times 10^{-7}$ at `40 m/s` (versus `1.3e-3` for a `2 m/s` underwater AUV), intra-pulse platform motion over a `350 m` round trip ($\tau = 2.3\text{ }\mu\text{s}$) is `93 um` (`0.003 lambda`), while `nyquist_prf_hz` enforces the Doppler Nyquist rate $4 v \sin(\frac{1}{2}\text{fov\_factor}\,\theta_{\text{az}}) / \lambda$ (`ours`, typically `300–600 Hz` at X-band UAV speeds).
2. **Disabling underwater `MgSO4` / viscous seawater absorption (`simulate_sar_pulse`).**
   - `simulate_ping` defaults to `absorption_model="francois_garrison"` (`python/gpusonar/acoustics.py`, `confirmed` in Jackson & Richardson 2007 App. B for ocean water). Evaluated at `9.6 GHz`, seawater viscous absorption is `3.65e7 dB/m` (`3.65e10 dB/km`), zeroing every echo (`10^(-3.65e8) == 0`).
   - `simulate_sar_pulse` forces `absorption_model="none"` and provides optional two-way `clear_air_loss_db_per_km` (standard `15 °C`, `1013.25 hPa`, `7.5 g/m^3` clear-air gaseous attenuation at `10 GHz` is `~0.014 dB/km` one-way, `confirmed` in Recommendation `ITU-R P.676-12`, `08/2019`, Annex 1, Eqs. `1–10` & Fig. 1).
3. **Complex baseband & slant-range window gating (`make_imsar_sonar`).**
   - `make_imsar_sonar` configures `receive.kind = "baseband"` (`sample_rate >= 1.25 * bandwidth_hz`, e.g. `187.5 MHz` for `150 MHz` LFM chirp $\Rightarrow \Delta R_{-3\,\text{dB}} = 0.886\,c / (2B) = 0.885\text{ m}$) and `receive.window.range = [r_min, r_max]`.
   - `SonarModel.make_record` sets `samples.start_time = 2 * r_min / c`, which both `SynthKernel` and `BpKernel` subtract in `double` before sample indexing. A `50 m` slant-range swath with a `2 us` chirp stores only `~440–560` `complex64` samples per pulse at `350 m` or `10 km` standoff.
4. **Linear Translational `ISAR` via Rigid-Body Frame Inversion (`isar_to_sar_records`).**
   - When a fixed (or moving) radar illuminates a rigid target translating along $\mathbf{p}_{\text{tgt}}(t) = \mathbf{p}_0 + \mathbf{v}_{\text{tgt}}(t - t_{\text{ref}})$ with body-to-`NED` rotation $\mathbf{R}_{\text{tgt}}(t)$, transforming every ping's `tx_pose` and `rx_pose` into the target-fixed body frame:
     $$\mathbf{p}_{\text{ant}}^{\text{body}}(t) = \mathbf{R}_{\text{tgt}}(t)^\top\big(\mathbf{p}_{\text{ant}}(t) - \mathbf{p}_{\text{tgt}}(t)\big), \qquad \mathbf{R}_{\text{ant}}^{\text{body}}(t) = \mathbf{R}_{\text{tgt}}(t)^\top \mathbf{R}_{\text{ant}}(t)$$
     (`ours`, exact `SE(3)` Euclidean isometry; translational/rotational ISAR duality, e.g. Chen & Martorella 2014, `unconfirmed` monograph not opened) turns the moving-target `ISAR` pulse train into a standard stripmap `SAR` collection focused directly onto `(x_body, y_body, z_body)` by `recon.sas_image`.

---

## 4. Running the Example & Tests

```bash
# Run both demos (X-band UAV stripmap imSAR + linear translational ISAR) and save a 2-panel figure
PYTHONPATH=python OMP_NUM_THREADS=1 python3 examples/airborne_sar_isar.py --out /tmp/sar_isar.png

# Run the automated PSF, millimetre-phase, ISAR-duality, and CLI test suite
PYTHONPATH=python OMP_NUM_THREADS=1 python3 -m pytest tests/python/test_airborne_sar_isar.py -q -p no:cacheprovider
```
