# 3-D Steerable-Elevation Forward-Looking Sonar, Height-Map Disambiguation & Ground-Range Projection

**Issues:** `sonar-8n59`, `sonar-m1r`  
**Module:** `python/gpusonar/fls3d.py`  
**Configurations:** `configs/sonars/fls_330k_3d.yaml`, `configs/deploy/fls_330k_3d.yaml`, `configs/scenarios/fls_330k_3d_avoidance.yaml`  
**Tests:** `tests/python/test_fls3d.py`, `tests/python/test_fls_deploy.py`

---

## 1. Motivation & Physical Problem Statement

A conventional single-row forward-looking sonar (`fls_120k`, `fls_170k`, `fls_300k`, `fls_330k`, `fls_400k`, `fls_750k`) resolves two-way slant range $R = c_0 \tau / 2$ and horizontal cone bearing $\beta$, while integrating coherently or element-wise across its entire vertical beamwidth. That 2-D projection leaves two coupled ambiguities (`DECISIONS.md` `D-169`, `sonar-m1r`, `sonar-8n59`):

1. **Vertical obstacle & boundary ambiguity (`sonar-8n59`):** A floating surface buoy or vessel hull ($z \approx 0.5\text{ m}$), a mid-water moored mine or AUV ($z = z_{\text{sonar}}$), and a proud seabed boulder or wreck highlight ($z \approx H$) located at the same horizontal bearing and within one range cell ($\sim 0.40\text{–}0.48\text{ m}$) collapse onto a single `(range, bearing)` detection with unknown depth. An AUV cannot tell from one ping whether it must dive under a surface craft, climb over a seabed rock, or turn around a mid-water tether.
2. **Slant-range-as-horizontal placement bias (`D-169`, `sonar-m1r`):** Reading slant range $R$ as horizontal ground range $r_h$ overstates range by
   $$\Delta R = R - \sqrt{R^2 - (z_t - z_s)^2} = \frac{\Delta z^2}{R + \sqrt{R^2 - \Delta z^2}} \approx \frac{\Delta z^2}{2 R}.$$
   In `D-169` (`fls_170k_traffic`, ownship at $z_s = 20.0\text{ m}$, closing boat propeller at $z_t = 0.6\text{ m}$, $\Delta z = -19.4\text{ m}$), this contributes $+0.471\text{ m}$ at $R = 400\text{ m}$ and $+2.020\text{ m}$ at $R = 100\text{ m}$ ($\Delta z = 20.0\text{ m}$); at obstacle-avoidance range ($R = 45\text{ m}$, $\Delta z = \pm 11.5\text{ m}$), the bias reaches $+1.49\text{ m}$ (nearly four `0.40 m` FLS range cells).

Nothing in this package alters any default 1-row FLS result, record schema (`1.1.0`), or existing scenario output.

---

## 2. Literature Provenance & Epistemic Status

Every equation and configuration parameter follows the epistemic status rules in `docs/ASSUMPTIONS_AND_REFERENCES.md` Section 1.2:

| Component / Equation | Reference | Status |
| --- | --- | --- |
| Separable 2-D planar / Mills-cross aperture factorisation into orthogonal vertical and horizontal beamforming stages | Mills, B. Y. & Little, A. G. (1953), "A high-resolution aerial system of a new type," *Aust. J. Phys.* **6**(3), 272–278 | `via secondary` |
| Uniform planar array factor, half-power beamwidth $\Delta\theta_{-3\text{dB}} \approx 0.886\,\lambda / L$, shading tapers, Dolph–Chebyshev equiripple synthesis (Dolph 1946), and grating-lobe bound $d < \lambda / (1 + |\sin\theta_0|)$ | Urick, R. J. (1983), *Principles of Underwater Sound*, 3rd ed., McGraw-Hill, Ch. 3 (`0.886` constant `confirmed` in `libs/core/include/sonar/core/directivity.hpp`) | `via secondary` |
| 3-D multibeam / forward-looking sonar spherical `(range, azimuth, elevation)` geometry, sounding depth $z = z_{\text{sonar}} + R \sin\phi_{\text{down}}$, and ground range $r_h = R \cos\phi_{\text{down}}$ | Lurton, X. (2010), *An Introduction to Underwater Acoustics*, 2nd ed., Springer, Ch. 8 | `via secondary` |
| 1-row slant-to-ground projection (`slant_to_ground_range`, `slant_range_bias`), broadband FFT fractional-delay + carrier-phase vertical stave collapse, 3-point log-parabolic sub-beam elevation refinement, and 3-D CFAR obstacle classification | `DECISIONS.md` `D-169`, `sonar-m1r`, `sonar-8n59` (`python/gpusonar/fls3d.py`) | `ours` |
| `fls_330k_3d` $16 \times 64$ planar array dimensions, $310\text{–}350\text{ kHz}$ $2\text{ ms}$ LFM waveform, `210 dB` RMS source level, and receiver front-end parameters | `configs/sonars/fls_330k_3d.yaml` (`unconfirmed: [array, transmit, receive, fov]`), `configs/deploy/fls_330k_3d.yaml` (`unconfirmed: [source]`) | `ours` / `unconfirmed` |

---

## 3. Array Architecture (`configs/sonars/fls_330k_3d.yaml`)

`fls_330k_3d` is configured as a $16 \times 64 = 1024$-channel cross-bow planar forward-looking sonar (`mode: fls`, `layout: stacked_lines`):

- **Band & pulse:** $310.0\text{–}350.0\text{ kHz}$ linear FM ($f_c = 330.0\text{ kHz}$, $B = 40.0\text{ kHz}$, duration $2.0\text{ ms}$, range resolution $c_0 / (2 B) = 1.875\text{ cm}$ at $c_0 = 1500\text{ m/s}$, $\lambda_c = 4.545\text{ mm}$, $\lambda_{\min} = 4.286\text{ mm}$).
- **Horizontal aperture (`64` staves, `pitch = 2.2 mm`):** $L_y = 64 \times 2.2\text{ mm} = 0.1408\text{ m}$, giving $\Delta\theta_{\text{az, FWHM}} \approx 0.886\,\lambda_c / L_y = 1.64^\circ$ (uniform, at $f_c = 330\text{ kHz}$; the exact array factor of the 64 staves gives the same `1.64°`, `ours`; this document and the comment in `configs/sonars/fls_330k_3d.yaml` said `1.85°` FWHM before; `1.85°` is $\lambda_c / L_y$, the first-null half-width, as `configs/deploy/fls_330k_3d.yaml` uses it, not the `-3 dB` width) across a $120^\circ$ horizontal sector (`fov.horizontal_deg: 120.0`).
- **Vertical aperture (`16` rows, `pitch = 2.2 mm`):** `up` spans $+0.0165\text{ m}$ to $-0.0165\text{ m}$ ($L_z = 16 \times 2.2\text{ mm} = 0.0352\text{ m} = 7.74\,\lambda_c$). Because $d_z = 2.20\text{ mm} < \lambda_c / 2 = 2.273\text{ mm}$ ($d_z / \lambda_{\min} = 0.513$ at $350\text{ kHz}$), the grating-lobe-free steering limit is
  $$\phi_{\max}(350\text{ kHz}) = \arcsin\!\left(\frac{\lambda_{\min}}{d_z} - 1\right) = 71.5^\circ,$$
  ensuring alias-free electronic vertical steering across and well beyond $[-25^\circ, +25^\circ]$.
- **Element & projector vertical field of view:** `fov.vertical_deg: 30.0` (`tilt_up_deg: 0.0`), illuminating $[-20^\circ, +15^\circ]$ on every transmit while allowing electronic vertical sub-apertures to trade beamwidth against vertical search coverage:
  - All `16` rows (`active_rows=None`, rectangular): $\sim 6.3^\circ$ one-way RX FWHM ($\sim 8.3^\circ$ with `-22 dB` Dolph–Chebyshev shading; $> 28\text{ dB}$ two-way rejection of targets $15^\circ$ off-axis).
  - `8` centred rows (`active_rows=8`, rectangular): $\sim 12.6^\circ$ one-way RX FWHM.
  - `2` centred rows (`active_rows=2`, rectangular): $\sim 26.6^\circ$ one-way RX FWHM ($\sim 19.6^\circ$ two-way wide search VFOV).

---

## 4. Coordinate Conventions & Algorithms (`python/gpusonar/fls3d.py`)

### 4.1 Frames and Positive-Down Elevation Convention

- **World frame:** North-East-Down (`NED`, $z$ positive down from the sea surface $z = 0$).
- **Body frame:** Forward-Starboard-Down ($x$ ahead, $y$ starboard, $z$ down).
- **Elevation $\phi_{\text{down}}$ (`elevation_deg` / `elevation_rad`):** measured **positive down** from the horizontal $(N, E)$ plane toward $+z$:
  - $\phi_{\text{down}} < 0$: upward toward the sea surface;
  - $\phi_{\text{down}} = 0$: horizontal plane ($z = z_{\text{sonar}}$);
  - $\phi_{\text{down}} > 0$: downward toward the seabed.

Under this convention, a contact at one-way slant range $R$ and downward elevation $\phi_{\text{down}}$ has world depth and horizontal ground range
$$z = z_{\text{sonar}} + R \sin\phi_{\text{down}}, \qquad r_h = R \cos\phi_{\text{down}}.$$

### 4.2 Opt-in 1-Row Slant-to-Ground Projection (`sonar-m1r`)

- `slant_to_ground_range(slant_range_m, sonar_depth_m, target_depth_m)` computes $r_h = \sqrt{\max(R^2 - (z_t - z_s)^2, 0)}$.
- `slant_range_bias(slant_range_m, delta_z_m)` evaluates $\Delta R = \Delta z^2 / (R + \sqrt{\max(R^2 - \Delta z^2, 0)})$ without catastrophic cancellation when $|\Delta z| \ll R$.
- `project_detections_to_ground_range(detections, sonar_depth_m, target_depth_m)` projects `LiveChain` detection dicts or `detect.Detection` objects onto horizontal ground range without mutating inputs.

### 4.3 Electronic Vertical Beamforming (`steer_vertical_subaperture` / `form_vertical_record`)

1. `detect_planar_grid(record)` projects body-frame lever arms onto the element axes `(boresight, az_axis, el_axis)` (`directivity.hpp`) and clusters $(y, z)$ into a verified rectangular `n_rows x n_cols` index map.
2. For selected row subset `rows = select_active_rows(n_rows, active_rows)` and unit-sum taper `w = vertical_shading_weights(len(rows), window)` (`"rect"`, `"hann"`, `"hamming"`, `"gaussian"`, `"dolph_chebyshev"`), each horizontal column $c$ has virtual phase centre $\mathbf{L}_{\text{virt}, c} = \sum_r w_r \mathbf{L}_{r, c}$ and steered body unit vector $\mathbf{u}(\phi_{\text{down}}) = \cos\phi_{\text{down}}\,\hat{\mathbf{b}}_0 + \sin\phi_{\text{down}}\,\hat{\mathbf{e}}_{\text{down}}$.
3. Broadband true-time-delay + carrier-phase steering advances each row by $\Delta\tau_{r, c} = -(\mathbf{u}(\phi_{\text{down}}) \cdot (\mathbf{L}_{r, c} - \mathbf{L}_{\text{virt}, c})) / c_0$ in the fast-time Fourier domain:
   - Complex baseband (`SampleKind.ComplexBaseband`): multiplies spectrum by $w_r \exp(+i 2\pi (f_c + f_{\text{bb}}) \Delta\tau_{r, c})$ (`libs/recon/include/sonar/recon/backproject_kernel.hpp` convention);
   - Real passband (`SampleKind.RealPassband`): multiplies `rfft` spectrum by $w_r \exp(+i 2\pi f \Delta\tau_{r, c})$.
4. Emits a schema-valid (`core.validate`) `1 x n_cols` `PingRecord` whose virtual stave boresights and `beamwidth_el` reflect the steered direction and narrowed vertical FWHM, ready for both Python and C++ `LiveChain` engines (`configs/deploy/fls_330k_3d.yaml`, `look: boresight`) or `recon.fls.fan_image`.

### 4.4 3-D Volumetric Backprojection, Height-Map Disambiguation & Obstacle Extraction

1. `image_fls3d` prepares defensive record copies (`ensure_baseband` + `core.pulse_compress`), builds the world-frame spherical fan $\mathbf{p}(\phi_k, \theta_i, R_j) = \mathbf{o}_{\text{sonar}} + R_j [\cos\phi_k \cos(\psi_0 + \theta_i),\; \cos\phi_k \sin(\psi_0 + \theta_i),\; \sin\phi_k]^T$, and evaluates `core.BackprojectSession` (`Host`, `Cuda`, or `Metal`) with separable 2-D weights (`Hann` horizontal $\times$ `-22 dB` `Dolph-Chebyshev` vertical by default; `stop_and_hop=True` matching `recon/volume.py` for single-ping volumetric snapshots). An optional `method="separable"` executes two-stage Mills-cross vertical stave collapse followed by per-slice horizontal backprojection.
2. `disambiguate_fls3d` collapses `[n_el, n_az, n_r]` into 2-D plan-view `[n_az, n_r]` maps:
   - `max_power [n_az, n_r]`: maximum voxel power across elevation;
   - `elevation_rad [n_az, n_r]`: 3-point log-parabolic interpolation around `k_max = argmax_el power` on $\ln P$;
   - `depth_m [n_az, n_r]` $= z_{\text{sonar}} + R \sin\hat{\phi}_{\text{down}}$;
   - `ground_range_m [n_az, n_r]` $= R \cos\hat{\phi}_{\text{down}}$.
3. `extract_obstacles_3d` runs split-window range CA-CFAR along every `(el, az)` ray, extracts 3-D local maxima in `(el, az, r)` (so obstacles at identical `(az, R)` and distinct depths remain separate), applies 3-point log-parabolic sub-voxel refinement on all three axes plus 3-D Euclidean non-maximum suppression, and classifies each `Obstacle3D` into `"surface"` ($|z - z_{\text{surface}}| \le \text{surface\_margin\_m}$), `"seabed"` ($|z_{\text{bed}} - z| \le \text{seabed\_margin\_m}$), or `"midwater"`.

---

## 5. Verification Scenario (`configs/scenarios/fls_330k_3d_avoidance.yaml`)

- **Ownship:** AUV at $z = 12.0\text{ m}$ moving North at $[2.5, 0.0, 0.0]\text{ m/s}$ in $24.0\text{ m}$ coastal water (`free_field`, `4` pings at `0.5 s` interval).
- **Three co-bearing, near-equal-range obstacles on Ping 0 (`bearing = 0.0 deg`, slant range $\approx 45\text{ m}$):**
  1. `surface_craft` at $[43.30, 0.0, 0.5]\text{ m}$ ($R_0 = 44.80\text{ m}$, $\phi_{\text{down}} = -14.87^\circ$, $r_h = 43.30\text{ m}$, slant bias $+1.50\text{ m}$), moving at $[-1.5, 1.0, 0.0]\text{ m/s}$;
  2. `midwater_mine` at $[45.00, 0.0, 12.0]\text{ m}$ ($R_0 = 45.00\text{ m}$, $\phi_{\text{down}} = 0.00^\circ$, $r_h = 45.00\text{ m}$), static;
  3. `seabed_boulder` at $[43.71, 0.0, 23.5]\text{ m}$ ($R_0 = 45.20\text{ m}$, $\phi_{\text{down}} = +14.74^\circ$, $r_h = 43.71\text{ m}$, slant bias $+1.49\text{ m}$), static.
- **Measured behaviour (`tests/python/test_fls3d.py`):**
  - **1-row collapse (`active_rows=1`):** Both Python and C++ `LiveChain` engines merge all three echoes into a single unresolved contact at $R = 44.95\text{ m}$, $\beta = 0.01^\circ$.
  - **Electronic vertical steering (`-15 deg`, `0 deg`, `+15 deg`):** Isolates each obstacle individually (`> 25 dB` out-of-plane rejection) with $< 0.21\text{ m}$ depth error and $< 0.16\text{ m}$ ground-range error across both `LiveChain` engines (`0` derivation warnings).
  - **3-D volumetric disambiguation (`image_fls3d` + `extract_obstacles_3d`):** Simultaneously recovers `"surface"`, `"midwater"`, and `"seabed"` across all 4 pings (and on an exact zero-range-difference $R = 45.000\text{ m}$ triad to $< 0.07\text{ m}$ depth error and $< 0.02\text{ m}$ ground-range error).
