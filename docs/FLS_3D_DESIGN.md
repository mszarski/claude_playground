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

---

## 6. The Sound-Speed Profile Correction in `image_fls3d` (`sonar-cto5`, opt-in)

`image_fls3d(..., sound_speed_profile={depth_m, speed_m_s, water_depth_m})` takes each leg's travel time through a
depth-only profile in the one backprojection kernel (`BpProfileTable`, `docs/PHYSICS_NOTES.md` Sec. 47.9; D-332), and
builds the receive leg's direction at the array from the curved arrival angle, so the 16 x 64 array's element
differentials steer to where the echo really arrives from. Unlike the line-array `recon.fan_image`, no assumed depth
is needed: every voxel of the spherical fan is a place in the water with its own depth. Voxels stay on the straight
spherical fan (`depth_m = z_sonar + R sin(phi_down)` reads world positions as before). Without the option the volume
is today's bit for bit (`tests/python/test_fls3d_profile.py`).

- **`method="backproject"` only.** The separable (Mills-cross-style) method steers each elevation slice with one plane
  wave at the slice's geometric elevation (`steer_vertical_subaperture`); through a profile the echo of a voxel
  arrives at the array at its own curved angle, which differs from the geometric one by up to the tables' bend
  (`angle_margin`) and changes along the slice with range. A fixed per-slice steer cannot follow it, so the option is
  refused there with a `ValueError` rather than half applied. Carrying it would mean steering each slice to the
  arrival angle and moving its voxels onto the curved rays (`sim_refracted_ray_points`): not built.
- What it measures and corrects on `fls_330k_3d_thermocline`: `docs/tasks/FLS_REFRACTION.md`, "An FLS that measures
  elevation".

---

## 7. Proposal (for the owner, not built): a Classic Mills Cross for the FLS Sonars (`sonar-v3at`)

Written 2026-12-04 at the owner's request ("why isn't the fls scene a mills cross?"; then: a classic Mills cross for
the FLS sonars, a vertical transmit line crossed with the existing horizontal receive line, wide by default, narrow
opt-in, coded transmit later; today's line-array sonars kept as opt-in and `fls_330k_3d` unchanged). A proposal: no
sonar, scene or code of it is in the tree, and nothing below is a shipped value. Every number is ours (`0.886 lambda /
L`, Urick 1983 Ch. 3, `via secondary`; `c = 1500 m/s`) and every hardware value `unconfirmed`.

### 7.1 What the tree has today (read first)

- **There is no Mills cross in the tree.** `fls_330k_3d` is a filled 16 x 64 planar receive array with one wide point
  projector; its `method="separable"` imaging is Mills-cross-*style* (two orthogonal beamforming stages on the receive
  side only). The 2-D FLS sonars (`fls_120k`, `fls_170k`, `fls_300k`, `fls_330k`, `fls_400k`, `fls_750k`) are one
  horizontal receive line and one projector.
- **Transmit is one element with a pattern, not an array.** A sonar's `transmit` block has `kind: point | plane_wave`,
  `lever_arm`, `boresight`, and `beamwidth_az`/`beamwidth_el` (FWHM) or `aperture_width`/`aperture_height` (then
  `0.886 lambda / L` at the band centre, `sonar.py` `_beamwidth`); `fov.vertical_deg` sets `beamwidth_el` on both
  transmit and receive (`apply_fov`; an explicit key wins). The record carries it as one transmit `Element`
  (`geometry.tx`: lever arm, boresight, beamwidths) and one waveform (`record.transmit`).
- **The simulator's transmit pattern** is that element's separable sinc directivity (`core/directivity.hpp`), scaled
  with frequency (`freq_ratio`, `sim/synth_kernel.hpp`): a fixed aperture already narrows across the band in the
  simulator (host, CUDA and Metal synthesis share the kernel source; the NumPy engine mirrors it). Each record's own
  `geometry.tx` is used, so a different transmit boresight per ping already reaches synthesis and imaging **with no
  schema change** — but nothing in `sonar.py` produces one: the boresight comes from config, the same for every ping.
- **The imaging kernel** reads the transmit element per ping for its beam limit and weighting (`fov_factor`,
  `directivity_weight`; at the centre frequency, ratio 1), and the transmit leg's time from the transmitter's
  position: a vertical transmit *line* is a point transmitter with a narrow vertical pattern to it. There is no
  per-element transmit timing, no transmit steering in the kernel, and no notion of several transmit beams per ping.
- **Already config-only:** a cross whose transmit line is unsteered (wide mode) is today's FLS with `transmit:
  aperture_height` (and no `fov.vertical_deg` on the transmit side, or `transmit.beamwidth_el` explicitly); a narrow
  beam at one fixed tilt is `transmit.beamwidth_el` plus `transmit.boresight`. What is not config-only is a different
  steer per ping (narrow mode's scan) and several beams in one ping (coded mode).

### 7.2 Line lengths (ours, `L = 0.886 lambda / FWHM` at the band centre, `lambda = 1500 / f_c`)

| Sonar | `f_c`, band | `lambda` | Wide, 20 deg | Narrow, 5 deg | Narrow line at `lambda_min / 2` pitch | Narrow FWHM across the band |
| --- | --- | --- | --- | --- | --- | --- |
| `fls_120k` | 120 kHz, 110-130 | 12.50 mm | 31.7 mm | 126.9 mm | 22 elements, 5.77 mm | 5.45 to 4.62 deg |
| `fls_170k` | 170 kHz, 160-180 | 8.82 mm | 22.4 mm | 89.6 mm | 22, 4.17 mm | 5.31 to 4.72 deg |
| `fls_300k` | 300 kHz, 270-330 | 5.00 mm | 12.7 mm | 50.8 mm | 23, 2.27 mm | 5.56 to 4.55 deg |
| `fls_330k` | 330 kHz, 315-345 | 4.55 mm | 11.5 mm | 46.1 mm | 22, 2.17 mm | 5.24 to 4.78 deg |
| `fls_400k` | 400 kHz, 370-430 | 3.75 mm | 9.5 mm | 38.1 mm | 22, 1.74 mm | 5.41 to 4.65 deg |
| `fls_750k` | 750 kHz, 650-850 | 2.00 mm | 5.1 mm | 20.3 mm | 24, 0.88 mm | 5.77 to 4.41 deg |

For a fixed line the beam narrows with frequency (FWHM proportional to `1/f`): across the bands above, by 9 to 27 %
from the low to the high edge; the simulator models this, the imaging kernel uses the centre value. Wide mode can be
the full line's centre `L/4` driven alone (about 20 deg) or a separate short projector; the table assumes the former.
`fls_170k` and `fls_330k` have a 5 deg vertical field today (`fov.vertical_deg: 5.0`), so for them "wide" would be a
new, wider mode, and "narrow" is today's beam.

### 7.3 The three modes

1. **Wide (default of the package):** the driven sub-aperture gives about 20 deg vertically, unsteered; one ping covers
   the vertical field as `fov.vertical_deg: 20` does today. No elevation is measured. Imaging as today
   (`recon.fan_image`); the profile correction still needs an assumed depth per pixel (D-332's limit stands).
2. **Narrow (opt-in):** the full line gives about 5 deg, steered in elevation across a few pings (four pings at
   -7.5, -2.5, +2.5, +7.5 deg cover 20 deg, one beam apart; ours). Coarse elevation: each pixel's level across the
   steers (the beam pattern is known), refined by a parabola or a monopulse-style ratio of neighbouring beams; the
   precision is a fraction of a beam at good SNR, worse in clutter, and a target moving between pings smears it.
3. **Coded (later step; the owner: "eventually we should support coded pulse so we can do '3d' wide"):** the line
   sends several elevation beams in **one** ping, each with its own orthogonal code or sub-band, so one ping covers the
   full ~20 deg with elevation resolved by code. Not to be implemented in the wide/narrow package; Sec. 7.5 says what
   it needs and what to design in now.

### 7.4 What the wide/narrow package (`sonar-v3at`) needs in this tree

- **Config.** A `transmit.line` (axis, length, element count and pitch) and **a list of transmit beams** (below), plus
  a per-ping schedule (`transmit.schedule: [beam ids]`, cycled over pings). The existing `aperture_height` /
  `beamwidth_el` keys stay valid for today's sonars (opt-in path kept; `fls_330k_3d` unchanged).
- **Simulator (both engines; host, CUDA and Metal synthesis).** Per ping, the record's transmit element gets that
  beam's boresight (steer) and beamwidth (aperture): this is per-record data the kernels already read, so the change
  is in `sonar.py`'s record template and the scenario's ping loop, with no kernel change, if the steered line pattern
  is approximated by the tilted element pattern (`sinc(k sin(theta - theta_0))` against the line's
  `sinc(k (sin theta - sin theta_0))`: equal on the beam axis, within a few per cent of the width at 7.5 deg steer;
  ours, to be quantified). An exact steered-line pattern (and its grating lobes, its frequency-dependent steer if the
  line is phase- rather than time-steered) is a new directivity form in `directivity.hpp`, used by synthesis on host,
  CUDA and Metal and mirrored in NumPy, each held by an engines-equal test.
- **Imaging.** Narrow mode: image each ping on the same fan (`recon.fan_image`), keep the per-ping images, and form
  (a) the 2-D product (maximum or power sum over steers) and (b) a coarse elevation and depth per pixel from the levels
  across steers (a new `recon` function; the beam shapes from the records' transmit elements). With a profile, the
  steer is the **launch** angle at the transmitter: the depth per pixel comes from tracing that launch angle to the
  pixel's travel time (`sim_refracted_ray_points`), not from `R sin(theta)`; it then feeds the profile correction's
  depth per pixel (`fan_image(image_depth=)` takes one value today: it needs an array, which `cone_points` can carry).
  That replaces D-332's assumed depth with a measured, coarse one. Combining pings coherently across steers is not
  proposed (a moving platform; the steers see different scatterers).
- **Tests.** Wide mode reproduces today's records and images where the patterns are equal; the steered pattern
  against a line of point projectors summed in the simulator (an oracle written separately); narrow mode's elevation
  of point targets against the truth; engines equal; host against CUDA (and Metal text checks plus host emulation, as
  `docs/METAL.md` does).

### 7.5 Coded transmit (later; what it needs, and what to design in now)

- **What it needs.** (1) Per-beam transmit waveforms in one ping: the simulator synthesises each beam's echoes with its
  own waveform and pattern and sums them into the one record (host, CUDA and Metal synthesis run once per beam into the
  same buffer: the kernels need no change, the cost scales with the number of beams; the NumPy engine the same). (2)
  The record keeps one waveform per ping (schema 1.1.0, unchanged): the received record is split after reception into
  one record per beam, each pulse-compressed with its beam's replica (`core.pulse_compress` with that beam's
  waveform) and carrying that beam's transmit element — so imaging and the record schema stay as they are; changing
  the schema to carry several waveforms per ping would need the owner. (3) Imaging combines the per-beam images as
  narrow mode combines per-ping ones, but from one ping (no motion between beams).
- **Costs.** Cross-talk: after compression, beam *j*'s echo leaks into beam *i*'s image at the codes'
  cross-correlation level: for sub-bands, the filter's rejection (high) but the range resolution of each beam falls by
  the number of sub-bands (`c / 2B` becomes `N c / 2B`: four sub-bands of `fls_120k`'s 20 kHz give 15 cm instead of
  3.75 cm; ours); for full-band codes (up- and down-sweeps, phase codes) the range resolution is kept but the
  cross-correlation sidelobes are of order `1 / sqrt(BT)` in amplitude (`BT = 200` for `fls_120k`'s 20 kHz x 10 ms:
  about -23 dB; ours, a rule of thumb, to be measured), and Doppler shifts move them.
- **Waveforms the tree already has that could serve:** LFM up and down sweeps and HFM (`record.hpp` `WaveformType`),
  CW and Gaussian tones (sub-band or comb carriers), arbitrary sampled replicas (`type: sampled`, e.g. phase codes
  written as samples), and trains of CW/LFM/HFM segments including tone combs (`sim/waveform.py`, `source: train`).
  No orthogonal-code family (Costas, PN/BPSK, OFDM) is built in; the sampled path can carry one.
- **Design in now so coded transmit does not mean redoing narrow mode:** describe the transmit as **a list of beams,
  each with its own steer, driven aperture and waveform** (`transmit.beams: [{id, steer_deg, aperture_m, waveform}]`),
  and a ping as **a set of beams** (`transmit.schedule: [[narrow_1], [narrow_2], ...]` now; `[[c1, c2, c3, c4]]`
  later). The simulator loops over a ping's beams (one beam today), the record template takes the beam's transmit
  element and waveform, and the imaging combines images indexed by beam, not by ping. Then coded mode is a schedule
  with several beams per ping plus the post-reception split.

### 7.6 Proposed configuration for `fls_120k` as a cross (text only; not under `configs/`)

```yaml
# PROPOSAL (ours; sonar-v3at): fls_120k as a classic Mills cross. Not a shipped sonar. Every value ours/unconfirmed.
# The keys transmit.line, transmit.beams and transmit.schedule do not exist in the tree yet (Sec. 7.4).
name: fls_120k_cross
mode: fls
nominal_sound_speed: 1500.0
fov:
  horizontal_deg: 120.0
  vertical_deg: 20.0             # the receive elements' vertical field (and the wide beam's)
  tilt_up_deg: 0.0
array:                           # the receive line: fls_120k's, unchanged
  layout: uniform_line
  count: 128
  pitch: 0.0060
  axis: [0, 1, 0]
  boresight: [1, 0, 0]
transmit:
  kind: point                    # the line's centre; its pattern is the beam's
  lever_arm: [0.0, 0.0, 0.1]     # ours: below the receive line's centre, crossing it
  line:
    axis: [0, 0, 1]              # vertical
    count: 22                    # ours: 22 x 5.77 mm = 126.9 mm (5 deg at 120 kHz)
    pitch: 0.00577               # ours: lambda / 2 at 130 kHz
  beams:
    - {id: wide, steer_deg: 0.0, aperture_m: 0.0317}        # 20 deg, the centre quarter driven (ours)
    - {id: n1, steer_deg: -7.5, aperture_m: 0.1269}         # 5 deg beams one width apart (ours)
    - {id: n2, steer_deg: -2.5, aperture_m: 0.1269}
    - {id: n3, steer_deg: 2.5, aperture_m: 0.1269}
    - {id: n4, steer_deg: 7.5, aperture_m: 0.1269}
  schedule: [[wide]]             # default: wide; narrow: [[n1], [n2], [n3], [n4]]; coded later: [[c1, c2, c3, c4]]
  waveform:                      # fls_120k's; a beam may carry its own `waveform` (coded mode)
    type: lfm
    f_start: 110.0e+3
    f_stop: 130.0e+3
    duration: 10.0e-3
    window_alpha: 0.1
    source_level_db_rms: 210.0   # with the full line driven; a quarter driven is about 12 dB lower (ours: 20 log10 4)
receive:
  kind: real
  sample_rate: 0.5e+6
  adc_bits: 16
  adc_full_scale: 1.0
  sensitivity_db: -190.0
  gain_db: 20.0
  window: {range: [5.0, 300.0]}
unconfirmed:
  - array
  - transmit                     # line length, pitch, element count, beams, source level: design values (ours)
  - fov
  - receive
```

The source-level line is a reminder, not a design: driving a quarter of the line with the same per-element drive
gives a quarter of the pressure on axis (about 12 dB less source level; ours), which the link budget of
`docs/DESIGN.md` would have to absorb or the drive raise.
