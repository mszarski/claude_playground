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

## 7. A Classic Mills Cross for the FLS Sonars (`sonar-v3at`): wide and narrow modes BUILT 2026-12-04; coded mode built opt-in (SIM-2, Sec. 7.7)

Written 2026-12-04 at the owner's request ("why isn't the fls scene a mills cross?"; then: a classic Mills cross for
the FLS sonars, a vertical transmit line crossed with the existing horizontal receive line, wide by default, narrow
opt-in, coded transmit later; today's line-array sonars kept as opt-in and `fls_330k_3d` unchanged). Sections 7.1 to
7.6 are the proposal as written before it was built (7.1 describes the tree before `sonar-v3at`); Sec. 7.0 says what
was built and where it differs.

### 7.0 What was built (`sonar-v3at`, 2026-12-04), and what differs from the proposal

**Worse, approximate or not done first.** (1) The tilted-element approximation of Sec. 7.4 was measured and is
**wrong for a steered line**: a line's beam is a cone about its axis, a tilted element's a plane through its boresight,
at `atan(cos(az) tan(steer))`; at 7.5 deg steer the plane is 1.0 deg off at 30 deg azimuth, 2.2 deg at 45 and 3.7 deg
at the sector's 60 deg edge (0.75 of a 5 deg beam; ours, `tests/python/test_mills_cross.py`), and the line's width
grows as `1 / cos(steer)` (1.5 % at 10 deg). So synthesis got a new directivity form (kernel code: host and CUDA share
it, the Metal shader has it **unrun on Apple hardware**, NumPy mirrors it). (2) The imaging kernel was not changed: its
transmit weighting (`directivity_weight`, `fov_factor`, both off by default) still treats a steered ping's transmit as
a tilted element. (3) The sonar's configured source level is its default beam's (`transmit.default_beam`); since
`sonar-z7v9` any other beam's is `20 log10(n / n_default)` dB from it at equal per-element drive (ours), so a quarter of
the line is 12.04 dB below the whole line; a real line's drive limit and mutual impedance are not modelled. (4) Narrow mode's elevation assumes the same scatterer in a pixel on every ping of a cycle: a target or
platform that moves between pings smears it (measured below); the profile correction takes the narrow-mode depth per
target in the measurement tool and per pixel in `fan_image`, but no chain or gallery runs narrow mode. (5) Coded
transmit (Sec. 7.5) was not built in `sonar-v3at`; it is built opt-in since SIM-2 (`sonar-j530`, Sec. 7.7). A list
schedule entry of several beams and a per-beam `waveform` key are still refused.

**Config** (`python/gpusonar/transmit_beams.py`, `docs/CONFIGURATION.md`): `transmit.line {axis, count, pitch}`,
`transmit.beams [{id, steer_deg, elements: {first, count}, beamwidth_el_deg, waveform}]`, `transmit.schedule [[id],
...]` (one set of beams a ping, cycled with the ping's `sequence`). Differences from Sec. 7.5's sketch: a beam names
its **driven elements** (`elements`) instead of `aperture_m`; its width is `0.886 lambda / (count pitch)` of the driven
elements, or a stated `beamwidth_el_deg`, or `transmit` (the width the transmit block gives as before: `fov.vertical_deg`,
`transmit.beamwidth_el` or `aperture_height`); `waveform` is a reference and only `transmit` exists (coded mode). The
checks: unknown or repeated ids, a schedule entry of more than one beam, a steer whose grating lobe enters real angles
at the top of the band (`pitch <= lambda_min / (1 + |sin steer|)`, refused with the largest steer the pitch allows),
driven elements outside the line, a stated width more than 20 % from the driven elements' own, a line that is not
vertical. The line axis is made perpendicular to the transmit boresight, so a mount tilt (`fov.tilt_up_deg`) tilts the
line with it; steers are positive up, about that boresight.

**Sonars** (`configs/sonars/fls_<f>_cross.yaml`, `base:` the line-array file, which is untouched): 24 elements a line
at `L / 24` with `L = 0.886 lambda / 5 deg` (the proposal had 22 to 24 at `lambda_min / 2`; 24 lets a quarter, 6
elements, give exactly 20 deg). Default beams keep the vertical field each sonar has today, by `beamwidth_el_deg:
transmit`, so that a default record is the line-array sonar's bit for bit (all but `metadata.array_id`):
`fls_120k_cross`, `fls_400k_cross`: `wide` (6 elements, 20 deg); `fls_170k_cross`, `fls_330k_cross`: `full` (the whole
line, today's 5 deg, **not widened**; `wide` at 20 deg is opt-in there); `fls_300k_cross`, `fls_750k_cross` (no `fov`
block; their projector is `aperture_height` 0.02 and 0.01 m): `today` (12.7 and 10.2 deg; 9 and 12 driven elements
give 13.3 and 10.0 deg). Narrow beams: the whole line, about 5 deg, at -7.5, -2.5, +2.5, +7.5 deg (`n1`..`n4`) on the
20 and 5 deg sonars, at -5, 0, +5 deg on `fls_300k_cross` and -2.5, +2.5 deg on `fls_750k_cross` (covering each
sonar's default field; ours). `docs/HYDROPHONE_LAYOUTS.md` Sec. 4.1 tabulates them from the files.

**Records** (schema 1.1.0 unchanged): each ping's transmit element takes its beam's boresight and width; a steered
beam, or any beam of a schedule of more than one entry, writes `{"gpusonar": {"transmit_beam": {id, slot, slots,
steer_deg, beamwidth_el, line_axis, elements}}}` into `metadata.extra_json` (a free-form field). The default beam
writes nothing.

**Synthesis** (both engines; host, CUDA, Metal): `core/directivity.hpp` `line_directivity` is the steered line's pattern,
`sinc(0.886 r (d . a - b . a) / bw)` (a cone about the line axis `a` through the steered boresight `b`, time-delay
steered so the axis does not move across the band; `bw` the broadside FWHM, `r = f / f_c`) times the element's
azimuth factor. The synthesis kernel uses it when its transmitter carries a line axis (`SynthElement.line_axis`,
`synthesize_into(tx_line=)`, set from the record's beam block); the Metal shader's `synth_tx_directivity` does the same
(`MetalSynthParams.tx_line_*`, held by text checks only). NumPy mirrors (`transmit_beams.line_pattern`): sampled-pulse
synthesis, reverberation and the beam floor. An unsteered beam uses the element pattern, which equals the cone there.
Checked: against a line of 24 point projectors summed (axis within 0.01 deg, -3 dB width within 2 %, main-lobe level
within 0.2 dB); a point on the cone at 45 deg azimuth echoes as the model says (1.0021 against 1.0027; the tilted element
would give 0.776); NumPy against C++ on a sampled pulse; CUDA against host (GPU job).

**Imaging** (`python/gpusonar/recon/mills_cross.py`): wide mode is `recon.fan_image` as before. Narrow mode images each
ping of a cycle on one fan and `narrow_elevation(images, records)` fits the beams' known patterns (from each record's
beam block) to each pixel's levels across the cycle (least squares over elevation on a 0.05 deg grid, parabola
refinement; `cell` takes each ping's maximum over a window for a target that shifts); `combine_steers` gives the 2-D
product (maximum or power sum); `launch_depth` traces the measured elevation, as the launch angle, through a profile
to the pixel's travel time; `fan_image(image_depth=)` takes one depth a pixel. Measured (ours, `tests/python/test_mills_cross.py`,
`fls_120k_cross`, one point at 50 m, 10 deg bearing, four pings): noise free, the elevation at the cycle's peak pixel is
within 0.007 deg of the truth at -6, -1, +3 and +8 deg (depth within 6 mm); with receiver noise at 31 and 50 dB of
weakest-ping peak over the image's median power, 0.002 deg rms over six seeds (the fit is limited by the model, not by
noise, at those levels; lower SNR is not measured); a target closing at 0.5 m/s (0.25 m between pings, 0.75 m over the
cycle) reads +2.52 deg for +3.00 without a window and +2.97 with a per-ping maximum over +-1 m (`cell`). Not measured:
clutter, two scatterers in one cell, a real line's pattern.

**Scenes**: the 24 scenes that used a 2-D FLS sonar name its cross (`fls_330k_mesh_shipwreck`, whose override widens the
field to 20 deg, selects `wide`); three line-array twins keep the comparison runnable (`fls_120k_transit_line`,
`fls_120k_cluttered_seabed_line`, `fls_120k_thermocline_line`); three narrow-mode scenes are new and opt-in
(`fls_120k_cross_narrow_avoidance`: three obstacles 0.2 m apart in slant range at -7.5, 0, +7.5 deg;
`fls_120k_cross_narrow_thermocline` and its `_iso` twin). The FLS deployment files name the crosses. No default result
moved: every moved scene's record template is the old one bit for bit (test), and whole pings are bit for bit on three
scenes in both engines here and on every moved scene (up to three pings, both engines, CUDA) in the GPU job.
**Narrow mode supplies the profile correction's depth** (`tools/fls_refraction_study.py narrow`, key `narrow` of
`docs/tasks/fls_refraction_measurement.json`; `fls_120k_cross_narrow_thermocline` and its twin, the scene's spheres as
0 dB points, one steer cycle, platform stopped, no noise; ours, illustrative profile). In the isovelocity twin the
measured elevation is within 0.04 deg of the straight-line truth. Through the thermocline the measured elevation is the
launch angle, not the straight-line one: -0.80 deg off for the sphere below the thermocline, -3.21 deg for the one in
the mixed layer, and -12.6 deg for the one in the shadow zone (whose echo comes by the surface); `range sin(elevation)`
is then 2.69, 8.18 and 57 m off in depth, while the launch angle traced through the profile (`launch_depth`) gives
the depth within 0.005, 0.19 and 0.52 m. With that depth the profile correction puts the two lit spheres' peaks exactly
where the correction at the true depth does (range and bearing error 0 against the twin, the same peak loss: +0.26 and
-5.28 dB against -5.25 at the true depth; uncorrected 0.28 and -1.08 m in range); the shadow-zone sphere has no direct
echo to correct either way. A thin result: three targets, one profile, no noise, a stopped platform.
Every number is ours (`0.886 lambda /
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

### 7.6 Proposed configuration for `fls_120k` as a cross (the proposal; the built file is `configs/sonars/fls_120k_cross.yaml`, Sec. 7.0)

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
    source_level_db_rms: 210.0   # with the full line driven; a quarter driven is about 12 dB lower (ours: 20 log10 4;
                                 # as built in sonar-z7v9: the level is the default beam's, others scaled from it)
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

### 7.7 Coded transmit, the sub-aperture level law and one-ping elevation: BUILT opt-in (SIM-2: `sonar-j530`, `sonar-dzz8`, `sonar-il2r`)

**Worse, approximate or not done first.** (1) **`up_down_chirp` misses the playbook's 0.4 deg on targets far off the
beam pair's centre:** on the moving-AUV acceptance case below the two outer targets (7.6 dB down in one beam) read
1.1 to 1.4 deg off (ours, measured): the other beam's sweep leaks through the matched filter about -24 dB re its own
peak (measured 0.00346 against 0.0548 at `B T = 200`; the rule of thumb `-10 log10(B T)` gives -23 dB), 16 dB re the
weak beam's level, and moves the level ratio by up to 1.4 dB. The centre target is within 0.04 deg. (2) **LFM
range-Doppler coupling separates up and down sweeps in range on a moving platform** (about +-0.12 m at 2 m/s and
120 kHz, 10 ms, 20 kHz; ours): narrow mode's pixel then holds one beam's peak and the other's skirt (5 to 15 deg
errors), so `up_down_chirp` needs `narrow_elevation(cell=(15, 1))` (a per-beam maximum over +-0.3 m). Subband beams
sweep the same way and shift together. (3) An element carrying M beams at once has up to M times one beam's peak
drive: amplifier and projector limits, and mutual coupling, are not modelled. (4) Reverberation per coded beam reuses
the generator state of the first (one realisation of the scatterers for every beam; ours); its strength and
absorption are taken at the sonar's band centre, not each sub-band's. (5) A coded ping refuses the projector's direct
path and receiver overload, cross-ping ghosts and `beam_floor_db`; only an analytic `lfm` transmit is coded; a coded
beam must state its width or take its aperture's (`beamwidth_el_deg: transmit` is refused). (6) No shipped sonar or
scene uses coded mode or `physical` levels; nothing moved (bit for bit, below). Metal: the coded loop calls the
existing synthesis once per beam and adds no kernel (the shader is still unrun on Apple hardware).

**Config** (`python/gpusonar/transmit_beams.py`). `transmit.schedule: {mode: coded, coding: subband | up_down_chirp,
beams: [ids], guard_fraction: 0.1, window_alpha: 0.25}` sends the listed beams in ONE ping. `subband` cuts the LFM
band into M equal sub-bands, beam m (in the listed order) sweeping sub-band m less a guard of `guard_fraction` of it
(half at each edge) with a Tukey window of `window_alpha` (both ours): `fls_120k_cross`'s 110-130 kHz gives
110.25-114.75, 115.25-119.75, 120.25-124.75 and 125.25-129.75 kHz, range resolution `c / (2 B_sub)` = 0.17 m instead
of 0.0375 m. `up_down_chirp` (M = 2) sweeps the full band up for beam 0 and down for beam 1 with the sonar's window:
full resolution, the leakage of (1). The record keeps the sonar's own waveform and an unsteered carrier beam block
(`id: coded`); the beam table goes into `metadata.extra_json` `gpusonar.transmit_coded` (id, steer, width at the beam's
band centre, body-frame boresight and line axis, elements, level, shading, waveform): no schema change (1.1.0).
`transmit.subaperture_level_mode: physical` (default `configured`) adds the coherent gain of a beam's amplitude
`shading` to the level rule: `20 log10((n g) / (n_d g_d))`, `g = (1/N) sum_n w_n`, 1 uniform and exactly 0.5 for the
periodic Hann window (-6.02 dB; ours from the window, and the same 0.50 as Harris 1978 Proc. IEEE 66(1) Table 1,
unconfirmed: not reread). A quarter-length unshaded sub-line stays -12.04 dB in both modes. A `shading: hann` beam
without a stated width takes `1.44 lambda / L` (Harris 1978 Table 1's 3-dB width, 1.44 bins against the uniform 0.89;
unconfirmed, not reread); the synthesized and fitted pattern stays the uniform line's sinc at that width (ours).

**Hann narrow-beam table** (`fls_120k_cross`, 24 x 5.288 mm, 120 kHz band centre, 1500 m/s; ours, from the rules above):

| Beam | Driven elements | Shading | -3 dB width | Level re the whole line, `configured` | `physical` |
| --- | --- | --- | --- | --- | --- |
| whole line | 24 | uniform | 5.00 deg | 0 dB | 0 dB |
| whole line | 24 | hann | 8.13 deg | 0 dB | -6.02 dB |
| quarter line | 6 | uniform | 20.0 deg | -12.04 dB | -12.04 dB |
| quarter line | 6 | hann | 32.5 deg | -12.04 dB | -18.06 dB |

Per-beam link budget: each beam's echo level is the sonar equation of `docs/DESIGN.md` with that beam's source level
(the table) and its pattern towards the target; a coded ping adds no level, and the matched filter of a sub-band has
`1 / M` of the band at the same duration (the same energy per beam, the same output SNR in white noise; range
resolution `M / (1 - guard)` coarser).

**Simulation** (`python/gpusonar/sim/simulator.py`): a coded ping synthesizes every beam's echoes (and reverberation
items) into the one record, calling the synthesis once per beam with the record made that beam's (waveform, level,
transmit element and beam block: `transmit_beams.apply_coded_beam`) and putting the carrier back after. Both engines
(NumPy eigenrays and pairing against C++: 0 difference measured on the subband case), host; the CUDA comparison is in
`tests/python/test_mills_cross.py` and waits for the GPU job.

**Imaging** (`python/gpusonar/recon/mills_cross.py`): `coded_records(record)` gives one copy of the ping per beam and
`coded_images(record, ranges, bearings)` images each with its own replica; `narrow_elevation(coded_images(...),
coded_records(record))` fits the beams' levels as for a cycle, from one ping.

**Accuracy on a moving AUV, one coded ping against a four-ping cycle** (ours, measured, `fls_120k_cross`, 2 m/s surge,
5 deg/s yaw, three points 50 m away at 2, 10 and 18 m depth = -9.3, -0.1, +9.1 deg, noise free;
`test_coded_single_ping_recovers_elevation_on_a_moving_turning_auv`):

| Method | Pings | Worst elevation error |
| --- | --- | --- |
| coded `subband`, M = 4 (n1..n4) | 1 | 0.35 deg (pings 0 and 3) |
| coded `up_down_chirp`, M = 2 (20 deg beams at +-6 deg), `cell=(15, 1)` | 1 | 0.04 deg centre target, 1.41 deg outer targets |
| narrow cycle n1..n4, each ping on its own fan (no ownship compensation) | 4 | 17.8 deg |

`cycle_images` (the world-fixed fan of Sec. 7.0) takes the platform's own motion out of a cycle; a target's own motion
between pings it does not (Sec. 7.0 (4)). A coded ping has neither.

**What did not move.** No shipped config uses `mode: coded`, `subaperture_level_mode` or `shading`; the records of
`fls_120k_cross_narrow_avoidance` (4 pings), `fls_120k_transit` (2 pings), `buried_cylinder` and `buried_objects`
on both engines are bit-for-bit those of the base commit (sha256 of samples and `extra_json`, ours).
