# SAS & 2-Row InSAS Surface/Seabed Multipath Suppression (`sonar-ya2c`, `D-368`)

## 1. What Remains Limited or Gets Worse First (`ours`)

1. **1-row linear SAS (`sas_auv`) cannot cancel cylindrical seabed-bounce copies (`db + bd` and `bb`) of proud/elevated targets from single-stave physics alone (`ours`):**
   - Over a flat reflecting seabed (`z = 25 m`) beneath a straight horizontal flight track (`z = 10 m`, altitude `H = 15 m`), the bottom-bounce mirror image of an elevated target at height $h$ sits at $(x_t, y_t, z_{\text{bed}} + h)$, on an exact cylinder of radius $\rho_b = \sqrt{y_t^2 + (H + h)^2}$ around the flight axis. Its range-versus-along-track history $R_{bb}(\Delta x) = \sqrt{\rho_b^2 + \Delta x^2}$ is geometrically identical to a true seabed scatterer at laid-over ground range $y_b = \sqrt{\rho_b^2 - H^2}$ (`CF = 0.92–0.94`), and for low proud targets ($h = 1\text{–}3\text{ m}$), the mixed direct+bed bounce (`db + bd`) has range-curvature mismatch $\delta R(\Delta x_{\max}) < 0.09\text{ mm} \ll \lambda$ (`CF = 0.93–0.94`).
   - Consequently, on **1-row `sas_auv_multipath`** (`90` pings, `2.5 cm` grid), `multipath_suppression="auto"` (`"subaperture"`) suppresses **all three `surface_mixed` (`sd + ds`) ghosts by `-9.18 to -26.02 dB`** (lifting target-to-surface-ghost ratio by `+9.2 to +26.0 dB` with `+0.00 dB` direct-peak loss and `0.000 mm` change to `-3 dB` mainlobe width), while global image kurtosis sharpness improves modestly (`44,208.0 -> 49,601.6` on the `19 m x 13 m` swath, vs `125,732.9` free-field) because `96%` of total image energy sits in the three `+80 dB` point targets' `direct`, `bed_mixed`, and `bed_both` peaks.
   - Resolving and rejecting `bed_mixed` (`db + bd`) and `bed_both` (`bb`) without false-positive hole-punching on extended seabed objects (across-track pipelines/cylinders) requires **vertical receive aperture (`>= 2` stacked rows, `insas_gate`)**, where `multipath_suppression="auto"` (`"combined"`) suppresses **all three multipath copy families (`bed_mixed`, `bed_both`, `surface_mixed`) by `-15.05 to -26.02 dB`** and restores multipath sharpness from **`17,940.1 -> 53,415.0`** (`100.6%` of the `53,112.9` free-field twin).
2. **Why `sas_image(..., multipath_suppression="off")` stays `"off"` as the raw function default while `configs/chains/sas_auv_multipath.yaml` and `MotionOptions.nadir_blank_factor = 1.05` are enabled by default (`ours`):**
   - Applying `multipath_suppression="auto"` (`"subaperture"`) to a sparse `free_field` scene (`wreck_sas` 28-ping slice, `10` scatterers/m²) attenuates incoherent inter-scatterer background sidelobes by `-20.55 dB` and multi-scatterer diffuse box speckle peak by `-2.59 dB` (raising sharpness `107.8 -> 299.3`), which alters developed Rayleigh speckle contrast (`std / mean == 1.0` in `tests/python/test_simcal.py`), raw `core.BackprojectSession` tile bit-equivalence (`tests/python/test_multigpu.py`), and forward-simulator ghost-placement assertions (`tests/python/test_multipath_scenes.py`).
   - Following the project's default rule, `sas_image` keeps `multipath_suppression="off"` as its raw linear backprojection default (matching `sound_speed_profile=None`), `configs/chains/sas_auv_multipath.yaml` enables `multipath_suppression: auto` by default for the multipath stripmap chain, and `motion.MotionOptions.nadir_blank_factor = 1.05` is **enabled by default** (`0` windows dropped on all side-looking swath captures `wreck_sas`, `minefield_sas`, and `test_motion.py`, bit-identical on existing scenes).

---

## 2. Physical Root Cause of SAS Multipath Degradation (`D-201`, `sonar-ya2c`)

In shallow water (`z = 0` at sea surface, `z` positive down, sonar at depth $z_s = 10\text{ m}$, flat medium-sand seabed at $z_b = 25\text{ m}$, altitude $H = z_b - z_s = 15\text{ m}$):

1. **Unbaffled vertical element sidelobes admit surface reflections (`confirmed` in `libs/core/include/sonar/core/directivity.hpp`):**
   - `sas_auv` (`200 kHz`, $\lambda = 7.5\text{ mm}$, `element_height = 0.03 m` $= 4\lambda$, tilted $20^\circ$ down) and `sas_minsas120` (`330 kHz`, $\lambda = 4.55\text{ mm}$, `element_height = 0.012 m` $= 2.64\lambda$, tilted $15^\circ$ down) radiate and receive across the entire front hemisphere ($\hat{\mathbf{d}} \cdot \hat{\mathbf{b}} > 0$) with rectangular-piston $\text{sinc}$ sidelobes (`-13 to -24 dB` one-way) and no upper-hemisphere acoustic baffle.
   - On the mixed surface path (`sd + ds`: out direct at $+20^\circ$ down in the `0 dB` main lobe, back via the sea surface at $\approx -39^\circ$ upward through a `-18 dB` elevation sidelobe, plus the reciprocal path adding coherently `+6 dB`), every target and seabed scatterer produces a surface-bounce copy `4–5 m` further out in ground range, raising the `sas_auv_multipath` seabed median by `+3.0 to +3.7 dB`.
2. **Quadratic range-migration mismatch on mixed surface paths (`ours`):**
   - A mixed two-leg bounce with closest-approach slant ranges $\rho_1 \ne \rho_2$ (e.g. $\rho_d \approx 42.7\text{ m}$, $\rho_s \approx 53.2\text{ m}$) has effective one-way range history along track ($\Delta x = x - x_t$):
     $$R_{\text{mixed}}(\Delta x) = \frac{\sqrt{\rho_1^2 + \Delta x^2} + \sqrt{\rho_2^2 + \Delta x^2}}{2} \approx \rho_m + \frac{\Delta x^2}{2 \rho_m} + \frac{\Delta x^2 (\rho_2 - \rho_1)^2}{8 \rho_1 \rho_2 \rho_m}, \qquad \rho_m = \frac{\rho_1 + \rho_2}{2}.$$
   - Across `sas_auv`'s `9 m` synthetic aperture ($\Delta x_{\max} \approx 4.5\text{ m}$), $\delta R_{\text{mixed}}(\Delta x_{\max}) \approx 2.56\text{ mm} \approx 0.34\lambda$ (`~245°` two-way phase error), causing azimuth squint sub-looks to dephase (`CF = 0.41–0.61` vs `0.93–0.95` on direct echoes).
3. **Coherent mixed seabed bounce (`db + bd`) and underground mirror (`bb`) on proud/elevated targets (`confirmed` in `D-201`):**
   - For a target at height $h > 0$ above a medium-sand seabed (near-total internal reflection $|R_{\text{bed}}| \approx 0.75\text{–}0.90$ below the $\sim 29^\circ$ critical grazing angle), the two reciprocal paths `db` and `bd` add coherently in phase ($2|R_{\text{bed}}| > 1$, `+2.7 to +6.6 dB` brighter than the direct echo!) at slant range $\rho_m = \frac{1}{2}(\rho_d + \rho_b)$, followed by the double bed bounce `bb` at $\rho_b = \sqrt{\rho_d^2 + 4 H h}$. Splitting each target into three bright peaks inflates $(\sum P_i)^2$ by `~20x` while $\sum P_i^2$ rises by `~7.2x`, dropping global kurtosis sharpness $N \sum P_i^2 / (\sum P_i)^2$ to `~1/2.8` (`178,767 -> 63,747`).
4. **Pre-seabed sea-surface glints in wide-window DPCA micronavigation (`ours`):**
   - In `python/gpusonar/motion.py`, correlation windows placed at slant ranges $R_{\text{slant}} \le H$ (before the seabed first return, e.g. `window.range = [9, 45] m` at `15 m` altitude) correlate front-hemisphere sea-surface glints (`z = 0 m`), whose heave derivative $\partial \tau / \partial z_s = +2 \cos\psi / c$ has the **opposite sign** to the clamped nadir seabed footprint $\partial \tau / \partial z_s = -2 / c$.

---

## 3. Equations & Implementation (`python/gpusonar/recon/sas.py`, `python/gpusonar/motion.py`)

### 3.1 Multi-Row Interferometric Vertical-Angle & Mirror-Witness Gate (`insas_gate`, `>= 2` rows; `ours`, InSAS phase relation `via secondary`)

Let stacked horizontal receive rows $r \in \{0, \dots, K-1\}$ (detected via `elevation.find_rows`) be backprojected separately onto the 3-D seabed grid $\mathbf{p}(i, j) \in \mathbb{R}^3$ via `core.backproject(..., weights=w_r)` on `Host`, `Cuda`, or `Metal`. Because the 3-D kernel compensates exact two-way travel times $\tau_r(\mathbf{p})$ to the imaging plane, the expected seabed interferometric phase is identically zero on-plane, and the local complex interferogram over a $W \times W$ box (`window_size = 3`) between the smallest-baseline adjacent pair $(I_{\text{up}}, I_{\text{dn}})$ with vertical baseline $B > 0$ yields:
$$\gamma_{12}(i, j) = \frac{\left|\langle I_{\text{up}} I_{\text{dn}}^* \rangle_W\right|}{\sqrt{\langle |I_{\text{up}}|^2 \rangle_W \langle |I_{\text{dn}}|^2 \rangle_W}}, \qquad \hat{h}(i, j) = \frac{R(i, j)}{k_c B} \arg\langle I_{\text{up}} I_{\text{dn}}^* \rangle_W,$$
where $k_c = 2\pi f_c / c_0$ and $R(i, j)$ is the closest-approach slant range from the track to $\mathbf{p}(i, j)$:
- **On-seabed scatterers**: $\hat{h} \approx 0\text{ m}$, $\gamma_{12} \approx 1 \implies w_{\text{insas}} = 1$.
- **Elevated / proud direct targets ($h > 0$)**: $\hat{h} \approx +h \in [0, H)$, $\gamma_{12} \approx 1 \implies w_{\text{insas}} = 1$.
- **Underground bottom-bounce mirrors (`bb`)**: $\hat{h} \approx -h < \text{min\_height\_m}$ (`-0.25 m`) $\implies$ rejected to `floor_gain` (`0.05`, `-26.02 dB`).
- **Underground-mirror-witnessed mixed bed bounce (`db + bd`, `suppress_mixed_bed = True`)**: At every local peak $(i, j_d)$ with $\hat{h}_d \ge 0.40\text{ m}$ and $\gamma_{12} \ge 0.90$, acoustic reflection in the seabed plane predicts the underground `bb` mirror at slant range $\hat{\rho}_b = \sqrt{\rho_d^2 + 4 H \hat{h}_d}$. Only if a coherent underground mirror witness is physically observed near $\hat{\rho}_b$ ($\hat{h} \in [-1.60\hat{h}_d, -0.55\hat{h}_d]$, $\gamma_{12} \ge 0.90$, and passive energy bound $0.05 P_d \le P_b \le 4 P_d$) is the halfway coherent `db + bd` foot ghost at $\hat{\rho}_m = \frac{1}{2}(\rho_d + \rho_{b,\text{witness}})$ gated where $|\hat{h}| < 0.45\hat{h}_d$ (`0` triggers in `free_field`).

### 3.2 Resolution-Preserving Azimuth Sub-Aperture Coherence Gate (`subaperture`, `>= 1` row; `ours`, multi-look CF `via secondary`)

The transmit azimuth cone (`fov_factor * tx.beamwidth_az`) is partitioned into $M$ squint sub-sectors ($M \le 6$, capped at $\lfloor N_{\text{pings,beam}} / 4 \rfloor$ so long staves like `sas_minsas120` hold $\ge 4$ pings per look; ray culling skips $(M-1)/M$ of blocks per look for `~1.0x` total runtime):
$$\text{CF}(i, j) = \frac{\left|\sum_{m=0}^{M-1} I_m(i, j)\right|^2}{M_{\text{illum}}(i, j) \sum_{m=0}^{M-1} |I_m(i, j)|^2 + \epsilon}, \qquad \widetilde{\text{CF}}(i, j) = \max_{(\Delta i, \Delta j) \in \mathcal{P}_{\text{res}}} \text{CF}(i + \Delta i, j + \Delta j).$$
Evaluating `CF` pixelwise narrows a point target's `-3 dB` width because the full-aperture `-3 dB` skirt is where sub-looks dephase by $\pi/2$ ($\text{CF} = 0.5$). Max-pooling `CF` over $\mathcal{P}_{\text{res}}$ (`_resolution_pool_shape`: $\pm 1.25$ diffraction cells $[\Delta x_{\text{res}}, \Delta r_{\text{res}}]$ converted to pixels from `points`) holds $\widetilde{\text{CF}}$ constant across the entire mainlobe (`0.000 mm` `-3 dB` width change at any pixel step from `1 mm` to `4 cm`, `0.00 dB` peak loss) while attenuating defocused `surface_mixed` ghosts ($\widetilde{\text{CF}} = 0.41\text{–}0.61$) via a linear ramp on `[0.62, 0.88]` down to `floor_gain = 0.05` (`-26.02 dB`).

### 3.3 DPCA Pre-Seabed / Surface-Mirror Window Blanking & Multi-Row Pairing (`python/gpusonar/motion.py`, `ours`)

- `MotionOptions.nadir_blank_factor: float | None = 1.05` (on by default): drops correlation windows with $R_{\text{slant}} < 1.05 |z_{\text{floor}} - z_{\text{pose}}|$ before correlation and excludes them from `window_energy_db`'s median reference, recording `stats["rejected_nadir"]`.
- `_array_rows` in `phase_centre_shift` and `measure_delays`: detects multi-row `stacked_lines` arrays and pairs overlapping DPCA phase centres strictly within the same vertical row ($z_{\text{lever},1} = z_{\text{lever},2}$).

---

## 4. Measured Before -> After Benchmarks (Host Backend, `ours`)

### 4.1 1-Row Stripmap SAS: `sas_auv_multipath` vs `sas_auv_multipath_free` (`90` pings, `2.5 cm` grid, `x in [5, 24] m, y in [36, 49] m`)

| Metric | Free-Field (`off`) | Multipath (`off`, Before) | Multipath (`"auto"` = `subaperture`, After) | Change (Before -> After) |
| --- | ---: | ---: | ---: | ---: |
| Image kurtosis sharpness | `125,732.9` | `44,208.0` | `49,601.6` | **`+12.2%`** (1-row bed copies remain; see 2-row below) |
| `point_1m` direct peak / `surface_mixed` ghost | — | `0.00 dB` / `TGR 24.1 dB` | **`+0.00 dB`** / **`-26.02 dB`** (`TGR 50.1 dB`) | **`26.02 dB` ghost suppression** |
| `point_3m` direct peak / `surface_mixed` ghost | — | `0.00 dB` / `TGR 19.9 dB` | **`+0.00 dB`** / **`-26.02 dB`** (`TGR 45.9 dB`) | **`26.02 dB` ghost suppression** |
| `point_8m` direct peak / `surface_mixed` ghost | — | `0.00 dB` / `TGR 12.0 dB` | **`+0.00 dB`** / **`-9.18 dB`** (`TGR 21.2 dB`) | **`9.18 dB` ghost suppression** |
| Along-track `-3 dB` width (`stripmap_points`, `1 mm` cut) | `20.702 mm` | `20.702 mm` | **`20.702 mm`** | **`0.000 mm` (`0.00%` distortion)** |
| Cross-track `-3 dB` width (`stripmap_points`, `1 mm` cut) | `18.805 mm` | `18.805 mm` | **`18.805 mm`** | **`0.000 mm` (`0.00%` distortion)** |

### 4.2 2-Row Interferometric SAS: `sas_auv` 2-Row (`B = 15 mm = 2.0 lambda`, `44` pings) & `sas_minsas120` 2-Row (`330 kHz`, `48x2` ch, `B = 10 mm = 2.2 lambda`, `18` pings)

| Scenario & Target | Interferometric Height $\hat{h}$ (Truth) | Direct Peak $\Delta$ | `bed_mixed` (`db+bd`) $\Delta$ | `bed_both` (`bb`) $\Delta$ | `surface_mixed` (`sd+ds`) $\Delta$ | Sharpness: Free / MP Before -> MP `"auto"` |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `sas_auv` 2-row `point_1m` | **`+1.00 m`** (`+1.00 m`) | **`+0.00 dB`** | **`-26.02 dB`** | **`-26.02 dB`** | **`-26.02 dB`** | `53,112.9` / `17,940.1` -> **`53,415.0`** (**`2.98x`, `100.6%` of free-field**) |
| `sas_auv` 2-row `point_3m` | **`+2.98 m`** (`+3.00 m`) | **`+0.00 dB`** | **`-26.02 dB`** | **`-26.02 dB`** | **`-26.02 dB`** | (`insas_gate` alone: `47,496.2`, `89.4%` of free-field) |
| `sas_auv` 2-row `point_8m` | **`+7.74 m`** (`+8.00 m`) | **`+0.00 dB`** | **`-26.02 dB`** | **`-26.02 dB`** | **`-15.05 dB`** | Free-field `mixed_bed_triggers`: **`0`** |
| `sas_minsas120` 2-row `target_2m` | **`+1.97 m`** (`+2.00 m`) | **`+0.00 dB`** | **`-26.02 dB`** | **`-26.02 dB`** | — | `8,210.0` / `4,352.2` -> **`7,741.0`** (**`1.78x`, `94.3%` of free-field**) |
| `examples/sas_multipath_suppression.py` (`30` pings) | **`+2.98 m`** (`+3.00 m`) | **`+0.00 dB`** | **`-26.02 dB`** | **`-26.02 dB`** | **`-26.02 dB`** | `10,088.0` / `3,696.5` -> **`9,819.3`** (**`2.66x`, `97.3%` of free-field**; `-3 dB` width `20.48 -> 20.48 mm`) |

### 4.3 `sas_auv_mesh_multipath`, Free-Field `wreck_sas` Check, and DPCA Surface-Glint Blanking

| Case | Metric | Before (`off` / `nadir_blank_factor=None`) | After (`"auto"` / `nadir_blank_factor=1.05`) | Notes (`ours`) |
| --- | --- | ---: | ---: | --- |
| `sas_auv_mesh_multipath` (`12` pings, Sea State 3) | Image sharpness (`free = 8,238.0`) | `3,577.1` | **`3,976.5`** (`+11.2%`) | 1-row `sas_auv`, short `3.52 m` track (`< 8.1 m` full aperture) |
| `sas_auv_mesh_multipath` | `point_3m` direct / surface ghost | `0.00 dB` / `TGR 29.2 dB` | **`+0.00 dB`** / **`-11.12 dB`** (`TGR 40.3 dB`) | `manta_mine` faceted cone peak `-2.63 dB` on short aperture |
| Wide-window DPCA (`[9, 45] m`, front-hemisphere surface glints at `z = 0 m`) | Sway trajectory RMS (`lambda = 7.5 mm`) | `1.622 mm` (`0.216 lambda`, **fails** `lambda / 20`) | **`0.069 mm`** (`0.0092 lambda`, **`23.5x` lower**) | `rejected_nadir = 88` pre-seabed windows blanked by default |
| Wide-window DPCA (`[9, 45] m`, `12` pings) | Heave trajectory RMS (`lambda = 7.5 mm`) | `1.147 mm` (`0.153 lambda`) | **`0.045 mm`** (`0.0060 lambda`, **`25.5x` lower**) | Prevents opposite-sign surface heave corruption |
| `wreck_sas` (`free_field` 28-ping slice, `[38, 52] m` swath) | DPCA `rejected_nadir` / wreck peak $\Delta$ (`"auto"`) | `0` / `0.00 dB` (`sharpness 107.8`) | **`0` windows dropped** / `-2.59 dB` (`sharpness 299.3`) | DPCA bit-identical on side-looking swath; `"off"` kept as raw `sas_image` default |

---

## 5. Verification & Reproducibility

```bash
OMP_NUM_THREADS=2 PYTHONPATH="$PWD/python:$PWD/tools" python3 -m pytest \
  tests/python/test_sas_multipath.py tests/python/test_sas.py \
  tests/python/test_minsas_resolution.py tests/python/test_multipath_scenes.py \
  tests/python/test_multigpu.py tests/python/test_pipeline.py -q -p no:cacheprovider

OMP_NUM_THREADS=2 PYTHONPATH="$PWD/python:$PWD/tools" python3 examples/sas_multipath_suppression.py
```
