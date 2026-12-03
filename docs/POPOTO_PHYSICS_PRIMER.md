# Popoto Long-Range Array Physics Primer: From Sound Waves in Water to 3-D Beams, Refraction, and 12 km Detection

**Status & Epistemic Hygiene (`docs/STATUS.md`, `docs/REFERENCES.md`):** Nothing in this repository has been built in hardware or tested in water yet. Throughout this guide we mark facts with the project's four source-status words:
- **`confirmed`:** stated directly by the project owner (`32` hydrophones per row, `9 m x 2 m` vertical flat vehicle face, `500 m` maximum operating depth, `SPRINT-Nav` IMU/DVL name) or read directly in an open primary reference (`APL-UW TR 0702`, Mackenzie 1981, Francois & Garrison 1982, Jackson & Richardson 2007, Nennouche et al. 2026 / Keiffer et al. 1995).
- **`via secondary`:** read in an opened document quoting an unopened sheet (`docs/plan/GPU-FLS-Phased-Plan.pdf` quoting Popoto `PMM6081` `8` inputs, `43 dB` preamp, `37 mVpp` input full scale, `100 Hz` high-pass, `10–100 kHz` nominal band; Massa `TR-1075D` projector sheets; Chapman-Harris surface backscatter via McDaniel 1993; WMO sea-state median wind speeds via `UnderwaterAcoustics.jl`).
- **`ours`:** closed-form wave/array physics, design choices (`d = 0.15 m` row pitch, unequal `[-0.75, -0.20, +0.75] m` 3-row Vernier heights, `2 s` `4–6 kHz` hyperbolic FM sweep in `D-256`, `cfar.hull_span_m: 100.0` in `D-293`), and simulated numbers produced by `gpusonar`.
- **`unconfirmed`:** typed hardware/operational assumptions awaiting bench or sea measurement (`102.4 kHz` 24-bit simultaneous sampling, `-208 dB re 1 V/uPa` array hydrophone sensitivity, `197 dB` / `203 dB` rms projector source levels, `0.05 s` overload blanking recovery, `temperate_climatology.yaml` pre-mission sound-speed profile, and illustrative site/target strengths).

For full array wiring tables, all 27 base sonar configs, and the interactive offline 3-D WebGL beam explorer, see [HYDROPHONE_LAYOUTS.md](HYDROPHONE_LAYOUTS.md) ([layouts/beams_3d_viewer.html](layouts/beams_3d_viewer.html)), [ARCHITECTURE.md](ARCHITECTURE.md), and [handoff/HARDWARE.md](handoff/HARDWARE.md).

---

## 1. Sound Scales in Water & How Digital Beamforming Steers Without Moving Parts

If your intuition comes from cameras, lidar, or radar, underwater acoustics flips almost every scale upside down:

1. **Sound in seawater is ~200,000x slower than radio waves (`confirmed`):** Nominal sound speed is $c \approx 1500\text{ m/s}$ (`acoustics.NOMINAL_SOUND_SPEED`). Reaching a target at $R = 12\text{ km}$ and returning ($24\text{ km}$ round trip) takes **$16.0\text{ seconds}$** of flight time (`18.93 s` ping interval on `popoto_face_3x32`).
2. **Wavelengths are human-scale (`0.25–0.375 m`):** Across Popoto's `4–6 kHz` band (`f_c = 5 kHz`), the acoustic wavelength $\lambda = c / f$ is:
   - **$0.375\text{ m}$ (`37.5 cm`) at `4 kHz`**,
   - **$0.300\text{ m}$ (`30.0 cm`) at `5 kHz`**,
   - **$0.250\text{ m}$ (`25.0 cm`) at `6 kHz`**.
   Because angular beamwidth in radians scales as $\Delta\theta \approx 0.886\,\lambda / L$, forming a crisp `~3°` horizontal beam at `5 kHz` requires a physical aperture nearly **`5 metres` long** (`32` hydrophones at `d = 0.15 m` = `4.65 m` center-to-center, `4.80 m` effective length $N d$; `configs/builds/modules/long_4p8m.yaml`, `ours`).
3. **Why a `2.0 s` transmit pulse blinds `0–1.5 km` yet resolves `0.375 m`:**
   - While the projector transmits its `2.0 s` pulse (`197 dB re 1 uPa @ 1 m` rms `unconfirmed` baseline), the outgoing wave train in the water is **$c T = 1500 \times 2.0 = 3000\text{ m}$ long**. Because the projector sits ~`1.7 m` from the nearest hydrophone on the same vehicle face, direct blast hits the receivers at `~192 dB` (`+22 dB` above the `PMM6081`'s `37 mVpp` / `173.3 dB` input full scale, `unconfirmed` recovery). No faint target echo arriving before $t = 2.0\text{ s}$ can be heard cleanly — creating a **monostatic blind zone** of $R_{\text{blind}} = c T / 2 = 1.50\text{ km}$ (`3.00 km` on the `4.0 s` Sea State 5 alternate `popoto_face_3x32_ss5`).
   - Once an echo arrives, **pulse compression** (`libs/core/src/conditioning.cpp`, `python/gpusonar/processing.py`) cross-correlates the `2.0 s` recording against the transmitted `4–6 kHz` chirp ($B = 2000\text{ Hz}$). Every frequency inside the sweep aligns in phase at a single instant of width $\Delta t = 1/B = 0.5\text{ ms}$, compressing a `3000 m` wave packet into a **$\Delta R = c / (2B) = 0.375\text{ m}$ range cell** while boosting peak signal-to-noise power by $10\log_{10}(B T) = 10\log_{10}(4000) = \mathbf{+36.0\text{ dB}}$ (`ours`).

![Sound scales, ping timeline, pulse compression, and digital delay-and-sum beamforming](primer/01_sound_scales_and_beamforming.png)

### How Delay-and-Sum Beamforming Forms All 241 Beams at Once

Nothing on Popoto moves mechanically. Each hydrophone is an omnidirectional pressure sensor (`-208 dB re 1 V/uPa`, `unconfirmed`) digitized continuously at `102.4 kHz` (`unconfirmed`).
- A plane wave arriving from starboard azimuth $\theta_0$ (measured toward the bow `+x` from starboard broadside `+y`) reaches hydrophone $x_n$ earlier or later than the array center by:
  $$\tau_n(\theta_0) = \frac{x_n \sin\theta_0}{c}$$
  At $\theta_0 = +25^\circ$ across a `4.65 m` row, the end-to-end tilt is $4.65 \sin 25^\circ / 1500 = 1.31\text{ ms}$ (`134` ADC samples). In near-field or curved-wavefront backprojection (`libs/recon`, `libs/live/src/beamform.cpp`), the exact spherical/eigenray travel time replaces the plane-wave dot product.
- When software shifts each channel $n$ by $-\tau_n(\theta_0)$ and sums all $N = 32$ channels:
  - Echoes truly arriving from $\theta_0$ line up crest-to-crest: amplitude grows by $N$ ($32\times$), power by $N^2$ ($1024\times$).
  - Uncorrelated noise adds as a random walk: RMS amplitude grows by $\sqrt{N}$, power by $N$ ($32\times$).
  - Net **Array Gain** against isotropic noise at $\lambda/2$ spacing is $AG = 10\log_{10}(32) = \mathbf{+15.05\text{ dB}}$ (`gpusonar.sonar_equation.isotropic_noise_gain_db`).
- **Simultaneous receive fan:** Because the projector floods the wide starboard sector on every ping and the raw channel voltages sit in GPU memory, `LiveChain` evaluates **`241` steering tables simultaneously** (`-60°` to `+60°` in `0.5°` steps; see also [layouts/formed_beams_3d.png](layouts/formed_beams_3d.png)). Neighboring `0.5°` beams overlap by `> 90 %` of their `3.2°–5.4°` mainlobes, so **no target ever slips "between" beams**.

---

## 2. Main Lobes, Sidelobes, Port/Starboard Mirror & Grating Lobes (Spatial Aliasing)

Summing a finite row of discrete sensors behaves like taking a spatial Fourier transform: finite length creates **sidelobes**, 1-D colinearity creates a **left/right mirror**, and discrete element spacing creates **grating lobes** when hydrophones sit farther than half a wavelength apart.

![Main lobes, Hann vs rectangular sidelobe shading, port/starboard mirror, and 4-6 kHz grating lobes](primer/02_lobes_shading_and_grating.png)

### 2.1 Sidelobes & Aperture Shading (`window: hann` vs `uniform`)
- **Uniform (rectangular) weights** give the sharpest possible `-3 dB` beamwidth ($\Delta\theta_{-3\text{dB}} \approx 0.886\,\lambda / (N d) = 3.17^\circ$ at `5 kHz` for `32 x 0.15 m`), because the ends of the `4.80 m` aperture contribute full leverage. However, the sharp boxcar edge rings in angle (`sinc` pattern), leaving a **`-13.3 dB` first sidelobe**. If a loud `+25 dB` merchant ship sits at bearing `+10°`, its echo leaks into the `+5°` and `+15°` beams at `+11.7 dB` — looking like ghost contacts!
- **Hann (raised-cosine) shading** (`libs/live/src/beamform.cpp` default) gently tapers element weights to zero at both ends of the row. The first sidelobe plunges by `18.2 dB` down to **`-31.5 dB`**, preventing loud ships or seabed highlights from polluting adjacent bearings, at the cost of widening the `-3 dB` beam to **$5.38^\circ$** and losing `~1.76 dB` of white-noise array gain (`equivalent noise N` drops from `32` to `~21.3`).
- **Endfire broadening:** As you steer away from broadside ($\theta_0 = 0^\circ$) toward the bow or stern, the projected aperture shrinks by $\cos\theta_0$. At $\theta_0 = \pm 60^\circ$, $\cos 60^\circ = 0.5$, so the beam is **twice as wide** (`~6.3°` uniform, `~10.8°` Hann) as at broadside!

### 2.2 Port / Starboard Conical Mirror Ambiguity
- A single 1-D line of omnidirectional hydrophones along the `+x` axis only measures arrival-time slope along `x`, which depends solely on the cone angle from the `+x` axis.
- Consequently, a wave arriving from `+30°` forward of **starboard** broadside produces the **exact same per-channel delays** as a wave arriving from `+30°` forward of **port** broadside (`150°` from starboard), or from directly above/below on the same cone!
- Towed thin-line arrays need twin/triplet hydrophone staves or a ship turn to break port/starboard ambiguity. Popoto avoids port/starboard confusion mechanically by mounting flat against the solid `9 m x 2 m` vehicle hull (`look: starboard`, `confirmed` geometry), which acoustically baffles the port hemisphere.

### 2.3 Grating Lobes (Spatial Aliasing) Across `4–6 kHz`
Just as sampling time too slowly aliases high frequencies (`Nyquist`), spacing hydrophones farther apart than $\lambda / 2$ aliases spatial angles! Whenever the inter-element phase step between steered angle $\theta_0$ and another real angle $\theta_{\text{GL}}$ differs by a whole multiple of $2\pi$ ($1\text{ wavelength}$ of path difference per pitch $d$):

$$\sin\theta_{\text{GL}} = \sin\theta_0 \mp \frac{\lambda}{d}$$

a **full `0 dB` twin mainlobe** ("grating lobe") appears in real water at $\theta_{\text{GL}}$, completely immune to Hann or Taylor shading! To steer cleanly out to $\pm|\theta_{\max}|$ at the highest frequency $f_{\max}$ ($\lambda_{\min} = c / f_{\max}$), pitch must satisfy:

$$\frac{d}{\lambda_{\min}} \le \frac{1}{1 + |\sin\theta_{\max}|} \quad\Longleftrightarrow\quad |\theta_{\text{alias-free}}| = \arcsin\!\left(\frac{\lambda}{d} - 1\right)$$

Look at how sensitive `4–6 kHz` Popoto is to element pitch $d$ (`c = 1500 m/s`):

| Row Design | Pitch `d` | Total Row Span `(N-1)d` | `d / lambda` @ `4 / 5 / 6 kHz` | Alias-Free Limit @ `4 / 5 / 6 kHz` | What Happens When Steered to `+60°` @ `6 kHz`? |
| --- | --- | --- | --- | --- | --- |
| Ideal $\lambda_{\min}/2$ (`ours`) | `0.125 m` | `3.875 m` | `0.33 / 0.42 / 0.50` | `±90.0° / ±90.0° / ±90.0°` | **Zero grating lobes** anywhere in real space |
| **Shipped `long_4p8m`** (`ours`, `sonar-68e`) | **`0.150 m`** | **`4.650 m`** (`4.80 m` eff.) | `0.40 / 0.50 / 0.60` | `±90.0° / ±90.0° / ±41.8°` | Spawns a `0 dB` narrowband alias aft at **`-53.2°`** (`-57.9°` when steered to `+55°`) |
| Stretched 6 m candidate (`ours` trade example) | `0.190 m` | `5.890 m` (`6.08 m` eff.) | `0.51 / 0.63 / 0.76` | `±77.0° / ±35.4° / ±18.4°` | Spawns a `0 dB` narrowband alias right in the central sector at **`-26.7°`**! |

**Why broadband HFM helps — but does not cure — grating lobes:** Across a `4–6 kHz` chirp, the true target lobe stays locked at $\theta_0 = +60^\circ$ at every frequency, while the grating lobe sweeps across angle with $\lambda = c/f$ (e.g., from `-53.2°` at `6 kHz` toward `-90°` endfire below `5.36 kHz` for `d = 0.15 m`), smearing its wideband peak down by `~8–12 dB` (see [layouts/beams_3d_steered_and_vernier.png](layouts/beams_3d_steered_and_vernier.png)). Still, a narrowband tonal passive source at `6 kHz` or a very loud echo beyond `±41.8°` on `d = 0.15 m` produces a sharp false bearing (`sonar-68e`).

---

## 3. 3-D Volumetric Beams, Unequal-Row Vernier Depth & Multipath Timing

### 3.1 Why `1x32` Is a Vertical "Taco Shell" & How `3x32` Focuses Elevation
- **Single row (`1x32`, e.g. `popoto_face_1x32`):** Has `4.80 m` (`16 lambda`) of horizontal aperture along `+x`, but **`0 m` of vertical aperture** along `z`. In 3-D (`Panel A1` below), each receive beam is a thin vertical **taco-shell / fan slice** (`3.2°` wide horizontally × `180°` tall vertically on the starboard side). A surface ship at `z = 5 m` (`+1.4°` elevation) and a deep submarine at `z = 250 m` (`-6.2°` elevation) at the same slant range and azimuth land in the **exact same receive cell**!
- **Three stacked rows (`3x32`, `popoto_face_3x32`):** Spanning `1.50 m` vertically (`5.0 lambda` at `5 kHz`) compresses the vertical `-3 dB` beamwidth to $\Delta\phi_{-3\text{dB}} \approx 0.886 \times 0.30 / 1.50 = 0.177\text{ rad} = \mathbf{10.2^\circ}$ (`Panel A2`; see also [figures/scenes/popoto_12km_3row_3d.png](figures/scenes/popoto_12km_3row_3d.png)).
- **Two-stage live pipeline (`libs/live/include/sonar/live/elevation.hpp`, `python/gpusonar/elevation.py`):**
  1. **Stage 1 (Detection without blind spots):** Each of the 3 rows independently forms its `241` wide-elevation (`180°`) horizontal beams, and `LiveChain` sums the **three row powers incoherently**. That guarantees a target at *any* elevation angle is detected without needing a 2-D grid of `241 x 121` beams across the entire ocean!
  2. **Stage 2 (Coherent elevation & depth):** Only at the `(range, bearing)` cells where Stage 1 triggers a detection, Stage 2 coherently steers **`121` vertical elevation beams** (`-30°` to `+30°` in `0.5°` steps, roll-compensated by `SPRINT-Nav` arrival attitude) across the 3 rows to measure arrival elevation $\hat{\phi}$ to sub-beamwidth precision.

![3-D taco-shell vs pencil beams, unequal Vernier row spacing, and Lloyd's mirror multipath timing](primer/03_3d_beams_and_vernier_depth.png)

### 3.2 Why Popoto Uses UNEQUAL Row Heights (`[-0.75, -0.20, +0.75] m`) — The Vernier Trick
On a `2 m` tall vehicle face (`1.50 m` outer vertical baseline = `5 lambda` at `5 kHz`), why not space the 3 rows equally?
- **Two rows (`2x32` at `-0.75 m, +0.75 m`, spacing `1.50 m = 5 lambda`):** Grating lobes repeat at `0 dB` (`-0.6 dB` wideband) every $\arcsin(0.30 / 1.50) = \mathbf{11.5^\circ}$ (`0°, ±11.5°, ±23.6°, ±36.9°...`). Anywhere water is deep enough for echoes to span more than `11.5°`, two rows cannot tell which lobe is real!
- **Three EQUAL rows (`-0.75, 0.00, +0.75 m`, spacing `0.75 m = 2.5 lambda`):** Still has a uniform grid period of `0.75 m`, spawning a **full `0 dB` narrowband (`-1.5 dB` wideband) vertical grating twin around $\pm\arcsin(0.30 / 0.75) = \mathbf{\pm 23.6^\circ}$** (`red dashed curve` in `Panel B`)!
- **Three UNEQUAL rows (`[-0.75, -0.20, +0.75] m`, i.e. `{0.00, 0.55, 1.50} m` above the bottom row; `ours`):** Offsetting the middle row by `20 cm` down creates three pairwise vertical baselines — **`0.55 m` (`1.83 lambda`)**, **`0.95 m` (`3.17 lambda`)**, and **`1.50 m` (`5.00 lambda`)** — whose grating-lobe angles (`±33.1°`, `±18.4°`, `±11.5°`) **never line up** (`Vernier` / coprime interferometry)! Across the `4–6 kHz` HFM band, the highest false elevation sidelobe anywhere drops to **`-4.20 dB`** (`blue solid curve` in `Panel B`; tightening the middle row further to `{0.00, 0.42, 1.50} m`, `teal dash-dot`, similarly staggers aliases so only one unambiguous peak stands inside the ray-bounded water sector).

### 3.3 Lloyd's Mirror ($R^{-4}$ Surface Cancellation) & Surface-Bounce Depth Timing (`multipath_depth`)
Water meets air at the sea surface with a 3,600x acoustic impedance drop ($\rho_{\text{air}} c_{\text{air}} \ll \rho_w c_w$), making the calm sea surface a **pressure-release mirror with reflection coefficient $\mu \approx -1$ (`180°` phase flip, `confirmed`)**. Every target at depth $z_t$ observed from ownship depth $z_{\text{own}}$ at horizontal range $R$ therefore illuminates the array along **two near-direct paths**: the direct path $R_{\text{dir}} = \sqrt{R^2 + (z_t - z_{\text{own}})^2}$ and the surface-reflected image path $R_{\text{surf}} = \sqrt{R^2 + (z_t + z_{\text{own}})^2}$, separated by one-way travel-time lag:

$$\Delta\tau_{\text{1-way}} = \frac{R_{\text{surf}} - R_{\text{dir}}}{c} \approx \frac{2\, z_{\text{own}}\, z_t}{c\, R}$$

This single formula creates **two dramatically different regimes** (`Panel C` above):
1. **Destructive Lloyd's Mirror Fade ($\Delta\tau \ll 1/f_c = 0.20\text{ ms}$, shallow targets at long range):** For a shallow surface ship draught ($z_t = 5\text{ m}$) and $z_{\text{own}} = 30\text{ m}$ at $R = 12\text{ km}$, $\Delta\tau_{\text{1-way}} \approx 2(30)(5) / (1500 \times 12000) = 0.017\text{ ms}$ (`1/12` of a `5 kHz` cycle!). Because the surface bounce flipped sign ($\mu = -1$), the direct and surface-reflected waves **partially cancel each other** (`-5.7 dB` one-way, `-11.4 dB` two-way, and `-23.3 dB` two-way at `z_own = 15 m`), turning normal $R^{-2}$ one-way intensity spreading into brutal **$R^{-4}$ (`40 log10 R` one-way / `80 log10 R` two-way) Lloyd's-mirror roll-off** (`python/gpusonar/lloyd.py`)! Diving deeper ($z_{\text{own}}$ larger) pushes the first constructive interference lobe shallower so you can hold surface ships.
2. **Resolved Surface-Echo Depth Timing ($\Delta\tau > 1/B = 0.50\text{ ms}$, submerged targets at mid range):** For a submarine at $z_t = 80\text{ m}$ and $z_{\text{own}} = 30\text{ m}$ out to $R = 6.4\text{ km}$, $\Delta\tau_{\text{1-way}} \ge 0.50\text{ ms}$ exceeds Popoto's `0.375 m` (`0.5 ms`) compressed pulse width! The matched filter resolves discrete direct, single-surface-bounce ($\Delta\tau_{\text{1-way}}$), and double-surface-bounce ($2\Delta\tau_{\text{1-way}} = 4 z_{\text{own}} z_t / (c R)$) peaks, allowing opt-in `multipath_depth` (`python/gpusonar/multipath_depth.py`, `D-280`) to solve for target depth $z_t$ directly from echo lag **even on a 1-row array**!

---

## 4. Sound Velocity $c(z)$, Snell's Law Refraction, Shadow Zones & Surface Ducts

Sound does **not** travel in straight lines in the ocean. Seawater sound speed $c(T, S, z)$ (`acoustics.sound_speed`, Mackenzie 1981 `confirmed`) varies between `~1450` and `~1545 m/s` under three competing physical levers:
- **Temperature $T$:** **`+4.0 to +4.6 m/s per +1 °C`** (dominates the upper `0–600 m` sunlit/seasonal ocean).
- **Salinity $S$:** **`+1.3 m/s per +1 PSU`** (matters mainly near river plumes, ice melt, and haloclines / fjords).
- **Hydrostatic Pressure (Depth $z$):** **`+0.0163 to +0.017 m/s per metre` (`+17 m/s per km`)** — water compressed under weight gets stiffer faster than denser, so once temperature stops dropping below `~600–1000 m`, sound speed **rises relentlessly all the way to the abyssal seafloor**!

### The Golden Rule of Underwater Refraction (Snell's Law)
Along any ray in a horizontally stratified ocean $c(z)$, the horizontal phase speed is conserved (`raytrace.py`):

$$\frac{\cos\theta(z)}{c(z)} = p = \text{constant} \quad\Longrightarrow\quad \frac{d\theta}{dr} = -\frac{1}{c}\frac{dc}{dz}\quad (\text{grazing angle }\theta\text{ positive down})$$

**Intuition (`wavefront marching-band rule`):** Imagine a marching band advancing horizontally across water where the upper row walks faster (`1520 m/s` warm top) than the lower row (`1490 m/s` cold thermocline). The faster upper edge pulls ahead, **pivoting the entire wavefront downward into the slower water**! **Sound rays ALWAYS curve toward SLOWER sound speed.**

![Sound speed profiles, Snell's law, summer shadow zones, winter surface ducts, and 12 km refraction depth bias](primer/04_sound_velocity_and_refraction.png)

### 4.1 Three Classic Tactical Regimes (`Panel B, C1, C2` above)
1. **Summer Downward-Refracting Thermocline & Acoustic Shadow Zones (`Panel B`, `summer_60m_mud_profile`):** Solar heating warms the top `15 m` to `1522 m/s` over `1490 m/s` bottom water (`Δc = -32 m/s`). Every ray launched from `z_own = 10 m` bends sharply downward into the lossy mud seabed (`c_b = 1500 m/s`). Beyond **`2.8–4.0 km`**, **zero direct or refracted rays remain in the upper `14 m`** — creating an **Acoustic Shadow Zone** where a loud `+25 dB` surface ship at `6.5 km` drops by `> 60 dB` and becomes practically invisible unless the sonar dives *below* the thermocline (`tools/popoto_depth_planner.py`)!
2. **Winter Mixed-Layer Surface Duct (`Panel C1`, `winter_200m_sand_profile`):** Wind and cooling stir the upper `50–100 m` to a uniform temperature (`isothermal`). With temperature constant, hydrostatic pressure (`+0.017 m/s/m`) makes sound slightly faster at the base of the mixed layer (`Sonic Layer Depth`, SLD) than at the sea surface! Shallow rays (`|theta| < 2.4°` for an `80 m` duct) curve gently **upward**, bounce off the sea surface, curve upward again, and stay trapped in the duct with cylindrical `~10 log10 R` spreading — **until rough seas (`Sea State 5`, `12.6 m/s` wind) fill the top few metres with microbubbles that strip energy on every bounce**!
3. **Why `0.4°` of Ray Bending Ruins Straight-Line Depth at `12 km` (`Panel C2`, `D-293`):** Under a gentle gradient $g = dc/dz$, ray curvature radius is $R_c \approx c / |g|$, deflecting target depth relative to a straight line drawn along arrival angle $\hat{\phi}$ by:
   $$\Delta z_{\text{refraction}} \approx \frac{1}{2}\frac{g}{c}\,R^2$$
   Notice the **$R^2$ scaling**! At `R = 1.5 km`, refraction bends a ray by `< 2 m` (negligible). At **`R = 12 km`** (`64x` larger $R^2$!), even a mild thermocline bends the ray by **`130–180 m`**! In `D-293` across 24 profile realizations:
   - Using only own-ship local sound speed (`rung: local`, `0.017 s^-1` fallback): `12 km` median depth error is **`148.8 m`** with honest uncertainty **`±2479 m`** (`0/24` submerged targets separated from surface ships).
   - Tracing arcs (`libs/live/src/raytrace.cpp`) through the anchored pre-mission climatology (`rung: pre_mission`, `temperate_climatology.yaml`, `unconfirmed` operational feed): `12 km` median depth error drops to **`16.4 m`** (`±70 m` sigma, separating `submerged >= 60 m` in `9/24` cases at `12 km` and `15/24` at `8 km`, while deep unmeasured eddies still bound worst single-ping error to `564 m`).
   - **Operational ocean feeds & live AUV dive blending (`environment_feeds.py`, `tools/fetch_environment.py`, [PHYSICS_NOTES.md](PHYSICS_NOTES.md) §39):** Pre-mission profiles are built from `Argo`/`CMEMS` CTD casts, ocean forecasts, or `WOA23` climatology (`resolve_ssp_ladder`, using either Mackenzie 1981 `confirmed` or the 75-term `TEOS-10` specific-volume polynomial of Roquet et al. 2015 `confirmed` to `6.8e-13 m/s`). Once the vehicle dives and records multi-ping `(z_k, c_k)` CTD bins, `blend_live_cast_into_profile` (`cast_anchor_local`, `ours`) matches the measured upper water column exactly while decaying the boundary residual smoothly into the deep reference column via $\exp(-\Delta z / L_{\text{decay}})$ (`L_decay = 75 m`) with zero kink in $dc/dz$.

![Caustics, KMAH -90 deg Hilbert phase shifts, Airy wave diffraction, and three classic shadow zones](primer/07_caustics_and_shadow_zones.png)

### 4.2 Caustics: Ray-Tube Focusing ($J \to 0$), Airy Diffraction Ceiling & KMAH $-\pi/2$ Pulse Rotation

Whenever a vertical sound-speed gradient changes slope — at the base of a mixed layer, across a seasonal thermocline knee, or inside a deep `SOFAR` turning layer — neighboring rays in a launch fan $d\theta_0$ do not spread apart uniformly. Instead, steeper and shallower rays **cross each other** along a bright curved sheet or ring called a **caustic** (`Panel A` above; Jensen et al. 2011 §3.3.4 `via secondary`, Brekhovskikh & Lysanov 2003 `via secondary`):

1. **Ray-Tube Jacobian & Why Geometric Ray Theory Predicts Infinite Amplitude:**
   Follow two adjacent rays launched at $\theta_0$ and $\theta_0 + d\theta_0$. At horizontal range $r$, azimuthal cylindrical spreading ($r$) and vertical ray-tube cross-section $dA_\perp = |J(r)|\,d\theta_0$ define the **ray-tube Jacobian**:
   $$J(r) = \left(\frac{\partial z}{\partial\theta_0}\right)_{\!r}\cos\theta = -\left(\frac{\partial r}{\partial\theta_0}\right)_{\!z}\sin\theta$$
   Conservation of acoustic power inside a lossless ray tube ($|p|^2 r |J| = \text{const}$) forces geometric ray pressure to scale as $|p_{\text{ray}}| \propto (r\,|J|)^{-1/2}$. Along a **fold caustic** (or at a **cusp** where two fold sheets meet, orange diamond at `R = 2.82 km, z = 140 m` in `Panel A`), adjacent rays cross:
   $$\left(\frac{\partial r}{\partial\theta_0}\right)_{\!z} = 0 \quad\Longrightarrow\quad J(r) \to 0 \quad\Longrightarrow\quad |p_{\text{ray}}| \propto |J|^{-1/2} \to \infty!$$
   Naive geometrical-optics ray summation (`Bellhop` `RunType 'C'` with geometric hat beams, orange dashed spikes in `Panel C2`) produces unphysical infinite pressure spikes that move whenever you change the ray fan count.
2. **Physical Wave Diffraction — The Airy Function $\operatorname{Ai}(\xi)$ Ceiling (`Panel C1`):**
   Real sound waves have finite wavelength $\lambda = 2\pi / k$ and cannot pinch narrower than a diffraction waist. Expanding the full Helmholtz wave equation uniformly across a smooth fold caustic of curvature scale $L_c$ yields the **Airy function** solution (`airy_caustic_field_vs_geometric` in `tools/popoto_physics_diagrams.py`, `via secondary` after Brekhovskikh & Lysanov 2003 / Jensen et al. 2011 §3.3.4):
   $$p_{\text{wave}}(\xi) \propto 2\sqrt{\pi}\,(k L_c)^{1/6}\,\operatorname{Ai}(\xi), \qquad \xi = \frac{r - r_c}{L_{\text{Airy}}}, \quad L_{\text{Airy}} \propto \left(\frac{L_c}{k^2}\right)^{1/3}$$
   Three physical consequences follow immediately (`Panel C1`):
   - **Finite $O((k L_c)^{1/6})$ focusing gain:** Peak intensity is strictly finite (`+6 to +15 dB` above spherical spreading in typical shelf and CZ caustics) and grows gently with frequency as $f^{1/6}$ (`+1.7 dB` per decade of frequency).
   - **Offset peak & interference fringes on the lit side ($\xi < 0$):** Peak amplitude (`|2\sqrt{\pi}\operatorname{Ai}(-1.02)| \approx 1.90`) sits slightly inside the illuminated two-ray zone ($\xi \approx -1.02$), followed by oscillatory two-ray interference fringes.
   - **Smooth evanescent tail into the shadow side ($\xi > 0$):** Instead of dropping discontinuously to zero at $\xi = 0$, $\operatorname{Ai}(\xi)$ decays smoothly into the geometric shadow zone. In runtime ray models, **Gaussian beam tracing** (`beam: 'B'`, Porter & Bucker 1987 `via secondary`; `confirmed` in Acoustics Toolbox `Bellhop/influence.f90`) gives each ray a finite complex beam waist so $J \to 0$ never divides by zero.
3. **Every Caustic Passage Rotates Broadband Pulse Shape by $-\pi/2$ (`KMAH Index` / Hilbert Transform):**
   When a ray grazes a fold caustic (`red dot` in `Panel A`), $J$ changes sign ($|J|^{1/2} \mapsto e^{+i\pi/2}|J|^{1/2}$ in the stationary-phase denominator under `gpusonar`'s `exp(+i\omega t)` convention), incrementing the **Keller–Maslov–Arnold–Hörmander (`KMAH`) index** by $+1$ and multiplying every positive-frequency spectral component $\omega > 0$ by $e^{-i\pi/2} = -i$ (`confirmed` in `Bellhop/step.f90` and preserved via `exp(+1j * radians(phase))` in `python/gpusonar/sim/bellhop.py`, `D-272`). In the time domain (`Panel A inset`, `caustic_hilbert_wavelet`), multiplying $\omega > 0$ by $-i$ is the **exact Hilbert transform** $\mathcal{H}\{w_0\}(t)$:
   $$w_0(t) = \operatorname{sinc}(B t)\cos(2\pi f_c t) \;\xrightarrow{\;\text{1 caustic (KMAH = +1)}\;}\; w_1(t) = \operatorname{sinc}(B t)\sin(2\pi f_c t)$$
   Notice that $w_1(0) = 0$! A real-valued time-domain correlator splits the single compressed peak into an antisymmetric doublet (`~2–3 dB` peak loss and range bias), whereas **complex analytic matched filtering** (`libs/dsp/src/pulse_compression.cpp`, `python/gpusonar/processing.py`) preserves the exact analytic envelope $|\tilde{w}(t)| = |\operatorname{sinc}(B t)|$ while tracking the $-90^\circ$ carrier phase rotation needed whenever direct (`KMAH = 0`) and refracted (`KMAH = +1`) arrivals overlap!

### 4.3 Deep Dive Into Shadow Zones: Split-Beam Ducts, Airy Modal Cutoff ($f < f_{\text{cutoff}}$) & Scatter Fill-In

`Panel B` of `primer/07_caustics_and_shadow_zones.png` contrasts the three distinct shadow-zone mechanisms a sonar encounters from coastal shelves to the abyss:

1. **Split-Beam Mixed-Layer / Thermocline Shadow (`Panel B(i)`):** When a wind-mixed surface layer (`0–35 m`, $c_{\max} = c(z_{\text{SLD}})$) overlies a cold thermocline, Snell's law sets a sharp **critical / limiting grazing angle** at ownship depth $z_{\text{own}} < z_{\text{SLD}}$:
   $$\theta_c = \arccos\!\left(\frac{c(z_{\text{own}})}{c_{\max}}\right) \approx \sqrt{\frac{2\,\big(c_{\max} - c(z_{\text{own}})\big)}{c_{\max}}}$$
   Rays flatter than $|\theta_0| < \theta_c$ (`green`) stay trapped inside the mixed layer; rays steeper than $|\theta_0| > \theta_c$ (`blue`) punch through the `SLD` and refract sharply downward, opening a quiet **mid-depth split-beam shadow zone** right below the mixed layer where a submarine can sit just `20 m` deeper than the duct and drop `25–40 dB` in echo level!
2. **Surface-Duct Modal Cutoff Frequency (`Panel B(ii)`, `surface_duct_cutoff_hz`, `ours` exact Airy derivation; standard scaling `via secondary` in Urick 1983 / Jensen et al. 2011):**
   Geometric ray tracing is frequency-blind: it claims even a thin `10 m` mixed layer ($g = +0.017\text{ s}^{-1}$, $\theta_c = 0.86^\circ$) traps rays at `500 Hz` or `4 kHz` forever (`grey dashed curve`). Wave mechanics says **no**! To be trapped in a linear upward-refracting surface duct $c(z) = c_0 + g z$ (`0 <= z <= D`) with pressure-release sea surface $\psi(0) = 0$, the vertical Airy eigenfunction $\psi_m(z) = \operatorname{Ai}\!\big(-(2 k_0^2 g / c_0)^{1/3}(D - z)\big)$ must reach its $m$-th zero $a_m < 0$ (`|a_1| \approx 2.3381`) before $z = 0$, requiring acoustic frequency to exceed:
   $$f_{\text{cutoff}, m} = \frac{|a_m|^{3/2}}{2\sqrt{2}\,\pi}\,\sqrt{\frac{c_0^3}{g}}\,D^{-3/2} \approx \mathbf{179.3\text{ kHz}}\cdot\left(\frac{D}{1\text{ m}}\right)^{-3/2} \quad (m = 1,\; c_0 = 1500\text{ m/s},\; g = 0.017\text{ s}^{-1})$$
   Look at how strongly $D^{-3/2}$ separates Popoto's bands:
   - **`D = 80 m` winter mixed layer:** $f_{\text{cutoff},1} = \mathbf{251\text{ Hz}}$ — traps `4–6 kHz` (`popoto_long_range_3row`) and `23 kHz` (`popoto_8`) alike.
   - **`D = 15 m` autumn shelf layer:** $f_{\text{cutoff},1} = \mathbf{3.09\text{ kHz}}$ — barely holds `4–6 kHz` (only 1 leaky-margin mode).
   - **`D = 10 m` thin spring layer:** $f_{\text{cutoff},1} = \mathbf{5.67\text{ kHz}}$ — Popoto's `4–5 kHz` wavelengths (`30–37.5 cm`) **overflow the duct and tunnel/leak exponentially into the thermocline** (`red curve`), whereas `23 kHz` (`\lambda = 6.5 cm`, `teal curve`) stays tightly trapped (at the cost of higher $\text{MgSO}_4$ absorption)!
3. **Upward-Refracting Deep Isothermal Seabed Shadow (`Panel B(iii)`):** Near an absorbing abyssal plain where hydrostatic pressure ($+0.017\text{ s}^{-1}$) bends all rays upward, the deepest non-bouncing ray grazes the seafloor tangentially and lifts off, leaving an **upward-refracting near-bottom shadow** (`> 11–20 km`) for deep bottom-hugging AUVs or moorings.
4. **Why Real Ocean Shadow Zones Never Reach $-\infty\text{ dB}$ (`Panel C2`):** Even where zero geometric direct rays penetrate, real shadow zones plateau `~25–45 dB` below spherical spreading due to: (a) evanescent Airy / Gaussian-beam diffraction across the shadow edge, (b) rough-seabed and biological volume bistatic scatter (`sim/bottom.py`, `sim/reverb_bistatic.py`), and (c) **Garrett–Munk internal-wave sound-speed fluctuations** (`InternalWaveField` in `python/gpusonar/sim/ocean_fronts.py`, `D-308`, `~0.60 m/s` RMS in the thermocline) that scatter energy across the nominal duct/thermocline boundary!

---

## 5. Deep-Ocean SOFAR Channel, Convergence Zones (CZ) & Where Popoto Sits

Why do naval frigates and nuclear submarines sometimes detect contacts at **`55 km`** or **`110 km`** after hearing *nothing* between `15 km` and `50 km` — and why is Popoto designed specifically for **`1.5–12.7 km`** instead?

![Deep-ocean SOFAR channel, 1st and 2nd Convergence Zones, depth excess, and 5 kHz vs 1 kHz absorption](primer/05_convergence_zones_and_ocean_regimes.png)

### 5.1 How Convergence Zones Form — and Why They Require "Depth Excess"
In deep temperate oceans (`Panel A1 & A2` above, Munk profile + seasonal thermocline):
1. Sound speed drops through the main thermocline to a minimum (`~1485–1495 m/s`) at **$z_{\text{axis}} \approx 800\text{–}1200\text{ m}$** (the **SOFAR / Deep Sound Channel axis**), then climbs at `+17 m/s per km` below it.
2. Suppose surface/near-surface water has speed $c(0) \approx 1524\text{ m/s}$. By Snell's law ($\cos\theta(z)/c(z) = \cos\theta_0 / c(z_0)$), a horizontal ray leaving near the surface turns horizontal again ($\cos\theta = 1$) at the **Critical / Conjugate Depth** $z_{\text{crit}}$ where deep pressure finally pushes $c(z_{\text{crit}})$ back up to $c(0)$ (`z_crit = 3.56 km` in `Panel A1`).
3. **Case 1 — Positive Depth Excess ($D_{\text{water}} > z_{\text{crit}}$, e.g. `5.0 km` abyssal plain):** Between `3.56 km` and `5.00 km` sits a `1.44 km` cushion of **Depth Excess** where $c(z) > c(0)$. A whole bundle of rays (`blue curves`) dives into the abyss, refracts smoothly upward **without ever touching the lossy seafloor**, and refocuses into a tight **caustic annulus** near the surface **`~53–63 km` away (1st Convergence Zone, `+10 to +15 dB` focusing gain above spherical spreading)**, then dives again to form a **2nd Convergence Zone at `~107–121 km`**! Meanwhile, `15–50 km` near the surface sits in a **Deep Refracted Shadow Zone** (reachable only via steep, high-loss **Bottom-Bounce** rays in grey).
4. **Case 2 — Zero Depth Excess ($D_{\text{water}} < z_{\text{crit}}$, e.g. `2.5 km` basin or continental slope):** The seafloor intercepts the rays at `2.5 km` *before* hydrostatic pressure can turn them around (`red dotted line` in `Panel A1/A2`)! **No Convergence Zone exists**; propagation becomes purely bottom-bounce or continental-shelf ducted.

### 5.2 Why `4–6 kHz` Popoto Excels at `1.5–12.7 km` While `55 km` CZ Sonar Uses `< 1.5 kHz`
Look at **`Panel B`** (`Francois & Garrison 1982` chemical relaxation of boric acid $\text{B(OH)}_3$ near `~1 kHz` and magnesium, $\text{MgSO}_4$, near `~70 kHz` at `8 °C`, `35 PSU`, `200 m`; `acoustics.absorption_francois_garrison`, `confirmed`):
- At **`1 kHz`**, seawater absorption is tiny (`0.061 dB/km` one-way $\implies$ only **`7.1 dB` two-way absorption at `58 km`!**), making `0.5–1.5 kHz` ideal for `55 km` Convergence Zone sonar — *except* that $\lambda = 1.5\text{ m}$ at `1 kHz`, so achieving Popoto's `3.2°` azimuth beam would require a **`24-metre` hull array** and mammoth multi-ton projectors!
- At **`15 kHz`**, absorption jumps to `2.06 dB/km` one-way (**`49.3 dB` two-way absorption at `12 km`**), choking reach well short of `12 km`.
- **Popoto's `4–6 kHz` sweet spot (`0.33 dB/km` one-way at `5 kHz`, `8 °C` / `0.29 dB/km` at `10 °C`):** At `R = 12 km`, two-way chemical absorption is a modest **`7.0–7.9 dB`**, while $\lambda = 0.30\text{ m}$ fits a crisp **`3.2° x 10.2°` 3-D array (`4.80 m x 1.50 m`)** cleanly onto a `9 m x 2 m` autonomous underwater vehicle face! Conversely, at `58 km` (1st CZ), `5 kHz` suffers **`~38 dB` of two-way absorption** on top of `191 dB` spreading (`~217 dB` two-way loss even with CZ gain), placing `55 km` active CZ firmly outside a `197–203 dB` `5 kHz` AUV projector's energy budget (though passive listening to loud low-frequency ship tonals can still exploit CZs!).

### 5.3 Double-Caustic Annular Structure & Why `18–38 kHz` (`23 kHz` Modem Band) Is Blind to Deep CZs
Zooming into the `53–63 km` 1st Convergence Zone (`Panel C2` of `primer/07_caustics_and_shadow_zones.png`) reveals why every CZ is an **annular double-caustic ring** (`3–10 km` wide, repeating every `30–65 km` depending on latitude):
- Deep-refracted `SOFAR` rays returning toward the surface cross first along a sharp **inner fold caustic** (`~53.2 km`, highest `+10 to +15 dB` focusing gain and a `KMAH +1` $-\pi/2$ phase shift), bounce off the sea surface or turn in the upper layer, and turn downward again along an **outer fold caustic** (`~61.5 km`), bounding the illuminated CZ ring before plunging into the `63–105 km` second shadow zone.
- **Why `18–38 kHz` (`23 kHz` `popoto_8` / `PMM6081` acoustic modem band) lives in a completely different physical world:** At `23 kHz` (`8 °C`, `35 PSU`, `200 m`), $\text{MgSO}_4$ chemical relaxation drives François–Garrison absorption to **`4.43 dB/km`** (`4.19 dB/km` at `10 °C`; `2.86–10.18 dB/km` across `18–38 kHz`, `confirmed`)! Over a `55 km` 1st CZ leg, chemical absorption alone burns **`243.4 dB` one-way (`486.8 dB` two-way)** on top of `~95 dB` one-way spreading — exceeding **`330 dB` one-way (`> 660 dB` two-way)** total loss (`rose dash-dot curve` in `07_caustics_and_shadow_zones.png` `Panel C2`)! At `18–38 kHz`, deep-ocean `55 km` CZ rings are physically unreachable at any source level; **short-range continental-shelf caustics (`1–5 km`), mixed-layer surface ducts, thermocline split-beam shadows, and layered seabed bounces** are the operational phenomena that matter!

### 5.4 Rays vs Full-Wave Solvers: How `gpusonar` Combines Both
When can we trust rays, where does the full Helmholtz wave equation take over, and how does `gpusonar` verify its propagation physics?

![Rays vs full-wave solvers regime map, hybrid runtime architecture, verified wave-oracle residuals, and 1/B broadband gating](primer/08_rays_vs_waves_engineering.png)

- **Why runtime uses hybrid 3-D rays + local wave boundaries (`Panel A & B` above):** Synthesizing moving 96- to 1,024-element 3-D broadband arrays requires per-arrival 3-D wavevectors $(\hat{\mathbf{k}}_{\text{tx}}, \hat{\mathbf{k}}_{\text{rx}})$, retarded-time motion Doppler $\tau_k(t)$, and `MeshBVH` `PO + SBR` facet scattering on GPU — while a brute-force 3-D Helmholtz mesh over `12 km x 12 km x 200 m` at `6` points/wavelength requires **`2.30 x 10^14` nodes (`3.7 PB`/freq) at `5 kHz`** and **`2.24 x 10^16` nodes (`359 PB`/freq) at `23 kHz`** (`3.74 x 10^14` even in a narrow `200 m` beam corridor!).
- **How wave physics is built in & verified (`Panel B & C1`):** Every ray bounce in `gpusonar` evaluates **exact local wave-equation boundary solvers** — projective `(U, W)` N-layer sediment reflection (`2.1e-6` vs `BOUNCE`), elastic `W_pp / W_ps` shear conversion (`< 1e-13` flux conservation), `D-272` `exp(+i\omega t)` head-wave phase (`0.59 dB` vs 3-D Pekeris modes), and `1/B` broadband pulse gating (`0.008 dB` vs `SCOOTER` Hankel wavenumber integration, `0.010 dB` vs `PyRAM` Padé PE; `0.21 dB` vs `KRAKEN` at `8 kHz`; `1.17 dB` worst on 3-D seamount flanks vs `Bellhop3D`).
- **Full engineering deep dive:** See **[RAYS_VS_WAVES_ENGINEERING.md](RAYS_VS_WAVES_ENGINEERING.md)** for the complete module-by-module breakdown of ray vs wave solvers, all six failure modes and mitigations, and the full quantitative oracle test table.

---

## 6. Four Active-Sonar Gotchas Almost Everyone Misunderstands at First

![Noise vs reverberation ceiling, LFM vs HFM time-dilation Doppler, 100 m hull over-resolution, and Sea State 5 bubble extinction](primer/06_non_obvious_gotchas.png)

### Gotcha 1: Turning Up Projector Power Gives `0 dB` Gain in Reverberation (`Panel A`)
- In deep water at `12 km` (`deep_no_bottom_return`), background interference is **ambient ocean noise** (`NL0`), which does not care how loud you ping. Increasing source level `197 -> 203 dB` (`+6 dB`) raises `SNR` by a full **`+6.0 dB`**.
- Over a `100 m` sand shelf (`shelf_100m_sand`), sound illuminates a patch of rough seabed of area $A_{\text{cell}} \approx (R\,\Delta\theta_{\text{az}})\cdot(c/(2B\cos\theta_g))$ at the **exact same arrival time** as the target (`python/gpusonar/reverb_budget.py`, `libs/live/src/coverage.cpp`). Like high-beam headlights in dense fog, **transmitting `+6 dB` (`4x`) more power makes the seabed clutter `+6 dB` louder too** — Signal-to-Reverberation Ratio (`SRR`) changes by **`0.0 dB`**! Only **narrower beams** ($\Delta\theta_{\text{az}}$), **wider bandwidth** ($B$, shrinking $c/2B$), or choosing a better **operating depth** (`tools/popoto_depth_planner.py --plan-by reach`, expanding `xl_auv` shelf reach `4.90 -> 8.02 km` in `D-294`) improves reverberation-limited detection!

### Gotcha 2: Why Linear Chirps (`LFM`) Collapse on Moving Targets in Water (`Panel B`, `D-256`)
- In radar ($c = 3\times 10^8\text{ m/s}$), Doppler looks like a simple constant frequency shift. In water ($c = 1500\text{ m/s}$), a `6 m/s` (`~12 knot`) closing target compresses pulse duration by $\gamma \approx 1 + 2v/c = 1.008$ — shrinking a `2.000 s` pulse by **`16.0 milliseconds` (`32` full cycles of time-bandwidth mismatch $2(v/c) B T = 32 \gg 1$)**!
- On a `2 s`, `4–6 kHz` **Linear FM (`LFM`)** chirp ($f(t)$ linear in $t$), time compression changes the chirp slope (`Hz/s`), **smearing the matched-filter peak into a flat-topped pedestal `-16.3 dB` down (`> 8 dB` loss even at `3 m/s`)** unless you run an expensive multi-branch Doppler stretch bank (`sweep_bank`).
- On a **Hyperbolic FM (`HFM`)** chirp (`period` $1/f(t)$ linear in $t$, promoted to Popoto's default in `D-256`), time dilation $t \mapsto \gamma t$ merely shifts the waveform in time by a constant lag (`~0.12 dB` peak loss with zero Doppler bank!). It produces a clean, deterministic apparent range offset of magnitude:
  $$|\Delta R_{\text{HFM}}| = |v_r|\frac{f_{\text{stop}}\, T}{B} = |v_r|\frac{6000 \times 2.0}{2000} = \mathbf{6.0\text{ s}\cdot |v_r|}$$
  (`36 m` for a `6 m/s` mover), which the tracker's `range_doppler: full` filter removes automatically once range-rate $v_r$ is estimated across pings!

### Gotcha 3: `0.375 m` Range Resolution Splits a `100 m` Ship/Submarine (`Panel C`, `D-293`)
- Classic textbook sonar equations treat a `+25 dB` submarine or surface ship as a single point scatterer dumping `100 %` of its echo into one range bin.
- With $B = 2\text{ kHz}$ ($\Delta R = 0.375\text{ m}$), a `100 m` hull spans **`~267` range cells**! Its `+25 dB` total cross-section breaks up into ~`5` specular highlights (bow cap, sail/bridge, frames, stern/propulsor) of **`~+18 dB` each (`-7 dB` weaker per cell than a point target!)** and previously caused the detector to split one vessel into `9` separate tracks.
- Since `D-293`, long-range Popoto configs enable multi-scale `cfar: {hull_span_m: 100.0, hull_highlights: 5}` (`python/gpusonar/detect.py`, `libs/live/src/detect.cpp`), pooling multi-highlight energy over `100 m` to recover **`+2.1 to +3.4 dB`** on extended hulls (`+0.08 dB` point-target threshold cost).

### Gotcha 4: Sea State Wind Noise + Sub-Surface Microbubble Curtains (`Panel D`, `D-293`)
- Rising wind hurts `4–6 kHz` active sonar **twice** (`acoustics.SEA_STATE_WIND_SPEED` `via secondary`, `sim/noise.py`, `sim/surface.py`):
  1. Breaking-wave spray raises Wenz ambient spectrum noise $NL_0$ at `5 kHz` (`sim_noise.wenz_spectrum_db`) from **`50.4 dB`** at sea state 2 (`4.4 m/s` wind) and **`54.4 dB`** at sea state 3 (`6.9 m/s` wind) to **`61.3 dB`** at sea state 5 (`12.6 m/s` wind) — a **`+6.9 dB`** noise floor penalty from sea state 3 to sea state 5!
   2. Breaking waves inject plumes of microbubbles into the upper `1–4 m` whose population scales cubically with wind speed $(U_{10}/13)^3$ (`Hall-Novarini`, `confirmed` open source in `sim/surface.py`). At `5 kHz`, bubbles of Minnaert resonant radius $a_R \approx 0.65\text{ mm}$ ring like damped bells, stripping **several to `>15 dB` per shallow surface bounce** at sea state 5 (`12.6 m/s` wind)! That is why baseline `popoto_face_3x32` (`2 s`, `197 dB`) meets `12 km` up to sea state 3 (`6.9 m/s` wind), while holding `12 km` in sea state 5 (`12.6 m/s` wind) requires the **`4 s`, `203 dB` rms (`+9 dB` total pulse energy)** alternate `popoto_face_3x32_ss5` (`unconfirmed` `2 x Massa TR-1075D` projector pair).

### Bonus Gotchas in Real Shelf Geology & Analog Receiver Boards ([PHYSICS_NOTES.md](PHYSICS_NOTES.md) §§37 & 40)
- **Surficial Mud/Silt Drapes & Elastic Basement Conversion (`layered_reflection`, `sonar-3k1`, `sonar-hpzg`):** At `4–6 kHz` ($\lambda = 0.25\text{–}0.375\text{ m}$), a `0.1–2.0 m` soft mud or silt drape overlying stiffer shelf sand or `CRUST1.0` basalt/granitic basement (`Laske et al. 2013` `confirmed`) acts like an acoustic quarter-wave coating: interference between top-of-mud and sub-bottom reflections shifts reflection loss by **`±6 to 15 dB`** across grazing angle and frequency (`libs/core/include/sonar/core/reflection.hpp` homogeneous `(U, W)` recursion `ours` after `Olson & Jackson 2020` `confirmed`, verified to `2.1e-6` against `Kraken/bounce.exe`), while exposed rock converts compressional water waves into seabed shear (`SV`) waves (`5–19 dB/bounce` loss near the shear critical angle, J&R eqs. `9.34–9.42` `confirmed`).
- **Operating an Octave Below `10–100 kHz`: Analog High-Pass Group-Delay & RC Tolerance (`receive.analog_filter`, `sonar-vfxf`):** Popoto's `PMM6081` capture board is rated `10–100 kHz` with a nominal `100 Hz` AC-coupling corner (`via secondary`), while true analog anti-alias / high-pass corner tolerances at `4–6 kHz` remain `unconfirmed`. If an analog front-end high-pass corner sits near the `4 kHz` sweep start (`Butterworth` / `Chebyshev-I` vs maximally flat-delay `Bessel`, Thomson 1949 `via secondary`), non-constant group delay $\tau_g(f) = -d\arg H / d(2\pi f)$ droops the `4 kHz` sweep start and shifts compressed HFM range (`popoto_hfm_filter_sensitivity` in `python/gpusonar/sim/receiver.py`, `ours`). Worse, a `±5 %` board-to-board RC component tolerance across the 3 stacked rows (`[-0.75, -0.20, +0.75] m`) imprints differential phase $\Delta\phi \approx 2\pi f_c \tau_g(f_c)\,(\Delta RC / RC)$ between rows, biasing `3x32` Vernier elevation unless board phase response is bench-calibrated across `4–6 kHz`!

---

## 7. Quick-Reference Engineering Tables & Worked Examples

### 7.1 Shipped Popoto Build Progression (`configs/builds/*.yaml`)

![Popoto physical hydrophone layouts and 3x32 vehicle face](layouts/popoto_and_flank_arrays.png)

| Build (`configs/builds/`) | Array (`d = 0.15 m` on stages 2–6; `0.09 m` on stage 1) | Azimuth x Elevation `-3 dB` (`5 kHz` uniform / Hann az) | Waveform & `SL` (rms, `unconfirmed`) | Blind Zone `cT/2` & Window | Elevation / Depth Capability (`ours`) |
| --- | --- | --- | --- | --- | --- |
| `popoto_testauv_1x32` | `1 x 32` @ `0.09 m` (`2.79 m`) | `5.3°` (`9.0°` Hann) x `180°` | `0.1 s` LFM, `197 dB` | `75 m` (`75–2000 m`) | Bearing & range only (`±90°` alias-free @ `6 kHz`!) |
| `popoto_face_1x32` | `1 x 32` @ `0.15 m` (`4.65 m`) | `3.2°` (`5.4°` Hann) x `180°` | `2.0 s` HFM, `197 dB` | `1.5 km` (`1.5–12.7 km`) | Bearing & range (+ opt-in `multipath_depth` when surface echo resolves) |
| `popoto_face_2x32` | `2 x 32` @ `[-0.75, +0.75] m` | `3.2°` (`5.4°` Hann) x `10.2°` | `2.0 s` HFM, `197 dB` | `1.5 km` (`1.5–12.7 km`) | Ambiguous `0 dB` repeats every `11.5°`; unique depth only in shallow ray-bounded ducts |
| **`popoto_face_3x32` (Recommended)** | **`3 x 32` @ `[-0.75, -0.20, +0.75] m`** | **`3.2°` (`5.4°` Hann) x `10.2°`** | **`2.0 s` HFM, `197 dB`** | **`1.5 km` (`1.5–12.7 km`)** | **Unambiguous Vernier elevation (`-4.2 dB` max repeat); `16.4 m` median `12 km` `|dz|` on anchored `pre_mission` SSP** |
| `popoto_face_3x32_ss5` (SS5 alt.) | `3 x 32` @ `[-0.75, -0.20, +0.75] m` | `3.2°` (`5.4°` Hann) x `10.2°` | `4.0 s` HFM, `203 dB` | `3.0 km` (`3.0–12.7 km`) | Holds `+25 dB` movers at `12 km` in sea state 5 (`12.6 m/s` wind) (`+9 dB` energy, `3 km` blind zone) |

### 7.2 Four Worked Numerical Examples (`ours`, Active Sonar Equation)

Using `gpusonar.sonar_equation.SonarEquation` (`SL = 197 dB`, `f_c = 5 kHz`, `B = 2 kHz`, `T = 2.0 s` $\implies 10\log_{10} T = +3.0\text{ dB}$, row `AG = +15.1 dB`, sea state 3 `6.9 m/s` wind $NL_0 = 54.4\text{ dB re }1\ \mu\text{Pa}^2/\text{Hz}$, `10 °C` `Francois-Garrison` $\alpha = 0.29\text{ dB/km}$):

$$\text{SNR}_{\text{1-row, noise}} = SL - 2\,\text{TL}(R) + TS - NL_0 + AG + 10\log_{10}(T)$$

1. **`R = 1.7 km` (`popoto_face_3x32` trial range, just outside `1.5 km` blind zone), `+15 dB` AUV in `100 m` shelf:**
   - Round-trip time: $2R/c = 2.27\text{ s}$ (`0.27 s` after TX ends). One-way $\text{TL} \approx 20\log_{10}(1700) + 0.5 = 65.1\text{ dB}$.
   - Noise-only 1-row `SNR`: $197 - 130.2 + 15 - 54.4 + 15.1 + 3.0 = \mathbf{+45.5\text{ dB}}$ (overwhelmingly loud, **reverberation-limited** by seabed clutter; multipath spreads echo behind first arrival by `~10–30 m`, handled honestly by `elevation.multipath_sigma` since `D-268`/`D-280`).
2. **`R = 6.0 km`, `+10 dB` submerged target (`z_t = 80 m`, `z_own = 30 m`), deep water:**
   - Round-trip time: $8.00\text{ s}$. One-way $\text{TL} = 20\log_{10}(6000) + 0.29 \times 6 = 75.6 + 1.7 = 77.3\text{ dB}$.
   - Noise-only 1-row `SNR`: $197 - 154.6 + 10 - 54.4 + 15.1 + 3.0 = \mathbf{+16.1\text{ dB}}$ (+ `~2.4 dB` 3-row incoherent gain $\implies$ solid single-ping track).
   - Surface-bounce timing: $\Delta\tau_{\text{1-way}} \approx 2(30)(80)/(1500 \times 6000) = \mathbf{0.53\text{ ms}} > 0.50\text{ ms}$ (`1/B`) — both `3x32` Vernier elevation (`±35 m` sigma) and `multipath_depth` resolve target depth!
3. **`R = 12.0 km` (Design Point), `+25 dB` resolved `100 m` submarine/ship, deep water:**
   - Round-trip time: $16.00\text{ s}$. One-way $\text{TL} = 20\log_{10}(12000) + 0.29 \times 12 = 81.6 + 3.5 = 85.1\text{ dB}$ (`2 TL = 170.2 dB`).
   - Point-target 1-row `SNR`: $197 - 170.2 + 25 - 54.4 + 15.1 + 3.0 = \mathbf{+15.5\text{ dB}}$ (`+8.6 dB` noise-only at sea state 5 `12.6 m/s` wind before bubble losses). Because the `100 m` hull splits into ~5 highlights (`-7 dB` each), `cfar.hull_span_m: 100.0` (`D-293`) is essential to pool highlights and hold `6/6` pings at `12 km`!
   - Depth accuracy: `10.2°` vertical beam spans `2,140 m` FWHM at `12 km`, but high-SNR centroiding + anchored `temperate_climatology.yaml` ray-tracing achieves **`16.4 m` median error (`±70 m` sigma)** vs `148.8 m` local-only bias.
4. **`R = 58.0 km` (1st Deep-Ocean Convergence Zone, `5000 m` abyssal depth excess), `+25 dB` submarine:**
   - Round-trip time: **`77.3 seconds`**! Spherical spreading $2 \times 20\log_{10}(58000) = 190.5\text{ dB}$, minus `~12 dB` two-way CZ caustic refocusing (`178.5 dB`), **plus `2 x 0.33 x 58 = +38.2 dB` (`8 °C` deep column) two-way seawater absorption at `5 kHz`** $\implies 2\,\text{TL} \approx \mathbf{216.7\text{ dB}}$.
   - 1-row `SNR` at `5 kHz`: $197 - 216.7 + 25 - 54.4 + 15.1 + 3.0 = \mathbf{-31.0\text{ dB}}$ (`> 42 dB` below detection!). Switching to a `1 kHz` CZ sonar cuts absorption by `31.1 dB` (`38.2 -> 7.1 dB`) and ships a `225+ dB` multi-ton projector array (`+28 dB` SL), recovering the `+59 dB` needed to work the 1st CZ!

---

## 8. Ten Common Misconceptions vs Actual Underwater Physics

| # | Common Intuition / Misconception | What Actually Happens Underwater | Where It Lives in `gpusonar` |
| --- | --- | --- | --- |
| 1 | *"The array sweeps a beam across the water from `-60°` to `+60°`."* | Nothing sweeps! One wide TX ping illuminates the whole sector; the GPU forms **all `241` receive beams simultaneously** from the same digitized hydrophones. | `libs/live/src/beamform.cpp`, `python/gpusonar/live.py` |
| 2 | *"A `2 s` (`3000 m`) pulse has terrible range resolution compared to a short `1 ms` ping."* | Range resolution depends **only on bandwidth $B$**, not pulse length $T$! Matched filtering compresses `3000 m` into $\Delta R = c/(2B) = \mathbf{0.375\text{ m}}$ while keeping $+36\text{ dB}$ energy gain; $T$ only sets the **`1.5 km` blind zone** $cT/2$. | `libs/core/src/conditioning.cpp`, `python/gpusonar/processing.py` |
| 3 | *"Spacing `32` elements wider (`0.19 m` instead of `0.15 m`) just gives a sharper beam for free."* | Wider pitch shrinks the mainlobe slightly (`3.2° -> 2.5°`), **but spawns `0 dB` grating-lobe clones** (`-26.7°` when steered to `+60°` at `6 kHz` for `0.19 m`, shrinking the alias-free sector from `±41.8°` to `±18.4°`!). | `tools/hydrophone_layout_diagrams.py`, `python/gpusonar/buildspec.py` |
| 4 | *"Hann windowing makes the array better in every way."* | Hann shading crushes sidelobes (`-13.3 -> -31.5 dB`, essential near loud clutter/ships) at the cost of **widening the mainlobe `1.7x` (`3.2° -> 5.4°`)** and costing `1.76 dB` white-noise gain. | `libs/live/src/beamform.cpp` |
| 5 | *"Three equally spaced rows (`0, 0.75, 1.50 m`) can read elevation across `±30°`."* | At `5 kHz` (`lambda = 0.30 m`), `0.75 m = 2.5 lambda` spawns a **`0 dB` vertical grating twin at `±23.6°`**! Offsetting the middle row (`[-0.75, -0.20, +0.75] m`) creates unequal Vernier baselines (`0.55, 0.95, 1.50 m`) that cancel the twin (`-4.2 dB` wideband). | `configs/builds/popoto_face_3x32.yaml`, `libs/live/src/elevation.cpp` |
| 6 | *"If shallow-shelf reverberation hides a target, transmit `+6 dB` more power."* | Seabed/surface reverberation scales `1:1` with source level (`SRR` changes by **`0.0 dB`**!). Only narrower beams, wider bandwidth, or diving to a better layer depth beats reverberation. | `python/gpusonar/reverb_budget.py`, `libs/live/src/coverage.cpp` |
| 7 | *"Sound always bends downward because deeper water is colder."* | Deeper water is colder only in the thermocline (`< 600–1000 m`). Below `~1000 m` (and in winter isothermal surface ducts!), **pressure wins (`+17 m/s per km`)**, bending sound **upward** to create surface ducts and `55 km` Convergence Zones! | `python/gpusonar/acoustics.py`, `python/gpusonar/raytrace.py` |
| 8 | *"Every deep ocean has a `55 km` Convergence Zone."* | A CZ exists **only if seafloor depth exceeds Critical Depth** ($c(D_{\text{bed}}) > c(z_{\text{source}})$, typically `> 3200–4000 m` in warm seas). In `2500 m` water, those rays hit the bottom instead! | `python/gpusonar/raytrace.py`, `tools/popoto_physics_diagrams.py` |
| 9 | *"Target depth is just $z_{\text{own}} - R\sin\hat{\phi}$ from measured vertical angle $\hat{\phi}$."* | Ray curvature bias grows as $\propto R^2$: at `12 km`, a `0.4°` thermocline bend causes **`~149 m` of straight-line depth error** unless rays are traced through an anchored $c(z)$ profile (`16.4 m` median error in `D-293`). | `libs/live/src/raytrace.cpp`, `tools/refraction_depth_study.py` |
| 10 | *"Linear FM (`LFM`) and Hyperbolic FM (`HFM`) chirps perform identically."* | On a `0 m/s` target they match; on a `6 m/s` mover in water, `0.8 %` time compression ruins a `2 s` `4–6 kHz` `LFM` peak by **`> 8 dB`**, whereas `HFM` (`D-256`) suffers **`< 0.2 dB` loss** with predictable lag $\Delta R = 6\text{ s}\cdot v_r$. | `libs/core/src/waveform.cpp`, `python/gpusonar/doppler.py` |
| 11 | *"The sea surface reflects sound `+3 dB` louder at long range."* | Because air-water reflection flips phase by `180°` ($\mu = -1$), shallow targets at long range ($\Delta\tau \ll 1/f_c$) suffer **destructive Lloyd's-mirror cancellation** ($R^{-4}$ one-way roll-off, `-10 to -20 dB` fade!). | `python/gpusonar/lloyd.py`, `tools/popoto_depth_planner.py` |
| 12 | *"A `30 cm` mud veneer over sand doesn't matter at `5 kHz` (`lambda = 30 cm`)."* | Quarter-wave interference between the water-mud and mud-sand/basalt interfaces shifts `4–6 kHz` reflection loss by **`±6 to 15 dB`**, while exposed elastic rock converts `P` waves into seabed shear (`5–19 dB/bounce`). | `libs/core/include/sonar/core/reflection.hpp`, `python/gpusonar/sim/bottom.py` |
| 13 | *"Analog AC-coupling high-pass filters only affect amplitude, not bearing or elevation."* | Near a high-pass corner, `±5 %` RC component tolerance between capture boards creates differential phase across the `3` stacked rows, biasing `3x32` Vernier elevation unless board phase is calibrated across `4–6 kHz`. | `python/gpusonar/sim/receiver.py` (`popoto_hfm_filter_sensitivity`) |
| 14 | *"Where refracted rays cross at a caustic, sound intensity spikes to infinity without changing pulse shape."* | Wave diffraction (`Airy` $\operatorname{Ai}(\xi)$ / Gaussian beams) caps caustic gain at finite $O((k L)^{1/6})$, and every fold-caustic tangency (`KMAH +1`) **Hilbert-rotates broadband carrier phase by `-90°`**! | `python/gpusonar/sim/bellhop.py`, `tools/popoto_physics_diagrams.py` |
| 15 | *"Any upward-refracting mixed layer traps sound at every frequency, and shadow zones are `-infinity dB`."* | Below $f_{\text{cutoff},1} \approx 179.3\text{ kHz}\cdot (D/\text{1 m})^{-3/2}$ (`5.67 kHz` in a `10 m` duct!), wavelengths overflow the duct and leak out; meanwhile internal waves (`D-308`) and diffraction fill shadow zones. | `python/gpusonar/sim/ocean_fronts.py`, `tools/popoto_physics_diagrams.py` |

---

## 9. Where Every Physical Model Lives in This Repository

- **Hybrid ray vs full-wave engineering guide & quantitative wave-oracle verification:** [RAYS_VS_WAVES_ENGINEERING.md](RAYS_VS_WAVES_ENGINEERING.md) (`primer/08_rays_vs_waves_engineering.png`, `tests/python/test_wave_oracles.py`, `tests/python/test_kraken_crosscheck.py`, `tests/python/test_ram_crosscheck.py`, `tests/python/test_bellhop3d_provider.py`).
- **Array geometry, 3-D element directivity & WebGL beam explorer:** `configs/builds/popoto_face_3x32.yaml`, `configs/builds/modules/long_4p8m.yaml`, `libs/core/include/sonar/core/directivity.hpp`, [HYDROPHONE_LAYOUTS.md](HYDROPHONE_LAYOUTS.md), [layouts/beams_3d_viewer.html](layouts/beams_3d_viewer.html).
- **Waveforms (`LFM` vs `HFM`), pulse compression, analog front-end dispersion & Doppler:** `libs/core/src/waveform.cpp`, `libs/core/src/conditioning.cpp`, `python/gpusonar/sim/receiver.py`, `python/gpusonar/doppler.py`, `docs/tasks/DOPPLER.md`.
- **Live digital beamforming, Vernier elevation, `100 m` hull CFAR, zero-copy `DLPack` & `CUDA Graph` (C++ & Python held equal):** `libs/live/src/beamform.cpp`, `libs/live/src/elevation.cpp`, `libs/live/src/detect.cpp`, `libs/core/include/sonar/core/dlpack_abi.hpp`, `libs/core/include/sonar/core/cuda_graph.hpp`, `python/gpusonar/live.py`, `python/gpusonar/elevation.py`, `python/gpusonar/detect.py`, `python/gpusonar/multipath_depth.py`.
- **Seawater sound speed (`Mackenzie` & `TEOS-10`), ocean feeds (`WOA23`/`Argo`/`GEBCO`/`CRUST1.0`), `cast_anchor_local` live CTD blending, absorption, ray tracing & coverage maps:** `python/gpusonar/acoustics.py`, `python/gpusonar/environment_feeds.py`, `tools/fetch_environment.py`, `python/gpusonar/raytrace.py`, `libs/live/src/raytrace.cpp`, `python/gpusonar/coverage.py`, `libs/live/src/coverage.cpp`, `tools/popoto_depth_planner.py`.
- **N-layer `(U, W)` & elastic seafloor reflection, 3-D mesh Kirchhoff/SBR targets, fronts/internal waves, ship wakes, Wenz ambient noise, surface microbubbles & wave oracles (`Bellhop`, `bounce.exe`, `scooter.exe`, `krakenc.exe`, `PyRAM`):** `libs/core/include/sonar/core/reflection.hpp`, `python/gpusonar/sim/bottom.py`, `python/gpusonar/sim/mesh_targets.py`, `python/gpusonar/sim/ocean_fronts.py`, `python/gpusonar/sim/wakes.py`, `python/gpusonar/sim/noise.py`, `python/gpusonar/sim/surface.py`, `python/gpusonar/reverb_budget.py`, [PHYSICS_NOTES.md](PHYSICS_NOTES.md), [ASSUMPTIONS_AND_REFERENCES.md](ASSUMPTIONS_AND_REFERENCES.md), [REFERENCE_DESIGN.md](REFERENCE_DESIGN.md).
- **Regenerating the eight primer figures:** `python3 tools/popoto_physics_diagrams.py --out-dir docs/primer` (or `--only 7 8` for individual figures).
