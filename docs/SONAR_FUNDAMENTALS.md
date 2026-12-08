# Sonar Physics From the Ground Up — Zero Jargon to 3-D Imaging & Bit-by-Bit `LiveChain`

**Interactive Animated Companions (`docs/explainers/`):**
- **[`docs/explainers/sonar_physics_from_ground_up.html`](explainers/sonar_physics_from_ground_up.html)** — Full-page 9-chapter animated interactive course (water-molecule waves, sliding chirp correlation, 2-hydrophone interference, 32-element grating lobes & curved focus, rotatable 3-D cone of ambiguity, Snell ray refraction & rough wind waves, sliding CFAR windows, Doppler time-stretch, and an interactive **14-stage Simulator $\to$ Wire $\to$ `LiveChain` bit-by-bit ping stepper**).
- **[`docs/explainers/sonar_fundamentals_inline.html`](explainers/sonar_fundamentals_inline.html)** — Compact 7-mode interactive intuition sandbox.
- Deep-dive derivations & modality references: [`docs/SONAR_PHYSICS_EXPLAINERS.md`](SONAR_PHYSICS_EXPLAINERS.md) and [`docs/PHYSICS_NOTES.md`](PHYSICS_NOTES.md) (Secs. 1–57).

**Epistemic & Source Status (`docs/STATUS.md`, `docs/REFERENCES.md`):**
- Nothing in this repository has run on a vehicle, wet-end boards, native Apple Silicon hardware, or the owner's own sea trials (`D-313` calibrated public open datasets only). Every physical formula and design number below carries its repository status word: **`confirmed`** (read directly in primary sources such as `APL-UW TR 0702`, François & Garrison 1982, Dahl 2004, Jackson & Richardson 2007, or stated by the owner), **`via secondary`** (standard textbook acoustics read via an opened secondary reference), **`ours`** (closed-form derivations, array/algorithm designs such as `flank_face_3x32`, `flank_face_3x40`, `own_rays.cpp`, and `gpusonar` simulation/GPU measurements), and **`unconfirmed`** (hardware/site parameters awaiting bench or sea measurement).

---

## Chapter 1 · Sound Is Pushing Water (Molecules, Wavelengths, dB & Ocean Salt Chemistry)

### Start Here: The Physical Picture
Why do submarines, whales, and underwater robots use **sound** instead of radar or lasers? Salty seawater conducts electricity, absorbing radio waves within centimetres, and suspended particles scatter light within metres (`via secondary`). Sound travels effortlessly through water because water is both continuous and stiff:

1. **Longitudinal Squeeze, Not Traveling Water:** When a sonar projector pushes forward by a few micrometres, it squeezes the thin layer of water molecules directly against its face (**compression**, higher pressure). When it pulls back, that layer stretches slightly (**rarefaction**, lower pressure). Individual water molecules only jiggle back and forth around their rest positions by nanometres to micrometres—*only the squeeze* races outward (`via secondary`).
2. **Why $c \approx 1500\text{ m/s}$:** Sound speed is set by stiffness divided by density, $c = \sqrt{K / \rho}$ (`via secondary`). Seawater is $\sim 800\times$ denser than air, which would slow waves down, *except* liquid water is $\sim 15{,}000\times$ harder to compress than air—making underwater sound **$4.4\times$ faster than in air** ($1500\text{ m/s}$ vs $343\text{ m/s}$), yet **$200{,}000\times$ slower than radio waves** ($3 \times 10^8\text{ m/s}$). That slowness shapes every algorithm in our codebase: a $12\text{ km}$ flank echo takes a full **$2R/c = 16.0\text{ s}$** round-trip (`ours`)!
3. **Wavelength ($\lambda = c / f$):** Distance from one compression crest to the next:
   - At **$5\text{ kHz}$** (long-range Flank): $\lambda = 1500 / 5000 = \mathbf{0.30\text{ m}}$ ($30\text{ cm}$, about a ruler).
   - At **$330\text{ kHz}$** (high-resolution FLS / SAS): $\lambda = 1500 / 330{,}000 = \mathbf{4.55\text{ mm}}$ (a grain of rice).
4. **Underwater Decibels ($\text{dB re } 1\,\mu\text{Pa}$):** Air acoustics references $20\,\mu\text{Pa}$, whereas underwater acoustics references $1\,\mu\text{Pa}$ (`+26 dB` reference offset) in a medium with $3600\times$ higher acoustic impedance $\rho c$ (`+35.5 dB`), so an underwater sound of equal intensity reads $+61.5\text{ dB}$ larger in numerical value (`via secondary`).
5. **Spreading & Why Ocean Salt Chemistry Splits Our Suite in Two:**
   - **Geometric Spreading:** In unbounded water, acoustic power spreads over a growing sphere of area $4\pi R^2$ (**spherical spreading**, $1/R^2$ intensity $= 20\log_{10} R\text{ dB}$ one-way, $40\log_{10} R\text{ dB}$ two-way). Once trapped between sea surface and seabed, it spreads over a cylinder $2\pi R H$ (**cylindrical spreading**, $10\log_{10} R\text{ dB}$ beyond transition range) (`via secondary`).
   - **Chemical Relaxation (`confirmed`, François & Garrison 1982):** Squeezing seawater forces water molecules in and out of the hydration shells of dissolved **boric acid $\text{B(OH)}_3$** ($\sim 1\text{ kHz}$ relaxation) and **magnesium sulfate $\text{MgSO}_4$** ($\sim 70\text{–}100\text{ kHz}$ relaxation), plus pure-water viscosity above $200\text{ kHz}$.
   - At **$5\text{ kHz}$**, absorption is $\sim \mathbf{0.3\text{ dB/km}}$ ($\sim 7\text{ dB}$ two-way at $12\text{ km}$ — echoes survive!).
   - At **$330\text{ kHz}$**, absorption is $\sim \mathbf{85\text{ dB/km}}$ ($> 2000\text{ dB}$ two-way at $12\text{ km}$ — physically impossible!). This single chemical law divides our suite into **low-kHz Flank (`4–12 kHz`, kilometre reach)** and **hundreds-of-kHz FLS/SAS (`100–750 kHz`, centimetre detail at short range)**.

```text
  Projector     Compression       Rarefaction       Compression
    [||]    --->  | | | | |   .   .   .   .   .   | | | | |  --->  c ≈ 1500 m/s
                  |<-------------- λ = c / f ------------->|
```

- **Inside Our Code (Bit-by-Bit):** `python/gpusonar/acoustics.py` evaluates 75-term TEOS-10 sound speed $c(T,S,z)$ (`6.8e-13 m/s` residual, `confirmed`) and François–Garrison $\alpha(f)$ (`dB/km`), feeding path-loss amplitudes into `libs/sim/src/synth.cpp` (`float32 [C, N]` passband volts) and analog TVG scaling in `python/gpusonar/sim/receiver.py`.

---

## Chapter 2 · Pings, Echoes & The Energy-Resolution Dilemma (Clicks, Tones & Chirps)

### Start Here: The Physical Picture
Time an echo with a stopwatch: because sound must travel **out and back**, target range is $R = \frac{1}{2} c t$ (`via secondary`). Now try to separate two objects sitting $1.5\text{ m}$ apart:

- **Trap 1 — Long Pure Tone (`2.0 s`):** Lots of total energy, *but* a $2\text{ s}$ wave packet stretches $cT = 3000\text{ m}$ through the water (`1500 m` of two-way range!). Both echoes overlap almost completely into one $1500\text{ m}$ blob.
- **Trap 2 — Tiny Click (`0.5 ms`):** Cleanly separates targets $c\tau/2 = 37.5\text{ cm}$ apart, *but* piezo projectors hit voltage breakdown and water cavitation limits, so a $0.5\text{ ms}$ click carries **$4000\times$ less energy (`-36 dB`)** than a $2\text{ s}$ pulse and drowns in ambient noise!
- **The Solution — Frequency-Swept Chirp + Matched Filter:** Sweep pitch continuously from $f_0 = 4\text{ kHz}$ to $f_1 = 6\text{ kHz}$ ($B = 2\text{ kHz}$) over $T = 2\text{ s}$. Every millisecond now carries a distinct frequency tag. In the receiver, slide a stored copy (**replica**) across the noisy signal, multiplying and summing (**cross-correlation**). At the wrong lag, mismatched frequencies oscillate positive and negative and cancel; at the **exact** arrival time of each target, all $4000$ cycles line up peak-to-peak simultaneously (`via secondary`):
  $$\Delta R = \frac{c}{2 B}, \qquad \text{SNR Gain} = 10 \log_{10}(B \cdot T)$$
  For our Flank chirp ($B = 2\text{ kHz}, T = 2\text{ s}$), a $1500\text{ m}$ pulse compresses to **$\Delta R = 37.5\text{ cm}$** with **$+36.0\text{ dB}$** SNR gain (`ours`)! For a $40\text{ kHz}$ SAS chirp, $\Delta R = \mathbf{1.88\text{ cm}}$.

- **Inside Our Code (Bit-by-Bit):**
  1. **Waveform Spec:** `python/gpusonar/sim/waveform.py` & `libs/core/include/sonar/core/record.hpp` (`WaveformType::Hfm = 4`, `Lfm = 1`).
  2. **Simulator Synthesis:** `libs/sim/include/sonar/sim/synth_kernel.hpp` writes overlapping passband echoes into `float32 [96, 1720320]` at $102.4\text{ kHz}$.
  3. **`LiveChain` Compression:** `libs/live/src/decimate.cpp` downshifts to analytic baseband `complex64 [96, 101196]` ($\sim 6\text{ kHz}$, $17\times$ smaller!), then `pulse_compression` multiplies `FFT(x) * conj(FFT(replica))` and `IFFT`s back into sharp $0.375\text{ m}$ range bins.

---

## Chapter 3 · Two Ears Underwater — Path Triangles, Phase & Electronic Steering

### Start Here: The Physical Picture
Place **two hydrophones** (`H1` and `H2`) a distance $d$ apart. When a wavefront arrives at angle $\theta$ off broadside:

```text
         Incoming Wavefront Crest (angle θ)
                \
                 \   Extra leg Δd = d · sin(θ)
                  \  Extra delay Δτ = (d · sin θ) / c
        H1 ●-------● H2
           |<-- d -->|
```

- If $\theta = 0^\circ$ (dead ahead), crests hit `H1` and `H2` together: $v_1(t) + v_2(t) = 2 v_1(t)$ (**constructive interference**, $+6\text{ dB}$ power).
- If $\Delta d = \lambda / 2$ ($180^\circ$ out of step), `H1` sees a $+1$ peak while `H2` sees a $-1$ trough: $v_1(t) + v_2(t) = 0$ (**destructive cancellation**).
- **Electronic Beam Steering:** Insert a digital delay $\tau_{\text{steer}} = (d \sin \theta_{\text{steer}}) / c$ on the early hydrophone before summing! Now waves arriving from $\theta_{\text{steer}}$ are brought artificially into peak-to-peak alignment—aiming our "ears" in software with zero moving parts (`via secondary`).

- **Inside Our Code (Bit-by-Bit):** `configs/builds/flank_face_3x32.yaml` stores 3-D element lever arms `float64 [C, 3]`; `synth.cpp` delays each hydrophone by exact physical travel time; `libs/recon/src/sinc_table.cpp` + `backproject_cuda.cu` apply sub-sample 8-tap Kaiser-windowed sinc interpolation plus carrier phase rotation $e^{+i 2\pi f_c \tau}$ to align channels coherently.

---

## Chapter 4 · From 2 Phones to a 32-Element Array (Beams, Sidelobes, Grating Ghosts & Curved Focus)

### Start Here: The Physical Picture
1. **Growing $N = 2 \to 4 \to 8 \to 32$:** With $32$ hydrophones spanning $L = 4.65\text{ m}$ (`flank_face_3x32`), all $32$ waves add in phase *only* inside a narrow spotlight of angular width $\Delta\theta \approx 0.89\,\lambda / L \approx \mathbf{3.3^\circ}$ at $5\text{ kHz}$ (`ours`). Just a few degrees off-axis, the $32$ phases fan uniformly around $360^\circ$ and cancel!
2. **Sidelobes & Window Shading:** Sharp edges at the ends of a uniform array leak `-13.3 dB` **sidelobes**. Tapering element weights smoothly toward the ends with a **Hann window** suppresses sidelobes down to **`-31.5 dB`**, trading a modest $\sim 1.6\times$ wider main beam so loud ships off to the side don't leak into quiet look directions (`via secondary`).
3. **Grating Lobes (Spatial Aliasing when $d > \lambda / 2$):** Because a sine wave repeats every $360^\circ$ ($1\lambda$), if hydrophones sit farther than $\lambda/2$ apart, a steep off-axis wave can slip by **one full wavelength** per element ($\Delta d = \lambda$) and still line up crest-to-crest—creating a full-strength **ghost beam (grating lobe)** at $\sin\theta_{\text{ghost}} = \sin\theta_0 \pm \lambda/d$ (`via secondary`). On $d = 0.15\text{ m}$ (`flank_face_3x32`), $d = 0.50\lambda$ at $5\text{ kHz}$ (clean!), but at the $6\text{ kHz}$ top of the chirp ($\lambda = 0.25\text{ m}$), $d = 0.60\lambda$, spawning grating lobes at $\pm 41.8^\circ$ when steered to $\mp 60^\circ$ (`ours`). Our alternate `flank_face_3x40` ($d = 0.09\text{ m}$) pushes grating onset above $8.3\text{ kHz}$, while `grating_veto` compares $4\text{–}5\text{ kHz}$ vs $5\text{–}6\text{ kHz}$ sub-bands (true targets stay put; grating ghosts shift with $\lambda$!) (`ours`, `D-322`).
4. **Curved Near-Field Wavefronts ($R < L^2 / \lambda$):** Close to a large array (or across a $20\text{ m}$ synthetic SAS aperture where $L^2/(4\lambda) > 13\text{ km}$!), wavefronts from a point scatterer are **curved spheres**, not flat planes. Plane-wave beamforming blurs them; our time-domain **backprojector (`BpKernel`)** computes exact Euclidean distance $\sqrt{(x-x_c)^2 + (y-y_c)^2 + (z-z_c)^2}$ to every element, focusing curved and flat wavefronts alike (`ours`).

---

## Chapter 5 · Why One Line Can't Tell Up From Down (The 3-D Cone & 3 Ways We Break It)

### Start Here: The Physical Picture
Hold a straight stick horizontally along the $x$-axis and pick any target at range $R$ and angle $\theta$ to that stick. Spin that target in a full $360^\circ$ circle around the stick: every point on that **3-D Cone of Ambiguity** has the *exact same distance to every hydrophone on the stick* (`via secondary`)! A shallow ship near the sea surface and a deep submarine or boulder on the same cone arrive at the **exact same sample** across all $32$ channels, collapsing onto the same 2-D slant-range ring (**foreshortening / layover**).

Our suite implements **all three physical architectures** used in underwater acoustics to break that cone:

| Modality | How It Breaks the 3-D Cone | Key Physics & Numbers (`ours` / `via secondary`) | Code & Configs |
| --- | --- | --- | --- |
| **(a) Flank Stacked Rows (Vernier)** | Stacks 3 horizontal rows at **unequal** heights `[-0.75, -0.20, +0.75] m` | Wide $1.50\text{ m}$ pair gives sharp $7.0^\circ$ elevation precision ("minute hand", wraps every $\sim 11^\circ$); tight $0.55\text{ m}$ pair ("hour hand") unwraps the $360^\circ$ ambiguity (`-4.20 dB` wideband sidelobe vs `-0.38 dB` equal-row alias) | `configs/builds/flank_face_3x32.yaml`, `libs/live/src/elevation.cpp`, `python/gpusonar/elevation.py` |
| **(b) FLS Mills Cross & Planar 3-D** | Crosses a **vertical TX line** (thin horizontal sound sheet at $\phi_{\text{tx}}$) with a **horizontal RX line** (narrow azimuth fans $\theta_{\text{rx}}$), or uses a full `16 x 64` planar array | Product beam $B_{\text{tx}}(\phi)\cdot B_{\text{rx}}(\theta)$ isolates one 3-D voxel using $N + M$ elements instead of $N \times M$ (`D-344`, `D-347`), while `fls_330k_3d` images full 3-D volumes in one ping (`D-304`) | `configs/sonars/fls_*_cross.yaml`, `fls_330k_3d.yaml`, `python/gpusonar/recon/mills_cross.py`, `fls3d.py` |
| **(c) SAS + InSAS** | Swims sideways along a $11\text{–}22\text{ m}$ synthetic track while comparing phase $\Delta\phi$ between **two vertically stacked SAS receiver rows** | Real beam footprint $L_{\text{syn}} \approx R\lambda / D$ grows linearly with range $R$, canceling $R$ and $\lambda$ out of $\Delta x \approx \frac{R\lambda}{2 L_{\text{syn}}} = \mathbf{\frac{D}{2}} \approx 1\text{–}2\text{ cm}$ at *any* range! Requires `< λ/8` ($\sim 0.6\text{ mm}$) **DPCA** sway estimation (`Ceres`) | `configs/sonars/sas_minsas120.yaml`, `sas_uhf_600k.yaml`, `python/gpusonar/recon/sas.py`, `libs/motion/` |

---

## Chapter 6 · Why Sound Bends in the Ocean (Refraction, Shadow Zones, Multipath & Rough Waves)

### Start Here: The Physical Picture
Push a two-wheeled lawnmower at an angle from fast pavement onto thick, slow grass: the wheel hitting the grass first slows down while the wheel still on pavement keeps rolling fast—**pivoting the mower toward the slower grass**! Ocean wavefronts obey **Snell's Law** ($\cos\theta(z) / c(z) = \text{const}$, `via secondary`): **sound always bends toward slower sound speed**.

Seawater sound speed $c(z)$ rises with **temperature** ($\approx +4\text{ m/s}$ per $+1^\circ\text{C}$), **salinity** ($\approx +1.3\text{ m/s}$ per PSU), and **hydrostatic pressure / depth** ($\approx +17\text{ m/s}$ per $1000\text{ m}$) (`via secondary`):

1. **Summer Thermocline $\to$ Downward Refraction & Shadow Zones:** Warm sunlit upper water over cold deeper water bends rays *downward*. Beyond a grazing horizon (**$8.85\text{ km}$** at $z_{\text{own}} = 225\text{ m}$ in our temperate climatology, `ours`, `D-353`), direct rays miss shallow targets completely—creating an acoustic **Shadow Zone** only reachable via bottom bounces!
2. **Winter Surface Duct:** Wind mixes upper water to uniform temperature, so increasing pressure makes $c(z)$ rise gently with depth—bending shallow rays *upward* to skip repeatedly along the sea surface.
3. **Deep SOFAR Channel & Convergence Zones (CZ):** Temperature cools down to $\sim 1100\text{ m}$, below which deep-ocean pressure dominates and bends steep rays back up to the surface **$53\text{–}63\text{ km}$** away in loud **Convergence Zones** (`+10..15 dB`, acquiring a $-\pi/2$ Hilbert caustic phase shift, `KMAH +1`, `confirmed`).
4. **Surface/Bottom Multipath & Wind-Roughened Facet Tails:** Calm sea-surface reflections invert pressure ($R \approx -1$, **Lloyd's mirror** fringes + measurable surface-bounce lag $\Delta\tau \approx \frac{2 z_{\text{src}} z_{\text{tgt}}}{R c}$ used by `multipath_depth`). Wind waves shatter that flat mirror into tilted facets (`confirmed`, Dahl 2004), trailing a shimmering **$50\text{–}100\text{ ms}$ delayed tail** behind surface-bounced echoes (`D-351`, `D-358`).

- **Inside Our Code (Bit-by-Bit):** `libs/sim/src/own_rays.cpp` traces curved eigenrays with $8\times$ critical-wedge refinement and asymmetric partition-of-unity hat beams (`35/35` Bellhop parity gates, `D-355`, `D-361`); `python/gpusonar/sim/timespread.py` synthesizes Dahl delayed facet taps; `libs/live/src/imaging_profile.cpp` builds device-resident `BpProfileTable` tables for refracted GPU backprojection inside $8.85\text{ km}$ with `0 ULP` 1-speed fallback beyond (`D-359`, `D-362`).

---

## Chapter 7 · Finding a Whisper in Ocean Clutter (Reverberation, Wenz Noise & Sliding CFAR)

### Start Here: The Physical Picture
Immediately after firing a ping, nearby sea-surface ripples and seabed sediments return a loud **reverberation** roar decaying like $\sim R^{-3}$ to $R^{-4}$, eventually meeting flat **Wenz ambient noise** (distant shipping $< 500\text{ Hz}$, wind spray $1\text{–}50\text{ kHz}$, thermal agitation $> 100\text{ kHz}$, `confirmed`, Wenz 1962). Any **fixed threshold** either triggers thousands of near-range false alarms or goes blind at long range!

Our **sliding CFAR (Constant False Alarm Rate)** detector (`libs/live/src/detector.cpp`, `python/gpusonar/detect.py`) adapts cell-by-cell:

```text
   [ Left Training ] [ Guard ] [ CUT ] [ Guard ] [ Right Training ]
    measures floor    prevents  Cell    prevents   measures floor
     on near side    self-leak  Tested  self-leak    on far side
```

- **Multi-Scale Matching (`cal_s350e7`, `D-357`, `D-360`):** Simultaneously tests a single $0.375\text{ m}$ range sample, a local cell average, and a **$100\text{ m}$ top-5 highlight sum** matched to extended ship hulls, proving **`FLK-3` $\le 1.0 \times 10^{-3}$ false alarms/ping** at one-sided $95\%$ confidence over $20{,}000$ noise/reverberation pings (`ours`).
- **Smallest-Of (`SO-CFAR`) vs Mean (`CA-CFAR`):** Next to a rocky ridge or 14-bounce shallow clutter bank, ordinary `Mean` averages the clutter into the right window and raises the threshold $+20\text{ dB}$ over a quiet contact; `cfar.background: "smallest_of"` takes $\min(\text{Left}, \text{Right})$, recovering **$+29.7\text{ dB}$** shallow margin (`ours`, `D-358`).
- **Rough-Wave Tail Suppression (`tail_span_m: 60.0`):** Raises a decaying $60\text{ m}$ mask behind strong primary peaks so wind-roughened surface facet tails merge into **1 clean track** instead of splitting into false trailing contacts (`ours`, `D-358`, `D-360`).

---

## Chapter 8 · Everything Moving (Non-Stop-and-Hop, Broadband Doppler & JPDA World Tracks)

### Start Here: The Physical Picture
1. **Why "Stop-and-Hop" Breaks Underwater:** During a $16\text{ s}$ round-trip to $12\text{ km}$, an AUV swimming at $2\text{ m/s}$ and turning at $0.2^\circ\text{/s}$ moves **$32\text{ m}$ ($107\lambda$)** and rotates **$3.2^\circ$** (`670 m` cross-range error if frozen at transmit pose!, `ours`). Both `SynthKernel` (`(4, 4)`-pass solver) and `BpKernel` (3-iteration `rx_ref(tau)` in 48-bit `ds_float` = `float32 hi + float32 lo`, `libs/core/include/sonar/core/ds_float.hpp`) solve exact **retarded arrival geometry** at every sample.
2. **Why Broadband Doppler Is Time-Stretching ($\eta \approx 1 + 2v_r / c$) — HFM vs LFM:**
   - A closing target ($v_r > 0$) compresses the entire echo in time: $s_{\text{rx}}(t) \propto s_{\text{tx}}(\eta t)$ (`via secondary`).
   - **Linear FM (LFM)** sweeps *frequency* linearly, so stretching time changes its chirp slope—accumulating $\Delta\phi_{\text{quad}} = \frac{v_r}{2c} B T$ cycles of mismatch (`6.7 cycles` at $+5\text{ m/s}$ on a $2\text{ s}, 2\text{ kHz}$ pulse $\to \mathbf{-14.8\text{ dB}}$ Fresnel collapse!, `ours`).
   - **Hyperbolic FM (HFM)** sweeps *period* $1/f(t)$ linearly, so multiplying $t$ by $\eta$ simply shifts the waveform in time by a constant offset (`< 0.4 dB` loss at any target speed!), producing a known range-Doppler walk ($\Delta R_{\text{walk}} \approx v_r \cdot \frac{f_{\text{stop}} T}{B} = 6.0\text{ s} \cdot v_r$) removed once the tracker estimates $v_r$ (`range_doppler: full`, `ours`).
3. **Multi-Ping World-Frame Tracking (`JPDA`) & Classification:** Transforming single-ping `(range, bearing, z)` blips into fixed **East-North-Up (ENU)** world coordinates lets random CFAR noise specks die out, keeps rocks pinned at $0\text{ m/s}$, and links moving vessels via **Kalman / JPDA** (`-62.7%` RMS error, `0` track swaps on crossing ships, `libs/live/src/tracker.cpp`) into `mover | static | multipath | uncertain` (`libs/live/src/classify.cpp`).

---

## Chapter 9 · Bit-by-Bit End-to-End Ping Walkthrough: Simulator $\to$ Wire $\to$ `LiveChain`

```mermaid
flowchart LR
  subgraph SIM["Simulator (Stages 1–6: Physics → Unprivileged Raw Volts)"]
    S1["1. Pose & ω×L\ntrajectory.hpp"] --> S2["2. Eigenrays\nown_rays.cpp"]
    S2 --> S3["3. Mesh & Dahl\ntimespread.py"]
    S3 --> S4["4. Synth [96,1.72M]\nsynth_cuda.cu"]
    S4 --> S5["5. Reverb + Wenz\nreverb_cuda.cu"]
    S5 --> S6["6. ADC, Drift & Sync\nreceiver.py → GSFB"]
  end
  S6 ==>|"GSFB UDP / PingRecord 1.1.0"| L7
  subgraph LIVE["LiveChain (Stages 7–14: Python live.py === C++ libs/live)"]
    L7["7. Clock Sync <0.1μs\nsync.cpp"] --> L8["8. Baseband & Notch\ndecimate.cpp + tonal.cpp"]
    L8 --> L9["9. Matched Filter +36dB\npulse_compress"]
    L9 --> L10["10. GPU Backproject 81ms\nbackproject_cuda.cu"]
    L10 --> L11["11. Multiscale SO-CFAR\ndetector.cpp"]
    L11 --> L12["12. Vernier El & SBL\nelevation + multipath_depth"]
    L12 --> L13["13. ENU JPDA Tracker\ntracker.cpp"]
    L13 --> L14["14. Track Classifier\nclassify.cpp"]
  end
```

### All 14 Stages — Exact Tensors, Dtypes & Source Files (`flank_face_3x32` 12 km Reference Ping)

| Stage | Subsystem | Tensor Transform (`Input -> Output`) | Python Module | C++ / CUDA / Metal Kernel | What Happens Bit-by-Bit |
| --- | --- | --- | --- | --- | --- |
| **1** | **Sim: Pose** | `Waypoints + INS` $\to$ `Pose6DOF(t_tx), Pose6DOF(t_rx), ω×L` | `sim/scene.py` | `libs/core/include/sonar/core/trajectory.hpp` | Evaluates continuous vehicle translation ($32\text{ m}$) + yaw ($3.2^\circ$) and lever-arm velocities across the $16.8\text{ s}$ window. |
| **2** | **Sim: Rays** | `c(z), Bathymetry` $\to$ `Eigenrays[(τ_m, A_m, θ_tx, θ_rx, KMAH, b)]` | `sim/own_rays.py` | `libs/sim/src/own_rays.cpp` | Integrates curved Snell fans + asymmetric hat beams (`35/35` Bellhop parity) and `Nx2D` 3-D bathymetry slices. |
| **3** | **Sim: Spread** | `Eigenrays + Mesh + U₁₀` $\to$ `Taps[(τ_m+Δτ_k, A_m·w_k)]` | `sim/mesh_targets.py`, `sim/timespread.py` | `MeshBVH` (`PO`/`SBR`) | Computes 3-D target aspect glints/shadows and convolves surface bounces with Dahl wind-wave delayed facets. |
| **4** | **Sim: Synth** | `Taps + HFM(4..6kHz, 2s)` $\to$ `float32 [96, 1720320]` Pa | `sim/simulator.py` | `libs/sim/src/synth.cpp` (AVX2 `0 ULP`), `synth_cuda.cu` | Solves `(4,4)`-pass retarded arrival $\tau_c(t)$ per hydrophone at $102.4\text{ kHz}$ with HFM reseed interval `8`. |
| **5** | **Sim: Reverb** | `Echo Pa` $\to$ `Echo + Reverb + Wenz float32 [96, 1720320]` | `sim/reverb.py`, `sim/noise.py` | `libs/sim/src/reverb_cuda.cu`, `passive_stream.cpp` | Adds $R^{-3}$ boundary reverberation rings, correlated isotropic Wenz noise, and streaming ship `DEMON` noise. |
| **6** | **Sim: Wire** | `Total Pa` $\to$ `GSFB UDP` / `PingRecord 1.1.0 float32 [96, 1720320]` | `sim/receiver.py` | `libs/live/src/udp_source.cpp`, `record_file.hpp` | Applies TVG, analog filter, `T170` direct blast, per-board clock `offset + ppm drift`, ADC clipping, and `38–48 kHz` sync bursts. |
| **7** | **Live: Sync** | `Unsynced 12×8-ch UDP` $\to$ `Aligned float32 [96, 1720320]` | `gpusonar/sync.py` | `libs/live/src/board_merge.cpp`, `sync.cpp` | Correlates `38–48 kHz` reference bursts ($3.1\text{ ms}$ clear of `T170` blast) to lock board clocks within $< 0.1\,\mu\text{s}$. |
| **8** | **Live: Baseband** | `float32 [96, 1720320]` $\to$ `complex64 [96, 101196]` ($\sim 6\text{ kHz}$) | `gpusonar/processing.py`, `tonal.py` | `libs/live/src/decimate.cpp`, `tonal.cpp` | Heterodynes passband to complex I/Q baseband ($17\times$ data reduction) and notches narrowband interference tonals. |
| **9** | **Live: Match** | `complex64 [96, 101196]` $\to$ `Compressed complex64 [96, 101196]` | `gpusonar/doppler.py` | `dsp/pulse_compress`, `doppler_cuda.cu` | FFT correlation with conjugate HFM replica compresses $1500\text{ m}$ sweep into $0.375\text{ m}$ bins ($+36.0\text{ dB}$ SNR gain). |
| **10** | **Live: Recon** | `complex64 [96, 101196] + c(z)` $\to$ `Power float32 [3, 241, 16792]` | `gpusonar/recon/profile.py` | `libs/recon/src/backproject_cuda.cu`, `imaging_profile.cpp` | Device-resident 48-bit `ds_float` retarded `rx_ref(τ)` + `BpProfileTable` focuses $241 \times 3$ beams in **$80.99\text{ ms}$** on L4 GPU. |
| **11** | **Live: CFAR** | `Power [241, 16792]` $\to$ `Detections[(r, θ, snr_db)]` | `gpusonar/detect.py` | `libs/live/src/detector.cpp`, `detector_cuda.cu` | Runs sample + cell + $100\text{ m}$ hull top-5 `Smallest-Of` CFAR (`FLK-3` $\le 10^{-3}\text{/ping}$) + $60\text{ m}$ rough-tail merge. |
| **12** | **Live: 3-D El** | `3-Row Beams + Detections` $\to$ `(z_est ± 2σ_z, SBL θ)` | `elevation.py`, `multipath_depth.py` | `libs/live/src/elevation.cpp`, `multipath_depth.cpp`, `doa.cpp` | Steers 121 roll-compensated Vernier beams, fuses curved Snell bounce depth, and runs $10\text{ ms}$ SBL DOA + `grating_veto`. |
| **13** | **Live: Track** | `3-D Contacts + ENU Pose` $\to$ `Tracks[ENU pos, vel, cov]` | `gpusonar/live.py` | `libs/live/src/tracker.cpp` | Associates crossing contacts via ENU Kalman / `JPDA`, removes $6.0\text{ s}\cdot v_r$ HFM walk, and parents multipath bounces. |
| **14** | **Live: Class** | `World Track History` $\to$ `mover \| static \| multipath \| uncertain` | `gpusonar/classify.py` | `libs/live/src/classify.cpp` | Weighted world-velocity fit, `max_step_fraction` wake-hop guard, and seabed/wall mirror ghost veto. |
