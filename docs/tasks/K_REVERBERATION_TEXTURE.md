# Task: Spatially and Ping-to-Ping Correlated K-Distributed Reverberation Texture (`D-371`)

Issues `sonar-6fc` and `sonar-v4ao` (touching ping-to-ping clutter persistence `sonar-6t5`), bridging the analytical Abraham and Lyons (2002) K-clutter `Coverage` model (`D-294`, `docs/PHYSICS_NOTES.md` Sec. 40) to time-domain boundary and volume reverberation synthesis across the NumPy and C++ engines and `Backend::Host`, `Backend::Cuda`, and `Backend::Metal`.

Status words follow `docs/REFERENCES.md`: **confirmed** (read in the opened primary source), **via secondary** (cited through a textbook or review), **ours** (our mathematical derivation, numerical construction, or measurement here), and **unconfirmed**.

---

## 1. Caveats and Worst-First Summary

1. **Unset `k_shape` remains `None` (Rayleigh limit $\nu \to \infty$, bit-identical to pre-`D-371`).**
   - *Why (worst first, measured **ours**):* On an uncompensated Rayleigh cell-averaging CFAR detector (`LiveChain` at nominal $P_{\mathrm{fa}} = 10^{-3}$), heavy-tailed K-distributed reverberation ($\nu = 2.5$) inflates empirical false alarms by `2.02x` (`37.81 -> 76.38 / ping` at `0.0 dB` SNR floor) to `6.84x` (`0.31 -> 2.12 / ping` at `9.0 dB` SNR floor, `examples/k_clutter_reverberation.py`), matching the `+2.31 dB` threshold inflation predicted by Abraham and Lyons (2002) (**via secondary**). Enabling a finite global `k_shape` on scenarios whose site configuration did not declare patchy clutter would invalidate the `FLK-3 <= 1.0e-3` deep-site false-alarm proofs (`D-360`).
   - *Rule:* Whenever `environment.reverberation_k_shape` (or alias `k_shape`) or a reverberation item's `k_shape` is set, world-frame K-distributed time-domain reverberation turns **on automatically**. When unset (`None`), synthesis uses the Rayleigh speckle path bit-for-bit.
2. **Default-on evaluation on `configs/scenarios/fls_120k_cluttered_seabed.yaml` (`k_shape: None -> 3.0`).**
   - *What moved negatively first:* On the 4-ping short-window check (`test_fls_over_a_cluttered_seabed_still_tracks_the_boats`), `boat_at_anchor` fitted speed moved `0.047 -> 0.858 m/s` (still well inside the `< 1.2 m/s` `static` gate, with `0.000 m` position error), settling to `0.144 -> 0.143 m/s` over the 8-ping track classification window (`test_clutter_tracks_are_mostly_not_called_movers`).
   - *What improved:* False movers (`movers_not_on_a_moving_object`) dropped **`1 -> 0`** on both the 4-ping and 8-ping gallery gates because world-frame ENU seabed clutter patches stay pinned to fixed seafloor coordinates across pings instead of jumping between independent body-frame speckle realizations. `k_shape: 3.0` is therefore enabled by default on `fls_120k_cluttered_seabed.yaml` (and inherited by `fls_120k_cluttered_seabed_line.yaml`).
3. **Sub-resolution Central Limit Theorem (CLT) averaging.**
   - Coherent beamforming sums all scatterers falling inside a range-bearing resolution cell $(\Delta R, R \Delta \theta)$. If the spatial correlation length $L_{\mathrm{corr}} \ll \max(\Delta R, R \Delta \theta)$, summing $M \gg 1$ independent $\sqrt{\tau_m}\,g_m$ patches inside one resolution cell averages out $\tau$ by the CLT ($\nu_{\mathrm{cell}} \approx M \nu_0 \to \infty$, reverting toward Rayleigh; verified in `test_sub_resolution_correlation_length_averages_toward_rayleigh_by_clt`). `default_correlation_length_m` therefore defaults to $\max(5.0\text{ m}, 2 R_{\mathrm{mid}} \Delta\theta)$ for seafloor reverberation and $\max(15.0\text{ m}, 2 R_{\mathrm{mid}} \Delta\theta, g T_p^2 / (4\pi))$ for sea-surface swell (**ours**).
4. **1-D unbaffled line-array port/starboard fold.**
   - An unbaffled omnidirectional line array sums independent port and starboard seafloor patches at equal slant range, doubling the effective shape parameter $\nu_{\mathrm{beam}} = 2\nu$ (**ours**). Baffled sectors (`fov` hemisphere, FLS, SAS, and baffled flank panels) preserve single-patch $\nu_{\mathrm{beam}} = \nu$ whenever $L_{\mathrm{corr}}$ spans the resolution cell.

---

## 2. Compound K-Distribution Physics and Moments

Under the compound representation of patchy sea-surface and seabed reverberation (Ward, Tough & Watts 2006 Ch. 4 **via secondary**; Abraham & Lyons 2002 *IEEE J. Ocean. Eng.* 27(4):800–813 **via secondary**; `docs/PHYSICS_NOTES.md` Sec. 40), the complex baseband/passband scattered pressure from a patch centered at world ENU coordinate $\mathbf{x} = (x, y)$ at ping time $t$ is the product

$$
z(\mathbf{x}, t) = \sqrt{\tau(\mathbf{x}, t)} \, g(\mathbf{x}, t),
$$

where:

- $g(\mathbf{x}, t) \sim \mathcal{CN}(0, \sigma_g^2)$ is the fast Rayleigh speckle sum from many sub-wavelength scatterers within the local facet (independent from ping to ping when geometry or surface microstructure shifts, or held across pings only when `cross_ping` coherence is requested), and
- $\tau(\mathbf{x}, t) \sim \mathrm{Gamma}(\nu, \theta = 1/\nu)$ is the unit-mean underlying spatial reflectivity texture with probability density

$$
p_\tau(\tau) = \frac{\nu^\nu}{\Gamma(\nu)} \tau^{\nu - 1} \exp(-\nu \tau), \qquad \tau > 0, \quad \mathbb{E}[\tau] = 1, \quad \mathrm{Var}(\tau) = \frac{1}{\nu}.
$$

### 2.1 Exact Mean-Power Preservation (`0.00 dB` Bias, **ours**)

Because $\tau(\mathbf{x}, t)$ is statistically independent of the zero-mean unit-variance complex Gaussian draw $u_m \sim \mathcal{CN}(0, 1)$ ($g_m = \sigma_m u_m$),

$$
\mathbb{E}\!\left[|z_m|^2\right] = \mathbb{E}[\tau(\mathbf{x}_m, t)] \, \mathbb{E}\!\left[|g_m|^2\right] = 1 \cdot \sigma_m^2 = \sigma_m^2.
$$

Thus enabling any $\nu \in (0, \infty)$ leaves the expected reverberation power profile versus range and bearing identical to Rayleigh ($\nu \to \infty$) to `0.00 dB` analytically (verified to `< 0.04 dB` on 250,000 draws and `< 0.15 dB` end-to-end after pulse compression and beamforming in `tests/python/test_k_reverberation.py`).

### 2.2 Post-Beamforming Fourth Moment and Scintillation Index (**via secondary** / **ours**)

When $\tau(\mathbf{x}, t)$ is constant across a single resolution cell ($L_{\mathrm{corr}} \gg \max(\Delta R, R \Delta \theta)$), linear matched filtering and delay-and-sum beamforming pull $\sqrt{\tau}$ outside the coherent scatterer sum:

$$
y_{\mathrm{cell}} = \sum_{m \in \mathrm{cell}} h_m \sqrt{\tau(\mathbf{x}_m, t)} \, g_m \approx \sqrt{\tau(\mathbf{x}_{\mathrm{cell}}, t)} \sum_{m \in \mathrm{cell}} h_m g_m = \sqrt{\tau} \, G_{\mathrm{cell}},
$$

with $G_{\mathrm{cell}} \sim \mathcal{CN}(0, \mu_I)$. Conditional on $\tau$, cell power $I = |y_{\mathrm{cell}}|^2 = \tau E$ has $E \sim \mathrm{Exp}(\mu_I)$ with $\mathbb{E}[E] = \mu_I$ and $\mathbb{E}[E^2] = 2\mu_I^2$. Using $\mathbb{E}[\tau^2] = \mathrm{Var}(\tau) + \mathbb{E}[\tau]^2 = 1 + 1/\nu$:

$$
\frac{\mathbb{E}[I^2]}{\mathbb{E}[I]^2} = \frac{\mathbb{E}[\tau^2] \cdot 2\mu_I^2}{\mu_I^2} = 2\!\left(1 + \frac{1}{\nu}\right), \qquad \frac{\sigma_I^2}{\mu_I^2} = \frac{\mathbb{E}[I^2]}{\mathbb{E}[I]^2} - 1 = 1 + \frac{2}{\nu}.
$$

In the Rayleigh limit $\nu \to \infty$, $\sigma_I^2 / \mu_I^2 = 1$; for $\nu = 5.0, 2.5, 2.0$, $\sigma_I^2 / \mu_I^2 = 1.40, 1.80, 2.00$.

### 2.3 Single-Look CCDF and CFAR Threshold Inflation (**via secondary**)

Marginalizing $P(I > T \mid \tau) = \exp(-T / (\tau \mu_I))$ over $\tau \sim \mathrm{Gamma}(\nu, 1/\nu)$ yields the Sommerfeld / modified Bessel K exceedance probability (Ward et al. 2006 Eq. 4.10; Abraham & Lyons 2002 Eq. 9):

$$
P_{\mathrm{fa}}(T / \mu_I; \nu) = \int_0^\infty \exp\!\left(-\frac{T}{\tau \mu_I}\right) \frac{\nu^\nu}{\Gamma(\nu)} \tau^{\nu - 1} e^{-\nu \tau}\,\mathrm{d}\tau = \frac{2}{\Gamma(\nu)} \left(\frac{\nu T}{\mu_I}\right)^{\!\nu/2} K_\nu\!\left(2\sqrt{\frac{\nu T}{\mu_I}}\right).
$$

`gpusonar.sonar_equation.k_threshold_inflation_db(nu, pfa)` (`D-294`) inverts this expression relative to the Rayleigh threshold $-\ln P_{\mathrm{fa}}$, matching the empirical 99th and 99.9th percentiles of the beamformed time-domain simulator output in `tests/python/test_k_reverberation.py` and `examples/k_clutter_reverberation.py`.

---

## 3. World-Frame Continuous Gamma Field Construction (`ours`)

`WorldTexture` in `python/gpusonar/sim/reverb.py` synthesizes $\sqrt{\tau(x, y, t)}$ on continuous world ENU coordinates $(x, y)$ (East, North in metres) and scenario time $t$ (seconds):

1. **Deterministic 64-bit SplitMix64 lattice (`_lattice_normals`).**
   - Integer lattice nodes $(i, j, k_t) \in \mathbb{Z}^3$ are hashed with `world_seed` via three-round 64-bit SplitMix64 mixing into two independent 53-bit uniform variates $(U_1, U_2)$ and mapped via Box-Muller to exact standard normals $Z_{i,j,k_t} \sim \mathcal{N}(0, 1)$.
   - Unlike periodic FFT phase screens, hash-indexed lattice evaluation never wraps across multi-kilometre vehicle transits and requires zero global grid allocation; bounded bounding-box slabs up to `MAX_DENSE_LATTICE_NODES = 1_000_000` (`8 MB`) are evaluated as contiguous vectorized slices.
2. **Variance-preserving normalized 4-tap cubic B-spline interpolation (`_bspline_unit_weights`).**
   - Standard cubic B-spline weights $w_{-1..2}(f)$ ($f \in [0, 1)$) satisfy $\sum_m w_m(f) = 1$ but $\sum_m w_m(f)^2 < 1$, which would shrink normal variance between lattice nodes and artificially suppress K-distribution tails.
   - Normalizing each axis's 4-tap weights by $\tilde{w}_m(f) = w_m(f) / \sqrt{\sum_{n=-1}^2 w_n(f)^2}$ ensures

$$
G(x, y, t) = \sum_{a=-1}^2 \sum_{b=-1}^2 \sum_{c=-1}^2 \tilde{w}_a(f_x)\,\tilde{w}_b(f_y)\,\tilde{w}_c(f_t)\, Z_{i_0+a,\,j_0+b,\,k_0+c} \sim \mathcal{N}(0, 1)
$$

   with exact unit variance $\mathrm{Var}(G(x, y, t)) \equiv 1$ at **every** continuous $(x, y, t) \in \mathbb{R}^3$. Lattice spacing $h_x = L_x / 1.55$, $h_y = L_y / 1.55$, $h_t = \tau_{\mathrm{corr}} / 1.55$ calibrates the $e^{-1/2}$ correlation distance to $(L_x, L_y, \tau_{\mathrm{corr}})$.
3. **Tail-preserving complementary Gamma quantile mapping (`_gamma_sqrt_lut`, `_map_normal_to_sqrt_gamma`).**
   - Converting $G \sim \mathcal{N}(0, 1)$ via $u = \Phi(G)$ and $Q_\Gamma(u)$ loses floating-point precision for $G > 4$ when $1 - \Phi(G)$ approaches $1$.
   - Instead, we evaluate `gammaincinv(nu, ndtr(g)) / nu` for $g \le 0$ and the complementary upper-tail inverse `gammainccinv(nu, ndtr(-g)) / nu` for $g > 0$ on a cached 16,385-node uniform grid over $g \in [-6.5, 6.5]$ ($O(1)$ index interpolation, `< 5 ms` per 250k scatterers), falling back to exact `gammaincinv` / `gammainccinv` outside $[-6.5, 6.5]$.
4. **Static seafloor vs evolving sea surface.**
   - Seabed and volume items default to `decorrelation_time_s = None` ($\tau_{\mathrm{corr}} = \infty$), evaluating the 2-D spatial slab at fixed $(x, y)$ so rocky outcrops and ripple patches stay stationary in world coordinates across pings as ownship translates and rotates (`world_corr_seabed = 1.0000` at fixed ENU points; verified under platform translation in `test_world_frame_seabed_persistence_and_surface_temporal_decorrelation`).
   - Sea-surface items (`boundary == "surface"`) default to wave-period temporal decorrelation $\tau_{\mathrm{corr}} = \max(1.5\text{ s}, 0.5 T_p)$ where $T_p = 2\pi \cdot 1.25 \, U_{10} / g$ (`wind_speed` $U_{10}$), decorrelating to zero for $\Delta t \gg \tau_{\mathrm{corr}}$.

---

## 4. Zero-Device-Overhead Propagation Across Host, CUDA, and Metal

In `python/gpusonar/sim/reverb.py`, scatterer ENU positions are computed on the host from slant range $r_m$ and body direction $\mathbf{u}_m$:

$$
\mathbf{x}_m = \mathbf{p}_{\mathrm{arr}} + r_m \, \mathbf{R}_{wb} \mathbf{u}_m.
$$

`WorldTexture.evaluate_xy(x_m, y_m)` returns $\sqrt{\tau(\mathbf{x}_m, t_{\mathrm{ping}})}$, which scales both the NumPy scatterer amplitudes and the host `normals` buffer passed into `core.sim_reverb_accumulate`.

In C++, `sim_reverb_accumulate` dispatches to the backend-generic template `ReverbBatched<Exec>` (`libs/sim/include/sonar/sim/reverb_batched.hpp`), instantiated identically for:

- **`Backend::Host`** (`HostExec` in `libs/sim/src/reverb.cpp`),
- **`Backend::Cuda`** (`CudaExec` in `libs/sim/src/reverb_cuda.cu`), and
- **`Backend::Metal`** (`MetalReverbExec` in `libs/sim/src/reverb_metal.mm` + `libs/sim/src/reverb_metal.metal`).

Every device stage inside `ReverbBatched<Exec>` (`reverb_shape_kernel`, forward batched FFT, pulse-spectrum product, per-element steering accumulation, baseband/passband bin placement, inverse batched FFT, and receive windowing) is strictly linear in `normals`. Consequently, $\sqrt{\tau(\mathbf{x}_m, t_{\mathrm{ping}})}$ propagates identically through NumPy, C++ OpenMP Host, NVIDIA CUDA, and Apple Silicon Metal with **zero extra device kernels, zero shader changes, and `< 2e-5` float32/float64 relative parity** (`test_numpy_and_cpp_host_and_batched_exec_parity`, `tests/cpp/test_metal.cpp`).

---

## 5. Configuration Reference

### 5.1 Site / Environment Block (`configs/environments/*.yaml` or scenario `environment:`)

| Key | Type / Default | Meaning |
| --- | --- | --- |
| `reverberation_k_shape` (alias `k_shape`) | `float > 0` or `None` (`None`) | Site-wide K-distribution shape parameter $\nu$; forwarded automatically by `environment.apply_to_scenario()` into reverberation items and by `coverage.site_reverberation()` / `reverb_budget.site_term()` into analytical performance budgets |
| `reverberation_correlation_length_m` | `float > 0`, `[Lx, Ly]`, or `None` (`None`) | World-frame ENU patch correlation length in metres; `None` selects physical resolution/swell default |

### 5.2 Per-Item `reverberation:` Entry (`configs/scenarios/*.yaml`)

```yaml
reverberation:
  - mu_db: -27.0
    k_shape: 3.0                  # finite nu > 0 enables world-frame K-distributed texture
    correlation_length_m: 8.0     # optional scalar or [Lx, Ly] in metres (default: auto physical scale)
    decorrelation_time_s: inf     # optional: inf/null for static seabed; finite seconds for moving sea surface
    world_seed: 42                # optional deterministic ocean seed (auto-assigned across pings when omitted)
```

Legacy body-frame cell texture (`statistics: {model: k, shape: ...}` without `k_shape`, `correlation_length_m`, `decorrelation_time_s`, or `world_seed`) continues to use `CellTexture` bit-for-bit.

---

## 6. Before $\to$ After Measurements (`ours`)

### 6.1 `LiveChain` CFAR Tail Inflation (`examples/k_clutter_reverberation.py`, 24-element flank array, 16 pings, $\nu = 2.5$)

Measured with `PYTHONPATH=python OMP_NUM_THREADS=2 python examples/k_clutter_reverberation.py --pings 16 --k-shape 2.5`:

| Metric | Rayleigh (`k_shape: None`) | K-Clutter (`k_shape: 2.5`) | Analytical Theory |
| --- | --- | --- | --- |
| Mean reverberation power bias vs Rayleigh | `0.000 dB` (ref) | **`-0.009 dB`** | `0.000 dB` (**ours**) |
| Single-look post-beamforming scintillation $\sigma_I^2 / \mu_I^2$ | `0.981` | **`1.573`** | `1.000` vs `1.800` ($1 + 2/\nu$, **via secondary**; finite 16-ping patch count) |
| $P_{\mathrm{fa}} = 10^{-3}$ (99.9th-pct) tail inflation above Rayleigh | `0.00 dB` | **`+2.04 dB`** | **`+2.31 dB`** (Abraham & Lyons 2002 **via secondary**) |
| `LiveChain` CA-CFAR false alarms / ping (uncompensated $P_{\mathrm{fa}} = 10^{-3}$) | `37.81 / ping` | **`76.38 / ping` (`2.02x` worse)** | Heavy K-tail (`FLK-3` reason unset stays `None`) |
| `LiveChain` CA-CFAR false alarms / ping (`+2.31 dB` A&L threshold inflation) | — | **`11.62 / ping`** | Conservative under local CA-CFAR patch correlation |
| World-frame ping-to-ping correlation at fixed $(x, y)$ after $\Delta t = 4.0\text{ s}$ | — | **`1.0000`** (seabed) / **`-0.0810`** (`2 s` surface) | `1.0000` vs `~0.0` (**ours**) |

### 6.2 Shipped Clutter Scenario `fls_120k_cluttered_seabed.yaml` (`Rayleigh` `None` $\to$ `k_shape: 3.0`)

Measured on `tests/python/test_realistic_scenes.py` (`fls_120k_cluttered_seabed`, 128-element 120 kHz FLS, seed 0):

| Gate / Metric | Before (`k_shape: None`) | After (`k_shape: 3.0`) | Gate / Assessment |
| --- | --- | --- | --- |
| **4-ping** `boat_at_anchor` speed (`m/s`) | `0.047` (`static`) | `0.858` (`static`) | `< 1.2 m/s` (`static` holds; `0.000 m` pos err) |
| **4-ping** `boat_under_way` speed (`m/s`) / `vy` (`m/s`) | `4.439` / `-3.977` (`mover`) | `4.441` / `-3.977` (`mover`) | `< -1.5 m/s` (`mover` holds; `0.000 m` pos err) |
| **4-ping** detections/ping `[min, max]` (mean) | `[57, 65]` (`61.00`) | `[57, 67]` (`61.50`) | Unbiased (`+0.8%`) |
| **4-ping** false movers (`movers_not_on_a_moving_object`) | `1` | **`0`** | **Improved (`1 -> 0`)** |
| **8-ping** `boat_at_anchor` speed (`m/s`) | `0.144` (`static`) | **`0.143` (`static`)** | `< 1.2 m/s` (`0.000 m` pos err) |
| **8-ping** `boat_under_way` speed (`m/s`) | `5.532` (`mover`) | **`5.532` (`mover`)** | `mover` (`0.000 m` pos err) |
| **8-ping** detections/ping `[min, max]` (mean) | `[53, 66]` (`59.12`) | `[50, 67]` (`59.12`) | Identical mean (`59.12`) |
| **8-ping** confirmed tracks (`mover` / `static` / `line` / `uncertain`) | `61` (`2 / 26 / 10 / 23`) | `60` (`1 / 27 / 10 / 22`) | 1 false mover reclassified static |
| **8-ping** false movers (`movers_not_on_a_moving_object`) | `1` | **`0`** | **Improved (`1 -> 0`)** |

---

## 7. Verification Commands

```bash
# Unit, statistical moments, Abraham-Lyons CCDF quantiles, CLT scaling, world persistence, and NumPy/C++/Metal parity
PYTHONPATH=python OMP_NUM_THREADS=1 pytest tests/python/test_k_reverberation.py -q -p no:cacheprovider

# Existing reverberation statistics, site environment wiring, and Metal backend contracts
PYTHONPATH=python OMP_NUM_THREADS=1 pytest tests/python/test_reverb_statistics.py tests/python/test_environment.py tests/python/test_metal_backend.py -q -p no:cacheprovider

# Cluttered seabed FLS gallery gates with k_shape: 3.0 active
PYTHONPATH=python OMP_NUM_THREADS=2 pytest tests/python/test_realistic_scenes.py -k "cluttered or clutter_tracks" -q -p no:cacheprovider

# Runnable end-to-end demonstration
PYTHONPATH=python OMP_NUM_THREADS=2 python examples/k_clutter_reverberation.py --pings 16 --k-shape 2.5
```
