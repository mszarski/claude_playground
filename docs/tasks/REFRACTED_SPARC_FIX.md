# Task: wave-equation caustic phase and gradient-duct cusp regularisation in the `refracted` tier (`D-366`)

Written 2026-12-07. Package `sonar-b19z`, resolving `sonar-qxbw` (wrong sign after two caustic passages) and
`sonar-ljvs` (`15.9 dB` near-grazing cusp overshoot in a surface gradient duct), both discovered against the `SPARC`
time-domain wave-equation oracle (`tests/python/test_sparc_oracle.py`, `D-343`). Implemented identically in both
simulator engines (`python/gpusonar/sim/refraction.py` and `libs/sim/src/refraction.cpp`) and enabled **on by default**
(`caustic_correction: bool = True`, opt-out `caustic_correction=False`).

---

## 1. What remains approximate or got worse first

1. **Broadband dispersion across a cusp or fold (`ours`, measured against SPARC):** `refraction.solve` evaluates the
   catastrophe amplitude envelope at a single representative frequency `frequency` (the sonar's band centre, Hz),
   whereas a true Pearcey ($A_3$) or Airy ($A_2$) wave packet scales with frequency across the band as $\omega^{1/4}$
   (cusp) or $\omega^{1/6}$ (fold) and shifts the cusp peak phase by $+\pi/8 = +22.5^\circ$ relative to the stationary
   phase average (`via secondary`: Ludwig 1966; Berry & Upstill 1980). On `case_duct` at $R = 500\,\text{m}$
   ($f_c = 1000\,\text{Hz}$, 1-cycle Gaussian pulse), the single-frequency envelope leaves a residual level difference
   of **$-1.48\,\text{dB}$** and phase difference of **$-12.2^\circ$** against SPARC (improved from **$-15.93\,\text{dB}$**;
   within the suite's unchanged $3.0\,\text{dB}$ and $30.0^\circ$ oracle bounds).
2. **Dark-side (shadow-zone) evanescent Airy tail is still omitted (`ours`):** as in standard eigenray solvers, only
   real bracketed eigenrays are traced. Beyond a fold shadow boundary (such as `case_thermocline` beyond $183\,\text{m}$,
   `test_refraction.py::test_bellhop_shadow_boundary_matches`), no diffracted shadow-side tail is synthesised; at
   $150\,\text{m}$ (just inside the $183\,\text{m}$ shadow edge at $1.5\,\text{kHz}$) the single turning ray remains
   $-3.2\,\text{dB}$ against SPARC (`confirmed`, unchanged from `D-343`).
3. **Callers that omit `frequency` (`frequency=None`, e.g. pure geometry queries):** `solve(..., frequency=None)` still
   computes exact integer `n_caustic` on every ray, while leaving spreading amplitudes at pure geometric optics capped
   by `caustic_clip / slant` (`wave_caustics = False`). Every shipped `refracted` scenario receives
   `propagation.frequency = sonar.center_frequency` from `environment.apply_to_scenario` (`python/gpusonar/environment.py`),
   so finite-frequency caustic regularisation is active by default on all shipped scenarios.
4. **All 13 shipped `refracted` scenarios move by `0.0000 dB` (`0.00e+00` relative sample difference, `confirmed`):**
   none of the 13 shipped thermocline or isovelocity-twin scenarios has a ray that passes a caustic (`max n_caustic = 0`
   across all `195,904` valid scene eigenrays) or grazes a boundary below the Airy grazing angle
   ($\sin\alpha_{\text{Airy}} \approx 0.0225$, $1.29^\circ$ at $120\,\text{kHz}$, whereas $z_s = 24\,\text{m}$ to
   $z = 0$ within $300\,\text{m}$ has grazing $\ge 4.57^\circ$). Turning both fixes on by default leaves every shipped
   scenario bit-for-bit unchanged while fixing multi-turn sound channels and near-grazing gradient ducts.

---

## 2. Worst-first before -> after results

### 2.1 SPARC wave-equation oracle (`tests/python/test_sparc_oracle.py`, `confirmed` against `sparc.exe`)

Sign convention in `test_sparc_oracle.py` (`exp(+i\omega t)`): `amp_db` $= 20\log_{10}(|A_{\text{SPARC}}| / |A_{\text{tier}}|)$
(negative means the tier is louder than SPARC), `phase_deg` $= \arg(A_{\text{SPARC}} / A_{\text{tier}})$ in degrees. All
oracle tolerances (`3.0 dB`, `30.0 deg`, `0.85` / `0.95` window correlation) are **unchanged**; both former
`xfail(strict=True)` expectations now run and pass.

| Case & arrival / metric | Before (`caustic_correction=False`) | After (`D-366` default) | Bound | Status |
| --- | --- | --- | --- | --- |
| `case_duct` ($1\,\text{kHz}$, $R = 500\,\text{m}$): 3-ray 1-surface-bounce cusp level | **`-15.93 dB`** (`caustic=[F,F,F]`) | **`-1.48 dB`** (`caustic=[T,T,T]`) | `< 3.0 dB` | **PASS** (was `xfail`) |
| `case_duct` ($1\,\text{kHz}$, $R = 500\,\text{m}$): 30 ms window peak level | **`-17.00 dB`** | **`-0.99 dB`** | — | +16.01 dB closer |
| `case_duct` ($1\,\text{kHz}$, $R = 500\,\text{m}$): 30 ms window correlation | **`0.5678`** | **`0.7847`** | — | +0.2169 higher |
| `case_channel` ($1\,\text{kHz}$, $R = 600\,\text{m}$): 3-turn path phase ($m = 2$) | **`+178.9 deg`** (`kmah=0`) | **`-1.1 deg`** (`n_caustic=2`) | `< 30.0 deg` | **PASS** (was `xfail` in `D-343`) |
| `case_duct` ($1\,\text{kHz}$, $R = 200\text{--}500\,\text{m}$): worst fitted group level | **`-15.93 dB`** (at $500\,\text{m}$) | **`-1.99 dB`** (at $200\,\text{m}$ bottom bounce) | `< 3.0 dB` | **PASS** |
| `case_duct` ($1\,\text{kHz}$, $R = 400\,\text{m}$): 1-surface-bounce grazing path level | `-1.79 dB` (corr `0.8664`) | `-0.79 dB` (corr `0.8803`) | `< 3.0 dB` | **PASS** |
| `case_duct` ($1\,\text{kHz}$, $R = 300\,\text{m}$): 1-surface-bounce path level | `-0.43 dB` (`caustic=F`) | `-0.28 dB` (`caustic=F`) | `< 3.0 dB` | **PASS** |
| `case_channel` ($1\,\text{kHz}$, $R = 500\,\text{m}$): 2-turn pair ($m = 1$) | `-6.3 deg`, `-0.33 dB` | `-6.3 deg`, `-0.32 dB` | `< 30 deg`, `< 3 dB` | **PASS** |
| `case_thermocline` ($1.5\,\text{kHz}$, $R = 50\text{--}150\,\text{m}$): window corr | `0.968` to `0.999` | `0.968` to `0.999` | `> 0.95` | **PASS** |

### 2.2 Multi-turn sound channel against Bellhop and `own_rays` ($12\,\text{kHz}$, $0.5\text{--}6\,\text{km}$, up to 6 turns)

Profile $z = [0, 40, 200]\,\text{m}$, $c = [1504, 1496, 1512]\,\text{m/s}$ (`ours`, illustrative mild sound channel),
source at $30\,\text{m}$, receivers at $z_r \in \{25, 40, 60\}\,\text{m}$, $R = 500 \dots 6000\,\text{m}$ in $100\,\text{m}$
steps, `max_order = 0`, `max_turns = 6`; unclipped arrivals matched within $5\,\mu\text{s}$ and counted as agreeing when
$|\Delta\phi| < 20^\circ$ (`test_refraction_rays.py::test_refracted_cumulative_kmah_caustic_count_and_multiturn_bellhop_phase`,
`confirmed` against `bellhop.exe` and `own_rays`):

| Caustic count $m$ | $(+j)^m$ in $\exp(+i\omega t)$ | vs Bellhop before (`kmah` 0/1) | vs Bellhop after (`n_caustic`) | vs `own_rays` before (`kmah` 0/1) | vs `own_rays` after (`n_caustic`) |
| --- | --- | --- | --- | --- | --- |
| $m = 2$ | $-1$ ($+180^\circ$) | **`0 / 120` (`0.0%`)** | **`115 / 120` (`95.8%`)** | **`0 / 141` (`0.0%`)** | **`139 / 141` (`98.6%`)** |
| $m = 3$ | $-j$ ($-90^\circ$) | **`0 / 65` (`0.0%`)** | **`62 / 65` (`95.4%`)** | **`0 / 65` (`0.0%`)** | **`64 / 65` (`98.5%`)** |
| $m = 0$ | $+1$ ($0^\circ$) | `106 / 109` (`97.2%`) | `106 / 109` (`97.2%`) | `108 / 109` (`99.1%`) | `108 / 109` (`99.1%`) |
| $m = 1$ | $+j$ ($+90^\circ$) | `130 / 134` (`97.0%`) | `130 / 134` (`97.0%`) | `133 / 134` (`99.3%`) | `133 / 134` (`99.3%`) |
| $m = 4$ | $+1$ ($0^\circ$) | `10 / 13` (`76.9%`) | `10 / 13` (`76.9%`) | `14 / 15` (`93.3%`) | `14 / 15` (`93.3%`) |
| $m = 5$ | $+j$ ($+90^\circ$) | `2 / 2` (`100.0%`) | `2 / 2` (`100.0%`) | `2 / 2` (`100.0%`) | `2 / 2` (`100.0%`) |
| **Total** | — | **`248 / 443` (`56.0%`)** | **`425 / 443` (`95.9%`)** | **`257 / 466` (`55.2%`)** | **`460 / 466` (`98.7%`)** |

### 2.3 All 13 shipped `refracted` scenarios before -> after (`caustic_correction=False` vs `True`, C++ engine)

Every shipped scenario with `fidelity: refracted` under `configs/scenarios/` was evaluated on its full-density ping-0
scene scatterers for eigenrays (`es_after` vs `es_before`) and on a 1-ping simulated record (`rec_after` vs `rec_before`):

| Shipped scenario | $f_c$ (kHz) | Iso? | Scene points | Valid eigenrays | Max `n_caustic` | Caustic flags (before -> after) | Max relative eigenray diff | Record peak-norm diff | Record $\Delta$RMS (dB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fls_120k_cross_narrow_thermocline` | 120.0 | no | 564 | 1,504 | 0 | `0 -> 0` | `0.00e+00` | `0.00e+00` | `+0.0000` |
| `fls_120k_cross_narrow_thermocline_iso` | 120.0 | yes | 564 | 1,692 | 0 | `0 -> 0` | `0.00e+00` | `0.00e+00` | `+0.0000` |
| `fls_120k_thermocline` | 120.0 | no | 564 | 1,504 | 0 | `0 -> 0` | `0.00e+00` | `0.00e+00` | `+0.0000` |
| `fls_120k_thermocline_iso` | 120.0 | yes | 564 | 1,692 | 0 | `0 -> 0` | `0.00e+00` | `0.00e+00` | `+0.0000` |
| `fls_120k_thermocline_line` | 120.0 | no | 564 | 1,504 | 0 | `0 -> 0` | `0.00e+00` | `0.00e+00` | `+0.0000` |
| `fls_120k_thermocline_mesh` | 120.0 | no | 11,568 | 34,704 | 0 | `0 -> 0` | `0.00e+00` | `0.00e+00` | `+0.0000` |
| `fls_120k_thermocline_mesh_iso` | 120.0 | yes | 11,568 | 34,704 | 0 | `0 -> 0` | `0.00e+00` | `0.00e+00` | `+0.0000` |
| `fls_120k_thermocline_obj` | 120.0 | no | 18,472 | 55,416 | 0 | `0 -> 0` | `0.00e+00` | `0.00e+00` | `+0.0000` |
| `fls_120k_thermocline_obj_iso` | 120.0 | yes | 18,472 | 55,416 | 0 | `0 -> 0` | `0.00e+00` | `0.00e+00` | `+0.0000` |
| `fls_330k_3d_thermocline` | 330.0 | no | 564 | 1,692 | 0 | `0 -> 0` | `0.00e+00` | `0.00e+00` | `+0.0000` |
| `fls_330k_3d_thermocline_iso` | 330.0 | yes | 564 | 1,692 | 0 | `0 -> 0` | `0.00e+00` | `0.00e+00` | `+0.0000` |
| `sas_auv_thermocline` | 180.0 | no | 632 | 1,896 | 0 | `0 -> 0` | `0.00e+00` | `0.00e+00` | `+0.0000` |
| `sas_auv_thermocline_iso` | 180.0 | yes | 632 | 1,896 | 0 | `0 -> 0` | `0.00e+00` | `0.00e+00` | `+0.0000` |

---

## 3. Physics and mathematical formulation

### 3.1 Fault A (`sonar-qxbw`): exact closed-form cumulative KMAH caustic count (`ours`)

In any depth-only profile $c(z) > 0$ with horizontal boundaries, an eigenray of unsigned launch grazing angle
$a \in (0, \pi/2)$ and ray parameter $p(a) = \cos a / c_s$ ($dp/da = -\sin a / c_s < 0$) covers horizontal distance

$$\Delta x(a) = \int_{z_1}^{z_2} \frac{p\,c(\zeta)}{\sqrt{1 - p^2 c(\zeta)^2}}\,d\zeta$$

across any depth segment $[z_1, z_2]$ free of turning points ($p\,c(\zeta) < 1$ on $(z_1, z_2)$). Differentiating
with respect to $a$ at fixed endpoint depths gives (`ours`):

$$\frac{\partial (\Delta x)}{\partial a} = -\frac{\sin a}{c_s} \int_{z_1}^{z_2} \frac{c(\zeta)}{\bigl(1 - p^2 c(\zeta)^2\bigr)^{3/2}}\,d\zeta < 0.$$

Because the integrand is strictly positive regardless of the sign or jumps of $dc/dz$:

1. **Strict monotonicity along non-turning segments (`ours`):** $\left.\partial X / \partial a\right|_z$ starts at $0$
   at the source, strictly decreases along every non-turning propagation leg, and is continuous across flat horizontal
   boundary reflections ($z = 0$ and $z = H$, whose depths do not depend on $a$). Thus **zero** caustics can occur
   before the first turning point (`turns == 0` $\implies$ `n_caustic == 0`).
2. **Turning-point jump and inter-turn caustic (`ours`):** at each turning depth $z_{\text{turn}}(a)$ ($p(a)\,c(z_{\text{turn}}) = 1$),
   $\lim_{z \to z_{\text{turn}}^-} \partial X / \partial a = -\infty$ and $\lim_{z \to z_{\text{turn}}^+} \partial X / \partial a = +\infty$,
   while the reflection-unfolded tube scalar

   $$j_{\text{tube}} = \left.\frac{\partial X}{\partial a}\right|_z d_0 \sin\alpha_r \, (-1)^{n_{\text{surface}} + n_{\text{bottom}}} = \left.\frac{\partial X}{\partial a}\right|_z |\sin\alpha_r|\, (-1)^{\text{turns}}$$

   is continuous across every turning point (`PHYSICS_NOTES.md` Sec. 47.10, `ours`). Between any two consecutive turning
   points $\text{turn}_k$ and $\text{turn}_{k+1}$ (even with flat boundary reflections in between),
   $\left.\partial X / \partial a\right|_z$ decreases continuously and strictly from $+\infty$ to $-\infty$, crossing
   zero **exact once**.
3. **Closed-form integer KMAH index (`ours`):** after $T = \text{turns} \ge 1$ turning points, the ray has passed
   $T - 1$ inter-turn caustics, plus one post-turn caustic if and only if $\left.\partial X / \partial a\right|_{\text{end}} < 0$
   (equivalently $j_{\text{tube}} > 0$ for odd $T$ and $j_{\text{tube}} < 0$ for even $T$):

   $$n_{\text{caustic}} = \begin{cases} 0, & T = 0, \\ (T - 1) + \mathbb{I}\bigl[(T \bmod 2 = 1 \land j_{\text{tube}} > 0) \lor (T \bmod 2 = 0 \land j_{\text{tube}} < 0)\bigr], & T \ge 1. \end{cases}$$

   Each caustic passage contributes $-\pi/2$ in $\exp(-i\omega t)$ (`via secondary`: Kravtsov 1964; Jensen et al. 2011
   Ch. 3), which conjugates to $(+j)^{n_{\text{caustic}} \bmod 4}$ in the suite's $\exp(+i\omega t)$ convention
   ($(-j)^{n_{\text{caustic}} \bmod 4}$ under `legacy_d36`).

### 3.2 Fault B (`sonar-ljvs`): near-grazing gradient-duct $A_3$ Pearcey cusp and $A_2$ Airy fold regularisation

In a surface duct of positive gradient $c(z) = c_0 + g z$ ($g > 0$, pressure-release surface $z = 0$, $c_s = c(z_s)$),
rays are circular arcs centered at $z_c = -c_0 / g$ of radius $R_c(\alpha_s) = c_s / (g\cos\alpha_s)$. Across horizontal
launch $\alpha_s \in (-\alpha_{\max}, +\alpha_{\max})$ (+ down), three contiguous 1-surface-bounce ray branches connect
into a single smooth wavefront sheet (`ours`):

- $\alpha_s = -a < 0$ (upward launch -> surface $z = 0$ -> bottom turn -> $z_r$, `turns = 1`, `n_caustic = 0`),
- $0 < \alpha_s < \alpha_{\text{fold}}(R)$ (downward launch -> bottom turn 1 -> surface $z = 0$ -> bottom turn 2 -> $z_r$, `turns = 2`, `n_caustic = 1`),
- $\alpha_s > \alpha_{\text{fold}}(R)$ (downward launch -> bottom turn 1 -> surface $z = 0$ -> $z_r$ before turn 2, `turns = 1`, `n_caustic = 0`).

At horizontal launch $\alpha_s = 0$, the ray turns at $z_s$, reaches the surface at grazing sine
$\gamma_0 = \sqrt{1 - (c_0 / c_s)^2}$, and returns to $z_r = z_s$ at horizontal range

$$R_0 = \frac{2 c_s \gamma_0}{g}, \qquad \gamma_0 = \sqrt{1 - \frac{c_0^2}{c_s^2}},$$

where both $\partial X / \partial \alpha_s = 0$ and $\partial^2 X / \partial \alpha_s^2 = 0$ while
$\partial^3 X / \partial \alpha_s^3 \ne 0$: $(R_0, z_s)$ is an exact **Arnol'd $A_3$ Pearcey cusp caustic** (`ours`
derivation; catastrophe classification `via secondary`: Berry & Upstill 1980, Ludwig 1966).

For `case_duct` ($c_0 = 1500\,\text{m/s}$, $g = 0.5\,\text{s}^{-1}$, $z_s = z_r = 10\,\text{m} \implies c_s = 1505\,\text{m/s}$,
$\gamma_0 = 0.081515$):

- Analytic cusp tip: **$R_0 = 490.306\,\text{m}$** at $z = 10\,\text{m}$ (`ours`).
- At $R = 500\,\text{m}$ ($\Delta R = +9.694\,\text{m}$, $f_c = 1000\,\text{Hz}$, $\lambda \approx 1.50\,\text{m}$),
  the two fold sheets emanating from $(R_0, 10\,\text{m})$ sit only $\pm 7.0\,\text{cm}$ ($0.047\,\lambda$) from the
  receiver. Three 1-surface-bounce eigenrays coalesce within $\Delta t = 0.4227\,\mu\text{s}$
  ($\Delta\phi = \omega\Delta t = 0.00264\,\text{rad} \ll 1$):
  1. $\alpha_s = -0.9324^\circ$, `turns = 1`, `n_caustic = 0`, $|A_{\text{GO}}| = 1.069 \times 10^{-2}$ ($5.34 / R$, $< 10 / R \implies$ `caustic = False`),
  2. $\alpha_s = +0.0914^\circ$, `turns = 2`, `n_caustic = 1`, $|A_{\text{GO}}| = 1.471 \times 10^{-2}$ ($7.36 / R$, $< 10 / R \implies$ `caustic = False`),
  3. $\alpha_s = +0.9324^\circ$, `turns = 1`, `n_caustic = 0`, $|A_{\text{GO}}| = 1.035 \times 10^{-2}$ ($5.17 / R$, $< 10 / R \implies$ `caustic = False`).
- Summing those three unregularised geometric-optics rays coherently gives $|A_{\text{GO,sum}}| = 2.4918 \times 10^{-2}$
  ($12.46 / R$), whereas `SPARC` gives $|A_{\text{SPARC}}| = 3.9808 \times 10^{-3}$ at phase $-157.2^\circ$
  (matching the analytic Pearcey cusp phase $-\pi + \pi/8 = -157.5^\circ$ to $0.3^\circ$!), a **`-15.93 dB`** error.

To regularise both 3-ray cusps ($A_3$) and 2-ray folds ($A_2$) without free tuning parameters while converging smoothly
to geometric optics away from the caustic, `refraction.solve` applies 4th-order quadrature catastrophe envelopes
whenever `frequency > 0` and `!prof.isovelocity` (`ours`, matching canonical wave-integral asymptotics `via secondary`:
Ludwig 1966; Kravtsov 1964; Berry & Upstill 1980; Brekhovskikh & Lysanov 2003 Sec. 2.4; Jensen et al. 2011 Ch. 3):

1. **3-ray $A_3$ Pearcey cusp triplet** (three rays at the same field point and `(n_surface, n_bottom)` sorted by
   launch angle $a_0 < a_1 < a_2$ with $n_{c,0} = n_{c,2}$, $|n_{c,1} - n_{c,0}| = 1$, $|a_2 - a_0| < 0.35\,\text{rad}$):
   with $\Delta\phi = \omega\,\bigl|t_1 - \tfrac{1}{2}(t_0 + t_2)\bigr|$, near the cusp $|A_{\text{GO}}| \propto (\Delta\phi)^{-1/4}$
   while the canonical Pearcey integral $P(0, 0) = \tfrac{1}{2}\Gamma(1/4) = 2\Gamma(5/4)$ stays finite; matching the
   exact $\Delta\phi \to 0^+$ limit $|A_{\text{cusp}}| / |A_{\text{GO,triplet}}| = (\Delta\phi / \phi_{A3})^{1/4}$ and
   the $\Delta\phi \gg \phi_{A3}$ limit $S \to 1$ yields

   $$S_{A3}(\Delta\phi) = \left(\frac{\Delta\phi^4}{\Delta\phi^4 + \phi_{A3}^4}\right)^{1/16}, \qquad \phi_{A3} = \frac{9\pi^2}{64\,\Gamma(5/4)^4} \approx 2.0562596147,$$

   flagging all three rays `caustic = True` when $\Delta\phi \le \phi_{A3}$.
2. **2-ray $A_2$ Airy fold pair** (two remaining rays at the same field point and `(n_surface, n_bottom)` with
   $|n_{c,1} - n_{c,0}| = 1$, $|a_1 - a_0| < 0.35\,\text{rad}$, and consistent arrival hemisphere): with
   $\Delta\phi = \omega |t_1 - t_0|$ and Airy argument $\xi = (\tfrac{3}{4}\Delta\phi)^{2/3}$ (`via secondary`:
   Brekhovskikh & Lysanov 2003 Sec. 2.4; Ludwig 1966), matching the fold peak $\operatorname{Ai}(0) = [3^{2/3}\Gamma(2/3)]^{-1}$
   as $\xi \to 0^+$ and $S \to 1$ for $\xi \gg \xi_{A2}$ yields

   $$S_{A2}(\xi) = \left(\frac{\xi^4}{\xi^4 + \xi_{A2}^4}\right)^{1/16}, \qquad \xi_{A2} = \frac{1}{\bigl(2\pi\operatorname{Ai}(0)^2\bigr)^2} \approx 1.5943716959,$$

   flagging both rays `caustic = True` when $\xi \le \xi_{A2}$.
3. **Pre-cusp single-ray grazing boundary floor** (for a boundary-reflected ray `n_surface + n_bottom > 0` not already
   in a multiplet, on the $R < R_0$ side of a boundary cusp where only 1 real root exists and $q_{\text{GO}} = |\partial X/\partial a|\,|\sin\alpha_r| \to 0$
   as $R \to R_0^-$): when both $|\sin a_s|$ and $|\sin\alpha_r|$ lie below the Airy turning grazing scale
   $\sin\alpha_{\text{Airy}} = (4 g_{\text{loc}} / \omega)^{1/3}$ while the boundary grazing sine satisfies
   $\gamma_{\text{bnd}} > \sin\alpha_{\text{Airy}}$ ($g_{\text{loc}} = \max(|g(z_s)|, |g(z_r)|)$), the vertical tube
   width is floored in 4th-order quadrature by the cusp-tip Pearcey tube width (`ours`):

   $$q_{\text{eff}} = \bigl(q_{\text{GO}}^4 + q_{\text{Pearcey}}^4\bigr)^{1/4}, \qquad q_{\text{Pearcey}} = \frac{\pi}{2\,\Gamma(5/4)^2}\,\frac{c_s}{\sqrt{4\,\omega\,g_{\text{loc}}\,\gamma_{\text{bnd}}}},$$

   flagging `caustic = True` when $q_{\text{GO}} \le q_{\text{Pearcey}}$. Finally, `caustic_clip / slant` is applied as
   an outer safety cap on all rays.

---

## 4. Python vs C++ engine parity (`confirmed`)

`libs/sim/src/refraction.cpp` (compiled with `-ffp-contract=off`) and `python/gpusonar/sim/refraction.py` execute the
identical IEEE-754 `libm` operations in the identical order:

| Test case (`solve_on("numpy", ...)` vs `solve_on("cpp", ...)`) | Rays | Integer & boolean fields (`n_caustic`, `caustic`, `kmah`, `turns`, bounces) | Max $|\Delta t|$ (s) | Max relative $|\Delta A| / A$ |
| --- | --- | --- | --- | --- |
| `gradient_duct_cusp` ($1\,\text{kHz}$, $R = 200\text{--}600\,\text{m}$, 50 pts) | 278 | **100% identical** (`54` flagged `caustic`) | `0.000e+00` | `0.000e+00` |
| `sound_channel_folds` ($1\,\text{kHz}$, $R = 200\text{--}1200\,\text{m}$, 40 pts, $m \le 6$) | 194 | **100% identical** (`51` flagged `caustic`) | `0.000e+00` | `0.000e+00` |
| `mild_40m_channel` ($12\,\text{kHz}$, $R = 0.5\text{--}6\,\text{km}$, 168 pts, $m \le 5$) | 777 | **100% identical** | `0.000e+00` | `0.000e+00` |
| All 5 `test_refraction_cpp.py` benchmark suites (`600` pts each) | 6,419 | **100% identical** | `< 3.4e-16` | `0.000e+00` |

---

## 5. Verification & files changed

- **Core solver & bindings:**
  - `libs/sim/include/sonar/sim/refraction.hpp` (`Profile::isovelocity()`, `Solution::n_caustic`, `frequency` parameter on `solve`)
  - `libs/sim/src/refraction.cpp` (closed-form `n_caustic` and $A_3$/$A_2$/pre-cusp wave regularisation)
  - `python/bindings/bind_simcpp.cpp` (`sim_refracted_solve` `frequency` argument and `n_caustic` array)
  - `python/gpusonar/sim/refraction.py` (`solve`, `solve_on`, and `RefractedProvider(..., caustic_correction=True)`)
- **Tests & example:**
  - `tests/python/test_sparc_oracle.py` (`frequency=fc` in `case_refracted`; removed `@pytest.mark.xfail(strict=True)` on `test_refracted_tier_level_near_grazing_in_the_duct`)
  - `tests/python/test_refraction_rays.py` (`test_refracted_cumulative_kmah_caustic_count_and_multiturn_bellhop_phase` and `test_refracted_gradient_duct_cusp_regularization_and_cpp_numpy_parity`)
  - `tests/python/test_refraction_cpp.py` (`n_caustic` parity + `test_solve_with_frequency_caustic_regularization_is_equal_on_both_engines`)
  - `tests/cpp/test_sim_paths.cpp` (`Refraction.CumulativeKmahCausticCountAndDuctCuspRegularization`)
  - `examples/refracted_caustics_and_ducts.py` (runnable demonstration of $m = 0, 1, 2, 3$ KMAH phase shifts and $1\,\text{kHz}$ gradient-duct cusp regularisation on both engines)
