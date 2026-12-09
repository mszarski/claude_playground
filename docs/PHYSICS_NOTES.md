# Physics notes: the Sonar Simulation Toolset (SST) as a reference design

Milestone 12 ("realistic propagation and reverberation") reading notes.

Source read in full: R. P. Goddard, "The Sonar Simulation Toolset, Release 4.6:
Science, Mathematics, and Algorithms", APL-UW TR 0702, Oct 2008 (approved for
public release). File: `docs/refs/APLUW_TR_0702.pdf`.

Conventions used in these notes

- "Sec. X, p. N" = TR 0702 section and *printed* page. PDF page = printed page + 10.
- "(n)" = TR 0702 equation number. Equations are transcribed in plain text and
  were checked against the PDF pages where the text extraction was garbled.
- **[TR]** = stated by TR 0702. **[GK]** = general knowledge, *not* from a
  document read for these notes; anything marked "from memory, verify before
  use" must be checked against the primary source before it is coded.
  **[OURS]** = our own inference or design suggestion, not SST's.
- TR 9407 (APL-UW High-Frequency Ocean Environmental Acoustic Models Handbook,
  cited by TR 0702 as [APL Models 1994]) was **not available**. Nothing in
  these notes is taken from it.

---

## 1. How SST is organised

### 1.1 What SST is (Sec. 1.1-1.2, p. 1-3; Sec. 2, p. 6-10)

SST produces sampled multi-channel sound "as heard" by a sonar receiver; it
does not make plots or predict performance. Four signal components (Sec. 2.1,
p. 6): discrete sources (one-way), diffuse noise, discrete scatterers (target
echoes), and reverberation. It is non-real-time, bistatic/multistatic,
broadband, multi-channel (a channel is one element *or* one formed beam), and
ray-based ("useful as low as a few kHz in shallow water", p. 2; its environment
models are best above 10 kHz, p. 7).

### 1.2 Objects (Fig. 1, p. 8; Sec. 2.4, p. 9-10)

| Object | Holds | TR ref |
|---|---|---|
| `Ocean` | depth D(x,y), sound speed c(z), volume attenuation A(f), `surface` and `bottom` `Boundary` objects, list of `ReverbLayer` volume layers | Sec. 6 |
| `EigenrayModel` (+ CASS/GSM subclasses) | maps (rR, rS) to a list of eigenrays; owns the `doTimeSpread` switch | Sec. 5 |
| `Source` | trajectory, list of beams (one per channel), transmitted `Signal` | Sec. 7 |
| `Sonar` (receiver) | trajectory, list of beams (one per channel); output signal | Sec. 7 |
| `Target` | trajectory + highlights (point scatterers moving as a group) | Sec. 9.2 |
| `DirectSignal` / `DirectSpectrum` | one-way source -> receiver sound | Sec. 8 |
| `TargetEcho` | source -> target -> receiver sound | Sec. 9.1 |
| `BBBScatFun`, `BBBDirectionalScat` + `ReverbSignal` | scattering-function reverberation | Sec. 11.3 |
| `DirectionalDopplerDensity` + `DDReverbSignal` | DDD reverberation (new in 4.6) | Sec. 11.2 |
| `BroadbandNoise`, `KNoise`, `HarmonicFamily`, `ModulatedTone` | signal generators | Sec. 4.6 |
| `SumSignal` | adds components into the final ping | Table 1, p. 23 |

An active transmitter is just a `Source`; monostatic = source and sonar share
one trajectory (Sec. 7, p. 49). A target is "a group of receivers and a group
of transmitters back to back" (Sec. 9.1, p. 58).

### 1.3 Data-flow ("pull") architecture (Sec. 4.3-4.4, p. 19-25)

Every time series is a data-flow object in one of four hierarchies: `Signal`
(time), `Spectrum` (frequency, time), `ScatFun` and `DopplerDensity` (Doppler,
frequency, time). Objects are sources/sinks of blocks; a `CopySignal src dst`
command loops `readBlock`/`writeBlock`. Read requests propagate upstream to leaf
objects, results flow downstream. Output is produced **in time order**
("streamable", p. 3), which drives several algorithm choices in Sec. 11.

A ping is assembled as (Sec. 2.4, p. 9-10; Sec. 3, p. 11):

```
ping = SumSignal( DirectSignal(source_i -> sonar)      for each discrete source
                , TargetEcho(source, target_j, sonar)  for each target
                , ReverbSignal(ScatFun, source signal) for each transmitter
                , Gaussian noise with a given PSD      (ambient / self / electronic)
                , any external signal file )
```

### 1.4 Units and frames (Sec. 2.5, p. 10-11)

- Pressure in micro-Pascal; intensity in uPa^2 or dB re uPa^2; angles in
  degrees; everything else MKS.
- Earth frame: (North, East, **Down**), origin at an arbitrary point on the sea
  surface; z = depth, positive down. Earth curvature ignored.
- Platform frame: (Forward, Starboard, Below) about an arbitrary platform
  origin; beam patterns, element offsets and highlights live here.
- Frame mapping (43), p. 50: `r' = M_X(t) (r - r_X(t))`, `S' = M_X(t) S`.
  Trajectories are lists of `Snapshot`s (position, velocity, orientation,
  rotation rate), cubic-interpolated; orientations are quaternions (Sec. 7.1).
- Source signals are pressure "reduced to one meter", units uPa-m; propagation
  loss factor L_p has units 1/m; received signal is uPa (Sec. 5.1, p. 36;
  Sec. 11.2.3, p. 82).
- Signal levels: `ModulatedTone` amplitude `A = 10^(level/20)` (30), p. 33.
- Volume attenuation is entered as a **negative** number in dB/km (example
  `-2.1`, p. 44); in (38) `alpha(f) <= 0` per metre.
- Doppler is a **ratio**: Gamma = received frequency / transmitted frequency
  (Sec. 4.2.2, p. 18). Gamma > 1 is time compression.

### 1.5 Signal representations and transform conventions (Sec. 4.1-4.2, p. 13-18)

Real samples: `x_c(t_n) = x_c(t0 + n h)` (1), with `h < 1/(2 Fmax)` (2).

Complex envelope about centre frequency F, bandwidth W (4)-(6), p. 14-15:

```
x(t)  = sqrt(2) Re{ x~(t) exp(+2 pi i F t) }          (4)
x~(t) = sqrt(2) [ x(t) exp(-2 pi i F t) ]_LP          (5)   LP = ideal low-pass, +-W/2
h <= 1/W                                              (6)
```

sqrt(2) makes `Av{|x~|^2} = Av{x^2}` (power-preserving). Rule of thumb: use
complex envelopes when bandwidth / max frequency < ~25 % (p. 15). Time
convention is exp(+2 pi i f t): a delay tau is the phase factor
exp(-2 pi i f tau) (see (55)).

Windowed frequency domain (short-time Fourier form), update times
`t_u = t0 + u Delta` (8):

```
X_c(f,t_u) = Int w(t - t_u) x_c(t) exp(-2 pi i f (t - t_u)) dt        (7)   units uPa-s
x_c(t)     = Sum_u w'(t - t_u) Int X_c(f,t_u) exp(+2 pi i f (t - t_u)) df   (9)
Sum_u w'(t - t_u) w(t - t_u) = 1                                      (11)
```

Typical: Hann pre-window, rectangular post-window (p. 16).

Time-dependent cross power spectral density (12), p. 17, units uPa^2/Hz:

```
P_cc'(f,t_u) = E{ X_c(f,t_u) X_c'*(f,t_u) } / Int |w(tau)|^2 dtau
```

Scattering function `Z_rr's(T, Gamma, f)`: matrix-valued (receiver channels
r, r') function of two-way time T, Doppler ratio Gamma, frequency f, per source
channel s; a generalised intensity impulse response. A Doppler density
`Q_rs(T, Gamma, f)` is a random realisation whose second moment is Z (13),
p. 18: `Z_rr's = E{Q_rs Q_r's*} / h` (h = time step of the Doppler density).

Window classes (Table 5, p. 34; (31) p. 35), x in [0,1] across the taper:
Cosine `cos(pi x/2)` and Mitchell-McPherson satisfy the squared sum rule (26);
Hann `cos^2(pi x/2)` and Linear `1 - x` satisfy the linear sum rule (11);
also Rectangular and Taylor.

---

## 2. Eigenray models

### 2.1 What an eigenray carries (Sec. 5.1, p. 36)

For end points rS (source) and rR (receiver), eigenray p gives:

| Symbol | Meaning |
|---|---|
| `T_p(rR, rS)` | travel time; **frequency independent** (non-dispersive ocean; small violations go into the phase of L_p, p. 37) |
| `L_p(f, rR, rS)` | complex pressure loss factor, units 1/m: spreading x boundary reflection x absorption; ratio of pressure at rR to source pressure reduced to 1 m |
| `S_Sp = grad_S T_p` | slowness vector at the source; magnitude 1/c(source); direction **opposite** to propagation at the source |
| `S_Rp = grad_R T_p` | slowness vector at the receiver; magnitude 1/c(receiver); direction **along** propagation at the receiver |

No gradients of L_p are provided: loss is assumed constant across an array or
target; big arrays/targets must be split into groups with their own eigenrays
(Sec. 5.2, p. 37).

Local expansion of delay about the end points (32), p. 36, with offsets rho:

```
T_p(rR + rhoR, rS + rhoS) = T_p + S_Rp . rhoR + S_Sp . rhoS + ...        (32)
```

Spherical-wavefront correction replacing each dot product (33), p. 37:

```
tau_p(S, rho) = S . rho + ( |S|^2 |rho|^2 - (S . rho)^2 ) / (2 T_p)      (33)
```

Good for straight-line propagation and horizontal curvature; "less trustworthy
for vertical curvature in the presence of ray bending".

Eigenray as a linear operator (34)-(35), p. 38: the field near rR is the sum
over p of the source field delayed by T_p and convolved with
`l_p(tau) = Int L_p(f) exp(2 pi i f tau) df`, sharply peaked because L_p varies
slowly with f.

### 2.2 Straight-line (isovelocity, flat bottom) model: `EigenrayModel` (Sec. 5.4, p. 38-40)

Valid only for constant c and constant depth D. Method of images. With S_p
surface bounces and B_p bottom bounces, z down, zR receiver depth:

```
R_p = rR - rS - 2 |S_p - B_p| zR z^  +/-  2 B_p D z^                      (36)
      (+ if the bounce nearest the source is the bottom, - if the surface)
T_p = |R_p| / c                                                          (37)
L_p(f) = (1/R_p) exp(alpha(f) R_p) Prod_b beta(s_p, f, r_pb)             (38)
```

- For each nonzero B_p there are four images: S_p = B_p - 1, S_p = B_p + 1,
  and two with S_p = B_p (p. 39). (The pure surface path B_p = 0, S_p = 1 and
  the direct path are the remaining ones; the TR does not say how many orders
  are kept.)
- `s_p` = sine of the grazing angle; `beta` = boundary reflection coefficient
  (Sec. 6.4.1); `alpha(f) <= 0` = absorption per metre.
- Bounce locations (for location-dependent bottoms) (39)-(40), p. 39-40:
  `r_pb = (1 - w_pb) rS + w_pb rR` horizontally, depth 0 or D;
  `w_pb = (zS + b D)/|Z_p|` if bounce 0 is a surface bounce,
  `w_pb = (D - zS + b D)/|Z_p|` if bounce 0 is a bottom bounce, b = 0,1,...
  from the source, `Z_p = R_p . z^`. Bounces alternate.
- Slowness vectors (41): `S_Rp = R_p/(c R_p)`, `S_Sp = -R_p/(c R_p)`, with the
  vertical component of S_Rp sign-reversed when S_p + B_p is odd.

[OURS] (36) as printed needs care: the first image term is written with
`|S_p - B_p| zR`. Re-derive the image depths independently and use (36) only as
a cross-check; the four-image bookkeeping is what matters.

### 2.3 CASS/GRAB (Sec. 5.5, p. 40-41)

GRAB (Gaussian Ray Bundle, Weinberg & Keenan 1996) inside CASS: c may vary in
3-D, bathymetry and bottom type vary with horizontal position, bottom
reflection follows local slope. SST runs CASS as a sub-process
(`CASSEigenrayRun`, recommended) or reads pre-computed files
(`CASSEigenrayModel`, discouraged for consistency reasons). SST passes CASS
the sound speed table and **tables of reflection coefficient in dB versus
grazing angle and frequency, built from `TotalForwardAmp`; phase is dropped**
(Sec. 6.4.1, p. 46; "This needs to be fixed soon"). SST cannot yet specify
horizontally varying sound speed (Sec. 6.2, p. 44).

Heterogeneous bottoms, two options (p. 41): (a) pass each bottom type to CASS
as a separate "environment" (hard limit on count, slow); (b) run CASS with one
location-independent `cassBottom`, then SST multiplies each eigenray amplitude
by (actual reflection coefficient)/(coefficient CASS used) at each bounce. (b)
needs bounce locations and angles, obtained with CASS's "SEPES" variant of
GRAB. CASS prunes weak eigenrays, so choose a hard (low-loss) `cassBottom`.

### 2.4 GSM (Sec. 5.6, p. 41-42)

Generic Sonar Model: range-independent, c(z) only; five eigenray models, of
which MULTIP and FAME are recommended. No longer supported by NUWC.

### 2.5 Interpolation and ray identity (Sec. 5.7, p. 42-43)

Delay, loss and slowness must be **continuous** in the end points; delay
continuity matters most because dT/dt is the Doppler shift. Trivial for the
image model (identity = number and order of bounces). For tabulated eigenrays
SST must match eigenrays at neighbouring grid points before interpolating.
CASS/GSM give a *signature* (numbers of surface bounces, bottom bounces, upper
vertexes, lower vertexes), which is **not unique** (zero or several eigenrays
can share a signature, and the count changes from point to point). SST assigns
ray identities with "a complex set of heuristics that take into account the
closeness of the attributes (especially delay) of one eigenray to a simple
extrapolation of the attributes of an adjacent eigenray". The heuristics are
not given. The interpolation scheme itself (order, variables) is not given.

### 2.6 Frequency dependence

- T_p independent of f. L_p(f) "varies slowly with frequency" (p. 38) and is
  realised as a short FIR filter per eigenray.
- Frequency enters through absorption alpha(f), boundary coefficients
  beta(s, f, r), beam patterns B(f, S'), scattering strength S_l(f, ...).
- Doppler does not shift the frequency at which L_p and B are evaluated
  (Sec. 8.2, p. 55-56, stated for `DirectSpectrum`).

### 2.7 Coherent vs total reflection (Sec. 6.4.1, p. 45-46)

Each `Boundary` provides two complex functions of (sin grazing angle,
frequency, position):

- `CoherentForwardAmp`: used for one-way propagation and target echoes;
  forward-scattered energy is treated as lost.
- `TotalForwardAmp`: used for reverberation legs; forward-scattered energy is
  treated as specularly reflected.

The TR calls this "flawed" (total too large, coherent too small for many
purposes) and offers time spreading (Sec. 12; our 3.6) as the fix. In practice
`CoherentForwardAmp` is only used by the straight-line model; CASS/GSM runs
always get `TotalForwardAmp`.

---

## 3. Time-series synthesis

### 3.1 One-way chain (Sec. 8, p. 53-55)

Combining source (46), eigenray (34), and receiver (44) transformations gives,
per eigenray p, source channel s, receiver channel r (47)-(52), p. 54:

```
x_sp(t) = x_s( t - T_p - tau_p(M_S S_Sp, r_s') )                      (47)  delay
x_p(t)  = Sum_s  FIR[ B_s(f, M_S S_Sp) ] * x_sp                       (48)  source beam filter
y_p(t)  =        FIR[ L_p(f) ]           * x_p                        (49)  eigenray loss filter
x_rp(t) =        FIR[ B_r(f, M_R S_Rp) ] * y_p                        (50)  receiver beam filter
y_rp(t) = x_rp( t - tau_p(M_R S_Rp, r_r') )                           (51)  channel offset delay
y_r(t)  = Sum_p y_rp(t)                                               (52)
```

Three filters and three delays per path, all slowly time-varying because the
platforms move. `DirectSignal` builds, per path, two `VarDelay` objects
sandwiching three `VarFirFilter` objects, summed over paths (Sec. 8.1, p. 54).
Array channels: each channel has a beam pattern `B_c(f, S')`, a phase-centre
offset `r_c'`, and an offset delay from (33) (Sec. 7.2, p. 50-51). Element
level and beam level use the same machinery. Beam classes: Table 7, p. 52
(omni, cone, dipole, line, Dolph-Chebyshev line, piston, rectangular piston,
stick, element-sum, tabulated, product/sum/rotated/weighted).

`DirectSpectrum` (53), p. 55 does the three filters in the windowed frequency
domain; requires the STFT window to be long compared with the filters (54) and
cannot apply receiver channel offsets. "Used heavily in a passive-sonar
application several years ago, and (to my knowledge) has not been used since."

### 3.2 Variable delay: `VarDelay` (Sec. 4.5.1, p. 26-28)

Ideal: `y_c(t) = x_c(t - T_c(t))` (14). Two interpolations:

1. Delay T_c(t), sampled slowly ("a few samples per second or less"), is
   **linearly** interpolated to output sample times.
2. Input signal is interpolated with a **Hann-windowed sinc** of M taps:

```
y_c(t) = Sum_{k=-M/2}^{M/2-1} d( (t - t_n')/h + k ) x_c(t_n' - k h)        (15)
n'     = floor( (t - t0)/h )                                              (16)
d(z)   = cos^2(pi z / M) * sin(pi z)/(pi z),   -M/2 <= z <= M/2           (17)
```

   M - 1 is the "order". For order <= 3 (M <= 4) polynomial interpolation is
   used instead. Coefficients are tabulated on a grid L times finer than the
   sample grid, default L = 512, nearest-entry lookup (18). (As printed, (18)
   reads `d(z) ~ d( floor(z/L + 1/2) L )`, which looks like a typo for
   `floor(z L + 1/2)/L`.)

Accuracy statements: transition width of an M-sample Hann window is about
`2.5/(M h)`; if the signal occupies a fraction a of the Nyquist band, require

```
M >= 2.5 / (1 - a)                                                        (19)
```

e.g. 80 % occupancy needs M >= 13. Default order is 5, "appropriate for no
more than 50 % band coverage". No numerical error figures are given.

Doppler/time dilation is **not a separate step**: it arises from the
time-varying delay. This is why `TargetEcho` works for arbitrarily long signals
(p. 63). For complex envelopes the carrier phase rotation has to accompany the
delay; the TR shows this explicitly only for reverberation, (108)/(114).

### 3.3 Variable FIR filters (Sec. 4.5.2, p. 28-29)

```
y_c(t)     = Int h_c(tau, t) x_c(t - tau) dtau                              (20)
h_c(tau,t) = w(tau) Int_{F-1/(2h)}^{F+1/(2h)} H_c(f,t) exp(2 pi i f tau) df (22)
```

Window method with a Hann window. Requires H_c to change negligibly in t over
the filter length and to be smooth in f on the scale 1/(filter length).
Coefficients are linearly interpolated in t. Direct convolution for short
filters, FFT for longer; break-even 48 taps (`firFourierCutoff`). Filter
lengths are not specified.

### 3.4 First-order ("simple") model and Doppler (Sec. 8.3, p. 56-58)

Not what SST's classes do, but it is the theoretical base of the reverberation
section and is very close to **our** synthesiser. With
`H_rps(f) = exp(-2 pi i f tau_p(M_R S_Rp, r_r')) B_r(f, M_R S_Rp) L_p(f)
B_s(f, M_S S_Sp) exp(-2 pi i f tau_p(M_S S_Sp, r_s'))` (58):

```
emission time:  t' = t - T_p( R_R(t), R_S(t') )           (59)   implicit, no closed form
Gamma_p = 1 - dT_p/dt = (1 - V_R . S_Rp) / (1 + V_S . S_Sp)                (63)
y_r(t)  = Sum_p Sum_s Int dtau h_rps(tau) x_s( Gamma_p [ t - T_p - tau ] ) (64)
```

A spectral line at f_S is received at `f_R = Gamma_p f_S`. The linearisation is
about a base time at the start of a *short* transmit signal.

### 3.5 Two legs and a scatterer (Sec. 9.1, p. 58-59; Sec. 9.3, p. 61-63)

`TargetEcho` is built from `DirectSignal` objects: source -> target highlights,
target transformation, target -> receiver. Cost scales roughly as
`N_r N_p + N_q N_s` (p. 63).

The "simple" pair-sum form (65)-(70), with p = receive-leg eigenray, q =
transmit-leg eigenray, A_T = complex scattering amplitude of highlight T:

```
H_rpTqs(f) = exp(-2 pi i f tau_p(M_R S_Rp, r_r')) B_r(f, M_R S_Rp) L_p(f)
             * A_T(f, S_Tp, S_Tq)
             * L_q(f) Sum_s B_s(f, M_S S_Sq) exp(-2 pi i f tau_q(M_S S_Sq, r_s'))   (70)
y_rT(t)    = Sum_pq Sum_s Int dtau h_rpTqs(tau) x_s( Gamma_pTq [ t - T_p - T_q - tau ] )  (66)
Gamma_pTq  = [ (1 - V_R . S_Rp)/(1 + V_S . S_Sq) ] * [ (1 - V_T . S_Tq)/(1 + V_T . S_Tp) ]  (68)
retarded times:  t''' = t0 - T_p(R_R(t0), R_T(t'''));  t'' = t''' - T_q(R_T(t'''), R_S(t''))  (67)
```

Cost scales as `N_r N_p N_q N_s` filters. The TR notes the linear-Doppler
approximation is "appropriate only for short signals".

### 3.6 Time spreading of boundary-bounce paths (Sec. 12, p. 93-104; Sec. 5.3, p. 38)

Motivation: specular `DirectSignal` paths are fully coherent, reverberation is
fully incoherent; "Both SST's coherent forward reflection model and SST's
reverberation model are inaccurate for near-specular forward scattering"
(p. 99). Processing gain for bounce paths was too optimistic (p. 4).

Algorithm when `doTimeSpread` is true (default) (Sec. 12.4, p. 99-100):

1. For each surface/bottom bounce, split the *total* forward reflection
   coefficient into coherent and incoherent parts "as outlined in Sec. II-6 of
   [TR 9407]". **Formula not in TR 0702.**
2. Coherent part: deterministic, as 3.1, with the split's frequency dependence.
3. Incoherent part: passed through a **stochastic FIR filter**. Tap variances
   follow an "intensity impulse response" computed "as outlined in Sec. II.7a
   of [TR 9407]". **Formula not in TR 0702.** Taps are complex Gaussian.
4. Taps evolve slowly in time: white Gaussian noise through an **AR(1)**
   filter, time scale set by the frequency-spreading width "computed as in
   Sec. II.8 of [TR 9407]". **Formula not in TR 0702.**
5. Stochastic filter is convolved with the deterministic eigenray filter;
   coherent and incoherent filters are summed and used as the path filter.
6. The near-specular part of the reverberation is **removed** from the
   scattering function to avoid double counting (p. 95, 99). How "near
   specular" is delimited is not stated.

Angle spreading is not implemented ("not yet", p. 93).

Control parameters on `Boundary` (p. 100-101); computed from wind speed by
`McDanielSurface` only, user-set (default 0 = no spreading) elsewhere:

| Parameter | Role as stated in TR 0702 |
|---|---|
| `rmsHeight` | coherent/incoherent split. Compare with wavelength / sin(grazing angle): larger -> mostly incoherent, smaller -> mostly coherent. |
| `meanSquareSlope` | decay time of the incoherent tail. Rule of thumb: spreading time ~ mss x (half the total one-way travel time) for a mid-path bounce; ~ mss x (twice the travel time of the shorter leg) for a bounce near one end. |
| `rmsVerticalSpeed` | Doppler spread from surface motion. Second component from motion of the reflection point: (speed of that motion) x sqrt(mss). Total RMS vertical speed = root-sum-square. Doppler spread = f x total RMS vertical speed / (c x sin(grazing angle)). |

[OURS, implemented] `sim/timespread.py` implements this section with open substitutes for
the three TR 9407 items; see `DECISIONS.md` D-62 and `RESULTS.md`.

[OURS] The last formula is transcribed as stated (p. 101); dividing by
sin(grazing angle) is unexpected (a vertically moving reflector normally gives
a shift proportional to sin(grazing)). Treat as unverified until TR 9407 II.8
is in hand.

### 3.7 Sampling / basebanding summary

- Real or complex-envelope sampling at the user's rate; `ResampleSignal`
  converts (windowed finite filters; equations "not yet incorporated", p. 28).
- Signal should occupy <= 50 % of Nyquist at default order 5, <= 80 % at
  order 13 (19).
- Complex-envelope reverberation with different source/receive centre
  frequencies Fx, Fy: (108)-(109), p. 75 (given in 5.1 below).
- Pulse synthesis (`ModulatedTone`) (30), p. 33:
  `x(t) = A e(t) cos(phi(t))`, `phi(t) = phi0 + Int 2 pi fm(tau) dtau`, phase
  integrated numerically (two-point Gauss per sample, exact for cubic FM),
  always phase-continuous.

---

## 4. Target models (Sec. 9.2, p. 59-61)

All SST targets are sets of **highlights**: point scatterers rigidly attached
to the target trajectory. There is **no wave-theory, tabulated target-strength
or aspect-pattern model in TR 0702**.

| Class | Highlight properties | Notes |
|---|---|---|
| `PointTarget` | scattering strength, position and velocity in target frame; echo is a scaled copy of the incident signal | `commonCenter` true: one eigenray set to the target origin, highlight offsets only change arrival **time** (via (33)), not direction. False: separate eigenrays per highlight. `randomPosition` = RMS Gaussian jitter of highlight positions to break up grating effects. |
| `HighlightTarget` | adds a complex, frequency-dependent response and a reception-to-transmission delay per highlight, and a *group number* | highlights in a group share one eigenray set (bow group / stern group) |
| `ExternalTarget` | as `HighlightTarget`, but the highlight list comes from a user program | At the start of each ping SST sends distance and direction to transmitter and receiver and the frequency range over a text pipe; the program returns highlights. **This is the only aspect-dependence mechanism**, evaluated once per ping. |

Equations: the scattering amplitude `A_T(f, S_o, S_i)` in (65)/(70) (complex,
may depend on frequency and on outgoing and incoming slowness) and the Doppler
factor (68). The relation between a highlight's "scattering strength" input and
A_T is not written out; with L in 1/m and the source in uPa-m, A_T has units of
metres, i.e. `|A_T|^2` = differential cross-section [OURS, by dimensional
analysis; `TS = 10 log10 |A_T|^2` re 1 m^2].

---

## 5. Reverberation

SST history (p. 76): point-scatterer method first (REVGEN-4, early SST) but
"no longer used" - removed in the early 1990s "because it was slow" (p. 79);
scattering-function method "standard in SST for a long time"; DDD "new with
SST 4.6 (and, frankly, still immature)".

### 5.1 Common theory (Sec. 10, p. 63-76)

Assumptions (Sec. 10.1): linearity, eigenray propagation, single scattering,
far field of transmitter and receiver, scatterers random and unresolvably
dense, each cell has a distribution of scatterer Doppler.

Reverberation = limit of a sum of target echoes (73), p. 64:

```
y_r(t) = Int d^3R Sum_pqs Int dgamma Int dtau h_rpqs(gamma, R, tau)
                                        x_s( gamma Gamma_pq (t - T_p - T_q - tau) )   (73)
Gamma_pq = (1 - V_R . S_Rp)/(1 + V_S . S_Sq)      platform Doppler             (71)
gamma    = (1 - V_T . S_Tq)/(1 + V_T . S_Tp)      scatterer Doppler            (72)
h_rpqs(gamma,R,tau) = w(tau) Int df H_rpqs(gamma,R,f) exp(i 2 pi f tau)        (74)
H_rpqs(gamma,R,f) = exp(-i 2 pi f S_Rp'.r_r) B_r(f,S_Rp') L_p(f)
                    A_pq(gamma,R,f) L_q(f) B_s(f,S_Sq') exp(-i 2 pi f S_Sq'.r_s)  (75)
```

Separable Poisson assumption (76), p. 65:

```
E{ A_pq(gamma,R,f) A*_p'q'(gamma',R',f') } =
     delta_pp' delta_qq' delta(gamma-gamma') delta(R-R') S(gamma,R,.,.,f) S*(gamma,R,.,.,f')
```

`|S|^2` = differential scattering cross-section per unit volume per unit
scatterer Doppler; integrated over Doppler it is the linear volume scattering
strength. S is taken real = sqrt(scattering strength per unit Doppler).
Boundaries and thin volume sheets are handled by a delta function in depth.
Consequences and caveats stated:

- `delta_pp' delta_qq'`: different eigenray pairs are **uncorrelated**. "A
  high-frequency approximation, and will need to be discarded at lower
  frequencies where Lloyd's Mirror effects in reverberation can be observed as
  striations in the range-Doppler map" (p. 66).
- Gaussian field realisation (77)-(78): `A_pq = S g_pq`, g complex Gaussian,
  delta-correlated. Discretised (79)-(80): integrate g over small cells;
  `E{G G*} = (Delta gamma)_j (Delta R)_i` for the same cell, zero otherwise -
  i.e. **an ordinary complex Gaussian random number with variance equal to the
  cell size**. This is the basis of the point-scatterer method.

Spread/coherence toy results (Sec. 10.6), useful as unit tests:

```
Gaussian time spread sigma_T      -> coherence bandwidth  sigma_f = 1/(2 pi sigma_T)        (89)
Gaussian Doppler spread sigma_g   -> coherence time       sigma_t = 1/(2 pi f sigma_g)      (96)
Gaussian spread sigma_S in S_x    -> coherence length     sigma_d = 1/(2 pi f sigma_S)
                                                                  = lambda/(2 pi sigma_theta)  (103)
```

(sigma_theta = RMS width in sin(theta).) Corollary (p. 73): for a monostatic
sonar the reverberation coherence length at the receiver is about the size of
the transmit aperture. Replica-correlation gain against reverberation grows
3 dB per octave of bandwidth in the ideal single-path case (p. 70).

Complex-envelope form (108)-(109), p. 75 (source centre Fx, output centre Fy):

```
y~_r(t) = exp(-i 2 pi (Fy - Fx) t) Int d^3R Sum_pqs Int dgamma Int dtau h~_rpqs(gamma,R,tau)
          x~_s( gamma Gamma_pq (t - T_p - T_q - tau) )
          exp( -i 2 pi Fx [ T_p + T_q + (1 - gamma Gamma_pq)(t - T_p - T_q - tau) ] )      (108)
h~_rpqs(gamma,R,tau) = w(tau) Int_{-1/2h}^{1/2h} df~ H_rpqs(gamma,R,Fx + f~) exp(i 2 pi f~ tau)  (109)
```

### 5.2 Method A: point scatterers (Sec. 11.1, p. 76-79)

As described, **monostatic and narrow-band** (frequency dependence of
propagation, scattering and beams ignored), except the "noiselet" variant.

Layers: surface, bottom, and one thin sheet at the centre depth z_l of each
volume layer. Choose a cell size (delta_r, delta_theta) such that **each sonar
resolution cell (range, azimuth, elevation, platform Doppler) contains several
cells**. Then, per layer, march outward from r_0 = 0 (110)-(111), p. 77:

```
rho    = delta_r * delta_theta / (2 pi)                 (110)   mean radial step
r_i    = r_{i-1} + rho * ranexp()                       (111)   unit-mean exponential
theta_i= 2 pi * ranun()
R_i    = ( r_i cos theta_i, r_i sin theta_i, z_l )
area_i = 2 pi rho r_i
A_i    = sqrt(area_i) * ranorm()                                zero-mean normal
```

Density and strength: the mean density at horizontal range r is
`1/(2 pi r rho) = 1/(r delta_r delta_theta)` scatterers per m^2, i.e. on
average one scatterer per polar cell [OURS, follows from (110)-(111)]. A_i is
the amplitude "for a uniform scattering strength of unity"; `E{A_i^2} = area_i`
is exactly (80). Each echo is then weighted by

```
A_i * sqrt(scattering strength at the ray angles) * eigenray amplitudes (both legs)
    * transmit and receive beam patterns
```

for **every two-way eigenray pair pq** to that scatterer, Doppler taken from a
bank of pre-computed Doppler-shifted replicas, summed into the output at the
pair's two-way travel time. Because the *same* A_i is used for all pairs, this
version keeps inter-path correlation (Lloyd's mirror striations) - "an
advantage at low frequencies" (p. 78).

Statistics: Gaussian by construction in the dense limit; the method "is
capable of generating non-Gaussian (e.g. K-distributed) reverberation"
(Sec. 11.2.1, p. 79) but details are "deferred to a separate document".

Region selection: none beyond marching outward in range over the full annulus;
beam patterns do the weighting. No culling rule is given.

Variants (p. 78): (i) priority queue of `Echo` records sorted by two-way time
so output can be emitted in time order; (ii) pre-compute and time-sort eigenray
pairs, then place scatterer clusters per pair (time-ordered, but pairs become
independent again); (iii) "noiselets" (Prometheus Inc., for the NUWC WAF
simulator): pre-computed sums of many randomly weighted, slightly delayed
copies of the pulse at one Doppler, used in place of the pulse so far fewer
"scatterers" are needed; broadband; "details will be published separately".

Cost: no formula. Stated scaling: output not in time order; whole ping buffer
in memory; "signals with higher bandwidths required more and more point
scatterers to 'fill in' the distribution" (p. 79).

PSDDD aside (Sec. 11.2.5, p. 84-85): accumulate point-scatterer amplitudes
into the sparse directional Doppler density zeta_s(T, Gamma, f, theta, phi)
(122) and then apply receive beams and the pulse as in 5.3. Suggested as
possibly worthwhile at low frequency where inter-path correlation matters. Not
implemented.

### 5.3 Method B: Directional Doppler Density (DDD) (Sec. 11.2, p. 79-89)

Extra assumptions (Sec. 11.2.1): reverberation from different source channels
is uncorrelated (so transmit elements cannot be "channels"); Gaussian; and the
transmit signal is **short enough to use a single Gamma for the whole pulse**
(`x_s(Gamma t)`). Randomisation is intermediate ("early-ish").

Final synthesis step: sum of delayed, dilated copies of the pulse (113),
(114), (120):

```
y_r(t)  = Sum_s Int dGamma Int dT' u_rs(T',Gamma) x_s( Gamma (t - T') )                 (113)
y~_r(t) = exp(-i 2 pi (Fy-Fx) t) Sum_s Int dGamma Int dT' u_rs(T',Gamma)
          x~_s( Gamma (t - T') ) exp( -i 2 pi Fx (1 - Gamma)(t - T') )                  (114)
y_r(t_i)= Sum_s Sum_j Sum_k [ h dGamma_k u_rs(T'_j,Gamma_k) ] x_s( Gamma_k (t_i - T'_j) )  (120)
```

`u_rs` = reduced Doppler density (units 1/(m s) per unit Doppler; the stored
array includes h dGamma_k and has units 1/m). It is obtained from the Doppler
density Q by a per-(T, Gamma) FIR reduction (116)-(119):

```
q_rs(T,Gamma,tau) = w(tau) Int df Q_rs(T,Gamma,f) exp(2 pi i f tau)                     (117)
u_rs(T',Gamma)    = Int dtau q_rs(T' - tau, Gamma, tau)                    (real)       (116)
u_rs(T',Gamma)    = Int dtau q_rs(T' - tau, Gamma, tau) exp(-i 2 pi Fx (T' - tau))  (complex) (119)
```

If H is frequency independent the reduction is a no-op: `u = Q` (real) or
`u = Q exp(-i 2 pi Fx T)` (complex) (p. 82).

Receiver factored out (121), with (theta, phi) = arrival elevation/azimuth in
vehicle coordinates:

```
Q_rs(T,Gamma,f) = Int dsin(theta) Int dphi zeta_s(T,Gamma,f,theta,phi)
                  B_r(f, S'(theta,phi)) exp(-i 2 pi f S'(theta,phi) . r_r)              (121)
U_pqs(gamma,R,f) = L_p(f) S(gamma,R,.,.,f) L_q(f) B_s(f,S_Sq') exp(-i 2 pi f S_Sq'.r_s)  (123)
```

Random generation from a second-order statistic, the **directional scattering
function** Z_s (124), (127)-(129):

```
E{ zeta_s(T,G,f,th,ph) zeta_s*(T',G',f,th',ph') } = Z_s(T,G,f,th,ph)
        delta(T-T') delta(G-G') delta(sin th - sin th') delta(ph-ph')                   (124)
zeta_s(T,G,f,th,ph) = sqrt( Z_s(T,G,f,th,ph) ) g_s(G,th,ph,T)                            (127)
Z_s(T_nu,G_k,f_m,th_i,ph_j) = 1/( H dG_k dOmega_ij ) Sum_pq Int_{V_ijnu,pq} dR
                              Int_{G_k} dgamma |U_pqs(gamma,R,f_m)|^2                    (129)
```

g_s is complex, unit variance, delta-correlated in all four arguments (128):
**one independent complex Gaussian per (time, Doppler, direction) cell, shared
across frequency** (separability, Sec. 10.7) and across receiver channels -
channel-to-channel coherence comes entirely from summing over directions in
(121). H, dG_k = bin widths in two-way time and Doppler; dOmega_ij = solid
angle of the direction bin. V_ijnu,pq = set of scatterer positions whose
(T_p+T_q, arrival direction) fall in the bin; bins must be "small enough to be
unresolvable by the sonar".

Computation (Sec. 11.2.7, p. 87): for each pair pq lay out the locus of
constant two-way time, sample the integrand along it, and add
(integrand x area represented) to the matching (Gamma, theta, phi) bin. Z_s is
computed on a **coarse "update" time grid**, interpolated to the fine grid h,
square-rooted, multiplied by Gaussians (discretised as in (79)-(80)), then
consumed by (121) (p. 86). Efficiency rests on: Z_s smooth in T; Z_s and zeta
sparse (few directions per T, typically one Doppler cell per direction);
receiver channels enter last so cost is linear in channel count (p. 88-89).

### 5.4 Method C: scattering function (Sec. 11.3, p. 89-93)

"Late randomisation". Bistatic, broadband, multi-channel. Two steps.

**Step 1 - scattering function** (131)-(133), p. 90-91. "A detailed derivation
... [is] beyond the scope of this report" (it is in Goddard 1993, APL-UW 9313,
which we do not have).

```
Z_rr's(T_nu,G_k,f_m) = 1/( H dG_k ) Sum_plq Int_{A_knu,plqs} |U_plqs(f_m,R)|^2
        B_r(f_m, M_R S_Rp(R)) B_r'*(f_m, M_R S_Rp(R)) exp( 2 pi i f_m tau_rr'p(R) ) dR     (131)
U_plqs(f_m,R) = B_s(f_m, M_S S_Sq(R)) L_p(f_m,rR,R) L_q(f_m,R,rS) S_l(f_m, S_Tp(R), S_Tq(R))  (132)
tau_rr'p(R)   = ( M_R S_Rp(R) ) . ( r_r' - r_r'' )        [channel offsets of r and r']      (133)
```

Sum over receive eigenrays p, transmit eigenrays q, layers l (surface, bottom,
volume sheets). `A_knu,plqs` = locus on layer l where two-way time lies in time
bin nu (width H) and platform Doppler lies in Doppler bin k. For straight-line
propagation over a flat or uniformly sloping bottom the iso-time locus is an
**ellipse**; in general SST root-finds an approximately elliptical path and
partitions it by Doppler bin ("details are beyond the scope of this paper").
[OURS: units of Z are 1/(m^2 s) per unit Doppler, from (131) with L in 1/m.]

Notation caveat: (132) writes `S_l` where (123) writes `S` = *square root* of
scattering strength; since (131) squares U, `S_l` in (132) must be the
amplitude (sqrt of the bistatic cross-section per unit area) for the units to
work, even though Sec. 6.4.2 uses `S_l` for the cross-section itself. [OURS]

`BBBScatFun` evaluates (131) directly, "with considerable care for continuity
and accuracy"; beam-pattern evaluations scale as
`N_beams^2 x N_eigenrays^2 x N_layers x N_source_channels` (p. 91).

`BBBDirectionalScat` factors out the receiver (134)-(135), p. 92:

```
Z_s(T_nu,G_k,f_m,th_i,ph_j) = 1/( H dG_k ) Sum_plq Int_{A_kijnu,plqs} U_plqs(f_m,R) dR      (134)
Z_rr's(T_nu,G_k,f_m) = Sum_ij dth_i dph_j Z_s(T_nu,G_k,f_m,th_i,ph_j)
                       B_r(f_m,S_ij) B_r'*(f_m,S_ij) exp( 2 pi i f_m S_ij . (r_r' - r_r'') )  (135)
```

((134) as printed has `U`, not `|U|^2`, and no solid-angle normalisation,
unlike (129); see section 11.) Often faster for many channels and many
eigenrays, but "somewhat jagged"; users are told to compare with `BBBScatFun`
and raise the sample density until they agree (p. 92-93).

**Step 2 - realisation** (Sec. 11.3.1, p. 89-90). Convolve Z with the source
PSD in time and Doppler (130):

```
P_rr's(f,t_u) = Int Int Gamma^-2 Z_rr's(t_u - t_u', Gamma, f) P_s(f/Gamma, t_u') dGamma dt_u'   (130)
```

P_s from (7) and (12) applied to the transmit signal. Then generate a Gaussian
realisation with the Mitchell-McPherson method (Sec. 4.6.1, p. 30-31):

```
P_cc'(f,t_u) = Sum_c'' G_cc''(f,t_u) G*_c'c''(f,t_u)      Cholesky factor (triangular)      (23)
X_c(f,t_u)   = Sum_c' G_cc'(f,t_u) g_c'(f,t_u)            g: iid complex unit Gaussians      (24)
E{ g_c(f,t_u) g*_c'(f',t_u') } = delta_cc' delta_uu' delta(f - f')                          (25)
x_c(t)       = overlap-add of inverse FFTs, eq. (9), with  Sum_u |w'(t - t_u)|^2 = 1         (26)
```

(26) is met by cosine windows at 50 % overlap; the Mitchell-McPherson window
"has somewhat better spectral properties" (its formula is not given). Classes:
`ReverbSpectrum` (130) -> `FactorSpectrum` (23) -> `GaussianSpectrum` (24) ->
`SignalFromSpectrum` (9).

**Stated validity limits**

- Gaussian statistics, and an update interval Delta must exist with P slowly
  varying in time over Delta **and** slowly varying in frequency over 1/Delta
  (p. 30, 90, 98).
- Output has frequency coherence width ~ 1/Delta and coherence time "usually of
  the same order as the inverse of the signal bandwidth but no longer than
  Delta" (p. 90). The algorithms "assume a vanishingly small coherence width"
  (p. 70) and that coherence time < Delta (p. 71).
- Therefore inaccurate "in the neighborhood of transient events like
  near-specular 'startup' of surface or bottom reverberation, where they
  under-estimate the signal coherence" (p. 70); "inaccurate for times when the
  scattering function is changing rapidly" (p. 99).
- Update-interval compromise (p. 98): too short -> generated spectrum too wide;
  too long -> cannot follow transients, gives late/early onsets, slow rise
  times and "regularly spaced lumps" in tails. In the ASIAEX case Delta = half
  the pulse length gave about the right spectral width.
- Processing gain of replica correlation against such reverberation is the
  same as for Gaussian noise with that spectrum - "In fact, that is how it was
  generated" (p. 98).
- Volume layers as thin sheets: reverberation "starts up too suddenly, too
  strongly, and late" early in the ping, especially bistatically (p. 66, 48).
- Eigenray pairs are incoherent (no Lloyd's-mirror striations).
- The cross-power matrix is dense; sparsity is not exploited (p. 73).

---

## 6. Boundary and medium models as used in SST

TR 0702 gives **interfaces and qualitative descriptions only** for all
boundary scattering and loss models. The only medium/boundary formulas in the
report are the image-model loss (38) and the Thorp absorption (42).

### 6.1 Sound speed, depth, absorption (Sec. 6.1-6.3, p. 43-45)

- Depth: `D(x,y)` (x north, y east), constant or bilinear (up to cubic) table.
- Sound speed: `c(z)`, default 1520 m/s; a table is passed to CASS/GSM, which
  interpolate themselves. No sound-speed equation (no Mackenzie/Chen-Millero).
- Volume attenuation `A(f)` in dB/km (negative), constant, table, or Thorp
  (42), from Urick (1983) p. 108 with the last two terms omitted to match CASS:

```
alpha [dB/kyd] = 0.1 f^2/(1 + f^2) + 40 f^2/(4100 + f^2),     f in kHz                 (42)
```

  Stated validity: 4 deg C, depth ~1 km. [OURS] conversions: dB/km =
  dB/kyd / 0.9144; amplitude exponent in (38) is
  `alpha_Np/m = -(dB/km) ln(10) / (20 * 1000)`.

### 6.2 Boundary interface (Sec. 6.4, p. 45-48)

Each `Boundary` supplies `TotalForwardAmp(sinAngle, frequency, pos)`,
`CoherentForwardAmp(sinAngle, frequency, pos)` (complex) and
`BistaticStrength` = `S_l(f, S_p, S_q, r)`, the dimensionless differential
scattering cross-section per unit area for incoming slowness S_q and outgoing
slowness S_p (reduces to two grazing angles and a bistatic angle). "Under most
conditions, the bistatic strength is strongly peaked in the region of the
specular direction" (p. 46).

Monostatic models (`APLSurface`, `APLBottom`) are made bistatic by the
geometric mean of the backscattering strengths at the two grazing angles
(p. 46) - same as CASS; acceptable near backscatter and for bubble-dominated
surface scatter, "particularly bad" near specular (no specular peak):

```
S_bistatic(theta_in, theta_out) = sqrt( S_back(theta_in) * S_back(theta_out) )
```

| Class (Table 6, p. 47) | Use | What TR 0702 says | Source it defers to |
|---|---|---|---|
| `Boundary` | either | user tables of reflection coefficient and monostatic backscatter vs angle and frequency; defaults: coefficient 1, no scattering | - |
| `APLSurface` | surface, monostatic, > 10 kHz | input: wind speed only | TR 9407 |
| `GilbertSurface` | surface, bistatic, ~1-10 kHz (bubble layer) | input: wind speed only | Gilbert, JASA 94 (1993); Kulbago thesis (1994) |
| `McDanielSurface` | surface, bistatic, > 10 kHz | input: wind speed; also computes rmsHeight, meanSquareSlope, vertical speed for time spreading | McDaniel ARL-PSU TM 90-88; Lang & Culver TM 92-342; Donelan et al. (1985) |
| `APLBottom` | bottom, monostatic, > 10 kHz | parameters: roughness, sediment sound speed, absorption, sediment volume scattering; named types | TR 9407; Mourad & Jackson (1989) |
| `JacksonBottom` | bottom, bistatic, mid to high frequency | same parameter set; named types (e.g. `MediumSand`, `CoarseSilt`, `FineSand`) | Williams & Jackson, JASA 103 (1998); TR 9407; others |
| `GriddedBoundary` | location-dependent | nearest-neighbour lookup of `Boundary` objects on an x-y grid | - |

Forward loss statements (p. 47-48):

- Surface models: `TotalForwardAmp` = everything except energy absorbed by
  bubbles. `CoherentForwardAmp` additionally removes scattered intensity
  "using a simple model of surface roughness [TR 9407]"; loss is large when
  wave height >= acoustic wavelength.
- Bottom models: Total = Coherent; reflected intensity = incident minus the
  fraction refracted into the bottom, "estimated using a lossy Rayleigh
  coefficient [Mackenzie 1959]".

### 6.3 Volume scattering (Sec. 6.5, p. 48)

List of `ReverbLayer`s: constant volume scattering strength between an upper
and lower depth, plus a mean horizontal scatterer velocity (current). Each
layer is collapsed onto a sheet at its centre depth. No scattering-strength
model or values are given. [OURS: the sheet's areal strength is then the
volume strength times layer thickness - implied, not stated.]

### 6.4 What is missing, and the open-literature substitutes

[OURS, implemented] Bottom backscatter / bistatic: `sim/bottom.py`, derived there
(`DECISIONS.md` D-63). Volume layers as sheets: `reverb.volume_layer_strength`. Surface
statistics from wind: `acoustics.mean_square_slope`, `rms_surface_vertical_speed`.

All of the following are **[GK]** - cited from general knowledge, not from a
document read for these notes. Any formula below is "from memory, verify
before use".

| Need | TR 0702 gives | Substitute to implement | Notes [GK] |
|---|---|---|---|
| Absorption | Thorp (42) | Francois & Garrison (JASA 72, 1982, two papers) | Thorp is a low-kHz fit; Francois-Garrison covers roughly 0.2 kHz-1 MHz with T, S, depth, pH. Above ~1 MHz (our 2.7 and 5 MHz probes) use the pure-water viscous term (Fisher & Simmons 1977 / F-G third term). Coefficients not reproduced here - take from the papers. |
| Sound speed | table only | Mackenzie (1981) nine-term equation or Chen-Millero/TEOS-10 | - |
| Bottom forward loss | "lossy Rayleigh coefficient" (no formula) | Rayleigh fluid-fluid reflection coefficient with complex sediment sound speed | `V = (m sin th - P)/(m sin th + P)`, `P = sqrt(kappa^2 - cos^2 th)`, `m = rho_sed/rho_w`, `kappa = (1 + i delta)/nu`, `c_sed = c/(1 + i delta)`, th = grazing angle (checked against open sources: `docs/REFERENCES.md` Sec. 12.4; correction 2026-11-20, the row was from memory and wrote the index inverted). Sign of the imaginary part depends on the time convention; SST uses exp(+2 pi i f t). |
| Bottom backscatter / bistatic | pointer to Jackson models | (a) Lambert's law as a floor; (b) Jackson rough-interface + sediment-volume model (Jackson et al. 1986; Mourad & Jackson 1989; Williams & Jackson 1998; Jackson & Richardson, *High-Frequency Seafloor Acoustics*, 2007) | Lambert, from memory, verify before use: `sigma = mu sin(th_i) sin(th_s)`, `10 log10 mu` ~ -27 dB (Mackenzie value) as a classic default. Correction 2026-11-20: the code's default is -29 dB (`bottom.DEFAULT_LAMBERT_MU_DB`, D-89), the one printed value found (Muggleworth, NPS 1994, hdl 10945/28529, p. 34, quoting Mackenzie 1961 for deep water at 530 and 1030 Hz); -27 dB was from memory. Either is a low-frequency value, not one for a sonar band. |
| Surface backscatter | pointer to TR 9407 / McDaniel / Gilbert | Chapman & Harris (JASA 34, 1962) empirical formula for low-mid frequency; a bubble-layer + roughness model for > 10 kHz (Dahl; McDaniel 1993 review) | Chapman-Harris coefficients not reproduced here; take from the paper. (Since 2026-11-26: the formula is McDaniel 1993 eq. (27), via secondary, range 400-6400 Hz, to 15 m/s, low grazing angles; `acoustics.chapman_harris_db`.) |
| Surface forward loss, coherent part | "simple model of surface roughness" | Rayleigh-parameter coherent reflection | From memory, verify before use: `|R_coh| = exp(-2 k^2 h_rms^2 sin^2 th)`. This is consistent with the TR's qualitative rule (rmsHeight vs lambda/sin th) but the TR does not give it. (Since 2026-11-26: confirmed, Jackson and Richardson 2007 eq. (13.14), p. 335.) |
| Surface loss, bubbles | "fraction absorbed by bubbles" | APL-UW bubble-layer surface loss (TR 9407 family) or the Hall-Novarini bubble population model (Hall 1989; Novarini et al. 1998) with Ainslie (2005) surface-loss treatment | No formula reproduced. |
| Surface wave statistics | computed inside `McDanielSurface` from wind speed | Pierson-Moskowitz spectrum for rms height; Cox & Munk (1954) for mean-square slope | From memory, verify before use: PM `h_rms ~ 0.0053 U^2` (U at 19.5 m, SI); Cox-Munk `mss ~ 0.003 + 0.00512 U` (U at 12.5 m). |
| Time-spread intensity impulse response | pointer to TR 9407 II.7a | Dahl's forward-scatter model (JASA 100, 1996; JASA 105, 1999; IEEE JOE 26, 2001 - all cited by TR 0702) | Use the TR's own rule of thumb (3.6) for the decay time until Dahl's expressions are checked. |
| Volume scattering strength | user input | tabulated Sv per layer; typical ocean values from Urick ch. 8 | - |
| Ambient noise spectrum | nothing | Wenz (JASA 34, 1962) curves; Knudsen wind noise; thermal noise above ~100 kHz | From memory, verify before use: thermal noise `NL ~ -15 + 20 log10 f[kHz]` dB re uPa^2/Hz (Mellen 1952). |

### 6.5 Elastic bottom: rock (A8, 2026-11-26)

What is uncertain first: the `rock` row's shear numbers are another rock's. 1900 m/s and the shear loss
parameter 0.085 are Olson, Lyons and Saebo's "generic rock" (arXiv:1601.06078, Table II, read: confirmed;
they attribute it to TR 9407 Table IV.2, not read: via secondary), whose compressional speed is 3600 m/s; our
row's compressional speed (3820 m/s) and density are UnderwaterAcoustics.jl's "Rock". Putting the two together
is ours, so the row says `unconfirmed_fields: [shear]` and warns. 1900 / 3820 = 0.50 lies inside the 40-60 % of
V_p that Jackson and Richardson (2007) print for rock (Sect. 5.6, p. 169). A different rock moves the loss a lot:
at 10 degrees 6.8 / 3.4 / 2.1 dB for V_s = 0.4 / 0.5 / 0.6 V_p (shear delta 0.1).

Formula, J&R (9.34)-(9.40) with (9.23) (docs/references/jackson_richardson_2007/03 Sec. 2.3): with
a_rho = rho / rho_w, a_q = nu_q / (1 + i delta_q) (q = p, t; nu_q the speed ratio to the water),
cos theta_q = a_q cos theta_w,

    V = (z_e - 1) / (z_e + 1),  z_e = z_wp cos^2 2theta_t + z_wt sin^2 2theta_t,
    z_wq = a_rho a_q sin theta_w / sin theta_q,  cos 2theta_t = 2 a_t^2 cos^2 theta_w - 1.

The code (`bottom.reflection` with `nu_t`, `delta_t`; `propagation.rayleigh_reflection` with `shear_speed`,
`shear_attenuation` in dB per wavelength; C++ `sim::rayleigh_reflection` with `FluidBottom::shear_speed`)
writes z_wq = a_rho sin theta_w / s_q with s_q = sin theta_q / a_q = sqrt(1 / a_q^2 - cos^2 theta_w) on the
decaying branch (the fluid coefficient's root), and multiplies numerator and denominator by s_p s_t:

    V = (a_rho sin theta_w (C^2 s_t + (1 - C^2) s_p) - s_p s_t) / (a_rho sin theta_w (C^2 s_t + (1 - C^2) s_p) + s_p s_t),
    C = cos 2theta_t,

so no critical angle divides by zero. At nu_t = 0 the code takes the fluid expression itself (bit-identical to
before); as nu_t -> 0, C -> -1 and 1 - C^2 -> 0 and V tends to the fluid one (1e-12 at nu_t = 1e-9). At normal
incidence C = -1 whatever the shear speed. Checks (tests/python/test_elastic_bottom.py): the retyped book formula
and a boundary-condition solve written from first principles (ours: u_z and sigma_zz continuous, sigma_xz = 0,
potentials) agree with the code to 1e-12; lossless, |V|^2 plus the compressional and shear energy fluxes is 1 to
1e-12 and |V| = 1 below the shear critical angle; J&R Fig. 9.4's minimum |V| = 0.052 at 35.7 degrees and Fig.
9.3's sand within 0.51 dB of the fluid; Bellhop's acousto-elastic half-space (run as a separate process) within
0.22 dB and 2.6 degrees of ours at 5-20 and 45-60 degrees grazing, 1.2 dB at 30 degrees where |V| falls 15 dB in
three degrees.

Per bounce on the `rock` row (ours, dB): fluid 0.01 / 0.02 / 0.03 / 0.03 / 0.03 / 0.03 / 0.06 / 2.80 ->
elastic 1.56 / 2.90 / 5.45 / 14.57 / 8.78 / 6.25 / 4.54 / 2.80 at 5 / 10 / 20 / 30 / 40 / 45 / 60 / 90 degrees;
the largest loss, 27.9 dB, is at 33.1 degrees, just below the shear critical angle (36.4 degrees for 1900 m/s on 1528 m/s
water), where the leaky-Rayleigh wave makes the interface nearly transparent (J&R p. 276-277).

Where it applies: the image-source tier and Bellhop (the shear column of the `.env`; Bellhop3D the same) for a
`rock` bottom; and, since the live-chain port (2026-11-26), the live chain's depth and multipath models and the
depth planner: `lloyd.py` (Layer.halfspace, one_way), `raytrace.py` (eigenrays), `multipath_depth.py` (the
pattern, and the C++ stage both engines run), `coverage.py` (the C++ coverage picture both engines run),
`depthplan.py` (the isovelocity image series and the Bellhop branch, no longer pinned to a fluid), in C++
libs/live `rayleigh_reflection` (raytrace.cpp; coverage.cpp, multipath_depth.cpp, multipath_rays.cpp call it).
There is one C++ implementation of the elastic coefficient, `sonar::elastic_reflection` in
libs/core/include/sonar/core/reflection.hpp, which the simulator (`sim::rayleigh_reflection`) and libs/live both
call; a GoogleTest (Rock.LiveCoefficientIsTheSimulators) holds them equal bit for bit. Each caller keeps its own
fluid expression for shear speed 0, so every fluid row gives the bits it gave before (sha256 of the outputs, in the
port's report). No CUDA code evaluates a bottom reflection: nothing to port there. `{sediment: rock,
shear_speed: 0}` is the row as a fluid in every live model (the planning environment's `bottom` as the typed
fluid numbers); the row's unconfirmed shear is warned about once per process, when a live model first resolves
it (`lloyd._named_halfspace`), not per ping. What that does to the depth from multipath timing and the coverage
picture over rock is in the port's report (a weaker bottom bounce: a weaker bottom part of the pattern and less
bottom-returned energy in the coverage). Not: the `sediment` tier's penetration (a fluid model; it takes the
row as a fluid), the scattering models. `pebbles` stays a fluid: no source gives its shear speed. The rock Lambert level
(-16 dB, range -23 to -10 dB) is unchanged.

---

## 7. Noise (Sec. 4.6, p. 29-33; Sec. 2.4, p. 10)

TR 0702 contains **no ambient-noise model** (no Wenz/Knudsen spectra, no
shipping or wind dependence, no spatial-coherence model). "SST has no explicit
model" for distributed noise sources (p. 30). What it provides:

- **Gaussian noise with a user-specified PSD.** Single-channel stationary:
  `BroadbandNoise` (PSD as a table). Multi-channel, possibly non-stationary:
  the Mitchell-McPherson chain (23)-(26) driven by a user-supplied
  cross-spectral density matrix `P_cc'(f, t_u)`. **Spatial coherence across an
  array is whatever the off-diagonal elements of that matrix say**; SST
  factors it by Cholesky per frequency and update, multiplies by iid complex
  Gaussians, and overlap-adds inverse FFTs with squared-sum-rule windows.
  Requirement: P slowly varying over Delta in time and over 1/Delta in
  frequency. Added to the ping with `SumSignal`.
- **K-distributed noise**, `KNoise` (Sec. 4.6.2, p. 31-32): stationary,
  single-channel, **white**, one independent K-distributed draw per sample
  (level in dB + shape parameter; shape > ~10 is essentially Gaussian); colour
  it afterwards with a `VarFirFilter` whose response goes to zero at the
  Nyquist edges. Frequency-domain synthesis is rejected for non-Gaussian noise
  because the inverse FFT re-Gaussianises it (central limit theorem).
  Kurtosis `gamma_2 = m4/m2^2 - 3` (27). No multi-channel K noise.
- **Tonals**: `HarmonicFamily`, `x(t) = Sum_n A_n cos(2 pi n f1 t + phi_n)` (29),
  for machinery lines on a `Source`.
- Radiated noise of a vehicle = `SumSignal` of harmonic families and broadband
  noise, used as a `Source` signal and propagated by `DirectSignal` (so it
  acquires multipath, Doppler and array coherence physically).

[GK] For the coherence matrix we must supply: isotropic 3-D noise
`sinc(2 pi f d / c)` between omni elements; surface-generated noise per Cron &
Sherman (JASA 34, 1962). From memory, verify before use.

---

## 8. Statistics

- Reverberation is **assumed Gaussian** (Sec. 10.4, p. 66-67): "Reverberation
  is Gaussian, and echoes that are not Gaussian are target echoes." False
  targets (rock outcrops) must be modelled explicitly as targets.
- The scattering-function method can only produce Gaussian reverberation (it
  is shaped Gaussian noise).
- Point-scatterer and DDD methods are "capable of generating non-Gaussian
  (e.g. K-distributed) reverberation"; one DDD design objective is "Plan for
  extension to non-Gaussian statistics" (p. 79-80). The method is "described
  in a separate document" - **not in TR 0702**. Reference given: Abraham &
  Lyons, IEEE JOE 27 (2002).
- K-distributed *noise* exists (`KNoise`), white and single-channel only.
- Time-spread FIR taps are complex Gaussian with AR(1) time evolution.
- Poisson (delta-correlated) scatterers in position and scatterer Doppler;
  eigenray pairs uncorrelated; scattering strength separable in frequency.

---

## 9. Worked examples and validation in TR 0702

There are **no fully specified numerical test cases** in TR 0702. It contains
two illustrative figures with partial parameters, a script fragment, and
several closed-form results. No tabulated numbers, no error metrics.

| Item | Where | Parameters given | Stated result | Reproducible? |
|---|---|---|---|---|
| "Pursuit" example | Sec. 3, p. 11-13, Fig. 2 | high-speed vehicle, monostatic forward-looking sonar, 5 receive channels (one shown), narrow-band tone near 10 kHz, three-highlight fleeing target; display 0.5-5 s, 9.6-10.2 kHz | surface reverberation dominates; "reverberation hook" from low early Doppler (sidelobes, overhead) to high late Doppler (main lobe); bottom-bounce streak from ~1.7 s; target echo at ~2.8 s and 10.13 kHz, below reverberation level but Doppler-separated; runs in a few seconds | Qualitatively only. Speeds, depths, beam patterns, pulse length, wind are **not** given (they are in the SST distribution's example script, which we do not have). |
| ASIAEX Run/Set 22 forward scatter | Sec. 12.2-12.6, p. 95-104, Figs. 3-5 | 8 kHz, 3 ms pulse, receiver ~500 m from transmitter, shallow water, low wind (quoted 4 m/s; 3 m/s fits the tail), 20 pings, `McDanielSurface`, bottom `FineSand { rmsHeight = 0.012; meanSquareSlope = 0.045 }` ("fit to the data by eye"), update intervals 1.5 ms and 0.1 ms, time axis 0-35 ms after first arrival | four arrivals (direct, surface, bottom, surface-bottom + bottom-surface); without time spread peaks are crisp and identical ping to ping; with it, tails and ping-to-ping variability resemble the data; multi-bounce peaks "too high immediately after the pulse and too low later"; surface Doppler spread < 10 Hz | Partially. Water depth, source/receiver depths, sound speed, and the McDaniel/TR 9407 formulas are **not** given. Data from Dahl (2002). Only figures, no numbers. The author states parameters were tuned ("I cheated"). |
| `VarDelay` script | Sec. 4.3, p. 20-21 | two-tone signal (220 Hz fundamental; harmonics 1 at -3 dB / 0 deg, 2 at -6 dB / 90 deg), 8 kHz real sampling, t = -2..5 s; delay samples (1.00 1.10 1.25 1.45 1.7 2.0) s at t = 0..5 s | tones "get lower as the rate of change of delay gets larger" | Yes - a good unit test for a variable-delay resampler: expected instantaneous frequency is `f (1 - dT/dt)` with piecewise-linear T. |
| Interpolator design rule | (19), p. 27 | band occupancy a | M >= 2.5/(1 - a); a = 0.8 -> M >= 13; default order 5 for <= 50 % | Yes - measure the passband/stopband response of (17). |
| Spread vs coherence | (89), (96), (103), p. 68-73 | Gaussian spreads | closed-form coherence widths | Yes - statistical unit tests for any reverberation generator. |
| Replica-correlation gain | p. 70 | single path, simple target | signal-to-reverberation gain +3 dB per octave of bandwidth | Yes, as a property test. |
| Doppler factor | (63), (68) | velocities and slowness vectors | closed form | Yes - check our exact solver against it to first order in v/c. |
| Image-model geometry | (36)-(41) | - | closed form | Yes - cross-check our image-source provider. |
| Mitchell-McPherson | (23)-(26) | PSD matrix | ensemble-average PSD converges to the input | Yes, as a property test. |

Other validation mentioned but not contained: Goddard (2000) APL-UW TM 5-00
(North Sea bistatic reverberation, 1998), Eggen & Goddard (2002), Rouseff et
al. (2001). Sec. 13 (p. 105) lists V&V as "a continuing effort".

---

## 10. Mapping to our suite

Sonar keys: P5/P2.7 = 5 and 2.7 MHz probes (1-10 m); FLS = 300 kHz, 300 m;
SAS = 200 kHz, 150 m; HA = 20-35 kHz 8-hydrophone array, 2 km; FA = 6-10 kHz
32-hydrophone flank array, 1 s LFM, 10 km. Tiers: FF = free_field,
IS = image_source, ER = eigenray.

| SST concept | What we have | What to build | Matters for |
|---|---|---|---|
| Eigenray record: T_p, complex L_p(f), slowness at both ends (Sec. 5.1) | `EigenraySet{delay, complex amplitude, launch dir, arrival dir, n_surface, n_bottom, valid}` | Launch/arrival directions + local c are equivalent to slowness vectors. Add: (a) frequency dependence of amplitude - store the frequency-independent geometric part plus per-bounce (grazing angle, position) so `beta(s,f,r)` and absorption are applied at the instantaneous frequency; (b) a stable ray identity. | IS, ER; all sonars |
| Image model (36)-(41) | image-source provider with constant reflection coefficients | Angle- and frequency-dependent complex `beta` per bounce; bounce positions (39)-(40) for patchy bottoms; verify against (36)-(41). | IS; FLS, SAS, HA, FA |
| CASS/GRAB tables + interpolation (Sec. 5.5, 5.7) | Bellhop provider planned, arrivals cached on a range-depth grid | Ray-identity matching between grid nodes before interpolating: group by signature (surface/bottom bounce counts; turning points if available), then match by delay extrapolation as SST does. Interpolate delay so it is continuous (it sets Doppler); never interpolate between different identities. Keep bounce angles so reflection coefficients can be re-applied per frequency (the `cassBottom` ratio trick, p. 41). | ER; HA, FA |
| Spherical-wavefront offset delay (33) | exact per-element arrival-time solve in FF/IS | With cached Bellhop arrivals at the array centre, use (33) for per-hydrophone delays instead of per-element ray traces. Caveat: unreliable for vertical curvature with ray bending. | ER; FA (long array), HA |
| Coherent vs total forward amplitude (Sec. 6.4.1) | one constant coefficient | Two amplitudes per boundary: coherent for target/direct legs, total for reverberation legs. | IS, ER; FLS, HA, FA |
| One-way chain: delay + 3 FIR filters per path (47)-(52) | analytic pulse at solved arrival times, amplitude at instantaneous frequency | Nothing to port. See "Analytic-pulse synthesis vs SST" below. | all |
| `TargetEcho`, highlights (Sec. 9) | point scatterers with complex amplitude and velocity; sum over (outbound, return) eigenray pairs = the "simple model" (66) with exact Doppler | Optional: highlight delay and frequency response; position jitter (`randomPosition`); aspect dependence via a per-ping callback (the `ExternalTarget` pattern). | all |
| Time spreading (Sec. 12) | none | Per bounce path: coherent tap + K incoherent taps at delays tau_k after the specular delay; tap variance from an intensity impulse response (decay time from the mss rule of thumb, shape from Dahl - see 6.4); complex Gaussian taps evolving ping-to-ping and within a ping as AR(1) with the Doppler-spread bandwidth. In our engine each tap is one more analytic-pulse arrival. Tap spacing ~ 1/bandwidth. Remove the near-specular lobe from the reverberation scattering strength when enabled. | IS, ER; HA, FA first; FLS multipath later |
| Point-scatterer reverberation (Sec. 11.1) | seafloor speckle patch generator (random points, complex Gaussian amplitudes) | Make it quantitative: per scatterer representing area dA, complex amplitude variance = sigma(f, angles) x dA, sigma = linear scattering cross-section per unit area from the boundary model at the actual incident/scattered angles; several scatterers per resolution cell; polar marching (110)-(111) or uniform Poisson over the footprint; cull by beam footprint and range gate. Add surface and volume-sheet (or true 3-D volume) layers. Reuse the **same** scatterer amplitude for all eigenray pairs so multipath interference is retained. | FF, IS; **FLS, SAS**, P5/P2.7 (volume) |
| Scattering-function reverberation (Sec. 11.3) | none | Step 1: accumulate `|U|^2 dA` over layer cells into (T, Gamma, theta, phi) bins per eigenray pair and layer - (129)/(134) done as a scatter-add; step 2: either (130)+(23)-(26) or the DDD route below. | ER (also IS); **FA**, HA |
| DDD synthesis (113), (120), (121), (127) | none | Recommended realisation for FA - see below. | ER; **FA**, HA |
| Volume layers as sheets (Sec. 6.5) | none | For P5/P2.7 use true 3-D point scatterers in the beam volume (sheet approximation is wrong at 1-10 m); sheets acceptable for FA. | P5/P2.7; FA |
| Absorption: Thorp (42) | absorption at instantaneous frequency (model unspecified here) | Francois-Garrison for 6 kHz-300 kHz; pure-water term at MHz. Thorp only as a cross-check with CASS-style results. | all |
| Boundary models (Table 6) | constant coefficients; refracting sediment half-space | `Boundary` interface with `coherent_forward_amp`, `total_forward_amp`, `bistatic_strength`, plus `rms_height`, `mean_square_slope`, `rms_vertical_speed`. First implementations from open literature (6.4). | IS, ER |
| Gaussian noise with PSD and channel coherence (Sec. 4.6.1) | white Gaussian only | Mitchell-McPherson generator: PSD matrix (Wenz spectrum x coherence model) -> Cholesky per frequency -> iid complex Gaussians -> overlap-add with 50 %-overlap cosine windows. Stationary case needs one factorisation per frequency. | HA, FA (array coherence); FLS/SAS (coloured, per-channel independent is enough) |
| K-distributed noise (Sec. 4.6.2) | none | Time-domain white K draws + FIR colouring. Low priority. | FLS (snapping shrimp) |
| Complex envelope, sqrt(2) convention (4)-(5) | analytic evaluation | Check our baseband normalisation against (4)-(5) wherever we quote levels in uPa. | all |

### Analytic-pulse synthesis vs SST

SST moves **sampled** signals through interpolating delays (Hann-windowed
sinc, linear interpolation of a slowly sampled delay) and windowed FIR filters.
We evaluate the transmit pulse **analytically** at exactly solved arrival
times.

- *Delay and Doppler.* Ours is exact; SST's is limited by (19) and by linear
  interpolation of the delay track. No reason to adopt `VarDelay`. For the FA
  case (1 s pulse, ~2 m/s) time dilation over the pulse is ~2.7 ms, an order of
  magnitude more than 1/bandwidth (0.25 ms), so true dilation is mandatory;
  SST's first-order formulas (63)/(68) with a fixed Gamma per pulse are a
  "short signal" approximation that we do not need.
- *Frequency-dependent loss, beams, reflection.* SST: FIR filter built from
  H(f). Ours: multiply by H at the instantaneous frequency. For CW, and for
  LFM with large time-bandwidth product (stationary-phase regime), this equals
  SST's result when H(f) is smooth over the band - the same smoothness SST
  requires for its short FIR filters. It differs (a) at pulse edges and for
  short/broadband pulses such as the Gaussian probe pulses, where H should be
  applied to the pulse spectrum (closed form for a Gaussian with locally
  log-linear H), and (b) when H(f) has structure narrower than the local sweep
  resolution. Neither is a concern for single-path boundary and absorption
  terms; **it does matter for anything with intra-path delay spread**, i.e.
  time spreading, which must be represented as extra arrivals (taps), not as a
  multiplicative H.
- *Pair-sum cost.* Our echo is a sum over all (outbound, return) pairs, i.e.
  SST's `N_p N_q` "simple model" scaling rather than `TargetEcho`'s
  `N_p + N_q`. Fine for targets and for FLS/SAS scenes with a handful of
  paths; it is exactly why SST abandons explicit scatterers for long-range
  multipath reverberation.

### Reverberation: which method where

- **FLS and SAS: point scatterers.** Imaging needs a scene that is phase-
  consistent across elements and, for SAS, **across pings**. The
  scattering-function method draws independent Gaussian noise per ping and
  has no persistent scatterers; TR 0702 does not address ping-to-ping
  coherence at all [OURS]. Use Method A with our exact two-way synthesis,
  frequency-dependent amplitudes, bistatic angles, and frozen scatterers
  (optionally with scatterer Doppler for the surface). TR's own warning
  applies: scatterer count grows with bandwidth and resolution; this is the
  GPU's job. Non-Rayleigh statistics come for free by lowering scatterer
  density or modulating strength per patch.
- **FA (and HA at long range): scattering function / DDD.** Explicit scatterers
  out to 10 km over many eigenray pairs are not affordable. Build the
  directional scattering function Z_s(T, Gamma, theta, phi) from the eigenray
  provider (accumulation as in (129)/(134)), then prefer the **DDD realisation**
  over (130) + Mitchell-McPherson [OURS]:
  1. `zeta = sqrt(Z_s) x iid complex Gaussian` per (T, Gamma, direction) cell on
     the fine time grid (127);
  2. per hydrophone, sum over the sparse set of occupied directions with
     element pattern and phase `exp(-i 2 pi f S'.r_r)` (121) - linear in channel
     count, no 32 x 32 Cholesky, spatial coherence emerges physically;
  3. for each Doppler bin, convolve `u_rs(T, Gamma_k)` with the analytically
     dilated pulse `x_s(Gamma_k t)` over T (120) - an FFT convolution per
     Doppler bin, using our analytic pulse (with the complex-envelope phase
     factor of (114)).
  This keeps the transmitted waveform in the reverberation (correct matched-
  filter behaviour and frequency coherence, including onsets), which the
  noise-shaping route (130) does not. Limits to respect: single Gamma per
  pulse (geometry change over 1 s at 2 m/s is 2 m - fine at km ranges, check
  at short range); eigenray pairs incoherent; Gaussian only unless the
  per-cell draws are replaced.
  At 6-10 kHz we are at the bottom of SST's intended range: TR's own caveat on
  `delta_pp' delta_qq'` (Lloyd's mirror striations) applies, and PSDDD
  (shared amplitude across pairs) is the documented escape route.
- **P5/P2.7:** free-field 3-D volume point scatterers; nothing in SST's
  layer/sheet machinery applies at 1-10 m.

---

## 11. Open questions and gaps

Needs TR 9407 (not available) - TR 0702 only points to it:

1. `APLSurface` and `APLBottom` backscattering strength; surface bubble
   absorption loss; coherent-loss "simple model of surface roughness".
2. Coherent/incoherent split of the forward reflection coefficient (TR 9407
   Sec. II-6), the forward-scatter intensity impulse response (II.7a), the
   frequency-spread width (II.8), and "Eq. II-43a" (surface Doppler spread).
3. Named sediment parameter sets (`FineSand`, `MediumSand`, `CoarseSilt`...).

Needs other documents TR 0702 defers to:

4. Derivation of the scattering function and its approximations: Goddard
   (1993), APL-UW 9313.
5. Non-Gaussian (K-distributed) reverberation with the DDD/point-scatterer
   methods: "a separate document", unnamed.
6. `McDanielSurface` (bistatic strength and the wind-speed laws for rmsHeight,
   meanSquareSlope, vertical speed), `GilbertSurface`, `JacksonBottom`: only
   citations.
7. Mitchell-McPherson window function: only the citation (IEEE Trans. AES-17,
   1981).
8. "Noiselet" algorithm: "details will be published separately".

Vague or unspecified in TR 0702:

9. Ray-identity heuristics and the interpolation scheme for tabulated
   eigenrays (Sec. 5.7).
10. Root-finding and partitioning of the iso-time locus into Doppler bins
    (Sec. 11.3.2); sample densities; bin-size selection rules beyond "small
    compared with sonar resolution".
11. How many image orders the straight-line model keeps; any amplitude cutoff.
12. FIR filter lengths; `ResampleSignal` anti-alias equations ("not yet
    incorporated", p. 28).
13. How the near-specular part of the scattering function is identified and
    removed when time spreading is on; AR(1) coefficient; tap spacing; how
    multiple bounces are combined (the author notes the multi-bounce shape is
    wrong, p. 104).
14. How a highlight's scattering strength maps to A_T; how DDD/SF methods treat
    ping-to-ping coherence (not discussed).
15. Aspect dependence of targets exists only via `ExternalTarget`.
16. No ambient-noise spectrum or spatial-coherence model anywhere.

Apparent inconsistencies in the text (all pages were legible in the PDF; no
equation was unrecoverable):

17. (18): printed as `d( floor(z/L + 1/2) L )`; dimensionally it should be
    `floor(z L + 1/2)/L`.
18. (76) and (123) write the scattering strength with arguments
    `(S_Sp, S_Rq)` - slowness at the source and receiver, with p/q roles
    swapped relative to the rest of Sec. 10 - whereas (132) uses the slowness
    vectors at the scatterer `(S_Tp, S_Tq)`. The latter is physically what a
    bistatic scattering strength needs.
19. (131) writes `|U_plqs(f_m, r)|^2` with lower-case r (should be R).
20. (134) has `U`, not `|U|^2`, and no 1/dOmega, while (135) multiplies by
    `dtheta dphi`; (129) has `|U|^2` and 1/dOmega. The text after (129) says
    it is equivalent to "Eq. (122)" where (125) is evidently meant. Use (129)
    with (121) and keep the solid-angle bookkeeping self-consistent.
21. `S_l` denotes a cross-section per unit area in Sec. 6.4.2 but must be its
    square root in (132).
22. (61) writes position updates as `(V . S)(t - t0)` (a scalar times time);
    only its consequence (63) is usable.
23. Doppler-spread rule (p. 101) divides by sin(grazing angle); see 3.6. *Settled by
    derivation: the width goes as sin(g), not 1 / sin(g) (Sec. 16.4). The ASIAEX "less than
    10 Hz" remark does not decide it (Sec. 18.2).*
24. (36): image-vector term `2|S_p - B_p| z_R`; re-derive before relying on it.

---

## 12. Targets with aspect dependence, specular glints, and model-driven seabed scatterers

Added with `python/gpusonar/sim/targets.py`. This is our own section, not notes on TR 0702.

### 12.1 What SST has and what we added

TR 0702's targets (Sec. 4 above) are sets of highlights; aspect dependence exists only through
an external program called once per ping with the distance and direction of the projector and
receiver. `HighlightTarget` is that program built in: at each ping `Scene.evaluate` hands every
target the projector position, the receive reference position, the centre frequency and the
sound speed, and gets back positions, complex amplitudes and velocities for its highlights.
These go into the eigenray pairing as ordinary scatterers, so both engines see them.

| SST | Here |
|---|---|
| highlight: strength, position, velocity in the target frame | `Highlight.position`, `target_strength_db` / `amplitude`; velocity from the target's motion (`velocity`, `turn_rate_deg`, or a `trajectory` function) |
| complex frequency-dependent response | `Highlight.response`, reduced to its value and group delay at the centre frequency (the synthesis kernel has one amplitude and one delay per path) |
| reception-to-transmission delay | `Highlight.delay`: the highlight is moved back along the bisector of the two directions by c tau / |s + r|, with its amplitude scaled so the spreading loss stays that of the true place |
| `commonCenter` | `common_center`: the highlight is put on the bisector through the target's origin at the place with its own two-way path length. (SST does this to save eigenray sets; we still compute one set per highlight, so it only reproduces the behaviour) |
| `randomPosition` | `random_position` |
| group number | not needed: every highlight has its own eigenrays |
| `ExternalTarget` | `AspectTable` and the shapes below; any object with `evaluate(PingContext)` can be put in `Scene.modifiers` |

Not carried: the shape of a frequency response across the band beyond its group delay.

### 12.2 Geometric-acoustics shapes

Source: E. Lavia, J. D. Gonzalez, S. Blanc, "Modelling high-frequency backscattering from a
mesh of curved surfaces using Kirchhoff approximation", arXiv:1805.06945v2 (2018). Taken from
it: the Kirchhoff backscattering integral, Eq. (1); the sphere, Eq. (5); the finite cylinder
without end caps, Eq. (6) (which they cite to Gaunaurd 1985); the flat end cap, Eq. (7);
TS = 20 log10 |f|. Everything else in this subsection is [OURS], derived from Eq. (1) and
checked numerically in `tests/python/test_scene_targets.py`.

With s, r the unit vectors from a surface point to the source and the receiver, B = s + r,
and amplitudes as pressure ratios at 1 m (|amplitude|^2 = differential cross section):

```
sphere, radius a          one highlight at  centre + a n,  n = B / |B| (iterated for finite range)
                          amplitude a / 2                      TS = 10 log10(a^2 / 4)   [limit of Eq. 5]
cylinder side, radius a   glint line at the azimuth of B_perp (B without its part along the axis)
                          per unit length  exp(i pi/4) sqrt(a |B_perp| / (4 lambda))
  whole length L, far     L sqrt(a |B_perp| / (4 lambda)) sinc(k L B_par / 2)
  backscatter, theta_n from broadside:
                          |f|^2 = (a L^2 / 2 lambda) cos(theta_n) sinc^2(k L sin(theta_n))   [large-argument form of Eq. 6]
flat element dA           i (1 / lambda) (n.B / 2) dA,   lit when n.s > 0 and n.r > 0
  rectangle, far          (A / lambda) (n.B / 2) sinc(k B.u / 2) sinc(k B.v / 2)
  disc radius a, far      (pi a^2 / lambda) (n.B / 2) 2 J1(x) / x,  x = k a |B_tangential|    [Eq. 7]
```

Phases are for the simulator's exp(+i w t) signals (the conjugate of Eq. (1)'s convention): a
flat element is a quarter period early and a glint line an eighth, relative to a point
scatterer at the same place. With these a large plate sums to the mirror image of the source.

Remarks:

* The cylinder's obliquity factor is cos(theta_n), which is what Eqs. (1) and (6) give. Tables
  of "simple forms" in the sonar textbooks are often quoted with cos^2; that table could not
  be opened here, so nothing is taken from it.
* Eq. (6) as we read it differs from Eq. (1), integrated numerically, by a quarter turn of
  phase; magnitudes agree to 0.3 % out to 45 degrees from broadside and 1.7 % at 60 degrees
  (k a = 42). Magnitudes are tested against Eq. (6), phases against Eq. (1).
* Bistatic use of the flat element with n.(s + r) / 2 is a symmetrised Kirchhoff form: equal to
  Eq. (1) for backscatter, reciprocal, exact at the specular direction, approximate in the sidelobes.
* `resolved: true` replaces a far-field pattern by a row (cylinder) or grid (plate, disc) of
  coherent points at most half a wavelength apart, each with the directions it sees itself.
  The sum is then right in the near field too (range < L^2 / lambda), which is where imaging
  sonars see man-made objects. One ping sees the Fresnel zone about the foot of the
  perpendicular from the sonar; a synthetic aperture along the cylinder sees the line.
* Validity: k a >> 1. The exact rigid sphere (partial-wave series) is within 0.63 dB of a^2/4
  for k a >= 10, 0.23 dB for k a >= 20, 1.3 dB for k a >= 5 (measured in the tests); a warning
  is given below k a = 10. Not here: creeping waves, elastic resonances, edge diffraction
  beyond what the Kirchhoff edges give, multiple reflections between shapes, the sphere's
  finite-range factor (r - a) / r.
* Directions are straight lines from the sonar. With a multipath provider each bounce pair
  gets the amplitude and glint position of the direct geometry.

### 12.3 Seabed scatterers that follow the bottom model

A `seafloor` item with `model: fluid_sediment` keeps the point-scatterer picture of Sec. 5.2
(one complex Gaussian draw per scatterer, kept from ping to ping) but replaces "sqrt(scattering
strength at the ray angles)" by the model of `sim/bottom.py`: per ping each amplitude is

```
g_i / sqrt(density) * sqrt( sigma(g_in, g_out, azimuth) / (sin g_in sin g_out) )
```

with the angles on the straight lines to the projector and the receive reference point, taken
from the scatterer's own normal where the floor has relief. The scatterers keep the Lambert
flag, so the pairing multiplies each eigenray pair by sqrt(sin g_in sin g_out) of that pair:
the direct pair gets exactly sqrt(sigma); a pair with a boundary bounce gets sigma of the direct
angles times Lambert's ratio for its own angles (an approximation, chosen so that neither
engine had to change). The frequency is the centre frequency: the model's change of strength
across the band is not carried. Mean level: `E|amplitude|^2 x density = sigma`, the quantity
the scattering-function reverberation integrates, so the two agree (tested).

## 13. Boundary models from the open literature (substitutes for TR 9407)

Code: `python/gpusonar/sim/bottom.py`, `python/gpusonar/sim/surface.py`, `configs/sediments.yaml`,
`tools/boundary_models_study.py`. Everything here is opt-in; defaults reproduce earlier results.
TR 9407 was not read. Sources could only be opened from arXiv in this environment (journal
sites, DTIC, IOA and CORE were unreachable), which decided what could be confirmed.

Sources opened, and what was taken from each:

| Source | Taken |
|---|---|
| Olson and Jackson, "Scattering from layered seafloors", arXiv:2009.12420 (2020), eqs. (13)-(16), (20) | Jackson's perturbation-theory factor A for a fluid half-space. Not used in the code: a test checks that our own derivation gives the same number. |
| Olson, "A series approximation to the Kirchhoff integral", arXiv:2106.08287 (2021), eqs. (13), (24) and Sec. II.B | The spectrum/covariance convention and the form of the two-dimensional Kirchhoff integral, with the statement that the Kirchhoff and small-slope approximations both use it with the argument (change of vertical wavenumber)^2. |
| Nennouche, Khalighi, Dowhuszko and Merad, arXiv:2603.23727v2 (2026), eqs. (20)-(23) | The Hall-Novarini bubble population (after Keiffer, Novarini and Norton, JASA 97, 1995): all its constants. |
| Brown, Johnson and Brownstead, arXiv:1809.08459 (2018), Table 1 | Two sediment rows (medium sand, very fine silt), attributed there to TR 9407. |
| Bentrem, Sample, Kalcic and Duncan, arXiv:physics/0607146 (2006), eq. (7), Table II | The centimetre form of the roughness spectrum (for unit conversion) and the definitions of the six parameters. |
| Olson, Lyons and Saebo, arXiv:1601.06078 (2016), Sec. III | Statement that the first-order small-slope cross section is a geoacoustic factor times the Kirchhoff integral (supports the form used; no formula printed). |
| Morency and Stilwell, arXiv:2210.06535 (2022), Sec. II-E and II-F | Empirical surface backscattering law and the SEARAY bottom law with bottom types 1-4 (they quote D. Kraus's lecture notes). No validity range is given there. |

Our own derivations (each tested against an independent calculation):

- Kirchhoff cross section, prefactor |V|^2 / (8 pi) (q^2 / qz)^2 times the Kirchhoff integral.
  Checks: equals perturbation theory for small relief near the specular direction; the
  scattered energy over the hemisphere is 0.88-1.00 of |V|^2 (placeholder sand, 30-300 kHz,
  20-70 degrees incidence; 0.81-1.03 for the "combined" model).
- Structure function constant of a power-law spectrum (checked against the integral).
- The Kirchhoff integral for a power-law structure function, evaluated on a rotated path in
  the complex plane (checked against direct quadrature and the closed form for gamma2 = 3).
- Small-slope form: perturbation factor times the Kirchhoff integral / (2 pi qz^2).
- Composite roughness: the split wavenumber (k x small-scale rms height = 0.5, our choice),
  the large-scale slope variance, the Gaussian slope average with shadowed facets dropped.
- "combined": the small-slope result averaged over the large-scale slopes.
- Resonant-bubble extinction 2 pi^2 a_R^2 n(a_R) / k (checked by integrating damped-bubble
  cross sections over radius) and the per-bounce loss as two slant crossings of the layer.

Not found in any source that could be opened, so not implemented or left as a parameter:

- More named sediments than the two rows now in `configs/sediments.yaml` (medium sand and very
  fine silt, read from Brown, Johnson and Brownstead, arXiv:1809.08459, Table 1, who attribute
  them to TR 9407; the owner allowed arXiv papers that cite it). Olson, Lyons and Saebo,
  arXiv:1601.06078, Table II gives generic rock only as an elastic solid, without roughness or
  volume parameters, so it is not a row. The paper's water values are not printed: 1000 kg/m3
  and 1500 m/s are assumed for the ratios.
- The handbook's formulas for surface bubble loss, surface and bottom backscattering strength,
  surface forward loss and the Kirchhoff/composite interpolation: no arXiv paper found prints
  them (Bentrem et al., arXiv:physics/0607146, print only the six-parameter list and the
  spectrum convention, their eq. (7), used for `bottom.w2_from_cm4`).
- Hamilton's regressions, Mourad and Jackson (1989), Williams and Jackson (1998), Jackson,
  Winebrenner and Ishimaru (1986), Thorsos (1988, 1990), Hall (1989), Ainslie (2005), Dahl's
  papers and McDaniel's review: none could be opened (pubs.aip.org, ieeexplore.ieee.org and
  core.ac.uk answer automated requests with a browser challenge).
- The published interpolation between the Kirchhoff and composite results, and the published
  choice of the composite split: ours are documented in `bottom.py`.
- A physical rough-surface plus bubble-layer backscattering model: only the empirical law is in.

Known weakness: the bubble loss law is 2 to 8 times the dB of the law arlpy implements
(`arlpy.uwa.bubble_surface_loss`, used as an oracle only) between 10 and 100 kHz at 10 m/s,
and the gap grows with frequency. It is an upper estimate above about 10 kHz.

## 14. Reverberation geometry and statistics as implemented

What `sim/reverb.py` and `sim/reverb_bistatic.py` do, against Sec. 5 above. [OURS]
throughout: the derivations here are ours; TR 0702 supplies eqs. (63), (68), (71), (89),
(96), (103) and the structure of Sec. 11.2-11.3, nothing else.

### 14.1 What the default (monostatic) generator models

Established by reading the code and by tests (`tests/python/test_reverb_bistatic.py`):

| Item | Modelled by default | How |
|---|---|---|
| Transmit beam pattern | yes | power pattern at each path's launch direction at the sonar, turned to the sector's azimuth |
| Receive element pattern | yes, the first element's, for all | as above, on the return path (reciprocity) |
| Ray elevation in the patterns | at the platform (launch), not at the boundary | verified with a surface-bounce path that leaves upwards and arrives at the bottom travelling down |
| Scattering strength angles | grazing angles at the boundary of each leg | backscatter only (no bistatic azimuth) |
| Receiver motion | Doppler per sector, each frequency its own `2 (v_h . u_az) f / c` (`doppler: per_frequency`, the default since 2026-11-27; **before, one shift `2 (v_h . u_az) fc / c` at the centre frequency for the whole sector, wrong away from fc**, 14.7; `doppler: centre` keeps it) | horizontal velocity, as if every path were horizontal: no `cos(elevation)`, no vertical velocity |
| Transmitter position and velocity | no | one provider call from the array centre serves both legs |
| Arrival elevation in the steering | no | plane wave from the sector's azimuth in the horizontal plane |
| Boundary | flat, uniform | |
| Statistics | Gaussian | |

So of the three limits in the old "Simulator limits" line, "stationary platform" and
"omnidirectional projector" were out of date (D-43 lifted them), and "monostatic" was
missing.

Two properties of the default that the work turned up and that are left as they are (old
results must not change):

- `reverberation_power` puts each ring into its nearest time bin, which leaves a ripple
  between neighbouring bins of the expected power (measured -1.4 to +1.7 dB on a 1 ms
  grid). The mean over a few bins is right (0.006 dB).
- The generator's delays and its interpolation to the record's rate are ideal (sinc)
  operations at a reduced rate. Where the pulse's spectrum is not zero at that rate's
  Nyquist frequency (CW: sidelobes about 28 dB down) one sample's response falls only as
  1/distance, so the strong start of a record leaks into its weak far end, forwards and
  (the series being periodic) backwards round the period. Negligible while the power
  falls by less than about 50 dB across the record; measured on a 30 m - 3 km record
  (100 dB): +7 dB over 50-75 % of the record, +25 dB over 90-97 %. `band_taper: true`
  removes it (within 0.2 dB to the end of that record); see 14.5.

### 14.2 Bistatic geometry (`geometry: bistatic`)

The directional form of the scattering function, (129) with the receiver factored out as
in (121): cells of the boundary are binned by two-way time and by arrival direction at
the receiver.

```
cells:      polar grid about the receiver's ground point: azimuth sectors phi_m (width dphi)
            x rings r_i (width dr = c dt / 4)
per cell, receive eigenray p, transmit eigenray q:
  T      = T_q + T_p
  dP     = |a_q|^2 |a_p|^2 S(g_q, g_p, phi_b) B_s(u_Sq) B_r(u_Rp) r_i dr dphi
  phi_b  = angle between the horizontal directions of the incident and scattered waves
           (pi = backscatter, 0 = forward)
  f_d    = f / c (V_S . u_Sq + V_R . u_Rp)
  u_Sq, u_Rp = unit vectors along the rays leaving the transmitter / receiver towards the cell
```

`dP` is shared linearly between the two time bins next to `T`. Binning by `T` is the
integral over SST's iso-time locus `A_knu` of (131): for straight rays the cells of one
bin lie between two ellipses (the boundary plane cut by spheroids of constant
`R_1 + R_2` whose foci are the two platforms; circles when the platforms coincide).
Nothing in the code constructs the ellipse. `g` are the grazing angles at the boundary
(the scatterer-end slowness vectors of (132); cf. inconsistency 18 in Sec. 11).

Doppler: (71) with slowness vectors `S = -u / c` (gradient of the travel time with respect
to the platform's position) is `Gamma = (1 + V_R . u_Rp / c) / (1 - V_S . u_Sq / c)`, and
`f_d = (Gamma - 1) f` to first order in `v / c`. Scatterer Doppler `gamma` (72) is not
modelled (the boundary is fixed in the world).

Stratified-medium shortcut: with a flat boundary in a horizontally stratified medium the
eigenrays of a leg depend only on the horizontal distance from its platform. The receive
leg is one provider call along the rings; the transmit leg is one call along a table of
distances half a ring apart, looked up by nearest entry with its delay corrected by
`(d - d_table) x horizontal slowness` (exact to first order by Snell's law). Cost is
independent of the number of sectors in provider calls and `sectors x rings x K_q x K_p`
in arithmetic.

Components: contributions are collected into (azimuth sector, bin of the receive ray's
elevation at the receiver, bin of total Doppler shift) - see 17.5; the first version had
no Doppler bin, which was a defect. A component has its power against time, the
power-weighted mean of its `u_Rp` (its arrival direction, with elevation) and the
power-weighted mean of its `f_d`. The generator draws one complex Gaussian sequence per
component - the `g_s` of (127)-(128). Within an elevation bin of 20 degrees (the default,
9 bins) the direction is that of the bin's mean ray; raise `n_elevation` close to the
sonar if that matters. Components more than 120 dB below the strongest are dropped.

The generator (NumPy and C++) then delays each component to each hydrophone by
`offset . u / c` with the full 3-D `u`, and shifts it by its `f_d`, pulse included, as
before.

Limits that remain: flat boundary, stratified medium, eigenray pairs incoherent
(`delta_pp' delta_qq'` of (76)), one Doppler shift for the whole pulse of each echo (no
range walk, the "short pulse" assumption of Sec. 11.2.1), the first receive element's
pattern for all, and the sector must be narrow compared with the transmitter's
height over the boundary where the transmitter is far from the receiver
(`azimuth_subsamples`). Chapman-Harris (and every backscattering law of `sim/surface.py`:
`kraus_surface`, `bubble_layer_surface`, `searay_bottom`) is a backscatter fit, made bistatic, whatever
the bistatic azimuth, by the geometric mean of the two backscattering strengths, TR 0702 Sec. 6.4.2's
rule, since A3 (`docs/references/CONFORMANCE.md` Sec. 1.1; `surface.bistatic_strength`). Before A3 it
was used at the mean grazing angle (`bistatic_rule: mean_angle` on the item keeps that): for
Chapman-Harris at 9.9 kHz and 8 m/s (`sst_pursuit`) the mean-angle rule is 0 / +1.7 / +3.6 / +5.9 dB
above the geometric mean for the pairs 5/5, 5/20, 5/40, 5/80 degrees. The two are equal for equal
angles, so only pairs of paths that meet the boundary at different angles move: in `sst_pursuit` those
with a bottom-bounced leg, and the same holds for a monostatic sonar over a bottom (one path direct, the
other bottom-bounced), so every scenario with a surface law and multipath moves, not only bistatic
items. Measured at A3 (one ping, the surface-law items alone, no targets or noise, `mean_angle` ->
`geometric_mean`, whole record / worst twentieth of it): `flank_12km` -1.28 / -1.33 dB,
`flank_env_gravel_30m` -0.98 / -1.06, `flank_patrol` -0.91 / -1.05, `flank_sst_shallow` -0.08 / -1.43,
`fls_120k_transit` -0.01 / -0.35, `fls_170k_traffic` -0.01 / -0.15, `fls_330k_transit` -0.00 / -0.08. Dahl (1999) eq. (13) is a published bistatic bubble term; the geometric mean is the closer of the
two rules to it (0.3-5 dB), neither reproduces it.

### 14.3 Range-varying boundary (`strength_map`)

A factor on the scattering strength as a function of world position, applied per cell.
The boundary itself stays flat (bathymetry would change the eigenrays). From a scenario:
a table of dB against range, optionally azimuth, about a fixed origin.

### 14.4 K-distributed reverberation (`statistics: {model: k, shape}`)

TR 0702 says SST's point-scatterer and DDD methods can make K-distributed reverberation
and gives no method (Sec. 8 above). Ours is the compound representation: each resolution
cell's power is multiplied by a gamma variate `tau` of unit mean and shape `nu`, then the
complex Gaussian speckle is drawn as usual. Intensity `I = tau x E` (E exponential):

```
E{tau^n} = prod_{k<n} (1 + k/nu)         (gamma, unit mean)
E{I}     = mean power (unchanged)
E{I^2} / E{I}^2 = 2 (1 + 1/nu)
E{I^3} / E{I}^3 = 6 (1 + 1/nu)(1 + 2/nu)
```

(elementary moments; `nu -> infinity` is Rayleigh). A cell is `cell_time` long (default
1 / pulse bandwidth) and one azimuth cell wide (default wavelength / array extent: about
two of the generator's sectors); all components of one azimuth cell share the texture.
A hydrophone or beam that sums N cells of equal power sees `2 (1 + 1/(N nu))`, so an
omnidirectional hydrophone is close to Rayleigh and a beam is not: the statistics after
beamforming come out of the array structure, as the levels do. `shape` has no default
(a property of the seabed to be measured or assumed). What is not modelled: correlation
of the texture between pings (each ping draws its own) and between neighbouring cells.

**The shape from a density (`scatterers_per_m2`, `patches_per_m2`; sonar-6fc).** What is
unknown comes first: the density. Abraham and Lyons (2002, read; REFERENCES section 6) give
the rule but no density for any seabed; they estimate the shape from reverberation data. So
the key has no default and a value must come from data (a measured shape divided by the
cell's area, for instance). The rule: n scatterers of exponentially distributed amplitude in
a cell give a K envelope of shape alpha = n / 2 (their eq. 15); n patches of exponentially
distributed area give alpha = n (eq. 19). Our `shape` is their alpha: their eq. (12)-(13) is
the product of a gamma variate of shape alpha (unit scale) and complex Gaussian speckle of
variance lambda, which is ours after dividing the gamma by its mean alpha; and their envelope
moments, eq. (28), E{Y^i} = lambda^(i/2) Gamma(1 + i/2) Gamma(alpha + i/2) / Gamma(alpha), equal ours,
E{tau^(i/2)} E{|Z|^i} with tau of shape nu, at alpha = nu for every i, so
E{I^2} / E{I}^2 = 2 (1 + 1/alpha). The test also matches the exceedance of their eq. (7) with
the integral over our texture to 1e-5 down to 1e-8, and recomputes their Sec. IV example:
alpha = 10 puts the threshold at Pfa 1e-6 1.685 dB above Rayleigh's (printed 1.7), alpha = 5
2.694 dB (printed 2.7).

The cell (ours): the generator lays the texture in cells of `cell_time` (as realised: whole
samples at the reduced rate) from the first two-way time, and over groups of whole azimuth
sectors of width w (`cell_azimuth_deg`, by default wavelength / array extent of the receive
hydrophones at the centre frequency: the receive array's nominal beamwidth, rounded to whole
sectors). Cell k spans two-way times t1..t2, slant ranges r = c t / 2. For straight paths from
a point a height h above a flat boundary, the horizontal range is R with R^2 = r^2 - h^2, so
the boundary between r1 and r2 inside w has area

```
A = w / 2 (R2^2 - R1^2) = w / 2 (r2^2 - r1^2) = w r_mid (r2 - r1)      (r1 >= h)
```

with R clipped to 0 below h. The grazing angle cancels exactly: the ring is 1 / cos(grazing)
wider than the slant extent c dt / 2 and cos(grazing) nearer than r. Each cell's shape is then
density x A / 2 (scatterers) or density x A (patches): proportional to range, to the azimuth
width and to the cell's length (1 / bandwidth by default), and the same in every azimuth
group. Cells the boundary is not yet reached in (A = 0) have no texture (exactly 1). The mean
power is unchanged in every cell (unit-mean gamma), and large shapes (thousands, up to 1e12
tested) go smoothly to 1; small shapes are drawn as they are (unit mean; a shape of 0.02 has
variance 50).

Below one scatterer (shape 0.5) or one patch (shape 1) per cell the K distribution is still a
distribution, but the paper's model, a fixed count n per cell, no longer describes the cell
(most such cells would hold none): the simulator warns when a cell with power beyond the first
one the boundary is reached in holds fewer than one, and makes the reverberation anyway.

Limits: the height h is the array centre's above the flat `boundary_z`; with `bathymetry`
(relief) h = 0 is used, the slant-range form. Refraction and bottom-bounce paths do not enter
the area (a cell is defined by straight-path two-way time). `geometry: bistatic` uses the same
monostatic-equivalent range c t / 2 from the receiver: for separated platforms the true
iso-time locus is an ellipse and the cell is larger by roughly 1 / cos of half the bistatic
angle, which this does not take in. The texture is independent from cell to cell and from
ping to ping: the paper states that the second-order statistics (correlation between samples
at two times) are not established, so no correlation model is adopted. Multipath makes the
envelope more Rayleigh-like (their Sec. III-C); here every path pair arriving in a cell shares
that cell's texture.

### 14.5 Leakage along a long record (`band_taper`, `guard`)

See 14.1. `band_taper` multiplies the pulse's spectrum by 1 below a quarter of the
generation rate and a raised cosine from there to Nyquist (the rate is at least four times
the pulse's band, so the band is untouched), which makes the spectrum continuous round
Nyquist and the delay/interpolation responses fall fast; two pulse lengths of silence
are generated after the record to keep the remaining wrap-round out. Both engines get
the same tapered pulse.

### 14.6 Property tests (Sec. 9 above)

`tests/python/test_reverb_statistics.py`, on both engines:

| Property | Set-up | Closed form | Measured |
|---|---|---|---|
| (89) | power Gaussian in two-way time, sigma_T = 20 ms | sigma_f = 7.958 Hz | 7.971 Hz |
| (96) | sonar at 3 m/s, arrivals Gaussian in azimuth about broadside (0.1 rad), 10 kHz tone of 0.5 s (its own autocorrelation divided out) | sigma_t = 39.79 ms | 40.06 ms |
| (103) | arrivals Gaussian in sin(theta), sigma = 0.08, 10 kHz | sigma_d = 0.2984 m | 0.2973 m |
| replica-correlation gain | LFM, 20 ms, 0.5 / 1 / 2 / 4 kHz | 3.01 dB per octave | 2.73, 3.01, 3.13 dB |
| K moments | nu = 0.5, 2, 10 | m2 = 6, 3, 2.2 | 6.01, 3.00, 2.19 |

### 14.7 The Doppler of the reverberation was one shift at the centre frequency (found and fixed 2026-11-27) [OURS]

**What was wrong (every record before 2026-11-27; now `doppler: centre`).** Every azimuth sector of the monostatic
generator, and every component of the bistatic one, was shifted as a whole by its Doppler computed at the record's
centre frequency fc, `d = 2 (v . u) fc / c` (`sim/reverb.py` `_series_numpy`, `libs/sim/src/reverb.cpp` `arrival`,
the CUDA sum through `ReverbShapeKernel` and `ReverbPulseKernel`): the sequence and the pulse both multiplied by
`exp(2 pi i d t)`. The echo of a still scatterer seen from a moving platform is the pulse time-scaled by
Gamma = 1 - dT/dt (TR 0702 eqs. (63)-(64), Sec. 8.3, confirmed: "a spectral line at f_S is received at
f_R = Gamma f_S"), so a line at f should move by `2 (v . u) f / c`. The old law is exact at fc only; at f it is off by
(f - fc) / fc of the shift. Where it bit:
- a tone away from the band's centre: on the 4.0-6.6 kHz train of `flank_12km_large_submerged_tone` (fc 5.3 kHz)
  the 6.5 kHz tone saw the still water at 5.3 / 6.5 = 0.815 of its physical ridge; the live chain's notch (branch
  `notch`) sits at the physical ridge, and the tone path's false detections on target-free pings (22 to 25 in 4 pings
  on the device) lay on the scaled ridge (`docs/tasks/DOPPLER.md` GL.8 on branch `notch`). Measured on the beamformed
  record (the GL.8 host scene: `flank_long_range` with that train, 1.5 m/s along the line, a Lambert bottom 50 m
  below, image sources, three seeds, eight beams at 10-25 deg either side; the +-30 deg beams take in the 6.5 kHz
  grating lobe at 32.4 deg and are left out): ridge over the physical shift 0.817 under `centre`, **1.007** under
  `per_frequency` (residual rms 0.10 and 0.12 Hz).
- the band's edges of a wide sweep: 4-6 kHz about 5 kHz, 20 % of the shift; 6-10 kHz about 8 kHz, 25 %. At 1.5 m/s
  that is 2 Hz (4 Hz) at the edges, against the 1 s sweep's resolution of 1 Hz.
- a narrow band (FLS 110-130 kHz, 10 ms; a CW at fc): within the pulse's resolution (edge error x T = 0.27 to 0.53).

The targets' echoes were already exact (`synth_kernel.hpp`: the emission time solved per sample, "envelope and
carrier both time-scaled"; `tests/python/test_pulse_train.py::test_a_moving_targets_echo_carries_the_doppler_on_both_segments`),
as are the one-way sources and the projector's direct sound (`sim/sources.py`: "Doppler is the exact time scaling").
So before the fix the reverberation and the echoes of one record obeyed different laws on a wide band.

Which generators had the approximation: the monostatic and bistatic scattering-function reverberation, and so every
reverberation item that goes through them (bottom, surface, the `volume` sheet, `fluid_sediment` and every strength
law; the moving scatterers' mean shift and Doppler lines of 17.2-17.3 too: each component's shift is computed at fc,
and the new law scales them alike). Not: the time-spread taps (`sim/timespread.py`: each tap is an eigenray with its
own range rate, synthesised by the exact kernel), the direct sound and one-way sources (exact), the point-scatterer
seafloors and targets (exact), the basin's late tail (no Doppler at all, 26).

**The law now (`doppler: per_frequency`, the default since 2026-11-27, the owner).** Each row's pulse is time-scaled by
Gamma = 1 + d / fc as well as shifted: `q(s) = p(Gamma s) exp(2 pi i d s / fs_low)`, s the signed sample of the pulse
(its transform is periodic), so that the baseband frequency f_b of the pulse (passband fc + f_b) comes out at
Gamma f_b + d, i.e. at Gamma (fc + f_b): every frequency its own shift (derivation ours; first order in v / c like the
shift it replaces, which is what the bistatic components already carry). `p(Gamma s)` is the pulse's own samples
interpolated by a Blackman-windowed sinc of 2 x 8 taps (ours: below -75 dB of the peak for tones up to a sixth of the
generation rate, which holds the band within an eighth). The scatterers' delays are not moved (no range walk within
a ping, as before) and the scaled pulse carries 1 / Gamma of the energy (0.01 dB at 4 m/s): the power against time
is unchanged (`test_reverb_doppler.py::test_per_frequency_keeps_the_level_against_time`: within 0.05 dB in blocks
over 6 seeds, 0.005 dB over the record). A still platform without moving scatterers is bit for bit the same under
either law (no shift, nothing scaled). Cost: the per-sector work is the same two transforms as before plus one
interpolation of the pulse (16 multiply-adds a pulse sample); the old code already transformed a shifted pulse per
sector, so nothing that was shared becomes per sector. Measured generator time on the host, one ping's items, four
calls each on an idle core: `fls_120k_transit` C++ 1.92 -> 1.95 s (1.0 x), NumPy 2.77 -> 3.10 s (1.1 x);
`flank_far_mover` (image sources) C++ 3.2 -> 3.6 s (1.14 x), NumPy 5.4 -> 7.5 s (1.4 x). Inside whole scene runs on a
shared machine: 0.8 to 1.5 x, `sst_pursuit` (bistatic, many components, 20 m/s) 1.44 x. On the device the scaled pulse
is one more element-wise kernel step (16 taps and three double-precision sine-cosine pairs a pulse sample; estimate,
not measured: milliseconds a call on an L4, beside the transforms).

| Measured (ours) | `centre` (before) | `per_frequency` (now) | closed form |
|---|---|---|---|
| one lit sector at 22.5 deg, 3 m/s, Hann tones 4.5 / 6.5 kHz about 5.5 kHz (`test_reverb_doppler.py`, both engines and the batched form) | 20.28 / 20.41 Hz | 16.63 / 24.01 Hz | 16.63 / 24.02 Hz |
| 6.5 kHz tone's ridge on the 4.0-6.6 kHz train, beamformed, over 2 v sin(b) f / c | 0.817 | 1.007 | 1.000 |

Before -> after on the shipped scenes (the record of the moved default; package revdop, `docs/DECISIONS.md` entry of
that day): every one of the 21 scenes with a moving platform and boundary reverberation, thinned as `tools/gallery.py
--quick` thins, 1 or 2 pings and 2 target-free pings, the same seed and eigenrays under both laws. The largest change
is the tone scene's compressed reverberation, systematically 1 to 7.8 dB LOWER in the beams 6-18 deg off broadside
(both pings; the ping-to-ping scatter of one law is +-6 dB of both signs), where the tone's own-motion shift now
reaches past the 1 s Hann tone's first null (2 Hz) sooner. Elsewhere the level against time and the beamformed
compressed level move by less than one ping's own scatter (whole record 0.001 to 0.11 dB). Scenes with a still
platform or no boundary reverberation: identical record hashes on both engines (8 scenes checked).

## 15. Sampled transmit waveforms and the variable-delay resampler

Code: `python/gpusonar/sim/waveform.py`, `libs/dsp/src/pulse_compression.cpp`
(`build_arbitrary`). Tests: `tests/python/test_sampled_waveform.py`. Source for
everything quoted from SST: TR 0702 Sec. 4.1 (eqs. 3-6), Sec. 4.3 (the script on
p. 20-21), Sec. 4.5.1 (eqs. 14-19), Sec. 4.6.3 (eq. 29), Sec. 8.3 and 9.1 (eqs. 63, 68).

### 15.1 What is carried where

A sampled pulse is a complex envelope b about a carrier F on a uniform grid:
`q(u) = A Re{ b(u) exp(2 pi i F u) }`, `0 <= u <= T` (TR 0702 eq. 4 without the
sqrt(2): our envelopes have unit peak, and A is the record's `amplitude`).

The record format already has what processing needs: `waveform_type = 3`
(arbitrary), `replica` (real samples) and `replica_sample_rate`. We store the real
passband pulse `Re{ b exp(2 pi i F u) }` there, sampled at 4 x the top of the band
unless configured, with `f_start`, `f_stop` = the occupied band (their mean is F)
and `duration` = T. Pulse compression recovers b from it (analytic signal, mixed
down by F), resamples it at the record's rate with the hypothesis' time scale, and
correlates as for the analytic pulses. Nothing was added to the record.

Cost: the replica is stored with every ping (as float64 in the file). A 1 s pulse
at 6-10 kHz is 40 001 samples; a 1 ms pulse at 270-330 kHz is 1 321.

### 15.2 Echo synthesis

Per (path, channel) the kernel's own steps are kept (Sec. 10, "Analytic-pulse
synthesis vs SST"): exact arrival times of the start, middle and end of the pulse
from the moving transmitter, scatterer and receiver; emission time u(t) as the
quadratic through them. The closed-form pulse is replaced by

```
echo(t) = a g(f) b(u(t)) exp(2 pi i F u(t))          [x exp(-2 pi i f_mix t) for a baseband record]
```

with b interpolated between its samples. This is SST's `VarDelay` (14) with
`T_c(t) = t - u(t)`, except that the delay comes from the exact solve at every
output sample instead of linear interpolation of a slow delay track. Doppler is
therefore a time scaling of envelope and carrier together, with range curvature
across the pulse; the first-order factor (63)/(68) is reproduced (15.4) but not
used.

Interpolation is on the envelope, not on the passband signal, so the band
occupancy `alpha` of (19) is `bandwidth / envelope rate` (0.125 by default) whatever
the carrier. For speed it is done in two stages: the windowed sinc once, onto a
table 8 times finer than the envelope's samples (`table_factor`), then a four-point
cubic in that table at each output sample. (SST tabulates the coefficients on a grid
512 times finer and takes the nearest, eq. 18; we tabulate the signal.) The measured
errors in 15.4 are with both stages.

Loss that depends on frequency (absorption, both beam patterns) cannot use an
instantaneous frequency, which a sampled pulse does not have. It is applied in
frequency: the envelope is split by triangular weights about `gain_knots + 1`
frequencies across the band, and each part takes the gain at its frequency, i.e. the
gain is piecewise linear in frequency. This is the first step towards SST's FIR
filter per path (22); the split parts are cut to the pulse's own length, so a gain
that changes fast across the band smears less than it should at the pulse's ends.

*Superseded by Sec. 19.1: the C++ kernel now synthesises sampled pulses on the host (CUDA
written, to be verified on a GPU), and NumPy is the reference engine. The paragraph below
is as first written, and its timings are of the NumPy path.*

Engines: NumPy only. The C++/CUDA kernel (`synth_kernel.hpp`, mirrored in the
`.cu` file) evaluates closed-form pulses in a plain-data struct with no array
argument; giving it a replica means a device buffer and a second kernel. A sampled
pulse therefore always runs in NumPy for the echo step (path pairing and
reverberation keep their C++ engine): the record's `extra_json` says
`{"gpusonar": {"echo_synthesis": "numpy_sampled"}}` and asking for the CUDA backend
or `engine="cpp"` warns once. Measured on 4 cores, 300 scatterers x 128 channels,
1 ms pulse at 1.25 MHz (fls_300k): 18-22 s with beam patterns, 7 s omnidirectional,
against 1.0-1.4 s for the analytic kernel. Scenes of 10^5 scatterers are out of
reach until the kernel is ported.

One difference from the analytic kernel, found by the closed-form Doppler test: the
kernel's fixed-point solve for the arrival time stops after 3 passes on the outbound
leg and 4 on the return leg, each pass gaining a factor v/c. The residual is
`(R/c) (v/c)^3`: 0.14 us for a target closing at 12 m/s at 400 m, which is 0.007 rad
at 8 kHz (measured 6.9e-3 relative error against the closed form with 3 passes,
7e-8 with 8). The NumPy sampled path runs 8 passes. The analytic kernel was left
as it is. (Sec. 19.2: the pass counts are now parameters; the analytic default is still
(3, 4).)

### 15.3 The interpolator against TR 0702 eq. 19

TR 0702 gives the rule `M >= 2.5 / (1 - alpha)` for the Hann-windowed sinc (17) and
no error figure. Measured response of our implementation of (17) as a continuous
filter (worst of: departure from 1 inside `alpha` x Nyquist; leakage of the spectral
copies outside):

| alpha | M at the rule | error at the rule | at half the rule | at twice the rule |
| --- | --- | --- | --- | --- |
| 0.5 | 6 (SST's default order 5) | -39.1 dB | -11.2 dB (M = 2) | -54.3 dB |
| 0.8 | 14 | -33.6 dB | -13.1 dB (M = 6) | -54.6 dB |
| 0.9 | 26 | -29.4 dB | -13.1 dB (M = 12) | -54.6 dB |

So the rule marks where the transition band clears the signal, and buys 2-3 %
amplitude error; the Hann window's error then falls slowly with M (its sidelobes
decay as 1/f^3). We keep (17) as an option (`interp_window: hann`) and use a
16-tap Kaiser window (shape 12, chosen by this measurement, not from a table) by
default: -117 dB for alpha up to 0.5, where 16-tap Hann gives -62 dB.

The `VarDelay` script (two tones at 220 and 440 Hz, 8 kHz real samples, delay
1.00 ... 2.0 s over 5 s) is reproduced: the tones sit at `n f1 (1 - dT/dt)` in each
second within 0.02 Hz, and the output equals `x(t - T(t))` within 5.1e-3 (M = 6,
Hann), 2.3e-4 (M = 16, Hann), 1.5e-6 (M = 16, Kaiser).

### 15.4 Measured accuracy

- Sampled copy of a Tukey-tapered LFM against the analytic LFM (sas_auv,
  omnidirectional, no absorption, moving sonar), relative rms difference of the
  record against envelope samples per cycle of bandwidth: 1.25 -> 1.3e-2,
  2 -> 1.9e-4, 4 -> 1.4e-5, 8 -> 2.4e-6, 16 -> 1.3e-6 (float32 floor). Same for
  real and baseband records.
- The same with rectangular edges: 1.5e-2 (2x), 5.6e-3 (8x), confined to the
  pulse's ends. A pulse that switches on abruptly is not band-limited, so its
  samples do not define it there; taper the pulse or accept the edge error.
- With beam patterns and absorption (frequency-domain gain against gain at the
  instantaneous frequency): 8.5e-4 (fls_300k, BT = 60), 4.8e-4 (flank_32, BT = 80).
- Every tier (free field, image source with and without time spread and
  reverberation, sediment, Bellhop eigenrays), real and baseband: 1.3e-4 to 3.8e-4.
- Doppler: echo of a two-burst wideband pulse from a target (or sonar) closing at
  12 m/s equals `b(Gamma (t - t0)) exp(2 pi i F Gamma (t - t0))` with Gamma from
  (68) within 7e-8; a carrier-shift-only model is wrong by 0.88.
- Phase codes at 7.5 kchip/s in a 15 kHz band: compressed peak at the two-way delay
  within 1/50 chip and equal to the echo amplitude within 2 %; peak sidelobe
  -21.9 dB (Barker 13; -22.3 dB for ideal chips) and -22.3 dB (127-chip
  m-sequence; -23.0 dB for ideal chips). The difference is the band limit.

### 15.5 Limits

- Emission time is a quadratic through three exact arrival times, as in the
  analytic kernel: exact for constant radial speed, second order in acceleration
  and bearing change across the pulse.
- A CW pulse (zero stated bandwidth) cannot be given as `sampled`; use `cw`.
- The live C++ chain and the WAV sidecar reader do not build sampled pulses
  themselves; they process a record that carries one.


## 16. Angle and frequency spreading of bounce paths; several bounces [OURS]

TR 0702 has time spreading and a slow (AR(1)) change of the tail; it has no angle spreading
("not yet", p. 93), takes its frequency-spread width from TR 9407 (not read), and says its
multi-bounce shape is wrong (p. 104). What follows is derived here, not transcribed; it is
implemented in `sim/timespread.py` (options; all were off by default when this was written,
and `multi_bounce: convolve` of 16.5 has since become the default) and tested in
`tests/python/test_timespread.py`. The only things used from TR 0702 are the relations
between a Gaussian spread and a coherence width, eqs. (89), (96), (103), and the remark that
the ASIAEX surface Doppler spread was "less than 10 Hz" (p. 98), as a sanity bound.

Model: the boundary is a set of tilted mirrors (facets) with Gaussian slopes, variance mss/2
per axis; one bounce, r1 and r2 the path lengths before and after it, g the grazing angle,
q = 1/r1 + 1/r2, (x, y) a facet's position from the specular point, x along the path.
For the sea surface, mss from the wind is the slope of the long waves, Dahl 1996 eq. (A7),
0.0046 ln(2.1 U^2) (since docs/references/CONFORMANCE.md A4; the Cox-Munk total 0.003 + 0.00512 U
before, `slope_law: cox_munk_total`): everything below that scales with mss shrinks by 1.4 to 2.2
at 1.5 to 10 m/s, the angles by the root of that.

**16.1 Geometry.** To second order the path through (x, y) is longer by
`c tau = (x^2 sin^2 g + y^2) q / 2`: ellipses of equal delay, 1/sin g longer along the path.
With `(x sin g, y) = rho (cos psi, sin psi)`, `rho^2 = 2 c tau / q`: seen along the ray the
ellipse is a circle. The facet reflects source to receiver if its slopes are
`s_x = x sin(g) q / 2`, `s_y = y q / (2 sin g)`.

**16.2 Angles.** The tap of excess delay tau leaves the source `rho / r1` from the specular
ray and arrives `rho / r2` from it: `angle^2 = 2 c tau r2 / (r1 (r1 + r2))` at the source.
Its place on the circle has density `exp(kappa cos 2 psi)`,
`kappa = (c tau q / 4 mss)(1 / sin^2 g - 1)`. With Gaussian slopes the angles are Gaussian,
variance `2 mss (r2 / (r1 + r2))^2` in the vertical plane and `sin^2 g` times that across it.
By (103) the tail's coherence across an aperture is `exp(-d^2 / 2 sigma_d^2)`,
`sigma_d = lambda / (2 pi sigma_S)`, sigma_S the rms spread of the direction cosine along
the aperture: `sigma_v cos g` for a vertical line, `sigma_v sin g` for a horizontal line
across the path. Limit: the turn must stay inside the grazing angle (the code stops a turn
towards the horizontal at 0.9 of the ray's elevation); shadowing is not modelled.

**16.3 Decay time.** The same slopes give `tau = 2 (s_x^2 + s_y^2 sin^2 g) / (c q)`, mean
`T = mss (1 + sin^2 g) t1 t2 / (t1 + t2)`. TR 0702's rule of thumb is `2 mss t1 t2 / (t1 + t2)`:
the same at normal incidence, twice as long at low grazing angles. The shape is not an
exponential but `exp(-tau (a + b) / 4ab) I0(tau (a - b) / 4ab) / (2 sqrt(ab))`,
`a = mss t1 t2 / (t1 + t2)`, `b = a sin^2 g`. (`decay_time: facet`, the default since D-85; `rule_of_thumb` stays selectable. Correction 2026-11-20: this note said "the default stays the rule", which was true before D-85.)

**16.4 Frequency.** A boundary displaced by zeta changes the path by `-2 zeta sin g`: the
field is `exp(i chi zeta(t))`, `chi = 2 k sin g`. For Gaussian zeta of rms height h and rms
speed v the scattered part has correlation `exp(-Gamma^2)(exp(chi^2 C(t)) - 1)`, C the
height correlation, so the second moment of its spectrum is exactly
`sigma_nu^2 = (2 f v sin g / c)^2 / (1 - exp(-Gamma^2))`. Rough boundary: Gaussian spectrum
of rms width `2 f v sin(g) / c` (the pdf of the facets' vertical speeds). Nearly flat:
the wave spectrum, width `v / (2 pi h)`. This settles note 23: the width goes as sin g, not
1/sin g. By (96) the coherence time is `1 / (2 pi sigma_nu)`. A bottom has v = 0. The
sonar's own motion: with angle spreading each tap has its own direction, hence its own
Doppler shift from the kernel, `f V . (u_tap - u_specular) / c`, rms about
`2 f V sin(g) sqrt(mss / 2) r2 / ((r1 + r2) c)` for motion along the path - TR 0702's
"speed of the reflection point x sqrt(mss)" within a factor `r2 / (sqrt(2) (r1 + r2))`.
What the default process gives: one gain per tap per ping (ping-to-ping fading only, no
spread within a ping). `doppler: true` makes each sinusoid of the process a ray with its
own shift, so the same process runs through the ping. (Such rays were first paired in NumPy
with a warning; the C++ pairing now carries a range rate per ray, Sec. 19.3.)

**16.5 Several bounces.** Each bounce: `c_i delta(tau) + (1 - c_i) h_i(tau)`. A path: the
convolution. Tail energy `1 - prod c_i`, mean `sum (1 - c_i) T_i / (1 - prod c_i)`; two
rough bounces of equal T give `tau exp(-tau / T) / T^2` (zero at the specular delay, peak
at T), where one exponential of mean 2T is highest at once and has rms spread 2T instead of
sqrt(2) T: the error TR 0702's author describes. (`multi_bounce: convolve`, the default
since the owner's decision recorded in `DECISIONS.md` D-82; `sum` is the earlier rule.)

**16.6 The exact Kirchhoff tail of a surface bounce** (`decay_time: kirchhoff_go`, opt-in; added
2026-11-26, `docs/references/surface_forward_scatter_dahl_1996_2004.md` WP3; tests
`tests/python/test_kirchhoff_go.py`). What does not hold first: Dahl 1996 eq. (13), "the sum over the
surface equals a flat mirror within 0.25 dB", does not hold for our quadrature at Dahl's own low-grazing
geometries (-0.35, -0.62, -0.40 dB at Table I sets 1, 2, 5B with s_LA; -0.02 to -0.13 dB at sets 3, 4,
5A; computed, an independent grid sum agrees within 0.01 dB): the taps keep the flat mirror's energy and
take only the shape from geometric optics. With the wind's eq. (A7) slope the across-path coherence of GO
is 19-28 % short of Table I at sets 2, 3, 5A, 5B (with s_LA it is 3-20 % short at all six, within the note's 20 %); the facet closed
form, whose q = sqrt 2 happens to sit nearer Dahl's fitted 1.348, is within 20 % with (A7). Near one end of
a long low-grazing path (f = r1 / (r1 + r2) of a few thousandths, grazing a few degrees) GO is longer than
the facet tail and heavy-tailed (6-9 facet means at f = 0.002, 0.5-5 degrees): far surface points are seen
at nearly the source's own grazing angle and need a tilt of only about g / 2; shadowing, which would remove
most of them, is not modelled.

Model (Dahl 1996 eqs. (4), (7)-(10); the quadrature, table and sampler are ours). One bounce, unfolded
(the other boundaries flat mirrors), lengths in units of r1 + r2: a surface point P carries the intensity
`sigma_geo / (R_i^2 R_s^2) dA` re the flat mirror, `sigma_geo = sec^4(gb) exp(-tan^2 gb / mss) / (4 pi mss)`,
`tan^2 gb = (alpha^2 + beta^2) / gamma^2`, `2 (alpha, beta, gamma) = k_i - k_s`, at the excess path
`R_i + R_s - 1`. The curves of equal excess path are the sections of a prolate spheroid (foci: the source
and the receiver's image) by the surface: ellipses that contain the specular point. In the stretched
coordinates `(x sin g, y) = rho (cos psi, sin psi)` the curve's rho at each psi is the positive root of a
quadratic, and the intensity per unit delay is `int sigma_geo / (R_i^2 R_s^2) rho / (sin g dDelta/drho) dpsi`
(midpoint rule, 128 steps over a half circle; spectrally accurate for this periodic integrand). Delay
grid: 240 steps even in sqrt(delay) to 30 facet means, then 160 even in log(delay) to an excess path of
2 (r1 + r2). Stored per node of (grazing: 31 values 0.25-90 degrees; f: 17 values 0.002-0.5, f and 1 - f
give the same delays) as the delay at 257 energy levels (`1 - (1 - t)^3`), computed on first use for each
slope (3.7-8 ms a node, measured here under load). The tail's mean and variance are those of the
interpolated quantile function, linear between levels, so taps built from it carry exactly that mean.

Checks (all `tests/python/test_kirchhoff_go.py`): an independent sum over a 1 m x 0.25 m grid of the
surface gives the same energy (0.3 %) and mean delay (1 %) at Table I set 1; the table is within 2 % of
the direct quadrature in mean and in the 0.5, 0.9, 0.99 quantiles between nodes; the GO mean equals the
facet form `mss (1 + sin^2 g) t1 t2 / (t1 + t2)` within 1 % at 45-89 degrees and within 0.5 % at
20 degrees for a small slope; at the Dahl 2004 52 m geometry the facet mean is 1.57 times GO's.
Against the papers (figure readings, +-1 dB): Dahl 2004 Fig. 3c at 52 m, 1.00 dB rms with S_L = 0.15 and
1.38 dB with eq. (A7) at 7 m/s (tolerance 2 dB, the note's WP3; the note computed 1.0);
Dahl 1996 Fig. 2, 2.92 dB rms with s_LA and 2.52 dB with eq. (A7) at 7.6 m/s (tolerance 3.5; the note
computed 2.9); Table I kd*/(2 pi) with s_LA within 20 % at all six sets (-2.9 to -19.6 %).

Taps: one rough bounce, an interval of delay each (the last everything later) at the interval's mean delay,
spanning three GO means or the GO tail's own `tail_quantile`; several rough bounces as for `facet` (16.5),
GO bounces entering the convolution as their energy in each tap's cell. Directions (`angle_spread`): the
tap's surface point is drawn on the exact curve of its delay with the curve's own weights; the tap leaves
the source towards it and arrives from it, so launch and arrival are one facet's (followed to the surface
and back in the test to 1e-6 of the delay). The bottom keeps the facet tail. Cost (measured, 2000 points,
6000 surface-bounce paths, 6 taps, another job running): 52 us a path against 17 us for `facet`, 187 against
75 us with `angle_spread`; the first call of a slope adds the table's nodes (286 here, about 1 s).

---

## 17. Reverberation: moving scatterers and a seabed with relief

Additions to Sec. 14 (`sim/reverb_bistatic.py`, `sim/reverb_relief.py`, `sim/bathymetry.py`).
[OURS] except where an equation of TR 0702 is cited.

### 17.1 What TR 0702 says about scatterer Doppler

Only this: the total Doppler of an echo is split into the platform factor `Gamma_pq` (71)
and the scatterer factor `gamma` (72); every cell "is assumed to contain scatterers with a
distribution of Doppler shifts due to scatterer motion" (for the bottom, a delta function at
1; Sec. 10.1); `gamma` is "treated as an independent variable" and the scattering strength
is a density in it (76); the scattering function is accumulated in bins of the total
Doppler `gamma Gamma_pq` (129). No distribution of `gamma` is given for the surface or the
volume (those are in the boundary models SST takes from TR 9407, which we do not have).
Sec. 10.6.2 gives the consequence we test against: a Gaussian spread `sigma_gamma` gives a
coherence time `1 / (2 pi f sigma_gamma)` (96).

### 17.2 Mean velocity

With `a_q`, `a_p` the unit vectors of travel, on arrival at the cell, of the transmit-leg
ray and of the receive-leg ray traced from the receiver, the slowness vectors at the
scatterer are `S_Tq = a_q / c`, `S_Tp = a_p / c` (gradients of each leg's travel time with
respect to the scatterer's position), and (72) is

```
gamma = (1 - V_T . a_q / c) / (1 + V_T . a_p / c)  ~  1 - V_T . k / c,     k = a_q + a_p
f_d(cell) = f / c (V_S . u_Sq + V_R . u_Rp)  -  f / c V_T . k
```

`|k| = 2` for backscatter; `k -> 0` in forward scatter (a scatterer moving along the
bisector plane does not change the path length). `a` comes from the eigenrays' arrival
vectors, so for a bounce path it is the direction at the cell, not at the platform.

### 17.3 Random motion: the Doppler spread

One scatterer with velocity `v` is shifted by `-f/c v . k`. For independent Gaussian
velocity components the shift is Gaussian with

```
sigma_f^2 = (f / c)^2 ( sigma_iso^2 |k|^2 + sigma_w^2 k_z^2 )
```

`sigma_iso` per axis for scatterers moving in every direction (`rms_speed`), `sigma_w` for
a boundary that heaves (`rms_vertical_speed`): for backscatter at grazing angle g,
`2 f sigma_iso / c` and `2 f sigma_w sin(g) / c`. `wind_speed` sets `sigma_w` to the rms
vertical speed of a fully developed sea (`acoustics.rms_surface_vertical_speed`, the second
moment of the Pierson-Moskowitz spectrum; the same quantity `sim/timespread.py` uses for
the forward bounce). Treating the heaving surface's scatterers as moving with the surface's
vertical velocity, Gaussian, ignores the orbital (horizontal) part and the Bragg waves'
own phase speed; the horizontal part can be put into `rms_speed`, a mean drift into
`velocity`. Nothing is derived from the wind beyond `sigma_w`.

Each component (direction) carries the power-weighted mean of `sigma_f^2` over its cells.
The generator then splits the component into Doppler lines: offsets uniform over +-3
`sigma_f`, Gaussian weights summing to 1, rescaled to the exact variance, spaced no wider
than half the pulse's resolution `1 / T` (at most 41 lines; one line when
`sigma_f T < 0.05`). Each line is an independent Gaussian sequence with its own shifted
pulse - the bins in total Doppler of (129). Within a pulse length the lines are not
resolvable, so the echo of a cell decorrelates as `exp(-2 pi^2 sigma_f^2 s^2)` (measured:
39.4 ms against 39.8 ms from (96) at 0.3 m/s, 10 kHz). Mean power is unchanged (the
weights sum to 1). Cost: the number of sequences multiplies by the number of lines.

Ping to ping: this method draws new sequences every ping, so reverberation is already
uncorrelated between pings - right whenever the ping interval is much longer than
`1 / (2 pi sigma_f)` (always, with any surface motion), wrong for a still sonar over a
still bottom (Sec. 14, unchanged).

Platform pitch and heave in the component path: each platform's full velocity vector is
projected on its own ray (elevation included), so heave is exact to first order (tested:
2 f w / c straight down). Attitude rates (the velocity of an element from pitch rate times
its lever arm) are not included: the array is given its centre's velocity.

### 17.4 Relief

`bathymetry` gives the bed's depth D(x, y) (NED, positive down). Per cell of the polar grid
about the receiver's ground point:

```
R        = (x, y, D)
n        = (D_x, D_y, -1) / sqrt(1 + |grad D|^2)          into the water
dA       = r dr dphi sqrt(1 + |grad D|^2)                 the facet's area
sin g_q  = -a_q . n,   sin g_p = -a_p . n                 <= 0: the facet is turned away, no return
phi_b    = angle between a_q - (a_q.n) n  and  -a_p + (a_p.n) n     (pi = backscatter)
T        = T_q(R) + T_p(R),   direction and Doppler from the rays to R itself
```

Eigenrays are asked for at the cell itself, so nothing is interpolated along range (the
flat code's one-line-per-leg shortcut does not apply). Exactness:

- direct and surface-reflected legs: exact for straight rays (the cell is a point in the
  water, and its images in the surface are images);
- legs with a bottom bounce before the cell: not image paths over relief. Left out by
  default. What that costs was measured on a level bed (60 m of water, sonar 40 m above
  the bed, bottom reflection 0.5, surface -1): 0.0 / 0.2 / 2.5 / 4.5 / 5.2 / 5.5 / 5.6 dB
  in successive 40 ms from 60 ms, that is negligible to about two water depths of range
  and 5-6 dB beyond five. `bottom_bounces: flat` keeps them with the earlier bounces off
  the provider's flat bottom and the last incidence on the true facet (exact on a level
  bed; elsewhere an approximation whose error is not bounded here);
- with Bellhop the bathymetry goes to Bellhop: one run per azimuth sector with the depth
  profile of that bearing (N x 2-D), all paths kept, blocking by relief done by the ray
  trace. Transmitter and receiver must be over one ground point. No out-of-plane
  reflection.

Shadowing: a cell is hidden from a path's apparent origin (the platform, or its image in
the surface) when nearer relief stands above the straight line to it. Computed from a
horizon about each origin: along 4 x sectors (at least 720) bearings, the running minimum
of (depth below the origin) / distance; a cell is visible when its own slope is not above
that minimum at two steps nearer, plus 0.2 mrad. Straight rays only.

A level bed given as bathymetry runs the flat code (bit-identical). A uniformly sloping
plane is the flat problem seen from the perpendicular heights: the two codes agree to
0.001 dB.

Point-scatterer scenes take the same description (`seafloor` item): the bed's depth and
normals, amplitudes scaled by `(1 + |grad D|^2)^(1/4)` because the points are drawn per
horizontal area. The scene does not shadow its seabed with its own relief (only listed
occluders shadow), so the two methods differ behind a ridge.


### 17.5 Components are keyed by Doppler (a defect, found by the validation package, fixed)

The first bistatic generator keyed a component by (azimuth sector, elevation bin of the
receive ray) and gave it one shift: the power-weighted mean over every pair of eigenrays
and every two-way time arriving from there. Two things were wrong with that. Pairs with
different transmit legs but the same receive ray shared a shift, where (71) gives each pair
pq its own; and the shift of one direction could not change along the record, so late,
strong returns set the Doppler of early, weak ones (seen in the Pursuit example: the
return by the bottom changed the spectrogram 0.4 s before it could arrive).

The key now has a third part, a bin of the total Doppler shift `(Gamma_pq gamma - 1) f`:
SST's "perception space" of travel time, total Doppler and direction (eq. 129, with its
remark that typically few Doppler cells per direction are occupied). Bins span every shift
the speeds allow (`f v / c` per platform, `2 f v / c` for scatterers, 5 % margin), are half
the pulse's resolution wide (`0.5 / T`: within a pulse nothing finer can be told apart),
and are at most `max_doppler_bins` (128) in number, widening if they would be more. A
contribution goes to the component of its own shift whatever its paths and its time; the
component's shift is the power-weighted mean of what fell into it, so it is within half a
bin of every contribution. Only components that receive power exist (they are found as
the cells are summed), so the count is a few per direction, not `bins x directions`. With
nothing moving there is one bin and the components, and the realisations, are as before;
with motion the realisations of the bistatic mode changed.

The random-motion lines of 17.3 are applied to each component afterwards, as before.

The shift itself is now the factor of (71) and (72), not its first-order form (the
difference is `(v / c)^2 f` in size: 3.6 Hz at 20 m/s and 9.9 kHz).

## 18. Validation against TR 0702 itself [OURS]

`tools/sst_validation.py` runs what TR 0702 lets one check, end to end (scenario -> records ->
processing), and prints one row per statement of the report (`--out`; the last run is in
`docs/figures/sst_validation.md`, its numbers in `sst_validation.json`). The assertions are in
`tests/python/test_sst_validation.py`. Sec. 9 above said what is reproducible; this is what was
done about it. Nothing here was taken from any source but TR 0702's own text.

**18.1 The two worked examples.** `configs/scenarios/sst_pursuit.yaml` (Sec. 3, Fig. 2) and
`sst_asiaex.yaml` (Sec. 12.2-12.6, Figs. 3-5) hold what the report prints and, under
`unconfirmed`, values of our own for everything it does not (speeds, depths, beams, pulse
length, wind and levels for Pursuit; depths, sound speed, ping interval, sediment and the wind
laws for ASIAEX). They are not numerical reproductions of the figures. Each feature the text
describes is checked as a number against a closed form for our geometry:

- Pursuit: the ridge of the surface reverberation against `f (1 + 2 v cos(angle) / c)` at each
  time (the "hook"); the onset of the first return with a bottom-reflected leg at `2 D / c`;
  the echo of the three highlights against eq. (66) with eq. (68), sample by sample; the echo
  below the reverberation in level and apart from it in Doppler.
- ASIAEX: arrival times and levels of the five eigenrays against eqs. (36)-(38); identical,
  crisp pulses without time spreading; tails and ping-to-ping variation with it; decay times
  against the rule of thumb of Sec. 12.4; the surface Doppler spread; the two-bounce tail.

A simulator of echoes has no one-way source (SST's `DirectSignal`). The ASIAEX path is made
with a relay: a point of -20 dB strength 0.1 m from the projector, so that the transmit leg
is 0.1 m long and (1 / 0.1) x 0.1 = 1 leaves the return leg alone.

**18.2 What the examples showed.**

- *One Doppler per component is wrong for pairs of different eigenrays (a defect when this
  was written; fixed since by keying components by Doppler bin, Sec. 17.5, and the two tests
  below are no longer xfail).*
  A reverberation component is (azimuth sector, elevation of the receive ray) with one Doppler
  shift, the power-weighted mean over every transmit path and every time that arrives from
  there (Sec. 14, "typically one Doppler cell per direction" taken literally). With several
  eigenrays per leg, pairs that share a receive ray share a shift: in Pursuit the return with a
  bottom-reflected transmit leg and a direct receive leg is given the Doppler of the direct
  pair, and where the direct pair sits in a null of the beam it is given the bottom pair's.
  The second is visible as a change of the record a second before any bottom path can arrive.
  Two tests are marked xfail for it. Eq. (71) gives each pair pq its own factor; the cure is a
  Doppler bin (or the transmit path) in the component's key.
- *The reverberation's Doppler is first order in v / c.* At 20 m/s and 9.9 kHz it is 3.6 Hz
  below eq. (71), a quarter of the resolution of a 0.1 s pulse; echoes use the exact factor.
  (No longer so in bistatic mode: Sec. 17.5 uses the exact factor.)
- *Eq. (36) is right as printed* (item 24 of Sec. 11): it equals a leg-by-leg unfolding for
  every sequence of up to three bounces, and so do (37), (40), (41) against the provider.
- *The "less than 10 Hz" of Sec. 12.3 does not settle note 23.* For our ASIAEX geometry the
  spread is 0.3 Hz (AR(1) half-width) or 0.7 Hz (Gaussian rms) with sin(g), and 6.5 Hz with
  the rule as printed on p. 101 (1 / sin(g)): all under 10 Hz. Sec. 16 derives sin(g).
- *`multi_bounce: sum` and the remark on p. 104.* TR 0702 does not say how SST combined two
  bounces; it says the result is "too high immediately after the pulse and too low later".
  Our `sum` (one exponential with the summed mean delay) has that error when both bounces
  scatter. With the ASIAEX bottom as printed (rmsHeight 0.012: 93 % coherent on the
  surface-bottom path, with the longer decay) its error has the other sign: all the scattered
  energy is given the bottom's delay although 7 % of it met a rough bottom. `convolve` is the
  one to use where the two boundaries differ.
- *Not in the simulator, so not checked:* a one-way source (the target's radiated noise in
  Pursuit; tonals), K-distributed noise, the removal of near-specular reverberation when time
  spreading is on, a near-specular surface scattering model (Figs. 3-4, panels 3-5).

**18.3 Closed forms through the whole simulator.** `sst_echo_level.yaml`: the compressed echo
of a 7 dB highlight is SL - 2 TL + TS in free field, and each of the six groups of eigenray
pairs of an image medium has the level and delay of eqs. (36)-(38) and (66); a moving highlight
through a sampled pulse and the Doppler bank. `sst_sediment_reverb.yaml`: reverberation of
`medium_sand` against `sigma(grazing) pi c T / R^3`, as scattering-function reverberation and as
point scatterers; signal-to-reverberation after pulse compression against
`TS - 10 log10(sigma pi c R / B)`, 3 dB per octave. Numbers: `docs/figures/sst_validation.md`.

## 19. Sampled pulses and per-ray Doppler in the C++ engine; the arrival-time pass count

This supersedes the "Engines: NumPy only" paragraph of Sec. 15 (echo synthesis) and the
NumPy pairing fallback of Sec. 16 (`doppler`). Nothing here is from a source: it is a port
of our own NumPy code, checked against it and against closed forms.

**19.1 Sampled pulses in the kernel.** `synth_kernel.hpp` has a second pair function,
`pair_sampled`, used when the waveform type is Arbitrary. It is the analytic pair function
with the closed-form pulse replaced by a table read, and follows `sim/waveform.py
synthesize_into` (now the reference engine) step by step:

- the same three arrival times and emission-time quadratic `u(t)`;
- the carrier phase `F u(t)` (less the mixer's phase) is exactly quadratic in the sample
  index, so the kernel's phasor recurrence (re-seeded every 16 samples) has no truncation
  error for it;
- the envelope is read from the fine table of Sec. 15 (windowed sinc onto a grid
  `table_factor` = 8 times finer, built once in NumPy by `SampledWaveform.kernel_table`)
  with the same four-point cubic, clamped the same way;
- loss that depends on frequency: the table holds the `gain_knots + 1` parts of the envelope
  (triangular weights in frequency) and their sum. The gain is evaluated at each knot
  frequency per (path, channel) exactly as before; each sample is
  `sum_i g_i b_i(u)`. NumPy forms `sum_i g_i b_i` over the whole table for each
  (path, channel) and then interpolates; the kernel interpolates and sums per sample. The
  two are the same linear expression, so there is no modelling difference to bound, only
  rounding. When the gain does not vary across the band (to 1e-12) the kernel multiplies the
  summed envelope instead; NumPy decides that for a whole block of paths, the kernel per
  pair, which again changes rounding only.

The table is plain data handed to the kernel as a pointer in its parameter block
(`sim::EnvelopeTable`); the CUDA driver uploads it and points the device copy of the
parameters at the upload. Host and device run the same kernel body.

Not ported: `table_factor: 0` (the windowed sinc at every output sample) and more than 32
`gain_knots`; those waveforms run in NumPy with a warning and the `numpy_sampled` note. The
note is no longer written when C++ ran.

Measured, C++ against NumPy, relative rms of the record
(`tests/python/test_sampled_engine.py -s`, 47 cases: every tier, real and baseband, beams
and absorption, 0/3/8 knots, phase codes, HFM, stepped FM, 12 m/s closing, board clock
errors, platform acceleration): 1.2e-9 to 4.9e-7, worst single sample 3.4e-7 of the peak.
That is float32 rounding: the kernel adds each path into the float32 record as it goes,
NumPy sums in double and rounds once (the largest figures are the cases with the most
paths per sample). Independent of NumPy: a table of ones reproduces the analytic CW pulse
exactly, a ramp envelope is read to 2e-12, and three weighted bands give the weighted sum
of the knot gains (`tests/cpp/test_sim_synth.cpp`, `test_sampled_engine.py`).

Time (4 shared cores under load from other jobs, 300 scatterers x 128 channels, fls_300k,
1 ms pulse; best of 3): with beams and absorption 17.7 s NumPy -> 2.4 s C++ (analytic
kernel 0.8 s); omnidirectional 2.8 s -> 0.54 s (analytic 0.32 s). The remaining factor
of 3 over the analytic kernel with beams is the nine-band sum at every sample
(36 complex table values against one closed-form envelope).

**19.2 The pass count of the arrival-time solve.** The kernel finds when sound emitted at
u meets the moving outbound point, then the moving receiver, by fixed-point passes
`t <- u + r(t) / c`; each pass gains a factor v/c. It has always run 3 passes outbound and
4 on return. The counts are now parameters (`SynthParams::arrival_passes_out/back`,
`arrival_passes=(out, back)` in Python). For a target closing at 12 m/s
from 400 m, 8 kHz CW, against the closed form (echo at `f (c + v)/(c - v)` from
`2 R / (c + v)`), relative rms = phase error in rad:

| passes (out, back) | (3, 4) earlier default | (4, 4) default | (4, 5) | (5, 5) | (8, 8) |
|---|---|---|---|---|---|
| error | 6.9e-3 | 5.5e-5 | 5.5e-5 | 4.4e-7 | 3.7e-8 (float32) |

The default's error is the outbound residual `2 pi f (R/c)(v/c)^3` (6.9e-3 predicted); it
grows with range, frequency and the cube of speed, and is a constant phase offset of the
echo (the Doppler factor itself is right). One more outbound pass removes it to 5.5e-5.
Sampled pulses use (8, 8), as the NumPy reference does. Analytic pulses ran (3, 4) until
the owner chose (4, 4) as the default (D-83): records of moving scenes change at the 1e-3
level or below, static scenes not at all. Cost of the passes alone: 0.33 us (3, 4) to 1.2 us (8, 8) of core time per
(path, channel) pair, against 40 us or more for a pair with a 1 ms pulse in the window:
about 2 % at most, and not resolvable in whole-ping times on the loaded machine.

**19.3 Per-ray range rates in the C++ pairing.** `sim::two_way_paths_doppler` takes a range
rate per eigenray on each leg and returns a velocity for each end of each pair,
`v_q = v_scatterer + rate_out * launch_out`, `v_p = v_scatterer + rate_back * launch_back`
(the same arithmetic as the NumPy branch, in the same order). The kernel already had a
velocity for each end of a path (`SynthPath::q_velocity`, `p_velocity`), on host and
device, so nothing downstream changed. `flank_sst_spread` gives a bit-identical record
through the C++ pairing and through the old NumPy one.

---

## 20. One-way sources, near-specular removal, non-Gaussian noise, bubble loss [OURS]

### 20.1 One-way sources (`sources:`, `sim/sources.py`)

SST's `Source` + `DirectSignal` (TR 0702 Secs. 7-8) and its radiated-noise signals (Sec. 4.6:
Gaussian noise with a spectrum, harmonic families eq. 29, any pulse). A source has a
trajectory (the target description of `sim/targets.py`) and one or more signals. Eigenrays
are found from the array's reference point to the source and travelled backwards, exactly as
the return leg of an echo, so every provider works, the time-spread wrapper with its taps,
angle and Doppler spreading included. Each ray is an apparent source `p` with velocity `w`:
the image's (vertical velocity mirrored once per bounce), corrected along the ray so that its
range rate equals the source's speed along the ray where it leaves the source, plus the ray's
own path-length rate.

Doppler is time scaling, exact: the emission time `u` of the sound an element at
`R + V t` receives at `t` solves `|p + w u - R - V t| = c (t - u)`, a quadratic with the root

```
s = t - u = (-A.w + sqrt((A.w)^2 + (c^2 - w^2) |A|^2)) / (c^2 - w^2),   A = p + w t - R - V t
```

and `du/dt` along a straight ray is TR 0702 eq. 63, `(1 - V_R.n/c) / (1 - V_S.n/c)`.

What runs where. A pulsed signal (`type: waveform`, any waveform of the simulator) runs in
the echo kernel unchanged, host or CUDA: the kernel's path is projector -> q -> p -> element,
and a one-way path is that path with a null first leg. The projector is made omnidirectional
and `q = tx + r0 (e - v/c)` rides with it (r0 = 1 m, e any unit vector, v the platform's
velocity): the first leg is then exactly r0 long whatever the motion, `p` is the apparent
source, the 1 m of delay and the emission time are taken out through the record's start time
(with the mixer phase `2 pi f_c shift` for a baseband record), spreading over 1 m is 1, and
absorption over 1 m is put back at the centre frequency (the residual across a band is
alpha'(f) x 1 m, below 1e-4 dB). Continuous signals (noise, tonals, a file) run in a
streaming synthesiser in NumPy: `s(t)` exactly at knots 4 ms apart per (ray, channel), linear
between (error s'' h^2 / 8, about 1e-12 s); tones evaluated analytically at `u`; sampled
signals read at `u` with the windowed-sinc interpolator of Sec. 15, as real samples or as a
complex envelope about the record's carrier; absorption per frequency at each ray's mean
range. There is no C++ or CUDA streaming synthesiser.

Measured (tests/python/test_oneway_sources.py): kernel pulse against streamed tone with
source and receiver both moving, inside the pulse: 5.5e-5 relative (float32); level against
SL - 20 log r - alpha r: within 0.01 dB; image arrival times within one sample; tonal Doppler
against eq. 63: within 0.02 Hz of about +100 Hz (first order is more than 0.3 Hz off); Lloyd's mirror over 28
depths: within 1 % of `|exp(ikr1)/r1 - exp(ikr2)/r2|`; noise spectrum level at the hydrophone
within 0.25 dB in the mean.

A passive capture is a scenario with `pings.transmit: false`: the same record, of the
length of the receive window, with no echoes, reverberation or transmit reference. The
record schema is unchanged; `sonar_live --passive` and `core.doa_passive` read it.

The ASIAEX example used a -20 dB relay 0.1 m from a projector on a lever arm to fake the
one-way path; it now uses a source. Same 20 pings, relay / source: arrival time error
0.20 / 0.19 us, level error 0.0025 / 0.0026 dB, tail decay 2.946 / 2.945 ms (surface) and
7.693 / 7.694 ms (bottom), ping-to-ping std 1.876 / 1.881 dB (surface), Doppler width
0.3105 / 0.3109 Hz. The relay's outbound multipath (55 dB down) is gone.

### 20.2 Near-specular reverberation when time spreading is on (`exclude_specular`)

TR 0702 (Sec. 12.1, 12.4) removes "the near-specular parts of the reverberation" when
`doTimeSpread` is on and does not say how they are delimited (open question 13). Our
partition comes from the facet model of Sec. 16: a boundary of rms height h with Gaussian
slopes of total mean-square slope s2. Geometric optics on those facets gives the strength

```
lobe = |R|^2 / 4 (|q|^2 / q_z^2)^2 exp(-(q_x^2 + q_y^2) / (q_z^2 s2)) / (pi s2),   q = n_out - n_in
```

whose integral over scattered directions is `|R|^2 sin g_in` (all the incident energy; by
quadrature to 1 %). The tail of a time-spread bounce holds `(1 - exp(-G^2))` of the
flat-boundary energy, so the part of the strength it duplicates is
`(1 - exp(-(k h q_z)^2)) lobe`; the reverberation item uses `max(strength - that, 0)`.

Bookkeeping, source and receiver over the boundary (tests/python/test_reverb_specular.py):
removed reverberation / tail energy = 0.999, 0.996, 0.992 at 49 degrees grazing for
s2 = 0.005, 0.02, 0.045, and 1.09, 1.33, 1.65 at 9 degrees (the lobe is then as wide as the
grazing angle; geometric optics sends more down range than the flat-boundary energy the
tail conserves). With a strength made of that lobe on a Lambert floor: (coherent + tail) +
reverberation with the removal = coherent + all scattering to 1 %; without it the excess is
the tail energy exactly (over 1 dB of the total in the test's geometry). A strength with no
lobe (Lambert) loses under 12 % of its own energy and under 1 % of the tail.

When it applies. Reverberation is the sonar's pulse scattered once by a boundary. A tail
duplicates it only when the same pulse also arrives one way over the bounce: a separate
transmitter given as a source (the ASIAEX set-up) with a bistatic reverberation item.
Tails on the bounce legs of target echoes are boundary-and-target scattering, which no
reverberation item holds. So the key is opt-in, never automatic. Backscatter is untouched
(2.7e-4 of Lambert -27 dB at 60 degrees, under 1e-10 to 50 degrees) except at normal
incidence, where the lobe is the nadir return of a down-looking sonar: nothing else in the
simulator carries that, so a monostatic item refuses the key with a warning.

### 20.3 Non-Gaussian ambient noise

TR 0702 Sec. 4.6.2: `KNoise` is white, single-channel, "a fresh, independent K-distributed
random number for each sample", coloured afterwards by a filter (which, it notes, moves the
result back towards Gaussian). `receiver.ambient_noise.statistics: {model: k, shape}` with
no correlation time is that: kurtosis `3 / shape` for a white spectrum (tested to 6 % for shape 0.5, 2
and 8), about 1/16 of it after a filter 1/16 of the band
wide, and less after the mixing that gives an array its isotropic coherence. With
`correlation_time` it is the compound form used for reverberation (Sec. 14.4): the Gaussian
noise, spectrum and coherence included, times the square root of a unit-mean gamma variate
held over cells that long. The spectrum is unchanged at resolutions coarser than
1 / correlation_time; with `common: true` (default: a burst reaches every hydrophone) the
coherence matrix is exactly the Gaussian one; with `common: false` it falls by
`(Gamma(nu + 1/2) / Gamma(nu))^2 / nu`. An infinite shape is bit-identical to Gaussian.

`{model: alpha_stable, alpha}`: independent symmetric alpha-stable samples by Chambers,
Mallows and Stuck as printed in arlpy's `stable.rnd` (BSD). At alpha = 2 the formula is
`2 c sqrt(w) sin(p)` identically, a Gaussian of variance 2 c^2. For alpha < 2 there is no
variance: the configured spectrum sets the scale c = sigma / sqrt(2), sigma^2 the band power
of the Gaussian noise of that spectrum. White in band, independent channels; no colouring.

### 20.4 Bubble loss per surface bounce

Adopted (owner's ruling): `apl_1994`, `1.26e-3 / sin(g) U^1.57 f_kHz^0.85` dB for U >= 6 m/s
and the 6 m/s value times `exp(1.2 (U - 6))` below, read in arlpy 1.9.3
(`uwa.bubble_surface_loss`, BSD) and in UnderwaterAcoustics.jl (`surface_reflection_coef`,
MIT, which cites TR 9407 II-21). Neither states a range or a cap.

Our own derivation (`hall_novarini`), re-checked. (1) Unit: the source's eq. 24 and Fig. 9
give 4.7e7 bubbles/m^3 at the surface at 13 m/s, which needs n in m^-4; ours integrates to
4.67e7. (2) Air fraction at 2 m: 0.76e-7 at 10.5 m/s against 1e-7 quoted from Walsh and
Mulhearn in arXiv:physics/0006060 (and 0.15e-8 against 1e-8 at 6.2 m/s). (3) Radii: 33 to
330 um for 100 to 10 kHz, inside 10 um to 1 mm. (4) Extinction: integrating the full
damped response of every radius (Commander-Prosperetti as printed in arXiv:2410.14415
eqs. 6-9; damping 0.052 / 0.074 / 0.105 at 10 / 30 / 100 kHz, of which radiation is 0.0136)
gives 1.43 / 1.35 / 1.23 times the resonant approximation: 7 % from the resonance lying 2 to
5 % below Minnaert, the rest from bubbles smaller than resonance absorbing through viscous
and thermal damping (4 to 21 % of the total). So the derivation was not too high; if
anything low. (5) Refraction: the layer is slow (1490.6 m/s at the surface at 10 m/s,
30 kHz); Snell shortens the path by 9 % at 10 degrees and removes the need for the 2 degree
floor (63 dB at 2 degrees instead of 107). (6) Saturation: an opaque layer returns what its
bubbles scatter back, about `(w/2)(1 - m ln(1 + 1/m))` of the incident energy (single
scattering in a half-space; w = 0.11 to 0.19 the scattering share of extinction,
m = sin g): 13 to 15 dB down at 10 degrees. Models `hall_novarini_layer` (4 + 5) and
`hall_novarini_screened` (+ 6, an upper bound: it counts all directions).

Per bounce at 10 m/s, 10 degrees, dB:

| kHz | hall_novarini | layer | screened | apl_1994 |
|---|---|---|---|---|
| 10 | 4.35 | 5.51 | 4.87 | 1.91 |
| 30 | 21.6 | 26.5 | 13.1 | 4.86 |
| 100 | 101.7 | 120.1 | 14.5 | 13.5 |

The two laws cross near 6 to 8 m/s (ratio 0.4 to 2 from 3.5 to 100 kHz at 6 m/s) and part
with wind (ours U^3 times a layer depth that grows with U; adopted U^1.57) and frequency
(f^1.4 against f^0.85). What remains unexplained is a real disagreement between this
population with linear bubble acoustics and a law fitted to sea measurements; the likely
cause is patchiness (the mean of exp(-T) over patchy clouds is far above exp(-mean T)),
which no opened source quantifies.


## 21. Noise fitted to a recording, and time spreading against measured channels [OURS]

Two additions that take their inputs from measurements instead of models. Sources opened for
this section, and what was taken from each:

- APL-UW TR 0702, Sec. 4.6.1 eqs. (23)-(26) and Sec. 4.6.2 (extracted text): the factor of the
  cross-spectral matrix, the Gaussian synthesis, the window condition, and the argument that
  heavy tails must be made in the time domain and filtered.
- NoiseModels.jl (org-arl, MIT), `src/gaussian.jl`, read in full: the "mixing coefficients on
  independent innovations" form. Its estimator (BFGS on lagged covariances) is not used.
- alpha-SGNm (A. Mahmood, BSD 3-clause), `asgn.m` and README, read: the sub-Gaussian
  construction (Gaussian vector times the root of a positive alpha/2-stable variate). Its
  alpha-SGN(m) sampler and tables are not used.
- Underwater Acoustic Channel Repository (UACR): the documentation site's file specification
  and channel pages (MIT), the paper arXiv:2609.03207 (Li, Chitre, Cuji, Preisig, Singer,
  Stojanovic, van Walree, 2026; Secs. II.D, IV), and data files from Zenodo
  doi:10.5281/zenodo.21287414 (CC BY 4.0). Taken: the file layout, the innovations convention
  (alpha-stable of scale 1/sqrt 2), the description of the SPACE'08 geometry and of the
  estimator. The project's replay and noise code was not read.

No coefficient in the code comes from memory of a paper: Kanter's formula for positive stable
variates and the log-moment formulas are tested against their defining properties.

**21.1 Noise model fitted to a recording** (`sim/noise_fit.py`, `tools/fit_noise.py`).
The model is `x = B * eta`: white innovations through mixing filters whose transfer matrix
satisfies `B B^H = S fs`, `S` the two-sided cross-spectral density matrix of the recording
estimated by Welch (Hann, 50 % overlap). `B` is the per-frequency Cholesky factor, TR 0702
eq. (23). For Gaussian noise the generator is TR 0702 eqs. (24)-(26) as printed (independent
complex Gaussians per frequency and update, inverse transform, a window with
`sum |w|^2 = 1`, here a sine window at 50 % overlap). For heavy tails the innovations are
`sqrt(tau) g` with a texture `tau` (gamma: K-type; positive alpha/2-stable: symmetric
alpha-stable), held for a fitted number of samples and common to the channels or not, and the
filters are applied in the time domain: because `g` is white and independent of `tau`, the
spectra and coherences are those of `B` whatever the tail.

*Tail fit.* On the whitened recording `e = B^-1 x` (lines notched out):
`var(log|e|)` is `pi^2/8` for a Gaussian, `pi^2/8 + trigamma(nu)/4` for the K family and
`(pi^2/6)(1/alpha^2 + 1/2)` for the alpha-stable one. Derivation: `log|e| = log(tau)/2 + log|g|`;
`log|g|` has variance `pi^2/8`; `log` of a gamma variate has variance `trigamma(nu)`; a
positive stable variate of index `a` has `E S^p = Gamma(1 - p/a) / Gamma(1 - p)`, so its
logarithm has variance `(pi^2/6)(1/a^2 - 1)`. Both families are fitted from that one number
and the one whose predicted quantile ratio q99.95/q50 is nearer the measured one is kept;
Gaussian when the excess over `pi^2/8` is inside four standard errors. The texture's hold time
is `1 + 2 sum_k rho(k)` with `rho` the autocorrelation of `log e^2` over the texture's variance
(`var(log e^2) - pi^2/2`); the cross-correlation between channels says whether it is common.

*Estimator variance.* With `n_d` independent blocks: the coherence estimate where the truth is
zero has `|gamma^|^2 ~ Beta(1, n_d - 1)`, a floor `E|gamma^| = sqrt(pi / (4 n_d))`; elsewhere
its standard deviation is `(1 - |gamma|^2) / sqrt(2 n_d)`; the spectrum level has
`4.34 / sqrt(n_d)` dB. Half-overlapped Hann blocks count as `K / (1 + 2 rho^2 (1 - 1/K))`,
`rho = 1/6` (computed from the window). So a coherence standard deviation of 0.05 needs 200
independent blocks: 3.4 s at 8 kHz with 256-sample blocks, about 1.1 s at 48 kHz with 512. The
Cholesky factor is refused below `2 x channels` independent blocks. All three numbers are
tested by Monte Carlo.

*What is not fitted as noise.* Reference inputs are dropped (record container). Blocks whose
power is more than 8 robust standard deviations above the channel's median are flagged; runs
of 4 or more and blocks that recur at a fixed interval (pings, sync bursts) are excluded and
listed; isolated ones are kept, since impulsive noise looks like that. Bins more than 3 dB (or
six standard deviations) above the median-smoothed spectrum are taken out as lines, kept
separately, and added back only on request.

*Limits.* Stationarity over the recording is assumed, not tested. The block must be much
longer than the transit time across the array (bias `(1 - transit/block)^2` on the coherence of
a directional source; the report prints it). An alpha-stable variate has no variance, so the
"spectrum level" of such a fit is the level of that record, not an expectation (tested: the
exponent and the scale are recovered, the level is not meaningful). The whitened channels are
mixtures of the physical sources when the channels are strongly coherent, so independent
impulsive sources look more Gaussian after whitening than they are. With the tail families the
generator is the filter form only; the frequency-domain synthesis is Gaussian by construction.

*Another configuration.* Channel count must match, or `channels` picks a subset (exact).
Any sample rate: the matrix is interpolated in Hz and factored again; frequencies the
recording never covered are refused unless asked for (then: no noise there). A complex
baseband output about a centre frequency is the band moved down with twice the power.

*Checked on* synthetic fields with a known cross-spectral matrix (isotropic `sin(kd)/(kd)`
plus a plane-wave interferer at 30 degrees, 8 hydrophones): fitted spectrum within 0.6 dB,
coherence within 0.02 rms of the closed form; regenerated noise the same; beam power against
bearing within 1 dB with the interferer at its bearing; array gain in isotropic noise within
0.35 dB of `C^2 / sum sin(k d_ij)/(k d_ij)`; the Mitchell-McPherson ensemble average converging
to the input as `1/sqrt(R)`. And on noise made, by the documented mixing equation, from two
published site models of the UACR (60 s each): SPACE'08 (12 hydrophones, Gaussian): spectrum 0.05 dB rms
in band, coherence error 0.009 rms against an estimator floor of 0.009; Singapore (3
hydrophones, alpha = 1.7): fitted alpha 1.66.

**21.2 Measured channels** (`sim/channel_replay.py`). A measured channel is a complex-baseband
impulse response `h(t, tau)` per receiver, stored every 15 ms. `replay` passes a transmit
signal through it (linear interpolation of `h` in time between snapshots, the tracked phase
and, for `phi_hat`, its delay drift restored): a one-way propagation tier made of a
measurement. It is a function, not an eigenray provider: a measured `h` has no rays, so it
cannot feed the two-way echo synthesis. Files with a constant resampling factor are refused.

The estimators, each tested on synthetic channels with known values:

| Quantity | Estimator | Recovered to |
| --- | --- | --- |
| delay spread | slope of the log of the incoherent profile after the peak; first moment | 15 % (decay time 0.3 and 0.8 ms at 0.077 ms bins) |
| coherent share | power of the time mean over the arrival, after dividing by the phase of the strongest arrival | 0.05 |
| Doppler width, shape | Welch spectrum over time; rms over +-6 w50, half widths holding 50 % and 90 %; w90/w50 is 2.44 for a Gaussian, about 4 or more for a Lorentzian on this axis | 8 % (rms), 10-15 % (w50) |
| coherence time | 1/e of the autocorrelation of the fluctuating part | 12 % (Gaussian), 20 % (Lorentzian) |
| level statistics | scintillation index of the arrival's energy, floor removed; 1 - c^2 for a Rician arrival | 0.12 |
| scattering function | Welch spectrum over time of every delay bin | marginals within 10-20 % |

A stored channel is the output of an adaptive estimator, not the channel: for the files used
here RLS with forgetting factor 0.995 updated every delay sample (arXiv:2609.03207 Sec. IV),
which to first order is a one-pole low-pass of 10.4 Hz on every tap. The model is passed
through that filter before comparison (`estimator_filter`); this is our approximation.

**21.3 Our time spreading against SPACE'08** (`tools/channel_validation.py`,
figures `docs/figures/channel_validation_*.png`). Data: UACR "Purple", 12.5 kHz, 6.5 kHz
band, one moored source 4 m above the seabed in 15 m of water, moored arrays with the top
element 3.3 m above the seabed at 60 m, 200 m and 1 km; five files of 53 s from two
recordings (`purple_1, 3, 5` and `purple_6, 8`).

*Not given by the dataset, hence assumed:* wind or sea state; sound speed (1500 m/s, no
gradient); seabed (flat; a sand-like half-space, 1700 m/s, 1.9 g/cm^3); omnidirectional
transducers; that the files of one recording are simultaneous; that the sea is described by
one number through Pierson-Moskowitz (height, vertical speed) and Cox-Munk (slope).

*One free parameter per recording*, the wind speed, fitted to one number: the rms Doppler
width of the first surface arrival at 60 m (`2 f v sin(g) / c`). Result: 3.96 +- 0.87 m/s and
3.70 +- 0.60 m/s (two sigma). Everything below is then a prediction; no option was tuned,
both values of each were run. "In" means within twice the larger of the measurement's
standard error (quarters of the record) and the model's record-to-record spread (seeds), plus
one resolution cell. 18 surface-interacting arrivals, grazing angles 1.3 to 32 degrees:

| Quantity | Model A: gaussian, facet, convolve | Model B: lorentzian, rule_of_thumb, sum |
| --- | --- | --- |
| Doppler rms width | 13 in, 3 out; median model/measured 1.06 | 4 in, 12 out; 1.60 |
| Doppler shape w90/w50 (measured 2.0 to 3.1) | 15 in, 3 out; 0.99 | 7 in, 11 out; 1.61 |
| tail decay time | 5 in, 12 out; 0.98 | 4 in, 10 out; 1.63 |
| coherent share (arrival and tail) | 12 in, 6 out; 1.14 | (same) |
| scintillation index | 3 in, 15 out; 0.46 | (same) |
| level (re whole channel) | 4 in, 14 out | (with bubble loss: the same, it is under 0.3 dB at 4 m/s) |
| arrival delay | 9 in, 9 out | (same) |

*What the model gets right.* (1) The Doppler spectrum of a surface-scattered arrival is
Gaussian, not Lorentzian: the measured spectra fall 30 dB by four standard deviations, where
the AR(1) spectrum SST uses (our default) would be at -12 dB. (2) Its width, with the single
fitted wind, across nine other arrivals per recording: one or two surface bounces, 60 m to
1 km, widths from 0.47 to 2.2 Hz; `2 f v sin(g) / c / sqrt(1 - exp(-Gamma^2))`, numerators
adding over bounces. (3) At 60 m (`Gamma^2` 8 to 21) the surface arrivals carry no coherent
part (measured 0.002 to 0.014). (4) The decay time of the first surface arrival at 60 m in the
first recording, 0.267 ms, is the facet value (0.261) and half the rule of thumb (0.554).

*What it gets wrong.* (1) At low grazing angles it is too coherent: at 200 m (6.7 degrees)
the surface arrival's coherent share is 0.14 and 0.21 measured against `exp(-Gamma^2)` =
0.35 and 0.45; at 1 km likewise (the twice-reflected group: 0.43 against 0.77 through the
estimators). Read as a height,
the measured shares want an rms height 1.38 times the Pierson-Moskowitz value for the fitted
wind, in both recordings: a sea with more height per unit of vertical speed than a fully
developed wind sea (swell would do that; not known). A second parameter (`rms_height` given
separately) would absorb it; it was not adjusted. (2) Delay spread: right on average (median
0.98) but not arrival by arrival; in the second recording the same 60 m arrival decays in
0.415 ms (facet 0.220, rule of thumb 0.525), and at 200 m, where `Gamma^2` is about 1, the
facet tail is three times too long in one recording (0.26 measured, 0.79 model) and too short
in the other (1.68 against 0.66). The facet picture is geometric optics; it has no reason to
hold at `Gamma` near 1. (3) Level fluctuations: the measured scintillation index of the
multi-bounce arrivals is 1.1 to 3.1, above the Rayleigh value of 1; the model's complex
Gaussian taps give at most 1 (0.6 after the same windowing). Focusing by wave crests would do
this; the model has nothing of the kind. (4) Levels of paths with a bottom bounce at 26 to 32
degrees are 3 to 6 dB below the assumed half-space; the surface-only arrival is within 1 dB at
60 m and 2 dB at 200 m. That is the assumed seabed, not the surface. (5) Surface arrivals come late: by 0.08 to
0.15 ms at 60 m and 0.23 to 0.27 ms at 200 m, both what a surface about 1 m higher than the
stated 15 m gives. Not corrected. (6) At 1 km the measured response has a tail of 15 ms that
three bounces do not make; only the first arrivals were compared there.

*Not tested by this dataset.* Bubble loss (0.1 to 0.3 dB at this wind); `multi_bounce`
separately from the decay time (model B's `sum` with 24 taps leaves the taps resolved where
the tail is long, an artefact visible in the profiles figure); angle spreading; anything at
other frequencies or sea states; any two-way path.

**21.4 Every site of the repository, and the model's dependencies** (`tools/channel_sites.py`,
`tools/channel_validation.py --sites all`; tables `docs/figures/channel_validation_purple.md`
and `channel_validation_sites.md`, figure `channel_validation_dependencies.png`). Section 21.3
used five Purple files; this is all eight that matter (three recordings) and the other sites.

*What the other sites allow.* The full comparison needs the geometry of each file, arrivals
that straight rays can name, and an estimator fast enough to follow the surface. No site
states wind, sea state, a sound-speed profile or a seabed (the paper's Sec. II and the site
pages were searched), so there is no case with nothing fitted, no Bellhop run with a stated
profile, and no test of a named sediment.

| Site | Carrier | Verdict | Reason |
| --- | --- | --- | --- |
| Purple, SPACE'08 | 12.5 kHz | full protocol | geometry per file, resolved arrivals, RLS tracker 10.4 Hz |
| Green, Norwegian fjord | 6 kHz | nothing | geometry stated, but LMS with 3600 taps and step 1/14400 follows about 0.05 Hz (our estimate; the input power is not given) and snapshots are 4.5 Hz apart: every arrival comes out steady (scintillation 0.00) |
| Black, Mariana Trench | 18 kHz | nothing | 7 ms delay window; the surface reflection above the array is 8 ms after the direct path |
| Red, Singapore | 25 kHz | model-free only | range (100-400 m) and depth (8-20 m) not given per file |
| Yellow, KAM'11 | 13 kHz | model-free only | arrivals are not where straight rays put them (not isovelocity), no profile given |
| Blue, MACE'10 | 13 kHz | model-free only | towed source: range, depth and speed not given per file |
| Pink, Japan | 6 kHz | not run | 14 km, no profile, no bathymetry; not downloaded (1.5 GB a file) |
| Brown, ATOC | 75 Hz | not applicable | 3250 km of deep refracted paths |

*Purple, three recordings.* One number fitted per recording, as before: wind 3.96, 3.70 and
9.14 m/s (two sigma 0.87, 0.60, 1.91). The third recording is a different sea, which is what
makes the following a test. 27 surface arrivals, grazing 1.3 to 41.5 degrees. A: gaussian,
facet, convolve; C: gaussian, rule_of_thumb, convolve (the suite's defaults when this was run, before D-85; the defaults since D-85 are A's: `doppler_spectrum: gaussian`, `decay_time: facet`, `multi_bounce: convolve`, `sim/timespread.py`); B: lorentzian,
rule_of_thumb, sum.

| Quantity | A | C | B |
| --- | --- | --- | --- |
| Doppler rms width (in / out, median model/measured) | 20 / 4, 1.05 | as A | 6 / 18, 1.54 |
| Doppler shape | 23 / 4, 0.97 | as A | 13 / 14, 1.55 |
| tail decay time | 10 / 13, 1.02 | 7 / 12, 2.13 | 8 / 11, 1.93 |
| coherent share (arrival and tail) | 19 / 8 | 19 / 8 | |
| scintillation index | 5 / 22, 0.37 | 6 / 21, 0.38 | |

*Verdict per ingredient* (measured over closed form, across the arrivals not used for a fit):

1. **Doppler width proportional to sin(grazing) and to the square root of the number of surface
   bounces: supported.** Median 0.89, scatter a factor 1.13 (n = 24), from 0.4 to 5 Hz, the
   same below and above 12 degrees (0.88, 0.90) and in the rough recording. Two-bounce
   arrivals 0.82 (n = 4).
2. **Doppler width proportional to frequency: supported, inside one band only.** Upper against
   lower half of 9.2-15.8 kHz: ratio 1.185 +- 0.017 (standard error, 21 arrivals) against 1.216
   for proportionality and 1 for none. At 200 m, where Gamma^2 is about 1, the model's
   own factor 1 / sqrt(1 - exp(-Gamma^2)) lowers the expected ratio to 1.09 in the calm
   recordings; measured 1.05 and 1.03 there (1.20 in the rough one, where Gamma is large). Across carriers it is **not testable**: no second site has both geometry and a
   fast tracker.
3. **Doppler spectrum Gaussian: supported**, and not only at Purple. Shape w90/w50: Purple
   median 2.53 (1.76-3.08, n = 27); Red at 25 kHz 2.3-2.5; Yellow 2.34; Blue 1.77 (Gaussian
   2.44, Lorentzian about 4 on these axes). The other three are unidentified arrivals through
   slower trackers.
4. **Coherent share exp(-Gamma^2): the form is supported, the Pierson-Moskowitz height is
   contradicted.** In the two calm recordings the shares at 200 m want 1.36 times the height of
   the wind law (scatter 1.06, n = 6), and it holds within the band (lower half more coherent
   than upper in 8 of 9 arrivals at 200 m). But the excess is not a constant: read as heights,
   the 200 m surface arrival gives 0.116, 0.102 and 0.144 m in the three recordings where the
   wind law gives 0.084, 0.073 and 0.447 m. The measured height hardly changes while the
   Doppler width (vertical speed) more than doubles: a fetch-limited or swell-carrying sea, not
   a fully developed one. The height has to be an input of its own.
5. **Decay time: neither rule is supported in detail; the rule of thumb is too long.**
   Measured over model: facet median 0.99 with a scatter of a factor 5; rule of thumb 0.47
   with a factor 3. Above 12 degrees (Gamma^2 over 7): facet 1.28, rule of thumb 0.75. Below
   (Gamma^2 of order 1): facet 0.59, rule of thumb 0.28.
   *With the long-wave slope (Dahl 1996 eq. (A7), the default since
   docs/references/CONFORMANCE.md A4), worse above 12 degrees.* The numbers above were made
   with the Cox-Munk total slope. Re-run of the model side (2026-11-26): option set A
   simulated again on each file's grid and through the same estimator, with both slope laws
   (3 seeds each; the measured decays read from the saved run's JSON, since the UACR files
   are not on the machine), each arrival's saved model decay scaled by the re-simulated
   ratio. Measured over model, facet, the eight files behind the numbers above (21
   arrivals): overall 1.00 -> **1.68**; above 12 degrees 1.28 -> **1.89** (n = 13); below
   12 degrees 0.76 -> 0.96 (n = 8). Simply scaling by the slope ratio (0.70, 0.69, 0.48 at
   the fitted 3.70, 3.96, 9.14 m/s) gives 1.66 / 2.06 / 1.13: the estimators under-read the
   shortened tails a little (a 0.19 ms decay at 60 m reads 0.135 ms, tests/python/
   test_channel_replay.py). That saved run gives 0.76 below 12 degrees, not the 0.59 printed
   above; the 0.59 was not reproduced. Over the nine files of
   `docs/figures/channel_validation_sites.md` (with the 1 km paths up to 12 bounces): 1.72 ->
   1.81 overall (n = 30 of 36: the re-run gives no decay for six), 1.26 -> 1.87 above 12
   degrees; below 12 degrees 2.52 -> 1.15, but that row is dominated by 1 km arrivals whose
   re-simulated ratios run from 0.24 to 149 over three seeds: not to be relied on. So: the
   steep SPACE'08 tails (21-32 degrees at 60 m, 15 at 200 m; Gamma^2 over 7) decay 1.9 times more
   slowly than the facet model with the long-wave slope, where with the Cox-Munk total they
   were 1.3 times; the low-angle ones are now nearer (0.96). Dahl's measurements, which back
   the slope law, are at 6-20 degrees. Kept as the residual of A4: nothing was tuned
   (`slope_law: cox_munk_total` reproduces the earlier numbers).
   *The exact Kirchhoff tail does not explain it (2026-11-26).* The hypothesis was that the
   simplified facet shape, not the slope, fails at steep angles. Tested with
   `decay_time: kirchhoff_go` (Sec. 16.6) by the same method: option set A re-simulated on each
   file's grid through the same estimator, 3 seeds, each arrival's saved model decay scaled by
   (re-simulated configuration / re-simulated Cox-Munk total with facet); the facet re-runs reproduce
   the saved re-simulations exactly (checked at purple_1). Measured over model, the same 21 arrivals
   (13 above 12 degrees, 8 below), median:

   | Model | above 12 deg | below 12 deg | all |
   | --- | --- | --- | --- |
   | Cox-Munk total + facet (the saved run) | 1.28 | 0.76 | 1.00 |
   | long-wave slope + facet (the default) | 1.89 | 0.96 | 1.68 |
   | long-wave slope + kirchhoff_go | **2.10** | 1.33 | 1.86 |
   | Cox-Munk total + kirchhoff_go | 1.60 | 1.10 | 1.39 |

   Scatter per arrival a factor 1.8 to 2.5 in every row. The hypothesis is **false** for these data:
   above 12 degrees the re-simulated GO decay over the facet one (long-wave slope) runs from 0.69 to
   1.41 per arrival, median 0.98 (1.15 and 1.13 for the 60 m surface arrival), so GO does not
   lengthen the steep tails, and the median ratio moves the wrong way (1.89 -> 2.10) through
   arrival-by-arrival changes; below 12 degrees GO is shorter (0.44-1.08 of facet, as at Dahl's
   7-12 degrees) and moves those arrivals from 0.96 to 1.33. What the steep
   SPACE'08 arrivals want is a longer tail than either geometric-optics model gives with the
   long-wave slope; the Cox-Munk total slope comes nearer with either shape. Not settled: the 60 m
   arrivals are at Gamma^2 over 7 in 15 m of water with a seabed we assumed, one wind per recording
   fitted to one Doppler width; diffraction (Bragg-scale roughness) beyond geometric optics,
   multiple bounces in the near field, and the estimators' under-reading of short tails are not
   separated by this test. Nothing was tuned.
6. **Complex Gaussian taps: contradicted at steep angles.** Scintillation index of fully rough
   arrivals: median 1.43 (one bounce, n = 4), 1.31 (two, n = 7), 1.72 (three, n = 6), up to 4.8
   in the rough recording; the model gives 0.6 after the same windowing and cannot exceed 1.
   It grows with grazing angle, not with the number of bounces: at 7-10 degrees it is 0.5-0.9.
   Not general: Red 0.6-0.7, Yellow 0.21, Blue 0.25 (low grazing angles, as far as can be
   told). A K-distributed tap intensity (gamma texture of shape nu on each tap, scintillation
   1 + 2 / nu) would need nu of about 3 to 7 for the medians and 0.5 for the extreme.
7. **Bubble loss: weakly indicated, not testable.** From 4 to 9 m/s the first surface arrival
   at 60 m falls from -9.5 and -11.1 dB to -17.4 dB re the whole channel; the model falls by 2 dB
   without bubbles and 3.3 dB with the Hall-Novarini law (which is outside its stated range at
   12.5 kHz). One arrival in one recording, and levels carry a few dB of normalisation.
8. **Multi-bounce rule, angle spreading, refraction, sediments: not testable** with these data.

*Two things from 21.3 that are now explained.* The 15 ms tail at 1 km is higher-order bounces,
not missing physics: flat images up to 12 bounces put -5.2, -5.6 and -9.0 dB of the channel's
energy in 1-3, 3-8 and 8-18 ms, against -6.3, -7.4 and -10.9 dB measured (three bounces: -13.9
dB and nothing). The late surface arrivals fit a surface 0.3 to 0.6 m (60 m) and 0.8 to 1.5 m
(200 m) above the stated 15 m, growing from the first recording to the third at both ranges;
a tide would do that, but the two ranges do not agree on the amount.

*What the data ask of the model* (nothing was changed; for the owner to decide):
`doppler_spectrum: gaussian` as default (already decided); `decay_time: facet` in place of
`rule_of_thumb` (Purple only, three recordings); the surface's `rms_height` given separately
from `wind_speed` whenever a height is known (`{wind_speed, rms_height}` already works: an
explicit value overrides the wind law); an opt-in non-Gaussian tap amplitude for steep
bounces (one site: not implemented).

*Other datasets.* Watermark (FFI; van Walree et al., IEEE JOE 42, 2017) and the SFI Smart
Ocean dataset (IEEE DataPort, the origin of Green, which per a search result includes
sound-speed profiles) are on hosts this session may not reach (`ffi.no`,
`ieee-dataport.org`): licence and contents not verified. A search of Zenodo found no other
measured underwater channel set, and none above 30 kHz.

**21.5 Watermark, Smart Ocean, and two opt-in additions tried against Purple**
(`tools/channel_watermark.py`, `tools/channel_validation.py --sites all`; tables
`docs/figures/channel_validation_watermark.md`, `channel_validation_purple.md`,
`channel_validation_sites.md`).

*SFI Smart Ocean dataset* (van Walree, Otnes, Tomasi, Henriksen, Danre, Bergh, IEEE DataPort
2025, doi:10.21227/3aa6-4k33, CC BY 4.0; the dataset page was read). Raw hydrophone
recordings of probe and communication signals in three bands (4-8, 9-14, 24-32 kHz), two
hydrophones, an enclosed fjord, overnight; two sound-speed profiles, a photograph of the sea
surface, bathymetry; 15 GB. It is what the question needs (raw data, so the tracking
bandwidth would be ours to choose; three carriers; profiles), but the files are served only
to logged-in users. Not downloaded. The page states no wind or wave height.

*Watermark* (FFI; van Walree, Socheleau, Otnes, Jenserud, IEEE J. Ocean. Eng. 42, 2017, read
as hal-01630274; BCH1 report hal-01404491, read). A 770 MB zip served openly as "free
download"; no licence text in it. Five channels of correlative soundings (no tracking
filter). Stated: range, water depth, deployment (bottom-mounted, suspended, towed), band,
month. Not stated: wind, sea state, sound-speed profile, seabed, the units' heights above the
seabed. (The user manual is on a host that was not reachable.) So no arrival gets a grazing
angle and nothing was fitted; what was tested needs neither:

| Channel | Scattered arrivals: Doppler shape w90/w50 | Fully scattered: scintillation index, median (10-90 %) | Upper / lower band width ratio (frequency ratio) |
| --- | --- | --- | --- |
| NOF1, Oslofjord, 14 kHz, 59 soundings | 2.50 (1.79-3.48) | 0.74 (0.66-0.82), n = 12 | 1.112 +- 0.042 (1.240) |
| NCS1, Norwegian shelf, 14 kHz, 60 soundings | 2.48 (2.14-2.86) | 0.92 (0.72-1.24), n = 718; 8 % above 1.3 | 1.158 +- 0.003 (1.240) |
| BCH1, Brest harbour, 35 kHz, one sounding on 4 hydrophones | 2.94 (2.57-3.53) | 0.13 (0.04-0.48), n = 7 | 1.011 +- 0.004 (1.113) |

A further test without geometry: the model ties an arrival's coherent share c to the rms
width s of its scattered part, s sqrt((1 - c) / ln(1/c)) = v / (2 pi h) for every arrival off
one surface (`channel_replay.wave_frequency`; our own model keeps it, tested). At NOF1 the
width does rise as the share falls (rank correlation -0.43 within a sounding) and the
implied wave frequency is 0.82 Hz, but dividing the widths by the predicted factor does not
reduce their scatter (a factor 1.34 against 1.37). At BCH1 the correlation has the wrong sign
(+0.67; 23 arrivals of one sounding). Soundings of 33 s may be too short for this; on
synthetic soundings five times longer the tool finds the relation.

*What the new data settle.* (1) Gaussian Doppler spectra: confirmed at two more sites with an
estimator that has no tracking filter. (2) Scintillation above 1: not general. 718 fully
scattered arrivals at NCS1 have a median of 0.92; complex Gaussian taps are right there, and
the 1.1 to 4.8 of Purple at 60 m belongs to steep, short bounces. (3) Width growing with
frequency inside a band: confirmed at NCS1 beyond doubt as a trend (1.158 +- 0.003 against 1),
but it is less than proportional (1.240); not seen at 35 kHz in the one BCH1 sounding.
(4) Proportionality across carriers and the wave-height excess: NOT settled. Both need a
known sea state or a known geometry at a second carrier, and no open dataset gives either;
Smart Ocean, behind a login, has the geometry and three carriers but, as far as its page
says, no wind.

*Purple, all nine files, one command.* The 1 km files now use images up to 12 bounces, which
gives the long tail (within about 5 dB of the measured profile to 10 ms, and up to 8 dB too
strong after: the assumed seabed reflects too well). With dozens of merged paths per group the
per-arrival rows at 1 km are not to be relied on; the closed-form comparison is unaffected
(Doppler width, measured over closed form: median 0.96, scatter a factor 1.18, n = 45).

*Two additions, tried as extra option sets* (defaults unchanged; `time_spread.tap_shape`,
`surface.rms_height` / `height_scale`, docstring of sim/timespread.py items 5 and 6). More
knobs fitting better is not validation; what counts is the rows nothing was fitted to.

- D = A with the rms height fitted per recording to the coherent share of the first surface
  arrival at 200 m (two fitted numbers: wind, height; heights 0.116, 0.102, 0.145 m against
  the wind law's 0.084, 0.073, 0.447 m). Predicted, not fitted: the coherent shares of the
  other arrivals. At 200 m, SB+BS: measured 0.042, 0.118, 0.041; D 0.035, 0.061, 0.017; A
  0.206, 0.344, 0.014. Over the 60 m and 200 m files: coherent share in / out 20 / 0 with D
  against 19 / 4 with A; Doppler widths unchanged (16 / 4 against 17 / 3). The gap closes
  with one extra number per recording, and that number is a physical one that could be
  measured.
- E = D with `tap_shape` fitted per recording to the scintillation index of the first
  surface arrival at 60 m (three fitted numbers; shapes 8.5, 1.3, 0.37). Predicted: the
  scintillation of the other arrivals. At 60 m it carries over (in / out 7 / 2 against 1 / 11
  with A; e.g. second recording SB, BS, BSB measured 1.85, 1.31, 1.68, E 1.86, 1.27, 1.70).
  At 200 m in the rough recording it does not: measured 0.89, 0.83, 0.81, E 5.7, 3.4, 2.2. A
  single shape per sea is wrong; it has to depend on grazing angle (the option takes a
  table), and the fitted shapes differ by a factor 20 between recordings. A description of
  the steep arrivals, not a model of them.

**21.6 Raw recordings in the long-range array's band: the SFI Smart Ocean dataset, 4-8 kHz**
(`sim/channel_sounding.py`, `tools/channel_smartocean.py`; table
`docs/figures/channel_validation_smartocean.md`, figures `channel_validation_smartocean_*.png`;
detection runs `tools/decay_time_sensitivity.py`, `docs/figures/decay_time_sensitivity.md`).

*Sources opened.* The dataset page (IEEE DataPort, doi:10.21227/3aa6-4k33, CC BY 4.0) and its
descriptor article (van Walree, Otnes, Tomasi, Henriksen, Vahlin, Danre, Bergh, Socheleau,
Chitre, IEEE Data Descriptions 2 (2025) 218-223, read as hal-05793814). Taken from the
article: positions and depths (its Table II), source level (Table I), 94 Pa per full scale,
file layout, "calm, with little wind and some drizzle". Files used: the 4-8 kHz receptions
(160 recordings), the transmitted waveforms, `CTD.csv`, the depth geodatabase. Not available:
the supplementary waveform description (the transmitted WAV files serve as probes instead),
the sea-surface photograph, the site paper (Bergh et al., Sensors 24 (2024) 6530), the
9-14 and 24-32 kHz receptions.

*The experiment.* A sender at 20 m hung from a floating fish-farm platform; two hydrophones
on bottom tripods, R1 at 43 m depth 274 m away and R2 at 14 m depth 1020 m away; 80 cycles
of probes 10 minutes apart from 17:00 to 06:20 UTC on 14-15 November 2024. Not stated: wind
speed, wave height, tide, seabed type, tripod heights, water depth at the instruments. The
chart (10 m contours, soundings of 2002) gives 47 m at the sender and a seabed that falls
to 61 m and rises to 40 m towards R1, and falls to 86 m, rises to 53 m, falls to 77 m and
climbs a slope to 18 m towards R2. It is not exact: it puts the seabed at R1 above the
stated hydrophone depth, and the casts reach 54.6 m where it says 47 m.

*The two casts* (the file's own sound-speed column; nothing recomputed). Both: 1480-1481 m/s
at the surface, rising to a maximum of 1494.7 and 1495.4 m/s at 19 m, then falling slowly
to 1491-1493 m/s at 54 m. The sender sits on the maximum. The way up reads 1.0 to 1.9 m/s
above the way down at 20 m (the sensor's lag); the mean of the two is used. Assumed: that a
cast at the platform holds along both paths.

*Estimator* (ours; no tracker). Recordings are taken to complex baseband about 6 kHz at
12 kHz. Periodic probes are deconvolved period by period (chirp trains: 4 Hz snapshots with
a 250 ms delay window, 16 s; 40 Hz with a 25 ms window, 10 s; 0.745 s chirps 3 s apart for
the whole response); the 60 s aperiodic sequence by least squares in 0.5 s blocks every
0.25 s over a 50 ms window. Band 5 kHz with a raised-cosine weight: half-power width
0.29 ms, first sidelobe -31 dB. Clock difference between sender and recorders: 1e-6
(removed). Floors, re the direct arrival at R1: -38 dB (4 Hz chirps; this is fluctuating
reverberation, not noise), -33 dB (least squares: reverberation beyond its window), -24 dB
(40 Hz chirps: reverberation folded ten times). Reverberation, not noise, limits every
sounding: 36 % of the energy at R1 and 59 % at R2 arrives later than 10 ms.

*Refraction* (stated: geometry and casts; assumed: a half-space seabed 1600 m/s, 1.8,
0.5 dB per wavelength, a 1.5 m tripod at R1; fitted: nothing).

| | straight rays or Bellhop isovelocity | Bellhop, cast 1 / cast 2 | measured |
| --- | --- | --- | --- |
| R1: surface reflection after the direct arrival | 4.14 ms | 4.53 / 4.45 ms | 4.28 to 4.43 ms through the night |
| R1: grazing angle at the surface | 13.0 degrees | 14.7 degrees | - |
| R1: loss of the direct arrival | 48.8 dB | 48.8 / 48.7 dB | 47.5 dB (source level 183) or 45.5 (181) |
| R2: strong arrivals in the first 6 ms | direct, bottom, surface within 0.37 ms | two 2.15 ms apart, the first stronger / one | two 1.84 ms apart (1.68 to 1.91), the second 1.6 dB stronger (-5.5 to +8) |
| R2: loss of the strongest arrival | 60.2 dB | 58.2 / 57.1 dB | about 71 dB; the whole response 58 dB |

At 274 m the profile moves the surface reflection by 0.3 to 0.4 ms (more than a resolution
cell) and its grazing angle by 1.7 degrees; isovelocity is outside the measured range all
night, the casts are 0.02 to 0.25 ms above it. The measured value drifts smoothly by
0.13 ms, which is 0.4 m of water level: a tide, not stated, of the same size as the
difference left. At 1 km the profile decides everything: with the sender on the sound-speed
maximum there is no direct path, the two casts give qualitatively different arrivals, a
metre of seabed depth at the receiver changes which bounces arrive (tried), and no arrival
there can be named with confidence. Isovelocity cannot make the measured pair 1.84 ms
apart at all; cast 1 makes a pair 2.15 ms apart with the levels the other way round. The
strongest arrival is 13 dB weaker than Bellhop's while the energy of the whole response is
what spherical spreading gives: the sound arrives, spread over a second. The time
difference between the receivers (0.4957 s) is 3 ms short of every prediction (0.4990
isovelocity): 5 m, more than the positions and the recorders' time stamps can be trusted
to, so no sound speed is read from it.

*The surface reflection at R1* is the one arrival that is a single surface bounce, is
named without doubt and stands clear of its neighbours. Against the direct arrival,
snapshot by snapshot:

- Coherent share at its peak 0.987 (0.978 to 0.992 over the night); with its tail to
  0.9 ms, 0.969. The surface was close to a mirror at 6 kHz.
- The fluctuation is two processes. At the peak it is mostly phase (variance 0.0084 rad^2
  against 0.0037 relative amplitude), slow (rms 0.36 Hz, 13 % of its power above 0.5 Hz, a
  line near 0.2 Hz rather than a Gaussian: w90/w50 = 1.4 to 1.5), and it has the shape of
  the steady arrival: a mirror heaving 0.8 cm rms, or the sender heaving 1.3 cm rms on its
  platform (the two cannot be told apart: the first arrivals' phases at R1 and R2, which
  lie in nearly opposite directions, are correlated -0.70, so the sender does sway, by
  millimetres along the paths). Behind the peak there is a tail that the steady arrival
  does not have: 2.2 % of the arrival's energy, faster (rms 0.63 Hz, 74 % above 0.5 Hz),
  absent behind the direct arrival (20 dB lower there). Shorter waves scatter later and
  move faster.
- Phase variance in the upper over the lower half band: 1.57 +- 0.07 where the same
  estimator reads 1.42 for a pure change of path length and 1 for a phase that does not
  depend on frequency (1.26 +- 0.04 against 1.11 for the least-squares soundings). The
  variance grows as frequency squared within the band.
- Scintillation index of the arrival's energy 0.015: far from a fully scattered arrival.

*What this says of the model's ingredients.*

1. **Coherent share exp(-Gamma^2): consistent, but not a test** (the height is the fitted
   quantity: 0.8 cm for the unspread part, 1.1 cm for the tail, 1.4 cm together). No wind
   was stated; the wind whose Pierson-Moskowitz height is the tail's is 1.5 m/s, and the
   wind whose noise curve matches R2's noise level is 1.9 m/s (below): two independent
   readings of "little wind" that agree.
2. **Doppler width: the low-roughness limit of the formula is seen, the wind law is not.**
   For Gamma << 1 the model's width is the rms wave frequency v / (2 pi h) whatever the
   acoustic frequency, and the measured widths are wave frequencies (0.36 and 0.63 Hz).
   The Pierson-Moskowitz sea of that height would have 1.3 Hz. One height and one speed for
   the whole arrival is wrong here: peak and tail are different waves. Proportionality of
   the width to the acoustic frequency belongs to rough surfaces and cannot be tested at
   this site, nor against the 12.5 kHz site (which is rough): the two are in different
   regimes.
3. **Complex Gaussian taps: not what the peak does** (its fluctuation is 70 % phase; a
   Gaussian tap added to a steady arrival gives equal parts), adequate for the tail as far
   as can be seen. The energy involved is 1 %.
4. **Decay time: not settled.** Mean excess delay of the tail, with the pulse and the
   steady arrival's own echoes taken out: 0.50 ms fitted over the first 0.9 ms (four
   quarters of the night: 0.27, 0.63, 0.53, 0.63), 0.96 ms over 3 ms. The rules, with the
   Cox-Munk slope of the 1.5 m/s wind (0.0105; the slope is not measured, and Cox-Munk
   is at the bottom of its range): facet 0.45 ms, rule of thumb 0.85 ms. Our model with the
   surface fitted to the tail (two numbers: height, speed), sampled and fitted like the
   data: facet reads 0.67 and 0.44 ms in the two windows, rule of thumb more than 4 and
   0.96 ms. So the first 0.9 ms decays as the facet option does and not as the rule of
   thumb does; the 3 ms window reads the rule of thumb's value, but there the later echoes
   of the surface arrival fluctuate too and our facet tail is cut at three decay times.
   Read the other way, the measured times are mean-square slopes of 0.012 to 0.022 under
   the facet rule and 0.006 to 0.012 under the rule of thumb: both believable for a light
   wind. The uncertainty of the measurement (a factor 2 between windows, 2.3 between
   quarters) and of the slope is as large as the factor 1.9 between the rules at this
   angle. What the data do show: a tail exists at Gamma^2 = 0.03, and its length is of the
   order mean-square slope x t1 t2 / (t1 + t2), as both rules have it.
5. **Multi-bounce rule, bubble loss, bottom reflection against named sediments: not
   testable.** No arrival with two surface bounces can be named; the seabed is not named
   (the echo 0.5 ms behind the direct arrival at R1 is 12 dB down where a flat half-space
   gives 1 dB: a hilltop under a tripod, not a sediment measurement).
6. **Delay spread: the model has nothing like it.** 90 % of the energy within 165 ms at
   274 m and 275 ms at 1020 m, 99 % within 465 and 636 ms; rms spread 100 and 145 ms.
   Bellhop over the charted section ends after 0.2 s and 98 to 99 % of its energy is in the
   first 50 ms. This is the reverberation of a basin with sides, not of our 2-D ocean.

*Noise* (the 2.5 to 3.5 s before each cycle's first transmission: 222 and 219 s in all).
R2: 43.9 dB re 1 uPa^2/Hz in 4-8 kHz (41.7 to 48.5 through the night), slope -3.5 dB per
octave; the simulator's Wenz-type curve has that level at 1.9 m/s of wind without shipping
(one fitted number) and a slope of -5.2. Tails heavier than Gaussian (q99.95/q50 = 6.0
against 3.3; `noise_fit` chooses the K family, shape 3.5): the clicks the article
attributes to the receiver platform. R1: 62.9 dB, slope +0.8, lines (3.7, 7.3 kHz),
Gaussian: the research station's machinery, 19 dB above the sea. Coherence between the two
hydrophones (1.2 km apart): 0.007, the estimator's floor.

*How much the decay rule matters for the long-range array* (`tools/decay_time_sensitivity.py`,
`docs/figures/decay_time_sensitivity.md`; the long-range scenarios ship without time
spreading, so it was added: the scenario's 5 m/s wind, each rule, two seeds of the taps;
one row of 32 hydrophones through the C++ chain). Detection SNR of the ship, rule of thumb
minus facet (regenerated at `e10b17f`): +0.2 dB (12 km, image-source paths, 6 pings), -0.3 dB
(12 km, Bellhop), -0.4 dB (3 km over gravel, 30 m), -0.9 dB (8 km over sand, 200 m); the two
seeds of one rule differ by 0.1 to 0.8 dB. Time spreading against none: -0.9 to +1.4 dB.
Track confirmation: the same ping under every rule in every case detected (the third). In
the first run (`f68cc4d`, before the detector rework) the image-source 12 km case sat at
threshold (13.5 dB, 3 pings of 6 without spreading): there 0.1 dB decided whether a ping was
detected, and the facet runs lost one detection and the track that the rule-of-thumb runs
kept. That was the margin of the design point, not a property of a rule; now it is detected
on 6 of 6 at 17.7 dB under every rule. Without noise or detector, the echo's strongest sample changes by
-0.08 +- 0.30 dB between the rules at 1 km (flank array, 6 m/s) and by 0.00 dB at 12 km
(grazing angles under a degree: the surface is a mirror for either rule). The Bellhop cases
were run with the 12 strongest arrivals, 3 taps and 3 pings in every variant (with 40
arrivals and 6 taps one run takes over an hour here); 4 km over mud in summer is not
detected in any variant. The rule is worth a few tenths of a dB: less than the seed, far
less than the profile or the seabed.

*What the other two bands would add.* The same surface within minutes at 11.5 and 28 kHz:
Gamma^2 3.7 and 22 times larger (0.1 and 0.7 at R1), so the coherent share against
frequency squared is a test with no free number once the height is fixed here, the Doppler
width leaves its wave-frequency limit, and the tail carries ten to twenty times the energy
with half the pulse width (9 kHz of band): the decay time would be measured, not bracketed.

## 22. The projector's direct sound and a receiver that overloads [OURS]

Not from TR 0702: SST's receiver is linear. This section is our own model, written for the
long-range array, whose projector sits beside the hydrophones. It is behavioural: it says
what a front end of a given description does, and makes no claim about any board. Code:
`sim/sources.py` (`direct_arrival`), `sim/receiver.py` (`apply_front_end`),
`tools/direct_sound_study.py`, `tests/python/test_direct_overload.py`.

### 22.1 Direct arrival (`transmit.direct_path`)

The pulse reaches hydrophone i straight from the projector, a distance `r_i` away:

    p_i(t) = (A_1m / r_i) 10^(-alpha r_i / 20) s(t - r_i / c),     A_1m = 10^((SL + sensitivity + gain) / 20)

`r_i` is each element's own distance (the projector is in the array's near field: on the
three-row face `r_i` runs from 1.69 m to 6.37 m, an 11.5 dB spread of level and 3.1 ms of
delay, nothing like a plane wave). It is the one-way source of Sec. 20 placed at the
projector's true position, moving with the vehicle (so no Doppler), emitting the sonar's own
waveform at the transmit instant; the same kernel as the echoes computes it, so element
patterns, absorption, board clocks, element position errors and sampled waveforms come with
it. The provider's other eigenrays between projector and array are included: with flat
boundaries the images of the projector in the surface and the bottom, at their own
distances, with the boundary's reflection coefficient. `{boundaries: false}` leaves them out.

A projector with a beam pattern: the one-way path treats the source as omnidirectional, so
the pattern is applied afterwards, per ray and per element, at the band centre, in the
direction the ray leaves the projector towards that element (the line from the apparent
source to the element, mirrored in the horizontal once per bounce). Exact for straight rays
and flat horizontal boundaries. A projector on a face with a half-space pattern facing out
has zero response in the plane of the face; real baffles leak and diffract, which is not
modelled: without a measured pattern, omnidirectional (the Flank files) is the pessimistic
choice.

What runs where: analytic pulses, the C++ kernel (host or CUDA) on both engines; sampled
pulses, C++ or NumPy by engine; the eigenrays by the provider's engine.

Level convention: `A_1m` is the PEAK of the pulse in volts at the ADC, as everywhere in the
simulator. If a projector's source level is quoted rms, its pulse peaks 3 dB higher.

### 22.2 Overload and recovery (`receive.overload`)

Signals are in the record's units: volts at the ADC with all of `receive.gain_db` applied. A
limit `L` volts at the output of an input stage with `G_pre` of the total `G` dB is the
ADC-referred limit `L 10^((G - G_pre) / 20)`. The chain:

    x -> gain switch a(t) -> input stage (limit, dead time, gain recovery)
      -> coupling capacitor (one-pole high-pass) -> receive.tvg ramp -> ADC (limit, dead time, gain recovery)

**A limiting stage.** Input `u`, rails `-L_n`, `+L_p`, dead time `T_d`, recovery constant
`tau_g`; `tau` the time since the stage last clipped (the channel's own, or the latest on
its board when the stage is shared):

    u >= L_p or u <= -L_n :  y = the rail
    0 < tau <= T_d        :  y = the rail last hit (or 0)
    tau > T_d             :  y = g u,   g = 1 - exp(-(tau - T_d) / tau_g)

Whether a sample clips is decided on the input alone, so the stage has no feedback and the
curves are closed forms: the gain is within `x` dB of nominal `T_d + tau_g ln(1 / (1 - 10^(-x/20)))`
after the last clipped sample (2.22 `tau_g` for 1 dB).

Which stage clips first follows from where the gain is: with all the gain ahead of the
input stage's output, that stage clips first if its swing is below the ADC's full scale; with
gain behind it (and behind the capacitor) the ADC clips first.

**The coupling capacitor.** `v_C' = (y_1 - v_C) / tau_c`, `tau_c = 1 / (2 pi f_c)`; output
`y_2 = y_1 - v_C`. The capacitor follows the mean of what the input stage delivers:

- an unclipped or symmetrically clipped burst has zero mean and leaves no charge (only a
  ripple of order `L f_c / f`);
- a burst whose clipped output has mean `m` for a time `T` leaves `v_C = m (1 - exp(-T / tau_c))`.
  For a sine of amplitude `A` between unequal rails,
  `m = [h(L_p) - h(L_n)] / (2 pi)`, `h(L) = 2 A (1 - cos th) + L (pi - 2 th)`, `th = asin(L / A)`,
  which tends to `(L_p - L_n) / 2` when the burst is far over both rails (a square wave);
  a rail held through a dead time is a mean `L` for `T_d`;
- afterwards the output is the signal minus `v_C exp(-t / tau_c)`: an offset decaying with
  the corner's time constant (1.6 ms at 100 Hz, 16 ms at 10 Hz). Multiplied by the gain
  behind the capacitor it can exceed the ADC's full scale `F`; the ADC then sits on its rail for
  `tau_c ln(|v_C| / F)` and nothing is received.

The offset itself is far below the band and a matched filter rejects it; what it costs is
the time on the rail and the headroom until it has decayed. In samples the filter is the
bilinear transform with the corner pre-warped (unit gain in the band to 2e-4 at 5 kHz).

**Gain switching.** `a(t)`: `gain_db` until `until`, then linear in dB to 0 over `ramp`. It
acts ahead of the input stage, so a reduction larger than the overload removes the clipping
and with it every recovery effect; what it costs is the gain (and so the ADC's noise floor
relative to the signal) while it lasts. The record's existing ramp fields report it.

**State before the window.** A receive window usually opens after the pulse, but the front
end's state at that moment was set by the pulse. The model therefore runs from the transmit:
the direct arrival is synthesised for the interval before the window on the same sample
clock (same kernel, full fidelity), passed through the model, and discarded. Echoes,
reverberation and noise in that interval are not simulated: they are tens of dB below any
limit and change no state.

### 22.3 What it gives for the Flank files (as configured; several inputs unconfirmed)

`tools/direct_sound_study.py` -> `docs/design/direct_sound_study.json`. With SL 197 dB,
sensitivity -208 dB re 1 V/uPa, 43 dB gain, 2.61 V full scale (all flagged unconfirmed in
the sonar files, as is every projector position): the direct sound is at full scale 15.3 m
from the projector. On the three-row face (projector 4 m from the centre) every hydrophone
is overloaded, by 19.1 dB at 1.69 m down to 7.6 dB at 6.37 m; on the static frame by 16.7 to
35.6 dB; on the test AUV by 20.6 to 34.0 dB. A front end that only clips costs nothing
beyond the pulse itself (minimum range `c (T + r / c) / 2`: 78 m and 753 m for 0.1 s and
1 s on the face). Each second of recovery adds 750 m.

### 22.4 Limits

- Behavioural, not a circuit: one dead time and one time constant per stage, a hard limiter
  with no soft knee, no slew limit, no thermal tail, no latch-up, no protection-diode
  conduction at the input (which can charge an input capacitor through a different time
  constant than it discharges: here the charging and the decay share `tau_c`), no
  intermodulation beyond what a hard limiter makes.
- A sigma-delta converter driven past full scale may go unstable and take its own time to
  come back; that is the ADC stage's `dead_time`, a parameter, not a model of the modulator.
- Clipping makes harmonics above half the sample rate; the limiter works on the samples, so
  those alias instead of being removed by an anti-alias filter that in a real board sits
  between the stages. They are out of the processing band either way.
- The decision "clipped" ignores the stage's own recovering gain (a stage at gain 0.3 clips
  at the same input as at gain 1).
- Real (passband) records only: a complex envelope cannot be clipped.
- Before the window only the direct arrival is simulated. A strong echo or boundary return
  before the window that overloads by itself is not seen (none does in the Flank cases:
  the first surface return at 10 m depth is 26 dB below the direct sound at 1 m).
- Hull-borne (structural) paths from the projector to the hydrophones, and electrical
  crosstalk from the power amplifier, are not modelled; either can exceed the water path.
- No parameter of the Flank board's overload behaviour is known to us. Dead times, time
  constants, rails and the gain split in the scenarios, tests and study are illustrative.

---

## 23. What the open literature confirms, contradicts or refines (2026-11 search) [OURS]

Register of sources, access and the list of documents still wanted: `docs/REFERENCES.md`.
Code: `sim/bottom.py`, `sim/surface.py`, `acoustics.py`, `sim/noise.py`,
`configs/sediments.yaml`; tests `tests/python/test_sediment_literature.py`,
`test_literature_models.py`. Everything added is opt-in; one table value was corrected
(22.1). TR 9407 was not read; "the published model" below means what open documents print
and attribute to it. `sim/timespread.py` was not changed (findings only, 22.4).

### 23.1 Sediments: the table is complete

Three open documents close the gap of Sec. 13 and of `ORG_ARL_SURVEY.md` Sec. 10:

- names to mean grain size: Cintron (2001), Table 1 (the CASS/GRAB table, 23 rows);
- roughness: `w2 = 0.00207 h^2` cm^4, `h = (2.03846 - 0.26923 Mz) / (1 + 0.076923 Mz)` for
  `-1 <= Mz < 5`, `h = 0.5` for `5 <= Mz <= 9` (Snellen et al. 2013, eq. (5)); exponent 3.25
  for all (Snellen et al. 2011);
- volume: `sigma2 = 0.002` below 5.5 phi, `0.001` from 5.5 phi (both papers).

Conversions, each tested. Spectral strength: the papers' spectrum is `W = (h0 K)^-gamma w2`
with `h0` = 1 cm and `w2` in cm^4, two-dimensional and isotropic, so
`w2 [m^(4-gamma)] = w2 [cm^4] 10^(2 gamma - 8)` (`bottom.w2_from_cm4`); the regression then
lands on the two values that arXiv:1809.08459 prints in metres (1.410e-4 and 1.638e-5) within
0.3 %. Volume parameter: the published volume cross section
`5 delta sigma2 |1 - R^2|^2 sin^2(t) / (nu ln10 |P|^2 Im P)` (Snellen et al. 2013, eq. (3)) is
our `volume_strength` to 1e-10 (the identity is `(1 - R) / (1 + R) = P / (rho sin t)`), so
`sigma2` is the volume cross section per unit volume over the attenuation in dB/m, as we
had it. Loss: `delta` is the ratio of imaginary to real wavenumber in every source.

Rock and pebbles are not fluids, and the literature does not fit the fluid model to them:
the published model uses an "empirical expression" for gravel and rock (not printed anywhere
open), and measurements on rock are summarised by Lambert's law, `mu sin^2(t)`: `mu` = -13 and
-18 dB (arXiv:1601.06078, 100 kHz), -23 dB (Gruber 2019, 200 kHz), -10 dB (from -13 dB at 45
degrees, Fezzani et al. 2025). The table carries -16 dB with that range for `rock` and -9 dB,
flagged unconfirmed, for `pebbles`. The handbook's own rock curves (-8 dB at 20 degrees) are
above the largest Lambert law energy conservation allows (-5 dB): so is our type law
`searay_bottom` for rock (-7.2 dB at 20 degrees).

Family table, default model, dB at 10 / 20 / 45 degrees
(`PYTHONPATH=python python3 tools/boundary_models_study.py --family-only`):

| Sediment (phi) | 6 kHz | 100 kHz | 300 kHz |
|---|---|---|---|
| rock (Lambert -16) | -31.2 / -25.3 / -19.0 | same | same |
| pebbles (Lambert -9) | -24.2 / -18.3 / -12.0 | same | same |
| sandy_gravel (-1) | -34.9 / -27.6 / -22.0 | -26.0 / -18.7 / -14.4 | -22.5 / -15.2 / -10.9 |
| coarse_sand (0.5) | -37.8 / -30.3 / -23.7 | -29.4 / -21.9 / -18.4 | -25.9 / -18.4 / -15.3 |
| medium_sand (1.5) | -41.2 / -33.1 / -26.7 | -33.3 / -25.3 / -22.5 | -29.9 / -21.8 / -19.7 |
| fine_sand (2.5) | -39.9 / -30.4 / -24.4 | -36.7 / -27.7 / -23.6 | -34.3 / -25.5 / -22.7 |
| very_fine_sand (3.5) | -35.7 / -27.1 / -24.6 | -35.1 / -26.8 / -24.5 | -34.4 / -26.4 / -24.2 |
| coarse_silt (4.5) | -32.0 / -27.9 / -25.0 | -32.0 / -27.8 / -25.0 | -31.9 / -27.8 / -24.9 |
| medium_silt (5.5) | -35.7 / -31.7 / -28.3 | -35.6 / -31.7 / -28.3 | -35.6 / -31.7 / -28.3 |
| clay (9) | -36.4 / -32.0 / -28.4 | -36.4 / -32.0 / -28.4 | -36.3 / -32.0 / -28.4 |
| type law sand / mud | -43.7 / -42.9 / -42.3; -44.2 flat | -33.7 / -29.1 / -27.1; -40.3 / -38.7 / -38.0 | -26.4 / -21.6 / -19.5; -31.0 / -28.6 / -27.6 |
| type law gravel | -34.8 / -27.9 / -24.9 | -25.4 / -18.2 / -15.2 | -21.7 / -14.4 / -11.4 |

Reading, honestly:

- At 100 and 300 kHz the family is ordered: the level falls 9 to 10 dB from sandy gravel to
  fine sand (roughness scattering), then the silts and clays sit on a plateau that the volume
  term sets, with a 3 dB step down at 5.5 phi where `sigma2` halves. Sandy gravel agrees with
  the type law for gravel within 1 dB, the sands with the type law for sand within 5 dB.
- At 6 kHz the order is not monotonic: the sands at 10 to 20 degrees are below the silts
  (-41 against -32 dB at 10 degrees), because below their critical angle little sound enters
  a sand and its roughness term has fallen as `f^0.75`, while a silt lets the sound in and
  scatters it from the volume at a level that does not depend on frequency. That is what the
  published defaults say; the published model's stated range is 10 to 100 kHz (Gallaudet
  2001), so 6 kHz is an extrapolation. The type laws for sand and mud are 10 dB or more below
  the sand and silt rows at 6 kHz (the gravel law agrees with sandy gravel there); they state
  no range either. Nothing opened measures bottom backscatter at 4 to 10 kHz.
- `medium_sand` is the one kink: 2 dB below its neighbours at 6 kHz and 45 degrees, because
  its source gives `sigma2` = 0.001 where the rule gives 0.002 (REFERENCES Sec. 11).
- Against measurements at 45 degrees (Fezzani et al. 2025, calibrated, 35 to 440 kHz): medium
  sand about -25 dB and flat above 70 kHz, ours -22.5 (100 kHz) and -19.7 dB (300 kHz), so 2.5
  to 5.5 dB high and rising where the data are flat; sandy mud and muddy very fine sand about
  -22 dB, ours -28.3 (`sandy_mud`) and -24.5 dB (`very_fine_sand`), so 2.5 to 6 dB low.
  Snellen et al. (2013) found at 300 kHz fitted `w2` twice and `sigma2` half the defaults;
  Gallaudet fitted `sigma2` = 0.003 and exponent 3.00 at 68 kHz on a silt-sand bottom
  (78 % fines, Mz 6.36 estimated from porosity; 23.2 has the comparison). Class
  defaults are good to about +-3 to 6 dB; above 100 kHz they overstate sand.

### 23.2 Bottom scattering models

| Ours | Published | Verdict |
|---|---|---|
| perturbation factor | Jackson's form (arXiv:2009.12420) | equal (1e-10), as before |
| volume term | Snellen et al. 2013, eq. (3) | equal (1e-10); the published model adds slope and shadowing corrections to it that we do not have |
| `composite`: tilted perturbation result averaged over large-scale slopes | Olson and Lyons, arXiv:2106.05909, eq. (44), after McDaniel and Gorman (1983) | same structure; their conditions: k x small-scale rms height < 1, grazing above about twice the large-scale rms slope angle |
| split at k x rms height = 0.5 (`small_scale_kh`) | Fonseca et al. 2025, eq. (6), after Novarini and Caruthers (1994): Rayleigh parameter of the small scale = 1, i.e. `4 k^2 zeta^2 = 1` | the same number (tested with both integrals) |
| `small_slope` | lowest-order small-slope approximation; validity in Olson (2026) | form as before; now with limits: k h up to order 1 (pressure release), about 2 to 3 (sand), about 11 (mud), rms slope 10 to 60 degrees by exponent |
| `combined` (small-slope averaged over large-scale slopes) | the published model switches: Kirchhoff from 40 to 90 degrees grazing, composite below 40, "appropriate interpolation" (Siemes et al. 2009) | not comparable formula to formula: the interpolation is not printed anywhere open. Olson (2026) notes the composite model "has largely been superseded by the SSA" |

Recommendation: none needed for the formulas. A default change is the owner's: `small_slope`
is what the current literature uses and it is valid wherever `perturbation` is.

Later (2026-11-26, Sec. 33): the slope and shadowing corrections of the volume term and the Kirchhoff /
composite interpolation are now printed ([MJ89] (33)-(38)) and selectable (`mourad_jackson_1989`); our
`composite` and `combined` carry Wagner's shadowing; the Gallaudet figures below for the relations are
those before C5 (since C5 rho 1.148225, nu 0.986422: rho 7.5e-5 below the printed 1.1483).

*Against one printed measurement at 68 kHz (Gallaudet 2001; `test_gallaudet_boundaries.py`).*
What it cannot do first: the measurement does not tell the roughness models apart, and its
angular curves (data and the fitted model) are only figures (Fig. 15a), so the comparison is
with band means. The site is a silt-sand bottom (78 % fines, Mz 6.36 from porosity; the
source does not call it silty clay), 190-205 m deep. Printed numbers used: Table VI (p. 60),
the fitted model inputs rho 1.1483, nu 0.9864, delta 0.0033, sigma2 0.003, gamma 3.00,
w2 0.000518 cm^4; Ch. 6 Tables I-II (pp. 196-198), mean backscattering strength -22.6 dB at
48-66 degrees grazing and -28.7 dB at 29-37 degrees, raw values of the sonar equation (the
source puts the transmit-pattern bias at up to -9 dB, and both bands carry reverberation).
- With Table VI as the six inputs, `fluid_sediment` gives -22.8 dB (0.2 dB low) and
  -24.8 dB (3.9 dB high), the same for all five roughness models: for this slow (nu < 1),
  light sediment the roughness term is 20 to 30 dB below the volume term off the specular
  direction. The near-normal band (72-90 degrees, -19.4 dB printed) is not compared: our band
  mean there is -14.5 dB as a mean of intensity and -19.3 dB as a mean of dB, and the source
  does not say which it printed.
- Table VI's rho, nu and delta are what `sediment_from_grain_size(6.36, method="table_linear")`
  gives (within 4e-5), and w2 is our grain-size rule (0.0005175 cm^4): an independent second print
  of the class regressions. The default method since A5 (`docs/references/CONFORMANCE.md`), the
  printed relations J&R (11.1)-(11.3), gives rho 1.148249, nu 0.986430, delta 0.003267: rho 5.1e-5
  below the printed 1.1483, inside its rounding once the rounding of the printed 6.36 phi is added. The fit differs from the class in gamma (3.00 against 3.25, no effect
  here) and sigma2 (0.003 against 0.001).
- The class row `fine_silt` (6-7 phi) gives -27.6 and -29.5 dB: 5.0 and 0.8 dB low, 4.8 dB
  below the site fit in both bands (the volume parameter). Inside the +-3 to 6 dB of 23.1.
Nothing here points to a defect in the bottom model; the 3.9 dB at 29-37 degrees is inside the
source's own systematic uncertainty.

### 23.3 Sea surface

*Backscatter.* The published high-frequency model is `10 log10(sigma_r + sigma_b)`, roughness
plus bubbles (Gallaudet 2001, pp. 124-125, summarising the handbook and McDaniel 1993):
`sigma_b = delta_r sin(t) / (8 pi delta) (1 + 8 b e^-2b - e^-4b)`, `b = beta_I / sin(t)`,
`delta = 2.55e-2 f^(1/3)`, `delta_r = 0.0136`, and a facet term near the normal. It says the
model agrees with data for 12 to 70 kHz and 3 to 15 m/s within +-5 dB below 8 m/s. Two things
follow that we did not have:

- a ceiling. Once the layer is opaque the level is `delta_r sin(t) / (8 pi delta)`, whatever
  the wind ("saturation ... verified by several experiments"): -27.9, -29.3 and -30.4 dB at
  10 degrees for 12, 30 and 68 kHz, at most 3.7 dB more on the way there. The empirical
  laws in the tree have no ceiling: at 68 kHz, 15 m/s and 10 degrees Chapman-Harris gives
  -19.1 dB and the Kraus law -23.0 dB, 7 to 11 dB above it. At 30 kHz and 10 m/s the three
  agree within 5 dB (-25.5, -28.3, -30.0 dB at 10 degrees; the first with `extinction: apl_1994`,
the default before A1; -27.2 dB with the default `dahl_1997`).
- a consistency check of two sources. The module's bubble dynamics (Commander-Prosperetti,
  from arXiv:2410.14415) gives a total damping constant at resonance of 0.0544, 0.0797,
  0.1051, 0.1187 at 10, 30, 68, 100 kHz; the printed `2.55e-2 f^(1/3)` with f in kHz gives
  0.0549, 0.0792, 0.1041, 0.1184. And `delta_r` is `k a` at resonance: 0.01358 from
  Minnaert's radius. So the unit the source does not print is kHz, and neither constant is free.

Implemented as `surface.bubble_layer_surface_db` (scenario `model: bubble_layer_surface`),
with the optical depth `beta_I` taken from one of our loss laws (`extinction: apl_1994` or
`hall_novarini`), because the handbook's law for it is not printed anywhere open, or, the default
since A1 (`docs/references/CONFORMANCE.md` Sec. 1.1), from the published fit of Dahl et al. (1997)
(`extinction: dahl_1997`, Sec. 23.7); the facet term attenuated by the layer, exp(-2 beta_I / sin(t)) (Dahl et al. 1997 Sec. VI,
Dahl 1999 eqs. (11)-(12); the default since A2, `facet_attenuation: false` the model before); without the
small-scale roughness term (its empirical function is not printed), so between about 30 and
70 degrees it is a lower bound on the model with that term, not on data (D-193; below).

*Bubble loss per bounce: is there data to arbitrate between `apl_1994` and our population
model?* Not in anything we could open. The one measurement paper found by title (attenuation
from near-surface bubbles, 1 to 20 kHz, J. Acoust. Soc. Am. 2008) sits behind a challenge
page. The backscatter model cannot arbitrate either: at 10 m/s and above both loss laws put
the layer near saturation, and at 5 m/s they differ by 3.6 dB (30 kHz) and 4.5 dB (68 kHz) in
predicted backscatter at 30 degrees, inside the model's stated +-5 dB. Patchiness: no opened source
quantifies it. The adopted law stays.

*Against one printed measurement at 68 kHz and 3 m/s (Gallaudet 2001, Ch. 6 Tables I-II,
pp. 196-198; `test_gallaudet_boundaries.py`).* The "lower bound between 30 and 70 degrees" is
not supported by it: `bubble_layer_surface_db` is ABOVE the printed band means, -38.1 dB
against -41.5 dB at 44-66 degrees grazing (3.4 dB) and -38.3 against -51.3 dB at 27-38
degrees (13.0 dB); with `extinction: hall_novarini` 12.6 and 22.2 dB above; chapman_harris
15.1 and 19.9 dB above, kraus_surface 10.7 and 15.8. At 3 m/s the bubble term is in its
sparse limit, proportional to the optical depth, which is our loss law's (0.0024 for
`apl_1994`), so this is the part of the model that the source does not print. Whether the
model or the measurement is off cannot be told from this data: the levels are raw sonar-
equation values with a transmit-pattern bias of up to -9 dB (which makes them low), the
averaging is not stated and the statistics are heavy-tailed (scintillation index 3.7 and 14),
the 27-38 degree band carries bottom reverberation, the site was dominated by the towship's
wake, and the one wind reading was 4.5 hours old. The source's own statement (p. 140) is that
its run-1 mean curve (Fig. 10, a figure) is within +-5 dB of the published model at 30-60
degrees of incidence. Bubble clouds from breaking ship waves peak at -23.1 to -25.2 dB
(Table III, p. 158), "within 1dB" of the saturation level (eq. (11)); ours reaches each within
1 dB between 27.5 and 48.4 degrees of grazing, 13 dB above the ambient model at 3 m/s with
`apl_1994` (19 dB with the default `dahl_1997` since A1, which also brings the two band means to
-43.7 / -44.4 dB: 2.2 dB below and 6.9 dB above the printed values, Sec. 23.7).

*Forward loss, coherent reflection.* `exp(-Gamma^2 / 2)` is the Gaussian-height result;
no opened document gives measured coherent loss against the Rayleigh parameter (22.4).

*Wave statistics.* Pierson-Moskowitz: `S = a g^2 / w^5 exp(-b (g / (U w))^4)`, a = 8.1e-3,
b = 0.74, U at 19.5 m (Ead 2004, eq. (5.1)): our vertical speed is its second moment exactly;
our rms height uses significant height 0.21 U^2 / g where the constants give 0.2092 (0.4 %).
Cox-Munk: upwind 3.16e-3 U, crosswind 3e-3 + 1.92e-3 U at 12.5 m, 1 to 14 m/s
(arXiv:2210.05456, eq. (12)); the sum is 0.8 % below our total 0.003 + 0.00512 U. Added:
`acoustics.mean_square_slope_components`. The sea is steeper along the wind than across it
by 1.2 to 1.5; the time-spreading model takes it isotropic. Chapman-Harris's formula and
range could not be confirmed (no open copy); since 2026-11-26 both are via secondary in McDaniel 1993
eq. (27) (end of Sec. 23.7).

### 23.4 Time, angle and Doppler spreading of forward scatter

The papers that measure this (Dahl 1996, 1999, 2001, 2004; Preisig and Deane 2004) could not
be opened: publisher challenge pages, no open copies listed. What was found:

- Doppler width against steepness. Dessalermos (2005) tabulates the Doppler spread of each
  resolved path at ten ranges (8 to 16 kHz probes, 30 m of water): it grows with a path's
  excess delay at every range, e.g. 0.89, 1.10, 2.00, 2.56, 2.85 Hz at 2300 m and 0.66,
  1.30, 2.06 Hz at 4350 m. Later paths are steeper and have more surface bounces. That is
  the behaviour of `2 f v sin(g) / c` with bounces adding, and the opposite of a width that
  goes as `1 / sin(g)` (TR 0702 p. 101), under which the first, most grazing arrivals would
  be the widest. The wind is not stated there, so it is a trend, not a test; the magnitudes
  (0.7 to 2.9 Hz at 12 kHz) are those of Sec. 21 (0.5 to 2.2 Hz at 12.5 kHz in 4 m/s).
- Model too coherent at low grazing (implied rms height 1.38 x Pierson-Moskowitz): the
  Pierson-Moskowitz constants are confirmed, so the factor is not a slip in our numbers. The
  spectrum is for a fully developed wind sea; swell adds height without vertical speed in
  proportion. No opened measurement of coherent reflection against the Rayleigh parameter.
- Scintillation index above 1 on multi-bounce arrivals: not addressed by anything opened
  for forward scatter. (For backscatter the literature does report indices above 1 that grow
  as the resolution cell shrinks and the grazing angle falls, 22.5; it is a different
  mechanism.)
- Facet decay time against the rule of thumb: nothing opened.

Recommendation: none from the literature beyond what Sec. 21 already proposes; the wanted
list names the pages that would settle each point.

*Added 2026-11-26.* Dahl 1996, 1999 and 2004 were since supplied by the owner and read on the page
images (`docs/references/surface_forward_scatter_dahl_1996_2004.md`,
`docs/references/surface_bistatic_dahl_1999_mcdaniel_1986.md`). What they change in the points above:
- Angle spread: our facet model's geometry is theirs (Dahl 1996 eq. (15), sigma_theta_h = q s_L
  sin(g) / (1 + RD/SD); ours has q = sqrt(2) against the fitted 1.348). Its slope is not: the papers
  use the large-scale slope (Dahl 1996 eq. (A7), 0.0046 ln(2.1 U^2); Dahl 1999 s_L^2 = 0.017 at 4 m/s),
  ours the Cox-Munk total, 1.4 to 2.2 times larger. Our coherence lengths across the path come out
  21-39 % short at five of Dahl 1996's six sets and 67 % short at 1.5 m/s; with s_LA they match within
  0-19 %. Dahl 1999's measured angle spreads imply a smaller slope still (0.008-0.011 at 4 m/s): open.
- Decay time: two measured decays exist only as figures (Dahl 1996 Fig. 2, Dahl 2004 Fig. 3c, +-1 dB).
  Both reject the rule of thumb by 8-16 dB at 5-14 ms after the pulse and put our facet tail 4-10 dB too
  slow; the large-scale slope and the exact Kirchhoff geometry together bring it within 1-4 dB.
- Coherent fraction: not measured in any of them (they work at chi >> 1). Scintillation: "approximately
  exponentially distributed" for one set (index about 1). Doppler spread: not given.
- Vertical coherence at 6-11 degrees (Dahl 2004, ASIAEX): our facet model and geometric optics are both
  about 2 times short; Dahl's small-slope model fits.
- Bubble attenuation per bounce: Dahl 1996 eq. (17) prints twice our exponent; Dahl 1999 eq. (12) has
  ours and calls the 1996 equation misprinted.
- Applied (docs/references/CONFORMANCE.md A4): time spreading takes the large-scale slope of eq. (A7)
  from the wind by default (`acoustics.large_scale_mean_square_slope`; the Cox-Munk total stays as
  `time_spread.surface.slope_law: cox_munk_total`). Dahl 1999's smaller implied slope is recorded, not
  followed (an expected failure in `tests/python/test_forward_scatter_dahl.py`). Against SPACE'08 it
  makes the steep arrivals' tails fit worse: Sec. 21.4 item 5.
- The exact Kirchhoff tail (Dahl 1996 eqs. (4), (9), (10) integrated over the surface) is opt-in as
  `time_spread.decay_time: kirchhoff_go` (Sec. 16.6). It fits Dahl 2004 Fig. 3c (1.0-1.4 dB rms) and
  Dahl 1996 Fig. 2 (2.5-2.9 dB rms) where the facet tail is 3.5-4.2 dB off ([NF] Sec. 3.3), and Table I's
  across-path coherence with s_LA within 20 %; with the wind's eq. (A7) slope its coherence is 19-28 %
  short at four of five sets. Against SPACE'08 it does not help the steep tails (Sec. 21.4 item 5:
  measured over model above 12 degrees 1.89 with facet, 2.10 with it). Not made the default.

### 23.5 Reverberation statistics

No published default for the K shape exists to adopt, and the literature says why. The
shape "is related to the effective number of scatterers within a resolution cell" (Abraham
and Lyons 2002, as quoted in arXiv:1901.08023), and the scintillation index of roughness
backscatter "increases as resolution increases, grazing angle decreases, and spectral
strength increases" (arXiv:2106.05909; 100 and 10 kHz). At 100 kHz and 3 cm resolution every
seabed type measured, rock, gravel, sand and mud, has an index well above 1, falling towards
1 as the resolution is reduced without reaching it (Lehman 2022); on rock a single K
distribution fails and mixtures are needed (arXiv:1901.08023). So `statistics.shape` must
stay a required input, tied to the sonar's cell. Abraham and Lyons (2002) is now read (Sec. 14.4):
it gives the rule from the number of scatterers per cell, which `statistics.scatterers_per_m2`
and `patches_per_m2` implement, but no density for any seabed, so the density is a required
input in the same way.

### 23.6 Targets, noise, medium

- Targets: no open copy of Urick's table of simple forms was found; the cylinder's obliquity
  factor stays `cos` as the Kirchhoff integral of arXiv:1805.06945 gives it. Wanted.
- Ambient noise spectrum: a third open print of the four-term fit (Hurt 2005, eqs.
  (2.7)-(2.9) and listing), with its attributions: wind to Wenz (1962), thermal and shipping
  to Urick (1983). Constants identical to ours. Its eq. (2.7) prints `7.5 w` where its own
  listing has `7.5 w^0.5`. Coates (1990), named in our docstring, was not opened.
- Spatial coherence: isotropic `sin(kd) / kd` confirmed as printed (Shajahan et al. 2022, eq.
  (3)). For surface-generated noise the Cron-Sherman model (their eq. (4), vertical pair:
  `2 [sin x / x + (cos x - 1) / x^2] + 2i [sin x / x^2 - cos x / x]`) is added as
  `noise.surface_noise_coherence` (any geometry, by quadrature; equal to the closed form to
  1e-10). Its real part first vanishes at 0.371 wavelengths against 0.5 for isotropic noise;
  the same paper shows it failing in shallow, range-dependent water (first zero off by up to
  30 %). The noise generator still uses the isotropic matrix.
- Impulsive noise: nothing new opened (alpha = 1.7 for the Singapore site model stays the
  only number, from the UACR).
- Absorption: our Francois-Garrison is within 0.6 % of 21 values tabulated for Arctic
  profiles (Col 2010, Table 1: 0.1, 1 and 10 kHz, surface to 3500 m, pH 7.63 to 7.95), and
  our Ainslie-McColm form is the one printed there (eq. (2.3)) and reproduces its two quoted
  relaxation frequencies (0.769 and 41.372 kHz). Stated validity ranges of both formulas
  were not read.
- Sound speed (Mackenzie, Marczak), Hamilton's regressions: not opened; unchanged.

### 23.7 The bubble layer's optical depth from a published fit (`extinction: dahl_1997`, the default since A1)

Sources: Dahl, Plant, Nuetzel, Schmidt, Herwig and Terray, JASA 101, 2583-2595 (1997) [D97], and
McDaniel, JASA 94, 1905-1922 (1993) [McD93], as `docs/references/surface_papers_mcdaniel_dahl.md`
extracts them. Added opt-in; the default since A1 (`docs/references/CONFORMANCE.md` Sec. 1.1:
a printed fit wins over a secondary's loss law, and Dahl (1999)'s beta_I <= 0.0012 at 30 kHz,
about 4 m/s, lies 0.7 dB below it and 5.2 dB below `apl_1994`); `apl_1994`, the default before,
stays selectable. No shipped scenario uses `bubble_layer_surface`. Tests `test_surface_dahl_1997.py`,
`test_gallaudet_boundaries.py`.

What is still wrong or unknown, first:
- **Nothing above 70 kHz.** [D97]'s data end at 70 kHz and [McD93]'s at 60 kHz. Above 70 kHz the
  law is the 70 kHz fit scaled as f^0.8 (ours, with a warning); the resonant radii there (27 to 10
  micrometres at 120 to 330 kHz) are below the smallest bubble counted in any population shown. The
  FLS bands have no support from this law or any other in hand.
- **Coastal against open ocean has no parameter.** [McD93] p. 1917: coastal waters exceed the open
  ocean by about 10 dB before saturation at 3-60 kHz, 5 dB of it attributed to whitecap coverage.
  Table II is one North Sea site. A named multiplier on beta_I is the only form the papers support;
  it needs the owner (G-21).
- **An excess remains at low grazing.** At 68 kHz and 3 m/s the 27-38 degree band is still 6.9 dB
  above Gallaudet's printed mean; against Urick and Hoover's 60 kHz open-ocean curves (McDaniel
  Fig. 18, read from the figure, +-1.5 dB) the model is +5.2 to +7.0 dB at 3.9-6.4 m/s and 15-30
  degrees. No law in hand explains it. Candidates: the averaging of the printed means (a mean of dB
  lies 3.4-4.5 dB below the dB of the mean under Dahl and Plant's statistics) and the omitted
  roughness term; neither is proven.
- One site, one angle (17 degrees), and the acoustic data were forced to the saturation levels of
  Table I (a calibration uncertainty), so the absolute low-wind level carries that forcing.

The law. [D97] Table II: `log10 beta_I = a + b log10 U10`, (a, b) = (-6.16, 5.50) at 26.5 kHz,
(-6.70, 6.40) at 50 kHz, (-5.75, 5.35) at 70 kHz, obtained by inverting their eq. (17) (our
`bubble_backscatter`, the same formula) on 1-minute averages at 17 degrees; U10 is the wind
corrected to 10 m, our `wind_speed`. Between the three frequencies `log10 beta_I` is interpolated
linearly in `log10 f` (ours; it is the table exactly at its frequencies and continuous); outside
26.5-70 kHz the nearest fit times `(f / f_end)^0.8`, the trend [D97] state (p. 2592). Warnings below
2.5 m/s (their fit is dashed there) and above 13 m/s (beyond their data), as the other laws warn
outside their ranges; the value is still the fit's. beta_I is one vertical crossing in nepers of
intensity, [D97] Sec. VI's convention and ours.

What it changes against `apl_1994` (the default before A1; computed):
- beta_I of `apl_1994` over that of `dahl_1997`, dB, at 2 / 3 / 5 / 10 / 15 m/s: +10.1 / +5.7 / +3.9 /
  -4.0 / -10.9 at 26.5 kHz; +15.2 / +9.1 / +5.3 / -0.6 (8 m/s) / -13.8 at 50 kHz. Above about 8 m/s
  backscatter barely depends on beta_I (saturation): `apl_1994` gives up to 15.1 dB more backscatter
  at 2 m/s and between 2.5 dB less and 3.7 dB more above 8 m/s (the note's grid, its Sec. 3.2).
- Gallaudet, 68 kHz, 3 m/s (beta_I 5.8e-4 against 2.4e-3): band means -43.7 dB at 44-66 degrees
  (2.2 dB below the printed -41.5; `apl_1994` 3.4 dB above) and -44.4 dB at 27-38 degrees (6.9 dB
  above -51.3; `apl_1994` 13.0). The reference note computed -43.4 / -44.1 with the 70 kHz fit
  scaled as f^0.8 instead of the interpolation: 0.3 dB apart, both held by the test.
- Wind exponent at 17 degrees, 2-7 m/s (least squares on 51 winds): `dahl_1997` U^5.37 / 6.20 /
  5.10 at 26.5 / 50 / 70 kHz against the measured U^5.5 / 6.4 / 5.3 ([D97] p. 2591); `apl_1994`
  U^4.25 / 4.06 / 3.91 (3.4 to 4.25 depending on how the winds are sampled, because that law
  changes form at 6 m/s); `hall_novarini` U^2.63 / 2.12 / 1.72.
- Urick-Hoover 60 kHz (figure readings, characterisation only): every point within +8 dB with
  `dahl_1997` (largest +7.0); with `apl_1994` up to +12.2 dB.

Also confirmed by these papers (no change; `test_surface_papers_1997.py`): the bubble term and its
limits are [D97] eqs. (17)-(19) and [McD93] eqs. (9)-(12); the damping 2.55e-3 f^(1/3) is printed
with f in Hz, our kHz form; the saturation at 17 degrees is within 0.1 dB of [D97] Table I; the
facet term is [McD93] eq. (7); Chapman-Harris is [McD93] eq. (27) (via secondary; range 400-6400 Hz,
wind to 15 m/s, low grazing angles: the "below about 40 degrees" we used to print is not in it).

## 24. The surface image in a link budget; own depth as a lever [OURS]

`python/gpusonar/lloyd.py`, `depthplan.py`, `target_classes.py`; `tools/flank_depth_planner.py`,
`tools/surface_image_validation.py`. No source beyond the repository's own functions: the image
construction is derived in the module's docstring, the roughness factor is
`acoustics.rough_coherent_reflection`, the bubble law `sim.surface` `apl_1994`, the bottom
`sim.propagation.rayleigh_reflection`, the cylinder `sim.targets`.

*The factor.* One way, re the direct path: `H(f) = 1 + mu (R_d / R_s) exp(-i k (R_s - R_d))`,
`mu = -exp(-Gamma^2 / 2) 10^(-L_b / 20)`, plus a scattered power
`S = (1 - exp(-Gamma^2)) 10^(-L_b / 10) (R_d / R_s)^2` with no fixed phase. Two way, monostatic:
transfer function `H^2` (`H_tx H_rx` when the projector is not at the array's depth), mean
intensity `(|H|^2 + S)^2` because the surface has changed in the two-way travel time. Three
figures are reported: single frequency; energy over the band; peak of the compressed coherent
echo (the one a detection budget uses). With a bottom the sum runs over the layer's images.

*What the band does.* Nulls at `z1 z2 = n lambda R / 2`. The n = 0 null (the surface) is the same
at every frequency: a wide band does not fill it. The n-th null's phase spreads by
`2 pi n B / fc` over the band: at n = 1 with 4 to 6 kHz the energy is -3.7 dB and the peak -6.2 dB
where one frequency gives a null. Beyond `z1 z2 = lambda R fc / (2 B)` the pattern is gone: the
paths are resolved, the direct-surface and surface-direct echoes coincide (+6 dB peak), and the
energy is 1 + 4 + 1 (7.8 dB).

*Roughness at long range.* The grazing angle of the surface path is `(z1 + z2) / R`: 0.07 degrees
for 10 m and 4 m at 12 km, 1.1 degrees for 225 m. `Gamma = 2 k h sin(grazing)` is then small for any
plausible height: the surface is a mirror, and sea state enters through noise and bubbles, not
through roughness. The rms height is an input of its own (Sec. 21: measured heights did not follow
the wind law).

*Bubbles.* The `apl_1994` law goes as `1 / sin(grazing)` (floored at 2 degrees by `sim/surface.py`)
and gives about 5 dB a bounce at 9.8 m/s with that floor (11 dB without it at 1 degree): it weakens the surface path, so the null fills and the
lobe's gain is lost. No validity range is stated by its sources; a target inside the bubble layer
is not modelled. A bound, not a prediction.

*Measured* (`docs/design/surface_image_validation.json`): simulator image-source paths, both
engines, own depth 10 to 600 m, target 4 / 30 / 150 m, 12 and 3 km: within 0.8 dB (peak) and
1.1 dB (energy), largest in the nulls (the sweep's taper; the model's band is flat). Through the
C++ chain with noise: within 0.6 dB from -15 to +12 dB. Bellhop, one way at 12 km: surface image
only, energy within 0.6 dB (0.1 dB except in the 10 m / 4 m null, where the arrivals file's digits
limit Bellhop); 100 m over sand, the image series within 0.1 dB in energy and 0.2 dB in two-way
peak. The projector 1.5 m below the array (flank_long_range) is 1.2 dB in a null.

*A finding on the way.* For the same target in free field the chain's detector reports 12.2 dB
less than the link budget's SNR. A 0.5 m range cell recovers 3.3 dB, a rectangular aperture
window 1.9 dB, both 5.1 dB; the simulator takes a source level as a peak pressure where the
budget is an energy equation (3 dB, by inspection, HARDCODED_AUDIT P-5); about 4 dB is not
explained.

*Not modelled.* Refraction in the closed form (Bellhop when the environment has a profile), the
scattered energy's spread in delay and angle (so `peak_db` leaves it out), a rough bottom, the
vertical offsets of stacked rows (the array is one depth), reverberation (margins are noise-limited).

## 25. Depth from multipath timing; rays in a layered profile [OURS]

Nothing in this section is taken from a source: the derivations are ours, checked against closed forms, an independent
Runge-Kutta integration, the simulator's image paths, and Bellhop run as a separate program (`tests/python/test_raytrace.py`,
`tests/python/test_multipath_depth.py`). Numbers are from `tools/multipath_depth_study.py` → `docs/design/multipath_depth_study.json`.

### 25.1 The two-way arrival set

Flat surface, straight rays, horizontal range r, target at depth z_t, the array at z_a and the projector at z_p
(a vertical lever arm; 1.5 m on the face). One way, from a point at depth z:

    R_d(z) = sqrt(r² + (z_t − z)²)        direct
    R_s(z) = sqrt(r² + (z_t + z)²)        by the surface (the image of the target at −z_t)
    τ(z)   = (R_s − R_d) / c  ≈  2 z z_t / (r c)            (exact form used; the approximation is good to 0.2% at 12 km)

The echo travels every outbound path with every return path, so there are four arrivals:

| Paths (out, back) | Delay after the first | Amplitude re the first |
| --- | --- | --- |
| direct, direct | 0 | 1 |
| direct, surface | τ(z_a) | μ_a R_d / R_s |
| surface, direct | τ(z_p) | μ_p R_d / R_s |
| surface, surface | τ(z_p) + τ(z_a) | μ_p μ_a (R_d / R_s)² |

μ = −ρ_c 10^(−L/20) is the surface's coefficient: −1 for a flat pressure-release surface (the echo is inverted),
ρ_c = exp(−Γ²/2), Γ = 2 k h sin(grazing) for rms height h, L a bubble loss in dB. With z_p = z_a the middle two
coincide and the echo is the triplet +1, −2, +1 at 0, τ, 2τ: the one-leg arrival is 6 dB above the direct one. At
12 km from 225 m to 150 m, τ = 3.75 ms; the 1.5 m lever arm splits the middle pair by 2 × 1.5 × z_t / (r c) = 25 µs,
an eighth of a carrier cycle, which the pattern carries. In shallow water each leg also has the bottom's images
(reflection coefficient: Rayleigh, at each image's grazing angle; an elastic solid's, Sec. 6.5, for a bottom with
shear such as `rock`), and the two-way set is the product of the two legs'.

In the frequency domain the echo's transfer function is H(f) = Σ a_k exp(−i 2π f τ_k) = (1 + μ e^(−i2πfτ))² for the
triplet, |H|² = 16 sin⁴(π f τ): the Lloyd-mirror ripple of the echo's spectrum, period 1/τ = c r / (2 z_own z_t).

### 25.2 The estimator

The compressed output of the beam at the detection, y(t) (baseband, band B about f_c, noise power σ² per sample), is
A Σ_k a_k e^(−i2πf_cτ_k) χ(t − t_0 − τ_k) + noise, χ(τ) = sinc(Bτ) for a flat band. For a candidate depth z the
generalised likelihood ratio over the unknown complex amplitude A and the time t_0 of the direct arrival is

    T(z, t_0) = |Σ_k conj(a_k) e^(+i2πf_cτ_k) y(t_0 + τ_k)|² / Σ_jk a_j conj(a_k) e^(−i2πf_c(τ_j − τ_k)) sinc(B(τ_j − τ_k))
    L(z) = max over t_0 of T / σ²,            L_1 = |y|²_peak / σ²   (one arrival)

a rake over the predicted arrivals, normalised by the pattern's energy. It is one statistic for resolved arrivals and
for overlapping ones (where it matches the spectral ripple). σ² is the median of |y|² over 128 cells ahead of the
earliest possible arrival, over ln 2. The search over t_0 is anchored: the echo's strongest sample is one of the
pattern's strong arrivals, so only the alignments that put one there are tried (13 values of t_0 per strong arrival).

*Fringes.* L(z) oscillates with the carrier phase of the surface-surface arrival: one fringe per
Δz = r c / (2 f_c (z_a + z_p)) (4 m at 12 km from 225 m, 0.33 m at 1 km). The envelope of the fringes has the width of
one delay cell, r c / (2 B (z_a + z_p)) = f_c / B fringes (10 m at 12 km). Within a ping the fringe is real and gives
the fine depth; the Cramér-Rao bound for the pattern (Fisher information of s(f; z, t_0) with A projected out) is
centimetres at 25 dB, and the measured scatter is within the depth grid of it. Along a track the fringe envelope is
summed over pings (target depth and surface move by more than a fringe between pings). Sigma is the spread of exp(L)
over depth, so neighbouring fringes and envelope sidelobes widen it: near the threshold the error is at times a whole
delay cell (9 m at 12 km) and the sigma covers 94% within two sigma there.

*Decision.* A depth needs L(z) − L_1 ≥ 12. For the resolved triplet the pattern holds 6 units of energy against 4 in its
strongest arrival, so the gain is a third of the echo's total SNR: single-ping depth needs the strongest arrival at
about 15 dB (22% of pings at 11.9 dB, 82% at 14.7 dB, all at 17.6 dB, 12 km); a track of 8 pings at 11 dB gets it.

### 25.3 When it cannot work

- **Too shallow (surface cancellation).** For (τ_p + τ_a) B < about 3 the pattern is a smooth weighting of the band,
  and so is an absorption tilt (6 dB across 4-6 kHz over 24 km), a tapered replica or a target's own response: a Hann-
  weighted single echo is fitted by the pattern 33% of its energy better than by one flat arrival for τB up to 2, 24% at
  2.5, and worse from 3 on (computed;
  with τB ≥ 1 a 31 dB single echo passed as multipath in a third of pings). The search therefore starts at
  z_t = 3 r c / (4 B z_own): 30 m at 12 km from 225 m, 135 m from 50 m, 2.5 m at 1 km from 225 m. A ship at 2 to 6 m is
  never measurable at long range, and a sonar at 10 m measures nothing at 12 km (`merged`).
- **No surface path.** Bubbles at a high sea state (a loss per bounce), or roughness at steep grazing: at 1 km from
  225 m (21°) a 0.3 m rms surface leaves exp(−Γ²/2) ≈ 0, at 12 km (1.8°) it is a mirror. Told the roughness, the stage
  says `no_surface_path`; taken for flat, one of two pings at 3 km gave 76 m for 150 m with a sigma of 0.3 m.
- **Shallow water without the bottom in the pattern.** The surface-only pattern locked onto bottom echoes (99.7 m for
  70 m in 100 m of water); with the bottom's images, 70.1 m. Flagged when the water depth is known.
- **Extended targets.** Five highlights of one sign over 20 to 100 m of range, no surface: never taken for multipath
  (gain −14 to −193); under a surface the depth came out right. Highlights that happen to lie at 0, τ, 2τ with signs
  +, −, + would pass; a rigid body does not make them.
- **Refraction** (next).

### 25.4 Refraction: the delay is not profile-free

A constant gradient g makes every ray an arc of radius c / (g cos θ). To first order this is straight rays under a
surface that curves away by d_1 d_2 g / (2c) between points d_1 and d_2 from the reflection point, which raises both
effective depths; with d_1 d_2 = r² z_own z_t / (z_own + z_t)²,

    τ_refracted / τ_flat − 1 ≈ r² g / (2 c (z_own + z_t)).

Against the ray code in isothermal water (g = 0.017 /s), vehicle at 50 m, target at 120 m: 3.4% at 1 km (rule 3.3%),
32% at 3 km (30%), 143% at 6 km (120%); target at 20 m: 8.3%, 82%, 374%. The flat formula's depth is wrong by that
fraction: the multipath depth is less sensitive to the gradient than the elevation depth (r² g / 2c in metres) only by
the factor z_t / (z_own + z_t). The stage takes an assumed gradient out by this rule (120.1 m and 122.1 m for 120 m at
1 and 3 km, 141 m at 6 km where the first order no longer holds) and puts what is not known of it,
z_t r² σ_g / (2 c (z_own + z_t)), into the sigma. Through the stage-2 thermoclines the question is often moot: from
50 m, in the three profiles with a thermocline, there is no direct path to either target at 6 and 12 km, and at 3 km
in five of the six cases; and in the deep profile
(vehicle at 225 m) the flat depth of a 150 m target is −0.2%, −2.4%, −13.5% off at 1, 3, 6 km and there is no
surface-reflected path at 12 km. The right pattern in such water is the ray code's eigenrays through the ladder's
profile; that is not built into the stage.

### 25.5 Rays in a piecewise-linear profile

`python/gpusonar/raytrace.py`. In a layer with dc/dz = g, with s the sine of the grazing angle (positive going down)
and p = cos θ / c the Snell constant: from d(cos θ) = p g dz and dz = tan θ dr,

    ds/dr = −p g          (s is linear in range, through a turning point as well)
    c = sqrt(1 − s²) / p  (so z = z_1 + (c − c_1) / g)
    dt = dr / (c cos θ) = −ds / (g (1 − s²)),        t_b − t_a = (atanh s_a − atanh s_b) / g

and a ray is stepped from layer boundary to layer boundary in closed form, mirrored at the surface and bottom.
Eigenrays: a fan of launch angles, brackets of the receiver depth between neighbours with the same history of
reflections and turns (intervals whose ends differ in history are halved until they do not), bisection. Amplitude:
the power in cos θ_0 dθ_0 dφ crosses the area r dφ |∂z/∂θ_0| dθ_0 cos θ_r, so I/I_1m = cos θ_0 / (r |∂z/∂θ_0| cos θ_r)
(1/R² in isovelocity water); at a caustic the amplitude is clipped at ten times spherical and marked, and no caustic
phase is applied. Checked: isovelocity image times to 0.2 µs and amplitudes to 0.2%; the Lloyd pattern to 0.05 dB;
the circle of a constant-gradient ray to 1e-10 and its time to 1e-12; a thermocline with turns and bounces against
Runge-Kutta to 2 cm and 2 µs; Bellhop's arrival times to 20 µs and amplitudes to 1.5 dB away from caustics;
`elevation.ray_depth` (small Snell steps) to 2 m.


## 26. A basin's late reverberation, a trial in fjord water, the reach of the tail, a wandering coherent arrival [OURS]

Three additions that follow from the first comparison with measured data in the long-range
array's band (Sec. 21.6). Sources: the same dataset (SFI Smart Ocean, van Walree et al., IEEE
DataPort 2025, doi:10.21227/3aa6-4k33, CC BY 4.0; its descriptor article, read as
hal-05793814) through the soundings of Sec. 21.6, and for 26.3 the "Purple" channels of the
Underwater Acoustic Channel Repository (doi:10.5281/zenodo.21287414, CC BY 4.0), two files
fetched again. No formula or coefficient here is from a paper: the decay law is fitted, the
rest is derived below and tested against closed forms. Everything is opt-in; without the new
keys the eigenrays and records are bit for bit what they were (tested; the time-spread module
compared with its committed version over 128 combinations of its earlier options).

**26.1 Late reverberation of a basin** (`sim/basin.py`, key `basin_reverberation`;
`tools/basin_reverberation_fit.py`, `docs/figures/basin_reverberation_fit.md` and `.png`).

*The measured curves.* For each hydrophone the share of the received energy still to come,
against delay after the first arrival (median of 80 soundings with 0.745 s chirps), is a
straight line in dB from 10 ms down to where the noise correction stops being safe (-40 dB):

| Form, numbers fitted | R1, 274 m: rms / largest misfit, dB | R2, 1020 m |
| --- | --- | --- |
| exponential, 2 (energy, decay) | 0.59 / 1.33 to -30 dB; 0.81 / 2.14 to -40 dB; T = 0.145, 0.158 s | 0.55 / 1.57; 0.49 / 1.59; T = 0.160, 0.162 s |
| power law, 3 | 0.18 / 0.47; 0.33 / 0.79; exponent 11 to 14, scale 1.1 to 1.5 s | as the exponential: it converges to its exponential limit (exponent above 400) |
| two exponentials, 4 | 0.17 / 0.44; 0.24 / 0.51; T = 0.10 and 0.20 s, 0.83 : 0.17 | as the exponential |

An exponential describes both to about half a dB with the same decay at both ranges
(0.145 to 0.162 s; 27 to 30 dB per second; a "reverberation time" to -60 dB of 2.0 to 2.2 s):
the decay belongs to the basin, as a room's does. A power law with an exponent of 11 to 14 is
an exponential with a slight curvature; the gain of 0.4 dB at one range for one more number
does not justify it, and the law implemented is the exponential alone. Fitted from 10 ms to
-30 dB and read back as the simulator would produce it (the modelled arrivals as one arrival
at delay 0, the tail with `energy_db` re them):

| | R1, 274 m | R2, 1020 m |
| --- | --- | --- |
| `energy_db`, `onset_s`, `decay_s` | -4.2, 0.010, 0.145 | +0.2, 0.010, 0.160 |
| 90 % / 99 % / 99.9 % of the energy within, ms: model (measured) | 156 (165) / 489 (465) / 823 (866) | 272 (275) / 642 (636) / 1011 (1012) |
| rms delay spread, ms: model (measured) | 102 (100) | 143 (145) |
| tail's energy re the source's at 1 m (source level 183 dB) | -43.1 dB | -61.1 dB |
| share of the late energy that repeats over five chirps 3 s apart | 0.5 to 0.7 | 0.35 to 0.65 |

The tail holds 27 % of the energy at 274 m and 51 % at 1 km. Relative to the source it is
18 dB weaker at 1 km than at 274 m, more than spreading (11 dB): the late field is not that of a
uniformly filled room, and `energy_db` is given relative to the modelled arrivals at the
range in question, not as one level for the basin. The hydrophones were 1.2 km apart: nothing
was measured about coherence across an array.

*The model* (docstring of `sim/basin.py` for the full statement). A one-way response gets a
tail `x * g`: the modelled signal convolved with a kernel of independent Gaussian samples of
variance `E p(tau - onset)`, `p(u) = exp(-u / T) / T`. Closed forms: share later than t,
`exp(-(t - onset) / T)`; mean delay `onset + T`; rms spread `T`. Two-way: an echo becomes
`echo * (delta + g_out) * (delta + g_back)`. The term with `g_out` is the sound that reached
the target late and came straight back: it has the echo's own wavefront (the full array gain,
smeared in range), energy E. The terms with `g_back` arrive by way of the basin: diffuse,
energy `E + E^2` with the variance envelope `E p + E^2 (p * p)`. An echo's tail therefore
holds `2 E + E^2` of its energy (-0.4 dB at 274 m, +5.0 dB at 1 km). Diffuse: a sum of plane
waves (about 1.3 k D + 16 of them for an array of extent D), each with its own kernel, from
azimuths evenly round the horizon (`coherence_m: isotropic`: coherence `J0(k d)`) or from a
Gaussian sector of rms width `sqrt(2) / (k L)` about `bearing_deg` (coherence `exp(-(d / L)^2)`
across it), elevations Gaussian about the horizontal (10 degrees rms by default: an
assumption). `repeatable` is the share of the energy that is the same on every ping; the
frozen part belongs to places in the water, so an array that has moved sees it decorrelated
as `J0(k x)`. `own_ping_db` adds the basin's answer to the ping itself, the transmitted pulse
convolved with a diffuse kernel of the same law. THE DATA DO NOT GIVE THAT LEVEL: they were
taken 274 m and 1 km from a source, not at it. It exists as a what-if.

*Assumed, not measured:* the coherence across an array; the elevation spread; that the tail
of an echo is that of two one-way legs with the measured one-way numbers; that source and
target sit in the basin as the dataset's source and hydrophones did; no Doppler in the tail.

*Tests* (`tests/python/test_basin.py`): energy, energy shares later than four delays, mean
delay and rms spread of the generated tail against the law (complex baseband and real
records); `J0(k d)` to the first zero and the negative lobe; `exp(-(d / L)^2)` for a sector;
the elevation spread's vertical coherence; `2 E + E^2` with E at the target's bearing (full
array gain) and the rest diffuse; nothing before the onset; ping-to-ping correlation equal to
`repeatable`; `J0` for a moved array; the own-ping energy in a window against the pulse at
1 m and the law; a radiating source's tail; both engines; raw records with board clocks;
scenario without the key bit-identical.

**26.2 A trial in fjord or harbour water against the open-water rehearsal**
(`configs/scenarios/fjord_*_trial_*.yaml`, `tools/fjord_rehearsal.py`,
`docs/figures/fjord_rehearsal.md`; chain as on the branch at commit 9757c94, unchanged).

The three builds trialled first, each in its shipped open-water rehearsal and in the same
geometry in fjord-type water: a sound-speed maximum at 19 m (`basin.stratified_profile`:
five numbers of the shape of the site's casts, not the casts), basins and sills along the
line of sight (`basin.basin_section`: of the kind charted there) through Bellhop, the late
tail with the measured set for the range, and a calm night's heavy-tailed noise. Four pings
each through the C++ chain of the build's deployment file. All of the water is illustrative.

| Build, target | open water: SNR, dB | profile and section | + late tail | fjord as shipped (tail, calm K noise) | + own ping at -43 dB (what-if) |
| --- | --- | --- | --- | --- | --- |
| test AUV, one row; 10 dB at 500 m | 47.5; no other detections; track at ping 3 | 39.4; strongest arrival 19 m late; 2.5 / 1.8 other detections per ping (behind / elsewhere); 2 tracks off the target | 26.3; 3.8 / 20.2; 16 tracks off | 26.5; 3.0 / 46.5; 32 tracks off | not detected; 54 detections per ping, 46 tracks |
| the same at 300 m | 55.8 | 52.8 | 29.9; 5.5 / 31.8; 21 off | | not detected |
| at 1000 m | 32.3 | 31.0; 21 m late | 22.5; 6.0 / 0.2; 5 off | | not detected |
| at 2000 m | 16.3 | 28.6 | 24.4; 0.5 / 0; none off | | 24.2: no effect left |
| static, two rows; 15 dB at 2.6 km, 1 s pulse | 32.3 | 34.9; 41 m late: no direct path (a sill stands in it) | 15.0 | 15.1 | 15.0 |
| static, three rows; 10 dB at 150 m | 68.6 | 64.0 | 24.6 | 24.6 | 14.0 |

What the numbers say:

1. *The late tail caps the SNR the detector reports, whatever the echo's strength.* The cells
   the CFAR trains on behind the echo are filled by the echo's own tail. Per range cell the
   tail is `(2 E + E^2) / (B T)` of the echo at its onset (B the band, T the decay): 25 dB
   down for 2 kHz and the 274 m set, 20 dB for the 1 km set. Measured through the chain: 26,
   30, 22, 24 and 25 dB with the 274 m set (500 m, 300 m, 1 km, 2 km; three rows at 150 m)
   and 15 dB with the 1 km set (two rows, 1 s pulse), where the same water without the tail
   gave 39, 53, 31, 29, 64 and 35. A strong echo loses 5 to 40 dB of reported SNR and no
   detection; one below the cap loses nothing.
2. *The tail is clutter.* It starts at the echo and the CFAR's window ahead of it is quiet:
   20 to 47 detections per ping at other bearings behind a 26 to 30 dB echo, and 16 to 32
   confirmed tracks that are not the target. None is above 15 dB. `min_snr_db: 15` (9 as
   deployed) leaves 0.5 a ping and no track, with the target at its SNR; a short CFAR window
   (guard 30 m, training 100 m) does the same but costs 3 to 6 dB of the target's reported
   SNR. At 2.6 km with the 1 s pulse the target itself is at 15 dB: there `min_snr_db: 15`
   loses it on two pings of four, and the short window (12.4 dB, all four pings, no clutter)
   is the setting to use. Under machinery noise (63 dB re 1 uPa^2/Hz, flat, as by the
   research station) the clutter is hidden and the target keeps 24 dB.
3. *The profile and the seabed move the strongest arrival.* At 500 m and 1 km it is a
   bottom-reflected path 19 to 21 m late, 4 dB above the direct one (a concave basin over a
   reflecting half-space: that is the assumed seabed's doing); at 2.6 km with the array at
   30 m and the target at 60 m there is no direct path at all (the 53 m sill is in the line
   of sight) and the reported range is 28 to 41 m long. Expect the first trial's range to be
   off by tens of metres in such water, and several detections behind the target on its
   bearing (2 to 6 per ping here; the chain's multipath classifier is there for them).
4. *Depth needs the profile.* Three rows at 150 m: the echo arrives 1.5 degrees steeper than
   the straight line (-4.5 against -3.0). With the deployment file's sound-speed assumption
   the depth is 21.3 to 21.8 m for a target at 18.0 m, stated +-2.6 m: 1.3 to 1.5 sigma off,
   every ping the same way. With the profile given to the chain (`chain.elevation.ssp`):
   18.0 to 18.6 m. Two rows at 2.6 km give no depth in either water (one sigma 120 m, and in
   the fjord the arrival is a bounce, +0.9 to +2.4 degrees against -0.7).
5. *The own-ping what-if decides short ranges, if it is anything like that.* With the late
   field at the level it had 274 m from a source, a 10 dB target is not detected out to
   1 km with one row (whatever the settings), is 14 dB instead of 25 dB at 150 m with three
   rows, and is untouched at 2 km and beyond: that reverberation falls 27 to 30 dB a second.
   Nothing measured it at a source; the first ping of a trial will (listen with the
   projector on and no target: the level against time after the pulse is this number).

*Own depth against the maximum* (`tools/fjord_depth_plan.py`, `docs/figures/fjord_depth_plan.md`:
the planner of Sec. 24 with the illustrative profile over a FLAT 70 m seabed, a target of the
trial's strength anywhere between 5 and 40 m; Bellhop). Two-way factor re free field, worst
over the target's depths: one row at 500 m, +2.7 to +5.1 dB at every own depth from 5 to 59 m
(the same water at one sound speed: +3.2 to +5.0); three rows at 150 m, +2.3 to +5.1 (-1.5 to
+0.1 at one sound speed); two rows at 2.6 km, +7.3 to +9.6 from 5 to 29 m (best at 20 m, on
the maximum) and +5.8 to +7.7 below 30 m (one sound speed: +6.7 to +8.5 everywhere). At these
ranges over a reflecting bottom the depth relative to the maximum is worth 3 to 4 dB at
most, against margins of 30 to 75 dB: it is not what decides a trial. What does is the
seabed's shape, which the planner does not have: in the rehearsal the array hung at 30 m
loses the direct path to a target at 60 m behind a 53 m sill. Hang the array above the
shallowest ground between it and the target, and on or above the maximum rather than far
below it.

*What to expect in such water, and how to configure for it.*

- The reported range of a target is that of its strongest arrival, which can be a bounce 20
  to 40 m behind it; several detections follow it on its bearing. Judge range against a
  transponder or a surveyed target, not against the first ping.
- A strong echo reads 22 to 30 dB of SNR, not 40 to 70: its own reverberation fills the
  CFAR's window. That is not a fault of the array.
- Clutter at other bearings for half a second behind every strong echo, up to 15 dB:
  `chain.min_snr_db: 15` for short ranges with the 0.1 s pulse; for long pulses and weak
  targets `chain.cfar: {guard_m: 30, train_m: 100}` instead.
- The ping's own reverberation is not known. Measure it first: ping with no target and plot
  the level against time; it should fall 27 to 30 dB a second if the water is like the
  measured fjord. Until it has fallen below the expected echo, nothing is detectable:
  `chain.blanking` to that time, and plan the first targets beyond it (in the what-if, beyond
  1 km for a 10 dB target and one row).
- Depth from stacked rows needs the sound-speed profile: cast one and give it as
  `chain.elevation.ssp`. Without it expect 3 to 4 m of bias at 150 m (1.5 times the stated
  sigma). With two rows at kilometres, no depth.
- Noise near a quay or a vessel can be 20 dB above the open water's (63 against 44 dB re
  1 uPa^2/Hz measured at the two hydrophones): record a minute of it and fit it
  (`tools/fit_noise.py`, `receiver.ambient_noise: {model: fitted}`) rather than use the wind
  curve. Its clicks are heavy-tailed (K, shape 3.5): they did not raise false alarms here.
- Rehearse with `configs/scenarios/fjord_*_trial_*.yaml`, replacing the profile, the section
  and the tail's three numbers by the site's as soon as a cast, a chart and one sounding of
  a pinger exist (`tools/basin_reverberation_fit.py` shows the fit).

*What to expect and how to configure* is in the report of this package and belongs in
docs/DEPLOYMENT.md when the coordinator merges it.

**26.3 How far the taps of a bounce's tail reach** (`time_spread.tail_quantile`,
`sim/timespread.py` item 7; `tools/channel_smartocean.py tail`,
`docs/figures/facet_tail_smartocean.md`).

The facet shape `exp(-tau (a + b) / 4ab) I0(tau (a - b) / 4ab)` falls as
`exp(-tau / 2a) / sqrt(tau)`: at low grazing angles (b << a) it is a chi-square variate of one
degree of freedom scaled by a, with 8.3 % of its energy beyond three means (an exponential:
5.0 %). The taps spanned three means whatever the shape. With `tail_quantile: q` they span
the q-quantile of the gamma distribution with the tail's mean and variance (`a + b` and
`2 (a^2 + b^2)` for one facet bounce: exact for b -> 0 and for a = b; in between the share
actually covered is within 0.006 of q). For one rough bounce each tap is then one interval
of delay: its weight the shape integrated over the interval (Gauss-Legendre in `sqrt(tau)`,
which removes the singularity at the origin), its delay the interval's own mean, the last
interval taking everything later. Energy and mean excess delay are the shape's own to 1e-9
with no rescaling. Several bounces keep the earlier grid rule on the longer span. Cost: the
reach grows from 3 mean delays to 6.3-6.6 (2.1 to 2.2 times; 1.54 times for an exponential), so
the same tap spacing needs that many more taps (13 for today's 6), and the ray pairs of a
two-way echo between two bounce rays grow as (1 + taps)^2: 196 against 49. With `taps`
unchanged the cost is nil and each tap stands for 2.2 times the delay.

*Against the measured tail of R1's surface reflection* (4-8 kHz; the model sampled like the
soundings and passed through the same fits; two seeds; T in ms):

| | exponential fit, first 0.9 ms | facet-shape fit, 0.9 ms | exponential fit, 3 ms |
| --- | --- | --- | --- |
| measured | 0.50 | 1.08 | 0.96 |
| facet, three means (as shipped), 24 taps | 0.67 / 0.63 | 2.21 / 1.96 | 0.44 / 0.44 |
| facet, `tail_quantile: 0.9`, 24 taps | 0.39 / 0.39 | 0.53 / 0.50 | 0.29 / 0.27 |
| facet, `tail_quantile: 0.99`, 24 taps | 0.37 / 0.37 | 0.56 / 0.53 | 0.56 / 0.60 |
| facet, 0.99, 48 taps | 0.39 / 0.37 | 0.53 / 0.47 | 0.56 / 0.60 |
| facet, 0.999, 48 taps | 0.39 / 0.37 | 0.53 / 0.50 | 0.60 / 0.63 |
| rule of thumb, three means | above 4 | above 4 | 0.96 / 1.02 |
| rule of thumb, 0.99 | 1.54 / 1.45 | above 4 | 0.96 / 0.96 |

Both windows are not matched: the long window moves from 0.44 to 0.56-0.63 against 0.96, the
short one from 0.67 to 0.37-0.39 against 0.50. What changes is that the model is now wrong
the same way everywhere: model over measured was 1.34, 2.05 and 0.46 in the three fits (too
long early, too short late: a shape error), and is 0.74, 0.52 and 0.60 with the taps to
99 % (a scale error). One factor then brings all three within 20 %: a mean-square slope 1.4
to 1.9 times the Cox-Munk value assumed for a wind nobody measured (0.0105; the 1.5 m/s is at
the bottom of that law's range). The decay time put in (0.45 ms) was never fitted. The 0.9
point is worse than three means in the long window; 0.999 adds little to 0.99.

*Against the 12.5 kHz site* (Purple, first recording, the 60 m and 200 m files; 8 surface
arrivals other than the fitted one; two seeds; model A of Sec. 21.3; in / out and median
model over measured): tail decay time 3 / 5 and 1.06 as shipped, 3 / 5 and 1.14 with the
taps to 99 %, 4 / 4 and 1.06 with 48 taps; mean excess delay 5 / 3 and 1.13, 6 / 2 and 1.03,
7 / 1 and 1.04. With the rule of thumb (model C): decay 4 / 3 and 2.30, then 3 / 5 and 1.92;
mean excess 2 / 6 and 1.45, then 4 / 4 and 1.32. A small gain where the tail was already
right on average; no harm.

*Proposed default (not applied):* `tail_quantile: 0.99` with `taps: 12`. Before / after: the
three Smart Ocean fits 1.34 / 2.05 / 0.46 of measured, then 0.74 / 0.52 / 0.60; Purple's
mean excess delay inside the tolerance for 5, then 7, of 8 arrivals. Cost: four times the
ray pairs between two bounce rays. For the long-range scenarios Sec. 21.6 found the decay
rule worth a few tenths of a dB; the reach will be worth less. It matters where a tail is
looked at: channel studies, communications, anything that resolves a millisecond.

**26.4 Slow wander of the coherent surface arrival** (`time_spread.coherent_phase`,
`sim/timespread.py` item 8, class `CoherentPhase`; `tools/coherent_phase_study.py`,
`docs/figures/coherent_phase_study.md`).

*The physics.* The coherent part of a surface bounce is the mean field, `exp(-Gamma^2 / 2)`,
and was perfectly steady. Split the surface's displacement into long waves and the rest. The
long waves move the reflecting patch bodily: the path changes by `-2 zeta sin g`, `zeta`
their displacement at the specular point (towards the water), a phase `2 k zeta sin g`
proportional to frequency. Averaged over the rest only, the reflection is
`exp(-Gamma_S^2 / 2) exp(2 i k zeta_L sin g)`, `Gamma_S` from the rest's height
`sqrt(h^2 - h_L^2)`; its long-time mean is the old coherent factor, and the energy of the
arrival with its tail is unchanged. Whether a wave of wavenumber K moves the patch "bodily"
is a matter of the Fresnel zone. First-order reflection from a sinusoidal mirror (the
stationary-phase integral over the delay ellipses of Sec. 16's geometry) gives the factor
`1 + i z cos(psi) exp(i Theta)`, `z = 2 k A sin g`,
`Theta = rho K^2 (cos^2 a / sin^2 g + sin^2 a) / (2 k)`, `rho = r1 r2 / (r1 + r2)`, a the angle
between the wave and the path. `Theta` is the phase by which the wave's first diffraction
orders lag the specular reflection. For small `Theta` the wave is a change of path length
(`z cos Theta`) with a little change of amplitude in step with it (`z sin Theta`: focusing
by the wave's curvature); for large `Theta` the orders are separate later arrivals, which is
the tail. The option applies the path-length part as a change of the ray's delay with its
rate (so the phase is proportional to frequency, continuous through a ping and from ping to
ping), the amplitude part at the centre frequency with the mean energy kept, and leaves waves
with `Theta` above `fresnel_limit` (1 rad: ours) to the scattering part. The tail keeps
`rms_vertical_speed` as its own rate; the peak has the waves' period.

*Against the measurement.* With the measured unspread height (0.8 cm) and a line at 0.2 Hz:
phase variance 0.010 rad^2 (measured 0.0084; the height was read from the same arrival's
energy, so this is consistency, not a test). The half-band estimator of Sec. 21.6 reads
1.42 on the model as it does for any pure change of path length (measured 1.57 +- 0.07).
Not fitted: for a 0.2 Hz swell running along the path `Theta` is 0.63 rad at R1, an
amplitude variance `tan^2 Theta` = 0.52 of the phase variance; measured 0.0037 / 0.0084 =
0.44. For crests along the path it would be 0.001. So the measured mix of phase and
amplitude is what a swell along that path gives; a source heaving on its platform gives phase
only. The two still cannot be told apart from one hydrophone, but the amplitude share is
now a prediction that distinguishes them, and it sides with the surface.

*Tests* (`tests/python/test_coherent_phase.py`): phase variance `(2 k h sin g)^2`; the line's
frequency and width, and a two-band table spectrum (3 : 1) recovered from the phase; the
Fresnel split (`cos^2`, `sin^2`, in step, waves beyond the limit absent); the coherent ray's
energy `exp(-Gamma_S^2)` and the total unchanged to 1e-9; the tail's Doppler width from the
rest's height; the half-band ratio 1.42 through the dataset's own estimator; a 12 km path
unchanged bit for bit; and through both engines: a 1 s tone by way of the surface both ways
against a 5 s swell of 5 cm, received phase equal to twice `2 k zeta sin g` at the time the
sound was at the target, within the pulse to the curvature the linear law leaves (at most
0.3 rad of a swing of +-1.3 rad) and from ping to ping to 8 % of the swing.

*What it does to the long-range chain* (5 kHz; the echo out and back by the surface, twice the
one-way phase; `docs/figures/coherent_phase_study.md`; computed from the phase law over an
hour of surface, not through the kernel):

| Path | sea | rms phase, rad | 1 s pulse: loss with no Doppler in the replica / after the best shift, dB | 0.1 s pulse, dB | four pings 5 s apart added coherently: loss, dB |
| --- | --- | --- | --- | --- | --- |
| 12 km, 10 m to 4 m, grazing 0.1 degrees | any of those tried, to sea state 4 | 0.00 to 0.02 | 0.00 / 0.00 | 0.00 | 0.00 |
| 2.6 km, 30 m to 60 m, 2.0 degrees | swell 5 cm, 8 s, crests along the path | 0.14 | 0.00 / 0.00 | 0.00 | 0.08 |
| | swell 25 cm, 10 s, crests along | 0.71 | 0.07 / 0.00 | 0.00 | 1.9 |
| | sea state 4, all 51 cm taken as large-scale, crests along | 1.39 | 0.88 / 0.07 | 0.01 | 2.1 |
| 500 m, 10 m to 15 m, 2.9 degrees | swell 5 cm, crests along | 0.21 | 0.01 / 0.00 | 0.00 | 0.18 |
| | swell 25 cm, crests along | 1.03 | 0.15 / 0.00 | 0.00 | 3.0 |
| | sea state 4, crests along | 2.14 | 1.75 / 0.07 | 0.03 | 3.8 |
| 274 m, 20 m to 43 m, 12.9 degrees | fjord, calm night (0.8 cm, 5 s) | 0.10 to 0.15 | 0.01 / 0.00 | 0.00 | 0.01 to 0.03 |
| | swell 25 cm | 4.6 | 2.0 / 0.02 | 0.03 | 5.7 (incoherent: 6.0) |
| | sea state 4 | 7.1 to 9.6 | 5.7 to 7.2 / 1.1 to 1.6 | 0.25 to 0.47 | 5.9 to 6.4 |
| 500 m and 2.6 km | any sea, waves running ALONG the path | 0 (0.18 for the 10 s swell at 500 m, 6 % of which takes part) | 0.00 / 0.00 | 0.00 | 0.00 (0.17) (Fresnel angle 1.9 to 7000 rad: they scatter) |

So: (1) at 12 km the surface path's coherent arrival does not wander in any sea tried. Its
Fresnel zone is kilometres long; only a swell with its crests along the path and longer
than about 8 s moves it as one, and then by at most 0.02 rad because the grazing angle is
0.1 degrees. A 1 s pulse integrates fully, and ping-to-ping coherence over the surface path is
not limited by the surface's heave. (2) At trial ranges with grazing angles of 2 to 3
degrees a 1 s chirp loses under 0.1 dB (the wander within a second is a Doppler shift of
0.02 to 0.4 Hz rms, which a chirp turns into a range offset); a 1 s tone against a replica
with no Doppler loses up to 1.8 dB in sea state 4. (3) Coherent addition of pings 5 s apart
loses 2 to 4 dB at 500 m to 2.6 km in a 25 cm swell or sea state 4, and everything at steep
angles: do not plan on multi-ping coherent gain over surface paths at short range. (4) The
wind-sea rows take all of the wind law's height as large-scale: an upper bound. (5) The
simulator carries the delay and its rate at mid-pulse: the "best shift" column is what its
samples leave out, at most 0.1 dB except on the steep path in a wind sea (0.7 to 1.6 dB).

*Limits.* First order in the amplitude part. Deep-water dispersion. One time per ping for
both legs (the surface is met within the travel time to the target of that instant, which
is taken as small against the wave period: at 12 km it is not, and there the option does
nothing anyway). Linear phase within a ping. The source's own heave is not this option.

## 27. Sound speed that changes with range [OURS]

The eigenray tier had one sound-speed profile for the whole section. A live chain has one too: the
cast taken at the vehicle. To test that chain against water it has not measured, the simulated
water can now change along the path (`environment.profiles_by_range`, docs/CONFIGURATION.md
"Water that changes with range"; `sim/bellhop.py`).

### 27.1 What is modelled

Profiles c_j(z) on one depth grid at ranges r_0 = 0 < r_1 < ... The field is Bellhop's own
2-D option (SSP type `Q`): on each quadrilateral of the range-depth grid the speed is linear in
depth along each of the two profiles and linear in range between them,

    c(r, z) = (1 - s) c_j(z) + s c_j+1(z),     s = (r - r_j) / (r_j+1 - r_j),

and Bellhop traces its rays through that with the range derivative in the ray equations. Nothing
is approximated on our side: the provider writes the `.ssp` file (the number of profiles, their
ranges in km, one row of speeds per depth of the `.env` profile; Acoustics Toolbox
`doc/RangeDepSSPFile.htm`, reader `Bellhop/sspMod.f90` subroutine `Quad`) and reads arrivals as
before. Bellhop stops where a ray leaves the ranges given and traces to its box on both sides of
the source, so the first profile is repeated before the source and the last one beyond the box:
the end profiles hold outside what was given. With one profile the `.env` is written exactly as
before and no `.ssp` exists (the files and the first-ping records of four shipped Bellhop
scenarios were compared before and after: identical).

*What range is.* The provider reduces geometry to (horizontal range from the source of the call,
depth) and uses one section on every bearing: that is how a bathymetry was already defined, and
the water follows it. So `range_m` is horizontal distance from the sonar; the water is rings
about the sonar. For one target on one bearing this is the vertical section through sonar and
target, which is the honest 2-D statement. It is not a front lying across a map: two targets on
different bearings see the same water at the same range, and the water moves with a moving
vehicle (9 m over the four pings of the test-AUV scenario, against a front 100 m wide). The
return leg is traced from the array's reference point and travelled backwards; rays in still
water are reversible, so this stays exact, with the section centred on the array instead of the
projector (about 1 m apart in the static builds).

*The local profile* is the first one, at range 0. The record carries one sound speed, as it
always has (no schema change): the local profile at the sonar's depth, which is what the vehicle
would measure. Everything in the simulator that needs "the" sound speed without a path uses the
local profile (the table in docs/CONFIGURATION.md lists each user): the conversion of an
eigenray's delay to an apparent position, the boundary speeds of time spreading, the
reverberation strength laws, noise coherence. Two of these are approximations worth knowing.
Absorption is one water (temperature, salinity, pH) over a path length of delay times the local
speed: the profiles carry speeds, not temperatures, and a speed 1.5 % off along half the path
changes 1.7 dB of two-way absorption (2.6 km, 5 kHz) by 0.01 dB. The provider's rough-surface
loss finds the surface grazing angle by Snell's law from the launch angle through the local
profile, which does not hold where the speed changes along the ray; at grazing angles of a few
degrees a 1 % change in speed is several degrees. The shipped scenarios therefore reflect the
eigenrays from a flat surface. Tiers without a profile (image source, free field) use the one
local speed everywhere and say, in a warning, that the change with range is not simulated.

### 27.2 Checks against closed forms

`tests/python/test_ssp_range.py`, with Bellhop as a separate program.

*The same water given twice.* A thermocline given as one profile, and as two identical profiles
1.5 km apart: the six strongest arrivals at nine receivers (20 to 90 m, 0.3 to 2.6 km) have the
same reflections, delays within 0.6 microseconds and amplitudes within 0.3 %.

*A constant gradient in range.* Two isovelocity profiles, 1480 m/s at the source and 1520 m/s at
2 km: c = c_0 + g r with g = 0.02 /s, the same at every depth. In a medium with a constant
gradient every ray is an arc of a circle whose centre lies where the speed would be zero (here
the vertical line r = -c_0 / g), and the travel time between two points a distance d apart, with
speeds c_a and c_b, is

    t = acosh(1 + g^2 d^2 / (2 c_a c_b)) / g          (along the gradient: t = ln(c_b / c_a) / g).

Bellhop's direct arrival agrees to 0.05 to 0.23 microseconds along the gradient and to 2 to 10
microseconds off it (receivers 150 to 200 m above and below the source, 0.4 to 1.9 km), and its
launch angle is that of the circle through the two points to 0.05 degrees. The formula was not
taken on trust: the project's own layered ray tracer (`raytrace.py`, Sec. 25), given the same
problem turned by 90 degrees (the gradient in depth, the two points one above the other and
offset sideways), returns the same times to 0.1 microsecond. A straight line at the local speed,
which is all a processor without this knowledge has, is 0.7 ms (0.4 km) to 16 ms (1.9 km) late.

*A front.* 1500 m/s to 900 m, 1470 m/s from 1100 m, linear between; source and receiver at one
depth, so the ray meets the front at right angles and does not bend:
t = 900 / c_1 + 200 ln(c_1 / c_2) / (c_1 - c_2) + (r - 1100) / c_2. Bellhop agrees within 2
microseconds at 0.6, 1.0 (inside the front), 2 and 3 km; the local speed alone would be 27 ms
(41 m) early at 3 km. The provider's own correction from a grid node to a field point uses the
speed at the point's range (1470 m/s there, not the local 1500).

*A limit of Bellhop found on the way.* Bellhop interpolates the delay linearly between ray steps
(a tenth of the water depth unless set). Where the speed changes along the ray the true delay is
curved in range and linear interpolation is out by up to h^2 |dc/dr| / (8 c^2): with 60 m steps
in the front above (0.15 /s) that is 30 microseconds, and 27.6 were seen (which is why the step
is taken to be the cause; Bellhop's interpolation code was not read for this); with the 10 m steps of 100 m water
and the shipped front (0.11 /s) it is 0.6 microseconds. Deep water with a sharp front would need
the step set.

### 27.3 A chain that knows only the local profile

`tools/ssp_range_study.py`, `docs/figures/ssp_range_study.md` (commit 1b313d0). Three
ILLUSTRATIVE scenarios (`configs/scenarios/ssp_*`), each simulated with its water as written and
again with its local profile at every range (same seed, target, noise), four pings each, through
the C++ chain of the build's deployment file as shipped and again with the local profile given
to the elevation stage and multipath depth switched on. Four pings and one seed: these are
observations, not rates.

| Scenario | Quantity | water changes with range | local profile everywhere |
| --- | --- | --- | --- |
| Two-row static, front 1.2 to 1.4 km out (22 m/s slower at the surface, 6.4 m/s below 35 m), target 2.6 km, 60 m | detected; SNR | 4/4; 45.7 dB | 4/4; 45.5 dB |
| | range of the first arrival, minus the straight-line distance | +21.5 m | +10.2 m |
| | bearing error; track confirmed | -0.07 degrees; ping 3 | -0.08 degrees; ping 3 |
| | elevation; depth as deployed; depth with the local profile (true 60 m; stated sigma 124 to 125 m) | -4.2 degrees; 12.8 m; 83.1 m | +3.7 degrees; 75.1 m; 80.4 m |
| Three-row static, mixed layer 15 m at the array, 45 m at 3 km, target 2.6 km, 60 m | detected; SNR | 4/4; 42.6 dB | 4/4; 43.7 dB |
| | range of the first arrival | +14.2 m | +10.2 m |
| | bearing error; track on the target | +1.02 degrees on 3 pings of 4; none in 4 pings (a track 360 m short instead) | -0.06 degrees; ping 3 |
| | elevation; depth as deployed; with the local profile (true 60 m; sigma 122 to 124 m) | -31.1 degrees; 19.3 m; 19.0 m | -5.4 degrees; 67.7 m; 56.9 m |
| Test AUV, one row, front 200 to 300 m out, target 500 m, 15 m, water 30 m | detected; SNR | 4/4; 57.1 dB | 4/4; 51.5 dB |
| | range of the first arrival; bearing error; track | +7.0 m; -0.18 degrees; ping 3 | +7.8 m; -0.32 degrees; ping 3 |
| | depth from multipath timing (true 15 m) | 30.3 m on all 4 pings, sigma 3.5 m, note `bottom_unmodelled` | none (`single_arrival`) |

What can be said from this:

1. *Detection, and bearing where no elevation correction was applied, did not care.* Every ping
   detected in both waters; SNR within 1.1 dB at 2.6 km (5.6 dB higher behind the front at 500 m,
   where the arrivals that interfere are different ones); bearing changed by 0.01 degrees (two
   rows, 2.6 km) and 0.14 degrees (one row, 500 m).
2. *Range moved by what the sound did.* The first arrival came 11.3 m later behind the front and
   4.0 m later under the deepening layer (0.43 % and 0.15 % of 2.6 km). Bellhop's own arrivals,
   turned into range at the local speed, say +21.6 to +22.1 m against +10.8 m and +14.7 against
   +10.7 m: the chain reports the delay it is given. Even in the local water the first arrival is
   10 m long, because in this water (the array inside a downward-refracting thermocline) no ray
   reaches the target without the bottom: the earliest paths have one bottom reflection. Part of
   the front's 11 m is slower water and part is a different path (one surface and one bottom
   reflection in place of one bottom reflection); the two were not separated.
3. *Depth from stacked rows was already governed by which arrivals reach the array, and the change
   of water reshuffled them.* With a correct local profile the two-row depth was 21 m out in the
   local water and 23 m out behind the front; without it, 15 m and 47 m. All inside the stated one
   sigma of 122 to 125 m, which is the gradient prior at this range and says the chain does not
   claim to know. The strongest arrivals come in at 1.4 to 4.2 degrees above and below horizontal
   in near-equal pairs, and their mix differs between the two waters.
4. *The three-row chain took an elevation of -31 degrees under the deepening layer*, on all four
   pings (one flagged ambiguous with an alternative at +2.0 degrees). The simulated sound has no
   arrival steeper than 20.5 degrees (the twelve kept). The horizontal-bearing correction then moved the
   bearing by +1.1 degrees on the three pings not flagged (the cone bearing itself was 0.08 degrees
   out) and the track was placed at 2239 m, labelled multipath, so no track on the target was confirmed. In the local water the
   same chain gave -5.4 degrees and a track at ping 3. Why -31 was preferred (a second lobe of
   three rows is the obvious candidate) was NOT investigated here: the depth estimators are being
   changed elsewhere, and this is one seed.
5. *Multipath depth gave nothing at 2.6 km* in either water (`single_arrival`: with no direct
   path the pattern it looks for is not there), and on the test AUV gave 30.3 m, the water depth,
   for a target at 15 m, with a sigma of 3.5 m and its own note that a bottom path is not in its
   model. The front changed whether it answered, not whether it was right: in this water it has
   no direct arrival to stand on.

*Limits.* Illustrative profiles; flat seabed; flat surface for the eigenrays; twelve arrivals
kept per point, the weakest of them only 6 to 11 dB below the strongest, so later arrivals are
left out in both waters; one target, one seed, four pings. The 2-D section is the same on every bearing
and moves with the vehicle. No horizontal refraction (a ray crossing a front obliquely on a map
bends sideways: bearing errors from that are not in an N x 2-D model at all). The water does not
change in time. Absorption, the boundary models and the rough-surface loss use the local water.

## 28. One ray calculation for both depths, the coverage picture and the ensemble [OURS]

Continues Sec. 25 (depth from multipath timing; rays in a layered profile).

**The fan.** The chain's ray code (`libs/live` `raytrace.hpp`, the C++ counterpart of Sec. 25.5's reference, equal to it
to rounding) shoots one fan of rays from the sonar's depth and reads it at the ranges wanted. At a fixed range the rays
with one reflection history end on one sheet of the wavefront, on which the travel time's gradient is the slowness
vector:

    dt/dz = s / c        (s: sine of the ray's angle at its end, down positive)
    dt/dr = p            (p = cos(theta) / c, the ray's Snell constant)

So an arrival at any depth between two neighbouring rays follows from a cubic Hermite polynomial in z through the two
rays' times with these slopes, and an arrival at a range between two readings of the fan from the same in r. In
isovelocity water the times are the image solution's to nanoseconds and the amplitudes 1/R to 0.2% (test); in the
study's refracting waters they are the bisected eigenrays' to 0.1 microsecond. Where neighbours differ in history the
launch angle between them is halved until each part has one history, so a sheet reaches the boundary it ends on (a
shallow target far away sits between the last direct ray and the first reflected one). Amplitude is the ray tube's,
I = cos(theta_0) / (r |dz/dtheta_0| cos(theta_r)), clipped at a caustic.

**The multipath pattern through rays.** For a candidate depth z and the detection's two-way time, the horizontal range
is the one at which the direct path's two-way time is the detection's (Newton, dt/dr = p_tx + p_rx); the legs' arrivals
there give the pattern: delay (t_tx,j - t_tx,0) + (t_rx,k - t_rx,0), amplitude a_tx,j a_rx,k / (a_tx,0 a_rx,0), with
the surface's coefficient, roughness and bubble loss at each ray's own grazing angle at the surface (Snell:
cos(g) = p c(0)) and the bottom's Rayleigh coefficient at its angle there (elastic for rock, Sec. 6.5). A change of the two-way time within the
search moves each delay by (p_j - p_0) dr, exactly to first order. A depth with no direct or no once-surface-reflected
path on either leg has no pattern and is not searched.

**What the profile does not know.** The rung's claim is one tilt about the vehicle (Sec. 22, environment.hpp):
c(z) +- min(sigma(z), sigma_g |z - z_own|). The depth sigma is the sensitivity to it: the depth at which the tilted
profiles give the same both-ways surface delay, a twentieth of the tilt each way, scaled back. With nothing known this
reproduces the first-order rule of Sec. 25.4, z r^2 sigma_g / (2 c (z_own + z)), within 12% from 3 km (test).

**The ensemble.** A single tilt cannot stand for a thermocline the vehicle has not seen. The ensemble continues the
unsampled water with each configured gradient over each configured extent, every pairing above and below, and reports
the span of the answers. It is a set of hypotheses, not a distribution: the span has no probability attached and covers
the truth only as far as the hypotheses do.

**The coverage statistic.** At a target position the two-way arrivals (all pairs of the legs' arrivals) go through the
compressed pulse, a sinc of the band B:

    P(t) = | sum_pairs' a_j a_k exp(-i 2 pi fc tau_jk) sinc(B (t - tau_jk)) |^2  +  sum_rest |a_j a_k|^2 sinc^2(B (t - tau_jk))

The first sum is over pairs whose two legs are each the direct or the once-surface-reflected path: their interference
is the Lloyd mirror and is deterministic. Everything that touched the bottom, or the surface twice, and the part of a
surface reflection that roughness removes from the coherent path (1 - exp(-Gamma^2)), has no phase one could predict
at a wavelength of 0.3 m and adds as power. The factor on the free-field echo is max_t P(t) (R_tx R_rx)^2. In isovelocity
water with a flat surface this is `lloyd.py`'s `peak_db` (within 0.13 dB over 4 to 300 m targets and 1 to 13 km; test);
with a rough surface it lies between `peak_db`, which leaves the scattered energy out, and `energy_db`, which counts all
of it whenever it arrives. In a duct it is far below `energy_db` (the many bottom paths are resolved from one another
by the pulse and a peak detector sees the strongest group, not their sum). SNR = SL - 2 TL + TS - (N0 + 10 log B)
+ 10 log(B T) + AG + factor with spherical TL and absorption on the straight path, and the detection probability is the
chain's own (`live.detection_probability`) at that SNR.

Not in it: range dependence of the water or the bottom, a rough bottom, the caustic phase, leakage into shadows
(diffraction), reverberation as a limit on detection (the table is for noise), the target's aspect.

## 29. Echoes that share a range cell, false alarms counted against rows, and other repairs [OURS]

### 29.1 What stacked rows read when boundary echoes share the range cell

**The observation.** The two-row face (rows 1.5 m apart, 4 to 6 kHz, range resolution c / 2B = 0.375 m) 30 m deep in
100 m of water, a target at 3 km. For the target at 60 m the reported depth was 98, 97 and 11 m on three pings with a
stated sigma of 11 to 15 m. Moving the target through the column (`flank_face_2x32` rehearsal scenario, three pings
each, C++ chain) shows what the rows read:

| target depth, m | elevation read, degrees | depth reported, m |
| --- | --- | --- |
| 10 | +0.49 to +0.57 | 0 to 4 |
| 25 | +0.36 to +0.42 | 8 to 11 |
| 45 | +0.37 to +0.53 | 2 to 11 |
| 60 | -1.43 to -1.38 | 95 to 98 |
| 80 | -1.33 to -1.21 | 93 to 100 |
| 95 | -1.49 to -1.41 | 92 to 96 |

The reading is the sea surface (atan(30 / 3000) = +0.57 degrees) or the sea bed (-atan(70 / 3000) = -1.34 degrees),
and says only in which part of the column the target is.

**Why.** The echo returns by every pair of one-way paths: out by path i, back by path k. With a direct path D, a
surface path S and a bottom path B there are nine. Echo (i, k) and its mirror (k, i) have the same length exactly and
the same reflection coefficients, so they add as pressures whatever the wavelength: twice the pressure of either. One
of the two arrives at the array from path i's elevation and the other from path k's; at height h on the array their
sum is

    exp(i k h sin(e_i)) + exp(i k h sin(e_k)) = 2 cos(k h (sin(e_i) - sin(e_k)) / 2) exp(i k h (sin(e_i) + sin(e_k)) / 2)

so rows whose aperture cannot separate the two read the MEAN of the two elevations. For D with S that mean is
((z_own - z) + (z_own + z)) / 2r = z_own / r, the elevation of the sea surface above the target: it does not
contain the target's depth z at all. For D with B it is -(H - z_own) / r, the sea bed. These two
pairs are 6 dB above the direct echo each, and where they fall in one resolution cell with each other (their ranges
after the direct echo are z_own z / r and (H - z_own)(H - z) / r) their clump is up to 12 dB above it, so the stage's
rule "the earliest arrival within 8 dB of the strongest" passes the direct echo by and lands on a boundary.

**What the chain now says** (`elevation.multipath_sigma`, `libs/live` `multipath_depth_limit`). For every target depth
z the water allows, the chain's ray fan (Sec. 28) through the profile it holds gives the one-way paths and from them
the echoes: range, pressure (2 a_i a_k for a pair, a_i^2 for i = k), elevation (the mean). Echoes closer than c / 2B
are one clump; the clump read is the earliest whose expected power is within `first_arrival_db` of the strongest's.
At an echo g of that clump the rows read g's elevation pulled by every other echo h:

    s_g^2 = sum_h (a_h / a_g)^2  E2(x_gh)  d_gh^2 / 2

E2(x) = min(1, 1 / (2 pi^2 x^2)) is the compressed pulse's power x cells away (a flat band's sinc^2, its lobes
averaged); d is the difference of the elevations, at most lambda / (2 pi D), which is the most a second wave can turn
the phase across a height D; the half is the mean over the relative phase. How well depth z can give the reading e is

    W(z) = max over the clump's echoes g of exp(-(e - e_g)^2 / 2 (sigma_e^2 + s_g^2))

Every echo of the clump counts fully (which one wins turns on phases nobody knows) and every depth counts by W alone
(nothing is known of the target). The depth's variance is the W-weighted mean of (z - z_reported)^2; the same mean
with the first path alone and resolved is what the angle's sigma already holds, and the difference is the new term,
`depth_unresolved_sigma_m`. Limits: one resolved echo gives W a Gaussian of the angle's own width and the term is
range x s_g, the pull of the far echoes (checked against the closed form to 5 %: 0.7 m at 3 km for a target 60 m below
a sonar at 200 m, the surface pair 46 cells away); a reading at a boundary gives W = 1 over every depth whose clump
holds that pair and the term is the spread of that part of the column. `depth_multipath_limited` is true where the
term is the larger part of the sigma. No depth with W above exp(-9 / 2): the reading is not an echo of this picture
(a far lobe, a path of more bounces) and nothing is claimed.

**How honest it is.** Over the 18 pings of the table, sigma with the term is 19 to 48 m and the largest error is
1.53 sigma (before, on the rehearsal's three pings: 2.5 to 4.5 sigma). At 1 km with two rows (targets at 10, 30, 60, 90 m, 12 pings) the errors are
0.4 to 6.3 m against sigmas of 3.9 to 38 m, at most 0.59 sigma: the term is too wide there by a factor of three to
five for the targets at 10 and 30 m, because depths whose clump holds a mixed surface-and-bottom pair can also give
those readings in the picture. With three rows at 1 km and the target at 60 m the term is 1.8 m and the depth sigma
3.9 m (error 1.1 to 1.6 m). The term is in a track's sigma as well and is not given to the track's filter: the
boundary read is the same one ping after ping.

**Not in it.** Boundary losses (both are perfect mirrors: a soft bottom or a rough surface weakens the pairs and the
term is then too wide); the projector's offset from the array; echoes of more than `bounces` reflections a leg; any
correction of the depth itself (a reading at a boundary carries no depth to correct). Without a water depth there is
no bottom in the picture and the report says so (`depth_unresolved_assumed`).

**How the integral over depth is taken (sonar-winu, 2026-12-03; ours).** The term is a ratio of two integrals over target
depth, so it is a continuous function of the slant range, the elevation, its sigma and the reported depth, although
W(z) itself jumps where the stage's choice changes with z (the clump read, the paths that reach, a shadow's edge). Until
2026-12-03 the code did not compute it so: on the deployed chain's ship 4 m deep at 1.7 km from 225 m
(`tests/python/test_depth_range_sweep.py` THREE_WATERS[0]) it gave 96.855 m, and 90.103 m with the range 17 mm (1e-5)
shorter; in a fine scan of the range it jumped by up to 8.8 % in a 1e-5 step, of the sigma 3.7 %, and the CUDA build's
single-precision maps landed on the other side (depth sigma 103.54 against 109.45 m, D-324). Three causes, each found
by instrumenting the function:
1. The fan's rays were at -max + (i + 1/2) 2 max / n; with n odd the middle one is level to rounding. Launched up by
   less than about 1e-8 rad from a knot of the profile (the anchored climatology has one at the vehicle) where the speed
   falls with depth on both sides, a ray turns on that knot; the stepper then nudged it up again and it turned there
   until its step limit (`ok` false) in both ray codes (`raytrace.cpp`, `raytrace.py`). Its two segments then left the
   fan and were replaced by bisected edges, so the direct path near the vehicle's depth was read through other rays
   (at 229.5 m: launch -0.0022 rad instead of -0.0036 rad, the rays 0.0046 rad apart); whether the level ray was launched
   at +1e-17 or -1e-17 (a change of 1e-15 in the fan's half width) decided whether a lobe of W near 229 m was there. Fixed at the root: a ray that turns exactly on an inner knot goes on in the direction
   of the turn.
2. The counts of rays and of depths were rounded up from the inputs, so every ray and every depth moved when one
   stepped (jumps of up to 2.4 % at a ray count's step and 0.9 % at a depth count's). Now the rays are at
   +-(k + 1/2) d, d following the inputs continuously (the same density as before); a change of the inputs adds or drops
   a ray only at the fan's edge, beyond every path. The sums of two neighbouring depth counts are blended by how far the
   unrounded count is from its rounding, and the widening of the Gaussian to the step uses the unrounded step.
3. The depths were summed as cells of fixed width, so W's jump at z* moved the sum only when z* crossed a depth: a
   jump of W from 0 to 0.31 at 228.6 m, with 2.9 m between depths, on the lobe that makes most of the term. Now the sum is a trapezoid
   rule, and between two neighbouring depths whose discrete choices differ the depth of the change is found by
   bisection (20 halvings) and each side is integrated up to it with its own value there.

After: on the ship's arguments a 1e-5 step of any input moves the term by at most 0.023 %, a 1e-4 change by at most
0.23 %, and over +-1.5 % of the range or the elevation (the term from 62 to 123 m) no 1e-4 step moves it by more than
0.34 %: its own slope, not a jump (`test_multipath_sigma.py::test_the_term_is_continuous_in_its_inputs`,
`Depth.TheMultipathTermIsContinuousInTheSlantRange`). The value moves 96.855 -> 93.940 m. What is integrated is
unchanged. Not changed and still discontinuous: the term's absence where no depth explains the reading (`explained`)
and the switch of the reference to the flat sigma where no depth explains it by the first path alone (`direct`).
**Uncertain:** the fan's density (rays a 64th of the depths apart at the far range) leaves the term uncertain by a few
per cent: on the same arguments 420 to 3392 rays give 94 to 99 m (a prototype of the fix, ours, not in a test).

### 29.2 Depth from multipath timing in water too shallow for it

The surface echo of a target at depth z is tau = 2 z (z_array + z_projector) / (r c) behind its direct echo (both ways,
Sec. 25.1) and the stage searches only depths where tau B is at least `min_delay_bandwidth` (3): from

    z_min = 3 r c / (2 B (z_array + z_projector))

down. The test AUV's trial (`ssp_front_testauv_trial_1row`: array and projector 10 m deep, the detection centred 523 m
away, 2 kHz of band): z_min = 29.3 m, and the sea bed is at 30 m. Through rays the grid of depths is laid in whole
carrier fringes and ran past the sea bed; the last depth has no path, its surface delay is NaN, and that delay sized the
beam window: the stage answered `window` for every detection. With the window sized by the longest finite delay the
stage then fitted the 0.6 m that are left and gave 29.8 m for a target at 15 m (the bottom's echoes fitted as a surface
echo, as the flat pattern's 30.3 m). The depth change that moves the surface echo by one range resolution cell is
1 / (B dtau/dz) = z_min / 3 = 9.8 m: a band thinner
than that cannot tell one depth from another by delay, and the carrier fringes alone repeat every
c r / (2 fc (z_array + z_projector)). So through rays a band thinner than one such cell is answered `unresolvable`, with
`multipath_searched_m` the band clipped to where the paths exist. For this geometry no depth can be measured by timing
whatever the bottom's model: the limit is the range and the two depths, not the estimator.

### 29.3 How many false detections a map of noise gives

**Looks in a cell mean.** White noise through the matched filter has the replica's power spectrum, so the amplitude
correlation between two samples of the compressed noise is the replica's autocorrelation at their two-way time apart.
The plan took sinc(2 B x / c), a flat band; the long-range pulse is a sweep under a 10 % Tukey taper, whose band is
narrower, and the mean of a 2 m cell (8 samples 0.25 m apart) holds 5.48 looks, not 5.80 (5.42 measured on the map).
`sample_correlation` now autocorrelates the replica the chain compresses with. The cell-mean test's threshold rises by
0.12 to 0.17 dB; the training correction uses the same looks.

**Tests on an oversampled map.** A budget of N false detections a ping is met by a threshold x on each test with
P(> x) x tests = its share of N, so the number of independent tests must be known. For a statistic that is the mean of
a = rows x looks unit exponentials, u = a x:

*The single sample* is a field smooth in range and in bearing: X = (1/2) sum of 2a squared unit Gaussian fields g_i with
roughness L (the covariance of their gradients). Near a maximum of height h (in the units of u) the fields are aligned
along one direction e, and the component along e, a Gaussian field with the high value sqrt(2h), falls off as
sqrt(2h) (1 - s'Ls / 2): X(s) = h (1 - s'Ls) to leading order. The region above u about that maximum is the ellipse
s'Ls < (h - u) / h of area pi (h - u) / (u sqrt|L|). The excess h - u of a maximum over a high threshold is exponential
with mean 1 (the tail is e^-u times a power), so a region has mean area pi / (u sqrt|L|), and since the expected area
above u is the map's area times P(> u),

    separate regions = area x P(> u) x u sqrt|L| / pi          tests = regions / P = (area sqrt|L| / pi) u

growing in proportion to u. *A cell's mean* is independent from cell to cell in range (the cells do not overlap) and
smooth along bearing only: its upcrossings of u along bearing are Rice's, f_X(u) E[dX/db > 0 | X = u], and with
dX/db = sum g_i dg_i/db, Gaussian of variance 2 u L_b given X = u, tests = upcrossings / P = sqrt(u L_b / pi) x the
hazard f_X(u) / P(> u) of the statistic.

The areas and roughnesses are not taken from theory: the map is sampled 1.5 times per range resolution, the largest
sample is searched for, a stronger cell's sidelobes are dropped and flagged cells are grouped. One constant per test
and number of rows is measured (`tools/detector_search_factor.py`; 400 noise-only pings for each of one, two and three
rows of 32, 0.8 km window, each test alone at 10, 3, 1, 0.3 and 0.1 false detections a ping, counted on the chain's own
map with the detector's own code):

| | the detector as it was (one factor, 2.5): found / asked at 10, 3, 1, 0.3, 0.1 a ping | constant with the growth law, same budgets | pooled, 3 a ping and fewer |
| --- | --- | --- | --- |
| sample, one row | 0.83, 0.86, 0.85, 0.93, 1.05 | 0.215, 0.197, 0.179, 0.176, 0.184 | 0.191 +- 0.005 |
| sample, two rows | 1.05, 1.14, 1.19, 1.28, 1.38 | 0.215, 0.211, 0.203, 0.201, 0.201 | 0.208 +- 0.005 |
| sample, three rows | 1.08, 1.19, 1.35, 1.43, 1.60 | 0.188, 0.189, 0.198, 0.194, 0.204 | 0.192 +- 0.004 |
| cell mean, one row | 0.63, 0.69, 0.67, 0.64, 0.70 | 0.524, 0.534, 0.488, 0.445, 0.465 | 0.515 +- 0.015 |
| cell mean, two rows | 0.67, 0.73, 0.75, 0.75, 0.82 | 0.528, 0.539, 0.524, 0.499, 0.525 | 0.532 +- 0.015 |
| cell mean, three rows | 0.71, 0.79, 0.92, 1.08, 1.18 | 0.550, 0.571, 0.627, 0.704, 0.730 | 0.598 +- 0.016 |

(Counts 28 to 4327 an entry; the cell-mean rows were measured with the looks corrected.) What the first column shows is
that the flat factor was wrong in two ways at once: more rows gave more false detections at the same budget (1.4 times
for three rows against one), and every case ran further over as the budget tightened. Both are the growth with u: at one
false detection a ping u is 11.9, 14.7 and 17.0 for one, two and three rows. With tests proportional to u the sample
test's constant is the same for one, two and three rows within 8 % and does not depend on the budget within its errors
(one row falls by 15 % from 10 to 1 a ping and is level below). The cell mean's constant is level for one and two rows
and RISES for three rows as the budget tightens (0.55 to 0.73): the law does not hold it, and the cause is not found.

**With the constants in the code**, the whole detector (both tests) on 300 other noise-only pings for each number of
rows gave, at budgets of 3, 1 and 0.3 false detections a ping: 0.96, 0.92, 0.89 of the budget with one row; 0.91,
0.93, 0.90 with two; 0.87, 0.86, 0.79 with three (860 to 71 detections an entry: 0.03, 0.06 and 0.10 of statistical
error). All under one: a place both tests flag is one detection, and each test was calibrated alone.

**What the thresholds moved by.** For the six builds at their own windows and the default budget, the budget SNR of
one row for a detection probability of one half rose by 0.11 to 0.15 dB (0.02 dB of it the looks, the rest the count of
tests, which at that threshold is 1.7 to 2.2 times what the flat factor counted for the sample):

| build | rows | Pd 0.5, dB: before, after | Pd 0.9, dB: before, after | a detection's `snr_db` at least, dB: before, after |
| --- | --- | --- | --- | --- |
| `flank_face_1x32` | 1 | 15.65, 15.77 | 17.25, 17.38 | 13.50, 13.61 |
| `flank_face_2x32` | 2 | 13.09, 13.24 | 14.70, 14.84 | 11.07, 11.21 |
| `flank_face_3x32` | 3 | 11.64, 11.78 | 13.24, 13.37 | 9.76, 9.89 |
| `flank_static_2x32` | 2 | 12.82, 12.96 | 14.47, 14.60 | 10.82, 10.95 |
| `flank_static_3x32` | 3 | 11.37, 11.52 | 13.02, 13.14 | 9.52, 9.65 |
| `flank_testauv_1x32` | 1 | 15.16, 15.27 | 16.85, 16.96 | 13.02, 13.12 |

**What is not measured.** The default budget is one false detection in a thousand pings; counting there would take a
hundred thousand pings. The thresholds at that budget rest on the growth law beyond the measured range (u of 22 to 28
against 10 to 20 measured). If the sample test's count grew only as sqrt(u) beyond it (range sampled too coarsely to be
smooth), the detector would be about 1.3 times under its budget; the three-row cell mean, by its measured trend, could
be 1.5 times over its share. Neither is corrected. The constants belong to this map (bearings every 0.5 degrees, 8
samples per 2 m cell, Hann aperture, 15 m merge): another map needs the tool run again.

## 30. Image sources off tilted planes and walls [OURS]

Issue `sonar-0nsi`; `sim/propagation.py` `_PlaneImages` and, since `sonar-k9v7`, libs/sim `paths.cpp`
`plane_image_eigenrays`; tests `tests/python/test_image_planes.py` (closed forms) and
`tests/python/test_multipath_scenes.py` (the three scenes). Opt-in: `propagation.bottom_slope` or a wall given as
`{point, normal, coefficient[, bounds]}`. Without either, nothing in this section runs.

**Limits first.**

- Water of one sound speed and straight rays. Each plane is a perfect mirror with one coefficient per bounce (the
  surface's; a wall's constant, a placeholder in every shipped scene; the bottom's Rayleigh coefficient at that
  bounce's grazing angle to the tilted bed). No roughness on these paths (time spreading refuses a tilted bed), no
  diffraction at the edge of a bounded wall or at the line where two planes meet, no shadowing of a bounce path by a
  scene object (`Scene.visible` uses the straight line from the sonar, as for direct paths).
- Orders: at most `max_order` (or the energy rule's order, D-105) surface and bottom bounces and at most
  `wall_order` (default 1) wall bounces a path. Between two non-parallel planes the series is finite (below); between
  parallel ones it is cut there.
- The scattering-function reverberation keeps its flat boundary: a bottom reverberation item with a non-zero
  `bottom_slope` is refused; a sloping bed goes into the scene as a `seafloor` with the same `slope`.
- A Lambert scatterer lying ON a plane gets that plane's coincident image as a path too, as over a flat bottom; its
  weight along it is zero when the scatterer has the plane's normal (the path arrives from the wrong side), so a scene
  `seafloor` with `slope` (even `[0, 0]`) does not count it. A point target (no normal) on a plane does: its echo
  rises by |1 + R|^2 both ways together.
- Both engines have the construction (`sonar-k9v7`: libs/sim `paths.cpp` `plane_image_eigenrays`, the NumPy
  arithmetic step by step). They agree to rounding, not to the bit: NumPy hands its dot products to BLAS, which sums
  in another order (and with fused multiply-adds on some machines). Measured bounds are in
  `test_image_planes.py` (`PARITY`). The energy rule's order (D-105) is worked out in NumPy for both engines, as for
  the flat series, so both use the same order. The pairing and synthesis after it run in C++ or CUDA as before; the
  CUDA path takes its eigenrays from the host provider.

**Construction.** A plane is a point Q and a unit normal n into the water; its mirror is R(x) = x - 2 ((x - Q).n) n
(on an axis normal, 2 Q_i - x_i: the flat series' arithmetic, so `bottom_slope: [0, 0]` gives the flat bottom's
delays and directions to the bit, amplitudes to rounding: 1e-14 relative, from multiplying the coefficients in path
order). A path from S to P meeting planes p1, ..., pn in that order has the image I = R1(R2(...Rn(P))) and length
|I - S|; it leaves S along (I - S)/|I - S| and arrives at P along H_n...H_1 of that (H the reflection of a direction
in each plane). The sequences are grown from P outwards: plane p is applied to an image only where the image lies on
p's water side (a path that leaves p into the water heads for it), never twice in a row. Each sequence is then
checked from S, point by point: the straight line to the current image meets the next plane between its ends (the
specular point), inside the plane's `bounds`; S, P and every specular point lie on the water side of every unbounded
plane (the water they bound is convex, so every leg stays in it); no leg passes through a bounded wall. A failed
check masks the path (`valid` false, amplitude 0); the pairing (`two_way_paths`) and the synthesis skip it.

**The out-of-plane turn.** A ray along x at grazing g, direction (cos g, 0, sin g) with z down, meets a bed whose
depth grows across x with slope tan(alpha): n = (0, sin alpha, -cos alpha). After the bounce its direction is
(cos g, sin g sin 2 alpha, -sin g cos 2 alpha): it leaves its vertical plane at the azimuth
phi = atan(tan g sin 2 alpha) (`docs/tasks/PROPAGATION_3D.md` section 3; re-derived here and held by the test for
alpha, g = 5, 20; 5, 45; 1, 5; 12, 30; 2, 10 degrees against the arrival direction the provider returns, and against
the specular point found independently). The grazing angle to the tilted bed is asin(sin g cos alpha), slightly
below g; the Rayleigh coefficient is taken there. What an array SEES is the direction of the image: for a point h
above the bed, the image lies 2 h sin(alpha) across the bearing from the point. In `fls_120k_quay_multipath`
(h = 6.7 m above a bed tilted 5 degrees, 45 m ahead) the bed ghost is 1.44 degrees off the bearing it would have over
a level bed: 1.5 beams of the 120 kHz array.

**Wedges and corners.** Two planes at angle theta: every image of P lies on the circle about their line of meeting
through P, and at most 360/theta paths (direct included) are valid however high the order: the test checks both for
theta = 20, 30 and 45 degrees (surface and a bed sloping along x, 24 bounces allowed). Two walls at 90 degrees give
three images; the one off both is P turned 180 degrees about the corner's edge, and a monostatic path off both
returns along its own line reversed in the horizontal (the corner reflector).

**Checked against closed forms** (`test_image_planes.py`, every test on both engines since `sonar-k9v7`, which also
compares the engines over 200 random sets of planes, bounds and points, and over the scattering points of
`fls_120k_quay_multipath` and `pool_fls_p4_2v_walls`): one tilted bed (image position, delay, launch, arrival,
specular point, Rayleigh coefficient at the local grazing angle); zero tilt against the flat bottom with both
engines (every ray found and no other); a wall turned about z equals the same wall in turned coordinates; the
axis-aligned wall in both forms gives the same rays (delays, amplitudes, launch and arrival directions; since
`sonar-8qn9`); reciprocity over a tilted bed, a turned wall
and a bounded wall (two bounces a leg); bounded walls reflect only on their face and block only there; points outside
the water get no path; the energy rule picks the same order as the flat series at zero tilt, warns at its cap; the
pairing of masked rays agrees between the engines.

**Found on the way, fixed by `sonar-8qn9`.** Until `sonar-8qn9` the `{axis, position}` walls of both engines
(`_eigenrays_numpy`, `paths.cpp`) mirrored only the vertical part of the arrival direction, so a wall path arrived at
the scatterer with the component across the wall unreflected (the sign of x for an `axis: 0` wall, of y for
`axis: 1`). Delays, amplitudes, launch directions, bounce counts and validity were right. What read the wrong
component: the Lambert weight of a scatterer with its own normal (`two_way_paths`, both engines: the cosine between
the arrival and the normal), the Lambert facets of `reverb_relief.py` (the same cosine, and the apparent origin of
its shadow test), the Doppler of a moving source (`sources.py`, the range rate `arrival . v`) and the angle-spread
taps of `timespread.py` (turned about the arrival). Not affected: Lambert weights without a normal (`|arrival_z|`),
the scattering-function reverberation (`arrival_z` and the horizontal magnitude), and element and beam patterns,
which see the apparent position along the launch direction. Now the wall's horizontal component is mirrored too, and
an axis wall gives the same rays as the same wall as a plane, on both engines (`test_image_planes.py`,
`test_an_axis_wall_gives_the_rays_of_the_same_wall_as_a_plane`: delays, directions and bounce counts to the bit,
amplitudes to 1e-14). No shipped scenario has `{axis, position}` walls, so no shipped record moved.

## 31. The `sediment` tier with fluid penetration (`penetration: fluid`, G-3; `penetration: rough`, G-13) [CONFIRMED formulas; OURS assembly]

**What is still wrong with `rough` (G-13), first.** `penetration: rough` adds, for buried points below the critical
angle, the first-order roughness-scattered field of Jackson and Richardson (2007) Ch. 15 (`sim/penetration.py`). Still
wrong or unverified:
- **A realisation, not a mean.** The field is one seeded realisation of a frozen interface (quadtree cells with a
  complex Gaussian deviate each, hashed from (seed, cell); `RoughPatches`). A single echo is one draw of an
  exponential intensity about the mean (std / mean 1.01 over 160 seeds, ours). The realisation is coherent from ping
  to ping, so a synthetic aperture or 3-D focuser sums it coherently; but a cell's deviate does not change with the
  geometry, whereas the Bragg component of the relief that scatters (K_s - K_i) does when the incidence turns by
  more than about one over the cell size: across a long aperture the scattered field is too coherent and the
  buried point images too sharply. Neighbouring points share cells only where their quadtrees coincide. Expect a
  sub-critical buried point to image as a speckled, displaced, smeared copy of itself at about the mean level.
- **Single scattering, first order in the relief**; the zeroth-order (evanescent) field is not reduced by the energy
  the relief scatters (second order). Flat mean interface, isotropic spectrum (power law or von Karman (D.7)), no
  ripple-specific (anisotropic) Bragg treatment in the provider (`ripple_field` handles one sinusoid, a test only),
  no volume scattering of the transmitted field, no layering.
- **One frequency**: cross section, attenuation and the cells' phases at the band centre; cells are merged into one
  eigenray per delay bin (`bin`, default a quarter period), exact at the band centre, phase error up to
  pi |f - f0| bin elsewhere in the band.
- **The cross section is ours, not the retyped (15.11).** From (15.2)-(15.3) by stationary phase:
  sigma_wp = k_w^2 k_p'^2 |beta_p(K_s) / beta_w(K_s)|^2 |A_wp|^2 W(K_s - K_i); the note's (15.11) is
  (k_w^4 / nu_p^2) |A_wp|^2 W, without the obliquity factor. Ours reproduces Fig. 15.8's reading (133-141 dB at
  5-40 cm): 141.6, 140.0, 137.6, 133.5 dB at 5, 10, 20, 40 cm; the retyped form gives 146.7 dB at 5 cm. The page
  was not reread. Likewise (15.13) is used with the sediment's k_p' = k_w / nu, not the retyped k_w.
- **Points above the critical angle get no scattered term** (exactly `fluid`); there the mean scattered intensity is
  21-24 dB under the zeroth order (SAX99, 20 kHz, 40-90 deg, 17 and 30 cm, ours), so leaving it out costs under
  0.04 dB in mean intensity. The jump at the criterion of `fluid` remains on the zeroth order.
- **The two engines are equal to rounding, not bit for bit.** NumPy's vectorised exp, log, pow, hypot, |z| and
  complex product (its own polynomials and fused multiply-adds) differ from libm and plain products by about an ulp;
  the delay bins' weighted mean delays inherit that (6.4e-16 relative at worst) and the merge's phase
  w0 (t - t_b) turns it into 2.6e-12 of a point's largest scattered amplitude (20 kHz; `test_sim_cpp.py`, 20 cases).
  The cells, the hash and the bins are integers and agree exactly, so both engines see the same interface.
- **Cost.** About 100-200 rays a leg for a sub-critical point (SAX99, 20-40 kHz, defaults), and the pairing takes
  every outbound ray with every return ray, so a sub-critical point's echo has 10^4 or more pairs. Eigenrays: 0.24 ms
  a point in C++, 1.1 ms in NumPy (one thread, 200 points, ours, 2026-11-26). The cost cap `roughness.max_pairs`
  (default 10^6; the owner, D-229: it raises, never truncates) estimates an echo's pairs as n^2, n the rays of the
  point's leg (the `fluid` ray and its delay bins; the other leg, from a nearby end, crosses about as many), and
  refuses before any pairing, naming n, n^2, the cap and the two ways out (a higher cap, a coarser `bin`). Ours.
- **Realisation average 0.6 dB above the quadrature** of (15.14) at 15 deg, 0.3 m, 20 kHz (160 seeds; sampling
  1 sigma about 0.35 dB, the rest the cell-centre discretisation; ours, tested to 1 dB).

**What is still wrong with `fluid` (and `rough`'s zeroth order).**
- **Points below the critical angle.** A buried point whose straight line from the sonar meets the interface below
  the critical angle arccos(c_w / c_s) (31.9 deg for medium sand over 1500 m/s water) is reached by no real refracted
  plane wave. The default tier (`penetration: constant`) gives it the least-time ray, which enters near the critical
  angle and runs almost horizontally through the sediment with no attenuation: 20 to 30 dB too loud against the
  measured and modelled sub-critical field (Jackson and Richardson 2007, Figs. 15.3, 15.8, 15.11, through
  `docs/references/jackson_richardson_2007/03_wave_theories_reflection_penetration.md` Sec. 3.5). With `fluid` the
  point gets the evanescent zeroth-order field (15.1) instead (`subcritical: evanescent`, the default), which is far
  too QUIET (-109 dB at 0.3 m, 10 deg, 20 kHz in medium sand, the note's figure, against a measured field 15-30 dB
  below the incident one, so about 80-95 dB too quiet): the real sub-critical field comes from roughness scattering into
  the sediment ((15.11)-(15.16)), which `fluid` does not model; `rough` (G-13, below) adds it. The amplitude jumps where a point crosses the
  criterion (the ray's leg on one side, the plane wave's decay on the other). A warning counts such points once per
  provider.
- **No roughness-scattered penetration** with `fluid` at any angle (`rough` adds it below the critical angle), no
  sediment volume scattering of the transmitted field
  beyond the scene's own scatterers.
- **No layering or gradient** (G-14): a 3 cm transition layer alone changes the normal-incidence loss by about 6 dB
  at 20 kHz in the book's quoted case (Sec. 2.2.8 of the note).
- **Frequency-independent sound speed and loss parameter**: attenuation linear in f, taken at ONE frequency (the
  sonar's band centre): over the subbottom sonar's 10-30 kHz the true two-way attenuation of 0.3 m of medium sand
  runs from 3 to 9 dB where the tier applies 6 dB to every frequency.
- **Spreading**: spherical over the travel-time distance c t. On the vertical this is the paraxial refracted
  spherical wave's distance h + d c_w / c_s (exact, `test_normal_incidence_is_exact`); off the vertical the two
  principal curvatures of the refracted wavefront differ and neither is c t. The note gives no focusing factor for
  a refracted spherical wave, so none is applied.
- **One-way use**: the reciprocity factor 1 / a_rho is split as 1 / sqrt(a_rho) per leg, which makes every echo
  exact and reciprocal; a one-way path from a radiating source under the interface (`sim/sources.py`) is therefore
  sqrt(a_rho) too loud (1.3 dB for a_rho = 1.845).

**Formulas** (book equation numbers; all read in the note, Secs. 2.2.1, 2.2.3, 2.2.4, 3.5):
- a_p = nu / (1 + i delta) (8.25), nu = c_s / c_w, delta from the bottom's dB per wavelength by (8.27)
  (40 pi delta / ln 10 dB per sediment wavelength); a_rho = rho / rho_w (8.54).
- V = `rayleigh_reflection` (equal to (8.49)-(8.53) to 1.8e-15, the note's Sec. 3.1); V_wp = 1 + V (8.47)
  = 2 z_wp / (z_wp + 1) (8.55) at the grazing angle of the ray's water leg. Lossless, it carries the energy flux
  1 - |V|^2 = |V_wp|^2 Re{sin theta_p / (a_rho a_p)} / sin theta_w (tested to 1e-12).
- k_p'' = k_w delta / nu ((8.18), (8.26)); the ray's leg of length L in the sediment loses exp(-k_p'' L). For a
  lossy plane wave refracted at theta_p the decay along the ray is k_w delta / (nu sin theta_p') per unit depth to
  first order in delta, i.e. k_p'' per unit length along the ray: the same.
- Reciprocity (8.68): G_pw(r', r) = G_wp(r, r') / a_rho. The echo of a buried point is the leg from the transmitter
  times the leg from the receiver read backwards, so it carries V_wp(theta_1) V_wp(theta_2) / a_rho
  exp(-k_p''(L_1 + L_2)); each leg carries V_wp / sqrt(a_rho) exp(-k_p'' L).
- Below the critical angle (`subcritical: evanescent`): the plane wave at the straight line's grazing angle theta_d,
  (15.1): V_wp(theta_d) / sqrt(a_rho) exp(-k_w Im{sqrt(1/a_p^2 - cos^2 theta_d)} d), d the depth under the
  interface; the delay and directions stay the least-time ray's. Medium sand at 10 deg: 145 / 364 / 728 / 2183 dB/m
  at 8 / 20 / 40 / 120 kHz, the note's numbers (`test_evanescent_decay_is_the_notes`).

**Worked case** (the note's Sec. 3.5; `test_worked_case_medium_sand_0_3_m`): 0.3 m of medium sand straight down
(a_rho 1.845, nu 1.178, 10 dB/m at 20 kHz). Attenuation: 3.00 dB one way, 6.00 dB two-way at 20 kHz, 9.00 dB at
30 kHz. Transmission: |V_wp(90 deg)|^2 / a_rho = 1.017, which multiplies PRESSURE: +0.146 dB two-way (the note
writes "+0.07 dB", 10 log10 of the same factor). Together, against the default tier: -5.85 dB at 20 kHz, -8.85 dB at
30 kHz. The interface factor grows toward the critical angle (|V_wp| = 2 at it, lossless).

**`rough` formulas** (note [N3] = `docs/references/jackson_richardson_2007/03_wave_theories_reflection_penetration.md`
Sec. 2.7; spectrum [N2] Sec. 2.1; SAX99 inputs Table 13.1, [N4] Sec. 2.3):
- A_wp (15.4) = (1/2)[1 + V(K_i)][1 + V(K_s)]{(1 - 1/a_rho)[K_s.K_i / k_w^2 + beta_p(K_i) beta_w(K_s) / a_p] - 1
  + 1/(a_p^2 a_rho)}. Our first-order solution (`sim/bottom.py` docstring) has the sediment amplitude
  B = i k_w A_wp / beta_w(K_s) = T_wp^(1) / F of (15.3), to 1e-12 (`test_our_perturbation_sediment_amplitude_is_a_wp`):
  the hint of the plan holds.
- W(Q) = w2 / (Q^2 + K0^2)^(gamma2/2) (D.7), w2 in m^(4 - gamma2) (Table 13.1's units inferred, [N4] Sec. 6;
  `configs/sediments.yaml` uses the same); K0 stated in config (0 = power law).
- Per cell of area A at R, per leg: c sqrt(sigma_wp A) exp(-k_p'' |r - R|) / (|R - r_i| |r - R|) / sqrt(a_rho), delay
  (15.16) |R - r_i| / c_w + |r - R| / c_s, K_i (15.12) from the source, K_s (15.13) to the point with k_p'. Averaged
  over c this is the discrete (15.14). Cells: a global quadtree, finest `patch` (default lambda_w / 2), split within
  `refine` = 3 sides of the point, out to where the sediment leg has lost `floor_db` = 30 dB (ours).
- Checks against the note (figure readings, widened by their own width and the note's 1.5 dB reading error):
  Fig. 15.6 (h0 0.01 m, lambda0 0.48 m, 17 cm; SAX99 and 15 / 20 deg ours): ripple-mean loss 10.8-19.9 dB at
  10-40 kHz where the order propagates (reading 10-25 dB), 52.6 dB past the (15.6) cutoff (30.7 kHz at 15 deg);
  Fig. 15.8 above; below the critical angle the scattered field is 21.7 / 23.5 dB under the incident plane wave at
  17 / 30 cm (SAX99, 15 deg, 20 kHz; Figs. 15.3, 15.8, 15.11 read 5-31 dB).

**Engines.** NumPy (`propagation.SedimentProvider`) and C++ (`libs/sim/src/paths.cpp` `sediment_eigenrays`) do the
same operations in the same order: amplitudes agree to 2.9e-14 (refracted rays) and 4.3e-13 (evanescent points, an
exp(-x) with x up to about 60) in `test_sim_cpp.py::test_sediment_fluid_penetration_matches`. There is no CUDA copy:
eigenrays are computed on the host whatever `backend` the synthesis uses. The default (`penetration: constant`) is
bit-identical to before on both engines (sha256 of eigenrays and of one ping of each buried scene and of two
scenes of other tiers, before and after). `rough` has a C++ copy too (`libs/sim/src/penetration.cpp`, called from
`sediment_eigenrays` when `SedimentConfig::rough`): the quadtree (`rough_quadtree_cells`), the reach
(`rough_sediment_radius`), the deviates (`rough_patch_coefficient`), the cross section (`rough_sigma_wp`) and the
bins, the same operations in the same order as `sim/penetration.py`. The interface is engine independent: a cell
(level, i, j) carries c = sqrt(-ln u1) exp(2 pi i u2), u1 = ((h >> 11) + 0.5) / 2^53, u2 = (h2 >> 11) / 2^53, h the
SplitMix64 chain over (seed, level, i, j) and h2 = SplitMix64(h) (ours; no random generator, so both engines draw
it bit for bit apart from the last ulp of the logarithm). The cells, the radius and the bins agree exactly; the
deviates to 2.3e-16, the cross section to 3.1e-15, the eigenrays as above (`test_rough_parts_match`,
`test_rough_penetration_matches`). Also host only: the extra rays reach a CUDA synthesis as ordinary pairs
(`synth_cuda.cu` runs channels x paths, with no number of rays per point anywhere;
`test_cuda_synthesis_takes_the_rough_rays`, run in the GPU job).

## 32. Reverberation in the link budget and the coverage picture (issue `sonar-w2w3`) [CONFIRMED formula via the J&R notes; OURS assembly]

What was wrong first: `SonarEquation` and the coverage picture were noise-only. For `flank_patrol`'s −3 dB small
vehicle at 2.2 km they gave 34.3 dB of peak over background on its beam where the simulated data give 6.6 dB
(D-198 measured 3.8 to 5.1 dB in the gallery's 4 m cells).

**The term.** The scattering-function integral the simulator itself uses (`sim/reverb.py` `reverberation_power`;
SST's method, TR 0702 Sec. 6; Jackson and Richardson 2007 (G.4), `docs/references/jackson_richardson_2007/03`,
Sec. 2.9): the boundary is cut into rings of radius rho and width d rho about the sonar; every pair of paths, out
from the projector and back to the array, that reaches a ring travelling towards its boundary adds

    p = |a_out|^2 |a_back|^2 S(g_in, g_out) rho d rho 10^(-alpha c t / 10)      at delay t = t_out + t_back

per radian of azimuth for a unit source. Through the compressed pulse (the |sinc(B tau)|^2 of the band that the
coverage picture puts the target's arrivals through, averaged over each delay bin with the sine integral,
Int_0^y sinc^2 = (Si(2 pi y) − sin^2(pi y) / (pi y)) / pi) and the beam's azimuthal integral
Psi = Int |b_rx b_tx|^2 dphi / |b_rx b_tx|^2 on axis (J&R (G.12)):

    RL − SL = 10 log10( Psi sum_bins P_k <sinc^2(B (T − t_k))>_k )

For one direct path each way over a Lambert bottom this is J&R (G.11)-(G.13), monostatic,
RL = SL + S_b − 30 log r − 2 alpha r + 10 log10(Psi c tau / 2) re 1 m, with the pulse length tau replaced by the
compressed one, 1 / B (for a CW pulse B = 1/T: (G.13) itself; the note's reading of the printed "−2 alpha_p r_t"
as water absorption is used). Held: 0.2 dB from 1 to 4 km in both implementations (`test_reverb_budget.py`,
GoogleTest `CoverageReverb.LambertBottomIsJacksonAndRichardsonG13`).

**Units and processing gain.** The echo is SL − 2 TL + TS (+ the coverage picture's two-way factor) after the same
compression: the matched filter's gain 10 log BT applies to echo and reverberation alike and cancels; the noise
keeps its budget NL − 10 log BT − AG. The array gain against isotropic noise is not applied to reverberation; the
beam's Psi is. An aperture window widens Psi by the factor it lowers the noise gain by (1.76 dB for Hann on 32
elements, within 0.3 dB), so the detection table's window loss applies to both. Signal excess is
−10 log10(10^(−SNR_noise/10) + 10^(−SRR/10)); zero scattering gives the noise-only figure exactly, and a
reverberation-limited SNR does not depend on the source level.

**Paths.** The Python reference (`gpusonar.reverb_budget.level_db`) calls `reverberation_power` with any eigenray
provider (image sources, Bellhop): the simulator's own integral, monostatic (one eigenray set from the array
centre serves both legs, as there). The coverage picture (C++, `coverage_reverberation_db`) uses its own rays with
the coefficients of the boundaries met on the way as powers, as for the target. The two agree within 0.3 dB from 1
to 4 km in 100 m of isovelocity water (1 dB at 500 m, near the first bottom return). Reverberation in shallow
water at kilometres arrives by many bounces: three reflections each way gave 8 to 14 dB too little on
`flank_patrol`. The count is found by convergence (ours): from B = 0.4 x range / water depth (3 to 40), the paths are
traced to B + max(2, B / 4) reflections and B is kept once those above it change no level by more than 0.1 dB, else B
doubles, to at most 160. The fixed 0.4 rule it replaces was 1.2 dB low at 12.7 km in 30 m of water over sand (0.07 dB in
100 m); the data agree within 1.3 dB at 2.2 to 10 km.

**The target's echo with the term** (C(a), sonar-w2w3's follow-up). With the term on (and wherever `reverberation` is not
`false`) the four images about the target, at most one surface and one bottom reflection each way, add as pressures
through the compressed pulse (`echo_coherent`); before, only the direct and the once-surface-reflected paths did, and a
target near the bed lost its bottom-reflected paths' interference: `flank_patrol`'s wreck, 2 m above it, read 4.7 dB under
the simulated data when bottom-reflected paths added as power, now 1.4 dB (0.65 dB echo plus 0.75 dB single-ping
reverberation ring fluctuation; 0.9 dB under pre-D-272 `legacy_d36`). Under D-272 (`exp_plus_iwt`), against stationary
points (the scene's targets stopped, the submarine one point) the three margins are 28.2 / 28.4, 12.1 / 10.3, and
28.3 / 26.9 dB (worst 1.8 dB on CUDA / 1.9 dB on host, rms 1.3-1.4 dB: flat-boundary Bellhop's 32 coherent arrivals
focus sub-critical total-internal-reflection bounces 4..7 on `small_vehicle` +1.8 dB above the four local images that
`echo_coherent` adds as pressures); the scene as shipped is 28.1 / 28.4, 7.6 / 10.3, and 28.3 / 26.9 dB because the
vehicle's 2 m/s opening costs its 1 s LFM 3.4-4.5 dB of peak (Doppler mismatch). `reverberation: false` keeps the
picture exactly as it was.

**A site's scattering, one rule** (`gpusonar.environment.boundary_scattering`): the simulator (`reverberation: site`),
the depth planner and `buildspec.surface_term` (`depthplan.reverberation_of`) and the coverage picture
(`coverage.site_reverberation`, `of_build`) take a site's boundaries from what it states. Bottom: `bottom_scattering` when
stated; else a sediment name whose row is a complete fluid sediment, at 10-100 kHz (Williams and Jackson 1998 pp.
169-170, confirmed), the fluid-sediment model; a row with a Lambert parameter (rock, pebbles), Lambert's law at it;
anything else, a bottom as numbers included, is NOT INCLUDED and the outputs say why: never a default strength. Surface:
`surface_scattering` when stated, else Chapman-Harris at the site's wind (fitted at 0.4-6.4 kHz and to 15 m/s, McDaniel
1993, confirmed; outside, a warning: an extrapolation, as every shipped FLS scene already uses it); no wind, not included.
The planning sites (`configs/builds/environments/illustrative.yaml`) give their bottoms as numbers, so each states
`bottom_scattering`: Lambert's law at the value of the shipped scene that simulates the same water (-27 dB sand, -30 silt,
-35 mud; illustrative, ours), and every such scene's typed items are the rule's for its site (`test_site_scattering.py`).
In the planner the rows are taken to gain nothing against reverberation (it arrives by the echo's own multipath; ours):
margin = -10 log10(10^(-(SNR + G) / 10) + 10^(-SRR / 10)) - T1, G the rows' gain against noise, T1 the one-row threshold.

**Off broadside and CW** (C(d), C(e)). A line's beam widens off broadside about as 1 / cos: Psi is the array's own
integral at the steering (`coverage_beam_integral`, `reverb_steer`; +0.6, +1.6, +3.1 dB at 30, 45, 60 degrees for 32
hydrophones at half a wavelength), and a build's coverage picture states it at the sector's edge (60 degrees), its worst
bearing. A CW pulse's reverberation goes through its matched filter's triangle, (1 - |u| / T)^2, which holds 2 T / 3 where
the sinc of the band 1 / T holds T: 1.76 dB less on spread reverberation and nothing ahead of the first return; against
`sst_sediment_reverb`'s simulated CW data within 0.7 dB from the first bottom return to 50 m, where the sinc was 0.9 to
1.9 dB high.

**Cost** (C(b)). The pair loop makes the absorption and the table lookup once a path (results within 1e-12); the
coverage picture keeps the recommendation's own depths while the water, the profile and the sonar hold, so a refresh
after a change of own depth computes the present depth only: 5.5 to 8 s first and 0.5 s after, against 0.7 s for every
refresh of the picture without the term before (0.07 s after a change of depth now) (flank_face_1x32 over the 100 m shelf, 4 cores
shared; the first refresh with the term is still 8 to 11 times the old one; convergence costs 3 to 4 s a call in 30 to 60 m of water).

**Laws.** The scattering strengths are the simulator's: `sim.simulator.reverberation_item_strength` turns a
`reverberation:` item into its law (the dispatch moved there from the simulator's loop unchanged; records
bit-identical), and the coverage picture takes them as 2° tables of incident x scattered grazing.

**Not in it.** The reverberation's statistics in the detection probability (the table assumes Gaussian
background; K-distributed reverberation raises false alarms at a given threshold; no shipped site states a K shape); the
Doppler that separates a moving target from reverberation (and the echo's own Doppler mismatch loss: 3.4 dB for
`flank_patrol`'s vehicle); the elements' patterns (vertical and horizontal: a baffled face would take about 3 dB of
reverberation from behind it out; the simulator's elements are omnidirectional too) and beam sidelobes in elevation in
the C++ term (the Python reference has the element patterns); volume scattering in the coverage picture (refused
there; the Python reference has it; no planning site's scene has a volume layer); a boundary that changes with range;
the Lambert and empirical laws' own validity; the first metres after normal incidence in the C++ term (its fan stops at
75 degrees of grazing).

## 33. Bottom scattering after Mourad and Jackson (1989) and Wagner (1967) (C1-C5, C-W1-C-W3) [CONFIRMED formulas; OURS bistatic shadowing]

Sources: `docs/references/bottom_mourad_jackson_1989.md` ([MJ89], OCEANS '89 pp. 1168-1175) and
`docs/references/shadowing_wagner_1967.md` ([W67], J. Acoust. Soc. Am. 41, 138-147), both read on the page
images. Code: `python/gpusonar/sim/bottom.py`; Python only (the bottom scattering model has no C++ twin:
`libs/` and `apps/` have no roughness or volume scattering strength; `libs/sim/src/penetration.cpp` has its
own transmission perturbation term, untouched). Tests: `tests/python/test_bottom_models.py`,
`test_mourad_jackson_1989.py`, `test_grain_size_relations.py`, `test_reverberation.py`, `test_reverb_bistatic.py`.

**What is still wrong or unsettled (first).**
- Shadowing is geometric optics in the plane of incidence only, with diffraction ignored ([W67] p. 145).
  The bistatic form inside `composite` / `combined` is OURS: [W67] (33) and (35)-(36) are in-plane; out of
  the plane we take the backward form R(min(ti, ts)) for cos(azimuth) < 0 and the forward form
  (1 - exp[-2(B_i + B_s)]) / [2(B_i + B_s)] otherwise, which jumps at azimuth 90 deg.
- The B form of R that [MJ89] and J&R use overstates illumination at very large slopes (by up to 1.1 dB at
  rms slope sqrt(2) per axis, [W67] Fig. 6, figure); [W67]'s better form (A29) needs derivatives a power-law
  relief does not have. For our sediments (per-axis slope 0.01-0.37) R is within 1 dB of 1 above 10 deg.
- The 1989 model (`mourad_jackson_1989`) is backscatter only and 10-100 kHz, sands to clays (1-9 phi). Its
  Kirchhoff part is the paper's closed-form approximation (19)-(22), +3.7 dB above the exact integral at
  gamma2 3.67, 60 deg; its slope (18) uses k h_s = 1/sqrt(2), not the 1/2 of J&R and our `composite`. Whether
  APL-UW TR 9407 kept these forms is not known (never read). Against our default it is up to +11.5 dB at
  5 deg (sandy gravel 100 kHz, outside its range), +9.3 dB for medium sand at 100 kHz; within 0.4 dB at 5 deg
  for silts and clays; 20-85 deg within -1.6 to +1.0 dB (the note Sec. 4.3). It is NOT the default (D-86's
  small-slope model stays).
- [MJ89] (39), the volume term, is misprinted (|1 - R|^2 for |1 - R^2|^2); the internal inconsistencies of
  [MJ89] Fig. 8 (Arafura sigma2 0.002 and w2 0.000391 against its own (4) and (6)) stay unexplained.
- C5 moves Gallaudet's 6.36 phi row of the relations further from his print (rho 7.5e-5 below 1.1483, was
  5.1e-5): his print follows J&R's rounded constant or the table, not the original's digits.

**Wagner's backscatter shadow function** (C1, C-W1). R = (1 - exp(-2B)) / (2B), B = [pi^(-1/2) exp(-v^2) -
v erfc v] / (4v), v = tan(theta) / s, s the TOTAL rms slope (sqrt(2) x the per-axis slope of
`large_scale_slope`) ([W67] (49) with (20)-(22); [MJ89] (24)-(26); J&R (13.81)-(13.83) with the sign of
(13.82) corrected: the book prints pi^(+1/2), a misprint). R, not the illuminated fraction S of [W67] (20),
because our average already drops the facets that face away (S would count them twice). Evaluated with
erfcx (no cancellation), R = 1 at normal incidence. `bottom.wagner_backscatter_shadowing`,
`bottom.wagner_bistatic_shadowing`; `shadowing="wagner"` (default) | `"none"` on `composite` and `combined`.
Values (ours): R = 0.385059, 0.719744, 0.906503, 0.987541, 0.998564 at v = 0.1, 0.25, 0.5, 1, 1.5. What it
moves (opt-in models only, roughness term, 5 deg, c = 1500 m/s): medium sand 30 kHz -41.58 -> -41.69 dB,
100 kHz -32.88 -> -33.56; sandy gravel 100 kHz -21.37 -> -23.75. The sea-surface facet term keeps no
shadowing: R there is 1 to 1e-6 dB wherever that term matters (C-W3). The coherent forward shadowing S^2
([W67] p. 141) is recorded only (C-W4): tens of dB at 2 deg from a ray argument no acoustic source applies.

**The 1989 model** (C4): `roughness_model="mourad_jackson_1989"`, `volume_model="mourad_jackson_1989"` (the
paper's model is both), formulas in `bottom.py`'s section comment with equation numbers. It reproduces the
paper's own model curves (Figs. 6-10, seven curves) within the reading error (+-1.5 dB, +-2 dB at 90 deg;
Arafura 10 deg 1.65 dB), rms 0.34-0.77 dB per curve. Its volume term (38) is the printed recipe for the
slope and shadow corrections of the volume term (G-16): +3.9 / +9.6 dB at 5 deg for medium sand at 20 /
100 kHz over our flat-interface term, under 0.3 dB for silts. The low-angle excess over our default is the
slope average acting on both terms, not a difference in either term's form (perturbation (30)-(31) equals
ours to 1e-10 dB without the (k/10)^2 of (32); the corrected (39) equals our volume term to 1e-12).

**Grain-size constants** (C5): `apl_grain_size_relations` carries [MJ89] (1)-(2)'s seven-digit constants
(3.0455234, 1.3424740, 1.1564755, 1.0018916) where J&R print four decimals; rho moves by -2.45e-5 to
+2.34e-5, nu by -2.6e-5 to 0 (1-9 phi), the normal-incidence loss by at most 0.0023 dB; the pieces meet at
5.3 phi to 4e-6 (5.1e-5 before). 1.0091 in J&R (11.2) is a misprint, now confirmed by the original;
0.4566 / 0.4556 in (11.3) stays open ([MJ89] prints no k(Mz)).

### 33.1 After Williams and Jackson (1998) and Jackson and Briggs (1992) ([WJ] 5.1-5.3, [JB] 5.3-5.5) [CONFIRMED formulas; OURS comparisons]

Sources: `docs/references/bottom_bistatic_williams_jackson_1998.md` ([WJ], J. Acoust. Soc. Am. 103, 169-181) and
`docs/references/bottom_backscatter_jackson_briggs_1992.md` ([JB], J. Acoust. Soc. Am. 92, 962-977), both read
on the page images. Code: `python/gpusonar/sim/bottom.py`, Python only (still no C++ twin of any bottom
scattering model: `grep` of `libs/` and `apps/` for the model names and `volume_strength` finds none; both
reverberation engines take strengths from Python). Tests: `tests/python/test_williams_jackson_1998.py`,
`test_jackson_briggs_1992.py`, `test_sediment_table.py`, `test_reverberation.py`, `test_reverb_bistatic.py`.

**What is still wrong or unsettled (first).**
- **Our default roughness model is not the published bistatic model, and it is further from the one bistatic
  data set.** The default small-slope result lies above the published join of [WJ] (10) by 6-7 dB at 20-45 deg
  backscatter for sands (Panama City, 40 kHz: -6.1 dB at 20 deg, -2.8 at 45; medium sand: -5.1 at 20, -6.8 at
  30, -3.0 at 45, the same within 0.1 dB at 30, 40 and 100 kHz; sandy gravel -4.1 / -4.3 at 20 / 45 deg), out
  of plane by up to 5.3 dB (20/20 deg, phi 90), and they agree within 0.2 dB at 5 deg and at specular for sands
  (ours, roughness only). Against Table AII (Panama City, 142 values, the note's scratch `wj_data.py`, with the
  paper's volume term) the published model is -0.45 / rms 1.31 dB in backscatter and +3.34 / 4.85 dB bistatic,
  small-slope +1.36 / 1.73 and +6.08 / 7.11 dB (ours; bottom.py's new model equals the note's re-typing to
  1.4e-13 dB, so these carry over). On the part of Table AII the note prints (in the test): published -0.46 /
  1.21 and +2.33 / 5.73 dB, small-slope +1.31 / 1.62 and +5.49 / 7.30 dB. **One site, and J&R (2007) p. 351 say
  the fluid model overpredicts at Panama City** (poroelastic effects, the same sign as our bias), so a lower
  roughness term may be fitting a fluid-model error; J&R recommend small-slope (p. 336). The default stays
  small-slope (D-86); the choice is the owner's ([WJ] 5.4).
- Where the Kirchhoff and perturbation terms are equal, (10) with eta = -2 is 10 log10(2) / 2 = 1.5 dB below
  both: very fine silt from 20 deg on and out of plane (1.2-1.9 dB below small-slope at 30 and 100 kHz; at 5 and
  10 deg backscatter, where Kirchhoff is 7.5 and 2.5 dB above perturbation, only 0.1 and 0.6 dB; in the exact
  specular direction 0, since the perturbation term is infinite there), Panama City near 10 deg backscatter (1.47
  dB below the smaller term). That is the printed rule ("the smaller
  cross section takes precedence"), with no physical basis beyond it.
- The spectral volume term has no class values: w3, gamma3, mu exist for two sites ([WJ] Table I; Eckernfoerde,
  a gassy mud whose parameters the paper calls phenomenological, with w3 adjusted, has no row). It is J&R (14.10)
  with rho_rk = -1 only; the general (14.10) of plan G-15 (rho_rk, L_c, Lambda) is not implemented.
- The intercept rule of [JB] (4) reproduces six of seven Table V rows; San Francisco pre-storm along strike
  gives 0.000885 against the printed 0.000846 (+4.6 %): which is misprinted is not known (recorded, not changed).
- The published monostatic scheme ([JB] p. 977: composite below about 80 deg, Kirchhoff above, switched where
  Kirchhoff has fallen 15 dB below its peak, the volume term slope-averaged and shadowed) is the 1989 model of
  Sec. 33 above; it is not our default either.

**The published bistatic roughness model** ([WJ] 5.1): `roughness_model="williams_jackson_1998"`,
sigma = (sigma_k^-2 + sigma_p^-2)^(-1/2), [WJ] (10) with eta = -2, sigma_k our `kirchhoff_strength` ([WJ]
(11)-(15), R at the facet angle arcsin(Delta)), sigma_p our `perturbation_strength` ((16)-(19)); both equal the
print to 1e-13 dB. Any geometry; at exact specular it is the Kirchhoff term; warns once outside 10-100 kHz; no
shadowing, no slope average. Reproduces the note's ten test vectors to 1e-4 dB (Panama City, 40 kHz:
-40.157 / -31.870 / -29.799 / -28.154 / -22.240 dB at 5 / 10 / 20 / 35 / 60 deg backscatter; the Kirchhoff
integral by direct quadrature gives the same). The smooth minimum the `combined` paragraph of the module
docstring rejected was Kirchhoff with *composite*; the published one is Kirchhoff with *perturbation*, and the
"up to 6 dB" lowering that paragraph names is exactly what it does. Offered by the sediment fit and
`tools/fit_sediment.py`, kept out of `ROUGHNESS_MODELS` so the fit's model spread does not change.

**The spectral bistatic volume term** ([WJ] 5.3, plan G-15 in part): `volume_model="williams_jackson_1998"`,
sigma_v = (pi/2) k^4 |mu kappa^2 + cos ti cos ts cos phi - P_i P_s|^2 W_rr(Delta k), Delta k = k |4 Delta_t^2 +
{Re(P_i + P_s)}^2|^(1/2), W_rr = w3 / k^gamma3 ([WJ] (21)-(22)), through our flat-interface transmission, which is
[WJ] (20). The paper's mu is signed (negative); with mu' = -mu and rho_rk = -1 it is J&R (14.10) (to 1e-12). The
bracket vanishes near one azimuth: at Eckernfoerde 42.8 / 39.3 / 32.4 / 18.4 deg for 5 / 10 / 15 / 20 deg
grazing; the isotropic sigma2 term has no null. For a sigma_v independent of angle it is our default term with
sigma2 = sigma_v / (attenuation in dB/m). Parameters from the item, or from a site row's `volume_spectral:`
block (`bottom.volume_spectral`; today `williams_jackson_1998_panama_city`); class rows are refused. With both
keys and Table I the model reproduces every Fig. 7-8 reading of the note within 1 dB (figure) and the note's
values to 0.05 dB; the Panama City row through it is within 0.3 dB of the Fig. 7 backscatter readings, where
our default is 1.2-5.8 dB above them. Panama City's volume term at 20 deg is an equivalent sigma2 of 7e-5, 14.6
dB below the grain-size rule's 0.002 (roughness dominates there, so the total moves 0.4 dB).

**The large-exponent warning** ([JB] 5.3): for 3.7 < gamma2 < 4, `small_slope` (also as the default),
`composite`, `combined` and `williams_jackson_1998` warn once each; values unchanged. [JB] p. 974: an exponent
near 4 extrapolated below the measured wavenumbers gives an unrealistic large-scale slope (Quinault along
strike, gamma2 3.92: 33 deg at 35 kHz; ours 33.06 with Table V's w2) and too strong scattering; past fits had
exponents below 3.7. With those inputs our small-slope roughness is 5.6 / 10.3 dB above the across-strike
(3.67) result at 30 / 40 deg, 35 kHz: the anisotropy the paper's model predicts and its data (isotropic within
+-1 dB) do not show.

**The composite cut-off is printed three ways** ([JB] 5.4): J&R (13.72)-(13.75) k h_s = 1/2 (our
`small_scale_kh` default), [JB] (A8) k h_s = 2^(-1/2) (`small_scale_kh=0.7071` reproduces (A8) to 5 digits, and
it is [MJ89] (18)'s), [JB]'s text k h_s = 1. On our `composite` at 5 deg: -1.2 to -1.4 dB (0.707) and -2.0 to
-2.8 dB (1.0) for medium sand and sandy gravel at 30 and 100 kHz, under 0.2 dB at 20 deg (the note, `kh.py`).
`composite` is opt-in; the default split is unchanged.

**1-D to 2-D strength** ([JB] 5.5, plan G-18 in part): `bottom.roughness_2d_from_1d(intercept_cm3, slope)`, [JB]
(4), the corrected J&R (D.19)/(D.23); Table III -> Table V within 0.11 % for six rows.

Sec. 23.2 (later, 2026-11-26): the published bistatic model ([WJ] (10)) is up to 6-7 dB below our default at
20-45 deg backscatter for sands; see the first item above.

---

## 34. Boundary reflection phase sign in `exp(+i omega t)` vs `exp(-i omega t)` (D-272, amends D-36) [CONFIRMED convention; OURS exact Pekeris cross-check]

Every time-domain synthesiser and coherent field sum in the suite follows APL-UW TR 0702 Sec. 4.1 (4)-(5) and
(55) (`Sec. 1.5` above): time harmonic `exp(+i omega t)`, so a positive travel delay `tau` carries the phase
factor `exp(-i omega tau)` (`libs/sim/include/sonar/sim/synth_kernel.hpp`, `sim/bellhop.py`, `lloyd.py`,
`libs/live/src/coverage.cpp`). For any real causal impulse response `g(t)`, its `exp(+i omega t)` transfer
function `G_+(omega) = Int g(t) exp(-i omega t) dt` is the complex conjugate `conj(G_-(omega))` of the
`exp(-i omega t)` transfer function `G_-(omega) = Int g(t) exp(+i omega t) dt`.

Solving the flat fluid-fluid Helmholtz boundary value problem directly in `exp(+i omega t)` with evanescent
sediment decay `p_2 ~ exp(-i k_x x - kappa z)` (`kappa = (omega / c_1) alpha > 0` for `theta < theta_c`,
`alpha = sqrt(cos^2 theta - n^2)`) and Euler normal velocity `v_z = -(1 / (i omega rho)) dp/dz` gives:

```
R_+(theta) = (m sin theta + i alpha) / (m sin theta - i alpha) = exp(+i Phi),
Phi = 2 arctan(alpha / (m sin theta)) in (0, pi)
```

producing the physical phase advance `+Phi > 0` (`cos(omega (t - tau_r) + Phi)`, the causal lateral head-wave /
Hilbert precursor). With loss (`delta > 0`), attenuation along `+x` requires `Im(k_2) < 0` in `exp(+i omega t)`,
so `c_2(+) = c_b / (1 - i delta) = conj(c_2(-))` and `R_+(theta) = conj(R_-(theta))` for all grazing angles and
for both fluid (`J&R (8.49)-(8.53)`, transmission `V_wp(+) = 1 + R_+ = conj(V_wp(-))` of `(8.55)`) and elastic
(`J&R (9.34)-(9.40)`) half-spaces.

**What was wrong before D-272 (`M-1`) and why D-36 missed it.** `rayleigh_reflection` and `elastic_reflection`
transcribed Jackson & Richardson (2007) Chs. 8-9 verbatim in J&R's `exp(-i omega t)` convention (`R_- = exp(-i Phi)`)
without conjugating at the `exp(+i omega t)` interface. Acoustics Toolbox `bellhop.exe` writes `.arr` arrival
angles with `+Phi > 0` (`delayandsum.m`); when D-36 compared coherent Pekeris TL between `ImageSourceProvider`
and `bellhop.py`, they disagreed by `4 dB` median (`RESULTS.md` line 572), and D-36 misdiagnosed Bellhop,
changing `bellhop.py` (`read_arrivals`, `run_bellhop`) and later `bellhop3d.py` to `exp(-1j * radians(phase))` so
both shared the inverted `-Phi` phase.

**Exact convention-free verification (`tools/reflection_phase_study.py`).** In a 3-D lossless Pekeris waveguide
(`H = 100 m`, `c_w = 1500 m/s`, `c_b = 1600 m/s`, `m = 1.8`, `z_s = 30 m`, `z_r = 50 m`, `R = 2.5..4.0 km`), the
trapped normal-mode eigenvalue equation `sin(k_wz H) gamma + m k_wz cos(k_wz H) = 0` is purely real and
`|-i/4 sum psi_m(z_s) psi_m(z_r) H_0^(1,2)(k_rm R)|` is identical under `exp(+i omega t)` and `exp(-i omega t)`:

- **`exp_plus_iwt` (default since D-272, `+Phi`):** `0.59 dB` median error (`1.03 dB` RMS at `1 kHz`; `0.59 dB`
  median / `1.52 dB` RMS at `5 kHz` — the expected `O(1 / kH)` lateral branch-cut wave omitted by geometric
  images), and matches Bellhop's native coherent `'C'` `.shd` field (`test_propagation.py::test_coherent_pekeris_matches_bellhop_shade`).
- **`legacy_d36` (pre-D-272 `-Phi`):** `4.44 dB` median error (`6.35 dB` RMS) at `1 kHz` and `3.76 dB` median /
  `22.73 dB` worst error at `5 kHz` — reproducing both D-36's "off by 4 dB median" and `test_ram_crosscheck.py`'s
  `4.6 to 4.8 dB` point-by-point median error against PyRAM!

**Module boundary:** `sim/bottom.py` (`bottom.reflection`) and `sim/penetration.py` (`penetration.flat_reflection`)
remain internal `exp(-i omega t)` helpers because J&R Chs. 13-15 scattering cross-sections take real moduli
`|...| ^ 2` and `RoughPatches.point_rays` merges sub-critical roughness bins with `exp(-i omega (t - t_b))`.
`propagation.reflection_phase: legacy_d36` (`legacy_phase=True` in `libs/sim`) preserves pre-D-272 reproduction.

---

## 35. Analytic hyperbolic FM (`WaveformType::Hfm = 4`, schema `1.1.0`) and `f_stop T / B` range-Doppler coupling (`D-247`, `D-262`, `D-283`) [OURS; Doppler-invariance property VIA SECONDARY]

Code: `libs/core/include/sonar/core/waveform.hpp` (`hfm_phase_and_freq`, `WaveformType::Hfm = 4`),
`libs/core/include/sonar/core/record.hpp` (schema `1.1.0`), `libs/sim/include/sonar/sim/synth_kernel.hpp`
(`SynthKernel::pair`), `libs/dsp/src/pulse_compression.cpp`, `python/gpusonar/doppler.py` (`hfm_range_factor`,
`hfm_doppler`), `python/gpusonar/detect.py` (`sweep_range_doppler_factor`), and `libs/live` (`sweep_range_doppler_factor`,
`chain_range_doppler`). Tests: `tests/python/test_hfm_doppler.py`, `tests/python/test_hfm_baseline.py`,
`tests/cpp/test_sim_synth.cpp`, `tests/cpp/test_record_io.cpp`.

**Limits and trade-offs first.**
- **Schema compatibility (`1.0.0 -> 1.1.0`):** `PingRecord` readers compiled against schema `1.0.0` reject HDF5 files
  whose `transmit/waveform_type == 4` (`WaveformType::Hfm`) or `minor > 0`; `1.1.0` readers accept all `1.0.0` and
  `1.1.0` records. Arbitrary sampled HFM (`{type: sampled, source: hfm}`) remains `WaveformType::Arbitrary = 3`.
- **Blind range and single-ping range rate:** the shipped `flank_long_range` baseline (`2.0 s`, `4–6 kHz`, `197 dB rms`,
  `D-262`) is monostatically blind inside `c T / 2 = 1.5 km` (`0.75 km` at `1.0 s`; closed when opted into `short_range`
  `0.25 s`, `187.5 m`, `D-265`/`D-281`). Because `doppler.mode: sweep_bank` requires `WaveformType::Lfm` (where chirp
  decorrelation discriminates velocity), single-ping HFM detections carry no range-rate estimate.
- **Velocity-noise amplification under `range_doppler: full` (`D-283`):** `LiveChain` defaults unset `range_doppler` to
  `"full"` on `Lfm` and `Hfm` sweeps when Doppler banks are off (`off` opt-out). Removing target range-Doppler coupling
  from tracked positions multiplies any error in the Kalman track's radial velocity by `f_stop T / B` (`6.0 s` on the
  `2 s`, `4–6 kHz` up-sweep, vs `f_0 T / B = 5.0 s` on an equal-band LFM): `±0.35 m/s` radial velocity scatter adds
  `~2.1 m` of range scatter on slow or crossing tracks while eliminating the `-36 m` closing bias at `6 m/s`.

**Closed-form phase and time-domain synthesis.** A hyperbolic frequency-modulated pulse sweeps its instantaneous period
linearly over emission time `u in [0, T]`:

```
1 / f(u) = 1 / f_start + k u,     k = (1 / f_stop - 1 / f_start) / T,     f(u) = f_start / (1 + k f_start u)
```

Integrating `f(u)` from `0` to `u` gives the phase in cycles (`hfm_phase_and_freq`):

```
phi(u) = ln(1 + k f_start u) / k = log1p(x) / k,     x = k f_start u
```

with smooth Taylor fallback `phi(u) = f_start u (1 - 0.5 x)` when `|x| < 1e-12` (degenerate narrowband limit `k -> 0`),
tapered by `tukey(u / T, alpha)` whose closed-form energy integral is `T (1 - 5 alpha / 8)`. In `SynthKernel::pair`:
1. Exact two-way retarded arrival times `(t_0, t_m, t_1)` at emission times `(0, T/2, T)` define the 3-point Lagrange
   quadratic `u(t) = (t - t_0) (u_a (t - t_1) + u_b (t - t_m))`.
2. Frequency-dependent transmit/receive element directivity and 16-knot Francois-Garrison absorption are evaluated at
   `17` emission-uniform hyperbolic frequency knots `freq_i = 1 / ((1 - s_i) / f_start + s_i / f_stop)` (`s_i = i / 16`)
   and interpolated linearly in `u`.
3. Because `phi(u(t))` is logarithmic rather than quadratic in sample index `n`, the second-difference complex phasor
   recurrence (`z[n+1] = z[n] r[n]`, `r[n+1] = r[n] q`) is re-seeded from exact `cos`/`sin` every **`block = 4` samples**
   (vs `16` for CW/LFM/Gaussian), holding single-step extrapolation error below `1.5e-9` cycles (well beneath float32
   rounding) and matching `SampledWaveform` to `< 5e-4` relative RMS across 32 moving channels while eliminating `384 KB`
   of replica samples per ping and speeding up `2 s` CPU simulation `5x–17x`.

**Exact Doppler time-shift invariance and `f_stop T / B` coupling.** For a point target with opening range rate `r`
(closing `v = -r > 0`), two-way time-scaling `eta = (c - r) / (c + r)` transforms the instantaneous phase to:

```
phi(eta t) = ln(1 + k f_start eta t) / k = ln(eta) / k + ln(1 + k f_start (t + tau)) / k = ln(eta) / k + phi(t + tau)
```

where `1 + k f_start eta t = eta (1 + k f_start (t + tau))` holds **identically at all instants `t`** for the single time
shift:

```
tau = (1 / eta - 1) / (k f_start) = (1 / eta - 1) f_stop T / (f_start - f_stop)
```

Consequences (`doppler.hfm_doppler`, `detect.sweep_range_doppler_factor`):
- **Zero quadratic phase mismatch:** unlike LFM (whose Doppler mismatch is a Fresnel chirp integral growing with `B T`),
  the time-scaled HFM echo stays in exact phase with the unshifted replica across the entire shared band; peak loss comes
  solely from band-edge envelope non-overlap (`1 + (1/eta - 1) f_stop / B` closing, `1 - (1/eta - 1) f_start / B` opening
  for `alpha = 0`, independent of `T`, and softened by Tukey `alpha > 0`). That HFM is Doppler-invariant is standard
  (`via secondary`, GSFM dissertation `arXiv:1809.11009` Ch. 2); the exact overlap and shift equations here are `ours`.
- **Range-Doppler bias (`f_stop T / B`):** the matched filter peaks at lag `-tau`, shifting apparent range by
  `Delta R = -c tau / 2 = (r c / (c - r)) f_stop T / (f_stop - f_start)`. To first order in `r / c`, an opening rate `r`
  reads farther (and a closing speed `v = -r` reads nearer on an up-sweep `f_stop > f_start`) by:

  ```
  sweep_range_doppler_factor(HFM) = f_stop T / (f_stop - f_start)
  ```

  replacing the LFM factor's band centre `f_0 = (f_start + f_stop) / 2` with `f_stop` (`6.0 m` per `m/s` on `4–6 kHz,
  2 s` HFM vs `5.0 m` per `m/s` on `4–6 kHz, 2 s` LFM).

---

## 36. Aspect-free top-K disjoint sub-block order-statistic tail (`detect::topk_gamma_tail`, `D-288`) [CONFIRMED Lugannani-Rice expansion; OURS order-statistic conditioning]

Code: `libs/detect/src/statistic.cpp` (`topk_gamma_tail`, `topk_gamma_threshold`, `log_upper_gamma_q`),
`libs/live/src/detector.cpp` (`DetectorHull`, `plan_detector`), `libs/live/src/detector_cuda.cu` (`DetectorHullKernel`),
`python/gpusonar/detect.py`, `python/gpusonar/live.py`. Tests: `tests/python/test_hull_detect.py`,
`tests/cpp/test_detector.cpp`.

**Limits and trade-offs when opted in (`cfar.hull_span_m = 0.0` default is bit-identical off).**
- **Point-target budget-split cost:** adding the hull scale splits `false_alarms_per_ping` across `3` scales (`sample`,
  `cell_mean`, `hull`) instead of `2`, raising single-sample point thresholds by `+0.092 dB` (`1` row) and `+0.075 dB`
  (`3` rows; `-0.09 dB` measured margin on `point` and `crossing` in `flank_12km_deep`).
- **Radial merge and velocity-gate widening:** when `hull_span_m > 0`, detections on a beam merge across `hull_span_m`
  (unless `cfar.merge_m` is explicit), tracker radial sigma widens to `hypot(range_sigma, 0.5 * hull_span_m)` (`52.2 m`
  for `100 m`), and `classify.max_fit_rms` floors at `0.75 * hull_span_m` (`75.0 m`), preventing bow-to-stern glint
  splitting while merging distinct targets closer than `hull_span_m` on the same bearing.
- **Disjoint sub-block independence approximation:** each sub-block (`block_cells = max(1, ceil(resolution_m / cell_m))`,
  so sub-block width `>= c / (2 B)`) is modelled in noise as an independent unit-mean `Gamma(a, a)` variable with shape
  and rate `a = rows * equivalent_looks(weights)`, neglecting weak residual sidelobe correlation across block boundaries;
  background is estimated strictly outside the hull window (`guard_cells >= M * block_cells`) with finite-training
  multiplier `training_correction(cfar_pfa, count * train_looks_per_cell)`.

**Order-statistic partition and left-truncated Gamma saddlepoint.** A hull window of `M` disjoint i.i.d. unit-mean
`Gamma(a, a)` sub-block powers `X_1, ..., X_M` (`f_a(t) = a^a t^(a-1) e^(-a t) / Gamma(a)`, upper survival
`Q(a, a t) = 1 - F_a(t)` evaluated in log-space via series / Lentz continued fraction `log_upper_gamma_q` to `< 1e-12`
without underflow) is tested on the mean of its `K = min(hull_highlights, M)` largest sub-blocks:

```
S_K = (1 / K) sum_{j = M - K + 1}^M X_(j)
```

For `x > 1`:
1. **Exact boundary cases:** `K = M` gives `P(S_M > x) = Q(M a, M a x)`; `K = 1` gives `P(max_j X_j > x) = 1 - (1 - Q(a, a x))^M`.
2. **Conditioning on the `(K + 1)`-th largest value `T = X_(M - K)` (`1 < K < M`):**
   - When `T >= x`, at least `K + 1` sub-blocks exceed `x`, so `S_K > x` with probability `1`. This event has exact
     binomial tail probability `P(Binomial(M, Q(a, a x)) >= K + 1)`.
   - When `T = t in (0, x)`, the order-statistic PDF of `X_(M - K)` is:

     ```
     g(t) = [M! / (K! (M - K - 1)!)] f_a(t) [1 - Q(a, a t)]^(M - K - 1) Q(a, a t)^K
     ```

     Conditioned on `X_(M - K) = t`, the top `K` sub-blocks `{X_(M-K+1), ..., X_(M)}` are i.i.d. draws from `Gamma(a, a)`
     **left-truncated to `(t, inf)`**, with conditional mean `mu(t) = Q(a + 1, a t) / Q(a, a t)`.
   - For `a = 1` (single-row exponential sub-blocks), memorylessness makes `X - t | X > t ~ Exp(1)` exact, so
     `P(S_K > x | T = t) = erlang_tail(K, x - t)`.
   - For general `a != 1` and `x > mu(t)`, a single left-truncated `Y ~ Gamma(a, a) | Y > t` has cumulant generating
     function (`theta < a`, `lambda = a - theta`, `z = lambda t`):

     ```
     kappa(theta) = ln E[e^(theta Y) | Y > t] = -a ln(lambda / a) + ln Q(a, z) - ln Q(a, a t)
     kappa'(theta) = a / lambda + t r(z),     kappa''(theta) = a / lambda^2 - t^2 r(z) [(a - 1) / z - 1 + r(z)]
     ```

     where `r(z) = z^(a - 1) e^(-z) / [Gamma(a) Q(a, z)]`. Solving `kappa'(theta^*) = x` on `(0, a)` by 64-step bisection
     gives `P(S_K > x | T = t)` via the `K`-fold Lugannani-Rice saddlepoint (`Kato et al. 2013` `confirmed`;
     `w_0 = sqrt(2 K (theta^* x - kappa(theta^*)))`, `u_0 = theta^* sqrt(K kappa''(theta^*))`):

     ```
     P(S_K > x | T = t) ~ (1 / 2) erfc(w_0 / sqrt(2)) + phi(w_0) (1 / u_0 - 1 / w_0)
     ```

3. **Quadrature over `t in (0, x)`:** `int_0^x g(t) P(S_K > x | T = t) dt` is evaluated by **48-point Gauss-Legendre
   quadrature** on `[0, x]` (`kGl48Nodes`, `kGl48Weights`). Against exact `a = 1`, `K = 1`, and `K = M` closed forms,
   `topk_gamma_tail` agrees to `1e-9`; against `200,000`-trial Monte Carlo for fractional `a` (`M = 51, K = 5`) within
   `4 %`; and on `24` simulated noise-only pings holds empirical false alarms to `2.125` vs `2.20` (`budget = 2.5`).
   Measured gains: **`+3.43 / +3.41 dB`** on `100 m` closing/oblique hulls at `4.8 km` and **`+2.63 dB`** (`+6.85 ->
   +9.48 dB`, `0` background false alarms) on 96-channel Bellhop `flank_12km_deep` on CUDA (`D-288`).

---

## 37. Non-singular homogeneous `(U, W)` N-layer fluid-sediment reflection, J&R `(13.26)` / `(M.36)–(M.47)` stratified scattering & elastic `W_pp / W_ps` transmission (`sonar-3k1`, `sonar-hpzg`) [CONFIRMED J&R & Olson-Jackson recursion; VIA SECONDARY Brekhovskikh & Lysanov; OURS homogeneous `(U, W)` rationalisation & slab integral]

Code: `libs/core/include/sonar/core/reflection.hpp` (`layered_reflection`, `FluidLayer`),
`libs/sim/src/paths.cpp`, `libs/sim/src/penetration.cpp` (`elastic_transmission_potentials`,
`elastic_transmitted_fluxes`, `penetrate`), `python/gpusonar/sim/bottom.py` (`layered_reflection`,
`_perturbation_factor(..., layers=...)`, `_layered_volume_stockhausen`),
`python/gpusonar/sim/propagation.py` (`layered_reflection`, `SedimentProvider(elastic_shear=True)`),
`python/gpusonar/sim/penetration.py` (`elastic_transmission_potentials`, `elastic_transmitted_fluxes`),
`python/gpusonar/sim/bellhop.py`, `python/gpusonar/sim/bellhop3d.py` (`.brc` `Bottom Opt 'F'` / `'F~'`,
inline `bottom` shear), `python/gpusonar/depthplan.py`. Tests: `tests/python/test_layered_and_elastic_bottom.py`,
`tests/python/test_elastic_bottom.py`, `tests/python/test_elastic_live.py`, `tests/python/test_wave_oracles.py`,
`tests/cpp/test_sim_paths.cpp`.

**Limits and scope first.**
- **Fluid stack over fluid or elastic basement:** the finite layers `j = 1, ..., N` are isotropic viscoelastic fluids
  (`FluidLayer`: thickness `d_j >= 0`, speed `c_j`, density `rho_j`, loss `delta_j` or `dB/wavelength`); per J&R p. 341
  (`confirmed`), an elastic top layer with non-zero shear is **never** approximated as a thin fluid layer. Shear enters
  through the terminating basement (`shear_speed > 0`, J&R eqs. `9.34–9.40`) or single-interface elastic reflection /
  transmission; passing `shear_speed > 0` to a shear-ignoring mode emits an explicit `UserWarning`.
- **`APL-UW TR 9407` boundary:** the unpublished `TR 9407` smooth regime interpolation remains permanently unimplemented
  because `TR 9407` is distribution-limited and never fetched or read; only open-literature formulations (`Olson & Jackson
  2020`, `J&R 2007`, `Brekhovskikh & Lysanov 2003`) are used.

### 37.1 Non-singular homogeneous `(U, W)` N-layer input-impedance recursion

In J&R's `exp(-i omega t)` harmonic convention (`n_j = (c_w / c_j)(1 + i delta_j)`, `m_j = rho_j / rho_w`, vertical
dimensionless slowness `p_j = sqrt(n_j^2 - cos^2 theta)` with `Im(p_j) >= 0`, `Re(p_j) >= 0`), a naive impedance
quotient `Z_j = rho_j c_w / p_j` blows up as `1 / 0` whenever `p_j -> 0` at the critical grazing angle of layer `j` or
the basement (`theta = arccos(c_w / c_j)` in the lossless limit). Instead, `layered_reflection` represents the normalised
input impedance at the top of each interface in **projective homogeneous coordinates** `Z_in = U / W` (`ours`, rationalising
`Olson & Jackson 2020`, `arXiv:2009.12420` `confirmed` and `Brekhovskikh & Lysanov 2003` §2.4 `via secondary`):

1. **Basement initialisation (`z = z_N`):**
   - *Fluid half-space (`shear_speed == 0`, J&R `8.49–8.53`, `confirmed`):*
     ```
     U_base = m_b,     W_base = p_b = sqrt(n_b^2 - cos^2 theta)
     ```
   - *Elastic solid half-space (`shear_speed > 0`, J&R `9.34–9.40`, `confirmed`):* with compressional `n_p, p_p` and shear
     `n_t = (c_w / c_t)(1 + i delta_t)`, `p_t = sqrt(n_t^2 - cos^2 theta)`, `cos(2 theta_t) = 1 - 2 cos^2 theta / n_t^2`:
     ```
     U_base = m_b [cos^2(2 theta_t) p_t + (4 cos^2 theta / n_t^4) p_t^2 p_p],     W_base = p_p p_t
     ```
     which remains finite at both compressional (`p_p = 0`) and shear (`p_t = 0`) critical angles.

2. **Upward layer recursion (`j = N, N - 1, ..., 1`):** let `E_j = exp(2 i k_w p_j d_j)`. Because `Im(p_j) >= 0` and
   `d_j >= 0`, **`|E_j| <= 1` unconditionally**, preventing overflow for arbitrarily thick or evanescent slabs (`d_j -> inf`
   drives `E_j -> 0` smoothly). Writing the interface reflection from `Z_below = U / W` as
   `r_N = m_j W - p_j U` and `r_D = m_j W + p_j U`:
   ```
   U_next = m_j (r_D + r_N E_j)
   W_next = p_j (r_D - r_N E_j)
   ```
   Rescaling `(U_next, W_next)` by `1 / max(|U_next|, |W_next|)` at each interface keeps floating-point magnitudes `O(1)`
   for any `N`.

3. **Water-interface reflection and `D-272` `exp(+i omega t)` handoff:** with `p_w = sin theta`:
   ```
   R_-(theta) = (p_w U - W) / (p_w U + W),     R_+(theta) = conj(R_-(theta))   [default exp_plus_iwt]
   ```
   Verified in `test_layered_and_elastic_bottom.py` and `test_wave_oracles.py`: zero-thickness collapse (`d_j = 1e-9 m` matches half-space
   to `< 1e-8`), quarter-wave transformer `m_1 = sqrt(m_b)` at normal incidence (`|R| < 1e-15`), lossless unitarity (`|R| = 1`
   below basement critical angle to `< 1e-14`), C++/Python parity `< 1e-14`, and external `Kraken/bounce.exe` parity `< 1e-5`
   lossless / `2.1e-6` with attenuation. For `eigenray` and `eigenray3d`, `sim/bellhop.py` and `sim/bellhop3d.py` emit
   `Bellhop` `.brc` reflection tables (`Bottom Opt 'F'` / `'F~'`, `brc_angles = 1801` over `[0°, 90°]`, format `theta_deg |R|
   phase_deg` in `Bellhop`'s `-arg(R_-)` phase sign).

### 37.2 Layered rough-interface perturbation (`J&R 13.26`) & Stockhausen stratified volume scattering (`J&R M.36–M.47`)

- **Rough surficial interface over a layered stack (`_perturbation_factor(..., layers=...)`, J&R eq. `13.26`, Moe & Jackson
  1994, `confirmed`):** replaces the half-space reflection coefficient `V_ww` in the first-order Bragg perturbation factor by
  the full stack's `V_layered(theta)` while evaluating the surficial jump factor `(1 - kappa_1)` and density ratio `a_rho,1`
  from top layer `j = 1`:
  ```
  |f_pert|^2 = k_w^4 |[ (1 - 1 / a_rho,1) cos theta_i cos theta_s cos phi_s + 1 - kappa_1 / a_rho,1 ]
                      (1 + V_layered(theta_i)) (1 + V_layered(theta_s)) / 2|^2
  ```
- **Stratified Stockhausen volume scattering (`_layered_volume_stockhausen`, J&R App. M eqs. `M.36–M.47`, `confirmed`;
  bounded slab integral `_exp_slab_integral`, `ours`):** downward transmission `T_1..j` and local reflection `R_j` through
  layers `1..N` weight each layer's isotropic volume cross-section `sigma_v,j = sigma_2,j alpha_p,j` (`dB/m` converted to
  `m^-1`) by four two-way upward/downward slab terms (`|1|^2`, `|R_j|^2`, and cross-terms when coherent) integrated across
  `d_j` via `(1 - exp(-gamma d_j)) / gamma` (Taylor-guarded for `|gamma d_j| < 1e-6`), collapsing to half-space J&R `(14.8)`
  to `< 1e-11` as `d_1 -> inf` or when layers match the basement.

### 37.3 Fluid-elastic compressional `W_pp(theta)` & SV shear `W_ps(theta)` transmission (`J&R 9.41–9.42`)

For a buried target beneath a shear-supporting seabed (`SedimentProvider(..., elastic_shear=True)`, `sonar-hpzg`), J&R eqs.
`(9.41)–(9.42)` (`confirmed`; `Brekhovskikh & Lysanov 2003` §4.2 `via secondary`) give the displacement-potential
transmission coefficients in `exp(-i omega t)`. Clearing critical-angle impedance poles (`ours`, rationalised denominator
`Delta = m sin theta [cos^2(2 theta_t) s + (1 - cos^2(2 theta_t)) p] + p s`, where `p = sqrt(n_p^2 - cos^2 theta)`,
`s = sqrt(n_t^2 - cos^2 theta)`, `cos(2 theta_t) = 1 - 2 cos^2 theta / n_t^2`):

```
W_pp,-(theta) = -2 m sin theta cos(2 theta_t) s / Delta
W_ps,-(theta) = -4 m sin theta cos theta p s / (n_t^2 Delta)
```

Conjugated to `exp(+i omega t)` under `D-272` (`W_+ = conj(W_-)`), the lossless normal energy-flux fractions (`elastic_transmitted_fluxes`):

```
F_p(theta) = m (Re(p) / sin theta) |W_pp(theta)|^2,     F_s(theta) = m (Re(s) / sin theta) |W_ps(theta)|^2
```

satisfy exact energy conservation **`|R(theta)|^2 + F_p(theta) + F_s(theta) = 1` to `< 1e-13`** across `(0, pi/2)` (above P
critical, between P and SV critical where `F_p = 0` and SV carries `1 - |R|^2`, and below SV critical where `|R| = 1`),
and collapse smoothly (`|W_ps| -> 0`, `W_pp ->` fluid `T_p`) as `c_t -> 0`.

---

## 38. Singularity-free planar-triangle Kirchhoff (`PO`) integral, 30-bit Morton `MeshBVH` shadows & 2/3-bounce ray-tube `SBR` (D-301) [CONFIRMED Lavia Eq. 1; VIA SECONDARY Gordon 1975, Ling-Chou-Lee 1989, Knott Eqs. 6.26/6.32, Möller-Trumbore, Lauterbach; OURS symmetric `sinc` + Taylor, heap `MeshBVH` & scalar acoustic `SBR`]

Code: `python/gpusonar/sim/mesh_targets.py` (`triangle_phase_integral`, `TriangleMesh`, `MeshBVH`, `MeshShape`),
`python/gpusonar/sim/scene.py` (`type: mesh`, `cast_shadow`), `python/gpusonar/sim/simulator.py`. Tests:
`tests/python/test_mesh_kirchhoff_sbr.py`.

**Limits and approximations first.**
- **High-frequency Kirchhoff tangent-plane regime:** 1-bounce `PO` and exit-aperture `SBR` assume `k L >> 1` on lit rigid
  facets (`hat(n) . hat(u)_inc < 0` and `hat(n) . hat(u)_scat > 0`), neglecting edge-diffraction Keller/UTD fringes, creeping
  waves, and elastic shell resonances (`targets.py` carries separate analytic sphere/cylinder primitives).
- **Collimated plane-wave SBR tubes:** `sbr_bounces >= 2` traces parallel ray tubes seeded at lit facet centroids along the
  incident sonar-to-target unit vector `hat(d)_inc` and places multi-bounce virtual scatterers along `-hat(d)_inc` at half
  the accumulated bounce path length `x_c + (L_bounce / 2) hat(d)_inc`, which is exact in the far field (`R >> D^2 / lambda`)
  and approximate in the deep Fresnel zone.
- **Hard geometric seabed shadow (`cast_shadow: true`):** `MeshBVH.any_hit` zeros point-cloud seabed scatterers whose centroid
  ray from the sonar intersects the target mesh (`t in (eps, R - eps)`), omitting knife-edge Fresnel diffraction into the
  penumbra (`~sqrt(lambda r_shadow)`).

### 38.1 Singularity-free planar-triangle phase integral (`triangle_phase_integral`)

Under Lavia, Gonzalez & Blanc (2018) eq. `(1)` (`arXiv:1805.06945v2`, `confirmed`) conjugated to `exp(+i omega t)`
(`FLAT_PHASE = +1j`), the bistatic Kirchhoff scattering amplitude of a lit rigid triangle `Delta` with outward unit normal
`hat(n)`, area `A`, centroid `x_c`, and momentum-transfer wavevector `q = k (hat(u)_scat - hat(u)_inc)` (`q = -2 k hat(d)` in
monostatic backscatter, where `hat(d)` points from sonar to facet) is:

```
f_Delta(hat(u)_inc, hat(u)_scat) = (+i / (4 pi)) (q . hat(n)) I_Delta(q),
I_Delta(q) = integral_Delta exp(+i q . (x - x_c)) dS
```

(The code, `mesh_targets.py` `amp = FLAT_PHASE * reflection * (k / (2 pi)) * obliquity * integral` with
`obliquity = (n . (s + r)) / 2` and `q = k (s + r)`, is the same thing: `(k / 2 pi) (n . (s + r)) / 2 = (q . n) / (4 pi)`. These notes
printed an extra factor `1/2`, `[q . hat(n) / 2]`, before 2026-12-03, which contradicts `|f| = A / lambda` below; the code was
right.)

Direct evaluation of Gordon's (1975, *IEEE Trans. Antennas Propag.* AP-23, `via secondary`; the issue and page numbers printed
here before, `23(5), 690–694`, were not checked against the journal and are `unconfirmed`) contour formula divides by edge
projections `q . (v_a - v_b)` and suffers catastrophic `0 / 0` cancellation whenever `q` is normal to the facet (`q_tan -> 0`,
broadside specular flash) or perpendicular to any single edge (`phi_a -> phi_b`). Writing vertex phases relative to the
centroid `phi_m = q . (v_m - x_c)` (`m in {0, 1, 2}`, `phi_0 + phi_1 + phi_2 = 0`), mapping `Delta` onto the reference simplex
`u >= 0, v >= 0, u + v <= 1`, and pairing edges symmetrically with unnormalised `sinc_u(z) = sin(z) / z` (`ours`):

1. **Exact closed-form branch (`max(|phi_0 - phi_2|, |phi_1 - phi_2|) > 10^-2`):** when `|phi_1 - phi_0| > 10^-3`, define
   for `m in {0, 1}`:
   ```
   E_m = exp[+i (phi_m + phi_2) / 2] sinc_u[(phi_m - phi_2) / 2],
   I_Delta(q) = 2 A i (E_1 - E_0) / (phi_1 - phi_0)
   ```
   By cyclic permutation of `(v_0, v_1, v_2)` so the two best-separated vertex phases occupy slots `(0, 1)` when one pair
   degenerates (`|phi_1 - phi_0| <= 10^-3`), the remaining denominator has magnitude `>= (3 / 2) |phi_max| > 1.5e-2` and never
   cancels.
2. **Broadside Taylor branch (`max(|phi_0 - phi_2|, |phi_1 - phi_2|) <= 10^-2`):** using `phi_0 + phi_1 + phi_2 = 0`, the
   exact simplex moments give (`ours`, truncation error `< |phi|^5 / 720 < 1.4e-13`; corrected 2026-12-03: the quartic term is
   `S_4 / 720`, equal to the code's `S_2^2 / 1440` because `S_4 = S_2^2 / 2` when the phases sum to zero; these notes printed
   `S_4 / 1440` before, `tests/python/test_primer_numbers.py` holds the coefficient):
   ```
   S_2 = phi_0^2 + phi_1^2 + phi_2^2,     S_3 = phi_0^3 + phi_1^3 + phi_2^3 = 3 phi_0 phi_1 phi_2,     S_4 = phi_0^4 + phi_1^4 + phi_2^4
   I_Delta(q) / A = (1 - S_2 / 24 + S_4 / 720) + i (-S_3 / 180)
   ```
   At broadside (`q_tan = 0`), `I_Delta = A` and `|f_Delta| = A / lambda` (`|f| = a b / lambda` on a two-triangle `a x b`
   rectangular plate). Across random oblique, single-edge-degenerate, and near-broadside wavevectors, `triangle_phase_integral`
   agrees with high-order 2-D barycentric quadrature to `< 1e-12` relative error.

### 38.2 30-bit Morton `MeshBVH` & 2/3-bounce collimated ray-tube `SBR`

- **30-bit Morton LBVH (`MeshBVH`):** quantises triangle centroids inside the mesh AABB onto `[0, 1023]^3`, interleaves three
  10-bit coordinates into a 30-bit Morton code (`_expand_bits_10`, `Lauterbach et al. 2009` `via secondary`), sorts triangles
  along the space-filling Z-curve, and builds a contiguous binary heap of parent/leaf AABBs (`ours`). Vectorised wavefront
  traversal + Möller & Trumbore (1997, `via secondary`) ray-triangle tests match brute-force intersection on `1,000 / 1,000`
  random rays (`0` hit/miss mismatches, `< 1e-12` hit-distance difference).
- **2- and 3-bounce ray-tube `SBR` (`sbr_bounces >= 2`):** following Ling, Chou & Lee (1989, `via secondary`) adapted to
  rigid scalar acoustics (`R = +1` boundary condition, `ours`), each lit triangle `j` (`-hat(d)_inc . hat(n)_j > 0`) launches
  `S^2` (`sbr_subdiv^2`) sub-tubes of projected cross-sectional area `A_tube = A_j (-hat(d)_inc . hat(n)_j) / S^2` and
  effective side `w_eff = sqrt(A_tube)`. Specular reflection (`hat(d)' = hat(d) - 2 (hat(d) . hat(n)) hat(n)`) advances each
  tube to the closest hit in `MeshBVH` up to `M <= sbr_bounces` bounces, accumulating internal path `L_int`. Exiting at hit
  point `p_last` after `m >= 2` bounces (`hat(n)_last . (-hat(d)_inc) > 0`), the exit Kirchhoff aperture contributes:
  ```
  f_tube = (+i / (2 lambda)) A_tube [1 + (-hat(d)_inc) . (-hat(d)_last)] sinc_u(|q_perp| w_eff / 2)
           exp[+i k (p_last - x_c) . (-hat(d)_inc)]
  ```
  at virtual range offset `L_bounce = L_int + (p_1 - x_c) . hat(d)_inc + (p_last - x_c) . hat(d)_inc` (compensating for the
  two-way echo synthesiser's `exp(-i 2 k r_v)` delay). Verified in `test_mesh_kirchhoff_sbr.py`: at `45°` azimuth on a `90°`
  `a x b` dihedral (`q_perp = 0`, `hat(d)_last = -hat(d)_inc`), `sum A_tube = sqrt(2) a b` reproduces Knott, Shaeffer & Tuley
  eq. `(6.26)` **`|f| = sqrt(2) a b / lambda`** (`+29.0 dB` over single-bounce PO); at `(45°, acos(sqrt(2/3)))` bore-axis on
  a `90°` square trihedral (`m = 3`), it reproduces eq. `(6.32)` within `< 1.5 dB` (`+25 dB` over PO).

---

## 39. `TEOS-10` 75-term specific-volume sound speed, `WOA23`/`GEBCO`/`CRUST1.0` feeds & smooth `cast_anchor_local` live CTD blending (D-299, `sonar-mhu8`) [75-term polynomial: Roquet et al. 2015, coefficients transcribed from the GSW documentation and held to GSW's check values (OURS check); Saunders 1981 & CRUST1.0 CONFIRMED; VIA SECONDARY Hamilton 1980 & UNESCO 1983; OURS adiabatic CT quadrature & `cast_anchor_local` blending]

Code: `python/gpusonar/environment_feeds.py`, `python/gpusonar/environment.py`, `tools/fetch_environment.py`,
`configs/sediments.yaml` (`crust1_oceanic_basalt`, `crust1_continental_basement`). Tests:
`tests/python/test_environment_feeds.py`.

**Limits and operational guards first.**
- **Practical-to-Absolute Salinity approximation when geographic `delta S_A` atlas is absent:** without McDougall et al.
  (2012)'s global silicate/nitrate anomaly grid, `absolute_salinity_from_sp` applies the standard IAPSO Reference-Composition
  scale `S_A = (35.16504 / 35) S_P` (`confirmed` TEOS-10 Reference Salinity, neglecting `<= 0.025 g/kg` abyssal North Pacific
  `delta S_A`, `< 0.03 m/s` sound-speed shift).
- **In-situ `t` (`ITS-90`) -> Conservative Temperature `Theta` conversion (`conservative_temperature_from_t`):** integrates
  Maxwell's adiabatic lapse `-(partial v_75 / partial Theta)_{S_A, p}` by 8-point Gauss-Legendre quadrature (`ours`) onto the
  UNESCO 1983 (`Gill 1982` App. 3, `via secondary`) zero-pressure enthalpy divided by `c_p^0 = 3991.86795711963 J/(kg K)`
  (`confirmed` TEOS-10 constant), matching full Gibbs `gsw_CT_from_t` within `4e-4 deg C` (`< 2e-3 m/s` in `c`; when `Theta`
  and `S_A` are given directly, `sound_speed_teos10_poly_sa_ct` matches GSW to **`6.8e-13 m/s`**).
- **CTD cast staleness & distance refusal:** `load_ctd_cast` refuses or flags `stale=True` whenever Haversine distance exceeds
  `max_distance_km` (`default 100.0 km`) or `|t_obs - t_ref|` exceeds `max_days` (`default 7.0 d`), so `resolve_ssp_ladder`
  falls back cleanly along `cast -> forecast -> woa23`.

### 39.1 Saunders (1981) depth-pressure & `TEOS-10` 75-term specific-volume sound speed

1. **Latitude-aware depth-pressure conversion (`Saunders 1981`, *J. Phys. Oceanogr.* 11, 573–574, `confirmed`):** for
   `z >= 0` (m, positive down) and latitude `phi`:
   ```
   c_1(phi) = (5.92 + 5.25 sin^2 phi) x 10^-3,     c_2 = 2.21 x 10^-6 dbar^-1
   z(p) = (1 - c_1) p - c_2 p^2   <=>   p(z) = [(1 - c_1) - sqrt((1 - c_1)^2 - 4 c_2 z)] / (2 c_2)
   ```
2. **75-term polynomial `v_75(S_A, Theta, p)` (`Roquet et al. 2015`, *Ocean Modelling* 90, 29–43, whose expression GSW implements):**
   Attribution corrected 2026-12-03: these notes credited the 75-term polynomial to the *TEOS-10 Manual* (IOC, SCOR & IAPSO
   2010) App. K, Table K.1 as `confirmed`. The 75-term expression is Roquet et al. (2015); the 2010 Manual predates it. The code's
   comment says the coefficients were read from a GSW `specvol` document's "Table K.1"; whether a later revision of the Manual
   carries the 75 coefficients in its App. K was not checked here (`unconfirmed`). The paper itself was not opened (`via secondary`
   through GSW). With reduced coordinates
   `s = sqrt((S_A + 24) / S_Au)` (`S_Au = 40 x 35.16504 / 35 g/kg`), `tau = Theta / 40 deg C`, `pi = p / 10^4 dbar`:
   ```
   v_75(S_A, Theta, p) = sum_{(i, j, k)} v_{i,j,k} s^i tau^j pi^k     [m^3 / kg]
   ```
   Because `Theta` and `S_A` are exact material invariants of an adiabatic, isohaline acoustic compression, isentropic
   compressibility is `kappa_s = -(1 / v) (partial v / partial P)_{S_A, Theta}` with `P = 10^4 p_dbar = 10^8 pi` (Pa), giving:
   ```
   (partial v_75 / partial P)_{S_A, Theta} = 10^-8 (partial v_75 / partial pi)_{S_A, Theta},
   c(S_A, Theta, p) = v_75 / sqrt(-(partial v_75 / partial P)_{S_A, Theta})
                    = 10^4 v_75 / sqrt(-(partial v_75 / partial pi)_{S_A, Theta})     [m / s]
   ```
   Checked on all 6 official TEOS-10 / GSW Table K.1 verification vectors (`S_A in {0, 30, 35} g/kg`, `Theta in {0, 20} deg C`,
   `p in {0, 1000, 5000} dbar`): maximum absolute discrepancy **`6.8e-13 m/s`**. Those check values are GSW's own output of the
   same 75-term polynomial, so this confirms our transcription and arithmetic (`ours`), not the polynomial's accuracy against
   the full TEOS-10 Gibbs function, which was not tested here.

### 39.2 Smooth `cast_anchor_local` live AUV dive CTD blending (`sonar-mhu8`)

When an AUV dives over a partial depth interval `[z_min, z_max]` (`z_max < H_water`) while recording hull CTD sound speeds,
splicing the cast raw onto a background `WOA23` or forecast profile `c_bg(z)` creates step discontinuities at `z_min` and
`z_max`, introducing spurious vertical refraction gradients `dc/dz` and false acoustic ducts in `raytrace.cpp` and `Bellhop`.
`blend_live_cast_into_profile(background, cast_depths_m, cast_speeds_m_s, decay_m=75.0)` (`ours`, extending `Q72` `D-276`
single-depth anchoring to finite cast intervals) computes the boundary anomalies
`Delta c_top = c_cast(z_min) - c_bg(z_min)` and `Delta c_bot = c_cast(z_max) - c_bg(z_max)` and forms:

```
              { c_bg(z) + Delta c_top exp(-(z_min - z) / L_z),     z < z_min
c_blend(z) =  { c_cast(z)   (bin-averaged + anomaly-interpolated), z_min <= z <= z_max
              { c_bg(z) + Delta c_bot exp(-(z - z_max) / L_z),     z > z_max
```

with `L_z = decay_m`. Continuity at both dive boundaries (`c_blend(z_min^-) = c_cast(z_min)`, `c_blend(z_max^+) = c_cast(z_max)`)
is exact, the anomaly relaxes monotonically to `c_bg(z)` at abyssal depths `z >> z_max + L_z`, and `method` is recorded as
`"cast_anchor_local"`.

---

## 40. Analog front-end filter dispersion (`Butterworth` / `Chebyshev-I` / `Bessel`), Flank `4–6 kHz` HFM RC sensitivity & quadrature I/Q IRR (D-301) [VIA SECONDARY Thomson 1949, Butterworth/Chebyshev prototypes & Razavi / Valkama IRR; OURS Flank HFM / 3-row Vernier RC sensitivity]

Code: `python/gpusonar/sim/receiver.py` (`apply_analog_filter`, `analog_filter_group_delay_s`,
`flank_hfm_filter_sensitivity`, `iq_image_rejection_db`, `apply_iq_impairments`). Tests:
`tests/python/test_receiver_analog_filter.py`.

**Limits and hardware context first.**
- **Default is ideal flat passband:** `receive.analog_filter` and `receive.impairments` are opt-in (`None` by default so
  existing scenarios are bit-identical). They quantify hardware sensitivity ahead of physical Flank board bench tests (`Q2,
  Q3, Q4, Q74`: the PMM6081 capture board specifies `10–100 kHz`, whereas the long-range flank array operates an octave lower
  at **`4–6 kHz`**).
- **Linear time-invariant SOS + static memoryless I/Q:** `apply_analog_filter` synthesises bilinear-warped digital SOS stages
  (`scipy.signal.butter`, `cheby1`, `bessel` after `Thomson 1949`, `via secondary`); `apply_iq_impairments` models frequency-independent
  gain/phase mismatch (`frequency-selective I/Q skew` is not modelled).

### 40.1 Group-delay dispersion & Flank `4–6 kHz` HFM / 3-row Vernier RC-tolerance sensitivity

A causal analog filter `H_c(i 2 pi f) = |H_c(f)| exp(+i psi(f))` introduces frequency-dependent group delay:

```
tau_g(f) = -(1 / (2 pi)) d psi(f) / d f
```

evaluated via `scipy.signal.sosfreqz` phase derivatives (`analog_filter_group_delay_s`). On Flank's `2 s`, `4–6 kHz` HFM sweep
(`f_c = 5 kHz`, `B = 2 kHz`), an aggressive AC-coupling / pre-select high-pass corner near `f_hp ~ 3.5–4.0 kHz` (if present on
a `10–100 kHz`-rated front end) acts in two ways (`flank_hfm_filter_sensitivity`, `ours`):

1. **Amplitude droop & matched-filter range walk:** `|H_c(4 kHz)| < |H_c(6 kHz)|` attenuates the early `4 kHz` portion of the
   `2 s` sweep (`droop_4khz_db`), while non-constant `tau_g(f)` across `4–6 kHz` shifts and broadens the uncompensated matched-filter
   peak (`peak_loss_db`, `range_bias_m = (c / 2) Delta tau_peak`; Bessel `norm="delay"` minimizes `max |tau_g(f) - tau_g(f_c)|`
   compared with Chebyshev-I ripple).
2. **Board-to-board RC component tolerance on 3-row Vernier elevation:** passive RC tolerances `epsilon_RC = Delta(R C) / (R C)`
   shift board `r`'s cutoff to `f_c,r = f_c / (1 + epsilon_r)` (`channel_cutoff_scale`). Near cutoff, differential phase slope
   `Delta psi_r(f_0) approx (partial psi / partial ln f_c) epsilon_r` between the three 32-element rows at `z_r = [-0.75, -0.20,
   +0.75] m` (`L_z = 1.50 m` vertical aperture) biases the steered elevation angle by:
   ```
   Delta theta_elev approx (c / (2 pi f_0 L_z)) (psi_top(f_0) - psi_bot(f_0))
   ```
   At `R = 12 km`, even a `0.05 deg` inter-board phase-induced elevation bias shifts geometric depth `R sin(Delta theta)` by
   `~10.5 m`, quantifying why row-to-row phase calibration (`calibrate.py`) must run in the `4–6 kHz` operating band if the
   board's input corner lies above `~1 kHz`.

### 40.2 Quadrature I/Q gain/phase imbalance & image-rejection ratio (`IRR`)

Let relative I/Q linear amplitude ratio be `g = 10^(Delta G_dB / 20)` (`iq_gain_imbalance_db`) and quadrature phase error be
`Delta phi` (`iq_phase_imbalance_deg`). Symmetrically splitting gain `(g_I, g_Q) = (sqrt(g), 1 / sqrt(g))` and phase `+-Delta phi / 2`
between the in-phase and quadrature branches yields the wide-sense linear baseband transformation (`Razavi` 2nd ed. §4.4 eq.
`4.35`; `Valkama, Renfors & Koivunen 2001`, "Advanced methods for I/Q imbalance compensation in communication receivers", `via secondary`;
the journal, volume and pages printed here before (*IEEE Trans. Circuits Syst. II* 48(10), 961–969) were not checked and are
`unconfirmed`; real-passband
analytic Hilbert lift `ours`):

```
z'(t) = [K_1 z(t) + K_2 conj(z(t))] exp(+i [phi_LO + phi_pn(t)]) + z_DC,
K_1 = (1 / 2) [g_I exp(+i Delta phi / 2) + g_Q exp(-i Delta phi / 2)],
K_2 = (1 / 2) [g_I exp(-i Delta phi / 2) - g_Q exp(+i Delta phi / 2)]
```

where `phi_pn(t)` is white Gaussian sample phase noise (`phase_noise_deg_rms`) and `phi_LO` is per-ping oscillator phase offset
(`lo_phase_error_deg_rms`). A pure complex tone `z(t) = exp(+i 2 pi f_m t)` produces desired tone `K_1` at `+f_m` and mirror
ghost `K_2` at `-f_m`, with exact image-rejection ratio (`iq_image_rejection_db`):

```
IRR = |K_1|^2 / |K_2|^2 = (1 + g^2 + 2 g cos(Delta phi)) / (1 + g^2 - 2 g cos(Delta phi)),
IRR_dB = 10 log10(IRR)
```

(`0.5 dB` gain + `3 deg` phase imbalance gives `IRR = 28.1 dB`, verified by FFT tone-to-image measurement to `< 0.05 dB` in
`test_receiver_analog_filter.py`).

---

## 41. `scooter.exe` `.grn` cylindrical Hankel wavenumber quadrature & `1/B` pulse-gated broadband wave-model transmission loss (`sonar-3k1`, `sonar-hpzg`) [VIA SECONDARY Jensen et al. 2011 Ch. 4 & Abraham 2019 §3.2.4.2; OURS `H_0^(2)` quadrature & multi-frequency LFM synthesis]

Code: `tools/build_oracles.sh`, `tests/python/test_wave_oracles.py` (`_run_scooter`, `_evaluate_scooter_grn`, and the gating
inside `test_pulse_gated_1_over_b_broadband_tl_vs_cw_with_scooter_and_pyram`; the helper names `read_scooter_grn`,
`scooter_tl_from_green` and `broadband_gated_tl_db` printed here before do not exist).

**Purpose and copyleft boundary.** Ray and image-source providers (`ImageSourceProvider`, `BellhopProvider`) neglect evanescent
tunneling and modal branch-cut interference unless checked against full-wave solutions of the Helmholtz equation. All Acoustics
Toolbox binaries (`Kraken/bounce.exe`, `Kraken/krakenc.exe` + `KrakenField/field.exe`, `Scooter/scooter.exe`) are `GPL-3.0` and
run strictly as **separate child processes** (`tools/build_oracles.sh`), communicating solely through temporary `.env`, `.brc`,
`.shd`, and `.grn` files (`docs/OPEN_SOURCE.md` Secs. 1, 3.6, 3.15).

### 41.1 Cylindrical outgoing Hankel transform of `scooter.exe` `.grn` spectra

`scooter.exe` solves the depth-separated boundary-value problem directly at discrete real horizontal wavenumbers `k_m` (`m = 1,
..., N_k`, spacing `Delta k`) shifted into the complex plane by stabilising attenuation `alpha_k = Atten >= 0` (`PlotType =
'green   '` in `ReadHeader` binary `.grn` layout), writing `G(z_r; k_c,m)` at `k_c,m = k_m + i alpha_k` (`Jensen, Kuperman,
Porter & Schmidt 2011`, *Computational Ocean Acoustics* 2nd ed., Ch. 4, `via secondary`). Under `scooter.exe`'s `exp(+i omega t)`
Fourier convention the outgoing cylindrical kernel is the **second-kind Hankel function**
`H_0^(2)(k_c r) ~ sqrt(2 / (pi k_c r)) exp(-i (k_c r - pi / 4))`. Corrected 2026-12-03: these notes said the wave "decays with
range when `Im(k_c) > 0`". It does not: with `k_c = k_r + i alpha_k`, `|exp(-i k_c r)| = exp(+alpha_k r)`, so each term on the
shifted line GROWS with range. The offset `alpha_k` only moves the integration line off the real axis (away from the poles of
`G`); by Cauchy's theorem the line integral equals the real-axis one as long as no pole lies between them, so no compensating
factor is applied (`_evaluate_scooter_grn`, `ours`; the agreement with KRAKENC below is the evidence that none lies between):

```
p(r, z_r) = (1 / 2) integral G(z_r; k_c) k_c H_0^(2)(k_c r) d k_r     (along k_c = k_r + i alpha_k)
         approx (1 / 2) sum_{m=1}^{N_k} w_m G(z_r; k_c,m) k_c,m H_0^(2)(k_c,m r),
TL_dB(r, z_r) = -20 log10 |p(r, z_r)|          (unit source at 1 m)
```

with trapezoidal weights `w_m` (the local `Delta k_r`). What `test_scooter_and_krakenc_leaky_shear_waveguide_matches_ray_models`
checks (corrected 2026-12-03; these notes described a free-field `500 Hz` and a sand-over-rock `1 kHz` case that the tests do
not run): a `100 m` Pekeris waveguide over an elastic basement at `150 Hz`, `z_s = 30 m`, `z_r = 65 m`, `300–1950 m`, with
15-point range-windowed TL. Over chalk (`c_s = 1050 < c_w < c_p = 2400 m/s`) `scooter.exe` and `krakenc.exe` + `field.exe` agree
within `0.5 dB` everywhere (median `< 0.15 dB`), real-axis `kraken.exe` is more than `20 dB` off (it misses the leaky modes), and
`ImageSourceProvider` and Bellhop with the elastic bottom are within a `0.5 dB` median of `scooter.exe`. Over hard rock
(`c_s = 2100`, `c_p = 4200 m/s`) `scooter.exe` and `krakenc.exe` agree within `0.5 dB`.

### 41.2 `1/B` pulse-gated broadband transmission loss (`Abraham 2019` §3.2.4.2)

Narrowband CW transmission loss swings by many dB wherever direct, surface, and seabed arrivals cross in phase, masking subtle
amplitude errors or exaggerating benign phase differences. Following Abraham (2019, *Underwater Acoustic Signal Processing*,
Springer, §3.2.4.2, `via secondary`), a broadband sonar of bandwidth `B` resolves arrivals separated by more than `1 / B`. The
test (`test_pulse_gated_1_over_b_broadband_tl_vs_cw_with_scooter_and_pyram`, `ours`) synthesises the complex transfer function
`H(f_n)` of each oracle on `N_f = 51` frequencies over `200–450 Hz` (`B = 250 Hz`, `Delta f = 5 Hz`, alias period `200 ms`) with
Hann weights normalised to sum 1 (`W_n / sum W_n`) and forms the band-limited impulse response

```
h(t) = sum_n (W_n / sum_m W_m) H(f_n) exp(+i 2 pi f_n t)
```

on a grid around the direct delay `tau_0`. Geometry: `150 m` of `1500 m/s` water over sand (`1700 m/s`, `1.9 g/cm^3`,
`0.5 dB/lambda`), `z_s = 60 m`, `z_r = 70 m`, `r = 250 m`; the surface image arrives `21.05 ms` after the direct path, more
than the Hann main lobe `2 / B = 8 ms`. What the test takes (corrected 2026-12-03: these notes defined `E_gate` as the gated
ENERGY and named a different case, `r = 500 m`, `1.8–2.2 kHz`, a `4.77 ms` direct-surface separation that is in fact a
`4.77 m` path difference, `3.18 ms`, and a `53.997 dB` image-source reference; none of that is in the test):

```
TL_gated,dB = -20 log10 ( max_{|t - tau_0| <= 1 / B} |h(t)| )        (the gated PEAK, not the gated energy)
```

compared with free-field spreading `20 log10 r_direct = 47.966 dB`. Measured (2026-12-03, this worktree, the test's own code):
`scooter.exe` `+0.0077 dB`, `PyRAM` 1.3.0 `+0.0098 dB`, the two `0.0022 dB` apart, against the `< 0.1 dB` gate. The test also
checks that the full-record energy exceeds the gated energy by more than `2 dB` (the multipaths are there) and that the CW TL
across the band swings by more than `10 dB`.

## 42. Steerable-elevation 3-D forward-looking sonar & slant-to-ground range projection (`python/gpusonar/fls3d.py`, D-304, `sonar-m1r`)

**Sources and epistemic status.** Two-dimensional planar / separable array factor: Mills & Little (1953, *Aust. J. Phys.* 6, 272–278, `via secondary`), Urick (1983, *Principles of Underwater Sound* 3rd ed., Ch. 3, `via secondary`), and Lurton (2010, *An Introduction to Underwater Acoustics* 2nd ed., Ch. 8, `via secondary`). Broadband FFT sub-aperture vertical steering, 3-point log-parabolic elevation disambiguation, and 1-row slant-to-ground projection (`sonar-m1r`, `D-169`): `ours` (`docs/FLS_3D_DESIGN.md`).

### 42.1 1-row FLS slant-range bias (`sonar-m1r`) and 3-D elevation disambiguation

A single-row horizontal FLS measures slant range `R = sqrt(r_h^2 + Delta z^2)` (`Delta z = z_target - z_sonar` in NED `z`-down), placing echoes radially at `R` instead of horizontal ground range `r_h = sqrt(max(R^2 - Delta z^2, 0))` with positive bias:

```
Delta R_bias = R - r_h = R - sqrt(R^2 - Delta z^2) approx Delta z^2 / (2 R)
```

(`+0.4707 m` at `R = 400 m, Delta z = 19.4 m`; `+2.0204 m` at `R = 100 m, Delta z = 20.0 m`, `D-169`). On a multi-row 2-D array (`fls_330k_3d`, `16 x 64 = 1024` elements, `d_y = d_z = 2.20 mm < lambda_c / 2 = 2.273 mm`), `image_fls3d` backprojects across elevation slices `phi_k` (`phi > 0` downward), refines the peak elevation `phi_hat(az, R)` by 3-point log-parabolic interpolation, and recovers both vertical depth `z_hat = z_sonar + R sin(phi_hat)` (`"surface"`, `"midwater"`, `"seabed"`) and unbiased ground range `r_h = R cos(phi_hat)` (`<= 0.062 m` depth error and `<= 0.012 m` ground-range error on an exact co-bearing `R = 45.000 m` vertical triad, `test_fls3d.py`). For live `1 x N` compatibility, `steer_vertical_subaperture` coherently delays and sums `active_rows <= M` rows in fast-time frequency (`exp(+i 2 pi f_total tau_m(phi_0))`) with rectangular, Hann, Gaussian, or Dolph-Chebyshev shading to steer vertically and vary effective VFOV (`6.3 deg` to `26.6 deg` FWHM, `> 28 dB` rejection at `15 deg` off-plane).

## 43. Merchant-ship cavitation spectra, `DEMON` blade-rate modulation & C++ streaming passive synthesis (`python/gpusonar/sim/sources.py`, `libs/sim/src/passive_stream.cpp`, D-305)

**Sources and epistemic status.** Deep-water merchant-ship ensemble baseline spectrum: Wales & Heitmeyer (2002, *J. Acoust. Soc. Am.* 111(3), 1211–1231, `via secondary`). Speed and vessel-length scaling `60 log10(V / V_ref) + 20 log10(L / L_ref)`: corrected 2026-12-03, these notes credited the form to Ross (1976, *Mechanics of Underwater Noise*) and Urick (1983, Ch. 10), `via secondary`. That form (speed to the sixth power, length squared, relative to a reference ship) is the one of the RANDI ambient-noise model (Breeding, Pflug, Bradley, Walrod and McBride, *Research Ambient Noise Directionality (RANDI) 3.1 Physics Description*, NRL, 1996): `via secondary`, from a search result summarising a later paper that states the RANDI speed and length dependence as V^6 and L^2; the NRL report itself could not be opened (HTTP 403), so its reference speed and length were not read and are `unconfirmed`; they need not equal the `12 kn` and `100 m` used here. Whether Ross (1976) prints this form is `unconfirmed` (not opened). The reference length `L_ref = 100 m` in the code is ours. High-frequency power-law continuation above `1.2 kHz`, propeller blade-passage `DEMON` envelope normalisation, and OpenMP retarded-time streaming synthesis: `ours`.

### 43.1 Wales–Heitmeyer + RANDI-form speed/length scaling (code name `ross_cavitation_offset_db`) and `DEMON` envelope

For radiated frequency `f` (Hz), vessel speed `V` (kts), and length `L` (m) relative to `(V_ref = 12 kts, L_ref = 100 m)`:

```
S_WH(f) = 230.0 - 10 log10(f^3.594) + 10 log10((1 + (f / 340.0)^2)^0.917)   [dB re 1 uPa^2/Hz @ 1 m],
S_ship(f; V, L) = S_WH(f) + 60 log10(V / V_ref) + 20 log10(L / L_ref) + Delta SL_0
```

giving `+18.0618 dB` per speed doubling (`60 log10 2`) and asymptotic high-frequency roll-off `-17.60 dB/decade` (`-5.30 dB/octave`). At retarded emission time `u(t)` solving `|P(u) - R(t)| = c (t - u)` (`TR 0702` eq. 63, `confirmed`), broadband cavitation noise `w_cav(u)` is modulated by the non-negative shaft/blade-passage envelope (`f_shaft = RPM / 60`, `f_blade = N_blades f_shaft`):

```
E_raw(u) = max(0, 1 + a_shaft cos(2 pi f_shaft u + psi_0) + sum_{h=1}^H m_h cos(2 pi h f_blade u + psi_h)),
E(u) = E_raw(u) / sqrt(<E_raw^2>_T)
```

preserving total broadband radiated power to `< 0.15 dB` while imparting Doppler-shifted `f_shaft` and `h f_blade` lines in the `DEMON` envelope spectrum (`tonal.cpp`). `sonar::sim::synthesize_passive_stream` and `synthesize_passive_tones` parallelise knot-interpolated retarded-time synthesis across receive channels in C++20/OpenMP (`2.084e-10` relative RMS parity vs NumPy, `6.04x` single-thread speedup on 96 channels, `test_passive_ship_signature.py`).

## 44. Multi-target `JPDA` association & sub-band grating-lobe veto (`libs/live/src/{tracker,chain}.cpp`, `python/gpusonar/{detect,live}.py`, `sonar-tlc`, `sonar-68e`)

**Sources and epistemic status.** Joint Probabilistic Data Association (`JPDA`): Fortmann, Bar-Shalom & Scheffe (1983, *IEEE J. Ocean. Eng.* OE-8(3), 173–184, `via secondary`) and Bar-Shalom, Willett & Tian (2011, *Tracking and Data Fusion*, `via secondary`). Uniform-line spatial aliasing: Urick (1983, Ch. 3) & Van Trees (2002, *Optimum Array Processing* Ch. 2, `confirmed`). Large-component Sinkhorn marginal fallback (`K > 8`), SNR-scaled bearing sigma, and pulse-compressed sub-band grating-lobe ratio veto: `ours`.

### 44.1 `JPDA` Gaussian-mixture update and SNR-adaptive bearing uncertainty (`sonar-tlc`)

When `tracker.association = "jpda"` (opt-in), tracks and gated detections (`d_{tj}^2 < g^2`) are partitioned into connected bipartite components. Components with `K <= 8` tracks evaluate exact joint events `Theta` by bitmask dynamic programming (`O(D K 2^K)`) with weights `prod_{j(t)=0} (1 - P_D) prod_{j(t)>0} (P_D / lambda_c) N(nu_{t,j(t)}; 0, S_{t,j(t)})`; components with `K > 8` run 20 deterministic Sinkhorn/SPA iterations in `O(K D)`. Marginal weights `beta_{t0}, ..., beta_{tm}` drive the moment-matched Kalman state and spread-of-innovations covariance update:

```
nu_tilde_t = sum_{j=1}^m beta_{tj} nu_{tj},    x_{t|t} = x_{t|t-1} + K_t nu_tilde_t,
P_{t|t} = beta_{t0} P_{t|t-1} + (1 - beta_{t0}) P_t^c + K_t (sum_{j=1}^m beta_{tj} nu_{tj} nu_{tj}^T - nu_tilde_t nu_tilde_t^T) K_t^T
```

With `bearing_sigma_snr = true`, `sigma_theta(det) = max(0.25 sigma_0, sigma_0 / sqrt(max(SNR_lin / 10, 0.25)))`. On a 12-arrival-per-ping crossing-target multipath benchmark, track RMS error drops **`4.666 -> 1.739 m` (`-62.7 %`)** with `0` track swaps (`test_jpda_and_grating_veto.py`).

### 44.2 Sub-band consistency veto for `6 kHz` spatial-aliasing grating lobes (`sonar-68e`)

On a stave of pitch `d = 0.15 m` (`0.60 lambda` at `6 kHz`) or `0.18 m`, a strong target at `theta_true` produces a spatial-aliasing grating lobe at `sin(theta_g(f)) = sin(theta_true) -/+ c / (f d)`, which disperses across bearing with frequency `f` and vanishes below `f_alias = c / (d (1 + |sin theta_true|))`, whereas a physical broadband target at `theta_det` stays phase-stationary across the entire sweep `[f_min, f_max]`. When `grating_veto.enabled = true` (opt-in), a short Hann-windowed range-gate FFT around each candidate detection's `centroid_range` steers the compressed channel spectra `X(f_k)` to `theta_det` and compares lower-half (`P_lo`) vs upper-half (`P_hi`) sub-band beam power: detections with `10 log10((P_lo + eps) / (P_hi + eps)) < min_ratio_db` (`-8.0 dB` default) are vetoed as grating lobes (`5 -> 0` false grating-lobe detections beyond `-42 deg` while preserving `5/5` real `+50 deg` targets on both `0.15 m` `4–6 kHz` HFM and `0.18 m` `2–6 kHz` LFM staves).

## 45. Per-bearing 2.5-D ocean fronts, Garrett–Munk internal waves & aerated ship bubble wakes (`python/gpusonar/sim/{ocean_fronts,wakes}.py`, `sonar-pup`, D-308)

**Sources and epistemic status.** Range-dependent N×2-D frontal ray sections: Jensen et al. (2011, Chs. 1 & 3, `via secondary`). Internal-wave sound-speed perturbations: Garrett & Munk (1972, 1975), Munk & Zachariasen (1976), and Colosi & Brown (1998, *J. Acoust. Soc. Am.* 103(4), 2232–2235, `via secondary`; compact WKB modal synthesis `ours`). Ship microbubble wakes & resonant bubble extinction/scattering: Hall (1989, *J. Acoust. Soc. Am.* 86(3), 1103–1117, `via secondary`), Trevorrow, Vagle & Farmer (1994, *J. Acoust. Soc. Am.* 95(4), 1922–1930, `via secondary`), Medwin & Clay (1998, *Fundamentals of Acoustical Oceanography* Ch. 8, `via secondary`), and Urick (1983, Ch. 8 §8.11, `via secondary`).

### 45.1 `OceanFront` and `InternalWaveField` per-bearing `.ssp` sections (`sonar-pup`)

`OceanFront` transitions smoothly across horizontal `(north, east)` coordinates `x_h` via `w(x_h) = 0.5 (1 + tanh(((x_h - x_0) . n_hat) / L_f))`, and `InternalWaveField` superposes deterministic WKB vertical displacement modes `sin(pi j z_hat(z))` weighted by `(j^2 + j_*^2)^(-1)` (`j_* = 3`) and `sqrt(N(z) / N_0) (dc/dz)_pot` (`delta c === 0` at `gm_strength = 0`). `RangeAzimuthOcean` evaluates `c(r, z; psi)` along quantized azimuth sectors `psi` and routes each bearing's quadrilateral `.ssp` table (`SSP Opt 'Q'`) through `BellhopProvider.along_profile` for both eigenrays and `reverb_relief` (`+6.207 ms` travel-time shift and `7.547 dB` reverberation shift across a NE front while unperturbed bearings remain within `< 0.045 dB`, `test_wakes_and_fronts.py`).

### 45.2 `ShipWake` microbubble backscatter & two-way wake-curtain attenuation (D-308)

Behind a vessel moving at speed `V_s`, wake width grows with age `tau = x_aft / V_s` as `W(tau) = W_0 (1 + tau / tau_s)^0.28`, depth shoals by buoyant rise `H(tau) = H_0 exp(-tau / (3 tau_e))`, and local air void fraction decays as `U(tau, y_perp, z) = U_0 exp(-tau / tau_e) exp(-2 y_perp^2 / W(tau)^2) exp(-z / H(tau))` (`Trevorrow et al. 1994`). Integrating Medwin & Clay's resonant bubble scattering and extinction cross sections (`a_r(f, z) = sqrt(3 gamma P_0 (1 + 0.1 z) / rho_w) / (2 pi f)`, `19.08 um` at `170 kHz` surface) over `n(a) propto a^(-3.5)` normalised to `U` yields both 3-D volumetric wake scatterers (`s_v`) and excess bubble extinction `alpha_b(f, r)` (dB/m). When `cast_curtain = true`, 24-point Gauss–Legendre quadrature over each ray's OBB-clipped chord through the plume attenuates targets behind the crossing wake (`60.57 dB` two-way shadowing on `fls_170k_ship_wake_curtain` vs `0.000000 dB` on unobstructed bearings).


## 46. A profile's provenance and the depth sigma: why 14 m/s of error read as 2.5 m/s, the cap, the full tilt, a cast's reach, and the own-ship check (`libs/live/src/environment.cpp`, `sonar-gjtk`) [OURS]

**Limits first.** (1) The climatological spread the face builds now carry (6 / 7 / 7 / 7 / 4 m/s at 0 / 50 / 200 / 600 /
1000 m) is ours and unconfirmed: chosen so that two sigma cover the difference between the illustrative climatology and the
isovelocity 1500 m/s water the depth sweep simulates (10 / 9 / 8 / 14 / 8 m/s at the knots), not read from an atlas; a site's
spread comes from WOA `t_sd` x |dc/dT| (`environment_feeds.py`). (2) The profile's error is still one shape, a tilt about the
vehicle; the error of a real profile has more shapes, and the full-tilt term below is a bound only for that shape. (3) A
cast's reach is one length and one blend (exponential correlation, the distance taken as the vehicle's from the cast plus the
path, an upper bound), and its far value is the climatological spread, which over-states how far a fresh cast's water
departs from the water a few kilometres away. (4) The own-ship check sees one point. (5) The multipath-timing stage takes the
widened sigma and the cap through its rays but not the full tilt (linear only). Decided by measurement: with the own-ship
reading (the climatology anchored) it was honest or withheld on every ping of the sweep; without it, it stated the ship 4 m
deep at 3 km as 238.3 +- 15.3 m, so through a climatology that is not anchored this ping it gives no depth
(`multipath_reason: profile_unanchored`). Every number here is ours: the ray code (`core.ray_depth_arcs`, `core.live_profile_depth_sigma`) with
the true elevation and no noise, or the depth sweep (`tools/depth_range_sweep.py`), as named.

**The rule (unchanged).** The depth sigma of a ray traced back through a profile is the sensitivity of the depth to the
profile's error taken as one tilt about the vehicle, `e(z) = sgn(z - z0) min(sigma(z), g_s |z - z0|)` (`tilted_profiles`, `libs/live/include/sonar/live/environment.hpp`): half the difference of the depths through `c +- e/20`, times twenty.

**Why 14 m/s of error read as 2.5 m/s and 40 m of sigma against 84 to 255 m of error** (the deployed sweep of 2026-12-03, a
ship 4 m deep seen from 225 m in isovelocity water; chain: 88.3 +- 40.7, 124.7 +- 54.5, 258.8 +- 38.4 m at 1.7 / 2 / 3 km):

1. *No own-ship reading reached the chain.* The sweep's records did not carry `sound_speed_measured`, so `anchor_local` never
   engaged and the rays went through the raw climatology, 1491.6 m/s at 225 m against the water's 1500. The ray code alone
   reproduces the chain: 92.0 / 126.7 / 259.5 m. Anchored (the vehicle measures 1500 m/s, as it does), the same ray code gives
   47.5 / 63.5 / 127.9 m: half the error. The sweep now gives the records the sensor's reading (`--no-svs` leaves it out).
2. *The claim was a cast's accuracy, not the climatology's spread.* The anchored profile is wrong by up to 10 m/s above the
   vehicle and 14 m/s at 600 m; it claimed 1.5 to 2.5 m/s. The sigma is linear in the claim. Given the true error as its sigma
   (`sigma(z) = |c_profile(z) - 1500|`), the same rule gives 42.9 / 55.1 / 92.5 m against errors of 43.5 / 59.5 / 123.9 m: the
   propagation is right where the bending is linear; the input was 4 to 6 times too small.
3. *Two propagation defects show once the input is right.*
   - The cap `g_s |z - z0|` (0.05 /s) assumes the profile follows the prior's mean line. The climatology's thermocline is
     -0.113 /s below 50 m (-0.092 /s after anchoring at 225 m): where water and profile differ in gradient by more than the
     prior's 0.05 /s the error grows faster than the cap allows. Bound: the water obeys `|c_w(z) - c_w(z0) - g0 (z - z0)| <= g_s |z
     - z0|` (the prior), the profile departs from that line by at most `G |z - z0|`, `G = max_k |dc_k/dz - g0|` over its knots,
     so the error relative to the vehicle is at most `(g_s + G) |z - z0|`. With a provenance the cap is `g_s + G` (0.163 /s for
     the anchored climatology at 225 m).
   - At long range the bending is not linear in the error. 300 m deep at 12 km from 225 m: linear 259.5 m, error 1021.6 m;
     through the fully tilted profiles the depth moves 1110.7 m. With a provenance the sigma is the larger of the linear
     sensitivity and the full tilt's departure, `max(s_lin, max_{+-} |z(c +- e) - z(c)|)`.

With the climatological spread, the cap and the full tilt (anchored, 14 geometries at 1.7 to 12 km, own depths 30, 50, 225 m,
targets 4 to 300 m): every error within 0.11 to 1.25 sigma (before: 3.0 to 13.5 sigma on the anchored geometries that were
dishonest); without the own-ship reading (unanchored) within 0.09 to 1.40 sigma.

**A measured cast's reach.** A cast holds where it was taken. Bending at path distance x moves the depth at range R by `(R -
x)` times it (the back trace integrates curvature twice), so the cast's correlation with the error along a path is the
`(R - x)`-weighted mean of `exp(-d(x) / L)`, `d(x) = d_v + x` (`d_v` the vehicle's distance from the cast; `d(x)` an upper bound):

    rho = (2 / R^2) int_0^R (R - x) exp(-(d_v + x) / L) dx = exp(-d_v / L) [2 / a - 2 (1 - e^-a) / a^2],  a = R / L,

and the sigma at each knot is `sqrt(rho^2 sigma_cast^2 + (1 - rho^2) sigma_far^2)` (the blend the vertical anchor already
uses), `sigma_far` the climatological spread (anchored at the vehicle the same way). With L = 10 km (ours, unconfirmed: between
internal-wave and mesoscale scales) and the cast at the vehicle, rho = 0.952 at 1.5 km and 0.696 at 12 km. Measured on Bellhop
pings in the water the profile describes (150 m target, vehicle at 225 m; `tools/depth_range_sweep.py --cast-growth`), the
refraction sigma without growth / cast at the vehicle / cast 10 km away: 18.1 / 28.7 / 69.0 m at 1.7 km, 248 / 439 / 702 m at
5 km; both engines equal. At 12 km that water puts the target in the profile's shadow (no direct path from 225 m): nothing to
judge.

**The own-ship check.** The misfit `m = c_measured - c_profile(z0)` against `s_m = hypot(sigma(z0), sigma_sensor)`: beyond
`k1 = 3` (ours) the profile is flagged (`profile.svs_check: widened`) and its sigma taken as at least `|m|` at every depth
before anchoring, so the sensor's accuracy holds at the vehicle and `|m|` beyond the anchor's reach; beyond `k2 = 6` (ours) the
profile is not used that ping (`fallback`: the gradient prior). What one point catches and what it cannot, in the sweep's
isovelocity water: at 225 m the sensor reads 1500 against the profile's 1491.6 m/s, 8.4 m/s, 1.2 spreads of the climatology
(consistent) and 5.7 sigma of a cast's claim (widened); at 30 m, 1500 against 1509.4 m/s, 9.4 m/s, 1.4 spreads, 4.1 sigma of a
cast. It catches a profile that is wrong where the vehicle is by more than it claims. It cannot see the profile's error
elsewhere: the 14 m/s at 600 m is invisible from 225 m, and a misfit of zero says nothing about the thermocline below.

## 47. Curved paths through a depth-only profile for FLS and SAS: the `refracted` tier (`python/gpusonar/sim/refraction.py`, `sonar-xp9i` phase 1) [OURS]

![Rays bending in the thermocline of fls_120k_thermocline (a fan drawn by Snell stepping for the picture; the tier solves in closed form)](simulation_setup/refracted_rays.png)

How the tier fits into a ping (sources, the two legs, the apparent positions): [`SIMULATION_SETUP.md`](SIMULATION_SETUP.md)
section 3. What it lacks before it could replace Bellhop: [`SYSTEM_SUMMARY.md`](SYSTEM_SUMMARY.md) section 1.

What is worse or uncertain first. Phase 2 (2026-12-04) ported the tier to the C++ engine (libs/sim refraction.cpp, equal
to the NumPy one to 3.3e-16 s), corrected its caustic phase (47.10) and added the imaging correction (47.9); what
follows of phase 1 stands except where 47.9 and 47.10 say otherwise.
Amplitude at a caustic is clipped (10 times spherical) rather than computed by a uniform asymptotic or beam method,
and only an odd number of caustic passages is detected for the phase. Two roots closer together than one cell of the
launch-angle fan (0.5 mrad) are missed: near a fold caustic, where the clip applies anyway. Absorption along the arc
uses the site's one temperature unless a temperature profile is given (the environment has none). Walls, sloping beds,
the `sediment` tier (buried targets) and water that changes with range are not carried over to curved paths.

**47.1 One layer (ours, derived here).** c(z) = c_a + g (z - z_a). A ray keeps p = cos(a) / c (Snell's law; standard ray
theory, stated in any underwater-acoustics text; not read in a source here, so `ours` as derived). With s = sin(a),
dz = tan(a) dx and ds = dz / s, and dc = g dz:

    x = int p c / s dz = (s_a - s_b) / (p g)                          (the arc)
    t = int dz / (c s) = (1/g) ln( c_b (1 + s_a) / (c_a (1 + s_b)) )   (int dc / (c sqrt(1 - p^2 c^2)) = -arcsech(p c))
    l = int dz / s     = (asin(p c_b) - asin(p c_a)) / (p g)

All three divide by g. With s_a - s_b = p^2 (c_b^2 - c_a^2) / (s_a + s_b) and c_b - c_a = g dz they become the forms of
the module docstring, which hold at g = 0 (dz cot a, dz / (c sin a), dz / sin a) and lose no digits as g -> 0
(`test_layer_terms_straight_limit_and_textbook_forms`: the textbook forms to 1e-9 at |g| = 0.1 / s, the straight line
to 2e-16). The time through a turning point is the same expression with s_b = 0; it equals the fan code's
(atanh(s_a) - atanh(s_b)) / g (python/gpusonar/raytrace.py) since atanh(s) = ln((1 + s) / (p c)).

**47.2 Oracles in closed form (ours).** In c = c0 + g z rays are circles of radius 1 / (p |g|) centred on the depth where
c = 0; travel time is the hyperbolic distance of the Poincare half-plane (metric |g| ds / c), so between two points a
straight distance rho apart t = acosh(1 + g^2 rho^2 / (2 c_1 c_2)) / |g|; a ray launched at a turns where c = c_s / cos(a),
a horizontal sin(a) / (p g) away. Two isovelocity layers: the direct path is the least-time path through the interface
(Fermat), found by brute force over the crossing point.

**47.3 Precision (ours, measured).** sin(a) is carried as s^2 = sin^2(a_s) - p^2 (c - c_s)(c + c_s): from 1 - p^2 c^2 it
loses every digit below a ~ 1e-8 rad (a point at nearly the sonar's depth far away). At a turning point s is set to 0:
recovered from the computed turning depth it is ~1e-8, a 1e-5 relative error in x at a = 1e-3 rad. The direct family's
distance is the leg between its two depths, never the difference of two legs from the channel's top (each ~ dz / a, 6e9 m
at a = 4e-9 rad: 6e-7 m of rounding, 4e-10 s). A field point within 1 um of the source's depth is moved 1 um off it for
the direct family only (its distance is 0 at every angle but the horizontal in isovelocity water). Result: delays equal
the image-source tier's to 1.1e-12 s, amplitudes to 5e-6 (the central difference for dX/da), directions to 1e-8.

**47.4 Families and roots (ours).** A ray launched at z_s oscillates between its channel's ends (turning depths, else the
surface and the bed). A path is (first direction, m contacts with the ends, alternating); its horizontal distance at the
field depth is a sum of whole legs and two partial ones. Roots are bracketed on a fixed fan of launch-angle magnitudes
(1e-14 rad to vertical, 0.5 mrad steps in 2 mrad to 1.4 rad) and closed by the Illinois method on the closed form to
1e-11 of the range. The clipped distance is continuous across the angle at which a ray turns exactly at the point's
depth, so a fan cell with one end in the family is kept and its root checked after closing (without this, a band of
ranges near the turning depth had no path: metres wide in the thermocline). Contacts at a boundary count as bounces
(the image-source tier's order: `max_order` or its energy rule), at a turning depth as turns (`max_turns`, 2).

**47.5 Amplitude (ours, derived).** Power in the tube cos(a_s) da_s dphi crosses r dphi |dX/da_s| |sin a_r| da_s at the
field point; with I = p^2 / (rho c),

    |A|^2 = (c_r / c_s) cos(a_s) / (R |dX/da_s| |sin a_r|)          (isovelocity: 1 / slant^2)

the rule of python/gpusonar/raytrace.py (which writes it with dz / da at fixed range). The tube's signed width
dX/da_s sin(a_r) (sign of each contact undone) is negative on every caustic-free path; positive means one caustic was
passed, and the ray then carries +j: the -pi/2 per caustic of ray theory (the KMAH index; `unconfirmed`: not read in a
source here), conjugated into the suite's exp(+i omega t) convention (D-272). Phase 2: "each contact" was wrong for
turning points, and the phase is now compared with Bellhop's (47.10).

**47.6 Boundaries (ours).** Each surface and bottom contact takes the grazing angle of the curved ray where it meets the
boundary, arccos(p c) there (the same at every contact of one ray in a depth-only profile). The surface coefficient and
the bottom models are the image-source tier's own functions, unchanged (`rayleigh_reflection`, `layered_reflection`; the
sediment's table speed is taken as a ratio to the water at the bed). Time spreading (rough boundaries, bubble loss)
takes these angles (`EigenraySet.surface_grazing`, `bottom_grazing`); reverberation, the Lambert pairing and the scene's
seabed scattering laws take theirs from the arrival direction at the boundary or patch (`apparent_sensor`).

**47.7 Absorption (ours).** The kernel applies alpha(f) c t with alpha at the site's water. The provider multiplies by
10^(-(sum_layers alpha_layer l_layer - alpha_kernel c t) / 20) at the band centre, alpha_layer by the same model at the
layer's mid-depth (and temperature, with `temperature_profile`). In isovelocity water that is the depth term alone:
0.02 dB on the thermocline twin's paths at 120 kHz with Francois-Garrison (`test_isovelocity_record_equals_the_image_source_tiers`).

**47.8 What the measurement found** is in docs/tasks/FLS_REFRACTION.md section "Measurement" and
docs/tasks/fls_refraction_measurement.json (simulated, illustrative profile: ours).

**47.9 The imaging correction (phase 2; ours, designed and measured here).** What is worse or uncertain first. The
correction uses one path per leg: the earliest one with no surface or bottom contact (direct, or turning in the
profile). Where that path stops existing (a shadow zone) or jumps (it ends on a boundary and becomes a bounce path, or
its family changes), the pixels within one table cell get nothing from that leg: 0.8 % of random points in the FLS
window, 0.7 % in the SAS window (measured). A line-array FLS measures no depth, so the correction is given one per
pixel (`image_depth`): it is right only for targets at that depth. Not in the Metal kernel (refused there). Since
`sonar-cto5` (2026-12-04): in the Metal kernel too, in double-single arithmetic (written and host-checked, never run on
Apple hardware; bound and checks in `docs/METAL.md`), with CUDA graphs on CUDA; and an FLS that measures elevation
(`fls3d.image_fls3d`) needs no `image_depth` (`docs/tasks/FLS_REFRACTION.md`, "An FLS that measures elevation").

Design. Solving each leg per pixel and per element in the kernel would put an iterative root solve with logarithms and
arctangents in double into the innermost loop: slow on GPUs with slow float64, and not writable in the Metal kernel's
double-single arithmetic. The host builds instead, per sensor depth z_s (each distinct depth its own table when there
are at most 16, else nodes 0.02 m apart, linear between), over point depth z (0.05 m) and horizontal range R (0.25 m):

    excess(R, z) = t(R, z) - hypot(R, z - z_s) / c_ref        dsin(R, z) = sin(a_launch) - (z - z_s) / hypot(R, z - z_s)

with t from libs/sim refraction.cpp (the solver of 47.4, one row of depth at a time sharing its fan). The kernel
(`BpProfileTable`) computes hypot / c_ref in double exactly as before, adds the bilinear excess (float tables, double
weights), and splits the two-way sum into sample index, fraction and carrier phase in double (D-06 unchanged). The
receive leg's direction at the array centre is rebuilt from the curved launch sine, its length from the speed there
times the travel time, and each element's differential delay is D-06's float32 form on that apparent vector with the
speed at the array: right to first order in the element offset (the slowness vector at the array), the curvature term
straight (an error of order |d|^2 g / c per metre of path, below the interpolation error here). The beam pre-tests are
widened by the largest bend of a launch direction in the tables (0.18 rad for an FLS image 26-59 m deep, 0.79 rad for
the whole column from 24 m: the culling then keeps nearly everything).

Error bound (measured against the exact solve, 3000 random points per window; tests/python/test_recon_profile.py).
Bilinear error is about (dR^2 |d2e/dR2| + dz^2 |d2e/dz2|) / 8 where the excess is smooth; at a kink or jump it is of
the jump's size, so nodes whose second difference exceeds 4e-8 s are dropped (the `jump_tol`). One way, FLS (sonar 24 m,
5-300 m): median 3.7e-11 s, 99th percentile 3.8e-9 s, worst 5.0e-9 s (0.21 degree at 120 kHz); SAS (sonar 10 m,
5-60 m): 2.3e-11, 1.7e-9, 4.1e-9 s. Before the jump test the worst was 1.4e-7 s (6.3 degrees) at 0.25 m and still
7.7e-8 s at 0.1 m: refining the grid does not remove a jump. Linear interpolation over 0.25 m of sensor depth erred by
2.2e-7 s (the FLS transmitter is 0.1 m below the array), hence a table per depth. End to end, the kernel's two-way
delays (`debug_delays`) against the exact solve per element: median 4.6e-10 s, worst 9.1e-9 s over 1184 element-point
pairs (0.39 degree at 120 kHz; D-06's budget is 1 degree, 2.3e-8 s). The isovelocity tables are zero to 6.5e-13 s but
for the row at the sensor's own depth (6.7e-10 s: 47.3's 1 um move).

**47.10 The caustic phase against Bellhop (phase 2).** Phase 1's rule undid the sign flip of the tube width at every
contact, turning points included. That was wrong: at a turning point the horizontal derivative and the arrival sine
change sign together, so nothing is to be undone; only a boundary reflection mirrors the tube. Phase 1's rule marked
every path that turns in a constant gradient (circles from a point form no caustic in the water) as having passed one
and gave it +j. Against Bellhop at 12 kHz (its Gaussian beams; arrivals matched by surface bounces and delay within
5 us): in a constant-gradient duct all 105 arrivals' phases now agree within 20 degrees; in the scenes' thermocline 70
of 71 (the three with +j among them; one differs by 90 degrees); in a deep channel with up to six turns over 0.5-6 km,
161 of 293, the rest by 90 or 180 degrees: paths through more than one caustic, which a 0/1 index cannot count. Status:
the +j for one passage `confirmed` against Bellhop on these cases (a program, not a source text); more than one
passage not handled. The fix moves the phase 1 records of every path that turns in the profile (`refracted` tier
only; no shipped default).

**47.11 A bed that is not level (`sonar-mrjd`; `python/gpusonar/sim/refraction_bed.py`, `libs/sim/src/refraction_bed.cpp`;
ours, derived here).** What is NOT carried first: the out-of-plane turn of a reflection from a bed that slopes across the
bearing (N x 2-D, as the `eigenray` tier; `sim/bathymetry.py` `out_of_plane_turn` gives its size); the spreading across
the plane is the cylindrical one about the source (R), so over a plane slope the amplitude differs from the 3-D image's
1 / D' by sqrt(D' cos(a_s) / R) (measured up to 5 % at 30 m over a 5 % slope, 0.15 % at 400 m); diffraction into the
shadow of relief; horizontal refraction.

Within a layer of gradient g, from a point (z_a, S_a) on a ray (S the signed sine of the grazing angle, down positive,
C = sqrt(1 - S^2)), the ray equations dx/ds = C, dz/ds = S, Snell's p = C / c give d(theta)/ds = -p g, so
dS/dx = -p g and S(D) = S_a - p g D is linear in the horizontal distance D. Integrating dz/dx = S / C:
z(D) - z_a = (C(D) - C_a) / (p g) = D (S_a + S(D)) / (C_a + C(D)), the last form multiplying through by
(C + C_a) / (C + C_a) and using C^2 - C_a^2 = S_a^2 - S^2; it is exact, stable as g -> 0 (z = z_a + D tan(theta_a)) and
passes through a turning point (S through 0). On a bed segment h(x) = h_k + m (x - r_k), G(D) = h - z has
G'' = p g / C^3: convex, concave or linear, so its one extremum (S = m / sqrt(1 + m^2), D* = (S_a - S*) / (p g)) splits
the segment into monotone pieces and the first crossing is bracketed exactly (none falls between samples). The
reflection about the segment (direction angle theta, bed angle beta = atan(m)) is theta' = 2 beta - theta, with the
local grazing angle theta - beta entering the bottom's reflection coefficient; the next leg keeps p' = cos(theta') / c
at the contact. Delay, arc length and absorption of each leg are the depth closed forms of 47.1 from the leg's start to
its contact. Amplitude is 47.5's tube with dX/da by central difference on the family over the bed. Checked: a plane
slope in isovelocity equals the image construction (mirror in the sloping plane) in delay to 1.8e-15 s, arrival sine
1.4e-15, amplitude 6.6e-11 relative against sqrt(cos a_s / (R D')); a slope of 0 equals the flat tier to the root
tolerance; over a thermocline on a 3 % slope our own eigenray tracer (`own_rays`) agrees in delay within 3.7e-8 s
(`tests/python/test_refraction_bed.py`). Status: ours (the geometry); the reflection law is the standard specular one.

## 48. The HFM re-seed interval of the echo kernel: the stepping error (`libs/sim/include/sonar/sim/synth_kernel.hpp`, `synth_metal.metal`, `sonar-td8u`) [OURS]

**48.1 What the kernel does.** For each (path, channel) the kernel evaluates the carrier phase c(n) (cycles) of sample
n exactly at n0, n0 + 1 and n0 + 2, and steps the phasor between: z[n+1] = z[n] r[n], r[n+1] = r[n] q, with
z[n0] = e^{2 pi i c0}, r[n0] = e^{2 pi i (c1 - c0)}, q = e^{2 pi i (c2 - 2 c1 + c0)}. Every `block` samples it starts
again from exact values. For CW, LFM and Gaussian pulses the phase is quadratic in n and the recurrence is exact
(`block` 16). For HFM it is logarithmic; `block` was 4 (D-283 to D-335) and is now `SynthParams::hfm_reseed_interval`:
1, 2, 4, 8 or 16, default per backend (`sim::hfm_reseed_default`): 8 on host and CUDA, 4 on Metal (the owner,
2026-12-04: "yes 8 for cpu and cuda, metal stays at 4"; Metal steps in float32, 48.5).

**48.2 The error.** Expand the phase about n0 with D1, D2, D3 its first three differences per sample. The recurrence
puts at step k the phase c0 + k (c1 - c0) + k (k - 1) / 2 (c2 - 2 c1 + c0); with c1 - c0 = D1 + D2 / 2 + D3 / 6 and
c2 - 2 c1 + c0 = D2 + D3, that is c0 + k D1 + k^2 D2 / 2 + D3 (k / 6 + k (k - 1) / 2), against the true
c0 + k D1 + k^2 D2 / 2 + k^3 D3 / 6. The difference is

    e(k) = D3 k (k - 1) (k - 2) / 6 cycles,      largest at k = B - 1: D3 (B - 1)(B - 2)(B - 3) / 6,

zero for k = 0, 1, 2 (the three exact points), 1 D3 at B = 4, 35 D3 at 8, 455 D3 at 16. Over a block the rms of
k (k - 1) (k - 2) / 6 is 0.5 (B = 4), 14.8 (8) and 180.8 (16). For a hyperbolic sweep 1/f(u) = 1/f0 + k u with
k = (1/f1 - 1/f0) / T, the phase's third derivative is 2 k^2 f^3, so D3 = 2 k^2 f^3 (du/dt)^3 / fs^3 at the sample
rate fs (du/dt = 1 + 2 v / c with Doppler; the curvature of u(t) adds 3 phi'' u' u'', below 1e-5 of D3 at 12 km). The
mixer's phase of a baseband receiver is linear in n and adds nothing. The phasor error is 2 pi e(k) rad, relative.

**48.3 The 12 km sweep** (4-6 kHz, 2 s, D-256; the 12 km scenes' baseband at 8 kHz): k = -4.17e-5 s/s, D3 = 1.46e-9
cycles at 6 kHz. Largest error 9.2e-9 rad at B = 4, 3.2e-7 at 8, 4.2e-6 at 16; rms over the sweep 2.7e-9, 8.0e-8 and
9.8e-7. The standalone study of D-330 measured relative rms differences of 1.3e-7 (8) and 8.8e-7 (16): 16 agrees with
9.8e-7; 8 sits on the float32 rounding of the stored samples (2^-24 = 6e-8 relative a sample, in both records). At the
boards' 102.4 kHz D3 is 2100 times smaller and 16 is 2.0e-9 rad. Ours.

**48.4 Measured in the kernel** (host, one 12 km path, `Synth.HfmReseedIntervalStaysInsideTheThirdDerivativeBound`,
against interval 1, the phase evaluated at every sample): largest |x - x1| / peak 9.1e-8 (4), 3.6e-7 (8), 3.9e-6 (16);
the bound 2 pi D3_max (B-1)(B-2)(B-3) / 6 (1.01)^3 + 2^-23 is 1.3e-7, 4.5e-7 and 4.4e-6. The bound is the derivation,
not fitted: 16 reaches 0.88 of it. Through the simulator on four hydrophones of the long-range array at 12 km
(`tests/python/test_hfm_reseed.py`; against interval 4): 2.3e-7 (8) and 2.6e-6 (16) of the peak, relative rms 7.5e-8
and 8.9e-7, at 8 kHz baseband; at 102.4 kHz real both are at the float32 floor (7.2e-8). Records through the simulator and the chain: `docs/RESULTS.md`, "HFM re-seed
interval".

**48.5 Metal.** The Metal kernel holds z, r, q in float32 (the phase points in double-single). Its own rounding
then grows along a block: c1 - c0 rounded to float32 (up to 2^-25 cycles) is carried k steps, the rounding of r's
products about k^2 / 2 times 2^-24. Emulated in NumPy float32 over the top quarter of the 12 km sweep
(`test_metal_float32_hfm_stepping_error_at_each_interval`; ours): largest phasor error against exact 7.3e-7, 9.7e-7 and
5.0e-6 rad at 4, 8 and 16 samples (8 kHz baseband), and 7.7e-7, 1.1e-6 and 3.4e-6 rad at the boards' 102.4 kHz, where
the stepping itself is 2e-9: on Metal, 16 costs float32 rounding of a few 1e-6 whatever the rate, and 4 already carries
7e-7 (host and CUDA step in double: 9.1e-8 at 4, the stored float's rounding). Not run on Apple hardware.

## 49. The detector's null on noise that is not white across the band: the cell mean's looks and the hull's draws (`libs/live/src/detector.cpp` `map_cell_looks`, `plan_detector`; `cfar.noise_model: map`, opt-in; `sonar-cl0q`) [OURS]

**Limits first.** (1) Everything here is ours and simulated: the simulator's noise field (the Wenz spectrum, the coherence
between hydrophones it draws, its boundary reverberation) and the live chain's map; no recorded noise. (2) The fix's cell-mean
correction is a moment match: one number a ping (the variance of a cell over its background) chooses how far the replica's
correlation is stretched, and the tail of the stretched model is then trusted far beyond where the number was measured (the
cell-mean test runs at about 6e-9 a test). On the deep scene's maps the stretched model still under-reads the measured tail by
1.3, 1.8 and 2.4 times at 1e-3, 1e-4 and 1e-5 a cell (8 pings, 0.6 million cells), where on white noise it is 1.1, 1.3 and 0.7.
(3) The hull's draws (every sample of the window) are a count, not a derivation of the order statistic of correlated block
maxima; they match the measured tail of the hull statistic on white noise at 1e-2 and 1e-3 a window (within 1.3 times),
and on the deep scene's noise the model with m = 400 still under-reads it 1.4 and 2.2 times at 1e-2 and 1e-3. (4) The single-sample test
is not moved; on the deep scene's maps its tail runs 1.2 to 1.6 times its model at 1e-3 to 1e-5 a sample (8 pings). (5) The
per-ping measurement needs cells with a whole training window and no echo within it; a map with fewer than 100 of them is
planned as before (the replica's numbers).

**What was wrong.** The multiscale detector (Sec. 29.3, D-93, D-134) sets each test's threshold from the statistic's null
distribution and the number of independent tests. The null of a cell mean is a weighted sum of exponentials whose weights
are the eigenvalues of the correlation matrix of the cell's samples; the plan takes that correlation from the replica's
autocorrelation, which is the correlation of WHITE noise after compression. The noise a beam holds is not white across the
band: the ambient spectrum falls across 4 to 6 kHz (the Wenz shape the simulator draws) and the beam's rejection of isotropic
noise grows with frequency (its directivity), so the beam's noise spectrum is tilted across the band and its correlation
reaches further along range than the replica's. A cell mean then holds fewer independent looks than planned and its tail is
heavier. Measured on the deployed chain's own map of the deep scene's target-free pings (`flank_face_3x32`, sea state 3,
three rows added; 2 pings a variant, the same seeds, the scene changed one thing at a time with the simulator's own keys;
equivalent looks of a cell mean over its background, three rows; the replica's plan: 16.65):

| Noise field | Spectrum | Coherence between hydrophones | Boundary reverberation | Cell-mean looks (3 rows) | Single-sample looks (3) | Cell-mean tail / model at 1e-4 a cell |
| --- | --- | --- | --- | --- | --- | --- |
| white | flat | independent | none | 15.87 | 3.000 | 1.0 |
| Wenz shape only | Wenz | independent | none | 14.63 | 2.984 | 1.4 |
| coherence only | flat | isotropic | none | 15.02 | 2.967 | 1.7 |
| both | Wenz | isotropic | none | 13.81 | 2.964 | 2.6 |
| the scene | Wenz | isotropic | Chapman-Harris surface | 13.34 | 2.950 | 8.8 |

(`gpusonar` simulator `receiver.ambient_noise.spectrum: flat` and `coherence: independent`, `reverberation: []`;
2 pings, about 0.14 million cells a variant: the tails at 1e-4 rest on 14 to 130 cells.) The white figure itself is 5 %
under the replica's (15.87 against 16.65): D-134's measured constants absorb that for white noise. The spectrum and the
coherence each take about one and a half looks; together about two and a half; the reverberation adds little to the looks
and something to the extreme tail (Sec. 49's GPU counts say how much at the operating point).

**The cell mean, corrected.** For a ping, measure the equivalent looks of one row's cell mean on the map itself:
L = mean^2 / variance of r = cell / background over the cells whose training window is whole and holds no echo (no cell
with r >= 4 within guard + train cells either side, itself included: an echo raises its neighbours' background and would
read as variance), divided by the rows. When L is fewer than the replica's looks L0, take the replica's correlation
stretched along range, r_s(d) = r(d step / s), with s the stretch at which a cell's weights (`mean_power_weights`) hold L
looks (bisection on s in [1, 16]; the looks fall as s grows), and plan the cell-mean test, the hull's sub-blocks and the
training looks with it. The stretch is a narrower effective band; it keeps the replica's spectral shape. Never relaxed:
L >= L0 leaves the plan as it was. On the deep scene's maps (8 pings) L = 4.59 a row, s = 1.24, and the cell-mean
threshold rises from 4.94 to 5.34 dB (L = 4.6); the measured tail over the stretched model is then 1.28, 1.79 and 2.43 at
1e-3, 1e-4, 1e-5 a cell, against 2.83, 5.01 and 9.19 over the replica's (white noise: 1.07, 1.27, 0.69 against 1.42,
1.80, 1.39). On synthetic compressed noise with the replica's spectrum tilted by about 6 dB across the band
(`tests/python/test_noise_model.py`): 2.19 and 3.09 times what was asked at 1e-3 and 1e-4 with the replica's weights,
1.22 and 1.38 with the measured looks (4.94 a row against 5.54); on the untilted noise both 1.03 and 1.18.

**The hull's draws.** The hull scale tests the mean of the K = 5 strongest of M = 51 sub-blocks' strongest samples over a
background outside the span (D-288). Its plan models that as the mean of the K largest of m independent Gamma(rows) draws
with m = M x (one sub-block's variance-equivalent looks) = 51 x 5.55 = 283. A sub-block's strongest sample is a maximum, and
the number of independent ways a maximum of a band-limited field reaches a high level grows with the level (Rice; Sec. 29.3:
the single-sample test's count grows as u): at the levels the hull's threshold sits (each of the five near 4.9 times the
mean, u = 3 x 4.9 = 15) the single sample's measured law gives 0.192 x 15 = 2.9 maxima a range resolution and beam, more
than the 1.04 a resolution the variance-equivalent looks give. Measured, on the deep scene's maps (8 pings, 0.48 million
windows), the m that makes the model's tail the measured one is about 400 on white noise (m = 400: 1.3 times at 1e-2 and
1e-3 a window) and between 400 and 600 on the scene's noise (m = 400: 1.4 and 2.2 times; m = 600: 0.5 and 0.2); m = 283
gives 3.3 to 4.7 times what was asked on white noise and 3.4 to 5.9 times on the scene's. The correction counts every
map sample of the window as a draw, m = M x block cells x samples per cell = 51 x 1 x 8 = 408: the hull threshold rises
from 6.88 to 7.00 dB on this map. On synthetic white compressed noise (`test_noise_model.py`) the replica's m runs 2.9 and
2.4 times what was asked at 1e-2 and 1e-3 a window, m = 408 0.83 and 0.61.

**The budget arithmetic for the deployed map** (`flank_face_3x32` and `_ss5` at the deep scene's window, 11.3 to 12.7 km;
the deployed chain: bearings -60 to 60 degrees every 0.5, three rows added, 2 m cells of 8 samples, hull on). The record's map
is 699 cells x 241 bearings, 28.7 independent beams (the sector's width in sin(bearing) over a beamwidth, plus one). The
budget 1e-3 a ping is shared by three tests, 3.3e-4 each. As the code computes it today (replica):
the single sample 559 636 tests (0.192 x 28.7 x 1398 m / 0.375 m x u, u = 3 x 9.08) at 5.96e-10 each, threshold 9.58 dB;
the cell mean 58 796 tests at 5.67e-9, 4.94 dB, 5.54 looks a row; the hull 6 949 tests at 4.80e-8, 6.88 dB, 283 draws.
The look count is the map's own (the plan is made for the cells the record holds: 1.4 km gives 1.75 times the tests of the
0.8 km white-noise check, about 0.1 dB of threshold); the elevation settings do not change the detector's map (the rows'
powers are added either way) and the bearing span is in the beam count. What is wrong is the null of two of the three tests
on this noise, not the count: the cell mean's looks (5.54 planned, 4.4 to 4.6 measured) and the hull's draws (283 planned,
400 to 450 measured). With `noise_model: map` at the measured 4.6 looks: the cell mean 57 705 tests at 5.78e-9, 5.34 dB; the
hull 7 075 tests at 4.71e-8, 7.00 dB, 408 draws; the sample test unchanged.

**The hull test's own count, not measured until now.** D-288 gave the hull test the cell mean's search constant (0.598)
and growth law (sqrt(u) x hazard). Measured alone on the deployed face build's map at the deep scene's window, white noise on
every hydrophone at the scene's level, 350 pings (`tools/detector_search_factor.py`'s white pings through the Python chain's
map, the hull test alone at 3, 1, 0.3 and 0.1 a ping): with the replica's draws it ran 1.17, 1.41, 1.66 and 1.89 times what
was asked (1225, 493, 174 and 66 found), with every sample a draw 0.40, 0.44, 0.50 and 0.54 times (419, 155, 52, 19). Both
rise as the budget tightens, about 1.3 to 1.5 times a decade: the borrowed law counts too few tests at high thresholds, as
D-134 found for the three-row cell mean. Carried on that slope to the default share (3.3e-4 a ping, 2.5 decades further), the
replica's hull would run about five times its share on white noise and the sample-draw hull about once; on the deep scene's
noise the sample-draw hull ran 6.5 and 9 times its share (the GPU counts in `docs/tasks/AUDIT_MEASUREMENTS.md`, "The false
alarms at the deep site"). The rest of the hull's excess on this noise field is not explained here: the slow level
fluctuation that would compound five highlights was looked for and not found (the variance of 51-cell means over what
independent and adjacent-cell correlation give: 1.1e-4 on white noise, 0.8e-4 on the scene's, about 1 % in level either
way), and the cells' strongest samples on the scene's noise are drawn from fewer, not more, independent samples than on
white noise. What is left is the dependence between the window's highlights (adjacent cells correlate more on this noise,
0.070 against 0.045 at one cell) and the reverberation's own statistics; neither is modelled.

## 50. Environment construction in Python, ambient noise by component, decidecade bands and a ship's monopole source level (`python/gpusonar/{envbuild,ambient,metocean_feeds}.py`, `sonar-z5oc`) [OURS, with the sources named]

UNNUMBERED until it is made Sec. 48: the section range "Secs. 1-47" is cited in CLAUDE.md, AGENTS.md and docs/STATUS.md,
which this package may not edit (tests/python/test_both_options_docs.py holds the range). Its parts are cited below and
elsewhere as "Sec. 50.1" to "Sec. 50.6".

Clean-room against a public feature list only (`docs/tasks/ENVIRONMENT_NOISE_VIZ.md`; `docs/OPEN_SOURCE.md` Sec. 3.15
item 3). Nothing here moves a default: every path is opt-in, and the defaults are held bit for bit by tests.

### 50.1 One environment, built in Python

`envbuild.build` returns the mapping of `environment.FIELDS` (the YAML schema), checked by `environment.problems`; its
resolution equals the YAML file's field for field (`test_envbuild.py`, on three shipped environments, one with a
`base`). The hand-off functions call the scenario layer (`apply_to_scenario`), so a tier, Bellhop or a scenario gets
what the YAML path gives it. Sound speed from temperature and salinity by a named formula: Mackenzie (1981)
(`acoustics.sound_speed`), the TEOS-10 75-term polynomial (`environment_feeds`, via secondary, D-315) or Medwin (1975),

    V = 1449.2 + 4.6 T - 0.055 T^2 + 0.00029 T^3 + (1.34 - 0.01 T)(S - 35) + 0.016 z        (m/s; deg C, PSU, m)

as printed in Jackson and Richardson (2007) eq. (4.26), p. 121 (confirmed there; Medwin's paper not opened: via
secondary), stated within 1 m/s of Chen-Millero for 0-40 deg C, 0-40 PSU, 0-500 m. At 10 deg C, 35 PSU, 0 m it gives
1489.99 m/s (arithmetic) against Mackenzie's 1489.8. Interpolation of a profile: linear in c, linear in 1/c^2
(`n2linear`), PCHIP, natural cubic spline: Bellhop's TOPOPT(1:1) `C`, `N`, `P`, `S` (Acoustics Toolbox
`EnvironmentalFile.htm`, read); Bellhop is told the choice through `OceanEnvironment.ssp_interpolation` (default `C`, the
`.env` unchanged).

### 50.2 Surface shape and range-dependent bottoms for Bellhop

`OceanEnvironment.altimetry` [[range, height down]] writes the `.ati` file (`'L'`, N, range km, depth m; held flat beyond
its ends, as the `.bty`; depths 0 <= z < water depth, because the profile starts at 0 m: a mean-zero surface is shifted down by its
highest crest first, ours) and sets TOPOPT(5:5) to `~`; `geoacoustics_by_range` writes the long-format `.bty` `'LL'` with, after
range and depth, `cp cs rho ap as` per point (the order of the format page's example, which is the `.env` half-space
order). Both from `ATI_BTY_File.htm` and `EnvironmentalFile.htm` (read). A frozen wind sea cut along a line
(`envbuild.rough_surface`) is the `sea_surface` item's Pierson-Moskowitz wave trains (`sim/scene.py`) with spread 0:
its rms height is the sum of the train amplitudes squared over two, scaled to H_s / 4 when H_s is given; without it the
trains between 0.6 and 5 times the peak hold most, not all, of the PM variance (a test holds 15 %).

### 50.3 Ambient noise by component

The tree's Wenz fit (Coates 1990 via three open copies; `sim/noise.py`) has four terms, turbulence 17 - 30 log f,
shipping 40 + 20 (s - 0.5) + 26 log f - 60 log(f + 0.03), wind 50 + 7.5 w^0.5 + 20 log f - 40 log(f + 0.4), thermal
-15 + 20 log f (f in kHz). `ambient_spectrum_db(include=...)` sums any subset in power, plus `extra` spectra the caller
gives (a measured rain or shipping spectrum, the field of nearby ships `ship_noise_at_receiver`: source spectrum minus
20 log r and absorption). With everything and no extra it is `wenz_spectrum_db` itself. A rain law came later (sonar-z25q): Ma, Nystuen and Lien
(2005), read in the owner's copy, opt-in as `receiver.ambient_noise.rain_rate_mm_hr` (`sim/noise.py`;
`docs/references/rain_noise_ma_nystuen_lien_2005.md`).

### 50.4 Bands

Base-10 decidecades: centre 10^(n/10) Hz, edges at 10^(+-1/20) of the centre, bandwidth 0.2308 x centre (ours as the
definition is stated; IEC 61260-1 / ISO 18405 not read). Band level = 10 log10 of the integral of 10^(L(f)/10) over the
band (trapezoids on a logarithmic grid); the mean spectrum level of a band, the number a sonar equation's noise term
takes, is the band level minus 10 log10 of the bandwidth. Checked against a flat spectrum (L + 10 log10 B) and S = 1/f^2
(integral 1/a - 1/b).

### 50.5 A ship's monopole source level from a radiated-noise level

A radiated-noise level is the received level plus 20 log10 of the direct slant range: spherical spreading only. A
source a few metres under a pressure-release surface radiates with its surface image; in deep water, with no bottom
return, the field at a hydrophone relative to the direct path alone is lloyd.py's one-way factor (its derivation;
direct path plus surface image, the rough surface's coherent loss and scattered power kept),

    |H|^2 + S,   flat:  |H|^2 = 1 + m^2 - 2 m cos(k (R_s - R_d)),  m = R_d / R_s,

so the monopole source level is

    SL = RNL - 10 log10 < |H|^2 + S >,

the mean taken in power over the hydrophones and, optionally, over frequencies across the band (ours). Limits held by
tests: averaged over many wavelengths of path difference, < |H|^2 > -> 1 + m^2 (SL about 3 dB below RNL at long range);
at k z_s z_h / R << 1, |H|^2 -> (2 k z_s z_h / R_d)^2 (a dipole: SL far above RNL). ISO 17208-2 prescribes its own
nominal source depth, hydrophone depression angles and correction formulae; they were not read (paywalled; two open
papers stating them were outside this session's network), so here they are inputs, and a result labelled "ISO 17208-2"
needs the standard's own geometry and averaging checked by someone who has read it: `unconfirmed`.

### 50.6 Wind and wave feeds -> the suite's inputs

Wind (m/s at 10 m: Open-Meteo `wind_speed_10m`) -> `wind_speed_m_s`. NDBC's WSPD is at the anemometer height (not in
the file); no height correction is applied and the note says so. Significant wave height -> `rms_wave_height_m` =
H_s / 4 (the field's definition in `environment.FIELDS`; the same quarter as `acoustics.rms_wave_height`). Peak period
is not an input; it is reported with the wind of a fully developed sea peaking there, U = 0.877 g T_p / (2 pi) (the PM
peak of `sim/scene.py`; ours), so a swell-dominated sea shows. Sea state is not derived from H_s (the WMO table was not
read in a source). Medians over the asked window; a field nobody measured is left out, never defaulted.

## 51. Our own 2-D eigenray tracer for the `eigenray` tier, and the caustic count of the `refracted` tier (`python/gpusonar/sim/own_rays.py`, `libs/sim/src/own_rays.cpp`, `python/gpusonar/sim/refraction.py` `caustic_passages`; `sonar-1b94`) [OURS, with the sources named]

Clean room: no Bellhop, Bellhop3D or bellhopcxx source was read; Bellhop is a program the comparison runs.

**51.1 The rays.** In (r, z), z down, arclength s, slowness (xi, zeta) = (cos theta, sin theta) / c: dr/ds = c xi, dz/ds =
c zeta, dxi/ds = -c_r / c^2, dzeta/ds = -c_z / c^2, dtau/ds = 1 / c (JKPS ch. 3, via secondary). The medium is the one the
tier hands Bellhop: piecewise linear in depth on one grid; with a range-dependent field, linear in range between the
profiles (bilinear in a cell; the ends held). Fourth-order Runge-Kutta in s, |c (xi, zeta)| renormalised to 1 after
each step, the step at most min(50 m, box / 300) and shortened (straight-line reach, then Illinois on the step length
where the curved ray leaves first) so that every step ends on the edge of its cell: a profile depth, a profile range, a
bathymetry or altimetry point, the surface or the bed. Ours.

**51.2 Dynamic ray tracing.** dq/ds = c p, dp/ds = -(c_nn / c^2) q, q(0) = 0, p(0) = 1 / c_s (Cerveny 2001 ch. 4; Porter
and Bucker 1987: via secondary). With n = (-c zeta, c xi) the ray normal and H the Hessian of c, c_nn = n^T H n; inside a
bilinear cell c_rr = c_zz = 0, so c_nn = -2 c_rz c^2 xi zeta. Across an edge where c is continuous and its normal
derivative jumps by D (in the direction of the edge's normal nu), H holds D delta(nu) nu nu^T; integrating dp/ds through
the crossing, where ds = dnu / |t . nu| (t the unit tangent), gives (ours)

    Delta p = -(q / c^2) D (n . nu)^2 / |t . nu|      (a depth edge: D = c_z below - c_z above, (n . nu)^2 = (c xi)^2,
                                                        |t . nu| = |c zeta|; a range edge: D = c_r right - c_r left,
                                                        (n . nu)^2 = (c zeta)^2, |t . nu| = |c xi|).

A boundary reflection is the ray passing straight into the medium mirrored about the (straight) boundary segment: the
mirrored medium's normal derivative is the negative of the water's, so D = -2 g_nu (g_nu = grad c . nu_out, nu_out the
outward normal) and, keeping q continuous through the mirror (so that its sign changes are caustics only),

    p' = p + 2 q g_nu cos^2(g) / (c^2 sin g),          g the grazing angle against the segment.

At a flat surface over water whose speed rises with depth this focuses (p falls for q > 0): the surface duct's caustics.
Ours; it holds in isovelocity water trivially and is checked against the closed form of Sec. 47 in a two-layer profile
(`tests/python/test_own_rays.py`).

**51.3 Arrivals on the grid.** Each ray's first forward crossing of each receiver range is recorded (cubic Hermite in r
for z and tau, linear for the rest). Two neighbouring rays with the same surface and bottom bounce counts whose depths
there bracket a receiver depth give one arrival, at weight w = (z_r - z_i) / (z_{i+1} - z_i): delay (1 - w) t_i + w t_{i+1}
with t_i = tau_i + zeta_i dz + p_i / (2 q_i) (dz c xi_i)^2 (the paraxial travel time, Cerveny ch. 4: via secondary; the
second-order term cut the delay error against the closed form from 9.5e-7 to 2.5e-8 s at the 90th percentile, measured);
amplitude |A|^2 = (c_r / c_s) cos(a_s) / (r Q) (energy in a tube of width Q da at range r, ours; equal to Sec. 47's
tube), Q the pair's own separation |z_{i+1} - z_i| cos(theta) / d(alpha) (the default, `tube="pair"`) or |q| of dynamic
ray tracing interpolated (`tube="drt"`). Over a piecewise-linear bed the pair carries the spreading between rays that
reflect off different segments, which q along one ray cannot (the vertex is a delta of curvature): against PyRAM over
`flank_ridge_nx2d`'s bed at 8 kHz, range-window means of the coherent field were 4.8 to 5.6 dB too loud with q, 2.3 to
2.9 dB with the pair, Bellhop 1.7 to 1.9 dB; over the level bed all three within 0.01 dB of each other and 0.3 to 0.5 dB
of PyRAM (measured, sonar-1b94); capped at `own_caustic_clip` (10) times spherical spreading at the slant range; the boundary
coefficients' product interpolated; the caustic count of the nearer ray: (+j)^n in exp(+i omega t). The suite's
reflection coefficients (rayleigh_reflection, layered_reflection) are tabulated at 9001 grazing angles in |R| and
unwrapped phase.

**51.4 The `refracted` tier's caustic count (D-343's first fault).** The closed form gave the tube's sign at the end of
the path only (`kmah`, 0 or 1), so an even number of passages read as none: the channel's 3-turn path at 600 m passes
two caustics and SPARC put it 178.9 deg from the tier. `caustic_passages` walks the path in closed form: on every leg
(source to first contact, contact to contact, last contact to the end) it takes k = 16 interior depths in the order
the ray travels them and evaluates the tube of the PARTIAL path (the same family cut at that leg and depth),
J = dX/da sin(arrival) d0 with each boundary reflection's mirror flip undone (the expression `solve` evaluates at the
end; dX/da by a central difference on a (1 +- 1e-5)); J is negative leaving the source and its sign changes are
counted (a sample where a +- h leaves the family is skipped; where the count's parity disagrees with `kmah` one
passage is added). Paths with fewer than two channel contacts, or no turn, keep `kmah`. A first version sampled the
track at fixed horizontal distances by bisection and was far too slow on the FLS scenes (not kept). The arrival is multiplied by (+j)^n.

**51.5 D-343's second fault is ray theory's, not the tier's.** At 500 m in the 1500 to 1530 m/s duct (10 m to 10 m) three
rays (0.93 deg up and down, surface-reflected, one turn; 0.09 deg, two turns) arrive within 0.5 us at 5 to 7 times
spherical amplitude: a cusp. The closed form, this tracer and Bellhop (geometric beams, run as a program) give the same
three rays (amplitudes 1.02e-2, 1.02e-2, 1.43e-2 against Bellhop's 1.19e-2, 1.25e-2, 1.08e-2; delays within 0.6 us):
measured, `sonar-1b94`. SPARC's wave solution is 15.9 dB lower. A ray code needs a caustic correction (uniform
asymptotics) or Gaussian beams there; neither is built. The strict xfail stays, its reason now naming the cause.

**51.6 Hat beams, Bellhop's convergence, and the third references (sonar-1b94, the parity gate).** Bellhop's own print
file names its default construction ("Geometric hat beams in Cartesian coordinates") and its automatic beam count
("Number of beams in elevation"): read from the program's output, not its source. The own tracer's default arrivals are
now hat beams (ours, from the textbook form, JKPS ch. 3: via secondary): each ray is a beam whose field at a receiver a
vertical distance d away on its range is the ray amplitude times (1 - |d| / W), W = |q| d(alpha) / |cos theta|, with the
ray's delay carried paraxially to the receiver; beams of consecutive rays with one bounce history whose delays at a
receiver lie within a tenth of a period are joined into one arrival (their coherent sum about the weighted mean delay;
our reading of what Bellhop's arrivals show). Over a bed vertex the beams leave the gap between rays reflected off two
segments empty, as Bellhop's do; the pair construction filled it. Third references used: the exact closed form of a
depth-only profile (Sec. 47) for delays and levels of every bounce history; BOUNCE for plane-wave coefficients; PyRAM
for range-window means over relief. Measured numbers: `docs/RESULTS.md` and `docs/tasks/OWN_RAYS.md` section 4.

**51.7 Image beams (sonar-1b94, the parity gate, second round).** A hat beam within its width W of the surface or the
bed also acts through its image across that boundary (the method of images applied to the beam; ours): a beam heading
for the boundary lends its mirrored part (centre at 2 z_b - z, vertical slowness reversed) to the next bounce history,
times the boundary's coefficient (-1 at the surface; the bottom's at the beam's grazing angle); a beam that has just
come off it lends its mirrored part to the history before, divided by the coefficient of that reflection (both engines
record each crossing's most recent reflection and its coefficient). Without it the beams' weights at a receiver within
W of a boundary summed to less than one. Measured against the exact closed form: `flank_env_gravel_30m` many-bounce
arrivals p90 1.66 -> 0.00 dB; summer mud 2.53 -> 0.60 dB; the Lloyd mirror at receivers 0.5 to 2 m deep within 0.1 dB
(test). The beam's taper beyond the last traced ray of a bounce history is not changed: the closed form keeps full
amplitude to a history's edge, a beam does not (the closed-form test counts those edge arrivals apart). Over relief the
water column's energy (incoherent intensity summed over depth, times range) is the comparison with PyRAM: over the
ridge ours is within 0.62 dB in 500 m windows, Bellhop 0.71 dB.

---

## 52. Rough-surface tail discretisation, Dahl (2004) spatial coherence, and unbiased Smallest-Of CFAR (`sonar-lmxz`)

Three independent mechanisms behind the rough-surface findings recorded when `image_source` gained wind-on-surface by
default (`D-351`; full diagnostics and before/after tables in `docs/tasks/SURFACE_TAIL_LMXZ.md`), each kept opt-in so
shipped defaults remain unchanged until the owner chooses.

**52.1 Discrete-tap comb concentration on long surface tails (`time_spread.max_spacing`, `cfar.tail_span_m`; ours).**
For a submerged target at `z_t = 150 m` seen from `z_own = 225 m` at `6 km` (`12 km`) under `5 m/s` wind (`facet` mean
excess delay `T = 17.6 ms` at `6 km`, `35.2 ms` at `12 km`), the `3 T` tail spans `52.9 ms` (`39.7 m` in range) and
`105.6 ms` (`79.2 m`). With the default `taps = 6`, each tap integrates `8.8` to `17.6 ms` of diffuse scattered energy
into one coherent point arrival of `0.50 ms` compressed-pulse width (`18x` to `35x` peak concentration, `+12.5` to
`+15.5 dB`), separated from the next tap by `6.6` to `13.2 m` (`> merge_m` once intermediate taps fluctuate below the
single-sample threshold), producing a second detection at `6047.7 m` (`13.2 dB`) and `12029.4 m` (`13.6 dB`). Raising
`taps` to `>= 12` (`time_spread.max_spacing: 2.0e-3` s, adaptive `min(max_taps, ceil(span / max_spacing))`) restores an
overlapping diffuse envelope with one detection per ping. On already-recorded `taps = 6` streams, `cfar.tail_span_m > 0`
in `multiscale_group` / `detect.multiscale` causally absorbs any weaker later component within `tail_span_m` behind an
earlier stronger component's `first_range` on the same beam (within `merge_u` in `sin(bearing)`, at least
`cfar.tail_decay_db` weaker, and with no unabsorbed arrival between them on that beam), preserving two-target resolution
for comparable targets `40 m` apart.

**52.2 Anisotropic spatial coherence of rough-surface forward scatter (`time_spread.coherence_length: "dahl"`;
`confirmed`, Dahl 2004 eqs. (7)-(9)).** `TimeSpreadProvider`'s default `coherence_length = 10.0 m` (`D-76`, chosen for
`4-12 kHz` before `170-330 kHz` FLS existed) quantises target coordinates into world-fixed `10 m` cubes. By Dahl (2004),
J. Acoust. Soc. Am. 115(2), p. 592, eqs. (7)-(9) (`confirmed`), the horizontal (`d*_H = d*_HL`) and vertical (`d*_V`)
spatial coherence lengths at carrier wavenumber `k = 2 pi f / c`, grazing angle `theta_g`, source depth `SD`, receiver
(or scatterer) depth `RD`, and rms large-scale slope `S_L = sqrt(mss)` are

    k d*_H = k d*_HL = (1 + RD / SD) / (S_L sin theta_g),
    k d*_V           = (1 + RD / SD) / (S_L cos theta_g),

coherence volume `(2 d*_HL)(2 d*_H)(2 d*_V)` (`confirmed`). Using voxel dimensions `(2 d*_H, 2 d*_V)` (`SD` guarded below
by `lambda / 2`) gives `(0.155 m, 0.022 m)` at `170 kHz` and `(0.080 m, 0.011 m)` at `330 kHz` (`8 deg` grazing,
`SD = 5 m, RD = 0.2 m, 5 m/s` wind): `460x` to `890x` smaller vertically than `10 m`. At `330 kHz` (`fls_330k_transit`),
the `10 m` boundary at `y = 60 m` pinned the crossing `12 m` boat's centroid to `2.27 m/s` across the 4-ping quick
window; at `170 kHz` (`fls_170k_traffic`), forcing all 12 stern-propeller scatterers (`+-0.15 m` in `z`) into one voxel
turned incoherent spatial averaging into a single-draw Swerling-1 fade.

**52.3 Unbiased Gamma-looks Smallest-Of CFAR against multipath self-masking (`cfar.background: "smallest_of"`;
Trunk 1978 `via secondary` Richards 2014 Sec. 7.4, multi-look Gamma debiasing `ours`).** On `flank_face_2row_shallow`
(`100 m` water, `3 km` range, `14` bounce orders), late surface/bottom arrivals fill the entire far training window
`[3015 m, 3115 m]` (`guard_m = 20 m`, `train_m = 100 m`) with `+27 dB` self-clutter while the near window
`[2875 m, 2975 m]` holds clean ambient noise (`1x`), inflating the two-sided cell-averaging mean by `+24 dB` and
compressing a `+44 dB` echo to `15.24–15.32 dB` on pings 2–3 (flat; ping 1 `< 15.0 dB`, ping 4 `15.30 dB`) and to
`15.53–15.96 dB` on pings 2–3 (rough; ping 1 `13.98 dB` and ping 4 `14.71 dB`, both `< 15.0 dB` `min_snr_db`,
recovering to `44.84` and `44.38 dB` under `smallest_of`). For two independent unit-mean Gamma(`a`, rate `a`)
half-window averages `Y_1, Y_2` of `a = n_min * train_looks_per_cell` exponential looks (`n_min = min(n_lo, n_hi)` where
both halves hold at least `max(1, train / 2)` cells), integration by parts gives the exact expectation (`ours`)

    mu_SO(a) = E[min(Y_1, Y_2)] = 1 - Gamma(a + 1/2) / (sqrt(pi) Gamma(a + 1)).

Dividing `min(Y_1, Y_2)` by `mu_SO(a)` produces an exactly unbiased unit-mean noise estimate on clean noise, paired with
`worth = n_min` in `training_correction(pfa, worth * train_looks_per_cell)` (verified numerically: false-alarm ratio
`<= 1.00` of target `pfa` for all `a > 0` on the single-sample test and within `1 %` for `train >= 50` on cell means),
executed identically in Python and C++ (`DetectorCellKernel` / `DetectorHullKernel` on Host, CUDA, and Metal).

---

## 53. Acoustic intuition and scale regimes across long-range flank (`4–12 kHz`), SAS (`100–600 kHz`), and FLS (`120–750 kHz`) [OURS, with standard acoustic relations VIA SECONDARY]

Code: `python/gpusonar/acoustics.py` (`NOMINAL_SOUND_SPEED`, `sound_speed`, `absorption_francois_garrison`), `python/gpusonar/sonar.py`, `python/gpusonar/buildspec.py`, `python/gpusonar/fls3d.py`, `python/gpusonar/recon/{fls,mills_cross,sas,volume}.py`, `libs/recon/include/sonar/recon/backproject_kernel.hpp`. Configs: `configs/builds/flank_face_3x32.yaml` (default) and `flank_face_3x40.yaml` (alternate, `D-322`), `configs/sonars/fls_{120k,170k,330k,330k_3d,750k}*.yaml`, `configs/sonars/sas_{auv,minsas120,uhf_600k,rail}.yaml`.

**Limits, approximations, and cross-modality non-equivalences first (`ours`, `docs/SYSTEM_SUMMARY.md`).**
- **One simulator and one backprojection kernel do not mean identical physics across families (`ours`):**
  1. *Boundary and propagation fidelity:* Long-range flank scenes run curved waveguide eigenrays (`eigenray`, `35` scenes) or multi-bounce `image_source` with rough wind-driven sea surfaces (`D-351`); gallery stripmap SAS scenes (`sas_minsas_*`, `sas_uhf_mesh_shipwreck`, `wreck_sas`, `minefield_sas`) run `free_field` because uncompensated surface/bed bounces drop SAS image sharpness by `~3x` (`178,767 -> 63,747`, `D-201`, `docs/FUTURE_WORK.md`); FLS scenes span `image_source`, `refracted` (`D-332`), and `free_field`.
  2. *Seabed scatterer representation:* SAS scenes pin thousands of deterministic point scatterers per square metre (`type: seafloor` / `seafloor_patch`, drawn once per run in world coordinates) so multi-ping phase centres see a stationary coherent speckle field (`ours`), whereas long-range flank and FLS reverberation (`sim/reverb.py`) draws stochastic ring/annulus realizations per ping that never focus coherently across pings.
  3. *Vertical interferometry status:* Flank's 3-row unequal vertical Vernier interferometry (`[-0.75, -0.20, +0.75] m`) and waveguide `multipath_depth` are implemented in both live engines (`libs/live`, `python/gpusonar/elevation.py`); `sas_minsas120` and `sas_uhf_600k` model one side and one receive stave (`configs/sonars/sas_minsas120.yaml`), so vertical-baseline `InSAS` phase bathymetry below is stated as the governing physical law (`via secondary`) alongside `airborne_sar.py`'s cross-track `InSAR` baseline (`ours`), while multi-row SAS multipath/interferometric suppression remains open (`sonar-ya2c`).
  4. *Hardware and sea-trial status (`unconfirmed`):* Nothing in this repository has run on a vehicle, the physical boards, native Apple Silicon hardware, or the owner's own sea data (`D-313` calibrated public open datasets only).

**53.1 Why $c \approx 1500\text{ m/s}$ governs every architectural choice (`ours`, standard relations `via secondary`).**
In seawater, longitudinal acoustic waves propagate at $c \approx 1500\text{ m/s}$ (`acoustics.NOMINAL_SOUND_SPEED`, `confirmed`), roughly $2.0 \times 10^5$ times slower than electromagnetic waves in vacuum ($c_{\text{em}} \approx 3.0 \times 10^8\text{ m/s}$). An AUV cruising at $v = 2.0\text{ m/s}$ therefore operates at Mach number
$$
\frac{v}{c} = \frac{2.0}{1500} \approx 1.33 \times 10^{-3},
$$
which is $5 \times 10^5$ times larger than $v / c_{\text{em}} = 2.67 \times 10^{-9}$ for a $0.8\text{ m/s}$ marine surface contact on radar (and $\sim 1.5 \times 10^3$ times larger than a Mach-0.8 aircraft on airborne SAR, `ours`). Three immediate physical consequences follow:
1. **Macroscopic flight times vs platform motion (`ours`):** Two-way round-trip travel time $\tau = 2 R / c$ reaches **`16.0 s` at `12 km`** (`flank_face_3x32`, `18.93 s` ping interval; vehicle advances `24–32 m` and turns several degrees while a single pulse is in flight), **`0.60 s` at `450 m`** (`fls_170k`), and **`0.267 s` at `200 m`** (`sas_minsas120`, vehicle advances `0.53 m` — half the `1.09 m` receive array — during one ping's echo return). The radar "stop-and-hop" approximation fails across all three regimes whenever wavelength-scale phase is required (`Sec. 54`).
2. **Centimetre-to-decimetre wavelengths and near-field Fresnel reach (`ours`, Fresnel scale `via secondary`):** Across the suite's two-decade frequency span (`4 kHz` to `750 kHz`), $\lambda = c / f$ shrinks by `187.5x` while the Rayleigh/Fresnel transition distance $R_{\text{FF}} = D^2 / (4\lambda)$ (where spherical wavefront sagitta across aperture $D$ equals $\lambda / 8$, or $\pi / 4\text{ rad}$ quadratic phase error; full Fraunhofer far field $2 D^2 / \lambda$ is `8x` farther) spans tens of metres to kilometres (`ours`, evaluated at $c = 1500\text{ m/s}$):

| Modality & Shipped Sonar | Band (`f_c`) | Wavelength $\lambda = c/f_c$ | Effective Aperture $D$ | Near-Field $D^2 / (4\lambda)$ (`2 D^2 / \lambda`) | FG Absorption at `10 °C, 35 PSU, 100 m` (`dB/km`) | Two-Way Absorption over Operating Reach |
| --- | --- | --- | --- | --- | --- | --- |
| **Flank** (`flank_face_3x32`, default) | `4–6 kHz` (`5 kHz`) | `300.0 mm` (`250 mm` @ `6 kHz`) | `4.80 m` ($32 \times 0.15\text{ m}$) | `19.2 m` (`153.6 m`; `184 m` @ `6 kHz`) | `0.24–0.42` (`0.322` @ `5 kHz`) | **`7.7 dB`** at `12 km` (`24 km` round-trip) |
| **Flank 4-ring / 8k** (`flank_face_3x40_8k`, `D-322`) | `7–9 kHz` (`8 kHz`) | `187.5 mm` (`125 mm` @ `12 kHz`) | `3.60 m` ($40 \times 0.09\text{ m}$) | `17.3 m` (`138.2 m`) | `0.67` @ `8 kHz` (`1.31` @ `12 kHz`) | **`16.1 dB`** at `12 km` (`31.4 dB` @ `12 kHz`) |
| **Long-range FLS** (`fls_120k`, `fls_170k`) | `110–130` / `160–180 kHz` | `12.5 mm` / `8.82 mm` | `0.768 m` / `0.538 m` (`128` el) | `11.8 m` (`94.4 m`) / `8.2 m` (`65.6 m`) | `38.3` / `48.4` | **`34.5 dB`** at `450 m` (`43.6 dB` @ `170 kHz`) |
| **Inspection FLS** (`fls_330k`, `fls_330k_3d`, `fls_750k`) | `330 kHz` / `750 kHz` | `4.55 mm` / `2.00 mm` | `0.282 m` / `0.064 m` | `4.4 m` (`34.9 m`) / `0.51 m` (`4.1 m`) | `78.7` / `221.0` | **`23.6 dB`** at `150 m` / **`22.1 dB`** at `50 m` |
| **Stripmap SAS** (`sas_minsas120` / `sas_uhf_600k`) | `310–350` / `550–650 kHz` | `4.55 mm` / `2.50 mm` | $L_{\text{syn}} = R\lambda / D_{\text{tx}}$ (`21.6 m` @ `200 m` / `11.25 m` @ `90 m`) | $L_{\text{syn}}^2 / (4\lambda) = \mathbf{25.7\text{ km}}$ / **`12.7 km`** (entire swath is deep near-field!) | `78.7` / `158.1` | **`31.5 dB`** at `200 m` / **`28.5 dB`** at `90 m` |

   Because SAS synthetic apertures ($L_{\text{syn}} \sim 11\text{–}22\text{ m}$) place the entire `10–200 m` swath orders of magnitude inside $L_{\text{syn}}^2 / (4\lambda)$, and FLS/Flank targets routinely enter $2 D^2 / \lambda$ while the vehicle translates and rotates during $\tau$, **every shipped imaging and live chain in `gpusonar` defaults to exact spherical/retarded time-domain `backprojection`** (`libs/recon`, `beamformer: backprojection`) rather than plane-wave FFT steering (`ours`).

3. **Francois–Garrison chemical relaxation regimes (`confirmed` constants via Jackson & Richardson 2007 App. B; Francois & Garrison 1982 unopened, `acoustics.absorption_francois_garrison`).** Seawater attenuation $\alpha(f) = A_1 P_1 \frac{f_1 f^2}{f_1^2 + f^2} + A_2 P_2 \frac{f_2 f^2}{f_2^2 + f^2} + A_3 P_3 f^2$ (`dB/km`) partitions underwater sonar into three distinct physical windows (`ours` numerical values at `10 °C, 35 PSU, 100 m`):
   - **Boric acid $\text{B(OH)}_3$ relaxation ($f_1 \approx 0.9\text{–}1.2\text{ kHz}$):** Dominates near `1 kHz` (`0.060 dB/km`), setting the low-frequency floor for basin-scale propagation and `4–6 kHz` Flank (`0.243–0.416 dB/km`, keeping `24 km` two-way absorption under `10 dB` so `12 km` detection is energetically feasible).
   - **Magnesium sulfate $\text{MgSO}_4$ ionic dissociation ($f_2 \approx 70\text{–}100\text{ kHz}$):** Drives a `100x` jump in attenuation across `10–170 kHz` (`33.2 dB/km` at `100 kHz`, `48.4 dB/km` at `170 kHz`), capping medium-frequency obstacle-avoidance FLS and coastal SAS to `200–500 m`.
   - **Pure-water shear/bulk viscosity ($\propto f^2$ above `200 kHz`):** Takes over at `330–750 kHz` (`78.7 dB/km` at `330 kHz`, `158.1 dB/km` at `600 kHz`, `221.0 dB/km` at `750 kHz`), restricting sub-centimetre UHF SAS and hull-inspection FLS to `< 100–200 m` regardless of projector power.

**53.2 The three spatial-resolution strategies (`ours`).**
Because absorption forbids using `330 kHz` at `12 km` and hull geometry forbids carrying a `50 m` physical array on an AUV, the three sonar families solve the 3-D `(range, azimuth, elevation)` localization problem by fundamentally different wave physics:
1. **Long-range Flank (`4–12 kHz`): real horizontal aperture + 3-row Vernier interferometry + waveguide multipath + multi-second HFM integration (`ours`).**
   - *Azimuth & energy:* A `4.80 m` (`32 x 0.15 m`, default `flank_face_3x32`) or `3.60 m` (`40 x 0.09 m`, alternate `flank_face_3x40`, `D-322`) hull-mounted stave gives `3.17°` (`5.38°` Hann) horizontal resolution and `+15.05 dB` isotropic array gain at `5 kHz`, while a `2.0–4.0 s` `4–6 kHz` HFM sweep (`BT = 4000–8000`) compresses a `3–6 km` wave packet into $\Delta R = c / (2B) = 0.375\text{ m}$ range cells with `+36.0` to `+39.0 dB` matched-filter gain (`Sec. 35`).
   - *Elevation & depth:* A `1.50 m` vertical span (`5 \lambda`) is too short for a narrow pencil beam (`7.0°` three-row array-factor FWHM = `1,470 m` at `12 km`, `test_primer_numbers.py`). Flank therefore combines **unequal 3-row Vernier heights** (`[-0.75, -0.20, +0.75] m`, pairwise baselines `0.55, 0.95, 1.50 m` suppressing wideband vertical aliases to `-4.20 dB` across `4–6 kHz`, though narrowband `5 kHz` repeats at `-0.38 dB` near `±37.1°`) with **Snell ray back-projection** (`elevation.py`) and **surface-bounce delay lag** $\Delta\tau \approx \frac{2 z_{\text{own}} z_t}{c R}$ (`multipath_depth.py`, `Sec. 25`).
2. **Forward-Looking Sonar (`120–750 kHz`): physical 2-D beamforming for single-ping 3-D snapshots of moving scenes (`ours`).**
   - Forward-looking collision avoidance and harbour traffic monitoring (`fls_170k_traffic`, `fls_330k_transit`) view non-cooperative moving vessels head-on, where synthetic aperture fails because targets move unpredictably and look direction aligns with velocity ($\mathbf{v} \parallel \hat{\mathbf{u}}$ gives zero cross-range synthetic baseline).
   - A single horizontal RX line (`128` elements, `1.6°` azimuth FWHM) collapses elevation onto slant range, projecting a target at vertical offset $h$ onto a nearer ground range with foreshortening error
     $$
     R_{\text{slant}} = \sqrt{R_{\text{horiz}}^2 + h^2} \approx R_{\text{horiz}} + \frac{h^2}{2 R_{\text{horiz}}}
     $$
     (`+1.25 m` at $h = 15\text{ m}, R = 90\text{ m}$, `Sec. 42`) and blending surface floats with bottom clutter at equal slant range. Physical 2-D beamforming breaks this ambiguity on a single ping either via a **Mills Cross** (`configs/sonars/fls_*_cross.yaml`, `D-344`, `D-347`: vertical `Tx` line steered in elevation $\times$ horizontal `Rx` line steered in azimuth, forming product pattern $B_{\text{tx}}(\phi) B_{\text{rx}}(\theta)$) or a **2-D planar array** (`fls_330k_3d`, `16 x 64` elements = `1,024` channels or separable 2-stage elevation $\times$ azimuth backprojection into `(az, el, R)` voxels, `fls3d.py`, `D-304`).
3. **Synthetic Aperture Sonar (`100–600 kHz`): multi-ping coherent track synthesis + `DPCA` micronavigation + `InSAS` vertical interferometry (`ours`, SAS/InSAS relations `via secondary`).**
   - Along a side-looking track, a small projector of along-track width $D$ (`0.042 m` on `sas_minsas120`, `0.020 m` on `sas_uhf_600k`) illuminates a wide horizontal fan $\Delta\theta \approx \lambda / D$. A seafloor voxel at range $R$ stays inside the main lobe over synthetic aperture length
     $$
     L_{\text{syn}}(R) \approx \frac{R \lambda}{D},
     $$
     which grows linearly with $R$ and $\lambda$. Coherently backprojecting all pings across $L_{\text{syn}}$ (`recon/sas.py`, `fov_factor = 1.13 = 1 / 0.886`) forms a two-way synthetic beamwidth $\Delta\theta_{\text{syn}} \approx \frac{\lambda}{2 L_{\text{syn}}} = \frac{D}{2 R}$, collapsing cross-range resolution to
     $$
     \Delta x = R \, \Delta\theta_{\text{syn}} \approx \frac{D}{2},
     $$
     **independent of both range $R$ and frequency $f$** (`via secondary`, ASASIN Sec. II; `3.3 cm` nominal / `2.1 cm` fine on `sas_minsas120`, `1.0 cm` along-track $\times$ `0.75 cm` slant-range on `sas_uhf_600k`, `ours`).
   - Achieving $\Delta x \approx D / 2$ requires sub-millimetre relative path knowledge ($\lesssim \lambda / 8 \approx 0.57\text{ mm}$ at `330 kHz`, `0.31 mm` at `600 kHz`) across `10–20 m` of AUV travel — impossible from INS/DVL alone, and solved by **Displaced Phase Centre Antenna (`DPCA`)** correlation of overlapping ping-to-ping seabed echoes (`motion.py`, `libs/motion`, `Sec. 56.5`). Adding a second receive stave separated vertically by baseline $B$ at roll/depression tilt $\alpha$ yields **interferometric SAS (`InSAS`)**: the complex conjugate product $I_1 I_2^*$ of the two registered SAS images measures arrival depression $\theta$ from phase difference
     $$
     \Delta\phi = \arg(I_1 I_2^*) = \frac{2\pi}{\lambda} B \sin(\theta - \alpha) \quad (\text{`via secondary`; cf. `airborne_sar.py` cross-track baseline}),
     $$
     converting sub-wavelength phase into centimetre-grid 3-D seafloor bathymetry $z(x, y) = z_{\text{own}} + R \sin\theta$ once $2\pi$ phase wraps ($B > \lambda / 2$) are unwrapped across range.

---

## 54. Continuous retarded motion (`stop_and_hop = false`), yawing plane-wave failure (`farfield`/`mvdr`/`sbl`), and LFM Fresnel defocusing vs HFM invariance [OURS, with APL-UW TR 0702 Sec. 4.2.2 CONFIRMED]

Code: `libs/sim/include/sonar/sim/synth_kernel.hpp` (`arrival_time`, `SynthKernel::pair`), `libs/recon/include/sonar/recon/backproject_kernel.hpp` (`reference_delay`, `trajectory_residual`), `libs/core/include/sonar/core/ds_float.hpp` (`ds_arrival_time_core`, `ds_reference_delay_core`, `ds_reference_delay_profile_core`), `libs/live/src/beamform.cpp` (`farfield`, `mvdr`), `libs/live/src/doa.cpp` (`sbl`), `python/gpusonar/{doppler,fls3d,live}.py`, `python/gpusonar/recon/volume.py`.

**Quantitative approximation error budget at $v = 1.5\text{–}2.0\text{ m/s}$ and $\dot{\psi} = 0.2^\circ/\text{s}$, worst first (`ours`).**

| Rank | Approximation / Mode | Where It Lives in the Tree | Worst Physical Error at Patrol Speed (`1.5–2.0 m/s`, `0.2 deg/s` yaw) | Shipped Mitigation / Exact Path |
| --- | --- | --- | --- | --- |
| **1 (Worst)** | **Single-replica LFM pulse compression under radial motion** | `pulse_compression.cpp` on `WaveformType::Lfm` without Doppler bank | Chirp-rate mismatch $\Delta\phi_{\text{quad}} = \frac{v_r}{2c} B T$ reaches **`2.0–2.7 cycles`** on `2 s, 2 kHz` (`4.0–5.3 cycles` on `4 s`), collapsing peak SNR (`-13.2 dB` at `3 m/s`, `-16.3 dB` at `6 m/s`, `test_primer_numbers.py`) | Analytic `WaveformType::Hfm = 4` (`0` chirp-rate mismatch, `D-283`) or `doppler.mode: sweep_bank` (`doppler_cuda.cu`, `live_metal.metal`) |
| **2** | **Plane-wave frequency-domain steering during a yaw turn** | Opt-in `beamformer: farfield` / `mvdr` (`beamform.cpp`) and `sbl` (`doa.cpp`) | Freezes $\mathbf{R}(\text{rpy}_0)$ across all arrival times: at `12 km` ($\tau = 16\text{ s}$), $\dot{\psi}\tau = \mathbf{3.2^\circ}$ bearing bias (**`670 m` cross-range error**), while $\dot{\psi} T = 0.4^\circ\text{–}0.8^\circ$ smears $\hat{\mathbf{R}}_f$ across steering vectors during `2–4 s` pulses | Default `beamformer: backprojection` evaluates $\mathbf{R}(\text{rpy}_0 + \dot{\text{rpy}}\,\tau)$ + `ins_history` at each pixel's retarded $\tau$ (`backproject_kernel.hpp`) |
| **3** | **Offline 3-D volume `stop_and_hop = True`** | Default in `python/gpusonar/fls3d.py` (`line 839`) and `recon/volume.py` (`line 75`) | Freezes receiver at $t = 0$: at `100 m` ($\tau = 0.133\text{ s}$), ignores `0.20–0.27 m` of travel (`44–59 \lambda` at `330 kHz`) and `0.027°` yaw; common range shift biases range by `0.10–0.13 m` and defocuses wide/long apertures | Pass `stop_and_hop=False` in `fls3d.py` (`recon/fls.py`, `recon/sas.py`, and `LiveChain` default to `stop_and_hop=False`) |
| **4** | **Frozen $t = 0$ eigenray tube curvature within one ping** | `sim/propagation.py`, `sim/bellhop.py`, `sim/own_rays.py` | Eigenray launch/arrival angles and $|A|$ are traced once per ping at $t = 0$ while apparent endpoints `(q, p)` translate linearly; amplitude drift over `2–4 m` motion in smooth profiles is **`< 0.05 dB`** (larger only right on a sharp caustic cusp) | Exact continuous retarded travel time along moving `(q, p)` in `SynthKernel` (`synth_kernel.hpp`) |
| **5** | **Stacked-row bistatic `tx` heave differential in Stage-2 elevation** | `libs/live/src/elevation.cpp`, `python/gpusonar/elevation.py` | Stage-2 vertical steering references phase across rows at arrival $\tau$ while projector heave between $t = 0$ and mid-pulse shifts outbound launch angle slightly; vertical bias at `0.1 m/s` heave is **`< 0.2°`** | Arrival roll/pitch attitude $\mathbf{R}(\tau)$ is compensated per detection (`elevation.cpp`) |
| **6 (Smallest)** | **Mid-pulse `1/(r_om r_bm)` spreading and 17-knot directivity/absorption** | `SynthKernel::pair` (`synth_kernel.hpp:107-152`) | Evaluates $1 / (r_{\text{om}} r_{\text{bm}})$ and element beam/absorption knots at $u = T / 2$ instead of every sample; over `4 m` travel at `> 500 m` range, $2 \Delta R / R < 1.6 \times 10^{-2}$, error **`< 0.01 dB`** | Exact time-varying phase $\phi(u(t))$ and Tukey envelope $w(u(t))$ are evaluated at every sample |

**54.1 Simulator 4-pass outbound + 4-pass inbound retarded arrival solver and 3-point Lagrange `u(t)` (`ours`, extending `APL-UW TR 0702` Sec. 4.2.2 `confirmed`; `libs/sim/include/sonar/sim/synth_kernel.hpp`).**
`APL-UW TR 0702` Sec. 4.2.2 (`confirmed`, `Sec. 3` and `Sec. 19`) formulates time-series echo synthesis by mapping arrival times back to emission times. In `synth_kernel.hpp`, every two-way eigenray is represented as an outbound apparent source/scatterer $\mathbf{q}(t) = \mathbf{q}_0 + \mathbf{v}_q t$ and an inbound apparent scatterer $\mathbf{p}(t) = \mathbf{p}_0 + \mathbf{v}_p t$, while the transmitter and $i$-th hydrophone follow quadratic kinematics $\mathbf{x}_{\text{tx}}(u) = \mathbf{x}_{\text{tx},0} + \mathbf{v}_{\text{tx}} u + \frac{1}{2}\mathbf{a} u^2$ and $\mathbf{x}_{\text{rx},i}(t) = \mathbf{x}_{\text{rx},i,0} + \mathbf{v}_{\text{rx},i} t + \frac{1}{2}\mathbf{a} t^2$ (`ours`). A wavefront emitted at instant $u \in [0, T]$ strikes the outbound point at $t_s$ and reaches channel $i$ at arrival time $t(u)$ governed by the coupled retarded implicit equations:
$$
t_s = u + \frac{\|\mathbf{q}_0 + \mathbf{v}_q t_s - \mathbf{x}_{\text{tx}}(u)\|}{c}, \qquad
t = t_s + \frac{\|\mathbf{p}_0 + \mathbf{v}_p t_s - \mathbf{x}_{\text{rx},i}(t)\|}{c}.
$$
Each fixed-point map $F(\tau) = \tau_0 + \|\mathbf{d}(\tau)\| / c$ has Lipschitz constant $|\partial F / \partial \tau| \le \|\mathbf{v}\| / c$. Starting from $t_s^{(0)} = u$ and $t^{(0)} = t_s$, $n$ fixed-point passes leave timing error bounded by $\sim (R / c)(v / c)^n$: `arrival_passes_out = 4` and `arrival_passes_back = 4` (`D-106`, tightened from `(3, 4)` after measuring `0.007 rad` outbound residual at `8 kHz`, `12 m/s`, `400 m`) leave `< 5.5e-5 rad` (`< 10^-13 s` at `2 m/s`, machine-epsilon FP64).

Rather than running 8 square-root passes at all $2.0 \times 10^5$ ADC samples of a `2 s` pulse per `(path, channel)` pair, `SynthKernel::pair` solves exact arrival times $(t_0, t_m, t_1)$ at the three cardinal emission instants $u \in \{0, T/2, T\}$ and inverts $t(u) \mapsto u(t)$ analytically via the **3-point Lagrange quadratic** (`synth_kernel.hpp:123-168`, `ours`):
$$
u(t) = (t - t_0)\bigl(u_a (t - t_1) + u_b (t - t_m)\bigr), \qquad
u_a = \frac{T / 2}{(t_m - t_0)(t_m - t_1)}, \quad
u_b = \frac{T}{(t_1 - t_0)(t_1 - t_m)}.
$$
This quadratic captures both exact relativistic/acoustic first-order Doppler stretch $\eta = du/dt$ and full within-pulse range acceleration/curvature $d^2 u / dt^2$ (essential for passing targets in `sst_pursuit` and SAS near-field arcs), leaving cubic residual $\propto (R/c)(v/c)^3 (T / (R/v))^3 \ll 10^{-9}\text{ cycles}$ (`ours`).

**54.2 Reconstruction 48-bit `ds_float`, 3-iteration `rx_ref(tau)`, central-difference `v_ref(tau)`, and `ins_history` (`ours`, `libs/core/include/sonar/core/ds_float.hpp`, `libs/recon/include/sonar/recon/backproject_kernel.hpp`, `docs/METAL.md`).**
Why can backprojection not run in native IEEE-754 `float32` on GPUs lacking FP64 (such as Apple Silicon Metal)? At $R = 10\text{ km}$ ($\tau = 2 R / c = 13.33\text{ s}$), `float32`'s 24-bit significand has unit-in-the-last-place spacing $\text{ulp}(10000.0\text{f}) = 2^{-10}\text{ m} = 0.977\text{ mm}$ and $\text{ulp}(13.333\text{f}) = 9.54 \times 10^{-7}\text{ s}$. At $f = 10\text{ kHz}$ ($\lambda = 0.15\text{ m}$), a single `float32` rounding of $\tau$ jumps carrier phase by $360^\circ \times 10^4 \times 9.54 \times 10^{-7} = \mathbf{3.43^\circ}$ (`> 1°` already from one ULP, and `4.69°` for `2 mm` two-way range rounding, growing to `> 100°` at `330 kHz` SAS!).

`gpusonar` solves this identically on Host/CUDA (`double` + `D-06` split in `backproject_kernel.hpp`) and Metal (`ds_float` in `ds_float.hpp`, `D-303`) without hardware FP64 on Metal:
1. **48-bit double-single `ds_float = {hi, lo}` (`via secondary` Knuth 1997 `two_sum`, Dekker–Veltkamp FMA `two_prod`, Joldes et al. 2017 `ds_add`, Hida–Li–Bailey `ds_div`; assembly `ours`):** Representing critical coordinates and delays as an unevaluated pair of non-overlapping `float32` words under `clang fp contract(off)` / `MTLMathModeSafe` yields `48` mantissa bits ($\sim 7.1 \times 10^{-15}$ relative precision, **`0.11 ps` at `16 s`**), keeping single-rounding residual carrier error below `0.0057 cycles` (`2.05°`) at `12.7 km, 6 kHz` and `0.0052 cycles` on `sas_minsas120` (`test_primer_numbers.py`).
2. **3-iteration retarded `rx_ref(tau)` + `ins_history` residual (`ours`, `backproject_kernel.hpp:238-255`, `ds_float.hpp:911-931`):** For imaging voxel $\mathbf{x}$, transmit leg $t_{\text{tx}} = \|\mathbf{x} - \mathbf{x}_{\text{tx}}(0)\| / c$ (or `profile_time` through `BpProfileTable`) is fixed at $t = 0$. The receive reference centre $\mathbf{x}_{\text{ref}}(t) = \mathbf{x}_{\text{rx},0} + \mathbf{v}_{\text{rx}} t + \mathbf{R}(\text{rpy}_0 + \dot{\text{rpy}}\,t)\,\boldsymbol{\ell}_{\text{ref}} + \delta\mathbf{x}_{\text{ins}}(t)$ continues moving and rotating until echo arrival $\tau$, where $\delta\mathbf{x}_{\text{ins}}(t)$ is interpolated linearly from the ping's `ins_history` residual table (`PositionLookup::Table` or CUDA 2-D float4 `Texture`, millimetre-to-centimetre excursions from first-order pose). Starting from $\tau^{(0)} = t_{\text{tx}} + \|\mathbf{x} - \mathbf{x}_{\text{ref}}(0)\|/c$, **3 fixed-point iterations** $\tau^{(k+1)} = t_{\text{tx}} + \|\mathbf{x} - \mathbf{x}_{\text{ref}}(\tau^{(k)})\|/c$ contract by $(v/c)^3 \sim 2.4 \times 10^{-9}$, reaching sub-picosecond convergence.
3. **Central-difference arrival velocity `v_ref(tau)` and `D-06` `float32` element differential (`ours`, `ds_float.hpp:921-987`):** Once $\tau$ converges, total velocity of the reference point (translation + lever-arm rotation rate + INS residual derivative) is evaluated by central difference over $h = 10^{-3}\text{ s}$:
   $$
   \mathbf{v}_{\text{ref}}(\tau) = \frac{\mathbf{x}_{\text{ref}}(\tau + h) - \mathbf{x}_{\text{ref}}(\tau - h)}{2 h},
   $$
   rotated into the arrival body frame $\mathbf{R}(\tau)^T$. Each individual hydrophone at body offset $\boldsymbol{\delta}_n = (\delta x, \delta y, \delta z)$ then needs only a `float32` rationalized differential delay (`D-06`, free of catastrophic cancellation $\|\mathbf{w} - \boldsymbol{\delta}_n\| - \|\mathbf{w}\|$):
   $$
   \delta\tau_n = \frac{\|\boldsymbol{\delta}_n\|^2 - 2\,\mathbf{w}_{\text{body}}\cdot\boldsymbol{\delta}_n}{(r_{\text{elem}} + r_{\text{ref}})\,(c_{\text{rx}} - \dot{r}_{\text{elem}})}, \qquad
   \dot{r}_{\text{elem}} = -\frac{(\mathbf{w}_{\text{body}} - \boldsymbol{\delta}_n)\cdot\mathbf{v}_{\text{body}}}{r_{\text{elem}}},
   $$
   split cleanly into integer sample `n0 + floor(frac0 + dtau * fs)`, fractional sample `frac`, and reduced carrier phase `frac(phase0 + fc * dtau)` (`ds_element_split`).

**54.3 Why frequency-domain plane-wave steering (`farfield` / `mvdr` / `sbl`) fails during turns (`ours`, `libs/live/src/{beamform,doa}.cpp`).**
Conventional FFT beamforming (`farfield`) and adaptive covariance beamformers (`mvdr`, `sbl`) transform each channel's whole recording window into frequency bins $X_n(f)$ and apply one time-invariant steering vector $a_n(f, \theta) = \exp(-i 2\pi f \,\boldsymbol{\delta}_n^{\text{world}}(0)\cdot\hat{\mathbf{u}}(\theta)/c)$ per bin. Two physical assumptions break simultaneously when the vehicle yaws at rate $\dot{\psi}$:
1. **Frozen transmit-time attitude across range:** Every range gate from `1.5 km` ($\tau = 2\text{ s}$) to `12 km` ($\tau = 16\text{ s}$) is steered in the body frame at $t = 0$. At $\dot{\psi} = 0.2^\circ/\text{s}$, the array has rotated by $\dot{\psi}\tau = \mathbf{3.2^\circ}$ when the `12 km` echo arrives, shifting apparent target bearing by `-3.2°` (`670.2 m` cross-range displacement at `12 km`).
2. **Spatial covariance non-stationarity (`mvdr` / `sbl`):** Across a `2–4 s` pulse or multi-snapshot window, a stationary point source sweeps `0.4°–0.8°` across array broadside (`13–25 %` of the `3.17°` `4.8 m` beamwidth), spreading a rank-1 spatial signal across multiple steering vectors in $\hat{\mathbf{R}}_f$ (`mvdr` self-nulls the desired target if diagonal loading is light). In `LiveChain`, `sbl` is therefore restricted to **narrow range-gated post-detection windows** (`doa.cpp`, `Sec. 56.4`) around peaks already localized by retarded time-domain `backprojection`.

**54.4 Exact contrast: LFM chirp-rate Fresnel collapse vs HFM period linearity (`ours`, Doppler invariance `via secondary`, `Sec. 35`).**
Let an echo undergo two-way kinematic time scaling $\eta = \frac{c - \dot{R}}{c + \dot{R}} \approx 1 + \frac{2 v_r}{c}$ for radial closing speed $v_r = -\dot{R}$:
- **Linear FM ($\phi_{\text{LFM}}(t) = f_0 t + \frac{1}{2}\mu t^2$, $\mu = B / T$):** Time-scaling yields $\phi_{\text{LFM}}(\eta t) = (\eta f_0) t + \frac{1}{2}(\eta^2 \mu) t^2$. Even at the lag $\tau_*$ that cancels the linear frequency shift $(\eta - 1) f_0$, the **chirp rate is stretched to $\eta^2 \mu \ne \mu$** ($\Delta\mu = (\eta^2 - 1)\mu \approx \frac{4 v_r}{c}\frac{B}{T}$). Integrating across $t \in [-T/2, +T/2]$ accumulates a centre-to-edge **quadratic phase error** (`ours`):
  $$
  \Delta\phi_{\text{quad}} = \frac{1}{2}\Delta\mu\left(\frac{T}{2}\right)^2 \approx \frac{v_r}{2 c}\, B T \quad (\text{cycles}).
  $$
  Defocusing begins at $\Delta\phi_{\text{quad}} = 0.25\text{ cycles}$ ($v_r = \frac{c}{2 B T} = \mathbf{0.188\text{ m/s}}$ for `2 s, 2 kHz`, `BT = 4000`). At $v_r = 1.5\text{–}2.0\text{ m/s}$, $\Delta\phi_{\text{quad}} = \mathbf{2.00\text{–}2.67\text{ cycles}}$, shattering the `sinc` peak into a Fresnel integral plateau (`-13.2 dB` loss at `3 m/s`, `-16.3 dB` at `6 m/s`). Recovering LFM SNR on fast movers requires a **multi-hypothesis velocity replica bank** (`doppler.mode: sweep_bank`, `BankBpRowKernel` in `doppler_cuda.cu` / `live_metal.metal`), multiplying pulse-compression + backprojection compute by the number of velocity hypotheses $N_v$, though in exchange providing single-ping range-rate discrimination!
- **Hyperbolic FM ($\phi_{\text{HFM}}(t) = \frac{1}{k}\ln(1 + k f_{\text{start}} t)$, $k = \frac{1/f_{\text{stop}} - 1/f_{\text{start}}}{T}$):** Because instantaneous period $1 / f(t) = 1 / f_{\text{start}} + k t$ is linear in $t$, scaling time by $\eta$ satisfies the **exact algebraic identity at every instant $t$** (`Sec. 35`, `ours`):
  $$
  \phi_{\text{HFM}}(\eta t) = \frac{\ln\eta}{k} + \phi_{\text{HFM}}(t + \tau_{\text{shift}}), \qquad
  \tau_{\text{shift}} = \frac{1/\eta - 1}{k f_{\text{start}}} = \frac{(1/\eta - 1)\, f_{\text{stop}} T}{f_{\text{start}} - f_{\text{stop}}}.
  $$
  There is **zero quadratic or higher-order phase mismatch** at any velocity (`0.0 dB` phase-mismatch loss; only tiny band-edge non-overlap $\approx \frac{2 v_r}{c}\frac{f_{\text{stop}}}{B} < 0.05\text{ dB}$ at `2 m/s`). A single unshifted matched filter focuses every moving contact in the ocean simultaneously, shifting apparent range by $\Delta R = -\frac{c}{2}\tau_{\text{shift}} \approx -v_r \frac{f_{\text{stop}} T}{B}$ (`-6.0 m` per `m/s` closing on `4–6 kHz, 2 s`), which `LiveChain`'s default `range_doppler: full` (`D-283`) removes once the Kalman tracker estimates radial speed (`Sec. 56.5`).

---

## 55. Module-by-module physical guide to the simulator pipeline [OURS]

Code: `python/gpusonar/sim/{simulator,scene,mesh_targets,propagation,own_rays,refraction,bellhop,bellhop3d,timespread,ocean_fronts,wakes,reverb,sources,noise,receiver}.py`, `libs/sim/src/{paths,own_rays,refraction,penetration,synth,synth_cuda,synth_metal,reverb,reverb_cuda,reverb_metal,passive_stream}.*`. Cross-references: `docs/ARCHITECTURE.md`, `docs/SIMULATION_SETUP.md`, `docs/CONFIGURATION.md`.

**Limits and pipeline-wide boundaries first (`ours`).**
- **High-frequency ray/Kirchhoff superposition (`ours`):** Every propagation tier ultimately hands discrete two-way eigenray tubes (`SynthPath`: apparent endpoints `q, p`, velocities, complex amplitude `amp_re + i amp_im`) to `SynthKernel`. Diffractive trapping into sub-critical shadow zones, modal dispersion cutoff in very shallow ducts (`< 5 \lambda` water depth), and caustic-cusp Airy saturation (`Sec. 51.5`, where ray theory over-predicts a `500 m` duct cusp by `15.9 dB` against `sparc.exe`, `D-343`) require separate-process wave oracles (`kraken.exe`, `scooter.exe`, `sparc.exe`, PyRAM) rather than ray tiers.
- **Centroid return tracing (`ours`, `docs/SIMULATION_SETUP.md`):** Return eigenrays are traced to the receive array's reference centre `rx_reference` and projected to individual hydrophones along the apparent arrival vector `p`, rather than running a separate eigenray solve per hydrophone.
- **Determinism and dual-engine parity (`ours`):** Every random draw (seabed scatterers, rough-surface facets, reverberation rings, Wenz ambient noise, ADC dither) is seeded deterministically from the scenario `seed` and ping index; C++ (`engine="cpp"`) is the default simulator engine with NumPy (`engine="numpy"`) held equal by tests (`D-356` AVX2 4-channel host synthesis is `0 ULP` bit-identical to scalar C++).

**55.1 Stage 1 — Scene geometry, rigid highlights, world-pinned SAS seabeds, and `MeshBVH` `PO` + `SBR` (`sim/scene.py`, `sim/targets.py`, `sim/mesh_targets.py`; `Sec. 12`, `Sec. 38`).**
- *Physical phenomenon:* Converts geometric objects in the unified NED surface-origin frame (`z = 0` at the calm sea surface, `z` positive down across all `132` scenarios since `D-352`) into complex acoustic scattering amplitudes $f_{\text{scat}}(\hat{\mathbf{u}}_{\text{inc}}, \hat{\mathbf{u}}_{\text{scat}}, f)$ at ping time $t_{\text{ping}}$.
- *What it computes & YAML keys (`scene:`):*
  1. **Point, sphere, cylinder, box, plate, wire, and multi-highlight hull targets (`sim/targets.py`, `ours`):** Evaluates aspect-dependent target strength (`ts_db`, `length`, specular broadside `sinc` glints, bow/stern/sail highlights). Since `D-351`, multi-path tiers evaluate hull aspect `per_path` along each eigenray's actual launch and arrival grazing angles rather than only the horizontal line of sight.
  2. **World-pinned SAS seafloor scatterers (`type: seafloor` / `seafloor_patch`, `ours`):** Draws deterministic scatterer coordinates once per scenario at `density` (`m^-2`) over `x_range x y_range` on `depth` / `bathymetry` / `ripples`, weighted by Lambert's $\mu \sin\theta_{\text{inc}}\sin\theta_{\text{scat}}$ (`lambert_mu_db`) or Jackson–Briggs sediment backscatter (`bottom.py`), preserving ping-to-ping spatial phase coherence for SAS/DPCA.
  3. **3-D triangle meshes (`type: mesh`, `sim/mesh_targets.py`, `D-301`, `Sec. 38`):** Builds a 30-bit Morton-coded bounding-volume hierarchy (`MeshBVH`) for self-occlusion and seafloor acoustic shadows (`visible`). Lit triangles integrate the singularity-free planar Kirchhoff **Physical Optics (`PO`)** surface integral (`confirmed` Lavia Eq. 1; symmetric `sinc` + 4th-order Taylor `triangle_phase_integral`, `ours`), plus opt-in **2- and 3-bounce Shooting and Bouncing Rays (`SBR`)** (`sbr_bounces: 2 | 3`) capturing retro-reflective corner-cube, hatch, and hull-keel-seabed trihedral glints.

**55.2 Stage 2 — The 6 propagation tiers and 2.5-D/3-D oceanografic perturbations (`sim/propagation.py`, `sim/own_rays.py`, `sim/refraction.py`, `sim/bellhop.py`, `sim/bellhop3d.py`, `sim/ocean_fronts.py`, `sim/wakes.py`; `Secs. 31, 37, 45, 47, 51`).**
- *Physical phenomenon:* Solves two-way acoustic Green's function paths (`two_way_paths`: outbound leg $i$ from `tx_position` $\times$ inbound leg $j$ to `rx_reference`) through the water column and boundaries (`propagation.tier:`):
  1. **`free_field` (`ours`, C++/NumPy):** Direct spherical spreading $e^{-i k (r_{\text{out}} + r_{\text{back}})} / (r_{\text{out}} r_{\text{back}})$ with Francois–Garrison absorption; no surface or seabed reflections.
  2. **`image_source` (`ours`, C++/NumPy, `libs/sim/src/paths.cpp`):** Exact mirror-image construction across the pressure-release sea surface ($R_s = -1$ multiplied by Eckart/Beckmann coherent roughness loss `exp(-2 k^2 h_{\text{rms}}^2 \sin^2\theta_g)` when `wind_speed_m_s > 0`, default on since `D-351`), flat or tilted seabed (`rayleigh_reflection`, homogeneous `(U, W)` N-layer `layered_reflection`, or elastic shear `W_pp/W_ps`, `Sec. 37`), and bounded pool/harbour walls, pruned by `max_order` or cumulative energy threshold.
  3. **`sediment` (`confirmed` Snell/transmission formulas, `ours` solver, `libs/sim/src/penetration.cpp`, `Sec. 31`):** Refracted penetration across the water–sediment interface to buried mines/pipelines (`penetration: fluid` lateral Fermat root, `penetration: rough` Jackson/Thorsos ripple evanescent wavenumber perturbation below critical grazing angle, and `penetration: elastic` compressional/shear conversion).
  4. **`refracted` (`ours`, C++/NumPy, `D-332`, `D-350`, `Sec. 47` & `Sec. 51.4`):** Closed-form piecewise-linear $c(z)$ ray tracing (`acosh`/`asin` travel time and horizontal span per layer) for FLS and SAS thermocline/halocline scenes, counting interior caustic touches via `caustic_passages` (`(+j)^n` KMAH phase shift in `exp(+i \omega t)`, `D-350`).
  5. **`eigenray` (`D-350`, `D-355`, `Sec. 51`):** Curved 2-D `(r, z)` waveguide eigenrays supporting range-dependent profiles, altimetry (`.ati`), and geoacoustic bathymetry (`.bty`), with clean-room **`propagation.paths: own`** (`own_rays.cpp` / `own_rays.py`: RK4 cell-edge stepping, dynamic ray tracing `dq/ds = c p`, critical-wedge `8x` launch refinement, asymmetric finite-element **geometric hat beams**, and near-boundary **mirror image beams** meeting parity across all **`35/35`** shipped `eigenray` scenes, `D-355`) alongside external GPL-3 `bellhop.exe` (`paths: bellhop`). Automatically slices 3-D `bathymetry` per target/sector bearing (`Nx2D`, `sector_provider_for`, `D-355`) and composes with **`OceanFront`** (`tanh` cross-front thermocline steps, `ocean_fronts.py`), **Garrett–Munk internal waves** (`internal_waves`, modal $\delta c(r, z)$ realizations), and **`ShipWake`** aerated bubble curtains (Hall–Novarini void-fraction complex sound speed & excess attenuation `wakes.py`, `D-308`, `Sec. 45`).
  6. **`eigenray3d` (opt-in, external GPL-3 `bellhop3d.exe` process, `sim/bellhop3d.py`, `D-209`):** True 3-D horizontal azimuthal refraction (`3-D` ray bending out of the vertical source-receiver plane) across steep ridges, canyons, and seamounts (`flank_canyon_3d`, `flank_ridge_3d`).

**55.3 Stage 3 — Rough-boundary micro-multipath (`TimeSpreadProvider` in `sim/timespread.py`; `Secs. 16, 21, 52`).**
- *Physical phenomenon:* A wind-roughened sea surface (`sea_state` / `wind_speed_m_s`) does not merely attenuate the specular mirror image; tilted capillary/gravity wave facets scatter forward energy out of the specular point into a delayed, Doppler-spread incoherent reverberant tail behind every surface-reflected eigenray (`confirmed` Dahl 1996/2004 physics, `Sec. 21` & `Sec. 52`).
- *What it computes & YAML keys (`propagation.time_spread:`):* Splits total boundary power between coherent specular reflection and `taps` diffuse micro-paths distributed across an exponential facet delay tail (`mean excess delay T` from rms wave slope and geometry), with opt-in adaptive tap spacing **`max_spacing`** (`D-358`, preventing discrete-tap comb spikes on `40–80 m` deep-target tails) and **`coherence_length: "dahl"`** (`D-358`, Dahl 2004 anisotropic coherence voxel `(2 d*_H, 2 d*_V)` = `(8.0 cm, 1.1 cm)` at `330 kHz`, replacing the legacy `10 m` cube so crossing FLS hulls and multi-highlight propellers decorrelate realistically).

**55.4 Stage 4 — Echo time-series synthesis (`SynthKernel` in `libs/sim/src/synth*.{cpp,cu,metal}`; `Secs. 15, 19, 35, 48, 54`).**
- *Physical phenomenon:* Sums the retarded broadband acoustic pressure wave arriving at every physical hydrophone $i \in [0, N_{\text{ch}})$ over the recording window `[start_time, start_time + n_samples / fs)`.
- *What it computes & YAML keys (`transmit.waveform:`, `receive:`):* Evaluates 3-point Lagrange retarded emission time $u(t)$, 17-knot frequency-dependent element/Mills-cross directivity (`tx_directivity` $\times$ `directivity`) and Francois–Garrison absorption, Tukey/Gaussian/sampled envelope, per-element ADC clock offset `clock_offset` and fractional crystal drift `clock_drift` (`*_clocks.yaml`), and complex second-difference phasor stepping (`hfm_reseed_interval`: **`8` samples on Host/CUDA, `4` on Metal**, `D-338`). On x86-64 Host (`D-356`), `synth_4channels_avx2` evaluates 4 channels per SIMD lane with `#pragma clang fp contract(off)` at **`0 ULP` bit-exact parity** with scalar synthesis; CUDA (`synth_cuda.cu`) and Metal (`synth_metal.metal` using `ds_arrival_time_core`) parallelize across `(path, channel)` blocks.

**55.5 Stage 5 — Stochastic boundary/volume/basin reverberation and continuous passive streaming (`sim/reverb.py`, `sim/basin.py`, `libs/sim/src/{reverb*,passive_stream}.*`; `Secs. 14, 17, 26, 33, 43`).**
- *Physical phenomenon:* Active pings illuminate the entire sea surface, seafloor, and biological volume (`volume_scattering_db`) simultaneously, burying faint targets in **signal-dependent reverberation** whose spectrum is Doppler-spread by ownship motion and surface orbital velocities; meanwhile, distant and nearby ships radiate continuous broadband cavitation and propeller-blade tonals even when the projector is silent.
- *What it computes & YAML keys (`reverberation:`, `sources:`):*
  1. **Active reverberation (`reverb.py`, `reverb_cuda.cu`, `reverb_metal.metal`):** Integrates bistatic scattering rings/facets across Chapman–Harris / McDaniel wind-surface backscatter (`surface.py`), Mourad–Jackson / APL-UW fluid/rough/layered bottom backscatter (`bottom.py`, `Sec. 33`, `Sec. 37`), 3-D relief facets (`reverb_relief.py`), late fjord/basin wall tails (`basin.py`, `Sec. 26`), K-distributed heavy-tailed clutter (`shape_k`), and `per_frequency` broadband ownship bearing-Doppler coupling (`v \sin\theta` ridge).
  2. **Continuous passive ship noise (`sim/sources.py`, `libs/sim/src/passive_stream.cpp`, `D-305`, `Sec. 43`):** Synthesizes **Wales–Heitmeyer (2002)** merchant cavitation spectra (`via secondary`), **DEMON** shaft/blade-rate amplitude modulation ($1 + \sum_h m_h \cos(2\pi h f_{\text{blade}} t)$), discrete machinery tonals, and Lloyd's-mirror surface interference (`Sec. 50.5`) continuously across ping boundaries without phase clicks.

**55.6 Stage 6 — Receiver front-end hardware physics (`sim/noise.py`, `sim/receiver.py`, `python/gpusonar/sync.py`; `Secs. 22, 40, 50`).**
- *Physical phenomenon:* Converts total acoustic pressure (`uPa`) at each hydrophone into digitized multi-board ADC integer/float packets, including ocean ambient noise, analog front-end distortion, direct-blast saturation, and clock calibration bursts.
- *What it computes & YAML keys (`receive:`, `receiver:`):*
  1. **Wenz / component ambient noise + spatial coherence (`sim/noise.py`, `ambient.py`, `Sec. 50.3`):** Generates turbulence, shipping, wind (`sea_state` / `wind_speed_m_s`), and thermal noise shaped across frequency and correlated across the 3-D hydrophone geometry by the **isotropic spherical-wave $\text{sinc}(2 f d_{ij} / c)$ spatial coherence matrix** (Cholesky factor per frequency bin; `coherence: isotropic`).
  2. **Bottom-centre `T170` projector direct-sound overload & blanking (`sim/receiver.py`, `D-320`, `D-321`, `Sec. 22`):** Models the direct acoustic blast from the Neptune `T170` ring at `[0, 0, 1.0] m` (`0.26 m` from the bottom row, hitting `208.7 dB re 1 uPa` = **`+38.3 dB`** over `PMM6081` `37 mVpp` / `173.3 dB` full scale, `docs/design/direct_sound_study.json`), preamp saturation clipping, and exponential overload recovery (`overload_recovery_s: 0.05`, `unconfirmed`).
  3. **Analog front-end filter dispersion, TVG, I/Q imbalance, sync bursts, and ADC quantization (`sim/receiver.py`, `D-301`, `Sec. 40`):** Applies causal `Butterworth`, `Chebyshev-I`, or `Bessel` anti-alias/bandpass phase dispersion and RC component tolerance mismatch across channels (`flank_hfm_filter_sensitivity`), time-varying gain (`tvg`), quadrature I/Q gain/phase image-rejection error (`irr_db`), shared hardware calibration reference bursts (`sync.py` for multi-board sample-clock alignment), and `16`-bit or `24`-bit uniform ADC quantization with saturation clipping into `PingRecord` (`1.1.0`).

---

## 56. Module-by-module physical guide to `LiveChain`, FLS, and SAS reconstruction [OURS]

Code: `python/gpusonar/{live,processing,doppler,tonal,detect,elevation,multipath_depth,environment,classify,fls3d,motion}.py`, `python/gpusonar/recon/{fls,mills_cross,profile,sas,volume}.py`, `libs/live/src/{udp_source,sync,board_merge,chain,beamform,beamform_cuda,live_metal,imaging_profile,doppler,doppler_cuda,tonal,detector,detector_cuda,doa,doa_cuda,elevation,multipath_depth,environment,tracker,classify}.*`, `libs/dsp/src/*`, `libs/recon/src/*`, `libs/motion/src/*`. Held equal between Python and C++ by `tests/python/test_live_cpp.py`.

**Limits and operational guardrails first (`ours`).**
- **Strict Python / C++ dual-engine equivalence (`ours`):** Every stage of the long-range chain (`conditioning -> pulse compression -> backprojection -> multiscale CFAR -> SBL / Vernier elevation / multipath depth -> tracker -> classifier`) exists in both `python/gpusonar/live.py` and `libs/live` and must produce matching detections, sigmas, tracks, and classifications (`test_live_cpp.py`).
- **Line-array elevation blindness and profile correction geometry (`ours`, `D-332`, `D-353`):** A single horizontal row (`1x32` flank or `1x128` FLS) has zero vertical aperture (`180°` vertical fan); `imaging_profile` traces Fermat travel times onto the horizontal array plane (`z = z_own` for level Flank), which focuses in-plane targets exactly and corrects deeper/shallower targets partially until Stage-2 3-row Vernier elevation (`elevation.cpp`) or 2-D FLS (`fls3d.py` / Mills cross) resolves elevation.
- **Climatology vs measured CTD uncertainty (`ours`, `D-324`, `Sec. 46`):** Without an in-situ CTD cast (`sound_speed.source: climatology`), sound-speed spread (`6–7 m/s` `unconfirmed`) dominates ray-curvature depth uncertainty (`median depth sigma 97.4 m` on the 12-case sweep), preventing over-confident `submarine` vs `vessel` depth calls unless resolved surface-bounce multipath (`multipath_depth`) or steep close-range elevation locks depth tightly.

**56.1 Stage 1 — Packet stream assembly, clock sync, conditioning, and matched-filter pulse compression (`udp_source.cpp`, `sync.cpp`, `board_merge.cpp`, `libs/dsp`, `processing.py`, `tonal.py`).**
1. **UDP / Holoscan Sensor Bridge assembly & navigation interpolation (`libs/live/src/udp_source.cpp`, `holoscan_ops.py`, `navadapter.py`, `ours`):** Reassembles fragmented multi-board UDP/RoCE ADC frames into `PingRecord` slabs while linearly/spherically interpolating asynchronous `SPRINT-Nav` INS (`ins_history`), DVL bottom-lock velocity/altitude, and SVS/CTD sound-speed packets across the `[t_tx, t_tx + T_record]` ping window.
2. **Multi-board clock synchronization (`sync.cpp`, `board_merge.cpp`, `calibrate.cpp`, `ours`):** Cross-correlates the injected calibration sync burst across independent 8-channel `PMM6081` ADC boards (`12` boards on `flank_face_3x32`, `15` on `flank_face_3x40`), measuring sub-sample clock offset and fractional crystal drift (`ppm`) and resampling/merging boards onto one coherent phase-locked array clock, followed by per-channel gain/phase equalization and dead-channel masking.
3. **Passband-to-baseband conditioning & tonal notch/DEMON (`libs/dsp/src/{conditioning,baseband}.cpp`, `tonal.cpp`, `ours`):** High-pass DC removal, digital quadrature downconversion ($e^{-i 2\pi f_c t}$), anti-alias decimation from `102.4 kHz` real passband to complex baseband (saving `~12x` downstream memory and FLOPs while preserving exact carrier phase `fc` for `D-06` beamforming), plus opt-in narrowband **tonal detection / notch excision** (`D-252`, preventing loud CW machinery tones from triggering chirped sidelobes) and passive **DEMON** blade-rate envelope demodulation.
4. **Matched-filter pulse compression (`libs/dsp/src/{pulse_compression.cpp,dsp_cuda.cu,pulse_compression_metal.metal}`, `doppler_batched.cpp`, `ours`):** Overlap-save / batched FFT cross-correlation (`cuFFT` on CUDA, `vDSP` / Metal shader on Apple Silicon, pocketfft/FFTW on Host) against the Analytic `Lfm`/`Hfm` or `Arbitrary` replica (`replica_window: "none" | "hann"`), compressing pulse duration $T$ to $\Delta t = 1 / B$ with $+10\log_{10}(B T)$ coherent SNR gain (or branching into multi-velocity `doppler.mode: sweep_bank` on LFM).

**56.2 Stage 2 — 48-bit retarded time-domain backprojection & uniform `imaging_profile` (`beamform*.{cpp,cu}`, `live_metal.{metal,mm}`, `imaging_profile.cpp`, `recon/profile.py`; `D-302, D-332, D-353, D-359`).**
- *Physical phenomenon:* Focuses spherical, motion-retarded, and depth-refracted acoustic wavefronts across all `241` bearings $\times$ `5,592` fine range samples (`0.25 m` step, `4,043,016` pixels across 3 rows on `flank_12km_deep`) without far-field or stop-and-hop approximations (`Sec. 54.2`).
- *How `LiveGpuMapRunner` & `imaging_profile` work across Host, CUDA, `cuda_graph: true`, and Metal (`D-359`, `ours`):*
  1. **Row-wise coherent beamforming + incoherent row sum:** Each horizontal row coherently sums its `32` (or `40`) Hann/Taylor/uniform-shaded channels using exact 3-iteration `rx_ref(tau)` and `D-06` / `ds_float` phase splitting (`recon::BpKernel` on CUDA, `live_bp_row_power_kernel` in Unified Memory on Metal), keeping complex per-row maps for Stage-2 Vernier elevation while summing $|I_{\text{row}}|^2$ across the 3 rows in device registers/memory (`live_bp_cell_reduce_kernel`) into fine power and `2 m` (`8`-sample) cell-mean maps exposed zero-copy via DMLC `DLPack` (`fine_power_dlpack()`, `kDLCPU` / `kDLCUDA` / `kDLMetal`, `D-302`).
  2. **Refracted Fermat travel-time tables (`imaging_profile: {mode: auto | on | scene | off}`, `D-353`, `D-359`):**
     - *Local sound-speed anchoring (`anchor_local: true`):* Shifts the supplied/scene depth profile $c(z)$ by $(c_{\text{svs}} - c(z_{\text{array}})) \exp(-\Delta z^2 / 2 L^2)$ (`anchor_decay_m = L`, `0` = uniform shift) so a climatology offset never scales ranges at `1 km` (`D-353`).
     - *Fast-path & `O(n_b)` grid bounds (`D-359`):* For an isovelocity/flat profile (`max |c(z) - c_ref| == 0`), table construction short-circuits in **`< 1 ms`** (`0` ray solves); for stratified profiles, `imaging_table_spec_for_grid` exploits ray-endpoint convexity to bound `(max_r, z_min, z_max)` in **`O(n_b)`** (`294.6 -> 1.45 ms`, `203.6x`), `sim::first_arrival_tables` solves Fermat excess time $e(z_s, z, r) = \tau_{\text{curved}} - r_{\text{slant}}/c_{\text{ref}}$ and launch sine offset $\Delta\sin\theta$ in parallel across CPU cores (`0 ULP` deterministic), and `PlainCudaGraphCache` / `cached_metal_profile` caches 16 tables on device so `cuda_graph: true` replays in **`80.99 ms/ping`** on `flank_12km_deep` (`+12.91 ms` over one-speed `68.08 ms`, `docs/benchmarks/live_imaging_profile_gpu.json`).
     - *Refracted zone (`< 8.85 km`) vs shadow fallback (`> 8.85 km`):* Wherever a boundary-free refracted eigenray exists (e.g., `< 8.85 km` in the temperate thermocline), trilinear lookup of `(excess, dsin)` focuses curved wavefronts and launch directivity exactly; beyond the refracted shadow edge (`> 8.85 km`, where boundary-free rays turn above/below the voxel), `ImagingProfile` stores `(excess = 0, dsin = 0)` so shadow pixels fall back smoothly at **`0 ULP`** to the one-speed spherical map (preserving bottom/duct-bounce detections while counting `imaging_fallback_pixels` via 64-cell bitmask culling `cell_block_summary`, `D-353`, `D-359`).

**56.3 Stage 3 — Multiscale constant-false-alarm-rate (`CFAR`) detection (`detect.py`, `libs/live/src/detector*.{cpp,cu}`, `live_metal.metal`; `Secs. 29, 36, 49, 52`).**
- *Physical phenomenon:* Real targets span two orders of magnitude in spatial extent — from a compact sub-metre mine or bow glint (`0.375 m` single sample) to a `2 m` AUV (`8`-sample cell) to a `100 m` submarine or surface ship (`51` cells whose echoes break into `K = 5` discrete specular highlights) — embedded in non-stationary Wenz + coherent + reverberant background power that decays by `> 60 dB` across range.
- *How the three-scale detector holds false alarms while preventing self-masking (`ours`):*
  1. **Three parallel physically matched scales:** Tests each fine sample (`0.25–0.375 m`), each `2 m` cell mean, and each `hull_span_m: 100.0 m` window's **top-`K = 5` disjoint sub-block maxima** (`detect::topk_gamma_tail` Lugannani–Rice saddlepoint tail, `D-288`, `Sec. 36`) against local two-sided guard/training windows (`guard_m`, `train_m`).
  2. **Band-colored `noise_model: map` (`D-349`, `Sec. 49`) & `cal_s350e7` decoupled per-scale budgets (`D-357`):** Wenz spectral tilt and inter-element isotropic coherence reduce 3-row cell looks from white-noise `16.65` to `~13.3–13.8` (`4.6` looks/row) and expand hull draws from `283` to `408`. `noise_model: map` measures echo-free variance-equivalent looks directly on each ping's map (`map_cell_looks`) and stretches the replica correlation accordingly; opt-in per-scale budgets (`cal_s350e7`: `false_alarms_per_ping: 3.5e-5` sample, `cell_false_alarms_per_ping: 5.0e-6` cell, `hull_false_alarms_per_ping: 2.0e-6` hull, `D-357`) concentrate threshold tightening onto the heavy single-sample reverberation tail where deep-site false alarms actually arise, proving **`FLK-3 <= 1.0e-3` at one-sided 95 % confidence** across `20,000` target-free deep pings (`4 / 10,000` on SS3, `3 / 10,000` on SS5) at half the link-budget cost (`-0.106 dB`) of a scalar budget cut.
  3. **Mean vs `smallest_of` background (`D-358`, `Sec. 52.3`) and `tail_span_m` (`Sec. 52.1`):** In deep water (`R^-3` surface reverberation decay), two-sided `background: "mean"` cancels monotonic range gradients to first order with maximum statistical looks; in shallow waveguides (`flank_face_2row_shallow`, `100 m` water, `14` bounce orders), `+27 dB` late target multipath fills the entire far training window `[3015, 3115] m` and self-masks `mean` by `+24 dB`, whereas opt-in Gamma-debiased **`background: "smallest_of"`** ($\min(Y_1, Y_2) / \mu_{\text{SO}}(a)$) selects the clean near window and restores `+44 dB` SNR (`D-358`). Behind strong primary arrivals on rough-surface streams, opt-in **`cfar.tail_span_m: 60.0`** causally absorbs weaker (`>= tail_decay_db`) diffuse surface-tail spikes on the same beam while keeping equal-strength targets `40 m` apart resolved; `range_edge_correction: pulse` (`D-280`) shifts `first`-threshold leading edges onto true `2 R / c`.

**56.4 Stage 4 — Post-detection 3-D localization: fused `SBL` DOA, 3-row Vernier elevation, waveguide `multipath_depth`, and SSP provenance (`doa.cpp`, `elevation.cpp`, `multipath_depth.cpp`, `environment.cpp`; `Secs. 25, 46`).**
1. **Sparse Bayesian Learning (`SBL`) super-resolution bearing (`libs/live/src/doa*.{cpp,cu}`, `D-356`, `ours`):** In a compact range gate around each CFAR cluster, transforms channel snapshots across wideband frequency bins and iterates hyperparameter evidence maximization to resolve closely spaced contacts below the `3.2°–5.4°` Rayleigh/Hann beamwidth (`doa.cpp` fuses the three per-iteration host loops into a single barrier with $N \times N$ covariance held in L1 cache and cgroup-aware thread capping, running in **`10–11 ms` per gate**, `D-356`).
2. **3-row Vernier phase steering + Snell ray depth (`elevation.cpp`, `raytrace.cpp`, `ours`):** Evaluates coherent broadband steering across the 3 unequal rows (`[-0.75, -0.20, +0.75] m`) compensated for `SPRINT-Nav` arrival roll/pitch, extracts peak arrival elevation $\hat{\phi}$ and ambiguity-aware Cramér–Rao / sidelobe variance, and traces a curved Snell ray (`\cos\theta / c(z) = \text{const}`) from `z_own` over delay $\tau / 2$ to estimate target depth $\hat{z}_t \pm \sigma_z$.
3. **Waveguide surface-bounce lag disambiguation (`multipath_depth.cpp`, `D-280`, `Sec. 25`, `ours`):** When direct and surface-reflected echoes separate (`\Delta\tau > 1 / B`), matches observed secondary peak lags against layered ray predictions $\Delta\tau(z_t) \approx \frac{2 z_{\text{own}} z_t}{c R}$, tightening depth uncertainty from `~50–100 m` down to metres even on 1-row or 2-row builds.
4. **Profile provenance & `svs_check` (`environment.cpp`, `D-324`, `Sec. 46`, `ours`):** Propagates `sound_speed.source: measured | climatology | none` (`6–7 m/s` climatology spread vs cast spatial/temporal decay, plus local SVS discrepancy `svs_check`) into $\sigma_z$ so depth-based classification never trusts an unmeasured profile beyond its physical tilt uncertainty.

**56.5 Stage 5 — World-frame `JPDA` tracking, `range_doppler: full`, `grating_veto`, kinematic classification, and offline `SAS` `DPCA` (`tracker.cpp`, `classify.cpp`, `motion.py`, `recon/sas.py`; `Secs. 35, 44`).**
1. **World-frame Kalman tracking, `JPDA`, and `range_doppler: full` walk removal (`libs/live/src/tracker.cpp`, `D-283`, `D-306`, `Sec. 44`, `ours`):** Transforms sensor-frame `(R, bearing, z)` detections into world NED `(x, y, z)` using ownship pose, removing ownship radial range-Doppler bias on single-ping detections and full target + ownship HFM/LFM range-Doppler offset $\Delta R = -v_{\text{rad}} \frac{f_{\text{stop}} T}{B}$ (`range_doppler: full`) once track velocity `(vx, vy)` forms. Supports nearest-neighbor (`association: nn`) and **Joint Probabilistic Data Association (`association: jpda`)** (`jpda_pd`, `jpda_clutter_density`, exact permanent/marginal beta weights across crossing wakes/ships) with SNR-adaptive bearing variance (`bearing_sigma_snr`).
2. **Wideband sub-band `grating_veto` (`chain.cpp`, `detect.py`, `sonar-68e`, `Sec. 44`, `ours`):** Because `d = 0.15 m` on `flank_face_3x32` aliases above `±41.8°` at `6 kHz` (`\sin\theta_{\text{GL}} = \sin\theta_0 \mp \lambda / d`), `grating_veto` splits compressed channel data into lower (`4–5 kHz`, alias-free) and upper (`5–6 kHz`, aliased) sub-bands: a true physical contact stays at fixed bearing $\theta_0$ in both sub-bands, whereas a `6 kHz` grating ghost shifts bearing with $\lambda(f)$ and vanishes in the lower band, vetoing false alias tracks before confirmation.
3. **Kinematic, depth, and spatial-extent track classification (`libs/live/src/classify.cpp`, `python/gpusonar/classify.py`, `ours`):** Combines Kalman ground speed $\|\hat{\mathbf{v}}\| \pm \sigma_v$ (`mover` vs `static` vs `uncertain`), uncertainty-gated target depth $\hat{z}_t \pm k \sigma_z$ (`surface` vs `submerged` — holding `submarine` / `vessel` calls back when climatology $\sigma_z$ straddles the surface layer, `D-324`), multi-ping range/cross-range hull span, and passive tonal/DEMON associations (`vessel`, `submarine`, `mover`, `static`, `uncertain`).
4. **Offline `SAS` `Ceres` `DPCA` micronavigation & stripmap backprojection (`python/gpusonar/motion.py`, `libs/motion`, `recon/sas.py`, `via secondary` ASASIN Sec. II-D, `ours` solver):** For side-looking SAS (`sas_minsas120`, `sas_uhf_600k`), `phase_centre_shift` pairs overlapping ping-to-ping channel phase centres ($s = \text{round}(2 \Delta x_{\text{ping}} / d)$), `correlate_window` measures coarse quadratic-peak lag and fine carrier-phase delay $\delta\tau = -\arg(C) / (2\pi f_c)$ across `n_windows = 8` range gates (dropping off-seabed windows > `20 dB` below median energy, `min_window_energy_db: -20.0`, and blanking nadir/surface-glint windows inside `nadir_blank_factor = 1.05` times water/altitude clearance by default since `D-368`, cutting wide-window DPCA sway/heave error `23.5x–25.5x`), and `libs/motion`'s two-pass Huber-loss **Ceres** non-linear least-squares problem jointly solves per-ping sway $y_p$ and heave $z_p$ tied to DVL altitude and smoothness priors, unwrapping whole-period carrier ambiguities in pass 2 before `recon/sas.py::sas_image` focuses the diffraction-limited $\Delta x \approx D / 2$ complex stripmap (with opt-in `multipath_suppression: auto` suppressing `-9.2 to -26.0 dB` bed/surface ghosts across 1-row SAS and 2-row `InSAS` since `D-368`).

---

## 57. 3-D Relief/Volume/Surface Scattering Extensions, Non-Stop-and-Hop Maneuvering Kinematics & Native C++20 Acoustic Laws (`D-374`–`D-378`) [CONFIRMED / OURS]

Code: `python/gpusonar/sim/{reverb_relief,bellhop3d,bottom,sediment_fit,surface,timespread,propagation,simulator}.py`, `libs/sim/include/sonar/sim/{pose_buffer,synth_tiled,paths,acoustic_laws}.hpp`, `libs/sim/src/{paths,synth_cuda,synth_metal,acoustic_laws}.*`, `python/bindings/bind_sim*.cpp`.

**57.1 Multi-bounce & separated-bistatic 3-D relief reverberation and batched `Bellhop3D` (`D-374`, `SIM-1`, `sonar-3rnh`, `sonar-7iy`; `ours`).**
1. **Pre-facet bottom-bounce retention (`include_multi_bounce=True` / `relief_multi_bounce: true`, `ours`):** Over reflective sand or rock shelves beyond $R \gtrsim 5 H$, multi-bounce waveguide legs arriving at a 3-D bathymetry facet carry `5–6 dB` of total reverberation energy. Retaining `es.n_bottom >= 0` while restricting straight-line `Horizon` terrain shadowing strictly to `n_bottom == 0` direct legs (since surface-bounced waveguide paths step over near-field sills) matches `ImageSourceProvider` flat-bed waveguide reverberation within **`< 0.05 dB`** from `2 H` to `8 H`.
2. **Separated bistatic TX/RX ground points (`|tx[:2] - rx[:2]| > 1.0 m`, `ours`):** Queries independent radial `along_profile` slice fans centred at `(tx_x, tx_y, tx_z)` and `(rx_x, rx_y, rx_z)`, pairing outbound and inbound legs per 3-D bathymetry facet with local facet-normal grazing $\sin\theta_g = \max(0, -\hat{\mathbf{u}}_{\text{arr}}\cdot\hat{\mathbf{n}})$ and tangent-plane bistatic azimuth $\phi_{\text{bi}}$ (`< 0.25 dB` Helmholtz reciprocity at `40 m` TX/RX separation).
3. **Batched `Bellhop3DProvider.batched_eigenrays` & canyon scaling (`ours`):** Partitions arbitrary 3-D facet clouds into `<= 90 deg` azimuthal sub-blocks bounded below `max_file_mb = 300 MB` (`0.155 dB` flat-bed match vs image-source) and provides `tl_run_type = "I" | "C" | "none"` plus `audit_canyon_tl_scaling()` so coherent modal interference nulls in steep canyons do not inject artificial ring spikes into diffuse reverberation.

**57.2 General 3-D anisotropic/correlated sediment volume scattering & composite-roughness guards (`D-375`, `SIM-4`, `sonar-cct8`, `sonar-uc2c`; `confirmed` J&R Chs. 13–14 / Williams & Jackson 1998 `[WJ]`, extensions `ours`).**
1. **3-D refracted power-law volume spectrum (`volume_model: "spectral_3d"`, `confirmed` `[WJ]` limit at $\rho_{rk}=-1, \Lambda_z=1$, general $\rho_{rk}, \Lambda_z$ `ours`):** Evaluates the 3-D inhomogeneous density-compressibility cross-spectrum at the complex Snell-refracted Bragg difference wavevector $\Delta\mathbf{k}_2 = k_w\bigl(\cos\theta_s\cos\phi - \cos\theta_i,\; \cos\theta_s\sin\phi,\; -\operatorname{Re}(\tilde{P}_i + \tilde{P}_s)\bigr)$:
   $$\sigma_{v,\text{eff}}(\theta_i, \theta_s, \phi) = \frac{\pi}{2}\,k_w^4\,\bigl|\gamma_\kappa - \rho\,\mu_{v}(\theta_i,\theta_s,\phi)\,\gamma_\rho\bigr|_{\rho_{rk}}^2\,\frac{w_3}{\bigl(\Delta k_x^2 + \Delta k_y^2 + \Lambda_z^2 |\operatorname{Re}\Delta k_{2z}|^2 + K_{0v}^2\bigr)^{\gamma_3 / 2}}$$
   with density-compressibility correlation $\rho_{rk} \in [-1, 1]$, vertical stratification anisotropy $\Lambda_z \ge 1$, outer-scale cutoff $K_{0v} = \text{cutoff\_k0}$, exact Helmholtz reciprocity (`< 1e-13`), isotropic limit ($\gamma_3 = 0$) reducing to `stockhausen`, and a **`+15.01 dB`** forward-vs-backscatter shift on coarse power-law sand (`tools/fit_sediment.py --volume-model spectral_3d`).
2. **Composite-roughness validity & `book_1d` slope quadrature (`confirmed` J&R eqs. `13.78`, `13.82`, Wagner 1967 `via secondary`):** Emits a one-shot `UserWarning` when `composite`/`combined` violates J&R `(13.78)` ($\sigma_{sL} \ge 0.1$, $\min(\theta_i,\theta_s) \le 20^\circ$, or $K_c \ge 2 k_w \cos\theta$), supports `slope_average: "book_1d"` (`< 1e-12` monostatic parity), and pins Wagner's $\pi^{-1/2}$ shadowing constant (`< 1e-13`).

**57.3 Dahl (1999) asymmetric bistatic sea-surface scattering, ultrasonic `bragg_capillary` & `SPACE'08` `two_scale` forward tail (`D-376`, `SIM-5`, `sonar-xtqu`, `sonar-9le`, `sonar-64sm`; `confirmed` `[D99]` / `ours`).**
1. **Dahl (1999) total bistatic cross-section (`model: "dahl_1999_bistatic"`, `confirmed` Dahl 1999 JASA 105(4) `[D99]`):**
   $$\sigma_{\text{surf}}(\theta_i, \theta_s, \phi) = \sigma_{\text{rough}}^{\text{SSA}}(\theta_i, \theta_s, \phi)\,\exp\!\bigl(-\beta_I(\csc\theta_i + \csc\theta_s)\bigr) + \sigma_{\text{bubble}}(\theta_i, \theta_s)$$
   replacing symmetric geometric-mean grazing heuristics on asymmetric shallow-in / steep-out paths (`< 1e-14` reciprocal), with optional `subtract_coherent: true` near specular forward scatter so $|R_{\text{coh}}|^2 + P_{\text{scat}}$ conserves energy.
2. **Ultrasonic (`70–750 kHz`) two-scale capillary Bragg + whitecap-gated microbubbles (`model: "bragg_capillary"`, `ours`):** Combines gravity-tilted capillary Bragg wavelets, specular Cox–Munk facets, and a smooth `whitecap_onset_m_s` (`3.5 m/s`) logistic gate on near-surface microbubble plumes (`> 2 dB` suppression at `2.8 m/s` calm wind across `68–750 kHz`, `< 1e-14` reciprocal).
3. **Steep-angle (`> 12 deg`) two-scale forward-scatter decay tail (`time_spread: {slope_tail: "two_scale"}`, `ours`):** Blends Dahl's long-wave mean-square slope below `12 deg` (`< 3 %` change on `ASIAEX` shallow paths) into short-scale capillary-gravity facet slopes above `12 deg`, reproducing the **`~1.89x` `SPACE'08`** steep-angle decay-time broadening (`Sec. 21.4`).

**57.4 Non-stop-and-hop maneuvering ownship & reflector kinematics across C++20, CUDA, Metal & Python (`D-377`, `RTSIM-1`, `sonar-jd3h`; `ours`).**
1. **$C^1$ cubic Hermite `PoseRingBuffer` & retarded target hit time (`libs/sim/include/sonar/sim/pose_buffer.hpp`, `ours`):** Evaluates continuous 6-DOF trajectory ticks `(t, position, rpy, velocity, rates)` with unwrapped roll/pitch/yaw (zero $\pm\pi$ wrap glitches across turns), solving retarded one-way target hit delay $t_s^* = r(\mathbf{p}_{\text{tgt}}(t_{\text{tx}} + t_s^*)) / c$ by fixed-point iteration (`retarded_hit_delay`), applying second-order Taylor acceleration back-shift (`q_accel`, `p_accel`) to apparent scatterer positions, and slicing `10–100 Hz` sub-ping `PingRecord.navigation.ins` records (`slice_ins`).
2. **Exact 3-D Fermat ray-triad reflector Doppler (`project_ray_target_velocity`, `confirmed` Fermat variational principle, `ours` formulation):** Along any reflected or refracted eigenray with launch direction $\hat{\mathbf{u}}_{\text{launch}}$ at the sensor and terminal arrival direction $\hat{\mathbf{u}}_{\text{arr}}$ at the moving scatterer, the true travel-time derivative is $\dot{\tau} = \frac{1}{c}(\mathbf{v}_{\text{tgt}}\cdot\hat{\mathbf{u}}_{\text{arr}} - \mathbf{v}_{\text{src}}\cdot\hat{\mathbf{u}}_{\text{launch}})$. Because the synthesis kernel evaluates straight-line geometry from the apparent image point $\mathbf{q} = \mathbf{p}_{\text{src}} + c\tau\hat{\mathbf{u}}_{\text{launch}}$ along $\hat{\mathbf{u}}_{\text{launch}}$, rotating the target velocity into an orthonormal Fermat triad $(\hat{\mathbf{u}}_{\text{arr}}, \hat{\mathbf{t}}_1, \hat{\mathbf{t}}_2) \mapsto (\hat{\mathbf{u}}_{\text{launch}}, \hat{\mathbf{l}}_1, \hat{\mathbf{l}}_2)$ flips the vertical Doppler sign on surface/bottom mirror bounces (`vv_z = -v_z`, eliminating up to `13.3 Hz` error at `10 kHz` on a `2 m/s` diving target!).
3. **Sub-ping `navigation.ins` in Stage A1 GPU synthesis (`synth_tiled.hpp`, `synth_cuda.cu`, `synth_metal.metal`, `ours`):** Linearly interpolates `ins_pos` and `ins_R` across `PingRecord.navigation.ins` inside the `(4, 4)`-pass retarded `arrival_time_ext` solver across `Host`, `CUDA`, and `Metal` (`ds_float`), keeping curved-turn hydrophone phases locked to `< 1e-5` between `Backend::Cuda` and `Backend::Host` (`L4` job `6b17380bee3e16bc21b1ee90`).

**57.5 Native C++20 coarse seafloor, sea-surface, forward time-spread laws & OpenMP `build_reverb_power` (`D-378`, `RTSIM-5`, `sonar-wn94`; `ours`).**
- Ports all boundary, volume, and forward time-spread scattering laws — `fluid_halfspace`, `rayleigh_reflection`, `jackson_briggs_roughness`, `kirchhoff_roughness` (log-space cubic Bessel-$J_0$ quadrature + 31-node natural cubic spline), `small_slope_roughness`, `composite_roughness` (`2d` & `book_1d` + Wagner $\pi^{-1/2}$ shadowing), `stockhausen_volume`, `layered_volume`, `williams_jackson_volume` (`spectral_3d`), `chapman_harris`, `mcdaniel_surface`, `eckart_surface`, `bubble_loss_db`, `bubble_layer_surface`, `dahl_1999_bistatic`, `bragg_capillary`, `timespread_params` (`two_scale`), and OpenMP `build_reverb_power` — into `libs/sim/include/sonar/sim/acoustic_laws.hpp` and `libs/sim/src/acoustic_laws.cpp`, achieving **`< 7e-14`** relative parity on analytic laws, **`8.7e-9`** across the Kirchhoff spline, and **`1.04e-15`** on 3-D relief `ReverbPower` integration against Python while removing the Python interpreter from future C++ tick-driven simulation hosts (`RTSIM-4`).
