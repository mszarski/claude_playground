# K-distributed seafloor reverberation: Lyons and Abraham (1999), Abraham and Lyons (2002), extracted for the calibration suite

**[LA99]** A. P. Lyons and D. A. Abraham, "Statistical characterization of high-frequency shallow-water seafloor
backscatter", J. Acoust. Soc. Am. 106 (3), Pt. 1, 1307-1315 (1999); SACLANT Undersea Research Centre; received
11 September 1997, accepted 6 May 1999 (printed on p. 1307). 9 pages, all read from the page images.

**[AL02]** D. A. Abraham and A. P. Lyons, "Novel physical interpretations of K-distributed reverberation", IEEE J.
Oceanic Eng. 27 (4), 800-813 (2002). 14 pages including Appendices A and B, all read from the page images. Already
used by D-196 / `sonar-6fc` (`docs/REFERENCES.md` section 6); re-read here for the estimator and the conventions.

Both supplied by the owner (2026-12-08, `sonar-s9mc`); not in the repository. Status words as in
`docs/REFERENCES.md`: **confirmed** = read on the page image; **via secondary** = another author's result as the
paper reports it; **ours** = our derivation or computation; **read from figure** = off a printed curve, never a
printed number. Scratch scripts are not committed.

## 0. What is wrong, missing or risky (read first)

1. **Notation clash between the two papers.** [AL02] eq. (7) writes the K envelope with *shape* alpha and *scale*
   lambda. [LA99] Table I writes it with *scale* alpha and *shape* nu. Our `k_shape` / `statistics.shape` /
   `KClutterFit.k_shape` is [AL02]'s alpha and [LA99]'s nu (same distribution, checked below). Anyone reading
   [LA99] Table VI must take the **second** number of the K column, (alpha, nu), as the shape.
2. **Neither paper gives a finite-sample bias correction for a shape estimator.** [AL02] App. B gives the method
   of moments (MME, first two envelope moments), its failure region, a starting value and the Cramer-Rao bound;
   it reports (via secondary, Joughin et al. 1993) that maximum likelihood is best for small alpha and the
   two-moment MME for large alpha. Our estimator (`k_clutter_fit`, log-intensity variance) is neither, and the
   +0.46 high k_shape of the hidden-K test (2.96 against 2.5) is **not** explained or corrected by anything
   printed here; its cause was found afterwards (ours, section 4).
3. **No scatterer or patch density per square metre is printed** for any seabed, in either paper. [AL02] says
   (p. 804) such values must for now be estimated from reverberation data. So the papers settle the *rule* (shape
   proportional to cell area or beamwidth) but give no number a scene could use for `scatterers_per_m2` /
   `patches_per_m2`.
4. **The measured shapes are for one sonar**: 80 kHz, 20 deg rotationally symmetric beam, 1 ms pulse (1 kHz
   effective bandwidth), transducer 5-9 m above the seabed ([LA99] pp. 1308-1309). Because the shape scales with
   the cell ([AL02]), they do not transfer to our FLS cells without a density, which is not printed (item 3).

## 1. [AL02]: definitions and the physical model

- **Envelope PDF**, eq. (7), p. 802: f_Y(y) = 4 / (sqrt(lambda) Gamma(alpha)) (y / sqrt(lambda))^alpha
  K_{alpha-1}(2 y / sqrt(lambda)), power E[Y^2] = alpha lambda; Rayleigh as alpha -> infinity with
  lambda = lambda_0 / alpha. **confirmed**.
- **Product form**, eqs. (12)-(13), p. 803: complex envelope sqrt(P(t)) Z(t), Z complex Gaussian of variance
  lambda, P gamma of unit scale and shape alpha. Normalised to unit mean this is our tau (Gamma(nu, 1/nu)) times
  exponential speckle. **confirmed**.
- **Moments**, eq. (28), p. 811: E[Y^i] = lambda^(i/2) Gamma(1 + i/2) Gamma(alpha + i/2) / Gamma(alpha).
  **confirmed**.
- **Scintillation index**, eq. (48), p. 812: SI(alpha) = 1 + 2 / alpha (variance of the matched-filter intensity
  over its squared mean). This is our `<I^2> / <I>^2 = 2 (1 + 1 / nu)` (`k_clutter_fit.nu_from_moment`).
  **confirmed**.
- **Finite number of scatterers**, Sec. III-A, eqs. (8)-(16), pp. 802-803: n scatterers per resolution cell with
  exponentially distributed amplitude (mean mu) give a K envelope with alpha = n / 2 (15), lambda = 4 mu^2 (16).
  **Patches**, Sec. III-B, eqs. (17)-(19), pp. 803-804: n patches of exponentially distributed area give alpha = n,
  lambda = mu sigma^2. **confirmed** (implemented: `sim/reverb.py` `k_shape_of_count`, D-196).
- **Shape against the sonar**, Sec. IV, pp. 804-809: alpha is proportional to the area of the range-bearing
  resolution cell; doubling the beamwidth doubles alpha "regardless of the density of scatterers" (p. 807);
  bandwidth "possibly" (p. 809; no data). Worked example p. 804, Fig. 1: n = 20, alpha = 10, P_fa 1e-6 threshold
  1.7 dB above Rayleigh; half the beamwidth, alpha = 5, 2.7 dB (we compute 1.685 and 2.694 dB,
  `test_reverb_statistics.py::test_the_papers_worked_example`). **confirmed**.
- **Data**, Sec. IV-A to IV-C: SCARAB '97, Capraia Basin, 450-700 Hz LFM of 2 s, 128-hydrophone towed array at
  0.5 m spacing, 49 pings, 54 beams; MME on 1000-sample windows (KS acceptance, Table I: at p = 0.05, 68.0 % of the
  data accepted as Rayleigh, 97.4 % as K); shape from 500-sample windows with 80 % overlap, summed beams of span
  k = 1, 3, 5, 7, 9 (Fig. 5 histograms, Fig. 6 change of shape against beam span). The change tracks the change in
  beamwidth; the data lie above the prediction, which the paper explains by Jensen's inequality,
  E[X / Y] > E[X] / E[Y], for a ratio of estimates (p. 809). **confirmed**. Shape values on Fig. 5 are histograms
  only: **read from figure**, not quoted.
- **Not given**: second-order statistics (correlation of the texture in time or between cells "have not yet been
  established", Sec. III-C, p. 804); multipath only qualitatively (more Rayleigh-like; K is closed under addition
  only for equal scale parameters, Sec. III-B/C).

## 2. [AL02] App. B: the estimator they use

- MME on the envelope, eqs. (26)-(39), pp. 810-811: sample moments m1 = mean(Y), m2 = mean(Y^2) (26)-(27);
  m2 = lambda alpha (29); alpha from m2 / m1^2 = 4 alpha Gamma^2(alpha) / (pi Gamma^2(alpha + 1/2)) (31), solved by
  Newton-Raphson on g(alpha) (33)-(35), starting from alpha_0 = 1 / (4 ln(pi m2 / (4 m1^2))) (38); Stirling form
  (37) for alpha > 20. h(alpha) falls monotonically to 4 / pi, so there is **no solution when
  m2 / m1^2 <= 4 / pi** (p. 811); then alpha = 100 is set (Sec. IV-B, p. 807). **confirmed**.
- Choice of estimator (p. 810, citing Joughin, Percival and Winebrenner 1993): "the MLE performed best when alpha
  was small with Raghavan's method being nearly equivalent and ... when alpha is large the MME using the first two
  moments performs best with the MLE being nearly equivalent". **via secondary**.
- Cramer-Rao bound, eqs. (40)-(49), pp. 811-812: CRLB ~ alpha^2 / (n (1 + 2 / alpha)) ~ alpha^2 / n for large alpha,
  n the number of independent samples. **confirmed**. Ours from it: the relative standard deviation of any
  unbiased shape estimate is at least about 1 / sqrt(n_independent).
- **Not given**: a bias formula or correction for finite n, or for correlated samples.

## 3. [LA99]: the measurements

- Sonar and geometry, pp. 1308-1309: 80 kHz, 20 deg rotationally symmetric beam, 1 ms sinusoid (1 kHz effective
  bandwidth), matched filtered and resampled at 20 kHz; transducer 5-9 m above the seabed; 200 pings at 1 per
  second per site, four tilt angles; grazing 10-80 deg in 20 deg bins; only echo where two-way beam loss < 6 dB and
  noise >= 10 dB below the signal. 14 sites, 17-90 m deep, around Sardinia and Sicily. **confirmed**.
- Resolution cell, eq. (1), p. 1308: A = phi R (sqrt((R + c tau / 2)^2 - H^2) - sqrt(R^2 - H^2)), phi the
  equivalent two-way horizontal beamwidth, H the height, R the slant range. **confirmed**. (Ours: the same flat
  annulus-sector area as `sim/reverb.py` `k_cell_area`.)
- Independence, p. 1309: samples decimated to the correlation width (every 15th point) before the statistics;
  Mann-Whitney test (5 %) for stationarity across grazing angle and ping. **confirmed**.
- Distributions, Table I, p. 1310: K PDF 4 / (sqrt(alpha) Gamma(nu)) (x / sqrt(alpha))^nu K_{nu-1}(2 x / sqrt(alpha));
  K CDF 1 - [1 / (Gamma(nu) 2^(nu-1))] (2 x / sqrt(alpha))^nu K_nu(2 x / sqrt(alpha)), x the amplitude, **alpha the
  scale, nu the shape**. **confirmed** (the CDF's grouping of Gamma(nu) 2^(nu-1) in the denominator is our reading
  of the typesetting; it is the one that makes the CDF 0 at x = 0). Ours: with x^2 = I and unit mean intensity
  (alpha = 1 / nu) the exceedance is 2 / Gamma(nu) (nu I)^(nu/2) K_nu(2 sqrt(nu I)), which is
  `k_clutter_fit.k_exceedance`.
- K parameters by method of moments "matching the mean and variance" (p. 1309); Weibull by ML; Rayleigh mixture
  by EM. **confirmed**.
- KS p-values, Tables II-V (60-80, 40-60, 20-40, 10-20 deg): non-Rayleigh mostly at high grazing; K and the
  Rayleigh mixture fit most sites. Scintillation index (5), Fig. 8: SI falls towards 1 as the ensonified area grows
  from about 5 to 13 m^2 (axis range **read from figure**). Conclusion (p. 1315): for patchy seafloors, the smaller
  the resolution cell, the more non-Rayleigh the reverberation. **confirmed**.

### 3.1 Printed K shapes, [LA99] Table VI, p. 1314 (nu, the second number of the K column), 80 kHz

| Station | Bottom (Tables II-V) | 60-80 deg | 40-60 deg | 20-40 deg | 10-20 deg |
| --- | --- | --- | --- | --- | --- |
| RR04 | sand/shell | 10.35 | 30.20 | 100.0 | - |
| RR05 | coarse sand | 9.224 | 100.0 | 10.86 | 100.0 |
| RR06 | posidonia | 1.797 | 2.654 | 100.0 | - |
| RR07 | mud | 6.086 | 24.03 | 100.0 | 100.0 |
| RR08 | mud | 20.21 | 16.50 | 48.07 | 41.90 |
| RR09 | mud | 16.01 | 21.65 | 100.0 | 100.0 |
| RR10 | sand/shell | 100.0 | 100.0 | 45.89 | 61.68 |
| RR11 | sand/shell | 37.49 | 100.0 | 27.23 | - |
| RR12 | medium sand | 0.769 | 2.970 | 17.29 | 24.18 |
| RR13 | shells | 1.747 | 4.128 | 9.470 | 80.01 |
| RR14 | sand/shell | 0.899 | 3437 | 5.159 | - |
| RR15 | sand/shell | 0.846 | 10.62 | 11.86 | - |
| RR16 | mud | 3.363 | 9.515 | 100.0 | - |
| RR17 | mud | 5.350 | 8.137 | 16.74 | - |

**confirmed** (printed). 100.0 is the value the MME takes when it has no solution (a Rayleigh-like window; the rule
is printed in [AL02] p. 807; that [LA99] used the same rule is ours, inferred from the repeated 100.0). One
frequency only (80 kHz): there is no frequency dependence in either paper.

Ours, from the table: shapes below 3 occur only at 40-80 deg grazing (RR06, RR12, RR13, RR14, RR15: 0.769 to
2.970); at 20-40 deg the smallest is 5.159 (RR14) and at 10-20 deg 24.18 (RR12); half or more of the windows at
10-40 deg are Rayleigh-like (100.0).

## 4. Our code against the papers

| Item | Ours | Papers | Verdict |
| --- | --- | --- | --- |
| Shape convention | `k_shape` nu, texture Gamma(nu, 1/nu) times exponential speckle (`sim/reverb.py` `CellTexture`, `WorldTexture`; `k_clutter_fit`) | [AL02] alpha (7), (12)-(13); [LA99] nu, Table I | same; `test_our_shape_is_the_papers_alpha` |
| `<I^2>/<I>^2 = 2 (1 + 1/nu)` (`nu_from_moment`) | moment cross-check | [AL02] (48) SI = 1 + 2/alpha | confirmed |
| Var(ln I) = psi'(1) + psi'(nu) (`nu_from_log_variance`, our primary estimate) | log statistic | not in either paper | ours (standard for a product of independent gamma and exponential) |
| K exceedance (`k_exceedance`, KS) | 2/Gamma(nu) (nu x)^(nu/2) K_nu(2 sqrt(nu x)) | [LA99] Table I CDF with scale 1/nu | confirmed |
| `k_median_ratio` | median of unit-mean K intensity over ln 2 | median not printed; the CDF it inverts is [LA99] Table I | CDF confirmed, the median ours |
| Shape against cell | fixed `k_shape` by default; opt-in `scatterers_per_m2` / `patches_per_m2` give alpha = n/2 or n per cell from the cell area by range (D-196, `sonar-6fc`) | [AL02] (15), (19), Sec. IV | already implemented as opt-in; no new key needed |
| Correlated texture (`correlation_length_m`) | world-frame gamma texture of e^-1 length L | no second-order statistics ([AL02] p. 804) | ours |
| Estimator | log-variance shape, bootstrap CI over pings and bearing blocks | MME ([AL02] App. B, [LA99] p. 1309); MLE for small alpha (via secondary) | different; no correction printed |

**The +0.46 bias of the hidden-K test** (k_shape 2.96, CI 2.62-3.47, truth 2.5; `sonar-s9mc`): nothing in either
paper corrects it. Two things in them bear on it: (a) [LA99] decimates to independent samples, and [AL02]'s bound
is in independent samples; our bootstrap resamples pings and bearing blocks, but the world-fixed texture is shared
by all pings and is correlated over 10 m, so the effective number of independent texture samples is far smaller
than the pixel count and the CI is too narrow (ours); (b) the shape estimate is a non-linear function of a sample
statistic, so it is biased for finite samples ([AL02] p. 809 makes the Jensen argument for a ratio of estimates).
Measured over seeds, see `docs/tasks/PROJECT_AUDIT_2026_12.md` item K. **Cause found and fixed afterwards, not from
these papers (ours):** the Rayleigh noise share of the band's rows (shape about nu / s^2); the row-share correction
brings the five-seed mean from 2.96 to 2.51. [AL02] Sec. III-B's remark that K is closed under addition only for
equal scale parameters is the qualitative form of this: K plus Rayleigh is not K of the same shape.

## 5. What our scenes and the calibration should cover

- Scene values: `fls_120k_cluttered_seabed` `k_shape: 3.0` and the hidden-K test's 2.5 lie inside the printed
  range (0.769 to 100) but where [LA99] saw them only at 40-80 deg grazing with cells of several square metres. Our
  FLS seabed is seen at about 5-20 deg grazing with cells of order 0.1 m^2 (120 kHz, 20 kHz of band, about 1 deg
  beams; ours). By [AL02] (shape proportional to cell area) a much smaller cell gives a much smaller shape for the
  same seabed, so 2.5-3.0 is plausible for a patchy bed, but no printed density lets us compute it: the value stays
  "ours, illustrative", as the scene header says.
- Range the calibration must recover (ours, from Table VI): from below 1 (0.769) to Rayleigh-like; the estimator
  reports Rayleigh above 30 (`RAYLEIGH_NU`). `test_k_shape_from_known_compound_k_frames` covers 0.8, 1.0, 2.5 and
  6.0.

## 6. Not verified

- The grouping of the [LA99] Table I CDF denominator (typesetting), as said in section 3.
- Joughin et al. (1993) and Raghavan (1991) were not read (via secondary only).
- Values on [AL02] Figs. 5-6 and [LA99] Fig. 8 are read from figures only and are not used.
