# Beam tracing: Porter and Bucker (1987), Porter (2019), the BELLHOP manual and HLS-2021-01, extracted for the own tracer

**[PB87]** M. B. Porter and H. P. Bucker, "Gaussian beam tracing for computing ocean acoustic fields", J. Acoust. Soc.
Am. 82 (4), 1349-1359 (1987). **[P19]** M. B. Porter, "Beam tracing for two- and three-dimensional problems in ocean
acoustics", J. Acoust. Soc. Am. 146 (3), 2016-2029 (2019) (CC BY). **[BM]** M. B. Porter, "The BELLHOP Manual and User's
Guide: Preliminary Draft", Heat, Light, and Sound Research (31 January 2011; a 2019 revision also read). **[PP21]**
J. C. Peterson and M. B. Porter, "A Robust Interpolant for use in Acoustic Propagation Modeling", HLS Research report
HLS-2021-01 (2021). [PB87], [P19] and the 2011 [BM] supplied by the owner; not in the repository. Read from the text of
the PDFs (sonar-pygu, 2026-12-08). No Bellhop source was read.

Status words as in `docs/REFERENCES.md`: **confirmed** = read in the source named; **ours** = our choice or derivation.

| What | Where | Used in `python/gpusonar/sim/own_rays.py` | Status |
| --- | --- | --- | --- |
| p-q equations dq/ds = c p, dp/ds = -(c_nn / c^2) q; c_nn = c_rr N_r^2 + 2 c_rz N_r N_z + c_zz N_z^2 | [PB87] Eqs. 2-4, p. 1350; [P19] Eq. 11 | `_derivs` (the tracer's dynamic ray tracing since D-350, before cited via secondary) | confirmed |
| Paraxial beam u = A sqrt(c / (r q)) exp(-i omega [tau + 0.5 (p / q) n^2]); branch of the root continuous by counting q's crossings of the negative imaginary axis | [PB87] Eqs. 5, 7, p. 1350 | `_cerveny_arrivals` | confirmed |
| Beam radius L = sqrt(-2 / (omega Im(p / q))), curvature K = -c Re(p / q) | [PB87] Eq. 9; [P19] Eqs. 12-13 | `_cerveny_arrivals` (reach, five radii: [PB87] Sec. V) | confirmed |
| Initially flat beam p(0) = 1, q(0) = i eps; space-filling eps = 2 c0^2 / (omega d_alpha^2) | [PB87] Eqs. 10, 14, p. 1351 | `_cerveny_arrivals` (d_alpha per ray on our graded fan: ours) | confirmed |
| Point-source expansion: weight d_alpha (1 / c0) exp(i pi / 4) sqrt(q(0) omega cos(a) / (2 pi)) | [PB87] Eqs. 18-19, p. 1351 | `_cerveny_arrivals` | confirmed |
| Near-grazing reflection correction N = 4 (c_z / c) p^2 / zeta, "found empirically" | [PB87] Eq. 22 | not used (the tracer's own boundary p jump, D-350) | confirmed (not used) |
| Geometric beams: width W = |q| d_alpha (hat or Gaussian), ray amplitude sqrt(cos(a) c / (r q)); Gaussian shape exp(-(n / W)^2 / 2) with amplitude divided by sqrt(2 pi); a "stent" (lower width limit) at caustics | [P19] Eqs. 18-23, pp. 2019-2020 | `_hat_arrivals`, `_gauss_arrivals` (the stent value, the Fresnel zone sqrt(lambda r / pi), and the energy kept when it acts: ours) | confirmed (form); ours (stent) |
| Semicoherent TL: "a Lloyd mirror pattern in for the source beam pattern, but throwing away the phase of the rays" | [BM] Sec. 4.1 | `lloyd_mirror_factor` (the factor 2, not 4: ours, fixed against Bellhop) | confirmed (definition) |
| Source beam pattern file `.sbp`: count, then angle (deg) and level (dB) pairs | [BM] Sec. 5 | `check_source_pattern`, `pattern_gain` | confirmed |
| Beam-type line "'MS' epmult Rloop" and "NImage IBWin 'P'" after the box line for paraxial beams | [BM] Sec. 6, Dickins example, lines 48-49 | the Bellhop black-box run in `test_own_rays_boundaries.py` (meaning of the letters not documented) | confirmed (format only) |
| Smoother monotone PCHIP: clamped-spline interior slopes, three-point end slopes (Eqs. 10-11), de Boor-Swartz caps | [PP21] Sec. IV | `pchip_slopes` | confirmed |
| Test case: n^2-linear downward-refracting profile c = C0 / sqrt(1 - 2 gamma z / C0), C0 = 1677.3319 yd/s, gamma = -1.2286762 1/s, 2 kHz, source and receiver 66.7 yd (Pedersen and Gordon) | [PB87] Sec. VI, Eq. 26 | not reproduced this wave (the paper prints figures, no numbers) | confirmed (inputs) |
