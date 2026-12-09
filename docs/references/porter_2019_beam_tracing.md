# Beam tracing in 2-D and 3-D: Porter (2019), and the BELLHOP / BELLHOP3D documentation, extracted for the 3-D tracer

**[P19]** M. B. Porter, "Beam tracing for two- and three-dimensional problems in ocean acoustics", J. Acoust. Soc. Am.
146 (3), 2016-2029 (September 2019), doi:10.1121/1.5125262; Heat, Light, and Sound Research; CC BY 4.0 (printed on the
pages). Supplied by the owner (2026-12-08); not in the repository. 14 pages read from the page images.

Documentation read for the option list only (prose, not code): **[G24]** M. B. Porter, *BELLHOP3D User Guide* (HLS,
29 October 2024); **[M11]** M. B. Porter, *The BELLHOP Manual and User's Guide: Preliminary Draft* (HLS, 31 January 2011;
the owner's copy). No program source was read.

Status words as in `docs/REFERENCES.md`. Used by `python/gpusonar/sim/own_rays3d.py` and `docs/tasks/OWN_RAYS_3D.md`
(sections 2 and 3).

## 0. What is wrong, missing or risky (read first)

1. [P19] gives the 3-D beam formulas in ray-centred coordinates (eqs. (30)-(38), the rotating trihedral); ours are in
   Cartesian form (paraxial rays dx/dgamma, dp/dgamma). The two are the same quantities projected; we did not
   re-derive [P19]'s compound-matrix form (eqs. (39)-(47)) and do not use it.
2. The jump conditions at interfaces and boundaries (eqs. (48)-(54)) are printed there after Popov and Pšenčík (1978) and
   Červený and Pšenčík (1979), whose sources we did not open; ours (`docs/tasks/OWN_RAYS_3D.md` section 2.3) are derived
   independently and checked against neighbouring rays (4.4e-5).
3. [P19]'s 3-D test cases (section IV) compare BELLHOP3D with an analytic perfect-wedge solution and with PE solutions;
   their figures are not read off to numbers here.

## 1. What is used (confirmed: read on the page)

- 3-D ray equations and initial conditions, eqs. (24)-(29) (p. 2021).
- Dynamic ray equations dp/ds = -C q / c^2, dq/ds = c p with the 2 x 2 matrix C of second derivatives in the two normal
  directions, eqs. (33)-(34) (p. 2022); geometric-beam initial conditions q = 0, p = I, eq. (55) (p. 2024).
- Geometric hat beam in 3-D: W = (1 - a)(1 - b) for |a|, |b| < 1 with Q (a, b)^T = (m, n)^T, eqs. (56)-(58); amplitude
  A(s) = c(s) / (c(0) |Q(s)|^(1/2)), eq. (59); free space q1 = q2 = c0 s, A = 1 / s, eq. (60) (p. 2024).
- Geometric Gaussian beam in 3-D: W = exp(-(a^2 + b^2) / 2), A reduced by 2 pi since the double integral of the Gaussian
  is 2 pi, eqs. (61)-(62) (p. 2025).
- 2-D: geometric hat and Gaussian beams, eqs. (15)-(23); the "stent" (a lower limit on the beam width) (p. 2020).
- Perfect-wedge benchmark inputs (section IV.A, p. 2025): wedge angle 1.2 degrees, pressure-release boundaries, apex at
  y = 0, source (0, -19100, 8) m, receiver depth 80 m, 10 Hz, 1500 m/s.
- [G24]: N x 2-D `'2'` and 3-D `'3'` modes (III.A); run types R, C, I, S (III.E, III.G, IV.H); bathymetry `'R'` grid as
  two triangles per rectangle (III.B); altimetry "exactly the same capability" (III.B); hexahedral SSP `'H'` with a
  `.ssp` file (III.C: trilinear, as quoted in `docs/tasks/OWN_RAYS_3D.md` 2.1); bottom type per (x, y), `'RL'` (III.D);
  four beam types (II.A); minimum width of one wavelength (II.C).
- [M11]: coherent, semi-coherent, incoherent TL (section 4.1: the semi-coherent option puts "a Lloyd mirror pattern in
  for the source beam pattern" and throws away the phase); the source beam pattern `.sbp` of angle-level (dB) pairs and
  the RunType third letter `'*'` (section 4.2).
