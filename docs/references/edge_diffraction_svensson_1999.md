# Edge diffraction by secondary edge sources: Svensson, Fred and Vanderkooy (1999), read for the mesh targets

**[SFV99]** U. P. Svensson, R. I. Fred and J. Vanderkooy, "An analytic secondary source model of edge diffraction
impulse responses", J. Acoust. Soc. Am. 106 (5), 2331-2344, November 1999 (title, authors, journal, volume, issue,
month and pages as printed; received 14 July 1997, revised 18 June 1999, accepted 19 July 1999). Supplied by the
owner; all rights reserved; not in the repository. 14 pages, read from the page images. Issue `sonar-r6hk`.

Status words as in `docs/REFERENCES.md`. Our code: `python/gpusonar/sim/edge_diffraction.py`; tests
`tests/python/test_edge_diffraction.py`.

## 0. What matters for the simulator (read first)

1. **The model is geometric acoustics plus edge diffraction, not physical optics plus a correction.** The impulse
   response of a plane-faced object is h_GA (direct sound and specular images) plus h_diffr (Sec. I, p. 2332,
   `confirmed`). The paper's introduction states that the Kirchhoff diffraction approximation (what physical optics
   does at an edge) "leads to large errors, not only for low frequencies but also for high frequencies in certain
   directions" (p. 2331, `confirmed`, with its references 9 and 10, `via secondary`). So the edge term cannot simply
   be added to our physical-optics facets: their own edge contribution would be counted twice. Our opt-in mode
   replaces physical optics by geometric acoustics (each facet's specular image) plus first-order edge diffraction
   for that mesh (`ours`: the combination; the decomposition is [SFV99]'s).
2. **Rigid (or soft) wedges, first order is exact for an infinite wedge, finite edges by truncating the edge
   integral.** The first-order secondary-source integral reproduces the Biot-Tolstoy infinite-wedge solution exactly
   (Sec. I.B), and a finite edge contributes the part of the integral over its own length (eq. (21)); the two
   branches either side of the apex point contribute equally (eqs. (17)-(20)). Second-order diffraction (eq. (37))
   is not built here; the paper's plate example needs it at large receiver angles (Fig. 12, p. 2342: figure).
3. **Frequency-independent element amplitudes.** Each element's contribution is a delayed, scaled impulse
   (eq. (35)), so an edge element is a point scatterer with a real amplitude in our simulator: it takes the delay
   and the 1 / (m l) spreading of its two legs like any other scatterer.

## 1. Geometry and the infinite wedge (`confirmed`)

- Fig. 1 (p. 2332): wedge along z, cylindrical coordinates (rS, thetaS, zS = 0) of the source and (rR, thetaR, zR)
  of the receiver, angles measured from one face through the fluid; open (fluid) angle theta_w; wedge index
  nu = pi / theta_w.
- Fig. 2 (p. 2332): the edge unfolded; m = source-to-edge-point distance, l = edge-point-to-receiver distance,
  apex point A on the shortest path L0 = [(rS + rR)^2 + zR^2]^(1/2), tau0 = L0 / c; signed angles alpha (sin alpha =
  z / m) and gamma (sin gamma = (z - zR) / l).
- Eq. (1): h_diffr(tau) = -(c nu / 2 pi) beta(tau) / (rS rR sinh eta(tau)) H(tau - tau0); eq. (2): beta = beta_++ +
  beta_+- + beta_-+ + beta_--; eq. (3): beta_+-+- = sin[nu(pi +- thetaS +- thetaR)] / (cosh[nu eta(tau)] -
  cos[nu(pi +- thetaS +- thetaR)]); eq. (4): eta(tau) = cosh^-1 {[c^2 tau^2 - (rS^2 + rR^2 + zR^2)] / (2 rS rR)}.
  The Biot-Tolstoy solution (their ref. 1, Biot and Tolstoy 1957) as the paper writes it: `via secondary` for
  Biot-Tolstoy, `confirmed` for the printed form. Source signal q(t) = rho0 A(t) / (4 pi), free field
  h_FF = delta(tau - R / c) / R (p. 2332).
- Eq. (5): the soft (pressure-release) wedge, beta_soft = -beta_++ + beta_+- + beta_-+ - beta_--. Not used.

## 2. Secondary edge sources (`confirmed`)

- Eq. (9): p_diffr(t) = integral over z of q[t - (m + l) / c] D[alpha, gamma, thetaS, thetaR] / (m l) dz, D the
  directivity of the edge source; eqs. (10)-(15) split the integral at the apex z_apex = zR rS / (rS + rR) and
  identify D; eq. (14) the Jacobians (proved in App. A); eq. (16) eta in terms of alpha and gamma
  (cosh eta = (1 + sin alpha sin gamma) / (cos alpha cos gamma), App. B).
- Eq. (18): D = -nu beta[alpha, gamma, thetaS, thetaR] / (4 pi); eq. (19):
  h_diffr(tau) = -(nu / 4 pi) beta / (m l) dz / d tau; eq. (20): a finite wedge's middle part is exactly 1/2 of the
  infinite wedge's (both branches equal), against Medwin et al.'s suggested ratio (their ref. 3).
- Eq. (21): the finite edge from z1 to z2: p_diffr(t) = -(nu / 4 pi) integral from z1 to z2 of
  q[t - (m + l) / c] beta / (m l) dz.
- Discrete time (Sec. II): eq. (30) the sample as an integral over the sample's time slot; eqs. (33)-(35): an edge
  element of size dz at z_i contributes dh_i = -(nu / 4 pi) beta(alpha_i, gamma_i, thetaS, thetaR) dz / (m_i l_i),
  placed at n = fs (m + l) / c (or split over adjacent samples); elements smaller than c / fs never spread over more
  than two samples. Eq. (36): cosh(nu eta) = (A^nu + A^-nu) / 2, A = (y^2 - 1)^(1/2) + y, y = [m l + z(z - zR)] /
  (rS rR) (from eq. (A7)).
- The singularity at tau0 needs care (p. 2336: an integrable approximation near tau0, their ref. 14, or high
  sampling rates; the paper used 20 to 40 times the highest frequency of interest). Ours: midpoint elements graded
  geometrically towards the apex point.
- Eqs. (38)-(41): Vanderkooy's earlier discrete model, which equals this one at tau0 only (wrong at low frequency).

## 3. Second order (`confirmed`, not built)

Eqs. (22)-(29) and (37): edge-to-edge diffraction, a double integral over two edges, a factor 1/2 for a path along a
plane (thin plate), triangular pulses per element pair. Needed for plates at large receiver angles (Fig. 12) and
for thick plates (Fig. 7).

## 4. The paper's checks we can reproduce

- **Infinite wedges (Sec. III.A, Figs. 5-6):** a thin plate edge (rS = 0.25 m, thetaS = 15 degrees, zS = 0; R1 at
  rR = 0.25 m, thetaR = 300 degrees; R2 at 196 degrees, 1 degree into the shadow zone), c = 344 m/s, edge extending
  +-5 m. The new model and BTM (Biot-Tolstoy-Medwin, their ref. 3) agree within 0.001 dB (p. 2338, `confirmed`); the
  transfer functions themselves are figures (Fig. 6: figure, not transcribed). Ours: our secondary-source sum
  against our eq. (1), the same geometry (an implementation check: eq. (35) is derived from eq. (1)): within
  0.0002 to 0.0084 dB and 0.012 degrees at 0.2, 2 and 10 kHz for the thin plate (R1, R2) and a 90-degree solid
  corner (`ours`, `tests/python/test_edge_diffraction.py`).
- **Rigid circular disc on axis (Sec. III.B, Table I, p. 2339):** closed form eq. (47),
  h_diffr = -(a + l) / (2 l^2) delta(tau - 2l / c), l = (a^2 + d^2)^(1/2), normalized to the specular reflection
  1 / (2d) and compared with T-matrix results (their ref. 11, `via secondary`):

  | Height d (m) | T matrix (ref. 11) | WA (ref. 11) | Rel. error (%) | Eq. (47) | Rel. error (%) |
  | --- | --- | --- | --- | --- | --- |
  | 1.1 | -1.221 | -1.223 | (-0.16) | 1.238 | (-1.4) |
  | 1.5 | -1.273 | 1.247 | (2.0) | -1.294 | (-1.6) |
  | 3.0 | -1.243 | -1.252 | (-0.7) | -1.249 | (-0.5) |
  | 5.0 | -1.163 | -1.118 | (3.9) | -1.173 | (-0.9) |
  | 10.0 | -1.093 | -1.099 | (-0.5) | -1.094 | (-0.1) |

  Disc radius 1 m. As printed: the eq. (47) value at 1.1 m and the WA value at 1.5 m carry no minus sign; eq. (47)
  gives -d(a + l)/l^2 = -1.2377 at 1.1 m (ours), so the printed "1.238" is a lost sign (probable misprint). "The
  results ... differ at most by 2.3 %, or 0.20 dB, from the reference T-matrix results" (p. 2339). Table II (soft
  disc) and Table III (second order) are not used here. Ours (720-gon disc, the open boundary as edges, elements of
  at most 5 mm): -1.2377, -1.2936, -1.2487, -1.1729, -1.0940 at the five heights, equal to eq. (47) to 4 digits and
  -1.37, -1.62, -0.46, -0.85, -0.10 % from the T-matrix values, the paper's own eq. (47) errors.
- **Rectangular plate (Sec. III.C, Fig. 12):** 0.302 x 1.92 x 0.010 m at 2012 Hz against Cox and Lam's boundary
  element results (their ref. 19): figure only, no printed numbers; not reproducible as a citable value here.

## 5. Assumptions and limits (`confirmed` unless marked)

Rigid (or pressure-release) faces; the wedge faces plane; convex geometries in the paper's examples (Sec. I); first
order only in our code; the edge terms are exact for the infinite wedge at all frequencies and all source and
receiver positions (the advantage over UTD, which is accurate above a frequency, p. 2338). Not covered: elastic or
fluid-loaded faces (a steel hull or a casing is neither rigid nor soft; `ours`), curved edges (the disc is handled
by integrating along the curved edge, eq. (21)), and surface roughness.
