# Three-dimensional propagation in a wedge: Buckingham (1987), extracted for the 3-D tracer

**[B87]** M. J. Buckingham, "Theory of three-dimensional acoustic propagation in a wedgelike ocean with a penetrable
bottom", J. Acoust. Soc. Am. 82 (1), 198-210 (July 1987); MIT Department of Ocean Engineering; received 14 July 1986,
accepted 30 March 1987 (all printed on the pages). Supplied by the owner (2026-12-08); not in the repository. 13 pages
including the Appendix, read from the page images. (The owner's message named it "... in a wedge domain with perfectly
reflecting boundaries"; the PDF's title is the one above. The perfect-wedge paper is [B87]'s ref. 6, Buckingham, NATO
ARW proceedings 1984 / NRL Report 8793, not read.)

Status words as in `docs/REFERENCES.md`: **confirmed** = read on the page image of [B87]; **ours** = our derivation or
computation. Used by `tests/python/test_own_rays3d.py::test_perfect_wedge_mode_coefficients_against_buckingham` and
`docs/tasks/OWN_RAYS_3D.md` section 4.

## 0. What is wrong, missing or risky (read first)

1. [B87] is about the **penetrable** wedge; its solution there is approximate (an "effective" perfect wedge whose apex is
   displaced, eqs. (23)-(25), and a cut-off on the image integral, eqs. (32), (35)). We use only what it states for the
   **perfect** wedge (pressure-release surface and bed), which it calls exact for wedge angles that are submultiples of
   pi (p. 202): eqs. (28)-(31). The penetrable-wedge formulas are not used.
2. The shadow edge eq. (37b) comes from an approximation with a Bessel function (eq. (36), "does not accurately represent
   the phase ... does provide a valuable insight", p. 203): it locates the edge; it is not a level to test against.
3. Figure values (Figs. 5-8: theta0 = 2 degrees, k1 r' = 1e4) were not read off to numbers; nothing here quotes them.

## 1. What is used

- **Geometry** (Fig. 1, eqs. (1)-(2), p. 200; confirmed): cylindrical coordinates about the apex; r the range out from the
  apex, theta the angular depth from the surface, z the distance parallel to the apex; theta0 the wedge angle. Ours:
  our wedge's apex runs along y (east), so [B87]'s z is our y and r = (x^2 + depth^2)^(1/2), theta = atan(depth / x).
- **Modes of the perfect wedge**: sin(mu theta), mu = m pi / theta0 (eqs. (26), (29); confirmed).
- **The field**: phi1 = (Q / theta0) sum_m I_mu(r, r', z) sin(mu theta) sin(mu theta') (eq. (28); confirmed), with, for the
  perfect wedge, I_mu = (1 / 2 pi R0) int_{-pi}^{pi} cos(mu sigma) exp{-j k R0 [1 - 2 a cos sigma]^(1/2)} /
  [1 - 2 a cos sigma]^(1/2) d sigma (eq. (30); confirmed), R0 = (r^2 + r'^2 + z^2)^(1/2), a = r r' / R0^2 (eqs. (31a, b);
  confirmed). The integrand is a spherical wave from a virtual image on the circle of radius r' about the apex in the
  plane z = 0 (p. 203; confirmed). Time dependence exp(+j omega t) (eq. (39a); confirmed), as the suite's.
- **The finite sine transform** phi1s(m) = int_0^theta1 phi1 sin(v1 theta) d theta (eq. (5a); confirmed): projecting a field
  on the arc r at fixed z gives (Q / 2) I_mu sin(mu theta') (ours, from (28) and the orthogonality of the sines), so
  I_mu = (2 / sin(mu theta')) phi1s / Q; with the suite's pressure re 1 m, phi1 / Q = p / (4 pi) (ours; the test checks
  it: the exact image sum projected this way equals eq. (30) to 2e-9 relative).
- **Across-slope shadow of a mode**: z_s = [(k r r' / mu)^2 - r^2 - r'^2]^(1/2), a hyperbola (eq. (37b); confirmed);
  energy of the mode only for |z| < z_s.

## 2. What we measured (ours)

Wedge pi / 6, k = 0.1 m^-1, r' = 600 m, theta' = theta0 / 3, r = 300 m: eq. (30) and the image sum agree to 2e-9 at every
z; our tracer's mode 1 within 0.2 % at 2 km and within 4 % from 1 to 3.5 km; mode 2 falls past z_s = 1342 m to 2-3 % of
its peak (the tracer's floor) while eq. (30) goes on falling (`docs/tasks/OWN_RAYS_3D.md` section 4.2).
