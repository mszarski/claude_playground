"""Our own 2-D eigenray tracer for the `eigenray` tier (`propagation.paths: own`, the default since D-361 / D-379; sonar-1b94).

The owner, 2026-12-04: "An own curved-ray tracer that matches Bellhop, so the long-range simulation does not depend
on a GPL program", and "Keep bellhop support though, for credibility": since D-361 (all 35 shipped `eigenray`
scenarios) and D-379 (`make_eigenray_provider`), `paths: own` is the `eigenray` tier's default provider, making the
arrivals on the tier's range-depth grid in C++20 (`libs/sim/src/own_rays.cpp`) or NumPy and keeping everything else of
the tier as it is (the grid and its lookup, the arrival floor and cap, the wind-speed surface loss, the per-bearing
sections of D-308, reverberation over relief). `paths: bellhop` swaps in the external Fortran Bellhop program and stays
the permanent credibility oracle (`tools/own_rays_vs_bellhop.py` and `tests/python/test_own_rays_vs_bellhop.py`).

Clean room: written from the open literature only; no Bellhop, Bellhop3D or bellhopcxx source was read. Bellhop is
run as a black box and its public file formats (the `.env` / `.arr` the tier already writes and reads) are the only
thing taken from it. Sources, in the status words of docs/REFERENCES.md:

- Ray equations in arclength s, (r, z) with z down: dr/ds = c xi, dz/ds = c zeta, dxi/ds = -c_r / c^2,
  dzeta/ds = -c_z / c^2, dtau/ds = 1 / c (Jensen, Kuperman, Porter, Schmidt, "Computational Ocean Acoustics", 2nd ed.,
  ch. 3, the ray equations in cylindrical coordinates: via secondary, the standard form).
- Dynamic ray tracing in ray-centred coordinates: dq/ds = c p, dp/ds = -(c_nn / c^2) q, c_nn the second derivative of
  c along the ray normal; q(0) = 0, p(0) = 1 / c_s for a point source (Porter and Bucker (1987) JASA 82, Eqs. 2-4, and
  the ray equations Eq. 1: confirmed, read in the owner's copy, sonar-pygu, docs/references/porter_beams.md; Cerveny,
  "Seismic Ray Theory" (2001), ch. 4: via secondary). The interface and boundary jumps of p
  below are ours (derived in docs/PHYSICS_NOTES.md Sec. 51 as limits of a smooth transition: the delta function of
  c_nn integrated across the crossing).
- Amplitude, pressure re 1 m (the suite's convention): |A|^2 = (c_r / c_s) cos(a_s) / (r |q|) (energy in a ray tube
  of launch width da and azimuthal width dphi: ours, the same conservation as sim/refraction.py's
  (c_r / c_s) cos(a_s) / (R |dX/da| |sin a_r|), since q = dX/da sin a_r for a depth-only profile).
- Caustic phase: each zero of q multiplies the arrival by +j in the suite's exp(+i omega t) convention (the -pi/2 per
  caustic of the ray literature, JKPS ch. 3, conjugated; one passage measured right against SPARC in D-343). q is kept
  CONTINUOUS through boundary reflections (no mirror flip), so its sign changes are caustics only.
- Eigenrays from a fan: neighbouring rays of one bounce history that bracket a receiver depth at a receiver range
  give one arrival, interpolated between them (the ray-pair interpolation standard in ray codes; ours as written).
- Boundary coefficients: the suite's own (sim/propagation.py rayleigh_reflection, layered_reflection), at the grazing
  angle against the local boundary segment.

What is NOT carried (refused loudly, never ignored): the analytic profile 'A' (refused by OceanEnvironment: no data
form). Everything else of OceanEnvironment is: one profile or a
range-dependent field (Bellhop's 'Q', bilinear), piecewise-linear bathymetry and altimetry held flat beyond their ends,
fluid, elastic and layered bottoms, and (opt-in, sonar-pygu) `ssp_interpolation` N (n2-linear), S (not-a-knot cubic
spline) and P (PCHIP, Peterson and Porter HLS-2021-01) for one profile: N held as fine c-linear layers
(`resample_profile`), S and P traced as the cubic they are in each knot interval (sonar-nye6, `cubic_profile_coefficients`).
Water volume absorption is not in the paths (the kernel applies it, as for Bellhop's arrivals, whose `.env` the tier
writes without a volume-attenuation option); nor in `transmission_loss`.

Opt-in additions (sonar-pygu; docs/tasks/OWN_TRACER_CAPABILITIES.md, the option-by-option matrix against Bellhop's
documentation): `transmission_loss` (coherent, incoherent, semicoherent TL on a grid; tools/own_rays_tl.py), the
`gaussian` construction (geometric Gaussian beams, `_gauss_arrivals`), the `cerveny` construction (paraxial beams of
Porter and Bucker 1987, `_cerveny_arrivals`), a source beam pattern (`own_source_pattern`, refused by the simulator
beside a transmitter with its own pattern), a line source (`source_type="line"`), the surface options rigid /
halfspace / table (`TopTable`), rigid and vacuum bottoms, range-dependent geoacoustics (`BottomTable`), attenuation
units (OceanEnvironment). Not built (no option exists, so nothing is ignored): beam shift, the power-law unit 'm',
biological volume attenuation.
"""

from __future__ import annotations

import numpy as np

from .bellhop import Arrivals, BellhopError, BellhopProvider, OceanEnvironment

PROGRAM = "own"


class OwnRaysError(BellhopError):
    """A feature the own tracer does not carry (it refuses rather than ignore it)."""


# --- the medium ------------------------------------------------------------------------------------------------------

class Medium:
    """c(r, z) as the tier hands it to Bellhop: one c-linear profile, or profiles at ranges `sr` on one depth grid,
    linear in depth within each and linear in range between them (the end profiles held outside), and piecewise
    linear surface and bed held flat beyond their ends. Every range where anything changes (a profile range, a
    bathymetry or altimetry point) is a breakpoint of `rb`; between two breakpoints the medium is bilinear in (r, z)
    and the boundaries are straight."""

    def __init__(self, env: OceanEnvironment, r_box: float, bed: str = "linear"):
        if env.ssp_interpolation not in ("C", "S", "N", "P"):
            raise OwnRaysError(f"paths: own: ssp_interpolation {env.ssp_interpolation!r} is not carried (C c-linear, N n2-linear, "
                               "S cubic spline, P PCHIP); use the Bellhop program for it")
        # P no longer warns (sonar-nye6): its summer-mud gap to Bellhop's 'P' (-0.68 dB, p90 2.8 dB) was Bellhop's
        # unconverged automatic step and beam count; against Bellhop at STEP 0.5 m and 80000 beams +0.02 dB, p90 0.26 dB
        sec = env.section()
        self.resampled = env.ssp_interpolation != "C"
        # S / P (sonar-nye6): the profile's own cubic in each knot interval, traced as it is: c, c_z and c_zz of the same
        # piecewise cubic (`cubic_profile_coefficients`), no layers between the knots
        self.curved = False
        curve = None
        if sec is None:
            z, c = env.profile()
            sr, zg, cm = np.array([0.0]), np.asarray(z, float), np.asarray(c, float)[None, :]
            if env.ssp_interpolation in ("S", "P"):
                self.curved = True
                curve = cubic_profile_coefficients(zg, cm[0], env.ssp_interpolation)
                # the knots and the curve's own extremes set the fan's refinement (`launch_angles`)
                self.knot_cm = np.concatenate([cm[0], curve[3]])[None, :]
            elif self.resampled:
                # N (sonar-pygu): the profile's own curve, held as fine c-linear layers (SSP_SUBDIVIDE a knot interval)
                self.knot_cm = cm
                zf, cf = resample_profile(zg, cm[0], env.ssp_interpolation)
                zg, cm = zf, cf[None, :]
        else:
            sr, zg, cm = (np.asarray(v, float) for v in sec)
        self.sr, self.zg, self.cm = sr, zg, cm
        if not self.resampled:
            self.knot_cm = cm
        if self.curved:
            # c = c_k + g_k dz + a_k dz^2 / 2 + b_k dz^3 / 6 in layer k (dz from its top knot): g the curve's slope at the
            # knot (not the chord), a its second derivative there, b its (constant) third derivative in the layer
            self.gm, self.am, self.bm = (v[None, :] for v in curve[:3])
        else:
            self.gm = np.diff(cm, axis=1) / np.diff(zg)[None, :]          # [n_sec, n_layer]
        self.depth = float(env.depth)
        self.r_box = float(r_box)
        if env.bathymetry is not None:
            b = np.asarray(env.bathymetry, float)
            self.bed_r, self.bed_z = b[:, 0], b[:, 1]
            if bed == "smooth":
                self.bed_r, self.bed_z = smooth_profile(self.bed_r, self.bed_z)
            elif bed != "linear":
                raise OwnRaysError(f"paths: own: own_bed {bed!r}: linear or smooth")
        else:
            self.bed_r, self.bed_z = np.array([0.0]), np.array([self.depth])
        if env.altimetry is not None:
            a = np.asarray(env.altimetry, float)
            self.top_r, self.top_z = a[:, 0], a[:, 1]
        else:
            self.top_r, self.top_z = np.array([0.0]), np.array([0.0])
        rb = np.unique(np.concatenate([sr, self.bed_r, self.top_r]))
        self.rb = np.concatenate([[-np.inf], rb, [np.inf]])            # interval k: [rb[k], rb[k+1])
        # per interval: the two profiles that bound it and the straight surface and bed (tables, shared with C++)
        k = np.arange(len(self.rb) - 1)
        self.sec = self._sections(k)
        self.top = self._boundary_table("top", k)
        self.bed = self._boundary_table("bed", k)

    # cells
    def range_cell(self, r):
        return np.clip(np.searchsorted(self.rb, r, side="right") - 1, 0, len(self.rb) - 2)

    def depth_cell(self, z):
        return np.clip(np.searchsorted(self.zg, z, side="right") - 1, 0, len(self.zg) - 2)

    def _sections(self, k):
        """(m, m1, r0, dr) of range interval k: the two profiles that bound it (equal beyond the ends)."""
        lo, hi = self.rb[k], self.rb[k + 1]
        mid = np.where(np.isfinite(lo) & np.isfinite(hi), 0.5 * (lo + hi), np.where(np.isfinite(lo), lo + 1.0, hi - 1.0))
        n = len(self.sr)
        m = np.clip(np.searchsorted(self.sr, mid, side="right") - 1, 0, n - 1)
        inside = (mid > self.sr[0]) & (mid < self.sr[-1])
        m = np.where(inside, np.minimum(m, n - 2) if n > 1 else m, np.where(mid <= self.sr[0], 0, n - 1))
        m1 = np.where(inside, m + 1, m)
        r0 = self.sr[m]
        dr = np.where(inside, self.sr[np.minimum(m1, n - 1)] - r0, 1.0)
        return m, m1, r0, dr, inside

    def eval(self, r, z, k, j):
        """c, c_r, c_z, c_rz at (r, z) on range interval k and depth layer j (the cell's bilinear form, also a little
        beyond it: the stepper evaluates it on overshoot)."""
        m, m1, r0, dr, inside = (v[k] for v in self.sec)
        if self.curved:
            # one profile, a cubic in each knot interval (sonar-nye6): no range terms
            dz = z - self.zg[j]
            g, a, b = self.gm[0, j], self.am[0, j], self.bm[0, j]
            c = self.cm[0, j] + dz * (g + dz * (0.5 * a + dz * (b / 6.0)))
            cz = g + dz * (a + dz * (0.5 * b))
            zero = np.zeros(np.shape(c))
            return c, zero, cz, zero
        w = np.where(inside, (r - r0) / dr, 0.0)
        dz = z - self.zg[j]
        ca, cb = self.cm[m, j] + self.gm[m, j] * dz, self.cm[m1, j] + self.gm[m1, j] * dz
        c = (1.0 - w) * ca + w * cb
        cz = (1.0 - w) * self.gm[m, j] + w * self.gm[m1, j]
        cr = np.where(inside, (cb - ca) / dr, 0.0)
        crz = np.where(inside, (self.gm[m1, j] - self.gm[m, j]) / dr, 0.0)
        return c, cr, cz, crz

    def czz(self, z, j):
        """c_zz of a curved profile (S / P, sonar-nye6) in depth layer j; zero in the c-linear layers."""
        if not self.curved:
            return np.zeros(np.shape(z))
        return self.am[0, j] + (z - self.zg[j]) * self.bm[0, j]

    def c_at(self, r, z):
        return self.eval(np.asarray(r, float), np.asarray(z, float), self.range_cell(r), self.depth_cell(z))[0]

    def boundary(self, which: str, k):
        """(z at the interval's left end, slope dz/dr, left end r) of the surface ('top') or bed ('bed') on range
        interval k (flat beyond its points)."""
        t = self.top if which == "top" else self.bed
        return t[0][k], t[1][k], t[2][k]

    def _boundary_table(self, which: str, k):
        rp, zp = (self.top_r, self.top_z) if which == "top" else (self.bed_r, self.bed_z)
        lo, hi = self.rb[k], self.rb[k + 1]
        if len(rp) == 1:
            return np.full(np.shape(k), zp[0]), np.zeros(np.shape(k)), np.zeros(np.shape(k))
        a = np.where(np.isfinite(lo), lo, rp[0] - 1.0)
        b = np.where(np.isfinite(hi), hi, rp[-1] + 1.0)
        za, zb = np.interp(a, rp, zp), np.interp(b, rp, zp)
        slope = np.where((b > a) & np.isfinite(lo) & np.isfinite(hi), (zb - za) / np.where(b > a, b - a, 1.0), 0.0)
        return za, slope, a


def smooth_profile(r, z, spacing: float | None = None):
    """A bed through the same points, smooth (C1): a Catmull-Rom curve through the bathymetry points (each point's
    slope the centred difference of its neighbours'; ours, after the textbook cubic Hermite form), sampled at 1/32 of
    each segment (at most 5 m) and held as short straight segments, so that a vertex of the piecewise-linear bed
    becomes a turn spread over its neighbouring segments (`own_bed: smooth`; an option, compared with PyRAM in
    docs/tasks/OWN_RAYS.md)."""
    r, z = np.asarray(r, float), np.asarray(z, float)
    if len(r) < 3:
        return r, z
    m = np.zeros(len(r))
    m[1:-1] = (z[2:] - z[:-2]) / (r[2:] - r[:-2])
    m[0], m[-1] = (z[1] - z[0]) / (r[1] - r[0]), (z[-1] - z[-2]) / (r[-1] - r[-2])
    rs, zs = [r[0]], [z[0]]
    for k in range(len(r) - 1):
        h = r[k + 1] - r[k]
        n = int(np.clip(np.ceil(h / min(5.0, h / 32.0) if spacing is None else h / spacing), 1, 4096))
        u = np.arange(1, n + 1) / n
        h00, h10, h01, h11 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
        rs.extend(r[k] + u * h)
        zs.extend(h00 * z[k] + h10 * h * m[k] + h01 * z[k + 1] + h11 * h * m[k + 1])
    return np.array(rs), np.array(zs)


SSP_SUBDIVIDE = 32      # c-linear layers per knot interval of an N profile (ours; convergence in test_own_rays_options.py);
#                         S and P are traced as cubics since sonar-nye6 (`resample_profile` still serves them on request)


def spline_second_derivatives(z, c):
    """Second derivatives M at the knots of the not-a-knot cubic spline through (z, c): the third derivative continuous
    across the second and the next-to-last knot (de Boor, A Practical Guide to Splines, ch. 4: via secondary; the
    textbook tridiagonal system otherwise, Press et al., Numerical Recipes, ch. 3.3: via secondary). Three knots: the
    parabola through them; two: the line. The end condition was chosen against Bellhop's 'S' run as a black box (its
    documentation does not name one): on the summer-mud profile the natural spline was 3.6 dB off Bellhop's incoherent
    TL in the median, the clamped one 5.7 dB, not-a-knot 0.07 dB (tests/python/test_own_rays_options.py)."""
    z, c = np.asarray(z, float), np.asarray(c, float)
    n = len(z)
    if n < 3:
        return np.zeros(n)
    h = np.diff(z)
    if n == 3:
        m = 2.0 * ((c[2] - c[1]) / h[1] - (c[1] - c[0]) / h[0]) / (h[0] + h[1])
        return np.full(3, m)
    a = np.zeros((n, n))
    b = np.zeros(n)
    a[0, 0], a[0, 1], a[0, 2] = h[1], -(h[0] + h[1]), h[0]
    a[-1, -3], a[-1, -2], a[-1, -1] = h[-1], -(h[-2] + h[-1]), h[-2]
    for i in range(1, n - 1):
        a[i, i - 1], a[i, i], a[i, i + 1] = h[i - 1] / 6.0, (h[i - 1] + h[i]) / 3.0, h[i] / 6.0
        b[i] = (c[i + 1] - c[i]) / h[i] - (c[i] - c[i - 1]) / h[i - 1]
    return np.linalg.solve(a, b)


def pchip_slopes(z, c):
    """Knot derivatives of the smoother monotone PCHIP of Peterson and Porter, "A robust interpolant for use in
    acoustic propagation modeling", HLS Research report HLS-2021-01 (2021), Sec. IV (confirmed, read): the end slopes
    by the non-centred three-point formula (their Eqs. 10, 11; Fritsch and Butland) with its sign and alpha / beta <= 3
    checks; the interior slopes of the clamped cubic spline through the knots with those ends (the textbook
    tridiagonal system, de Boor ch. 4: via secondary); then at each interior knot: zero where the secant slopes on
    either side differ in sign or vanish, else at most 3 times either secant slope (the de Boor-Swartz rectangle)."""
    z, c = np.asarray(z, float), np.asarray(c, float)
    n = len(z)
    h = np.diff(z)
    dl = np.diff(c) / h
    if n == 2:
        return np.array([dl[0], dl[0]])
    s = np.zeros(n)

    def end(d_near, d_far, h_near, h_far):
        v = ((2.0 * h_near + h_far) * d_near - h_near * d_far) / (h_near + h_far)
        if np.sign(v) != np.sign(d_near):
            return 0.0
        if d_near * d_far < 0.0 and abs(v) > 3.0 * abs(d_near):
            return 3.0 * d_near
        return v
    s[0] = end(dl[0], dl[1], h[0], h[1])
    s[-1] = end(dl[-1], dl[-2], h[-1], h[-2])
    if n > 2:
        a = np.zeros((n - 2, n - 2))
        rhs = np.zeros(n - 2)
        for k, i in enumerate(range(1, n - 1)):
            a[k, k] = 2.0 * (h[i - 1] + h[i])
            if k > 0:
                a[k, k - 1] = h[i]
            if k < n - 3:
                a[k, k + 1] = h[i - 1]
            rhs[k] = 3.0 * (h[i] * dl[i - 1] + h[i - 1] * dl[i])
        rhs[0] -= h[1] * s[0]
        rhs[-1] -= h[n - 3] * s[-1]
        s[1:-1] = np.linalg.solve(a, rhs)
    for i in range(1, n - 1):
        if dl[i - 1] * dl[i] <= 0.0:
            s[i] = 0.0
            continue
        if s[i] / dl[i - 1] > 3.0:
            s[i] = 3.0 * dl[i - 1]
        if s[i] / dl[i] > 3.0:
            s[i] = 3.0 * dl[i]
    return s


def profile_curve(z, c, kind: str, zq):
    """c at depths `zq` of the profile through knots (z, c): 'C' linear in c, 'N' linear in 1 / c^2 (n2-linear, JKPS
    ch. 3: via secondary), 'P' the PCHIP of `pchip_slopes`, 'S' the not-a-knot cubic spline (`spline_second_derivatives`). Held flat outside the knots."""
    z, c, zq = np.asarray(z, float), np.asarray(c, float), np.asarray(zq, float)
    zc = np.clip(zq, z[0], z[-1])
    if kind == "C":
        return np.interp(zc, z, c)
    if kind == "N":
        return 1.0 / np.sqrt(np.interp(zc, z, 1.0 / c ** 2))
    if kind == "P":
        sl = pchip_slopes(z, c)
        i = np.clip(np.searchsorted(z, zc, side="right") - 1, 0, len(z) - 2)
        h = z[i + 1] - z[i]
        u = (zc - z[i]) / h
        h00, h10, h01, h11 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
        return h00 * c[i] + h10 * h * sl[i] + h01 * c[i + 1] + h11 * h * sl[i + 1]
    if kind != "S":
        raise OwnRaysError(f"paths: own: profile interpolation {kind!r}: C, N, S or P")
    m = spline_second_derivatives(z, c)
    i = np.clip(np.searchsorted(z, zc, side="right") - 1, 0, len(z) - 2)
    h = z[i + 1] - z[i]
    u, v = (z[i + 1] - zc) / h, (zc - z[i]) / h
    return u * c[i] + v * c[i + 1] + ((u ** 3 - u) * m[i] + (v ** 3 - v) * m[i + 1]) * h * h / 6.0


def resample_profile(z, c, kind: str, subdivide: int | None = None):
    """The S / N profile as `subdivide` c-linear layers a knot interval (the knots kept exactly). The tracer's p jump
    at each fine layer edge is the integral of c_zz across it (D-350's derivation, docs/PHYSICS_NOTES.md Sec. 51), so
    dynamic ray tracing through the fine layers converges to that of the smooth curve as the layers shrink (ours)."""
    z = np.asarray(z, float)
    subdivide = int(SSP_SUBDIVIDE if subdivide is None else subdivide)
    u = np.arange(subdivide) / float(subdivide)
    zf = np.concatenate([z[k] + u * (z[k + 1] - z[k]) for k in range(len(z) - 1)] + [z[-1:]])
    return zf, profile_curve(z, c, kind, zf)


CURVED_STEP_FRACTION = 1.0 / 16.0   # the largest step on an S / P profile, as a fraction of its scale (ours, sonar-nye6)


def curved_step(med) -> float:
    """The largest automatic step on a curved (S / P) profile: CURVED_STEP_FRACTION of the profile's length scale
    L = sqrt(c_min / max |c_zz|) (the e-folding or oscillation length of a ray's spread about an extreme of c, from the
    dynamic ray equation dp/ds = -c_nn q / c^2; ours). The c-linear layers needed no such limit (straight gradients,
    circular arcs); a cubic does: RK4's error in the bottom-to-bottom cycle range of the summer-mud spline was 0.9 m
    at a 21 m step, 0.008 m at 8 m (tests/python/test_own_rays_spline.py; sonar-nye6)."""
    h = np.diff(med.zg)
    czz = np.maximum(np.abs(med.am[0]), np.abs(med.am[0] + h * med.bm[0]))
    worst = float(np.max(czz)) if czz.size else 0.0
    if worst <= 0.0:
        return np.inf
    return CURVED_STEP_FRACTION * float(np.sqrt(np.min(med.cm) / worst))


def cubic_profile_coefficients(z, c, kind: str):
    """The 'S' or 'P' profile as the cubic it is in each knot interval k: (g, a, b, extremes) with
    c(z) = c_k + g_k dz + a_k dz^2 / 2 + b_k dz^3 / 6, dz = z - z_k: g and a the curve's first and second derivatives
    at the interval's top knot, b its third derivative (constant in the interval), and `extremes` the speeds at the
    curve's interior maxima and minima (where c_z = 0 inside an interval). The same curve as `profile_curve` (the
    not-a-knot spline's second derivatives M: g = (c_k+1 - c_k) / h - h (2 M_k + M_k+1) / 6, a = M_k,
    b = (M_k+1 - M_k) / h; PCHIP's Hermite cubic from its knot slopes), so the tracer's c, c_z and c_zz are one curve
    and its derivatives (ours, sonar-nye6; the textbook cubic forms, Press et al. ch. 3.3: via secondary)."""
    z, c = np.asarray(z, float), np.asarray(c, float)
    h = np.diff(z)
    d = np.diff(c) / h
    if kind == "S":
        m = spline_second_derivatives(z, c)
        g = d - h * (2.0 * m[:-1] + m[1:]) / 6.0
        a = m[:-1].copy()
        b = (m[1:] - m[:-1]) / h
    elif kind == "P":
        sl = pchip_slopes(z, c)
        g = sl[:-1].copy()
        a = 2.0 * (3.0 * d - 2.0 * sl[:-1] - sl[1:]) / h
        b = 6.0 * (sl[:-1] + sl[1:] - 2.0 * d) / h ** 2
    else:
        raise OwnRaysError(f"paths: own: cubic profile {kind!r}: S or P")
    ext = []
    for k in range(len(h)):
        # roots of c_z = g + a dz + b dz^2 / 2 strictly inside (0, h_k)
        roots = np.roots([0.5 * b[k], a[k], g[k]]) if abs(b[k]) > 0.0 else (np.array([-g[k] / a[k]]) if a[k] != 0.0 else [])
        for t in np.atleast_1d(roots):
            if np.isreal(t) and 0.0 < float(np.real(t)) < h[k]:
                t = float(np.real(t))
                ext.append(c[k] + t * (g[k] + t * (0.5 * a[k] + t * b[k] / 6.0)))
    return g, a, b, np.array(ext, dtype=float)


# --- the bottom ------------------------------------------------------------------------------------------------------

class BottomTable:
    """The bottom's plane-wave coefficient (exp(+i omega t)) at a grazing angle, from a fine table of |R| and the
    unwrapped phase (the suite's rayleigh_reflection / layered_reflection, as write_brc tabulates them for Bellhop's
    `.brc`), interpolated linearly.

    Opt-in (sonar-pygu): `bottom_boundary` rigid (+1) or vacuum (-1) in place of the half-space; `geoacoustics_by_range`
    (Bellhop's 'LL' `.bty`): one table per bathymetry point and, between two points, the left point's half-space
    (`geoacoustics_rule: left`, the default: the rule found against Bellhop as a black box, incoherent TL within 0.001 dB
    median, 0.05 dB p90, where the coefficient linear in range, `linear`, was 1.33 dB off;
    tests/python/test_own_rays_boundaries.py); the end points' held beyond the ends. `top`: the surface's table (`TopTable`) or None
    for the pressure-release surface (coefficient -1 exactly)."""

    N = 9001

    def __init__(self, env: OceanEnvironment, frequency: float):
        g = np.linspace(0.0, 0.5 * np.pi, self.N)
        self.g = g
        self.top = TopTable(env, frequency)
        self.pt_r = None
        if env.bottom_boundary != "halfspace":
            self.mag = np.ones(self.N)
            self.phase = np.zeros(self.N) if env.bottom_boundary == "rigid" else np.full(self.N, np.pi)
            return
        c_bot = env.speed_at(env.depth)
        if env.geoacoustics_by_range is not None:
            tabs = [self._table(g, c_bot, frequency, None, float(q["speed"]), float(q["density"]), float(q["attenuation"]),
                                float(q["shear_speed"] or 0.0), float(q["shear_attenuation"] or 0.0))
                    for q in env.geoacoustics_by_range]
            self.tab_mag = np.array([t[0] for t in tabs])
            self.tab_phase = np.array([t[1] for t in tabs])
            self.pt_r = np.asarray(env.bathymetry, float)[:, 0]
            self.rule = env.geoacoustics_rule
            if self.rule not in ("linear", "left"):
                raise OwnRaysError(f"paths: own: geoacoustics_rule {self.rule!r}: linear or left")
            self.mag, self.phase = self.tab_mag[0], self.tab_phase[0]
            return
        self.mag, self.phase = self._table(g, c_bot, frequency, env.layers if (env.layers is not None or env.brc) else None,
                                           float(env.bottom_speed), float(env.bottom_density), float(env.bottom_attenuation),
                                           float(env.bottom_shear_speed or 0.0), float(env.bottom_shear_attenuation or 0.0),
                                           layered=env.layers is not None or env.brc)

    @staticmethod
    def _table(g, c_bot, frequency, layers, speed, density, attenuation, shear_speed, shear_attenuation, layered=False):
        from .propagation import layered_reflection, rayleigh_reflection
        kw = dict(water_density=1.0, shear_speed=shear_speed, shear_attenuation=shear_attenuation, convention="exp_plus_iwt")
        if layered:
            r = layered_reflection(g, float(frequency), c_bot, layers or [], speed, density, attenuation, **kw)
        else:
            r = rayleigh_reflection(g, c_bot, speed, density, attenuation, **kw)
        r = np.asarray(r, dtype=complex)
        return np.abs(r), np.unwrap(np.angle(r[::-1]))[::-1]

    def __call__(self, grazing, r=None):
        grazing = np.clip(grazing, 0.0, 0.5 * np.pi)
        if self.pt_r is None or r is None:
            return np.interp(grazing, self.g, self.mag) * np.exp(1j * np.interp(grazing, self.g, self.phase))
        grazing, r = np.broadcast_arrays(np.asarray(grazing, float), np.asarray(r, float))
        n = len(self.pt_r)
        j = np.clip(np.searchsorted(self.pt_r, r, side="right") - 1, 0, n - 1)
        j1 = np.minimum(j + 1, n - 1)
        w = np.where((j1 > j) & (r > self.pt_r[0]), (r - self.pt_r[j]) / np.where(j1 > j, self.pt_r[j1] - self.pt_r[j], 1.0), 0.0)
        w = np.clip(w, 0.0, 1.0) if self.rule == "linear" else np.zeros_like(w)
        x = grazing / (0.5 * np.pi) * (self.N - 1)
        i0 = np.clip(np.floor(x).astype(np.int64), 0, self.N - 2)
        f = x - i0

        def at(jj):
            m = self.tab_mag[jj, i0] * (1.0 - f) + self.tab_mag[jj, i0 + 1] * f
            ph = self.tab_phase[jj, i0] * (1.0 - f) + self.tab_phase[jj, i0 + 1] * f
            return m * np.exp(1j * ph)
        return (1.0 - w) * at(j) + w * at(j1)


class TopTable:
    """The surface's coefficient (opt-in, sonar-pygu; Bellhop's top options, `doc/EnvironmentalFile.htm`): None-like for
    vacuum (the tracer keeps -1 exactly); rigid +1; `halfspace` the Rayleigh coefficient of the water against the half-space
    above (`rayleigh_reflection`, as for the bottom; J&R / Brekhovskikh: via secondary as there); `table` the given rows
    [grazing deg, |R|, phase deg] (the `.trc` form, linear in angle, phase unwrapped)."""

    def __new__(cls, env, frequency):
        if str(env.surface).lower() == "vacuum":
            return None
        return super().__new__(cls)

    def __init__(self, env, frequency):
        g = np.linspace(0.0, 0.5 * np.pi, BottomTable.N)
        self.g = g
        surf = str(env.surface).lower()
        if surf == "rigid":
            self.mag, self.phase = np.ones(len(g)), np.zeros(len(g))
        elif surf == "halfspace":
            h = env.surface_halfspace
            self.mag, self.phase = BottomTable._table(g, env.speed_at(0.0), frequency, None, float(h["speed"]), float(h["density"]),
                                                      float(h.get("attenuation") or 0.0), float(h.get("shear_speed") or 0.0),
                                                      float(h.get("shear_attenuation") or 0.0))
        else:
            t = np.asarray(env.surface_table, dtype=float)
            if t.ndim != 2 or t.shape[1] != 3 or np.any(np.diff(t[:, 0]) <= 0.0):
                raise OwnRaysError("paths: own: surface_table must be [[grazing_deg, |R|, phase_deg], ...], angles increasing")
            gd = np.degrees(g)
            self.mag = np.interp(gd, t[:, 0], t[:, 1])
            self.phase = np.radians(np.interp(gd, t[:, 0], t[:, 2]))

    def __call__(self, grazing):
        grazing = np.clip(grazing, 0.0, 0.5 * np.pi)
        return np.interp(grazing, self.g, self.mag) * np.exp(1j * np.interp(grazing, self.g, self.phase))


# --- the tracer ------------------------------------------------------------------------------------------------------

def default_ray_count(env: OceanEnvironment, frequency: float, r_max: float, angles) -> int:
    """Rays in the fan when none is asked for (ours): enough that neighbouring rays are a fraction of a receiver
    depth cell apart at the farthest range on the steepest path kept, bounded to [1001, 6001]."""
    span = np.radians(float(angles[1]) - float(angles[0]))
    n = int(span / max(2.0e-5 * 1.0e4 / max(r_max, 1.0), 2.0e-5) * 0.05) + 1
    return int(np.clip(n, 1001, 6001))


def trace(env: OceanEnvironment, frequency: float, source_depth: float, ranges, angles=(-80.0, 80.0),
          n_rays: int = 0, r_box: float | None = None, step: float | None = None, min_coefficient: float = 1e-6,
          bed: str = "linear", plane_wave: bool = False):
    """Trace a fan of rays and return, at every receiver range, each ray's first forward crossing (dict of arrays
    [n_rays, n_ranges]: have, z, tau, xi, zeta, c, q, n_surface, n_bottom, n_caustic, refl (complex)), plus the
    launch angles, and the count of further crossings (`extra`, a ray that came back across a range: not used)."""
    ranges, med, bottom, n, alpha, h_max, zs = _setup(env, frequency, source_depth, ranges, angles, n_rays, r_box, step, bed)
    k = med.range_cell(np.zeros(n))
    j = med.depth_cell(np.full(n, zs))
    c0 = med.eval(np.zeros(n), np.full(n, zs), k, j)[0]
    st = {"r": np.zeros(n), "z": np.full(n, zs), "xi": np.cos(alpha) / c0, "zeta": np.sin(alpha) / c0,
          "tau": np.zeros(n), "q": np.zeros(n), "p": 1.0 / c0}
    if plane_wave:
        # opt-in (sonar-pygu): the second, plane-wave solution of the p-q equations (q1(0) = 1, p1(0) = 0), which with the
        # point-source one makes Porter and Bucker's complex beam q = c0 q + i eps q1 (`_cerveny_arrivals`)
        st["q1"], st["p1"] = np.ones(n), np.zeros(n)
    ns = np.zeros(n, dtype=np.int64)
    nb = np.zeros(n, dtype=np.int64)
    nc = np.zeros(n, dtype=np.int64)
    nbr = np.zeros(n, dtype=np.int64)          # zeros of q where q1 < 0: the complex q's crossings of the -Im axis
    refl = np.ones(n, dtype=complex)
    last = {"kind": np.zeros(n, dtype=np.int64), "coef": np.ones(n, dtype=complex)}   # the most recent reflection
    alive = np.ones(n, dtype=bool)
    nr = len(ranges)
    out = {name: np.zeros((n, nr)) for name in ("z", "tau", "xi", "zeta", "c", "q", "p") + (("q1", "p1") if plane_wave else ())}
    if plane_wave:
        out["n_branch"] = np.zeros((n, nr), dtype=np.int64)
        last["nbr"] = nbr
    out["have"] = np.zeros((n, nr), dtype=bool)
    for name in ("n_surface", "n_bottom", "n_caustic"):
        out[name] = np.zeros((n, nr), dtype=np.int64)
    out["refl"] = np.zeros((n, nr), dtype=complex)
    out["last_kind"] = np.zeros((n, nr), dtype=np.int64)
    out["last_coef"] = np.ones((n, nr), dtype=complex)
    extra = 0
    tol = 1e-9
    for _it in range(400000):
        idx = np.flatnonzero(alive)
        if len(idx) == 0:
            break
        s0 = {key: v[idx] for key, v in st.items()}
        ki, ji = k[idx], j[idx]
        h = _step_limit(med, s0, ki, ji, h_max)
        s1, h = _land(med, s0, ki, ji, h, tol)
        _unstall(med, s1, h, ji)
        # receiver crossings inside the step (no event inside a step: they end it)
        extra += _record(out, ranges, idx, s0, s1, h, med, ki, ji, ns, nb, nc, refl, last)
        q_old = s0["q"]
        for key in st:
            st[key][idx] = s1[key]
        flip = np.sign(s1["q"]) * np.sign(q_old) < 0
        nc[idx] += flip.astype(np.int64)
        if plane_wave:
            nbr[idx] += (flip & (_q1_at_zero(s0, s1) < 0.0)).astype(np.int64)
        _events(med, st, idx, k, j, ns, nb, refl, alive, bottom, tol, min_coefficient, last)
    return {"alpha": alpha, "cross": out, "extra": extra, "c_source": float(c0[0]), "n_rays": n, "medium": med,
            "bottom": bottom}


def trace_polylines(env: OceanEnvironment, frequency: float, source_depth: float, receiver_range: float,
                    launch_deg, *, step: float | None = None, min_coefficient: float = 1e-6, bed: str = "linear"):
    """Trace explicit `launch_deg` angles up to `receiver_range` using the `paths: own` RK4 stepper, returning
    `[{"alpha_deg", "n_top", "n_bottom", "rz" [m, 2]}]` in `viz/trace.py` `read_rays` format (works without Bellhop
    and keeps `-60..-120 dB` multi-bounce arrivals that Bellhop's `1e-3` amplitude floor drops early)."""
    alpha_deg = np.atleast_1d(np.asarray(launch_deg, dtype=float))
    if len(alpha_deg) == 0:
        return []
    r_target = max(float(receiver_range), 1.0)
    _, med, bottom, _, _, h_max, zs = _setup(env, frequency, source_depth, [r_target], (-80.0, 80.0), 3, None, step, bed)
    alpha = np.radians(alpha_deg)
    n = len(alpha)
    k = med.range_cell(np.zeros(n))
    j = med.depth_cell(np.full(n, zs))
    c0 = med.eval(np.zeros(n), np.full(n, zs), k, j)[0]
    st = {"r": np.zeros(n), "z": np.full(n, zs), "xi": np.cos(alpha) / c0, "zeta": np.sin(alpha) / c0,
          "tau": np.zeros(n), "q": np.zeros(n), "p": 1.0 / c0}
    ns = np.zeros(n, dtype=np.int64)
    nb = np.zeros(n, dtype=np.int64)
    refl = np.ones(n, dtype=complex)
    last = {"kind": np.zeros(n, dtype=np.int64), "coef": np.ones(n, dtype=complex)}
    alive = np.ones(n, dtype=bool)
    pts = [[(0.0, zs)] for _ in range(n)]
    tol = 1e-9
    for _it in range(400000):
        idx = np.flatnonzero(alive)
        if len(idx) == 0:
            break
        s0 = {key: v[idx] for key, v in st.items()}
        ki, ji = k[idx], j[idx]
        h = _step_limit(med, s0, ki, ji, h_max)
        s1, h = _land(med, s0, ki, ji, h, tol)
        _unstall(med, s1, h, ji)
        for loc, gi in enumerate(idx):
            pts[int(gi)].append((float(s1["r"][loc]), float(s1["z"][loc])))
        for key in st:
            st[key][idx] = s1[key]
        _events(med, st, idx, k, j, ns, nb, refl, alive, bottom, tol, min_coefficient, last)
        alive[idx] &= st["r"][idx] < r_target + 1.0
    return [{"alpha_deg": float(alpha_deg[i]), "n_top": int(ns[i]), "n_bottom": int(nb[i]),
             "rz": np.asarray(pts[i], dtype=float)} for i in range(n)]


def _derivs(med, s, k, j):
    c, cr, cz, crz = med.eval(s["r"], s["z"], k, j)
    c2 = c * c
    cnn = -2.0 * crz * c2 * s["xi"] * s["zeta"]
    if med.curved:
        # c_nn = c_zz (c xi)^2 on a curved profile (S / P, sonar-nye6; one profile, so c_r = c_rz = 0)
        cnn = med.czz(s["z"], j) * c2 * s["xi"] * s["xi"]
    return {"r": c * s["xi"], "z": c * s["zeta"], "xi": -cr / c2, "zeta": -cz / c2, "tau": 1.0 / c,
            "q": c * s["p"], "p": -cnn / c2 * s["q"],
            **({"q1": c * s["p1"], "p1": -cnn / c2 * s["q1"]} if "q1" in s else {})}


def _rk4(med, s, k, j, h):
    k1 = _derivs(med, s, k, j)
    s2 = {key: s[key] + 0.5 * h * k1[key] for key in s}
    k2 = _derivs(med, s2, k, j)
    s3 = {key: s[key] + 0.5 * h * k2[key] for key in s}
    k3 = _derivs(med, s3, k, j)
    s4 = {key: s[key] + h * k3[key] for key in s}
    k4 = _derivs(med, s4, k, j)
    out = {key: s[key] + h / 6.0 * (k1[key] + 2.0 * k2[key] + 2.0 * k3[key] + k4[key]) for key in s}
    # keep c |(xi, zeta)| = 1 (the stepper drifts off it by its truncation error)
    c = med.eval(out["r"], out["z"], k, j)[0]
    norm = c * np.hypot(out["xi"], out["zeta"])
    out["xi"] = out["xi"] / norm
    out["zeta"] = out["zeta"] / norm
    return out


def _distances(med, s, k, j):
    """Signed distances to every edge of the ray's cell (>= 0 inside): layer top, layer bottom, interval left,
    interval right, surface, bed."""
    za_t, sl_t, ra_t = med.boundary("top", k)
    za_b, sl_b, ra_b = med.boundary("bed", k)
    surf = za_t + sl_t * (s["r"] - ra_t)
    bed = za_b + sl_b * (s["r"] - ra_b)
    return np.stack([s["z"] - med.zg[j], med.zg[j + 1] - s["z"], s["r"] - med.rb[k], med.rb[k + 1] - s["r"],
                     (s["z"] - surf) / np.sqrt(1.0 + sl_t ** 2), (bed - s["z"]) / np.sqrt(1.0 + sl_b ** 2)])


def _step_limit(med, s, k, j, h_max):
    """The step: h_max, or the straight-line distance along the ray's direction to the nearest cell edge it moves
    towards (the stepper then lands on it, or checks it by `_land`)."""
    c = med.eval(s["r"], s["z"], k, j)[0]
    tr, tz = c * s["xi"], c * s["zeta"]
    d = _distances(med, s, k, j)
    _, sl_t, _ = med.boundary("top", k)
    _, sl_b, _ = med.boundary("bed", k)
    rate = np.stack([tz, -tz, tr, -tr, (tz - sl_t * tr) / np.sqrt(1.0 + sl_t ** 2), (sl_b * tr - tz) / np.sqrt(1.0 + sl_b ** 2)])
    with np.errstate(divide="ignore", invalid="ignore"):
        reach = np.where(rate < 0.0, d / -rate, np.inf)
    h = np.minimum(h_max, reach.min(axis=0))
    return np.maximum(h, 1e-9)


def _land(med, s0, k, j, h, tol):
    """One RK4 step of length h; where it leaves the cell, the step is shortened (Illinois on h) so that the ray
    ends on the cell's edge within `tol` m."""
    s1 = _rk4(med, s0, k, j, h)
    d = _distances(med, s1, k, j).min(axis=0)
    bad = d < -tol
    if not bad.any():
        return s1, h
    b = np.flatnonzero(bad)
    sb = {key: v[b] for key, v in s0.items()}
    kb, jb = k[b], j[b]
    lo, hi = np.zeros(len(b)), h[b].copy()
    f_lo = _distances(med, sb, kb, jb).min(axis=0)
    f_hi = d[b]
    side = np.zeros(len(b), dtype=int)
    x = hi.copy()
    fx = f_hi.copy()
    done = np.zeros(len(b), dtype=bool)
    for _ in range(60):                    # ray by ray: a ray stops when it is within tol (libs/sim own_rays.cpp)
        den = f_hi - f_lo
        xn = np.where(den != 0.0, (lo * f_hi - hi * f_lo) / np.where(den != 0.0, den, 1.0), 0.5 * (lo + hi))
        xn = np.where((xn > lo) & (xn < hi), xn, 0.5 * (lo + hi))
        fn = _distances(med, _rk4(med, sb, kb, jb, xn), kb, jb).min(axis=0)
        x = np.where(done, x, xn)
        fx = np.where(done, fx, fn)
        done |= (np.abs(fx) <= tol) | (hi - lo < 1e-12)
        if done.all():
            break
        left = fx > 0.0
        upd = ~done
        lo, f_lo = np.where(upd & left, x, lo), np.where(upd & left, fx, f_lo)
        hi, f_hi = np.where(upd & ~left, x, hi), np.where(upd & ~left, fx, f_hi)
        f_hi = np.where(upd & left & (side == 1), 0.5 * f_hi, f_hi)
        f_lo = np.where(upd & ~left & (side == -1), 0.5 * f_lo, f_lo)
        side = np.where(upd, np.where(left, 1, -1), side)
    # never end outside: take the inside end of the bracket when the last point is outside
    x = np.where(fx < -tol, lo, x)
    sx = _rk4(med, sb, kb, jb, x)
    for key in s1:
        s1[key][b] = sx[key]
    h = h.copy()
    h[b] = x
    return s1, h


def _q1_at_zero(s0, s1):
    """q1 where q crosses zero inside the step (q linear in the step to first order)."""
    dq = s0["q"] - s1["q"]
    u = np.clip(s0["q"] / np.where(dq != 0.0, dq, 1.0), 0.0, 1.0)
    return (1.0 - u) * s0["q1"] + u * s1["q1"]


def _unstall(med, s1, h, j):
    """A ray whose step came back with length 0 stands outside its depth layer by more than the landing tolerance,
    moving along the layer's edge (it turned within about 1e-8 m of it): no step can land it and no crossing moves it,
    and before sonar-pygu it repeated the same zero step to the iteration cap (a stall found on a spline's knot; the
    same can happen on any c-linear layer edge). Its depth is put back on the layer's edge (a move of at most 1e-6 m).
    Only a zero step acts, so every ray that moved before moves as before (both engines)."""
    stuck = h == 0.0
    if stuck.any():
        zc = np.clip(s1["z"], med.zg[j], med.zg[j + 1])
        fix = stuck & (np.abs(zc - s1["z"]) <= 1e-6)
        s1["z"] = np.where(fix, zc, s1["z"])


def _record(out, ranges, idx, s0, s1, h, med, k, j, ns, nb, nc, refl, last):
    """Each receiver range crossed forward inside the step: the state there by cubic Hermite in r (z and tau, with
    their r-derivatives at both ends) and linear (the rest). Returns how many crossings were not the ray's first at
    that range."""
    r0, r1 = s0["r"], s1["r"]
    fwd = r1 > r0
    a = np.searchsorted(ranges, r0, side="right")
    b = np.searchsorted(ranges, r1, side="right")
    cnt = np.where(fwd, b - a, 0)
    extra = 0
    if not np.any(cnt > 0):
        return 0
    c0 = med.eval(r0, s0["z"], k, j)[0]
    c1 = med.eval(r1, s1["z"], k, j)[0]
    for m in range(int(cnt.max())):
        sel = np.flatnonzero(cnt > m)
        jr = a[sel] + m
        rows = idx[sel]
        dr = (r1 - r0)[sel]
        u = (ranges[jr] - r0[sel]) / dr
        h00, h10, h01, h11 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
        dz0, dz1 = s0["zeta"][sel] / s0["xi"][sel], s1["zeta"][sel] / s1["xi"][sel]
        dt0, dt1 = 1.0 / (c0[sel] ** 2 * s0["xi"][sel]), 1.0 / (c1[sel] ** 2 * s1["xi"][sel])
        z = h00 * s0["z"][sel] + h10 * dr * dz0 + h01 * s1["z"][sel] + h11 * dr * dz1
        tau = h00 * s0["tau"][sel] + h10 * dr * dt0 + h01 * s1["tau"][sel] + h11 * dr * dt1
        fresh = ~out["have"][rows, jr]
        extra += int(np.sum(~fresh))
        rows, jr, u, z, tau = rows[fresh], jr[fresh], u[fresh], z[fresh], tau[fresh]
        selr = sel[fresh]
        lin = {key: (1.0 - u) * s0[key][selr] + u * s1[key][selr] for key in ("xi", "zeta", "q", "p") + (("q1", "p1") if "q1" in s0 else ())}
        cc = med.eval(ranges[jr], z, k[selr], j[selr])[0]
        nrm = cc * np.hypot(lin["xi"], lin["zeta"])
        out["have"][rows, jr] = True
        out["z"][rows, jr] = z
        out["tau"][rows, jr] = tau
        out["xi"][rows, jr] = lin["xi"] / nrm
        out["zeta"][rows, jr] = lin["zeta"] / nrm
        out["c"][rows, jr] = cc
        out["q"][rows, jr] = lin["q"]
        out["p"][rows, jr] = lin["p"]
        out["n_surface"][rows, jr] = ns[rows]
        out["n_bottom"][rows, jr] = nb[rows]
        # a zero of q inside the step counts from where it lies (q is linear in the step to first order)
        q0, q1 = s0["q"][selr], s1["q"][selr]
        crossed = (np.sign(q0) * np.sign(q1) < 0) & (u >= q0 / np.where(q0 - q1 != 0, q0 - q1, 1.0))
        out["n_caustic"][rows, jr] = nc[rows] + crossed.astype(np.int64)
        if "q1" in s0:
            out["q1"][rows, jr] = lin["q1"]
            out["p1"][rows, jr] = lin["p1"]
            q1z = _q1_at_zero({k_: v[selr] for k_, v in s0.items()}, {k_: v[selr] for k_, v in s1.items()})
            out["n_branch"][rows, jr] = last["nbr"][rows] + (crossed & (q1z < 0.0)).astype(np.int64)
        out["refl"][rows, jr] = refl[rows]
        out["last_kind"][rows, jr] = last["kind"][rows]
        out["last_coef"][rows, jr] = last["coef"][rows]
    return extra


def _events(med, st, idx, k, j, ns, nb, refl, alive, bottom, tol, min_coefficient, last):
    """At the end of a step: whatever cell edge the ray stands on (within 10 tol) acts. A layer or interval edge
    moves the ray into the next cell (and kicks p by the jump of the medium's gradient across it); the surface or the
    bed reflects it (direction mirrored, p kicked, coefficient and count). A ray leaves the box, or dies when its
    boundary coefficient falls below `min_coefficient`."""
    s = {key: v[idx] for key, v in st.items()}
    ki, ji = k[idx].copy(), j[idx].copy()
    d = _distances(med, s, ki, ji)
    edge = d <= 10.0 * tol
    c, cr, cz, crz = med.eval(s["r"], s["z"], ki, ji)
    tr, tz = c * s["xi"], c * s["zeta"]
    # surface and bed first (a ray on the bed and a layer edge at once reflects)
    for which, row in (("top", 4), ("bed", 5)):
        if which == "bed":
            _, sl, _ = med.boundary("bed", ki)
            nu_r, nu_z = -sl / np.sqrt(1 + sl ** 2), 1.0 / np.sqrt(1 + sl ** 2)
        else:
            _, sl, _ = med.boundary("top", ki)
            nu_r, nu_z = sl / np.sqrt(1 + sl ** 2), -1.0 / np.sqrt(1 + sl ** 2)
        tn = tr * nu_r + tz * nu_z
        hit = edge[row] & (tn > 0.0)
        if not hit.any():
            continue
        h_ = np.flatnonzero(hit)
        g_nu = cr[h_] * nu_r[h_] + cz[h_] * nu_z[h_]
        sin_g = tn[h_]
        cos2 = np.maximum(1.0 - sin_g ** 2, 0.0)
        kick = 2.0 * g_nu * cos2 / (c[h_] ** 2 * np.maximum(sin_g, 1e-12))
        s["p"][h_] = s["p"][h_] + 2.0 * s["q"][h_] * g_nu * cos2 / (c[h_] ** 2 * np.maximum(sin_g, 1e-12))
        if "q1" in s:
            s["p1"][h_] = s["p1"][h_] + s["q1"][h_] * kick
        new_r = tr[h_] - 2.0 * tn[h_] * nu_r[h_]
        new_z = tz[h_] - 2.0 * tn[h_] * nu_z[h_]
        s["xi"][h_], s["zeta"][h_] = new_r / c[h_], new_z / c[h_]
        tr[h_], tz[h_] = new_r, new_z
        rows = idx[h_]
        if which == "top":
            ns[rows] += 1
            if bottom.top is None:
                refl[rows] *= -1.0
                last["coef"][rows] = -1.0
            else:                                  # opt-in surface (sonar-pygu)
                rt = bottom.top(np.arcsin(np.clip(sin_g, 0.0, 1.0)))
                refl[rows] *= rt
                last["coef"][rows] = rt
            last["kind"][rows] = 1
        else:
            nb[rows] += 1
            rb = bottom(np.arcsin(np.clip(sin_g, 0.0, 1.0))) if bottom.pt_r is None else bottom(
                np.arcsin(np.clip(sin_g, 0.0, 1.0)), s["r"][h_])
            refl[rows] *= rb
            last["kind"][rows] = 2
            last["coef"][rows] = rb
    # depth layer edges (not where the edge is the surface or the bed)
    for row, step in ((0, -1), (1, +1)):
        moving = (tz < 0.0) if step < 0 else (tz > 0.0)
        cross = edge[row] & moving & ((ji + step) >= 0) & ((ji + step) <= len(med.zg) - 2)
        if cross.any():
            h_ = np.flatnonzero(cross)
            new_j = ji[h_] + step
            g_old = med.eval(s["r"][h_], s["z"][h_], ki[h_], ji[h_])[2]
            g_new = med.eval(s["r"][h_], s["z"][h_], ki[h_], new_j)[2]
            jump = np.where(step > 0, g_new - g_old, g_old - g_new)        # c_z below minus above
            if med.curved:
                jump = np.zeros(len(h_))       # S / P: c_z is continuous at the knots (sonar-nye6)
            ct = c[h_]
            s["p"][h_] = s["p"][h_] - s["q"][h_] / ct ** 2 * jump * (tr[h_] ** 2) / np.maximum(np.abs(tz[h_]), 1e-12)
            if "q1" in s:
                s["p1"][h_] = s["p1"][h_] - s["q1"][h_] / ct ** 2 * jump * (tr[h_] ** 2) / np.maximum(np.abs(tz[h_]), 1e-12)
            ji[h_] = new_j
    # range interval edges
    for row, step in ((2, -1), (3, +1)):
        moving = (tr < 0.0) if step < 0 else (tr > 0.0)
        cross = edge[row] & moving
        if cross.any():
            h_ = np.flatnonzero(cross)
            new_k = ki[h_] + step
            g_old = med.eval(s["r"][h_], s["z"][h_], ki[h_], ji[h_])[1]
            g_new = med.eval(s["r"][h_], s["z"][h_], new_k, ji[h_])[1]
            jump = np.where(step > 0, g_new - g_old, g_old - g_new)        # c_r right minus left
            ct = c[h_]
            s["p"][h_] = s["p"][h_] - s["q"][h_] / ct ** 2 * jump * (tz[h_] ** 2) / np.maximum(np.abs(tr[h_]), 1e-12)
            if "q1" in s:
                s["p1"][h_] = s["p1"][h_] - s["q1"][h_] / ct ** 2 * jump * (tz[h_] ** 2) / np.maximum(np.abs(tr[h_]), 1e-12)
            ki[h_] = new_k
    for key in st:
        st[key][idx] = s[key]
    k[idx], j[idx] = ki, ji
    gone = (s["r"] > med.r_box) | (s["r"] < med.rb[1] - 1.0) | (np.abs(refl[idx]) < min_coefficient)
    gone |= (s["z"] < -1.0) | (s["z"] > med.depth + 1.0)
    alive[idx[gone]] = False


def _paraxial_delay(cr, i, jr, zr):
    """The delay of ray i's wavefront at depth zr on its range: tau + zeta dz (first order) + p / (2 q) n^2 with
    n = dz cos(theta) the normal offset (the paraxial travel time of dynamic ray tracing, Cerveny ch. 4: via
    secondary). The second-order term is left out where |q| is within 1e-6 m/rad of a caustic."""
    dz = zr - cr["z"][i, jr]
    q = cr["q"][i, jr]
    n = dz * cr["c"][i, jr] * cr["xi"][i, jr]
    ok = np.abs(q) > 1e-6
    second = np.where(ok, 0.5 * cr["p"][i, jr] / np.where(ok, q, 1.0) * n * n, 0.0)
    return cr["tau"][i, jr] + dz * cr["zeta"][i, jr] + second


def _pack(frequency, source_depth, rd, rr, iz, jr, cols):
    """Arrivals in the run_bellhop layout from flat per-arrival columns (a, delay, launch, arrival, ns, nb)."""
    node = iz.astype(np.int64) * len(rr) + jr
    order = np.argsort(node, kind="stable")
    counts = np.bincount(node[order], minlength=len(rd) * len(rr))
    split = _split_nodes(counts, [v[order] for v in cols])
    out = Arrivals(float(frequency), rd, rr, source_depth=float(source_depth))
    for a_iz in range(len(rd)):
        lo, hi = a_iz * len(rr), (a_iz + 1) * len(rr)
        out.amplitude.append(split[0][lo:hi])
        out.delay.append(split[1][lo:hi])
        out.launch_angle.append(split[2][lo:hi])
        out.arrival_angle.append(split[3][lo:hi])
        out.n_surface.append(split[4][lo:hi])
        out.n_bottom.append(split[5][lo:hi])
    return out


def _tangential_second_order(med, r, z, xi, zeta, c, dz):
    """The second-order delay terms a vertical offset dz from the ray point also carries (opt-in `own_delay: full`,
    sonar-pygu, after the 3-D agent's finding): the travel time's Hessian in ray-centred coordinates has, besides the
    normal-normal p / q of dynamic ray tracing, the tangential entries of the gradient of the slowness along the ray,
    d(slowness)/ds = -grad(c) / c^2 (the ray equation): H_tt = -c_t / c^2, H_tn = -c_n / c^2 (ours, derived from the ray
    equations of Porter and Bucker 1987 Eq. 1). With t = dz c zeta, n = dz c xi: -(c_n / c^2) n t - (c_t / c^2) t^2 / 2."""
    k = med.range_cell(r)
    j = med.depth_cell(z)
    cc, cr, cz, _ = med.eval(r, z, k, j)
    tr_, tz_ = c * xi, c * zeta
    c_t = cr * tr_ + cz * tz_
    c_n = -cr * tz_ + cz * tr_
    t_, n_ = dz * tz_, dz * tr_
    return -(c_n / cc ** 2) * n_ * t_ - 0.5 * (c_t / cc ** 2) * t_ * t_


def hat_assembly_in_cpp() -> bool:
    """Whether the hat construction's sums run in C++ when the trace came from the C++ engine: the default since the
    owner's decision of 2026-12-09 (sonar-pygu: "make it all faster and equivalent between cpp and python"; bit for bit
    not required): equal to the NumPy reference to about 6e-12 relative, held at 1e-9 by
    test_own_rays_boundaries.py::test_cpp_hat_assembly_equals_numpy. GPUSONAR_OWN_HAT_NUMPY=1 selects the NumPy sums
    for comparison. Needs a module with `sim_own_rays_gauss_beams`."""
    import os
    from . import engine as _engine
    return os.environ.get("GPUSONAR_OWN_HAT_NUMPY", "") != "1" and hasattr(_engine.core, "sim_own_rays_gauss_beams")


def assembly_in_cpp() -> bool:
    """Whether the whole arrival assembly of a C++ trace runs in C++ (sonar-pygu, wave 10; the owner, 2026-12-09: "make
    it all faster and equivalent between cpp and python"): the image beams, the hat / gaussian / cerveny sums or the pair
    construction, and `_pack`'s ordering (libs/sim own_rays.cpp `assemble`), and with it one call a sector for the trace
    and the assembly (`OwnRaysProvider.arrivals_for`) and many sectors in one call (`prefetch_arrivals`). NumPy stays the
    reference; held equal to it at 1e-9 by tests/python/test_own_rays_cpp_assembly.py. GPUSONAR_OWN_HAT_NUMPY=1 selects
    the NumPy assembly (every construction) for comparison. Needs a module with `sim_own_rays_sectors`."""
    from . import engine as _engine
    return hat_assembly_in_cpp() and hasattr(_engine.core, "sim_own_rays_sectors")


CONSTRUCTION_CODE = {"pair": 0, "hat": 1, "gaussian": 2, "cerveny": 3}


def _assembly_options(construction, frequency, source_depth, reflection_phase, caustic_clip, source_pattern,
                      line_source=None, tube="pair", full_delay=False) -> dict:
    """The C++ assembly's options (libs/sim own_rays.hpp `AssemblyOptions`)."""
    p = None if source_pattern is None else np.asarray(source_pattern, dtype=float)
    return {"construction": CONSTRUCTION_CODE[construction], "tube": 1 if tube == "drt" else 0, "frequency": float(frequency),
            "caustic_clip": float(caustic_clip), "source_depth": float(source_depth),
            "line_source": float(line_source or 0.0),
            "pattern_deg": None if p is None else np.ascontiguousarray(p[:, 0]),
            "pattern_db": None if p is None else np.ascontiguousarray(p[:, 1]),
            "images": True, "full_delay": bool(full_delay) and construction == "hat",
            "conjugate": reflection_phase == "legacy_d36"}


def _split_nodes(counts, cols):
    """Each column cut into its nodes' views (`counts` per node, the columns in node order): the views np.split makes,
    by plain slicing (a third of np.split's time, which turns axes for every piece; measured, sonar-pygu)."""
    edges = np.concatenate([[0], np.cumsum(counts)]).tolist()
    lo, hi = edges[:-1], edges[1:]
    return [[v[a:b] for a, b in zip(lo, hi)] for v in cols]


def _unpack(frequency, source_depth, rd, rr, o) -> Arrivals:
    """Arrivals in the run_bellhop layout from the C++ assembly's packed columns (node by node, `counts` per node):
    the split of `_pack`, whose ordering the C++ did."""
    split = _split_nodes(o["counts"], [o[k] for k in ("amplitude", "delay", "launch", "arrival", "n_surface", "n_bottom")])
    out = Arrivals(float(frequency), rd, rr, source_depth=float(source_depth))
    nr = len(rr)
    for a_iz in range(len(rd)):
        lo, hi = a_iz * nr, (a_iz + 1) * nr
        out.amplitude.append(split[0][lo:hi])
        out.delay.append(split[1][lo:hi])
        out.launch_angle.append(split[2][lo:hi])
        out.arrival_angle.append(split[3][lo:hi])
        out.n_surface.append(split[4][lo:hi])
        out.n_bottom.append(split[5][lo:hi])
    if len(o["n_caustic"]):
        out.n_caustic = o["n_caustic"]           # the pair construction's (as `arrivals` sets it)
    return out


def _assemble_cpp(tr, construction, frequency, source_depth, rd, rr, reflection_phase, caustic_clip, source_pattern,
                  tube="pair") -> Arrivals:
    """`arrivals` from a C++ trace with the assembly in C++ (libs/sim own_rays.cpp `assemble`)."""
    from . import engine as _engine
    if construction == "cerveny" and "q1" not in tr["cross"]:
        raise OwnRaysError("own rays: construction cerveny needs a trace with plane_wave=True (transmission_loss and the "
                           "provider make one)")
    opts = _assembly_options(construction, frequency, source_depth, reflection_phase, caustic_clip, source_pattern,
                             tr.get("line_source"), tube, tr.get("full_delay"))
    o = _engine.call("sim_own_rays_assemble", _medium_tables(tr["medium"], tr["bottom"]), tr["cross"], tr["alpha"],
                     float(tr["c_source"]), np.ascontiguousarray(rd, dtype=float), np.ascontiguousarray(rr, dtype=float), opts)
    return _unpack(frequency, source_depth, rd, rr, o)


def _beam_half_widths(g, da_minus, da_plus):
    """(half_lo, half_hi): vertical reach of each ray's hat beam above (-z) and below (+z) its axis on a (possibly
    non-uniform) launch-angle mesh `alpha`. On [alpha_i, alpha_{i+1}] both ray i's side facing i + 1 and ray i + 1's
    side facing i use the same interval width alpha_{i+1} - alpha_i, mapped to depth with the sign of dz / d(alpha) =
    q (-1)^(ns + nb) / (c xi), so consecutive beams' linear weights still sum to one across mesh gradations (ours)."""
    scale = np.abs(g["q"]) / np.maximum(np.abs(g["c"] * g["xi"]), 1e-12)
    flip = np.where((g["n_surface"] + g["n_bottom"]) % 2 == 0, 1.0, -1.0)
    pos = (g["q"] * g["xi"] * flip) >= 0.0
    idx = g["i"]
    dm, dp = da_minus[idx], da_plus[idx]
    return scale * np.where(pos, dm, dp), scale * np.where(pos, dp, dm)


def _hat_arrivals(tr, frequency, source_depth, rd, rr, reflection_phase, caustic_clip, images: bool = True,
                  source_pattern=None):
    """Arrivals from geometric hat beams (ours, from the textbook form, JKPS ch. 3: via secondary): every ray is
    the axis of a beam whose field at a receiver a vertical distance d from it, on its range, is the ray amplitude
    times (1 - |d| / W), W = |q| d(alpha) / |cos theta| the ray tube's vertical half-width on that side of the ray
    (zero beyond W), with the
    ray's own delay carried to the receiver depth (paraxially), bounce coefficients and caustic phase. The beams of
    consecutive rays with one bounce history whose delays at a receiver lie within a tenth of a period are joined into
    one arrival (their complex sum, about their weighted mean delay): our reading of the joining of arrival pairs that
    Bellhop's arrivals show, not taken from its source.

    `images` (default, sonar-1b94 parity work): a beam within its width of the surface or the bed also acts through
    its image across that boundary (the method of images applied to the beam; ours): a beam heading for the boundary
    lends its mirrored part to the next bounce history (times the boundary's coefficient), and a beam that has just
    come off it lends its mirrored part to the history before (divided by the coefficient of that reflection). Without
    it, a receiver within a beam's width of a boundary lost the part of each beam that lay beyond the boundary: the
    beams' weights there summed to less than one (the Lloyd mirror at a receiver 0.5 to 2 m deep is the test)."""
    cr = tr["cross"]
    alpha = tr["alpha"]
    da = np.abs(np.diff(alpha))
    da_minus = np.concatenate([da[:1], da])
    da_plus = np.concatenate([da, da[-1:]])
    c_s = tr["c_source"]
    ri, rj = np.nonzero(cr["have"])
    g = {k: cr[k][ri, rj] for k in ("z", "tau", "xi", "zeta", "c", "q", "p", "refl", "n_surface", "n_bottom", "n_caustic")}
    g["i"], g["jr"] = ri, rj
    if images and "last_kind" in cr and "medium" in tr:
        med = tr["medium"]
        lk, lc = cr["last_kind"][ri, rj], cr["last_coef"][ri, rj]
        kk = med.range_cell(rr[rj])
        za_t, sl_t, ra_t = med.boundary("top", kk)
        za_b, sl_b, ra_b = med.boundary("bed", kk)
        z_top = za_t + sl_t * (rr[rj] - ra_t)
        z_bed = za_b + sl_b * (rr[rj] - ra_b)
        half_lo0, half_hi0 = _beam_half_widths(g, da_minus, da_plus)
        extra = []
        for zb, kind, toward, h_reach in ((z_top, 1, g["zeta"] < 0.0, half_lo0), (z_bed, 2, g["zeta"] > 0.0, half_hi0)):
            near = np.abs(g["z"] - zb) < h_reach
            fwd = near & toward                                   # not yet reflected: lends to the next history
            back = near & ~toward & (lk == kind)                  # just reflected there: lends to the history before
            for sel, sign in ((fwd, +1), (back, -1)):
                if not sel.any():
                    continue
                e = {k: v[sel].copy() for k, v in g.items()}
                e["z"] = 2.0 * zb[sel] - e["z"]
                e["zeta"] = -e["zeta"]
                key = "n_surface" if kind == 1 else "n_bottom"
                e[key] = e[key] + sign
                if sign > 0:
                    if kind == 1:
                        top = getattr(tr.get("bottom"), "top", None)
                        coef = (np.full(int(sel.sum()), -1.0 + 0j) if top is None
                                else top(np.arcsin(np.clip(np.abs(e["c"] * e["zeta"]), 0.0, 1.0))))
                    else:
                        sin_g = np.clip(np.abs(e["c"] * e["zeta"]), 0.0, 1.0)
                        coef = tr["bottom"](np.arcsin(sin_g), rr[e["jr"]]) if "bottom" in tr else np.ones(int(sel.sum()), complex)
                    e["refl"] = e["refl"] * coef
                else:
                    e["refl"] = e["refl"] / np.where(lc[sel] != 0, lc[sel], 1.0)
                extra.append(e)
        for e in extra:
            for k in g:
                g[k] = np.concatenate([g[k], e[k]])
    z = g["z"]
    half_lo, half_hi = _beam_half_widths(g, da_minus, da_plus)
    if tr.get("engine") == "cpp" and hat_assembly_in_cpp() and not tr.get("full_delay"):
        # opt-in (sonar-pygu): the same sums in C++ with OpenMP over ranges (libs/sim own_rays.cpp `gauss_beams`, hat mode)
        from . import engine as _engine
        beams = {k: np.ascontiguousarray(v) for k, v in g.items()}
        beams["sigma"] = np.zeros(len(z))
        gain = np.ones(len(alpha)) if source_pattern is None else pattern_gain(source_pattern, alpha)
        o = _engine.call("sim_own_rays_gauss_beams", beams, alpha, np.zeros(len(alpha)), np.ascontiguousarray(gain, dtype=float),
                         rd, rr, float(c_s), float(frequency), 0.0, float(tr.get("line_source") or 0.0),
                         np.ascontiguousarray(half_lo, dtype=float), np.ascontiguousarray(half_hi, dtype=float),
                         float(caustic_clip), float(source_depth))
        a_g = np.conj(o["amplitude"]) if reflection_phase == "legacy_d36" else o["amplitude"]
        return _pack(frequency, source_depth, rd, rr, o["iz"], o["jr"],
                     (a_g, o["delay"], o["launch"], o["arrival"], o["n_surface"], o["n_bottom"]))
    first = np.searchsorted(rd, z - half_lo, side="right")
    last = np.searchsorted(rd, z + half_hi, side="left")
    cnt = np.maximum(last - first, 0)
    rep = np.repeat(np.arange(len(z)), cnt)
    offs = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    iz = first[rep] + offs
    b = {k: v[rep] for k, v in g.items()}
    i, jr = b["i"], b["jr"]
    zr = rd[iz]
    dz = zr - b["z"]
    half_side = np.where(dz >= 0.0, half_hi[rep], half_lo[rep])
    weight = 1.0 - np.abs(dz) / half_side
    rng = rr[jr]
    if tr.get("line_source") is None:
        amp2 = b["c"] * np.cos(alpha[i]) / (c_s * rng * np.maximum(np.abs(b["q"]), 1e-300))
        cap = (caustic_clip / np.hypot(rng, zr - source_depth)) ** 2
    else:                                          # opt-in line source (sonar-pygu): no azimuthal spreading
        amp2 = tr["line_source"] * b["c"] / (c_s * np.maximum(np.abs(b["q"]), 1e-300))
        cap = tr["line_source"] * caustic_clip ** 2 / np.hypot(rng, zr - source_depth)
    a = np.sqrt(np.minimum(amp2, cap)) * weight * b["refl"] * (1j) ** (b["n_caustic"] % 4)
    if source_pattern is not None:
        a = a * pattern_gain(source_pattern, alpha[i])
    n = dz * b["c"] * b["xi"]
    okq = np.abs(b["q"]) > 1e-6
    t = b["tau"] + dz * b["zeta"] + np.where(okq, 0.5 * b["p"] / np.where(okq, b["q"], 1.0) * n * n, 0.0)
    if tr.get("full_delay") and "medium" in tr:
        t = t + _tangential_second_order(tr["medium"], rr[jr], b["z"], b["xi"], b["zeta"], b["c"], dz)
    ns, nb = b["n_surface"], b["n_bottom"]
    arr_ang = np.arctan2(b["zeta"], b["xi"])
    # join consecutive beams of one history at one receiver whose delays agree within a tenth of a period
    node = iz.astype(np.int64) * len(rr) + jr
    order = np.lexsort((i, nb, ns, node))
    node, i, jr, iz, ns, nb, a, t, arr_ang = (v[order] for v in (node, i, jr, iz, ns, nb, a, t, arr_ang))
    join = np.zeros(len(order), dtype=bool)
    if len(order) > 1:
        join[1:] = ((node[1:] == node[:-1]) & (ns[1:] == ns[:-1]) & (nb[1:] == nb[:-1]) & (i[1:] - i[:-1] <= 1)
                    & (np.abs(t[1:] - t[:-1]) < 0.1 / frequency))
    group = np.cumsum(~join) - 1
    starts = np.flatnonzero(~join)
    if len(starts) == 0:
        return _pack(frequency, source_depth, rd, rr, np.zeros(0, int), np.zeros(0, int),
                     (np.zeros(0, complex), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, int), np.zeros(0, int)))
    mag = np.abs(a)
    wsum = np.add.reduceat(mag, starts)
    wdiv = np.where(wsum > 0, wsum, 1.0)
    tm = np.where(wsum > 0, np.add.reduceat(mag * t, starts) / wdiv, t[starts])
    shift = np.exp(-2j * np.pi * frequency * (t - tm[group]))
    a_g = np.add.reduceat(a * shift, starts)
    if reflection_phase == "legacy_d36":
        a_g = np.conj(a_g)
    launch = np.add.reduceat(mag * alpha[i], starts) / wdiv
    arrive = np.add.reduceat(mag * arr_ang, starts) / wdiv
    return _pack(frequency, source_depth, rd, rr, iz[starts], jr[starts], (a_g, tm, launch, arrive, ns[starts], nb[starts]))


# --- opt-in beams, source pattern and transmission loss (sonar-pygu) -------------------------------------------------

CONSTRUCTIONS = ("pair", "hat", "gaussian", "cerveny")
GAUSS_REACH = 3.5            # a Gaussian beam is summed out to this many widths (exp(-3.5^2 / 2) = -26.6 dB; ours)


def check_source_pattern(pattern, angles=None) -> np.ndarray:
    """A source beam pattern as an [n, 2] array (angle deg, + down; level dB), angles increasing; refused if it does
    not cover the fan `angles` (deg): nothing is extrapolated. The table's form is Bellhop's `.sbp` (angle-level
    pairs, levels in dB; the BELLHOP manual's Sec. 5 and `doc/bellhop.htm`: confirmed, documentation read)."""
    p = np.asarray(pattern, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or np.any(np.diff(p[:, 0]) <= 0.0) or not np.all(np.isfinite(p)):
        raise ValueError("own rays: source_pattern must be [[angle_deg, level_db], ...], two rows or more, angles increasing")
    if angles is not None and (p[0, 0] > float(angles[0]) + 1e-9 or p[-1, 0] < float(angles[1]) - 1e-9):
        raise ValueError(f"own rays: source_pattern covers {p[0, 0]:g} to {p[-1, 0]:g} deg; the fan is {angles[0]:g} to "
                         f"{angles[1]:g} deg: give the pattern over the whole fan (nothing is extrapolated)")
    return p


def pattern_gain(pattern, launch_rad):
    """Linear amplitude factor of the source pattern at launch angles (rad, + down): the level in dB interpolated
    linearly in angle (ours; the interpolation Bellhop uses between `.sbp` rows is not documented), 10^(dB / 20)."""
    p = np.asarray(pattern, dtype=float)
    return 10.0 ** (np.interp(np.degrees(launch_rad), p[:, 0], p[:, 1]) / 20.0)


def _gauss_arrivals(tr, frequency, source_depth, rd, rr, reflection_phase, source_pattern=None):
    """Arrivals from geometric Gaussian beams (opt-in `construction: gaussian`, sonar-pygu; ours, after the Gaussian
    beam idea of Porter and Bucker (1987) JASA 82 and JKPS ch. 3: via secondary; the exact form Bellhop's 'B' option
    uses is not documented and its source is not read). Every ray of the fan is the axis of a beam that carries the
    energy of its launch-angle cell dA = (d(alpha)_minus + d(alpha)_plus) / 2. At a receiver a vertical distance d
    from the axis, on its range, the beam's field is

        sqrt(c cos(a_s) |q| / (c_s r)) * dA / |c xi| / (sqrt(2 pi) sigma) * exp(-d^2 / (2 sigma^2))

    times the bounce coefficients and caustic phase: the ray amplitude times the cell's vertical width
    W = |q| dA / |c xi| spread as a unit-area Gaussian, so that a fan of beams sums to the ray amplitude where the
    rays are smooth (a Riemann sum of the Gaussian, error about 2 exp(-2 pi^2 sigma^2 / W^2), 2e-9 at sigma = W).
    sigma = max(W, sqrt(lambda r / pi)): never narrower than the Fresnel zone at the receiver's range (lambda the
    wavelength at the ray; the beam width at the receiver of the order of the Fresnel zone is the choice discussed for
    Gaussian beams in the open literature, Porter and Bucker 1987 / JKPS ch. 3: via secondary; the exact rule is ours).
    At a caustic (W -> 0) the beam keeps that width, so the field there is finite without the hat construction's cap,
    and a beam whose axis passes a shadow edge lends its tail into the shadow (measured against PyRAM in
    tests/python/test_own_rays_options.py; a first trial with sigma >= lambda leaked into a fifth of the shadow and was
    29 dB too quiet there). The delay at the receiver is the ray's, carried paraxially with the curvature term
    p n^2 / (2 q) of dynamic ray tracing (dropped where |q| < 1e-6), as for hat beams.
    Beams are summed out to GAUSS_REACH widths; image beams at the surface and the bed as `_hat_arrivals`; consecutive
    beams of one history within a tenth of a period are joined into one arrival as there."""
    cr = tr["cross"]
    alpha = tr["alpha"]
    da = np.abs(np.diff(alpha))
    da_minus = np.concatenate([da[:1], da])
    da_plus = np.concatenate([da, da[-1:]])
    d_cell = 0.5 * (da_minus + da_plus)
    c_s = tr["c_source"]
    ri, rj = np.nonzero(cr["have"])
    g = {k: cr[k][ri, rj] for k in ("z", "tau", "xi", "zeta", "c", "q", "p", "refl", "n_surface", "n_bottom", "n_caustic")}
    g["i"], g["jr"] = ri, rj

    def widths(gg):
        w = np.abs(gg["q"]) * d_cell[gg["i"]] / np.maximum(np.abs(gg["c"] * gg["xi"]), 1e-12)
        return w, np.maximum(w, np.sqrt(gg["c"] / frequency * rr[gg["jr"]] / np.pi))

    if "last_kind" in cr and "medium" in tr:
        med = tr["medium"]
        lk, lc = cr["last_kind"][ri, rj], cr["last_coef"][ri, rj]
        kk = med.range_cell(rr[rj])
        za_t, sl_t, ra_t = med.boundary("top", kk)
        za_b, sl_b, ra_b = med.boundary("bed", kk)
        z_top = za_t + sl_t * (rr[rj] - ra_t)
        z_bed = za_b + sl_b * (rr[rj] - ra_b)
        reach0 = GAUSS_REACH * widths(g)[1]
        extra = []
        for zb, kind, toward in ((z_top, 1, g["zeta"] < 0.0), (z_bed, 2, g["zeta"] > 0.0)):
            near = np.abs(g["z"] - zb) < reach0
            for sel, sign in ((near & toward, +1), (near & ~toward & (lk == kind), -1)):
                if not sel.any():
                    continue
                e = {k: v[sel].copy() for k, v in g.items()}
                e["z"] = 2.0 * zb[sel] - e["z"]
                e["zeta"] = -e["zeta"]
                key = "n_surface" if kind == 1 else "n_bottom"
                e[key] = e[key] + sign
                if sign > 0:
                    if kind == 1:
                        top = getattr(tr["bottom"], "top", None)
                        coef = (np.full(int(sel.sum()), -1.0 + 0j) if top is None
                                else top(np.arcsin(np.clip(np.abs(e["c"] * e["zeta"]), 0.0, 1.0))))
                    else:
                        coef = tr["bottom"](np.arcsin(np.clip(np.abs(e["c"] * e["zeta"]), 0.0, 1.0)), rr[e["jr"]])
                    e["refl"] = e["refl"] * coef
                else:
                    e["refl"] = e["refl"] / np.where(lc[sel] != 0, lc[sel], 1.0)
                extra.append(e)
        for e in extra:
            for k in g:
                g[k] = np.concatenate([g[k], e[k]])
    w_tube, sigma = widths(g)
    if tr.get("engine") == "cpp":
        from . import engine as _engine
        if hasattr(_engine.core, "sim_own_rays_gauss_beams"):
            # the C++ engine (sonar-pygu): the same sums, OpenMP over ranges (libs/sim own_rays.cpp `gauss_beams`)
            beams = {k: np.ascontiguousarray(v) for k, v in g.items()}
            beams["sigma"] = sigma
            gain = (np.ones(len(alpha)) if source_pattern is None else pattern_gain(source_pattern, alpha))
            o = _engine.call("sim_own_rays_gauss_beams", beams, alpha, d_cell, np.ascontiguousarray(gain, dtype=float), rd, rr,
                             float(c_s), float(frequency), float(GAUSS_REACH), float(tr.get("line_source") or 0.0))
            a_g = o["amplitude"]
            if reflection_phase == "legacy_d36":
                a_g = np.conj(a_g)
            return _pack(frequency, source_depth, rd, rr, o["iz"], o["jr"],
                         (a_g, o["delay"], o["launch"], o["arrival"], o["n_surface"], o["n_bottom"]))
    reach = GAUSS_REACH * sigma
    first_all = np.searchsorted(rd, g["z"] - reach, side="right")
    cnt_all = np.maximum(np.searchsorted(rd, g["z"] + reach, side="left") - first_all, 0)
    # wide beams reach many receivers: the work is done a block of ranges at a time (nodes of different ranges never
    # join), so that memory stays bounded (about GAUSS_BLOCK beam-receiver pairs a block)
    by_range = np.argsort(g["jr"], kind="stable")
    csum = np.cumsum(cnt_all[by_range])
    cols = []
    lo = 0
    while lo < len(by_range):
        hi = int(np.searchsorted(csum, (csum[lo - 1] if lo else 0) + GAUSS_BLOCK, side="right"))
        hi = max(hi, lo + 1)
        while hi < len(by_range) and g["jr"][by_range[hi]] == g["jr"][by_range[hi - 1]]:
            hi += 1                                           # a range is never split between blocks
        rows = by_range[lo:hi]
        part = _gauss_block(g, rows, first_all[rows], cnt_all[rows], w_tube[rows], sigma[rows], alpha, d_cell, c_s, rd,
                            rr, frequency, source_pattern, tr.get("line_source"))
        if part is not None:
            cols.append(part)
        lo = hi
    if not cols:
        return _pack(frequency, source_depth, rd, rr, np.zeros(0, int), np.zeros(0, int),
                     (np.zeros(0, complex), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, int), np.zeros(0, int)))
    iz, jr, a_g, tm, launch, arrive, ns, nb = (np.concatenate([c[k] for c in cols]) for k in range(8))
    if reflection_phase == "legacy_d36":
        a_g = np.conj(a_g)
    return _pack(frequency, source_depth, rd, rr, iz, jr, (a_g, tm, launch, arrive, ns, nb))


GAUSS_BLOCK = 2_000_000


def _gauss_block(g, rows, first, cnt, w_tube, sigma, alpha, d_cell, c_s, rd, rr, frequency, source_pattern, line_source=None):
    """The Gaussian beams of rows `rows` of `g` at their receivers, joined into arrivals (`_gauss_arrivals`):
    (iz, jr, amplitude, delay, launch, arrival angle, ns, nb) or None."""
    if int(cnt.sum()) == 0:
        return None
    rep = np.repeat(np.arange(len(rows)), cnt)
    offs = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    iz = first[rep] + offs
    b = {k: v[rows][rep] for k, v in g.items()}
    i, jr = b["i"], b["jr"]
    dz = rd[iz] - b["z"]
    sg = sigma[rep]
    spread = (np.cos(alpha[i]) / rr[jr]) if line_source is None else line_source
    base = (np.sqrt(b["c"] * spread * np.abs(b["q"]) / c_s) * d_cell[i]
            / np.maximum(np.abs(b["c"] * b["xi"]), 1e-12))
    a = base / (np.sqrt(2.0 * np.pi) * sg) * np.exp(-0.5 * (dz / sg) ** 2) * b["refl"] * (1j) ** (b["n_caustic"] % 4)
    if source_pattern is not None:
        a = a * pattern_gain(source_pattern, alpha[i])
    n = dz * b["c"] * b["xi"]
    okq = np.abs(b["q"]) > 1e-6
    t = b["tau"] + dz * b["zeta"] + np.where(okq, 0.5 * b["p"] / np.where(okq, b["q"], 1.0) * n * n, 0.0)
    ns, nb = b["n_surface"], b["n_bottom"]
    arr_ang = np.arctan2(b["zeta"], b["xi"])
    node = iz.astype(np.int64) * len(rr) + jr
    order = np.lexsort((i, nb, ns, node))
    node, i, jr, iz, ns, nb, a, t, arr_ang = (v[order] for v in (node, i, jr, iz, ns, nb, a, t, arr_ang))
    join = np.zeros(len(order), dtype=bool)
    if len(order) > 1:
        join[1:] = ((node[1:] == node[:-1]) & (ns[1:] == ns[:-1]) & (nb[1:] == nb[:-1]) & (i[1:] - i[:-1] <= 1)
                    & (np.abs(t[1:] - t[:-1]) < 0.1 / frequency))
    group = np.cumsum(~join) - 1
    starts = np.flatnonzero(~join)
    mag = np.abs(a)
    wsum = np.add.reduceat(mag, starts)
    wdiv = np.where(wsum > 0, wsum, 1.0)
    tm = np.where(wsum > 0, np.add.reduceat(mag * t, starts) / wdiv, t[starts])
    a_g = np.add.reduceat(a * np.exp(-2j * np.pi * frequency * (t - tm[group])), starts)
    launch = np.add.reduceat(mag * alpha[i], starts) / wdiv
    arrive = np.add.reduceat(mag * arr_ang, starts) / wdiv
    return iz[starts], jr[starts], a_g, tm, launch, arrive, ns[starts], nb[starts]


CERVENY_REACH = 5.0          # beam radii a beam is summed out to (Porter and Bucker 1987, Sec. V: "within five beam radii")


def _cerveny_arrivals(tr, frequency, source_depth, rd, rr, reflection_phase, source_pattern=None):
    """Arrivals from paraxial (Cerveny-type) Gaussian beams, Porter and Bucker, "Gaussian beam tracing for computing
    ocean acoustic fields", JASA 82, 1349-1359 (1987) (confirmed, read: the owner's copy):

      - the p-q equations (their Eq. 2) along each ray with complex initial values p(0) = 1, q(0) = i eps (Eq. 10: a beam
        initially flat), here the combination q = c0 q_point + i eps q_plane of the two real solutions the tracer carries
        (q_point(0) = 0, p_point(0) = 1 / c0; q_plane(0) = 1, p_plane(0) = 0; `trace(plane_wave=True)`): the equations
        are linear, so this IS their solution (ours, the standard superposition);
      - eps = 2 c0^2 / (omega d_alpha^2), the "space-filling" choice (Eq. 14), with d_alpha each ray's own launch cell
        (the paper's fan is uniform; ours is graded, so eps varies from ray to ray: ours);
      - each beam's field (Eqs. 5, 19): d_alpha (1 / c0) exp(i pi / 4) sqrt(q(0) omega cos(a) / (2 pi))
        sqrt(c(s) / (r q(s))) exp(-i omega [tau + 0.5 (p / q) n^2]), n the normal distance (here the vertical offset
        times cos(theta)); the square root's branch continuous along the ray by counting q's crossings of the negative
        imaginary axis (Eq. 7), which for q = c0 q_point + i eps q_plane are the zeros of q_point where q_plane < 0;
      - summed out to five beam radii L = sqrt(-2 / (omega Im(p / q))) (Eq. 9; Sec. V);
      - reflection: the tracer's own p jump at a boundary (D-350), applied to both solutions; the paper's empirical
        near-grazing correction N (Eq. 22) is not used; image beams at the surface and the bed as for the other
        beams; consecutive beams within a tenth of a period joined as there.
    The point-source normalisation of Eq. (18) matches the beam sum to 1 / R in a homogeneous medium."""
    cr = tr["cross"]
    if "q1" not in cr:
        raise OwnRaysError("own rays: the cerveny construction needs trace(..., plane_wave=True)")
    alpha = tr["alpha"]
    da = np.abs(np.diff(alpha))
    d_cell = 0.5 * (np.concatenate([da[:1], da]) + np.concatenate([da, da[-1:]]))
    c0 = tr["c_source"]
    omega = 2.0 * np.pi * frequency
    eps = 2.0 * c0 ** 2 / (omega * d_cell ** 2)
    ri, rj = np.nonzero(cr["have"])
    keys = ("z", "tau", "xi", "zeta", "c", "q", "p", "q1", "p1", "refl", "n_surface", "n_bottom", "n_branch")
    g = {k: cr[k][ri, rj] for k in keys}
    g["i"], g["jr"] = ri, rj

    def beam(gg):
        qc = c0 * gg["q"] + 1j * eps[gg["i"]] * gg["q1"]
        pc = c0 * gg["p"] + 1j * eps[gg["i"]] * gg["p1"]
        ratio = pc / qc
        im = np.minimum(ratio.imag, -1e-300)
        radius = np.sqrt(-2.0 / (omega * im))
        return qc, ratio, radius / np.maximum(np.abs(gg["c"] * gg["xi"]), 1e-12)

    if "last_kind" in cr and "medium" in tr:
        med = tr["medium"]
        lk, lc = cr["last_kind"][ri, rj], cr["last_coef"][ri, rj]
        kk = med.range_cell(rr[rj])
        za_t, sl_t, ra_t = med.boundary("top", kk)
        za_b, sl_b, ra_b = med.boundary("bed", kk)
        z_top = za_t + sl_t * (rr[rj] - ra_t)
        z_bed = za_b + sl_b * (rr[rj] - ra_b)
        reach0 = CERVENY_REACH * beam(g)[2]
        extra = []
        for zb, kind, toward in ((z_top, 1, g["zeta"] < 0.0), (z_bed, 2, g["zeta"] > 0.0)):
            near = np.abs(g["z"] - zb) < reach0
            for sel, sign in ((near & toward, +1), (near & ~toward & (lk == kind), -1)):
                if not sel.any():
                    continue
                e = {k: v[sel].copy() for k, v in g.items()}
                e["z"] = 2.0 * zb[sel] - e["z"]
                e["zeta"] = -e["zeta"]
                key = "n_surface" if kind == 1 else "n_bottom"
                e[key] = e[key] + sign
                if sign > 0:
                    if kind == 1:
                        top = getattr(tr["bottom"], "top", None)
                        coef = (np.full(int(sel.sum()), -1.0 + 0j) if top is None
                                else top(np.arcsin(np.clip(np.abs(e["c"] * e["zeta"]), 0.0, 1.0))))
                    else:
                        coef = tr["bottom"](np.arcsin(np.clip(np.abs(e["c"] * e["zeta"]), 0.0, 1.0)), rr[e["jr"]])
                    e["refl"] = e["refl"] * coef
                else:
                    e["refl"] = e["refl"] / np.where(lc[sel] != 0, lc[sel], 1.0)
                extra.append(e)
        for e in extra:
            for k in g:
                g[k] = np.concatenate([g[k], e[k]])
    qc, ratio, vreach = beam(g)
    reach = CERVENY_REACH * vreach
    first = np.searchsorted(rd, g["z"] - reach, side="right")
    cnt = np.maximum(np.searchsorted(rd, g["z"] + reach, side="left") - first, 0)
    rep = np.repeat(np.arange(len(g["z"])), cnt)
    offs = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    iz = first[rep] + offs
    b = {k: v[rep] for k, v in g.items()}
    i, jr = b["i"], b["jr"]
    dz = rd[iz] - b["z"]
    n = dz * b["c"] * b["xi"]
    q0 = 1j * eps[i]
    root = np.sqrt(b["c"] / (rr[jr] * qc[rep])) * np.where(b["n_branch"] % 2 == 1, -1.0, 1.0)
    a = (d_cell[i] / c0 * np.exp(1j * np.pi / 4.0) * np.sqrt(q0 * omega * np.cos(alpha[i]) / (2.0 * np.pi)) * root
         * np.exp(-1j * omega * 0.5 * ratio[rep] * n * n) * b["refl"])
    if source_pattern is not None:
        a = a * pattern_gain(source_pattern, alpha[i])
    t = b["tau"] + dz * b["zeta"]
    ns, nb = b["n_surface"], b["n_bottom"]
    arr_ang = np.arctan2(b["zeta"], b["xi"])
    node = iz.astype(np.int64) * len(rr) + jr
    order = np.lexsort((i, nb, ns, node))
    node, i, jr, iz, ns, nb, a, t, arr_ang = (v[order] for v in (node, i, jr, iz, ns, nb, a, t, arr_ang))
    join = np.zeros(len(order), dtype=bool)
    if len(order) > 1:
        join[1:] = ((node[1:] == node[:-1]) & (ns[1:] == ns[:-1]) & (nb[1:] == nb[:-1]) & (i[1:] - i[:-1] <= 1)
                    & (np.abs(t[1:] - t[:-1]) < 0.1 / frequency))
    group = np.cumsum(~join) - 1
    starts = np.flatnonzero(~join)
    if len(starts) == 0:
        return _pack(frequency, source_depth, rd, rr, np.zeros(0, int), np.zeros(0, int),
                     (np.zeros(0, complex), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, int), np.zeros(0, int)))
    mag = np.abs(a)
    wsum = np.add.reduceat(mag, starts)
    wdiv = np.where(wsum > 0, wsum, 1.0)
    tm = np.where(wsum > 0, np.add.reduceat(mag * t, starts) / wdiv, t[starts])
    a_g = np.add.reduceat(a * np.exp(-2j * np.pi * frequency * (t - tm[group])), starts)
    if reflection_phase == "legacy_d36":
        a_g = np.conj(a_g)
    launch = np.add.reduceat(mag * alpha[i], starts) / wdiv
    arrive = np.add.reduceat(mag * arr_ang, starts) / wdiv
    return _pack(frequency, source_depth, rd, rr, iz[starts], jr[starts], (a_g, tm, launch, arrive, ns[starts], nb[starts]))


def line_source_k(frequency: float, c_source: float) -> float:
    """The line source's normalisation K in |A|^2 = K c / (c_s |q|) (opt-in, sonar-pygu): 16 pi, Bellhop's ('X',
    Cartesian), found as a black box: our TL with K = 1 / (8 pi k_s) (the far field of the 2-D free-space Green's
    function (i / 4) H0(k r) ~ exp(i k r) / sqrt(8 pi k r); JKPS ch. 2: via secondary) was 10 log10(128 pi^2 k_s) dB
    above Bellhop's to within 0.002 dB at 500, 1000 and 2000 Hz (tests/python/test_own_rays_boundaries.py), i.e.
    Bellhop's K = 16 pi, independent of frequency. Why Bellhop normalises so is not documented; ours follows it so that
    the two agree. `frequency` and `c_source` are kept in the signature for the Green's-function form."""
    del frequency, c_source
    return 16.0 * np.pi


TL_MODES = ("coherent", "incoherent", "semicoherent")


def lloyd_mirror_factor(launch_rad, frequency, source_depth, c_source):
    """The semicoherent mode's weight on an arrival's intensity: 2 sin^2(k z_s sin(a)), k = 2 pi f / c_s at the source,
    a the arrival's launch angle (ours). The BELLHOP manual (Sec. 4.1, read: confirmed) describes its semicoherent
    option as "putting a Lloyd mirror pattern in for the source beam pattern, but throwing away the phase of the
    rays"; the pattern of a source and its image in a pressure-release surface is |1 - exp(2 i k z_s sin a)|^2 =
    4 sin^2(k z_s sin a) (the Lloyd mirror, JKPS ch. 1 / 3: via secondary). Both the direct and the surface-reflected
    ray of the pair carry it in an incoherent sum, so each is weighted by half of it: in deep water the semicoherent
    field then equals the coherent Lloyd mirror away from the source. The factor 2 (not 4) is ours, checked against
    Bellhop's 'S' as a black box (tests/python/test_own_rays_tl.py)."""
    k = 2.0 * np.pi * float(frequency) / float(c_source)
    return 2.0 * np.sin(k * float(source_depth) * np.sin(launch_rad)) ** 2


def tl_from_arrivals(arr: Arrivals, mode: str = "coherent", c_source: float | None = None) -> np.ndarray:
    """Transmission loss [n_depth, n_range] (dB re 1 m) from arrivals: `coherent` |sum a exp(-i w t)|, `incoherent`
    sqrt(sum |a|^2) (the ray-theory incoherent sum, JKPS ch. 3: via secondary), `semicoherent` the incoherent sum
    with each arrival's intensity times `lloyd_mirror_factor` (needs the source's depth on `arr` and `c_source`).
    A node with no arrival is +inf (no field)."""
    if mode not in TL_MODES:
        raise ValueError(f"own rays: TL mode {mode!r}: one of {list(TL_MODES)}")
    f = arr.frequency
    nd, nr = len(arr.depths), len(arr.ranges)
    # every node's arrivals at once (vectorised, sonar-pygu): node index per arrival, then weighted bincounts
    counts = np.array([len(arr.amplitude[iz][ir]) for iz in range(nd) for ir in range(nr)], dtype=np.int64)
    node = np.repeat(np.arange(nd * nr), counts)
    a = np.concatenate([np.asarray(arr.amplitude[iz][ir], complex) for iz in range(nd) for ir in range(nr)]) if counts.sum() else np.zeros(0, complex)
    if mode == "coherent":
        t = np.concatenate([np.asarray(arr.delay[iz][ir], float) for iz in range(nd) for ir in range(nr)]) if counts.sum() else np.zeros(0)
        v = a * np.exp(-2j * np.pi * f * t)
        p2 = np.bincount(node, v.real, nd * nr) ** 2 + np.bincount(node, v.imag, nd * nr) ** 2
    elif mode == "incoherent":
        p2 = np.bincount(node, np.abs(a) ** 2, nd * nr)
    else:
        if c_source is None or arr.source_depth is None:
            raise ValueError("own rays: semicoherent TL needs the source depth and the speed there")
        la = np.concatenate([np.asarray(arr.launch_angle[iz][ir], float) for iz in range(nd) for ir in range(nr)]) if counts.sum() else np.zeros(0)
        p2 = np.bincount(node, np.abs(a) ** 2 * lloyd_mirror_factor(la, f, arr.source_depth, c_source), nd * nr)
    with np.errstate(divide="ignore"):
        out = np.where((counts > 0) & (p2 > 0.0), -10.0 * np.log10(np.where(p2 > 0.0, p2, 1.0)), np.inf)
    return out.reshape(nd, nr)


def transmission_loss(env: OceanEnvironment, frequency: float, source_depth: float, receiver_depths, receiver_ranges,
                      modes=("coherent", "incoherent"), construction: str = "hat", source_pattern=None, n_rays: int = 0,
                      angles=(-80.0, 80.0), step: float | None = None, engine: str = "numpy",
                      absorption_db_per_m: float = 0.0, source_type: str = "point") -> dict:
    """TL (dB re 1 m) of our own tracer on a range-depth receiver grid (opt-in tool, sonar-pygu; tools/own_rays_tl.py):
    {mode: [n_depth, n_range]} for each of `modes` (TL_MODES), from ONE trace of the fan, plus "arrivals" (the
    Arrivals) and "wet" (receivers in the water: between the surface and the bed at their range). Nodes outside the
    water are NaN. `engine`: "numpy" or "cpp" (the trace, and on "cpp" the arrival assembly too, `assembly_in_cpp`).
    `absorption_db_per_m` (opt-in, 0: none, as Bellhop's TL without a volume-attenuation letter): each arrival loses
    alpha times its path length, taken as c_source times its delay (ours; the path's speed varies by about 1 % in the
    shipped waters, so the loss by about 1 % of itself), as Bellhop's 'T' / 'F' options add a volume attenuation."""
    rd = np.atleast_1d(np.asarray(receiver_depths, dtype=float))
    rr = np.atleast_1d(np.asarray(receiver_ranges, dtype=float))
    traced = trace_on(engine, env, frequency, source_depth, rr, angles, n_rays, step=step,
                      plane_wave=construction == "cerveny")
    arr = arrivals(env, frequency, source_depth, rd, rr, n_rays, angles, traced=traced, construction=construction,
                   source_pattern=source_pattern, source_type=source_type)
    if absorption_db_per_m:
        cs = traced["c_source"]
        for iz in range(len(rd)):
            for ir in range(len(rr)):
                arr.amplitude[iz][ir] = arr.amplitude[iz][ir] * 10.0 ** (-float(absorption_db_per_m) * cs * arr.delay[iz][ir] / 20.0)
    med = traced["medium"]
    kk = med.range_cell(rr)
    za_t, sl_t, ra_t = med.boundary("top", kk)
    za_b, sl_b, ra_b = med.boundary("bed", kk)
    wet = (rd[:, None] > (za_t + sl_t * (rr - ra_t))[None, :]) & (rd[:, None] < (za_b + sl_b * (rr - ra_b))[None, :])
    out = {"arrivals": arr, "wet": wet}
    for m in modes:
        tl = tl_from_arrivals(arr, m, traced["c_source"])
        out[m] = np.where(wet, tl, np.nan)
    return out


# --- arrivals on the grid --------------------------------------------------------------------------------------------

def arrivals(env: OceanEnvironment, frequency: float, source_depth: float, receiver_depths, receiver_ranges,
             n_beams: int = 0, angles=(-80.0, 80.0), reflection_phase: str = "exp_plus_iwt",
             caustic_clip: float = 10.0, step: float | None = None, traced=None, tube: str = "pair",
             construction: str = "hat", source_pattern=None, source_type: str = "point") -> Arrivals:
    """Arrivals on the receiver grid, in the form run_bellhop returns (sim/bellhop.Arrivals): per (depth, range)
    node, complex amplitude (caustic and boundary phases folded in, `reflection_phase` convention), delay, launch and
    arrival angles (rad, + towards greater depth), surface and bottom bounce counts.

    `tube`: the ray tube that sets the amplitude. "pair" (default): the two rays' own separation at the receiver range,
    |dz| cos(theta) / d(alpha); it carries the spreading a bed's vertex puts between rays that reflect off different
    segments, which dynamic ray tracing along one ray does not see (over `flank_ridge_nx2d`'s bed, against PyRAM, "drt"
    was 4.8 to 5.6 dB too loud in range windows and "pair" 2.3 to 2.9 dB, Bellhop 1.7 to 1.9 dB; over a level bed the
    three agree to 0.01 dB; measured, sonar-1b94), and it stays finite at a caustic. "drt": |q| of dynamic ray
    tracing, interpolated (kept for comparison).

    `construction`: "hat" (default since the parity work of sonar-1b94) sums geometric hat beams (`_hat_arrivals`),
    the construction Bellhop's printout names for its default run ("Geometric hat beams in Cartesian coordinates");
    "pair" brackets each receiver between two neighbouring rays of one bounce history, which leaves a receiver near
    the surface or the bed without the arrivals whose neighbouring rays differ there in bounce count (measured at the
    targets of `flank_env_winter_sand_200m`, 2 m deep: -1.52 dB against Bellhop with "pair", -0.41 dB with "hat";
    `flank_12km`, 5 m: -0.39 and -0.04 dB). `tube` applies to "pair" only. "gaussian" (opt-in, sonar-pygu) sums
    geometric Gaussian beams (`_gauss_arrivals`): no amplitude cap is needed at a caustic and a little energy leaks
    into a shadow zone.

    `source_pattern` (opt-in, sonar-pygu): a source beam pattern, [[launch angle deg (+ down, Bellhop's declination),
    level dB], ...], applied to each beam (or ray pair) by its own launch angle (`pattern_gain`). None (default) leaves
    the arrivals bit for bit as without it. The simulator applies a transmitter's own directivity to each path by its
    launch direction (sim/waveform.py `tx_pattern`); the provider key `own_source_pattern` is refused beside a
    transmitter that has a pattern (sim/simulator.py), so the two are never applied together."""
    if tube not in ("pair", "drt"):
        raise ValueError(f"own rays: tube {tube!r}: pair or drt")
    if construction not in CONSTRUCTIONS:
        raise ValueError(f"own rays: construction {construction!r}: one of {list(CONSTRUCTIONS)}")
    if source_pattern is not None:
        source_pattern = check_source_pattern(source_pattern, angles)
    from .propagation import _check_reflection_phase
    _check_reflection_phase(reflection_phase, "own rays: reflection_phase")
    rd = np.atleast_1d(np.asarray(receiver_depths, dtype=float))
    rr = np.atleast_1d(np.asarray(receiver_ranges, dtype=float))
    tr = traced if traced is not None else trace(env, frequency, source_depth, rr, angles, n_beams, step=step,
                                                    plane_wave=construction == "cerveny")
    if source_type not in ("point", "line"):
        raise ValueError(f"own rays: source_type {source_type!r}: point or line")
    if source_type == "line":
        # opt-in (sonar-pygu): Bellhop's line source ('X', Cartesian); the ray tube has no azimuthal width, so the
        # amplitude is sqrt(K c / (c_s |q|)) with K = LINE_SOURCE_K (`line_source_k`)
        tr = dict(tr, line_source=line_source_k(float(frequency), tr["c_source"]))
    if tr.get("engine") == "cpp" and assembly_in_cpp():
        # the C++ engine (sonar-pygu, wave 10): image beams, sums or pairs and the packing in C++ (`_assemble_cpp`)
        return _assemble_cpp(tr, construction, float(frequency), float(source_depth), rd, rr, reflection_phase,
                             caustic_clip, source_pattern, tube)
    if construction == "hat":
        if source_pattern is None:
            return _hat_arrivals(tr, float(frequency), float(source_depth), rd, rr, reflection_phase, caustic_clip)
        return _hat_arrivals(tr, float(frequency), float(source_depth), rd, rr, reflection_phase, caustic_clip,
                             source_pattern=source_pattern)
    if construction == "cerveny":
        if "q1" not in tr["cross"]:
            raise OwnRaysError("own rays: construction cerveny needs a trace with plane_wave=True (transmission_loss and the "
                               "provider make one)")
        return _cerveny_arrivals(tr, float(frequency), float(source_depth), rd, rr, reflection_phase, source_pattern)
    if construction == "gaussian":
        return _gauss_arrivals(tr, float(frequency), float(source_depth), rd, rr, reflection_phase, source_pattern)
    cr = tr["cross"]
    alpha = tr["alpha"]
    c_s = tr["c_source"]
    # pairs of neighbouring rays with one bounce history at a range
    ok = (cr["have"][:-1] & cr["have"][1:] & (cr["n_surface"][:-1] == cr["n_surface"][1:])
          & (cr["n_bottom"][:-1] == cr["n_bottom"][1:]))
    pi, pj = np.nonzero(ok)                                   # pair (ray pi, pi + 1) at range index pj
    za, zb = cr["z"][pi, pj], cr["z"][pi + 1, pj]
    lo_z, hi_z = np.minimum(za, zb), np.maximum(za, zb)
    first = np.searchsorted(rd, lo_z, side="left")
    last = np.searchsorted(rd, hi_z, side="left")             # receivers in [lo, hi)
    cnt = np.maximum(last - first, 0)
    rep = np.repeat(np.arange(len(pi)), cnt)
    offs = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    iz = first[rep] + offs
    i0, jr = pi[rep], pj[rep]
    i1 = i0 + 1
    zr = rd[iz]
    dz = cr["z"][i1, jr] - cr["z"][i0, jr]
    w = np.where(dz != 0.0, (zr - cr["z"][i0, jr]) / np.where(dz != 0.0, dz, 1.0), 0.5)
    # delay: each ray's to the receiver depth at that range (first order, d tau / dz = zeta), weighted
    t0 = _paraxial_delay(cr, i0, jr, zr)
    t1 = _paraxial_delay(cr, i1, jr, zr)
    delay = (1.0 - w) * t0 + w * t1
    q = (1.0 - w) * cr["q"][i0, jr] + w * cr["q"][i1, jr]
    da_pair = np.abs(alpha[i1] - alpha[i0])
    q_fd = np.abs(dz) * np.abs(cr["xi"][i0, jr] * cr["c"][i0, jr]) / np.maximum(da_pair, 1e-300)  # the pair's own tube width
    launch = (1.0 - w) * alpha[i0] + w * alpha[i1]
    c_r = (1.0 - w) * cr["c"][i0, jr] + w * cr["c"][i1, jr]
    rng = rr[jr]
    q_use = np.abs(q) if tube == "drt" else q_fd
    amp2 = (c_r * np.cos(launch) / (c_s * rng * np.maximum(q_use, 1e-300)) if tr.get("line_source") is None
            else tr["line_source"] * c_r / (c_s * np.maximum(q_use, 1e-300)))
    slant = np.hypot(rng, zr - float(source_depth))
    cap = (caustic_clip / slant) ** 2
    amp = np.sqrt(np.minimum(amp2, cap))
    near = np.where(w < 0.5, i0, i1)
    n_caustic = cr["n_caustic"][near, jr]
    refl = (1.0 - w) * cr["refl"][i0, jr] + w * cr["refl"][i1, jr]
    phase = (1j) ** (n_caustic % 4)
    a_c = amp * refl * phase
    if source_pattern is not None:
        a_c = a_c * pattern_gain(source_pattern, launch)
    if reflection_phase == "legacy_d36":
        a_c = np.conj(a_c)
    xi = (1.0 - w) * cr["xi"][i0, jr] + w * cr["xi"][i1, jr]
    ze = (1.0 - w) * cr["zeta"][i0, jr] + w * cr["zeta"][i1, jr]
    arrive = np.arctan2(ze, xi)
    nsur = cr["n_surface"][i0, jr]
    nbot = cr["n_bottom"][i0, jr]
    # split per node, in the Arrivals layout [i_depth][i_range]
    node = iz.astype(np.int64) * len(rr) + jr
    order = np.argsort(node, kind="stable")
    node_s = node[order]
    counts = np.bincount(node_s, minlength=len(rd) * len(rr))
    cuts = np.cumsum(counts)[:-1]
    cols = [np.split(v[order], cuts) for v in (a_c, delay, launch, arrive, nsur, nbot)]
    out = Arrivals(float(frequency), rd, rr, source_depth=float(source_depth))
    for a_iz in range(len(rd)):
        lo, hi = a_iz * len(rr), (a_iz + 1) * len(rr)
        out.amplitude.append(cols[0][lo:hi])
        out.delay.append(cols[1][lo:hi])
        out.launch_angle.append(cols[2][lo:hi])
        out.arrival_angle.append(cols[3][lo:hi])
        out.n_surface.append(cols[4][lo:hi])
        out.n_bottom.append(cols[5][lo:hi])
    out.n_caustic = n_caustic
    return out


# --- the provider ----------------------------------------------------------------------------------------------------

PATHS = ("bellhop", "own")


def make_eigenray_provider(env: OceanEnvironment, options: dict, engine: str | None = None):
    """The `eigenray` tier's provider: ours (`paths: own`, default since D-379) or Bellhop's (`paths: bellhop`, opt-in oracle)."""
    opts = dict(options)
    paths = opts.pop("paths", "own")
    if paths not in PATHS:
        import difflib
        near = difflib.get_close_matches(str(paths), PATHS, 1)
        raise ValueError(f"propagation.paths: {paths!r}: one of {list(PATHS)}" + (f" (did you mean {near[0]!r}?)" if near else ""))
    if paths == "bellhop":
        for key in OWN_ONLY_KEYS:
            if key in opts:
                raise ValueError(f"propagation.{key} is an option of `paths: own` (sonar-1b94); the Bellhop program does not take it")
        return BellhopProvider(env, **opts)
    return OwnRaysProvider(env, engine=engine, **opts)


OWN_ONLY_KEYS = ("own_rays", "own_step", "own_caustic_clip", "own_construction", "own_bed", "own_source_pattern", "own_delay")


class OwnRaysProvider(BellhopProvider):
    """The `eigenray` tier with our own tracer making the arrivals on the tier's grid (`paths: own`; module
    docstring). Everything after the arrivals is BellhopProvider's own code: the grid lookup and its first-order
    delay correction, the arrival floor and cap (D-105) or `max_arrivals`, the wind-speed loss per surface bounce,
    the per-bearing sections (`ocean_3d`, D-308; N x 2-D), reverberation over relief (`along_profile`).
    `own_rays` sets the base ray count in the fan (else `default_ray_count`; `n_beams` is Bellhop's beam count when
    `paths: bellhop` is used and is ignored here); `own_step` the largest step (m); `own_caustic_clip` the cap on a
    caustic's amplitude (times spherical spreading at the slant range). `engine`: "numpy" or "cpp" (sim/engine.py)."""

    def __init__(self, env, frequency, max_range, *, engine=None, own_rays=None, own_step=None,
                 own_caustic_clip=10.0, own_construction="hat", own_bed="linear", own_source_pattern=None,
                 own_delay="normal", **kw):
        super().__init__(env, frequency, max_range, **kw)
        self.engine = engine
        self.own_rays = own_rays
        self.own_step = own_step
        self.own_caustic_clip = float(own_caustic_clip)
        if own_construction not in CONSTRUCTIONS:
            raise ValueError(f"propagation.own_construction {own_construction!r}: one of {list(CONSTRUCTIONS)}")
        self.own_construction = own_construction
        self.own_bed = own_bed
        if own_delay not in ("normal", "full"):
            raise ValueError(f"propagation.own_delay {own_delay!r}: normal (default) or full (opt-in, sonar-pygu)")
        self.own_delay = own_delay
        # opt-in (sonar-pygu): a source beam pattern on the arrivals; sim/simulator.py refuses it beside a transmitter
        # that has a directivity of its own (which the simulator applies per path), so neither is applied twice
        self.source_pattern = (None if own_source_pattern is None
                               else check_source_pattern(own_source_pattern, self.angles))
        self.program = PROGRAM
        self.program_args = []
        # refuse now what the tracer does not carry (an error at the first ping would come later)
        Medium(env, 1.0, own_bed)

    def _engine_name(self) -> str:
        from . import engine as _engine
        name = _engine.resolve(self.engine)
        if name == "cpp" and not hasattr(_engine.core, "sim_own_rays_trace"):
            raise _engine.EngineUnavailable(
                f"paths: own on the C++ engine needs sim_own_rays_trace, which the extension module "
                f"{_engine._module_file()} lacks (older than the sources): rebuild it, or select engine='numpy'")
        return name

    def _sector_job(self, key: float) -> dict:
        """The C++ job of one source depth on this provider's grid (`prefetch_arrivals`, `sim_own_rays_sectors`): the
        same set-up, fan and options `arrivals_for` hands the separate trace and assembly."""
        n = int(self.own_rays) if self.own_rays else default_ray_count(self.env, self.frequency, float(self.ranges[-1]),
                                                                       self.angles)
        ranges, _, _, alpha, h_max, zs, tables = _cpp_setup(self.env, self.frequency, key, self.ranges, self.angles, n, None,
                                                            self.own_step, self.own_bed)
        opts = _assembly_options(self.own_construction, self.frequency, key, self.reflection_phase, self.own_caustic_clip,
                                 self.source_pattern, None, "pair", self.own_delay == "full")
        return {"medium": tables, "alpha": np.ascontiguousarray(alpha, dtype=float), "zs": float(zs),
                "ranges": np.ascontiguousarray(ranges, dtype=float), "rd": np.ascontiguousarray(self.depths, dtype=float),
                "h_max": float(h_max), "min_coefficient": 1e-6, "tol": 1e-9, "options": opts}

    def _batched(self) -> bool:
        """Whether this provider's arrivals come from the C++ sector call (the C++ engine with the C++ assembly)."""
        return self._engine_name() == "cpp" and assembly_in_cpp()

    def prefetch_sectors(self, providers, source_depths) -> int:
        """Make the arrivals of many bearing sectors' providers at once (`prefetch_arrivals`); returns how many."""
        return prefetch_arrivals(providers, source_depths)

    def arrivals_for(self, source_depth: float) -> Arrivals:
        key = round(float(source_depth), 2)
        if key not in self._cache:
            Medium(self.env, 1.0)
            if self._batched():
                prefetch_arrivals([self], [key])
                return self._cache[key]
            name = self._engine_name()
            # `own_rays` is the fan; else the validated `default_ray_count` (`n_beams` is strictly Bellhop's beam count
            # when `paths: bellhop` is used)
            n = int(self.own_rays) if self.own_rays else default_ray_count(
                self.env, self.frequency, float(self.ranges[-1]), self.angles)
            traced = trace_on(name, self.env, self.frequency, key, self.ranges, self.angles, n, step=self.own_step,
                              bed=self.own_bed, plane_wave=self.own_construction == "cerveny")
            if self.own_delay == "full":
                traced = dict(traced, full_delay=True)
            self._cache[key] = arrivals(self.env, self.frequency, key, self.depths, self.ranges, n, self.angles,
                                        reflection_phase=self.reflection_phase, caustic_clip=self.own_caustic_clip,
                                        traced=traced, construction=self.own_construction,
                                        source_pattern=self.source_pattern)
        return self._cache[key]

    def _eigenray_label(self) -> str:
        return "own_" + self._engine_name()


def prefetch_arrivals(providers, source_depths) -> int:
    """Fill the arrival caches of many providers, one per bearing sector (the N x 2-D sections of a 3-D bathymetry or
    ocean, the reverberation-over-relief fan), for the given source depths in ONE C++ call with OpenMP over the sectors
    (libs/sim own_rays.cpp `sector_arrivals_batch`; sonar-pygu, wave 10). Each sector is computed by the same code as
    alone (`arrivals_for`), so the arrivals are the same bit for bit whether batched or not
    (tests/python/test_own_rays_cpp_assembly.py). Providers that are not ours on the C++ engine with the C++ assembly,
    or that hold the depth already, are left alone. Returns the number of sectors made."""
    from . import engine as _engine
    from . import stage_timer as _timer
    jobs, slots, seen = [], [], set()
    for prov in providers:
        if not isinstance(prov, OwnRaysProvider) or not prov._batched():
            continue
        for d in source_depths:
            key = round(float(d), 2)
            if key in prov._cache or (id(prov), key) in seen:
                continue
            seen.add((id(prov), key))
            jobs.append(prov._sector_job(key))
            slots.append((prov, key))
    if not jobs:
        return 0
    _t = _timer.start()
    outs = _engine.call("sim_own_rays_sectors", jobs)
    _timer.stop("own_rays.sectors", _t)
    _t = _timer.start()
    for (prov, key), o in zip(slots, outs):
        prov._cache[key] = _unpack(prov.frequency, key, prov.depths, prov.ranges, o)
    _timer.stop("own_rays.unpack", _t)
    return len(jobs)


def trace_on(engine: str, env, frequency, source_depth, ranges, angles, n_rays, step=None, bed="linear", plane_wave=False):
    """`trace` on the selected engine ("numpy", or "cpp": libs/sim own_rays.cpp, the same algorithm ray by ray)."""
    if engine == "cpp":
        return trace_cpp(env, frequency, source_depth, ranges, angles, n_rays, step=step, bed=bed, plane_wave=plane_wave)
    return trace(env, frequency, source_depth, ranges, angles, n_rays, step=step, bed=bed, plane_wave=plane_wave)


def launch_angles(med: Medium, zs: float, angles, n_base: int, bottom_speed: float) -> np.ndarray:
    """Launch-angle fan (rad, + down) from `n_base` uniform points on `angles` (deg), subdivided (2:1 graded, up to 8x)
    across narrow critical/turning wedges (<= 5 deg between consecutive critical magnitudes) and +-0.35 deg (or 8 base
    steps) collars around profile-knot turning, surface/bed-grazing and bottom-critical angles (sonar-1b94; libs/sim
    own_rays.cpp `launch_angles` is the identical arithmetic)."""
    nb = max(int(n_base), 2)
    lo, hi = np.radians(float(angles[0])), np.radians(float(angles[1]))
    d_uni = (hi - lo) / float(nb - 1)
    u = lo + np.arange(nb, dtype=float) * d_uni
    u[-1] = hi
    if not (hi > lo):
        return u
    k0 = med.range_cell(np.zeros(1))
    c_s = float(med.eval(np.zeros(1), np.full(1, zs), k0, med.depth_cell(np.full(1, zs)))[0][0])
    za_t, sl_t, ra_t = med.boundary("top", k0)
    za_b, sl_b, ra_b = med.boundary("bed", k0)
    top_z0 = float(za_t[0] + sl_t[0] * (0.0 - ra_t[0]))
    bed_z0 = float(za_b[0] + sl_b[0] * (0.0 - ra_b[0]))
    c_top = float(med.eval(np.zeros(1), np.full(1, top_z0), k0, med.depth_cell(np.full(1, top_z0)))[0][0])
    c_bed = float(med.eval(np.zeros(1), np.full(1, bed_z0), k0, med.depth_cell(np.full(1, bed_z0)))[0][0])
    speeds = np.concatenate([med.knot_cm.ravel(), [c_top, c_bed, float(bottom_speed)]])   # an S / N profile: its knots
    above = speeds[speeds > c_s * (1.0 + 1e-12)]
    raw = np.sort(np.arccos(np.clip(c_s / above, -1.0, 1.0))) if len(above) else np.zeros(0)
    a_pos = []
    for ak in raw:
        if not a_pos or float(ak) - a_pos[-1] > 1e-9:
            a_pos.append(float(ak))
    crit = [0.0]
    for ak in a_pos:
        if ak - crit[-1] > 1e-9:
            crit.append(ak)
    sub = np.ones(nb - 1, dtype=int)
    u0, u1 = u[:-1], u[1:]
    five_deg = 5.0 * np.pi / 180.0
    for a_lo, a_hi in zip(crit[:-1], crit[1:]):
        span = a_hi - a_lo
        if 1e-9 < span <= five_deg:
            need = min(max(int(np.ceil(d_uni / (span / 96.0))), 1), 8)
            if need > 1:
                hit = ((u1 > a_lo) & (u0 < a_hi)) | ((u1 > -a_hi) & (u0 < -a_lo))
                sub = np.where(hit, np.maximum(sub, need), sub)
    pad = max(8.0 * d_uni, 0.35 * np.pi / 180.0)
    for ak in a_pos:
        hit = ((u1 > ak - pad) & (u0 < ak + pad)) | ((u1 > -ak - pad) & (u0 < -ak + pad))
        sub = np.where(hit, np.maximum(sub, 8), sub)
    for _ in range(3):
        prev = sub.copy()
        if nb > 2:
            sub[1:] = np.maximum(sub[1:], (prev[:-1] + 1) // 2)
            sub[:-1] = np.maximum(sub[:-1], (prev[1:] + 1) // 2)
    parts = [u[0:1]]
    for m in range(nb - 1):
        s = int(sub[m])
        du = (u[m + 1] - u[m]) / float(s)
        if s > 1:
            parts.append(u[m] + np.arange(1, s, dtype=float) * du)
        parts.append(u[m + 1:m + 2])
    base = np.concatenate(parts)
    pts = list(base)
    for t in ([-ak for ak in reversed(a_pos)] + a_pos):
        if not (base[0] < t < base[-1]):
            continue
        j = int(np.searchsorted(base, t, side="right")) - 1
        a, b = float(base[j]), float(base[j + 1])
        if t - a > 1e-12:
            w = 0.5
            for _ in range(10):
                pts.append(t - (t - a) * w)
                w *= 0.5
        if b - t > 1e-12:
            w = 0.5
            for _ in range(10):
                pts.append(t + (b - t) * w)
                w *= 0.5
    pts.sort()
    final = []
    for v in pts:
        if not final or v - final[-1] > 1e-12:
            final.append(v)
    return np.asarray(final, dtype=float)


def _medium_tables(med: Medium, bottom: BottomTable) -> dict:
    tables = {"zg": med.zg, "cm": np.ascontiguousarray(med.cm), "gm": np.ascontiguousarray(med.gm), "n_sec": int(len(med.sr)),
              **({"am": np.ascontiguousarray(med.am.ravel()), "bm": np.ascontiguousarray(med.bm.ravel())} if med.curved else {}),
              "rb": med.rb, "sec_m": med.sec[0].astype(np.int64), "sec_m1": med.sec[1].astype(np.int64),
              "sec_r0": med.sec[2].astype(float), "sec_dr": med.sec[3].astype(float),
              "sec_inside": med.sec[4].astype(np.int64), "top_za": med.top[0], "top_sl": med.top[1], "top_ra": med.top[2],
              "bed_za": med.bed[0], "bed_sl": med.bed[1], "bed_ra": med.bed[2], "depth": med.depth, "r_box": med.r_box,
              "bt_g": bottom.g, "bt_mag": bottom.mag, "bt_phase": bottom.phase}
    if bottom.pt_r is not None or bottom.top is not None:
        # sonar-pygu: range-dependent geoacoustics (one table a bathymetry point) and a surface table; absent: as before
        tables.update({"n_bt": int(len(bottom.pt_r)) if bottom.pt_r is not None else 1,
                       "bt_rule": 1 if getattr(bottom, "rule", "left") == "linear" else 0,
                       "bt_pt_r": bottom.pt_r if bottom.pt_r is not None else np.zeros(1),
                       "tt_kind": 0 if bottom.top is None else 1})
        if bottom.pt_r is not None:
            tables["bt_mag"], tables["bt_phase"] = bottom.tab_mag.ravel(), bottom.tab_phase.ravel()
        if bottom.top is not None:
            tables["tt_mag"], tables["tt_phase"] = bottom.top.mag, bottom.top.phase
    return {k: (np.ascontiguousarray(v, dtype=float) if isinstance(v, np.ndarray) and v.dtype != np.int64 else v)
            for k, v in tables.items()}


def _setup(env, frequency, source_depth, ranges, angles, n_rays, r_box, step, bed):
    """What both engines start from: the medium, the bottom table, the fan, the largest step."""
    ranges = np.asarray(ranges, dtype=float)
    if r_box is None:
        r_box = 1.05 * float(ranges.max()) + 100.0
    med = Medium(env, r_box, bed)
    bottom = BottomTable(env, frequency)
    n_base = int(n_rays) if n_rays and n_rays > 1 else default_ray_count(env, frequency, float(ranges.max()), angles)
    h_max = float(step) if step else float(np.clip(r_box / 300.0, 1.0, 50.0))
    if med.curved and not step:
        h_max = min(h_max, curved_step(med))
    zs = float(source_depth)
    k0 = med.range_cell(np.zeros(1))
    za_t, sl_t, ra_t = med.boundary("top", k0)
    za_b, sl_b, ra_b = med.boundary("bed", k0)
    top_z0 = float(za_t[0] + sl_t[0] * (0.0 - ra_t[0]))
    bed_z0 = float(za_b[0] + sl_b[0] * (0.0 - ra_b[0]))
    if not (top_z0 < zs < bed_z0):
        raise OwnRaysError(f"paths: own: the source depth {zs:g} m is not in the water at range 0 ({top_z0:g} to {bed_z0:g} m)")
    alpha = launch_angles(med, zs, angles, n_base, _fan_bottom_speed(env))
    return ranges, med, bottom, len(alpha), alpha, h_max, zs


def _fan_bottom_speed(env) -> float:
    """The bottom speed whose critical angle the fan refines about (0, none, for a rigid or vacuum bottom)."""
    return float(env.bottom_speed) if env.bottom_speed is not None and env.bottom_boundary == "halfspace" else 0.0


def _engine_unavailable(what: str):
    from . import engine as _engine
    return _engine.EngineUnavailable(f"paths: own: {what} is traced by the NumPy engine only so far (sonar-pygu); "
                                     "select engine='numpy'")


def _cpp_setup(env, frequency, source_depth, ranges, angles, n_rays, r_box, step, bed):
    """`_setup` for the C++ engine: the medium's tables and the fan from libs/sim (`launch_angles`)."""
    from . import engine as _engine
    ranges, med, bottom, _, alpha, h_max, zs = _setup(env, frequency, source_depth, ranges, angles, n_rays, r_box, step, bed)
    tables = _medium_tables(med, bottom)
    if hasattr(_engine.core, "sim_own_rays_launch_angles") and not med.resampled:   # S / N: the knots set the fan (_setup)
        n_base = int(n_rays) if n_rays and n_rays > 1 else default_ray_count(env, frequency, float(ranges.max()), angles)
        alpha = _engine.call("sim_own_rays_launch_angles", tables, zs, np.radians(float(angles[0])),
                             np.radians(float(angles[1])), n_base, _fan_bottom_speed(env))
    return ranges, med, bottom, alpha, h_max, zs, tables


def trace_cpp(env, frequency, source_depth, ranges, angles=(-80.0, 80.0), n_rays=0, r_box=None, step=None,
              min_coefficient: float = 1e-6, bed: str = "linear", plane_wave: bool = False):
    """`trace` on the C++ engine (libs/sim own_rays.cpp): the same tables, the same algorithm ray by ray."""
    from . import engine as _engine
    ranges, med, bottom, alpha, h_max, zs, tables = _cpp_setup(env, frequency, source_depth, ranges, angles, n_rays, r_box,
                                                               step, bed)
    n = len(alpha)
    if plane_wave or bottom.top is not None or bottom.pt_r is not None:
        if not hasattr(_engine.core, "sim_own_rays_gauss_beams"):
            raise _engine_unavailable("the surface options, geoacoustics_by_range and the cerveny construction need a module "
                                      "built from these sources (sim_own_rays_trace with plane_wave); this one")
        out = _engine.call("sim_own_rays_trace", tables, alpha, zs, ranges, h_max, float(min_coefficient), 1e-9, plane_wave)
    else:
        out = _engine.call("sim_own_rays_trace", tables, alpha, zs, ranges, h_max, float(min_coefficient), 1e-9)
    extra = int(out.pop("extra"))
    c0 = float(med.eval(np.zeros(1), np.full(1, zs), med.range_cell(np.zeros(1)), med.depth_cell(np.full(1, zs)))[0][0])
    return {"alpha": alpha, "cross": out, "extra": extra, "c_source": c0, "n_rays": n, "medium": med, "bottom": bottom,
            "engine": "cpp"}
