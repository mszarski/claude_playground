"""Our own 3-D ray tracer for the `eigenray3d` tier (`propagation.paths: own3d`, opt-in; sonar-0r95).

The owner, 2026-12-08: build full 3-D in parallel, so the `eigenray3d` tier no longer needs the GPL program, the step
D-350 / D-361 took in 2-D. Bellhop3D stays that tier's default and the credibility oracle until the owner switches it
(`tools/own_rays3d_vs_bellhop3d.py`). Design, sources and validation: docs/tasks/OWN_RAYS_3D.md.

Clean room: written from the open literature and our own derivations only; no Bellhop, Bellhop3D, bellhopcxx or
Acoustics Toolbox source was read. Bellhop3D is run only as a black box through sim/bellhop3d.py. Sources, in the
status words of docs/REFERENCES.md:

- Ray equations, Cartesian (x north, y east, z down), arclength s, slowness vector p (|p| = 1 / c):
  dx/ds = c p, dp/ds = -grad(c) / c^2, dtau/ds = 1 / c (Jensen, Kuperman, Porter, Schmidt, "Computational Ocean
  Acoustics", 2nd ed., ch. 3, the ray equations: via secondary, the standard form; the 2-D tracer's own_rays.py in
  Cartesian form).
- Ray-tube Jacobian by Cartesian paraxial rays: the derivatives dx/dgamma, dp/dgamma of the ray with respect to the
  launch declination and azimuth (gamma = alpha, beta) obey the ray equations differentiated,
  d(dx)/ds = (grad c . dx) p + c dp, d(dp)/ds = -(H dx) / c^2 + 2 (grad c . dx) grad c / c^3 (H the Hessian of c;
  ours, by differentiation; the paraxial / dynamic ray system of Cerveny, "Seismic Ray Theory" (2001), ch. 4, in
  Cartesian form: via secondary). J = t . (dx_beta x dx_alpha) is the tube's cross-section per d(alpha) d(beta)
  (the triple product with the ray direction t removes any along-ray part of dx; ours); in free space J = s^2 cos
  alpha.
- Boundary and interface transformation of (dx, dp): the neighbouring ray meets the surface F = 0 a parameter
  ds = -(n . dx) / (n . t) later, is reflected by the normal at ITS point (n + dn, dn from the bed's curvature: the
  Hessian of the bathymetry), and is carried back by ds along the reflected ray (ours, derived in
  docs/tasks/OWN_RAYS_3D.md section 2.3; the same construction across a horizontal interface where grad c jumps).
  J changes sign at each reflection (a mirror), so only its sign changes between events are caustics.
- Amplitude, pressure re 1 m: |A|^2 = (c_r / c_s) cos(alpha_s) dalpha dbeta / dA_perp, energy conserved in a ray
  tube (ours; the 3-D form of own_rays.py's (c_r / c_s) cos(a_s) / (r |q|)). `tube="fd"` (default) takes dA_perp
  from the triangle of the three neighbouring rays on the receiver screen (energy conserved triangle by triangle:
  carries the spreading of any bed, piecewise or smooth); `tube="drt"` takes |J| of the paraxial rays.
- Caustic phase: each sign change of J between events multiplies the arrival by +j (exp(+i omega t): the -pi/2 per
  line caustic of the ray literature, conjugated, as own_rays.py). A point caustic (both principal radii through
  zero in one step, non-generic) is counted as none instead of two: not carried.
- Eigenrays: each ray's crossings of the cylinder of each receiver range about the source are kept (the screen,
  coordinates bearing x range and depth); the triangles of neighbouring rays of one bounce history (and crossing
  number) that contain a receiver give one arrival each, interpolated barycentrically (ours: the 3-D form of the
  2-D "pair" construction); each corner's delay is carried to the receiver to second order with the wavefront's
  curvature from the paraxial rays (ours). A corner within its neighbours' reach of the surface or the bed also
  lends a mirrored image of itself to the next or the previous bounce history (own_rays.py's images, in 3-D).
- Boundary coefficients: own_rays.BottomTable (the suite's rayleigh_reflection / layered_reflection) at the grazing
  angle against the bed's local normal; the surface is pressure-release (-1).

What is NOT carried (refused, or said): water that changes with range other than an opt-in constant horizontal
gradient (`ssp_gradient`); a sea-surface shape (altimetry); `ssp_interpolation` other than c-linear; point caustics
(above); arrivals that never cross a receiver's range cylinder outward or inward more than `max_crossings` times;
rays that pass through a bump of the bed within one step without the step's end being under it (the step is
limited near the bed); hat or Gaussian beams in 3-D (the triangle construction only).
"""

from __future__ import annotations

import time

import numpy as np

from .bellhop3d import Arrivals3D, Bellhop3DProvider, Merged
from .own_rays import BottomTable, Medium as Medium2D, OwnRaysError, launch_angles

PROGRAM = "own3d"

# state columns: position, slowness, delay, then the two paraxial rays (dx, dp) for alpha and beta
_P = slice(3, 6)
_TAU = 6
_DXA, _DPA, _DXB, _DPB = slice(7, 10), slice(10, 13), slice(13, 16), slice(16, 19)
_NSTATE = 19


class OwnRays3DError(OwnRaysError):
    """A feature the own 3-D tracer does not carry (it refuses rather than ignore it)."""


# --- the medium ------------------------------------------------------------------------------------------------------

class Medium3D:
    """c(x, y, z) = c_p(z) + gx (x - ox) + gy (y - oy): one c-linear profile (held below its last point) plus an
    optional constant horizontal gradient (m/s per m, `gradient`), (ox, oy) the point where the profile holds, in the
    run's frame. Within a depth layer every second derivative of c is zero; the layer edges are interfaces where c_z
    jumps (the paraxial rays are kicked there)."""

    def __init__(self, z, c, z_max: float, gradient=(0.0, 0.0), origin=(0.0, 0.0)):
        z, c = np.asarray(z, float), np.asarray(c, float)
        if z[0] > 0.0:
            z, c = np.r_[0.0, z], np.r_[c[0], c]
        bottom = max(float(z_max), float(z[-1])) + 10.0
        if bottom > z[-1]:
            z, c = np.r_[z, bottom], np.r_[c, c[-1]]
        self.zg, self.cg = z, c
        self.gz = np.diff(c) / np.diff(z)
        self.gx, self.gy = (float(v) for v in gradient)
        self.ox, self.oy = (float(v) for v in origin)
        self.homogeneous = bool(np.all(self.gz == 0.0) and self.gx == 0.0 and self.gy == 0.0)

    def layer(self, z):
        return np.clip(np.searchsorted(self.zg, z, side="right") - 1, 0, len(self.zg) - 2)

    def eval(self, x, y, z, j):
        """c [n] and grad c [n, 3] on depth layer j (its linear form, also a little beyond its edges)."""
        c = self.cg[j] + self.gz[j] * (z - self.zg[j])
        if self.gx or self.gy:
            c = c + self.gx * (x - self.ox) + self.gy * (y - self.oy)
        g = np.empty((len(np.atleast_1d(z)), 3))
        g[:, 0], g[:, 1], g[:, 2] = self.gx, self.gy, self.gz[j]
        return c, g

    def c_at(self, x, y, z):
        z = np.atleast_1d(np.asarray(z, float))
        return self.eval(np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float)), z, self.layer(z))[0]


class Bed3D:
    """The bed in the run's frame (the source at x = y = 0): depth, gradient and Hessian of a sim/bathymetry.py
    Bathymetry (world frame) shifted by the source's horizontal position. The Hessian is the central difference of
    the gradient over `h` m (ours; analytic gradients of the shipped forms, numerical ones of the tables)."""

    def __init__(self, bathymetry, source_xy=(0.0, 0.0)):
        self.bed = bathymetry
        self.sx, self.sy = (float(v) for v in source_xy)
        self.flat = bathymetry.flat_depth
        self.h = max(1.0, 4.0 * float(getattr(bathymetry, "step", 0.25)))

    def depth(self, x, y):
        if self.flat is not None:
            return np.full(np.shape(x), float(self.flat))
        return self.bed.depth(x + self.sx, y + self.sy)

    def gradient(self, x, y):
        if self.flat is not None:
            return np.zeros(np.shape(x)), np.zeros(np.shape(x))
        return self.bed.gradient(x + self.sx, y + self.sy)

    def hessian(self, x, y):
        if self.flat is not None:
            z = np.zeros(np.shape(x))
            return z, z, z
        h = self.h
        gxp, gyp = self.gradient(x + h, y)
        gxm, gym = self.gradient(x - h, y)
        gxq, gyq = self.gradient(x, y + h)
        gxr, gyr = self.gradient(x, y - h)
        dxx = (gxp - gxm) / (2 * h)
        dyy = (gyq - gyr) / (2 * h)
        dxy = 0.5 * ((gyp - gym) / (2 * h) + (gxq - gxr) / (2 * h))
        return dxx, dxy, dyy

    def normal(self, x, y):
        """Unit normal into the water (D_x, D_y, -1) / L, and L."""
        gx, gy = self.gradient(x, y)
        L = np.sqrt(1.0 + gx * gx + gy * gy)
        return np.stack([gx / L, gy / L, -1.0 / L], axis=-1), L

    def max_depth(self, reach: float) -> float:
        if self.flat is not None:
            return float(self.flat)
        g = np.linspace(-reach, reach, 241)
        return float(np.max(self.depth(g[None, :], g[:, None])))


# --- stepping --------------------------------------------------------------------------------------------------------

def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _derivs(med, S, j):
    c, g = med.eval(S[:, 0], S[:, 1], S[:, 2], j)
    c2 = c * c
    d = np.empty_like(S)
    p = S[:, _P]
    d[:, 0:3] = c[:, None] * p
    d[:, _P] = -g / c2[:, None]
    d[:, _TAU] = 1.0 / c
    for dx, dp in ((_DXA, _DPA), (_DXB, _DPB)):
        DX = S[:, dx]
        gd = _dot(g, DX)
        d[:, dx] = gd[:, None] * p + c[:, None] * S[:, dp]
        d[:, dp] = (2.0 * gd / (c2 * c))[:, None] * g          # the Hessian of c is zero inside a layer
    return d


def _step(med, S, j, h):
    """One step of length h: exact (one Euler step of constant derivatives) in homogeneous water, else RK4 with |p|
    renormalised to 1 / c."""
    h = np.asarray(h, float)[:, None]
    k1 = _derivs(med, S, j)
    if med.homogeneous:
        return S + h * k1
    k2 = _derivs(med, S + 0.5 * h * k1, j)
    k3 = _derivs(med, S + 0.5 * h * k2, j)
    k4 = _derivs(med, S + h * k3, j)
    out = S + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    c = med.eval(out[:, 0], out[:, 1], out[:, 2], j)[0]
    out[:, _P] /= (c * np.linalg.norm(out[:, _P], axis=1))[:, None]
    return out


def _clearance(med, bed, S, j):
    """Signed distances (>= 0 in the cell): layer top, layer bottom, surface, bed (vertical)."""
    z = S[:, 2]
    return np.stack([z - med.zg[j], med.zg[j + 1] - z, z, bed.depth(S[:, 0], S[:, 1]) - z])


def _step_limit(med, bed, S, j, h_max, h_bed):
    c = med.eval(S[:, 0], S[:, 1], S[:, 2], j)[0]
    t = c[:, None] * S[:, _P]
    d = _clearance(med, bed, S, j)
    gx, gy = bed.gradient(S[:, 0], S[:, 1])
    rate = np.stack([t[:, 2], -t[:, 2], t[:, 2], gx * t[:, 0] + gy * t[:, 1] - t[:, 2]])
    with np.errstate(divide="ignore", invalid="ignore"):
        reach = np.where(rate < 0.0, d / -rate, np.inf)
    reach[3] = np.maximum(reach[3], h_bed)
    return np.maximum(np.minimum(h_max, reach.min(axis=0)), 1e-9)


def _land(med, bed, S0, j, h, tol):
    """One step; where it ends outside the cell, the step is shortened (Illinois on h, as own_rays._land) so that it
    ends on the cell's edge within `tol` m."""
    S1 = _step(med, S0, j, h)
    d = _clearance(med, bed, S1, j).min(axis=0)
    bad = d < -tol
    if not bad.any():
        return S1, h
    b = np.flatnonzero(bad)
    Sb, jb = S0[b], j[b]
    lo, hi = np.zeros(len(b)), h[b].copy()
    f_lo = np.full(len(b), tol)                      # the start is inside (it may sit on the edge it just left)
    f_hi = d[b]
    side = np.zeros(len(b), dtype=int)
    x, fx = hi.copy(), f_hi.copy()
    done = np.zeros(len(b), dtype=bool)
    for _ in range(80):
        den = f_hi - f_lo
        xn = np.where(den != 0.0, (lo * f_hi - hi * f_lo) / np.where(den != 0.0, den, 1.0), 0.5 * (lo + hi))
        xn = np.where((xn > lo) & (xn < hi), xn, 0.5 * (lo + hi))
        fn = _clearance(med, bed, _step(med, Sb, jb, xn), jb).min(axis=0)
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
    x = np.where(fx < -tol, lo, x)
    S1[b] = _step(med, Sb, jb, x)
    h = h.copy()
    h[b] = x
    return S1, h


def jacobian(S, c):
    """J = t . (dx_beta x dx_alpha) [n]: the ray tube's cross-section per d(alpha) d(beta) (signed)."""
    t = c[:, None] * S[:, _P]
    return _dot(t, np.cross(S[:, _DXB], S[:, _DXA]))


def _transform(S, rows, n, dn_of, grad_u, reflect: bool):
    """Carry the two paraxial rays of `rows` across a surface of unit normal n [m, 3] (any orientation) met by the
    central ray: through it (an interface where grad c jumps: `grad_u` = (grad u_old, grad u_new), reflect False) or
    off it (reflect True: `dn_of(dx_hit)` gives the normal's change at the neighbour's point, `grad_u` = grad u
    there). Ours: docs/tasks/OWN_RAYS_3D.md section 2.3. Updates S[rows] (including p when reflecting)."""
    s = S[rows]
    p = s[:, _P]
    c = 1.0 / np.linalg.norm(p, axis=1)
    t = c[:, None] * p
    tn = _dot(t, n)
    tn = np.where(np.abs(tn) > 1e-12, tn, np.where(tn < 0, -1e-12, 1e-12))
    pn = _dot(p, n)
    p_new = p - 2.0 * pn[:, None] * n if reflect else p
    t_new = c[:, None] * p_new
    for dx, dp in ((_DXA, _DPA), (_DXB, _DPB)):
        DX, DP = s[:, dx], s[:, dp]
        ds = -_dot(DX, n) / tn
        dx_hit = DX + t * ds[:, None]
        if reflect:
            gu = grad_u
            dpi = DP + gu * ds[:, None]
            dn = dn_of(dx_hit)
            dph = dpi - 2.0 * _dot(dpi, n)[:, None] * n - 2.0 * _dot(p, dn)[:, None] * n - 2.0 * pn[:, None] * dn
            s[:, dx] = dx_hit - t_new * ds[:, None]
            s[:, dp] = dph - gu * ds[:, None]
        else:
            gu_old, gu_new = grad_u
            s[:, dp] = DP + (gu_old - gu_new) * ds[:, None]
            s[:, dx] = dx_hit - t * ds[:, None]          # continuous (dx/ds is continuous where c is)
    s[:, _P] = p_new
    S[rows] = s


# --- tracing ---------------------------------------------------------------------------------------------------------

def _fan(env, med2d_env, source_depth, angles, n_alpha, beta_deg, n_beta, bottom_speed):
    if n_alpha is None or np.ndim(n_alpha) == 0:
        med2 = Medium2D(med2d_env, 1.0)
        alpha = launch_angles(med2, float(source_depth), angles, int(n_alpha or 241), float(bottom_speed))
    else:
        alpha = np.radians(np.asarray(n_alpha, float))
    if np.ndim(n_beta) == 0:
        beta = np.radians(np.linspace(float(beta_deg[0]), float(beta_deg[1]), int(n_beta)))
    else:
        beta = np.radians(np.asarray(n_beta, float))
    return alpha, beta


def trace3d(env, frequency: float, source, ranges, *, bathymetry=None, angles=(-30.0, 30.0), n_alpha=241,
            beta_deg=(-60.0, 60.0), n_beta=181, step: float | None = None, ssp_gradient=(0.0, 0.0), bottom=None,
            max_crossings: int = 2, min_coefficient: float = 1e-6, max_bounces: int = 1000, r_box: float | None = None,
            keep_paths=None, tol: float = 1e-8):
    """Trace a fan of rays from `source` (x, y, z; world frame, x north, y east, z down) and keep each ray's
    crossings of the cylinders of radius `ranges` about the source (module docstring).

    `env`: an OceanEnvironment (its profile, c-linear, and its bottom half-space); `bathymetry`: a sim/bathymetry.py
    Bathymetry in the world frame (None: level at env.depth); `angles` (deg) and `n_alpha`: the declination fan
    (own_rays.launch_angles refines it about critical angles; or an array of declinations in degrees); `beta_deg` and
    `n_beta`: the azimuth fan (deg from north towards east; or an array); `ssp_gradient`: (dc/dx, dc/dy) m/s per m
    about the world origin; `bottom`: a callable grazing (rad) -> complex coefficient in place of the environment's
    (exp(+i omega t)); `keep_paths`: indices of rays whose polylines are kept (plots).

    Returns a dict: alpha, beta (rad), the crossings (`cross`: flat arrays, one entry per crossing: ray, ir, m, x, y,
    z, tau, t [k, 3], c, J, dxa, dxb, dpa, dpb [k, 3], ns, nb, nc, refl, last_kind, last_coef), c_source, the
    medium, the bed, the bottom table, `paths` (when asked), `seconds`."""
    t_start = time.perf_counter()
    if str(getattr(env, "ssp_interpolation", "C")) != "C":
        raise OwnRays3DError(f"paths: own3d: ssp_interpolation {env.ssp_interpolation!r} is not carried (only C, c-linear)")
    if str(env.surface).lower() != "vacuum":
        raise OwnRays3DError(f"paths: own3d: surface {env.surface!r}: only a pressure-release (vacuum) surface is carried")
    if getattr(env, "altimetry", None) is not None:
        raise OwnRays3DError("paths: own3d: a sea-surface shape (altimetry) is not carried")
    if getattr(env, "ssp_range", None) is not None:
        raise OwnRays3DError("paths: own3d: water that changes with range (ssp_range) is not carried; use ssp_gradient")
    from .bathymetry import make_bathymetry
    src = np.asarray(source, float)
    ranges = np.atleast_1d(np.asarray(ranges, float))
    bathy = make_bathymetry({"plane": {"depth": env.depth}}) if bathymetry is None else make_bathymetry(bathymetry)
    bed = Bed3D(bathy, src[:2])
    if r_box is None:
        r_box = 1.05 * float(ranges.max()) + 100.0
    z, c = env.profile()
    med = Medium3D(z, c, bed.max_depth(r_box), ssp_gradient, origin=(-src[0], -src[1]))
    bottom_fn = bottom if bottom is not None else BottomTable(env, frequency)
    zs = float(src[2])
    if not (0.0 < zs < float(bed.depth(np.zeros(1), np.zeros(1))[0])):
        raise OwnRays3DError(f"paths: own3d: the source depth {zs:g} m is not in the water at the source")
    env2 = env
    if getattr(env, "bathymetry", None) is not None:
        import dataclasses
        env2 = dataclasses.replace(env, bathymetry=None)
    alpha, beta = _fan(env, env2, zs, angles, n_alpha, beta_deg, n_beta, env.bottom_speed if env.bottom_speed else 1.0e9)
    na, nbeta = len(alpha), len(beta)
    A, B = np.meshgrid(alpha, beta, indexing="ij")
    A, B = A.ravel(), B.ravel()
    n = len(A)
    j = med.layer(np.full(n, zs))
    c0 = med.eval(np.zeros(n), np.zeros(n), np.full(n, zs), j)[0]
    S = np.zeros((n, _NSTATE))
    S[:, 2] = zs
    ca, sa, cb, sb = np.cos(A), np.sin(A), np.cos(B), np.sin(B)
    S[:, 3], S[:, 4], S[:, 5] = ca * cb / c0, ca * sb / c0, sa / c0
    S[:, 10], S[:, 11], S[:, 12] = -sa * cb / c0, -sa * sb / c0, ca / c0
    S[:, 16], S[:, 17] = -ca * sb / c0, ca * cb / c0
    ns = np.zeros(n, dtype=np.int64)
    nb = np.zeros(n, dtype=np.int64)
    nc = np.zeros(n, dtype=np.int64)
    refl = np.ones(n, dtype=complex)
    last_kind = np.zeros(n, dtype=np.int64)
    last_coef = np.ones(n, dtype=complex)
    alive = np.ones(n, dtype=bool)
    crossings = np.zeros((n, len(ranges)), dtype=np.int16)
    stuck = np.zeros(n, dtype=np.int64)
    h_max = float(step) if step else float(np.clip(r_box / 300.0, 1.0, 50.0))
    h_bed = min(1.0, h_max)
    tau_max = 3.0 * r_box / float(np.min(med.cg))
    rec: list[dict] = []
    paths = None
    if keep_paths is not None:
        keep_paths = np.atleast_1d(np.asarray(keep_paths, dtype=int))
        paths = {int(i): [S[i, 0:3].copy()] for i in keep_paths}
    for _it in range(1_000_000):
        idx = np.flatnonzero(alive)
        if len(idx) == 0:
            break
        S0, ji = S[idx], j[idx]
        h = _step_limit(med, bed, S0, ji, h_max, h_bed)
        S1, h = _land(med, bed, S0, ji, h, tol)
        cc0 = med.eval(S0[:, 0], S0[:, 1], S0[:, 2], ji)[0]
        cc1 = med.eval(S1[:, 0], S1[:, 1], S1[:, 2], ji)[0]
        J0, J1 = jacobian(S0, cc0), jacobian(S1, cc1)
        _record(rec, ranges, idx, S0, S1, h, ji, med, crossings, max_crossings, ns, nb, nc, J0, refl, last_kind, last_coef)
        nc[idx] += (J0 * J1 < 0.0).astype(np.int64)
        stuck[idx] = np.where(h < 1e-10, stuck[idx] + 1, 0)
        S[idx] = S1
        if paths is not None:
            for i in np.intersect1d(idx, keep_paths):
                paths[int(i)].append(S[i, 0:3].copy())
        _events(med, bed, S, idx, j, ns, nb, refl, last_kind, last_coef, bottom_fn, tol)
        r = np.hypot(S[idx, 0], S[idx, 1])
        gone = (r > r_box) | (np.abs(refl[idx]) < min_coefficient) | (ns[idx] + nb[idx] > max_bounces)
        gone |= (S[idx, _TAU] > tau_max) | (stuck[idx] > 50) | (S[idx, 2] < -1.0)
        gone |= S[idx, 2] > bed.depth(S[idx, 0], S[idx, 1]) + 1.0
        alive[idx[gone]] = False
    cross = _concat(rec)
    return {"alpha": alpha, "beta": beta, "n_alpha": na, "n_beta": nbeta, "cross": cross, "c_source": float(c0[0]),
            "source": src, "ranges": ranges, "medium": med, "bed": bed, "bottom": bottom_fn, "paths": paths,
            "seconds": time.perf_counter() - t_start, "n_rays": n, "frequency": float(frequency), "max_crossings": int(max_crossings)}


_FIELDS = ("ray", "ir", "m", "x", "y", "z", "tau", "t", "c", "J", "dxa", "dxb", "dpa", "dpb", "gu", "ns", "nb", "nc",
           "refl", "last_kind", "last_coef")


def _concat(rec):
    if not rec:
        out = {k: np.zeros(0) for k in _FIELDS}
        for k in ("t", "dxa", "dxb", "dpa", "dpb", "gu"):
            out[k] = np.zeros((0, 3))
        for k in ("ray", "ir", "m", "ns", "nb", "nc", "last_kind"):
            out[k] = np.zeros(0, dtype=np.int64)
        for k in ("refl", "last_coef"):
            out[k] = np.zeros(0, dtype=complex)
        return out
    return {k: np.concatenate([r[k] for r in rec]) for k in _FIELDS}


def _record(rec, ranges, idx, S0, S1, h, ji, med, crossings, max_crossings, ns, nb, nc, J0, refl, last_kind, last_coef):
    """Each cylinder r = ranges[k] crossed inside the step (out or in): the state there, by a step from S0 of the
    chord's fraction of h, then carried along the ray onto the cylinder to first order."""
    r0 = np.hypot(S0[:, 0], S0[:, 1])
    r1 = np.hypot(S1[:, 0], S1[:, 1])
    lo, hi = np.minimum(r0, r1), np.maximum(r0, r1)
    a = np.searchsorted(ranges, lo, side="right")
    b = np.searchsorted(ranges, hi, side="right")
    cnt = b - a
    if not np.any(cnt > 0):
        return
    out = r1 > r0
    for k in range(int(cnt.max())):
        sel = np.flatnonzero(cnt > k)
        ir = np.where(out[sel], a[sel] + k, b[sel] - 1 - k)
        rows = idx[sel]
        m = crossings[rows, ir].astype(np.int64)
        crossings[rows, ir] += 1
        ok = m < max_crossings
        if not ok.any():
            continue
        sel, ir, rows, m = sel[ok], ir[ok], rows[ok], m[ok]
        R = ranges[ir]
        p0 = S0[sel, 0:2]
        dlt = S1[sel, 0:2] - p0
        qa = np.maximum(np.sum(dlt * dlt, axis=1), 1e-300)
        qb = np.sum(p0 * dlt, axis=1)
        qc = np.sum(p0 * p0, axis=1) - R * R
        disc = np.sqrt(np.maximum(qb * qb - qa * qc, 0.0))
        u = np.where(out[sel], (-qb + disc) / qa, (-qb - disc) / qa)
        u = np.clip(u, 0.0, 1.0)
        Sc = _step(med, S0[sel], ji[sel], u * h[sel])
        c, g = med.eval(Sc[:, 0], Sc[:, 1], Sc[:, 2], ji[sel])
        rr = np.hypot(Sc[:, 0], Sc[:, 1])
        rhat = Sc[:, 0:2] / np.maximum(rr, 1e-300)[:, None]
        tr = _dot(c[:, None] * Sc[:, 3:5], rhat)
        ds = np.where(np.abs(tr) > 1e-9, (R - rr) / np.where(np.abs(tr) > 1e-9, tr, 1.0), 0.0)
        Sc = Sc + ds[:, None] * _derivs(med, Sc, ji[sel])
        c, g = med.eval(Sc[:, 0], Sc[:, 1], Sc[:, 2], ji[sel])
        Jc = jacobian(Sc, c)
        rec.append({"ray": rows, "ir": ir, "m": m, "x": Sc[:, 0], "y": Sc[:, 1], "z": Sc[:, 2], "tau": Sc[:, _TAU],
                    "t": c[:, None] * Sc[:, _P], "c": c, "J": Jc, "dxa": Sc[:, _DXA], "dxb": Sc[:, _DXB],
                    "dpa": Sc[:, _DPA], "dpb": Sc[:, _DPB], "gu": -g / (c * c)[:, None], "ns": ns[rows].copy(),
                    "nb": nb[rows].copy(), "nc": nc[rows] + (J0[sel] * Jc < 0.0), "refl": refl[rows].copy(),
                    "last_kind": last_kind[rows].copy(), "last_coef": last_coef[rows].copy()})


def _events(med, bed, S, idx, j, ns, nb, refl, last_kind, last_coef, bottom_fn, tol):
    """At the end of a step: the surface or the bed reflects a ray that stands on it moving into it (direction
    mirrored, paraxial rays carried, coefficient and count); a layer edge moves the ray into the next layer and kicks
    its paraxial rays."""
    s = S[idx]
    jj = j[idx].copy()
    d = _clearance(med, bed, s, jj)
    edge = d <= 10.0 * tol
    c, g = med.eval(s[:, 0], s[:, 1], s[:, 2], jj)
    t = c[:, None] * s[:, _P]
    # the surface (flat, pressure release)
    hit = np.flatnonzero(edge[2] & (t[:, 2] < 0.0))
    if len(hit):
        nrm = np.tile([0.0, 0.0, 1.0], (len(hit), 1))
        _transform(s, hit, nrm, lambda dxh: np.zeros_like(dxh), -g[hit] / (c[hit] ** 2)[:, None], True)
        rows = idx[hit]
        ns[rows] += 1
        refl[rows] *= -1.0
        last_kind[rows] = 1
        last_coef[rows] = -1.0
        t[hit] = c[hit, None] * s[hit, 3:6]
    # the bed
    nw, L = bed.normal(s[:, 0], s[:, 1])
    hit = np.flatnonzero(edge[3] & (_dot(t, nw) < 0.0))
    if len(hit):
        sin_g = np.clip(-_dot(t[hit], nw[hit]), 0.0, 1.0)
        nh, Lh = nw[hit], L[hit]
        dxx, dxy, dyy = bed.hessian(s[hit, 0], s[hit, 1])

        def dn_of(dxh, nh=nh, Lh=Lh, dxx=dxx, dxy=dxy, dyy=dyy):
            dm = np.stack([dxx * dxh[:, 0] + dxy * dxh[:, 1], dxy * dxh[:, 0] + dyy * dxh[:, 1], np.zeros(len(dxh))], axis=1)
            return (dm - nh * _dot(nh, dm)[:, None]) / Lh[:, None]
        _transform(s, hit, nh, dn_of, -g[hit] / (c[hit] ** 2)[:, None], True)
        rb = bottom_fn(np.arcsin(sin_g))
        rb = np.broadcast_to(np.asarray(rb, dtype=complex), sin_g.shape)
        rows = idx[hit]
        nb[rows] += 1
        refl[rows] *= rb
        last_kind[rows] = 2
        last_coef[rows] = rb
        t[hit] = c[hit, None] * s[hit, 3:6]
    # depth layer edges (not the surface: the top layer's top is z = 0)
    nl = len(med.zg) - 1
    for row, stp in ((0, -1), (1, +1)):
        moving = (t[:, 2] < 0.0) if stp < 0 else (t[:, 2] > 0.0)
        cross = np.flatnonzero(edge[row] & moving & ((jj + stp) >= 0) & ((jj + stp) <= nl - 1) & ~edge[2])
        if len(cross):
            new_j = jj[cross] + stp
            cn, gn = med.eval(s[cross, 0], s[cross, 1], s[cross, 2], new_j)
            co = c[cross]
            nrm = np.tile([0.0, 0.0, 1.0], (len(cross), 1))
            _transform(s, cross, nrm, None, (-g[cross] / (co ** 2)[:, None], -gn / (co ** 2)[:, None]), False)
            jj[cross] = new_j
    S[idx] = s
    j[idx] = jj


# --- arrivals on the screen ------------------------------------------------------------------------------------------

def _images(cr, tr, keep):
    """Mirrored corners (own_rays.py's images in 3-D): a crossing within `reach` (its distance in depth to its
    declination neighbours of the same crossing) of the surface or the bed lends its mirror image across that
    boundary (vertical mirror about the boundary's depth below it) to the next bounce history when it heads for the
    boundary (times the boundary's coefficient), or to the history before when it has just come off it (divided by
    that reflection's coefficient). Returns the extra crossings as a dict of the same fields."""
    bed = tr["bed"]
    na, nbeta = tr["n_alpha"], tr["n_beta"]
    if len(cr["ray"]) == 0:
        return None
    # reach: the depth spacing to the declination neighbours of the same (ir, m), any history
    key = (cr["ir"] * 64 + cr["m"]) * (na * nbeta) + cr["ray"]
    order = np.argsort(key)
    ks = key[order]
    reach = np.zeros(len(key))
    for off in (-nbeta, nbeta):
        pos = np.searchsorted(ks, key + off)
        pos = np.clip(pos, 0, len(ks) - 1)
        hit = ks[pos] == key + off
        other = order[pos]
        reach = np.where(hit, np.maximum(reach, np.abs(cr["z"][other] - cr["z"])), reach)
    zb = bed.depth(cr["x"], cr["y"])
    extra = []
    for zbound, kind, toward in ((np.zeros(len(key)), 1, cr["t"][:, 2] < 0.0), (zb, 2, cr["t"][:, 2] > 0.0)):
        near = np.abs(cr["z"] - zbound) < reach
        for sel, sign in ((near & toward, +1), (near & ~toward & (cr["last_kind"] == kind), -1)):
            if not sel.any():
                continue
            e = {k: v[sel].copy() for k, v in cr.items()}
            if kind == 1:
                nrm = np.tile([0.0, 0.0, 1.0], (int(sel.sum()), 1))
            else:
                nrm, _ = bed.normal(e["x"], e["y"])      # the bed's tangent plane under the corner
            # mirror across the boundary's (tangent) plane: positions about the point straight below / above, vectors
            # by I - 2 n n^T; then back onto the cylinder along the mirrored ray (first order)
            off = np.stack([np.zeros_like(e["z"]), np.zeros_like(e["z"]), e["z"] - zbound[sel]], axis=1)
            sh = -2.0 * _dot(off, nrm)[:, None] * nrm
            for k in ("t", "dxa", "dxb", "dpa", "dpb", "gu"):
                e[k] = e[k] - 2.0 * _dot(e[k], nrm)[:, None] * nrm
            e["x"], e["y"], e["z"] = e["x"] + sh[:, 0], e["y"] + sh[:, 1], e["z"] + sh[:, 2]
            R = tr["ranges"][e["ir"]]
            rr_ = np.hypot(e["x"], e["y"])
            rh = np.stack([e["x"], e["y"]], axis=1) / np.maximum(rr_, 1e-300)[:, None]
            th_ = _dot(e["t"][:, 0:2], rh)
            ds = np.where(np.abs(th_) > 1e-9, (R - rr_) / np.where(np.abs(th_) > 1e-9, th_, 1.0), 0.0)
            e["x"], e["y"], e["z"] = e["x"] + ds * e["t"][:, 0], e["y"] + ds * e["t"][:, 1], e["z"] + ds * e["t"][:, 2]
            e["tau"] = e["tau"] + ds / e["c"]
            e["J"] = -e["J"]
            name = "ns" if kind == 1 else "nb"
            e[name] = e[name] + sign
            if sign > 0:
                if kind == 1:
                    coef = np.full(int(sel.sum()), -1.0 + 0j)
                else:
                    nw, _ = bed.normal(e["x"], e["y"])
                    sin_g = np.clip(np.abs(_dot(cr["t"][sel], nw)), 0.0, 1.0)
                    coef = np.broadcast_to(np.asarray(tr["bottom"](np.arcsin(sin_g)), dtype=complex), sin_g.shape)
                e["refl"] = e["refl"] * coef
            else:
                lc = e["last_coef"]
                e["refl"] = e["refl"] / np.where(lc != 0, lc, 1.0)
            e["image"] = np.ones(int(sel.sum()), dtype=bool)
            extra.append(e)
    if not extra:
        return None
    return {k: np.concatenate([e[k] for e in extra]) for k in extra[0]}


def arrivals3d(tr, bearings_deg, depths, *, tube: str = "fd", caustic_clip: float = 10.0,
               reflection_phase: str = "exp_plus_iwt", images: bool = True, centre_deg: float | None = None) -> Arrivals3D:
    """Arrivals at every receiver (bearing, depth, range) of the traced ranges, as Arrivals3D (sim/bellhop3d.py)
    keyed by (i_bearing, i_depth, i_range): complex amplitude (pressure re 1 m, exp(+i omega t), boundary and caustic
    phases folded in), delay, launch declination and azimuth, arrival declination and azimuth (rad; declination + down,
    azimuth from north towards east), bounce counts. Module docstring for the construction; `tube` "fd" (default:
    the triangle's own area on the screen) or "drt" (|J| of the paraxial rays, interpolated)."""
    if tube not in ("fd", "drt"):
        raise ValueError(f"own3d: tube {tube!r}: fd or drt")
    from .propagation import _check_reflection_phase
    _check_reflection_phase(reflection_phase, "own3d: reflection_phase")
    bearings = np.atleast_1d(np.asarray(bearings_deg, float))
    depths = np.atleast_1d(np.asarray(depths, float))
    ranges = tr["ranges"]
    src = tr["source"]
    out = Arrivals3D(float(tr.get("frequency", 0.0)), src.copy(), depths, ranges, bearings)
    for key in out.keys():
        for name in ("amplitude", "delay", "source_decl", "source_azim", "receiver_decl", "receiver_azim"):
            getattr(out, name)[key] = np.zeros(0, dtype=complex if name == "amplitude" else float)
        out.n_surface[key] = np.zeros(0, dtype=int)
        out.n_bottom[key] = np.zeros(0, dtype=int)
    cr = dict(tr["cross"])
    if len(cr["ray"]) == 0:
        return out
    cr["image"] = np.zeros(len(cr["ray"]), dtype=bool)
    if images:
        ex = _images(cr, tr, None)
        if ex is not None:
            cr = {k: np.concatenate([cr[k], ex[k]]) for k in cr}
    na, nbeta = tr["n_alpha"], tr["n_beta"]
    alpha, beta = tr["alpha"], tr["beta"]
    nl = na * nbeta
    centre = np.radians(centre_deg) if centre_deg is not None else float(np.angle(np.mean(np.exp(1j * beta))))
    c_s = tr["c_source"]
    hist = (cr["ir"] * 64 + cr["m"]) * (1 << 20) + cr["ns"] * 1024 + cr["nb"]
    K = hist * nl + cr["ray"]
    order = np.argsort(K, kind="stable")
    Ks = K[order]
    ia, ib = cr["ray"] // nbeta, cr["ray"] % nbeta
    # the two triangles of each quad: T1 = (i, j), (i+1, j), (i, j+1) anchored at (i, j); T2 = (i+1, j+1), (i+1, j),
    # (i, j+1) anchored at its (i+1, j) corner
    tris = []
    for (da1, db1, da2, db2), anchor_ok in (((1, 0, 0, 1), (ia + 1 < na) & (ib + 1 < nbeta)),
                                           ((0, 1, -1, 1), (ia - 1 >= 0) & (ib + 1 < nbeta))):
        v0 = np.flatnonzero(anchor_ok)
        l1 = (ia[v0] + da1) * nbeta + ib[v0] + db1
        l2 = (ia[v0] + da2) * nbeta + ib[v0] + db2
        found = []
        for ll in (l1, l2):
            k = hist[v0] * nl + ll
            pos = np.clip(np.searchsorted(Ks, k), 0, len(Ks) - 1)
            found.append((Ks[pos] == k, order[pos]))
        ok = found[0][0] & found[1][0]
        tris.append(np.stack([v0[ok], found[0][1][ok], found[1][1][ok]], axis=1))
    tri = np.concatenate(tris) if tris else np.zeros((0, 3), dtype=int)
    if len(tri) == 0:
        return out
    # screen coordinates: u = R * (bearing - centre), z
    R = ranges[cr["ir"]]
    th = np.angle(np.exp(1j * (np.arctan2(cr["y"], cr["x"]) - centre)))
    u = R * th
    zz = cr["z"]
    tu, tz = u[tri], zz[tri]
    keep = (np.ptp(th[tri], axis=1) < np.pi)
    tri, tu, tz = tri[keep], tu[keep], tz[keep]
    du1, dz1 = tu[:, 1] - tu[:, 0], tz[:, 1] - tz[:, 0]
    du2, dz2 = tu[:, 2] - tu[:, 0], tz[:, 2] - tz[:, 0]
    det = du1 * dz2 - dz1 * du2
    good = np.abs(det) > 1e-12
    tri, tu, tz, det = tri[good], tu[good], tz[good], det[good]
    # receivers: relative bearings sorted, depths sorted (a tiny irrational offset breaks ties on shared edges)
    rb = np.angle(np.exp(1j * (np.radians(bearings) - centre)))
    ob = np.argsort(rb)
    rbs = rb[ob]
    od = np.argsort(depths)
    ds_ = depths[od]
    ir_t = cr["ir"][tri[:, 0]]
    Rt = ranges[ir_t]
    eps_u, eps_z = 1.0e-7 * np.pi, 1.0e-7 * np.e
    b_lo = np.searchsorted(rbs * 1.0, (tu.min(axis=1) - eps_u) / Rt, side="left")
    b_hi = np.searchsorted(rbs * 1.0, (tu.max(axis=1) - eps_u) / Rt, side="right")
    z_lo = np.searchsorted(ds_, tz.min(axis=1) - eps_z, side="left")
    z_hi = np.searchsorted(ds_, tz.max(axis=1) - eps_z, side="right")
    nbx, nzx = np.maximum(b_hi - b_lo, 0), np.maximum(z_hi - z_lo, 0)
    cnt = nbx * nzx
    if cnt.sum() == 0:
        return out
    rep = np.repeat(np.arange(len(tri)), cnt)
    off = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    kb = b_lo[rep] + off // np.maximum(nzx[rep], 1)
    kz = z_lo[rep] + off % np.maximum(nzx[rep], 1)
    pu = rbs[kb] * Rt[rep] + eps_u
    pz = ds_[kz] + eps_z
    e_u, e_z = pu - tu[rep, 0], pz - tz[rep, 0]
    w1 = (e_u * dz2[rep] - e_z * du2[rep]) / det[rep]
    w2 = (du1[rep] * e_z - dz1[rep] * e_u) / det[rep]
    w0 = 1.0 - w1 - w2
    inside = (w0 >= 0.0) & (w1 >= 0.0) & (w2 >= 0.0)
    if inside.any():
        # a receiver under the bed gets nothing (a triangle of rays that pass either side of a seamount covers it)
        kb_i, kz_i, rep_i = kb[inside], kz[inside], rep[inside]
        brg_i = rbs[kb_i] + centre
        x_i, y_i = Rt[rep_i] * np.cos(brg_i), Rt[rep_i] * np.sin(brg_i)
        wet = ds_[kz_i] < tr["bed"].depth(x_i, y_i)
        inside[np.flatnonzero(inside)[~wet]] = False
    rep, kb, kz, w0, w1, w2 = rep[inside], kb[inside], kz[inside], w0[inside], w1[inside], w2[inside]
    if len(rep) == 0:
        return out
    W = np.stack([w0, w1, w2], axis=1)
    V = tri[rep]                                         # [k, 3] crossing indices
    bi, zi = ob[kb], od[kz]
    Rk = Rt[rep]
    brg = np.radians(bearings[bi])
    xr = np.stack([src[0] + Rk * np.cos(brg), src[1] + Rk * np.sin(brg), depths[zi]], axis=1)
    # delays: each corner's, carried to the receiver to second order, then weighted
    tau = np.zeros(len(rep))
    for col in range(3):
        v = V[:, col]
        xv = np.stack([cr["x"][v] + src[0], cr["y"][v] + src[1], cr["z"][v]], axis=1)
        d = xr - xv
        p = cr["t"][v] / cr["c"][v][:, None]
        X = np.stack([cr["dxa"][v], cr["dxb"][v], cr["t"][v]], axis=2)          # columns
        okJ = np.abs(cr["J"][v]) > 1e-3
        coef = np.zeros((len(v), 3))
        if okJ.any():
            coef[okJ] = np.linalg.solve(X[okJ], d[okJ][..., None])[..., 0]
        dp = coef[:, 0:1] * cr["dpa"][v] + coef[:, 1:2] * cr["dpb"][v] + coef[:, 2:3] * cr["gu"][v]
        tau += W[:, col] * (cr["tau"][v] + _dot(p, d) + 0.5 * _dot(d, dp))
    a_launch = np.sum(W * alpha[cr["ray"][V] // nbeta], axis=1)
    b_launch = np.sum(W * beta[cr["ray"][V] % nbeta], axis=1)
    tvec = np.einsum("kc,kcd->kd", W, cr["t"][V])
    tvec /= np.linalg.norm(tvec, axis=1)[:, None]
    c_r = np.sum(W * cr["c"][V], axis=1)
    if tube == "fd":
        aa, bb = alpha[cr["ray"][V] // nbeta], beta[cr["ray"][V] % nbeta]
        omega = 0.5 * np.abs((aa[:, 1] - aa[:, 0]) * (bb[:, 2] - bb[:, 0]) - (aa[:, 2] - aa[:, 0]) * (bb[:, 1] - bb[:, 0]))
        area = 0.5 * np.abs(det[rep])
        rhat = np.stack([np.cos(brg), np.sin(brg)], axis=1)
        tn = np.abs(_dot(tvec[:, 0:2], rhat))
        amp2 = c_r * np.cos(a_launch) * omega / (c_s * np.maximum(area * tn, 1e-300))
    else:
        Jw = np.abs(np.sum(W * cr["J"][V], axis=1))
        amp2 = c_r * np.cos(a_launch) / (c_s * np.maximum(Jw, 1e-300))
    slant = np.linalg.norm(xr - src, axis=1)
    amp = np.sqrt(np.minimum(amp2, (caustic_clip / slant) ** 2))
    refl = np.sum(W * cr["refl"][V], axis=1)
    near = V[np.arange(len(V)), np.argmax(W, axis=1)]
    ncau = cr["nc"][near]
    a = amp * refl * (1j) ** (ncau % 4)
    if reflection_phase == "legacy_d36":
        a = np.conj(a)
    v0 = V[:, 0]
    nsur, nbot = cr["ns"][v0], cr["nb"][v0]
    ir = cr["ir"][v0]
    node = (bi * len(depths) + zi) * len(ranges) + ir
    srt = np.argsort(node, kind="stable")
    node_s = node[srt]
    starts = np.searchsorted(node_s, np.unique(node_s))
    ends = np.r_[starts[1:], len(node_s)]
    decl = np.arcsin(np.clip(tvec[:, 2], -1.0, 1.0))
    azim = np.arctan2(tvec[:, 1], tvec[:, 0])
    for s0, s1 in zip(starts, ends):
        sl = srt[s0:s1]
        nd = int(node_s[s0])
        key = (nd // (len(depths) * len(ranges)), (nd // len(ranges)) % len(depths), nd % len(ranges))
        out.amplitude[key] = a[sl]
        out.delay[key] = tau[sl]
        out.source_decl[key] = a_launch[sl]
        out.source_azim[key] = b_launch[sl]
        out.receiver_decl[key] = decl[sl]
        out.receiver_azim[key] = azim[sl]
        out.n_surface[key] = nsur[sl].astype(int)
        out.n_bottom[key] = nbot[sl].astype(int)
    return out


# --- the provider ----------------------------------------------------------------------------------------------------

PATHS3D = ("bellhop3d", "own3d")
# keys of Bellhop3D's run that `own3d` does not take (refused, so nobody thinks they act)
BELLHOP3D_ONLY_KEYS = ("n_alpha", "n_beta", "grid_step", "max_file_mb", "timeout", "tl_run_type")
OWN3D_KEYS = ("own3d_alpha", "own3d_beta", "own3d_step", "own3d_tube", "own3d_caustic_clip", "own3d_crossings",
              "own3d_ssp_gradient")


class OwnRays3DProvider(Bellhop3DProvider):
    """The `eigenray3d` tier with our own 3-D tracer making the eigenrays (`propagation.paths: own3d`, opt-in;
    module docstring). Everything after the eigenrays at the nodes is Bellhop3DProvider's own code: the nodes
    (bearing_step, range_step, depth_step), the arrival floor and cap, the wind's loss per surface bounce, the
    first-order delay correction from a node to its point, `batched_eigenrays`. There is no TL run and no scaling:
    the triangles conserve the fan's energy themselves.

    Keys of `own3d` only: `own3d_alpha` (base declinations over `angles`, refined about critical angles as the 2-D
    tracer's fan; default 241), `own3d_beta` (azimuths over `azimuth_span` plus the spread of the bearings asked;
    default 241), `own3d_step` (largest step, m; default box / 300 within 1 to 50), `own3d_tube` (fd or drt),
    `own3d_caustic_clip` (10), `own3d_crossings` (2: crossings of a range cylinder kept per ray, out and back),
    `own3d_ssp_gradient` ([dc/dx, dc/dy] m/s per m about the world origin, added to the profile: water that varies
    across the bearing; default none)."""

    def __init__(self, env, frequency: float, max_range: float, *, own3d_alpha: int = 241, own3d_beta: int = 241,
                 own3d_step: float | None = None, own3d_tube: str = "fd", own3d_caustic_clip: float = 10.0,
                 own3d_crossings: int = 2, own3d_ssp_gradient=None, **kw):
        for key in BELLHOP3D_ONLY_KEYS:
            if key in kw:
                raise ValueError(f"propagation.{key} is a key of Bellhop3D's run (`paths: bellhop3d`); `paths: own3d` "
                                 f"does not take it (its fan: own3d_alpha, own3d_beta)")
        super().__init__(env, frequency, max_range, **kw)
        if own3d_tube not in ("fd", "drt"):
            raise ValueError(f"propagation.own3d_tube {own3d_tube!r}: fd or drt")
        self.own3d_alpha, self.own3d_beta = int(own3d_alpha), int(own3d_beta)
        if self.own3d_alpha < 3 or self.own3d_beta < 3:
            raise ValueError("propagation.own3d_alpha and own3d_beta: at least 3")
        self.own3d_step = own3d_step
        self.own3d_tube = own3d_tube
        self.own3d_caustic_clip = float(own3d_caustic_clip)
        self.own3d_crossings = int(own3d_crossings)
        self.own3d_ssp_gradient = (0.0, 0.0) if own3d_ssp_gradient is None else tuple(float(v) for v in own3d_ssp_gradient)
        self.program = PROGRAM
        self.program_args = []
        self.bottom_table = BottomTable(env, frequency)
        # refuse now what the tracer does not carry
        if getattr(env, "ssp_interpolation", "C") != "C" or str(env.surface).lower() != "vacuum":
            raise OwnRays3DError("paths: own3d: only a c-linear profile and a pressure-release surface are carried")

    def _eigenray_label(self) -> str:
        return "own3d_numpy"

    def _trace(self, key, it, iz, ir) -> None:
        th, zs, rs = np.unique(it), np.unique(iz), np.unique(ir)
        bearings = th * self.bearing_step
        centre = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(bearings))))))
        spread = float(np.degrees(np.max(np.abs(np.angle(np.exp(1j * np.radians(bearings - centre))))))) if len(th) > 1 else 0.0
        half = 0.5 * self.azimuth_span + spread
        sx, sy, sz = key
        t0 = time.perf_counter()
        gx, gy = self.own3d_ssp_gradient
        tr = trace3d(self.env, self.frequency, (sx, sy, sz), self.ranges[rs], bathymetry=self.bed, angles=self.angles,
                     n_alpha=self.own3d_alpha, beta_deg=(centre - half, centre + half), n_beta=self.own3d_beta,
                     step=self.own3d_step, ssp_gradient=(gx, gy), bottom=self.bottom_table,
                     max_crossings=self.own3d_crossings)
        arr = arrivals3d(tr, bearings, self.depths[zs], tube=self.own3d_tube, caustic_clip=self.own3d_caustic_clip,
                         reflection_phase=self.reflection_phase, centre_deg=centre)
        self.runs.append(dict(receivers=len(th) * len(zs) * len(rs), seconds=time.perf_counter() - t0, bytes=0,
                              program=PROGRAM, program_args=[], rays=int(tr["n_rays"]), trace_seconds=tr["seconds"]))
        cache = self._cache.setdefault(key, {})
        for k in arr.keys():
            amp = arr.amplitude[k]
            order = np.argsort(-np.abs(amp))
            cache[(int(th[k[0]]), int(zs[k[1]]), int(rs[k[2]]))] = Merged(
                amp[order], arr.delay[k][order], arr.source_decl[k][order], arr.source_azim[k][order],
                arr.receiver_decl[k][order], arr.receiver_azim[k][order], arr.n_surface[k][order],
                arr.n_bottom[k][order], np.ones(len(amp), dtype=int))


def make_eigenray3d_provider(env, options: dict):
    """The `eigenray3d` tier's provider: Bellhop3D's (`paths: bellhop3d`, the default) or ours (`paths: own3d`,
    opt-in, sonar-0r95). Unknown keys are refused with the nearest known one."""
    import difflib
    import inspect
    opts = dict(options)
    paths = opts.pop("paths", "bellhop3d")
    if paths not in PATHS3D:
        near = difflib.get_close_matches(str(paths), PATHS3D, 1)
        raise ValueError(f"propagation.paths: {paths!r} for fidelity eigenray3d: one of {list(PATHS3D)}"
                         + (f" (did you mean {near[0]!r}?)" if near else ""))
    shared = [k for k in inspect.signature(Bellhop3DProvider.__init__).parameters if k not in ("self", "env")]
    if paths == "own3d":
        known = [k for k in shared if k not in BELLHOP3D_ONLY_KEYS] + list(OWN3D_KEYS)
    else:
        known = shared
    for key in opts:
        if key not in known:
            if paths == "bellhop3d" and key in OWN3D_KEYS:
                raise ValueError(f"propagation.{key} is a key of `paths: own3d` (sonar-0r95); Bellhop3D does not take it")
            if paths == "own3d" and key in BELLHOP3D_ONLY_KEYS:
                raise ValueError(f"propagation.{key} is a key of Bellhop3D's run (`paths: bellhop3d`); `paths: own3d` "
                                 "does not take it (its fan: own3d_alpha, own3d_beta)")
            near = difflib.get_close_matches(key, known, 1)
            raise ValueError(f"propagation.{key}: unknown key for fidelity eigenray3d"
                             + (f"; did you mean {near[0]!r}?" if near else f" (known: {', '.join(sorted(known))})"))
    if paths == "own3d":
        return OwnRays3DProvider(env, **opts)
    return Bellhop3DProvider(env, **opts)
