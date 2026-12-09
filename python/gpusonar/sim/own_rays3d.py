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

import math
import time

import numpy as np

from .bellhop3d import Arrivals3D, Bellhop3DProvider, Merged
from .own_rays import BottomTable, Medium as Medium2D, OwnRaysError, launch_angles

PROGRAM = "own3d"

# state columns: position, slowness, delay, then the two paraxial rays (dx, dp) for alpha and beta
_P = slice(3, 6)
_TAU = 6
_DXA, _DPA, _DXB, _DPB = slice(7, 10), slice(10, 13), slice(13, 16), slice(16, 19)
_E = slice(19, 22)              # N x 2-D: the unit normal of the ray's vertical plane (zero in 3-D); constant
_NSTATE = 22


class OwnRays3DError(OwnRaysError):
    """A feature the own 3-D tracer does not carry (it refuses rather than ignore it)."""


# --- the medium ------------------------------------------------------------------------------------------------------

class Medium3D:
    """c(x, y, z) = c_p(z) + gx (x - ox) + gy (y - oy): one c-linear profile (held below its last point) plus an
    optional constant horizontal gradient (m/s per m, `gradient`), (ox, oy) the point where the profile holds, in the
    run's frame. Within a depth layer every second derivative of c is zero; the layer edges are interfaces where c_z
    jumps (the paraxial rays are kicked there). The cell of a ray is its depth layer; the faces of a cell are planes
    normal to an axis (here z only: `face_axes`, `face_sides`)."""

    face_axes = (2, 2)
    face_sides = (-1, +1)
    planar = False

    def __init__(self, z, c, z_max: float, gradient=(0.0, 0.0), origin=(0.0, 0.0), z_min: float = 0.0):
        z, c = np.asarray(z, float), np.asarray(c, float)
        if z[0] > 0.0:
            z, c = np.r_[0.0, z], np.r_[c[0], c]
        if z_min < z[0]:                                       # a surface shape above z = 0: c held above the profile
            z, c = np.r_[z_min - 10.0, z], np.r_[c[0], c]
        bottom = max(float(z_max), float(z[-1])) + 10.0
        if bottom > z[-1]:
            z, c = np.r_[z, bottom], np.r_[c, c[-1]]
        self.zg, self.cg = z, c
        self.gz = np.diff(c) / np.diff(z)
        self.gx, self.gy = (float(v) for v in gradient)
        self.ox, self.oy = (float(v) for v in origin)
        self.homogeneous = bool(np.all(self.gz == 0.0) and self.gx == 0.0 and self.gy == 0.0)
        self.c_min = float(np.min(c))

    def layer(self, z):
        return np.clip(np.searchsorted(self.zg, z, side="right") - 1, 0, len(self.zg) - 2)

    def cell(self, x, y, z):
        return self.layer(z)

    def eval(self, x, y, z, j):
        """c [n], grad c [n, 3] and the Hessian (None: zero) on depth layer j (its linear form, also a little beyond
        its edges)."""
        c = self.cg[j] + self.gz[j] * (z - self.zg[j])
        if self.gx or self.gy:
            c = c + self.gx * (x - self.ox) + self.gy * (y - self.oy)
        g = np.empty((len(np.atleast_1d(z)), 3))
        g[:, 0], g[:, 1], g[:, 2] = self.gx, self.gy, self.gz[j]
        return c, g, None

    def faces(self, x, y, z, j):
        """Signed distances to the cell's faces (>= 0 inside), one row per face."""
        return np.stack([z - self.zg[j], self.zg[j + 1] - z])

    def neighbour(self, j, row):
        new = j + (-1 if row == 0 else 1)
        return new, (new >= 0) & (new <= len(self.zg) - 2)

    def c_at(self, x, y, z):
        z = np.atleast_1d(np.asarray(z, float))
        return self.eval(np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float)), z, self.layer(z))[0]


class GridMedium3D:
    """A 3-D sound-speed field on a rectilinear grid, trilinear in each brick (the hexahedral interpolation that
    Bellhop3D's user guide (Porter, 2024, section III.C, "confirmed": read in the guide) describes for its 'H' option:
    c linear in depth at the four corners, then bilinear in x and y; the same as trilinear). Given in the world frame
    (x north, y east, z down; m) and held beyond the grid (padded with copies of its edge values). Inside a brick the
    Hessian has only its cross terms; the brick faces are interfaces where the gradient jumps (the paraxial rays are
    kicked there). Ours as implemented (no Bellhop3D source read)."""

    face_axes = (0, 0, 1, 1, 2, 2)
    face_sides = (-1, +1, -1, +1, -1, +1)
    planar = False
    homogeneous = False

    def __init__(self, x, y, z, c, source_xy=(0.0, 0.0), z_max: float = 0.0):
        x, y, z = (np.asarray(v, float) for v in (x, y, z))
        c = np.asarray(c, float)
        if c.shape != (len(x), len(y), len(z)):
            raise OwnRays3DError(f"own3d_ssp_grid: speed must be [len(x), len(y), len(z)] = {(len(x), len(y), len(z))}, got {c.shape}")
        if np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0) or np.any(np.diff(z) <= 0):
            raise OwnRays3DError("own3d_ssp_grid: x, y and z must increase")
        x = x - float(source_xy[0])
        y = y - float(source_xy[1])
        big = 1.0e7
        x = np.r_[x[0] - big, x, x[-1] + big]
        y = np.r_[y[0] - big, y, y[-1] + big]
        c = np.concatenate([c[:1], c, c[-1:]], axis=0)
        c = np.concatenate([c[:, :1], c, c[:, -1:]], axis=1)
        lo, hi = min(0.0, z[0]) - 1.0, max(z[-1], z_max) + 10.0
        if z[0] > lo:
            z, c = np.r_[lo, z], np.concatenate([c[:, :, :1], c], axis=2)
        if z[-1] < hi:
            z, c = np.r_[z, hi], np.concatenate([c, c[:, :, -1:]], axis=2)
        self.xg, self.yg, self.zg, self.C = x, y, z, c
        self.nx, self.ny, self.nz = len(x) - 1, len(y) - 1, len(z) - 1          # cells per axis
        self.c_min = float(np.min(c))

    def _split(self, cell):
        iz = cell % self.nz
        iy = (cell // self.nz) % self.ny
        ix = cell // (self.nz * self.ny)
        return ix, iy, iz

    def cell(self, x, y, z):
        ix = np.clip(np.searchsorted(self.xg, x, side="right") - 1, 0, self.nx - 1)
        iy = np.clip(np.searchsorted(self.yg, y, side="right") - 1, 0, self.ny - 1)
        iz = np.clip(np.searchsorted(self.zg, z, side="right") - 1, 0, self.nz - 1)
        return (ix * self.ny + iy) * self.nz + iz

    def eval(self, x, y, z, cell):
        ix, iy, iz = self._split(cell)
        hx, hy, hz = self.xg[ix + 1] - self.xg[ix], self.yg[iy + 1] - self.yg[iy], self.zg[iz + 1] - self.zg[iz]
        sx, sy, sz = (x - self.xg[ix]) / hx, (y - self.yg[iy]) / hy, (z - self.zg[iz]) / hz
        C = self.C
        k = [[[C[ix + a, iy + b, iz + d] for d in (0, 1)] for b in (0, 1)] for a in (0, 1)]
        w = lambda s_, a: s_ if a else 1.0 - s_                                     # noqa: E731
        dw = lambda a: 1.0 if a else -1.0                                           # noqa: E731
        c = np.zeros(len(cell))
        g = np.zeros((len(cell), 3))
        H = np.zeros((len(cell), 3, 3))
        for a in (0, 1):
            for b in (0, 1):
                for d in (0, 1):
                    v = k[a][b][d]
                    c += w(sx, a) * w(sy, b) * w(sz, d) * v
                    g[:, 0] += dw(a) * w(sy, b) * w(sz, d) * v
                    g[:, 1] += w(sx, a) * dw(b) * w(sz, d) * v
                    g[:, 2] += w(sx, a) * w(sy, b) * dw(d) * v
                    H[:, 0, 1] += dw(a) * dw(b) * w(sz, d) * v
                    H[:, 0, 2] += dw(a) * w(sy, b) * dw(d) * v
                    H[:, 1, 2] += w(sx, a) * dw(b) * dw(d) * v
        g[:, 0] /= hx
        g[:, 1] /= hy
        g[:, 2] /= hz
        H[:, 0, 1] /= hx * hy
        H[:, 0, 2] /= hx * hz
        H[:, 1, 2] /= hy * hz
        H[:, 1, 0], H[:, 2, 0], H[:, 2, 1] = H[:, 0, 1], H[:, 0, 2], H[:, 1, 2]
        return c, g, H

    def faces(self, x, y, z, cell):
        ix, iy, iz = self._split(cell)
        return np.stack([x - self.xg[ix], self.xg[ix + 1] - x, y - self.yg[iy], self.yg[iy + 1] - y,
                         z - self.zg[iz], self.zg[iz + 1] - z])

    def neighbour(self, cell, row):
        ix, iy, iz = self._split(cell)
        step = -1 if row % 2 == 0 else 1
        if row < 2:
            ix = ix + step
            ok = (ix >= 0) & (ix <= self.nx - 1)
        elif row < 4:
            iy = iy + step
            ok = (iy >= 0) & (iy <= self.ny - 1)
        else:
            iz = iz + step
            ok = (iz >= 0) & (iz <= self.nz - 1)
        return (np.clip(ix, 0, self.nx - 1) * self.ny + np.clip(iy, 0, self.ny - 1)) * self.nz + np.clip(iz, 0, self.nz - 1), ok

    def c_at(self, x, y, z):
        x, y, z = (np.atleast_1d(np.asarray(v, float)) for v in (x, y, z))
        return self.eval(x, y, z, self.cell(x, y, z))[0]


class Bed3D:
    """The bed in the run's frame (the source at x = y = 0): depth, gradient and Hessian of a sim/bathymetry.py
    Bathymetry (world frame) shifted by the source's horizontal position. The Hessian is the central difference of
    the gradient over `h` m (ours; analytic gradients of the shipped forms, numerical ones of the tables)."""

    def __init__(self, bathymetry, source_xy=(0.0, 0.0)):
        self.bed = bathymetry
        self.sx, self.sy = (float(v) for v in source_xy)
        self.flat = bathymetry.flat_depth
        self.h = max(1.0, 4.0 * float(getattr(bathymetry, "step", 0.25)))
        self.top = None          # the sea surface's shape (a Bed3D of its depth, positive down), or None: z = 0
        self.top_fn = None       # the surface's coefficient (grazing rad -> complex), or None: -1 (pressure release)
        self.patches = None      # bottom type per (x, y): (x, y, index[len(x)][len(y)], [coefficient functions])

    # the surface
    def surface_depth(self, x, y):
        return np.zeros(np.shape(x)) if self.top is None else self.top.depth(x, y)

    def surface_gradient(self, x, y):
        return (np.zeros(np.shape(x)), np.zeros(np.shape(x))) if self.top is None else self.top.gradient(x, y)

    def surface_normal(self, x, y):
        """Unit normal into the water at the surface (-A_x, -A_y, 1) / L (down), and L."""
        ax, ay = self.surface_gradient(x, y)
        L = np.sqrt(1.0 + ax * ax + ay * ay)
        return np.stack([-ax / L, -ay / L, 1.0 / L], axis=-1), L

    def surface_coefficient(self, grazing):
        if self.top_fn is None:
            return np.full(np.shape(grazing), -1.0 + 0j)
        return np.broadcast_to(np.asarray(self.top_fn(grazing), dtype=complex), np.shape(grazing))

    def bottom_coefficient(self, bottom_fn, grazing, x, y):
        """The bed's coefficient at grazing angles for bounces at run-frame (x, y): `bottom_fn`, or per patch (the
        type of the nearest node of the patch grid: piecewise constant, ours)."""
        if self.patches is None:
            return np.broadcast_to(np.asarray(bottom_fn(grazing), dtype=complex), np.shape(grazing))
        px, py, index, fns = self.patches
        ix = np.clip(np.rint(np.interp(x + self.sx, px, np.arange(len(px)))).astype(int), 0, len(px) - 1)
        iy = np.clip(np.rint(np.interp(y + self.sy, py, np.arange(len(py)))).astype(int), 0, len(py) - 1)
        k = index[ix, iy]
        out = np.zeros(np.shape(grazing), dtype=complex)
        for t in np.unique(k):
            sel = k == t
            out[sel] = np.broadcast_to(np.asarray(fns[int(t)](grazing[sel]), dtype=complex), (int(sel.sum()),))
        return out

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


def _effective(med, S, g):
    """The gradient the ray turns by: grad c, or in N x 2-D its part in the ray's vertical plane (P g, P = I - e e^T)."""
    if not med.planar:
        return g
    e = S[:, _E]
    return g - e * _dot(e, g)[:, None]


def _derivs(med, S, j):
    """d/ds of the state. N x 2-D (`med.planar`): the ray turns only by the part of grad c in its vertical plane, and
    the paraxial rays by the change of that part (for the azimuthal one, also the turn of the plane itself, de/dbeta =
    (-e_y, e_x, 0)); ours, docs/tasks/OWN_RAYS_3D.md section 2.7."""
    c, g, H = med.eval(S[:, 0], S[:, 1], S[:, 2], j)
    c2 = c * c
    d = np.empty_like(S)
    p = S[:, _P]
    ge = _effective(med, S, g)
    d[:, 0:3] = c[:, None] * p
    d[:, _P] = -ge / c2[:, None]
    d[:, _TAU] = 1.0 / c
    d[:, _E] = 0.0
    for dx, dp in ((_DXA, _DPA), (_DXB, _DPB)):
        DX = S[:, dx]
        gd = _dot(g, DX)
        d[:, dx] = gd[:, None] * p + c[:, None] * S[:, dp]
        dG = np.zeros_like(DX) if H is None else np.einsum("nij,nj->ni", H, DX)
        if med.planar:
            e = S[:, _E]
            dG = dG - e * _dot(e, dG)[:, None]
            if dx == _DXB:
                de = np.stack([-e[:, 1], e[:, 0], np.zeros(len(e))], axis=1)
                dG = dG - de * _dot(e, g)[:, None] - e * _dot(de, g)[:, None]
        d[:, dp] = -dG / c2[:, None] + (2.0 * gd / (c2 * c))[:, None] * ge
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
    """Signed distances (>= 0 in the cell): the cell's faces, then the surface, then the bed (vertical)."""
    f = med.faces(S[:, 0], S[:, 1], S[:, 2], j)
    return np.concatenate([f, (S[:, 2] - bed.surface_depth(S[:, 0], S[:, 1]))[None, :],
                           (bed.depth(S[:, 0], S[:, 1]) - S[:, 2])[None, :]])


def _step_limit(med, bed, S, j, h_max, h_bed):
    c = med.eval(S[:, 0], S[:, 1], S[:, 2], j)[0]
    t = c[:, None] * S[:, _P]
    d = _clearance(med, bed, S, j)
    gx, gy = bed.gradient(S[:, 0], S[:, 1])
    ax_, ay_ = bed.surface_gradient(S[:, 0], S[:, 1])
    rate = [-sd * t[:, ax] for ax, sd in zip(med.face_axes, med.face_sides)]
    rate = np.stack(rate + [t[:, 2] - ax_ * t[:, 0] - ay_ * t[:, 1], gx * t[:, 0] + gy * t[:, 1] - t[:, 2]])
    with np.errstate(divide="ignore", invalid="ignore"):
        reach = np.where(rate < 0.0, d / -rate, np.inf)
    reach[-1] = np.maximum(reach[-1], h_bed)
    if bed.top is not None:
        reach[-2] = np.maximum(reach[-2], h_bed)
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
            dn = dn_of(dx_hit, dx is _DXB)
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
            keep_paths=None, tol: float = 1e-8, ssp_grid=None, mode: str = "3d", engine: str = "numpy",
            altimetry=None, surface_reflection=None, bottom_patches=None):
    """Trace a fan of rays from `source` (x, y, z; world frame, x north, y east, z down) and keep each ray's
    crossings of the cylinders of radius `ranges` about the source (module docstring).

    `env`: an OceanEnvironment (its profile, c-linear, and its bottom half-space); `bathymetry`: a sim/bathymetry.py
    Bathymetry in the world frame (None: level at env.depth); `angles` (deg) and `n_alpha`: the declination fan
    (own_rays.launch_angles refines it about critical angles; or an array of declinations in degrees); `beta_deg` and
    `n_beta`: the azimuth fan (deg from north towards east; or an array); `ssp_gradient`: (dc/dx, dc/dy) m/s per m
    about the world origin; `bottom`: a callable grazing (rad) -> complex coefficient in place of the environment's
    (exp(+i omega t)); `keep_paths`: indices of rays whose polylines are kept (plots); `ssp_grid`: a 3-D field
    {x, y, z, c[len(x)][len(y)][len(z)]} (world frame, m and m/s; GridMedium3D) in place of the profile and gradient;
    `mode`: "3d" (default) or "nx2d" (each ray stays in its launch azimuth's vertical plane: N x 2-D through the same
    machinery, section 2.7); `engine`: "numpy" (default) or "cpp" (libs/sim/src/own_rays3d.cpp, the same algorithm ray
    by ray, OpenMP over the fan; `cpp_support` says what it carries); `altimetry`: the sea surface's shape, a
    sim/bathymetry.py description of its depth (m, positive down; a crest is negative), world frame (Bellhop3D's 3-D
    altimetry file, user guide III.B); `surface_reflection`: {grazing_deg, magnitude, phase_deg} the surface's
    coefficient in place of -1 (Bellhop's top reflection file), exp(+i omega t), linear in the angle; `bottom_patches`:
    {x, y, index[len(x)][len(y)], bottoms: [half-space dicts]}: a bottom type per (x, y) node, world frame, the type of
    the nearest node (Bellhop3D's long `.bty`, guide III.D).

    Returns a dict: alpha, beta (rad), the crossings (`cross`: flat arrays, one entry per crossing: ray, ir, m, x, y,
    z, tau, t [k, 3], c, J, dxa, dxb, dpa, dpb [k, 3], ns, nb, nc, refl, last_kind, last_coef), c_source, the
    medium, the bed, the bottom table, `paths` (when asked), `seconds`."""
    t_start = time.perf_counter()
    interp_kind = str(getattr(env, "ssp_interpolation", "C"))
    if interp_kind not in profile_interpolations():
        raise OwnRays3DError(f"paths: own3d: ssp_interpolation {interp_kind!r} is not carried here (this module carries "
                             f"{profile_interpolations()}; S and P come with the 2-D tracer's `resample_profile`)")
    if str(env.surface).lower() != "vacuum":
        raise OwnRays3DError(f"paths: own3d: surface {env.surface!r}: only a pressure-release (vacuum) surface is carried")
    if getattr(env, "altimetry", None) is not None:
        raise OwnRays3DError("paths: own3d: the 2-D tier's altimetry (a range profile) is not taken; give `altimetry`, "
                             "a 3-D description of the surface")
    if getattr(env, "ssp_range", None) is not None:
        raise OwnRays3DError("paths: own3d: water that changes with range (ssp_range) is not carried; use ssp_gradient")
    from .bathymetry import make_bathymetry
    src = np.asarray(source, float)
    ranges = np.atleast_1d(np.asarray(ranges, float))
    bathy = make_bathymetry({"plane": {"depth": env.depth}}) if bathymetry is None else make_bathymetry(bathymetry)
    bed = Bed3D(bathy, src[:2])
    if r_box is None:
        r_box = 1.05 * float(ranges.max()) + 100.0
    z_min = 0.0
    if altimetry is not None:
        bed.top = Bed3D(make_bathymetry(altimetry), src[:2])
        g_ = np.linspace(-r_box, r_box, 241)
        z_min = float(min(0.0, np.min(bed.top.depth(g_[None, :], g_[:, None]))))
    if surface_reflection is not None:
        bed.top_fn = reflection_table(surface_reflection)
    if bottom_patches is not None:
        bed.patches = _patches(env, frequency, bottom_patches)
    if mode not in ("3d", "nx2d"):
        raise ValueError(f"own3d: mode {mode!r}: 3d or nx2d")
    if ssp_grid is not None:
        if tuple(ssp_gradient) != (0.0, 0.0):
            raise OwnRays3DError("own3d: give ssp_grid or ssp_gradient, not both")
        med = GridMedium3D(ssp_grid["x"], ssp_grid["y"], ssp_grid["z"], ssp_grid["c"], src[:2], bed.max_depth(r_box))
    else:
        z, c = resample(*env.profile(), interp_kind)
        med = Medium3D(z, c, bed.max_depth(r_box), ssp_gradient, origin=(-src[0], -src[1]), z_min=z_min)
    med.planar = mode == "nx2d"
    bottom_fn = bottom if bottom is not None else BottomTable(env, frequency)
    zs = float(src[2])
    if not (float(bed.surface_depth(np.zeros(1), np.zeros(1))[0]) < zs < float(bed.depth(np.zeros(1), np.zeros(1))[0])):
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
    h_max_ = float(step) if step else float(np.clip(r_box / 300.0, 1.0, 50.0))
    if engine == "cpp":
        why = cpp_support(bathy, bottom_fn, keep_paths, bed)
        if why:
            raise OwnRays3DError(f"own3d on the C++ engine: {why}; use engine='numpy'")
        from . import engine as _engine
        if not hasattr(_engine.core, "sim_own_rays3d_trace"):
            raise _engine.EngineUnavailable(f"own3d on the C++ engine needs sim_own_rays3d_trace, which the extension module "
                                            f"{_engine._module_file()} lacks (older than the sources): rebuild it")
        prm = {"h_max": h_max_, "h_bed": min(1.0, h_max_), "tol": float(tol), "min_coefficient": float(min_coefficient),
               "r_box": float(r_box), "tau_max": 3.0 * r_box / med.c_min, "max_bounces": int(max_bounces),
               "max_crossings": int(max_crossings)}
        c0 = float(med.c_at(0.0, 0.0, zs)[0])
        extras = {"top": None if bed.top is None else _bed_table(bed.top, bed.top.bed),
                  "top_table": None if bed.top_fn is None else {"g": bed.top_fn.g, "mag": bed.top_fn.mag, "phase": bed.top_fn.phase},
                  "patches": None}
        if bed.patches is not None:
            px, py, index, fns = bed.patches
            extras["patches"] = {"x": px, "y": py, "index": np.ascontiguousarray(index, dtype=np.int64),
                                 "mag": np.concatenate([fn.mag for fn in fns]), "phase": np.concatenate([fn.phase for fn in fns])}
        cross = _engine.call("sim_own_rays3d_trace", _medium_table(med), _bed_table(bed, bathy), bottom_fn.g, bottom_fn.mag,
                             bottom_fn.phase, alpha, beta, zs, ranges, prm, extras)
        return {"alpha": alpha, "beta": beta, "n_alpha": na, "n_beta": nbeta, "cross": dict(cross), "c_source": c0,
                "source": src, "ranges": ranges, "medium": med, "bed": bed, "bottom": bottom_fn, "paths": None,
                "seconds": time.perf_counter() - t_start, "n_rays": n, "frequency": float(frequency),
                "max_crossings": int(max_crossings), "mode": mode, "engine": "cpp"}
    j = med.cell(np.zeros(n), np.zeros(n), np.full(n, zs))
    c0 = med.eval(np.zeros(n), np.zeros(n), np.full(n, zs), j)[0]
    S = np.zeros((n, _NSTATE))
    S[:, 2] = zs
    ca, sa, cb, sb = np.cos(A), np.sin(A), np.cos(B), np.sin(B)
    S[:, 3], S[:, 4], S[:, 5] = ca * cb / c0, ca * sb / c0, sa / c0
    S[:, 10], S[:, 11], S[:, 12] = -sa * cb / c0, -sa * sb / c0, ca / c0
    S[:, 16], S[:, 17] = -ca * sb / c0, ca * cb / c0
    if med.planar:
        S[:, 19], S[:, 20] = -sb, cb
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
    tau_max = 3.0 * r_box / med.c_min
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
        gone |= (S[idx, _TAU] > tau_max) | (stuck[idx] > 50) | (S[idx, 2] < bed.surface_depth(S[idx, 0], S[idx, 1]) - 1.0)
        gone |= S[idx, 2] > bed.depth(S[idx, 0], S[idx, 1]) + 1.0
        alive[idx[gone]] = False
    cross = _concat(rec)
    return {"alpha": alpha, "beta": beta, "n_alpha": na, "n_beta": nbeta, "cross": cross, "c_source": float(c0[0]),
            "source": src, "ranges": ranges, "medium": med, "bed": bed, "bottom": bottom_fn, "paths": paths,
            "seconds": time.perf_counter() - t_start, "n_rays": n, "frequency": float(frequency), "max_crossings": int(max_crossings),
            "mode": mode}


def profile_interpolations() -> tuple:
    """The profile interpolations carried: C (c-linear) and N (n2-linear) here; S (cubic spline) and P (PCHIP) when
    sim/own_rays.py has `resample_profile` (the 2-D tracer's, sonar-pygu), whose definitions both tracers then share."""
    from . import own_rays
    return ("C", "N", "S", "P") if hasattr(own_rays, "resample_profile") else ("C", "N")


def resample(z, c, kind: str, step: float = 0.5):
    """The profile as fine c-linear layers (`step` m at most): 'C' as given; 'N' linear in 1 / c^2 between the knots
    (n2-linear, Jensen et al. ch. 3: via secondary; Bellhop's 'N' option, confirmed as an option in the BELLHOP manual);
    'S' and 'P' by sim/own_rays.py `resample_profile` when it exists (one definition for both tracers)."""
    z, c = np.asarray(z, float), np.asarray(c, float)
    if kind == "C":
        return z, c
    if kind in ("S", "P"):
        from .own_rays import resample_profile
        return resample_profile(z, c, kind)
    zs, cs = [z[0]], [c[0]]
    for k in range(len(z) - 1):
        n = max(1, int(np.ceil((z[k + 1] - z[k]) / step)))
        w = np.arange(1, n + 1) / n
        u2 = (1.0 - w) / c[k] ** 2 + w / c[k + 1] ** 2
        zs.extend(z[k] + w * (z[k + 1] - z[k]))
        cs.extend(1.0 / np.sqrt(u2))
    return np.array(zs), np.array(cs)


class ReflectionTable:
    """A boundary's plane-wave coefficient from (grazing deg, |R|, phase deg) rows, exp(+i omega t), |R| and phase
    linear in the angle and held beyond the ends (the form of Bellhop's top / bottom reflection-coefficient files, the
    BELLHOP manual's `.trc` / `.brc`: confirmed as options; the interpolation is ours)."""

    def __init__(self, grazing_deg, magnitude, phase_deg):
        g = np.radians(np.asarray(grazing_deg, float))
        if g.ndim != 1 or len(g) < 2 or np.any(np.diff(g) <= 0):
            raise ValueError("reflection table: increasing grazing angles (deg), at least two")
        self.g, self.mag, self.phase = g, np.asarray(magnitude, float), np.radians(np.asarray(phase_deg, float))
        if self.mag.shape != g.shape or self.phase.shape != g.shape:
            raise ValueError("reflection table: one magnitude and one phase per angle")

    def __call__(self, grazing):
        grazing = np.clip(grazing, 0.0, 0.5 * np.pi)
        return np.interp(grazing, self.g, self.mag) * np.exp(1j * np.interp(grazing, self.g, self.phase))


def reflection_table(spec) -> ReflectionTable:
    return spec if isinstance(spec, ReflectionTable) else ReflectionTable(spec["grazing_deg"], spec["magnitude"], spec["phase_deg"])


def _patches(env, frequency, spec):
    """(x, y, index, [BottomTable]) of a bottom type per (x, y) node (`bottom_patches`)."""
    import dataclasses
    x, y = np.asarray(spec["x"], float), np.asarray(spec["y"], float)
    index = np.asarray(spec["index"], int)
    if index.shape != (len(x), len(y)) or np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0):
        raise OwnRays3DError("bottom_patches: index must be [len(x)][len(y)] on increasing x and y")
    fns = []
    for b in spec["bottoms"]:
        kw = {"bottom_speed": float(b["speed"]), "bottom_density": float(b["density"]),
              "bottom_attenuation": float(b["attenuation"]),
              "bottom_shear_speed": float(b.get("shear_speed", 0.0) or 0.0),
              "bottom_shear_attenuation": float(b.get("shear_attenuation", 0.0) or 0.0)}
        fns.append(BottomTable(dataclasses.replace(env, **kw), frequency))
    if index.min() < 0 or index.max() >= len(fns):
        raise OwnRays3DError("bottom_patches: an index names no bottom")
    return x, y, index, fns


def cpp_support(bathymetry, bottom_fn, keep_paths=None, bed=None) -> str:
    """Why the C++ engine cannot run this trace ("" when it can): it evaluates the bed's and the surface's closed forms
    (plane, seamount, ridge, rectilinear grid), the bottom's table (BottomTable, per patch too) and the surface's
    reflection table, and keeps no polylines."""
    if bed is not None and bed.top is not None and bed.top.flat is None and getattr(bed.top.bed, "form", None) is None:
        return "this altimetry form (a function or a polar table) is evaluated by the NumPy engine only"
    if keep_paths is not None:
        return "ray polylines (keep_paths) are kept by the NumPy engine only"
    if not isinstance(bottom_fn, BottomTable):
        return "a bottom given as a function is evaluated by the NumPy engine only"
    if bathymetry.flat_depth is None and getattr(bathymetry, "form", None) is None:
        return "this bathymetry form (a function or a polar table) is evaluated by the NumPy engine only"
    return ""


def _medium_table(med) -> dict:
    if isinstance(med, GridMedium3D):
        return {"kind": 1, "xg": med.xg, "yg": med.yg, "zg": med.zg, "C": np.ascontiguousarray(med.C.ravel()),
                "planar": bool(med.planar), "c_min": float(med.c_min)}
    return {"kind": 0, "zg": med.zg, "cg": med.cg, "gz": med.gz, "gx": med.gx, "gy": med.gy, "ox": med.ox, "oy": med.oy,
            "homogeneous": bool(med.homogeneous), "planar": bool(med.planar), "c_min": float(med.c_min)}


def _bed_table(bed: "Bed3D", bathymetry) -> dict:
    base = {"sx": bed.sx, "sy": bed.sy, "h_hess": float(bed.h), "par": np.zeros(1)}
    if bed.flat is not None:
        return dict(base, kind=0, par=np.array([float(bed.flat)]))
    kind, par = bathymetry.form
    if kind == "plane":
        return dict(base, kind=1, par=np.array(par, float))
    if kind == "seamount":
        return dict(base, kind=2, par=np.array(par, float))
    if kind == "ridge":
        return dict(base, kind=3, par=np.array(par, float))
    if kind == "grid":
        x, y, table = par
        return dict(base, kind=4, gxs=np.asarray(x, float), gys=np.asarray(y, float),
                    table=np.ascontiguousarray(np.asarray(table, float).ravel()), step=float(bathymetry.step))
    raise OwnRays3DError(f"own3d C++ engine: bathymetry form {kind!r} not carried")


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
        c = med.eval(Sc[:, 0], Sc[:, 1], Sc[:, 2], ji[sel])[0]
        rr = np.hypot(Sc[:, 0], Sc[:, 1])
        rhat = Sc[:, 0:2] / np.maximum(rr, 1e-300)[:, None]
        tr = _dot(c[:, None] * Sc[:, 3:5], rhat)
        ds = np.where(np.abs(tr) > 1e-9, (R - rr) / np.where(np.abs(tr) > 1e-9, tr, 1.0), 0.0)
        Sc = Sc + ds[:, None] * _derivs(med, Sc, ji[sel])
        c, g, _ = med.eval(Sc[:, 0], Sc[:, 1], Sc[:, 2], ji[sel])
        g = _effective(med, Sc, g)
        Jc = jacobian(Sc, c)
        rec.append({"ray": rows, "ir": ir, "m": m, "x": Sc[:, 0], "y": Sc[:, 1], "z": Sc[:, 2], "tau": Sc[:, _TAU],
                    "t": c[:, None] * Sc[:, _P], "c": c, "J": Jc, "dxa": Sc[:, _DXA], "dxb": Sc[:, _DXB],
                    "dpa": Sc[:, _DPA], "dpb": Sc[:, _DPB], "gu": -g / (c * c)[:, None], "ns": ns[rows].copy(),
                    "nb": nb[rows].copy(), "nc": nc[rows] + (J0[sel] * Jc < 0.0), "refl": refl[rows].copy(),
                    "last_kind": last_kind[rows].copy(), "last_coef": last_coef[rows].copy()})


def _in_plane(med, s, n):
    """The boundary normal the ray reflects off: n, or in N x 2-D its part in the ray's plane (unit), and that part's
    length (1 in 3-D)."""
    if not med.planar:
        return n, np.ones(len(n))
    e = s[:, _E]
    v = n - e * _dot(e, n)[:, None]
    Lp = np.linalg.norm(v, axis=1)
    return v / Lp[:, None], Lp


def _normal_change(med, s, n, L, nu, Lp, hxx, hxy, hyy):
    """dn_of for a boundary with unit normal n = m / L, dm = (hxx dx + hxy dy, hxy dx + hyy dy, 0) (the bed: +D's
    Hessian; the surface: -A's), projected for N x 2-D (section 2.7)."""
    eh = s[:, _E] if med.planar else None

    def dn_of(dxh, isb):
        dm = np.stack([hxx * dxh[:, 0] + hxy * dxh[:, 1], hxy * dxh[:, 0] + hyy * dxh[:, 1], np.zeros(len(dxh))], axis=1)
        dn = (dm - n * _dot(n, dm)[:, None]) / L[:, None]
        if eh is None:
            return dn
        dv = dn - eh * _dot(eh, dn)[:, None]
        if isb:
            de = np.stack([-eh[:, 1], eh[:, 0], np.zeros(len(eh))], axis=1)
            dv = dv - de * _dot(eh, n)[:, None] - eh * _dot(de, n)[:, None]
        return (dv - nu * _dot(nu, dv)[:, None]) / Lp[:, None]
    return dn_of


def _events(med, bed, S, idx, j, ns, nb, refl, last_kind, last_coef, bottom_fn, tol):
    """At the end of a step: the surface or the bed reflects a ray that stands on it moving into it (direction
    mirrored, paraxial rays carried, coefficient and count); a cell face moves the ray into the next cell and kicks
    its paraxial rays. In N x 2-D the bed's normal is its part in the ray's vertical plane (the bed of that bearing's
    profile), and the azimuthal paraxial ray sees its own plane's turn (section 2.7)."""
    s = S[idx]
    jj = j[idx].copy()
    d = _clearance(med, bed, s, jj)
    nf = d.shape[0] - 2
    edge = d <= 10.0 * tol
    c, g, _ = med.eval(s[:, 0], s[:, 1], s[:, 2], jj)
    g = _effective(med, s, g)
    t = c[:, None] * s[:, _P]
    # the surface (flat and pressure release by default; a shape and a coefficient table opt-in)
    if bed.top is None:
        nt = np.tile([0.0, 0.0, 1.0], (len(s), 1))
        hit = np.flatnonzero(edge[nf] & (t[:, 2] < 0.0))
    else:
        nt, Lt = bed.surface_normal(s[:, 0], s[:, 1])
        ntu, Ltp = _in_plane(med, s, nt)
        hit = np.flatnonzero(edge[nf] & (_dot(t, ntu) < 0.0))
    if len(hit):
        if bed.top is None:
            nu = nt[hit]
            dn_of = lambda dxh, isb: np.zeros_like(dxh)        # noqa: E731
        else:
            nu = ntu[hit]
            axx, axy, ayy = bed.top.hessian(s[hit, 0], s[hit, 1])
            dn_of = _normal_change(med, s[hit], nt[hit], Lt[hit], nu, Ltp[hit], -axx, -axy, -ayy)
        sin_g = np.clip(-_dot(t[hit], nu), 0.0, 1.0)
        _transform(s, hit, nu, dn_of, -g[hit] / (c[hit] ** 2)[:, None], True)
        rs = bed.surface_coefficient(np.arcsin(sin_g))
        rows = idx[hit]
        ns[rows] += 1
        refl[rows] *= rs
        last_kind[rows] = 1
        last_coef[rows] = rs
        t[hit] = c[hit, None] * s[hit, 3:6]
    # the bed
    nw, L = bed.normal(s[:, 0], s[:, 1])
    if med.planar:
        e = s[:, _E]
        v = nw - e * _dot(e, nw)[:, None]
        Lp = np.linalg.norm(v, axis=1)
        nuse = v / Lp[:, None]
    else:
        nuse = nw
    hit = np.flatnonzero(edge[nf + 1] & (_dot(t, nuse) < 0.0))
    if len(hit):
        sin_g = np.clip(-_dot(t[hit], nuse[hit]), 0.0, 1.0)
        nh, Lh, nu = nw[hit], L[hit], nuse[hit]
        dxx, dxy, dyy = bed.hessian(s[hit, 0], s[hit, 1])
        eh = s[hit, _E] if med.planar else None
        Lph = Lp[hit] if med.planar else None

        def dn_of(dxh, isb, nh=nh, Lh=Lh, nu=nu, eh=eh, Lph=Lph, dxx=dxx, dxy=dxy, dyy=dyy):
            dm = np.stack([dxx * dxh[:, 0] + dxy * dxh[:, 1], dxy * dxh[:, 0] + dyy * dxh[:, 1], np.zeros(len(dxh))], axis=1)
            dn = (dm - nh * _dot(nh, dm)[:, None]) / Lh[:, None]
            if eh is None:
                return dn
            dv = dn - eh * _dot(eh, dn)[:, None]
            if isb:
                de = np.stack([-eh[:, 1], eh[:, 0], np.zeros(len(eh))], axis=1)
                dv = dv - de * _dot(eh, nh)[:, None] - eh * _dot(de, nh)[:, None]
            return (dv - nu * _dot(nu, dv)[:, None]) / Lph[:, None]
        _transform(s, hit, nu, dn_of, -g[hit] / (c[hit] ** 2)[:, None], True)
        rb = bed.bottom_coefficient(bottom_fn, np.arcsin(sin_g), s[hit, 0], s[hit, 1])
        rows = idx[hit]
        nb[rows] += 1
        refl[rows] *= rb
        last_kind[rows] = 2
        last_coef[rows] = rb
        t[hit] = c[hit, None] * s[hit, 3:6]
    # cell faces (not where the face is the surface), one a step
    done = edge[nf].copy()
    for row, (ax, sd) in enumerate(zip(med.face_axes, med.face_sides)):
        moving = (sd * t[:, ax]) > 0.0
        new_all, ok = med.neighbour(jj, row)
        cross = np.flatnonzero(edge[row] & moving & ok & ~done)
        if len(cross):
            new_j = new_all[cross]
            cn, gn, _ = med.eval(s[cross, 0], s[cross, 1], s[cross, 2], new_j)
            gn = _effective(med, s[cross], gn)
            co = c[cross]
            nrm = np.zeros((len(cross), 3))
            nrm[:, ax] = 1.0
            _transform(s, cross, nrm, None, (-g[cross] / (co ** 2)[:, None], -gn / (co ** 2)[:, None]), False)
            jj[cross] = new_j
            done[cross] = True
    S[idx] = s
    j[idx] = jj


# --- arrivals on the screen ------------------------------------------------------------------------------------------

def _images(cr, tr, scale: float = 1.0):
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
    reach = reach * scale
    zb = bed.depth(cr["x"], cr["y"])
    extra = []
    zt = bed.surface_depth(cr["x"], cr["y"])
    for zbound, kind, toward in ((zt, 1, cr["t"][:, 2] < 0.0), (zb, 2, cr["t"][:, 2] > 0.0)):
        near = np.abs(cr["z"] - zbound) < reach
        for sel, sign in ((near & toward, +1), (near & ~toward & (cr["last_kind"] == kind), -1)):
            if not sel.any():
                continue
            e = {k: v[sel].copy() for k, v in cr.items()}
            if True:
                # the boundary's tangent plane over / under the corner
                nrm = bed.surface_normal(e["x"], e["y"])[0] if kind == 1 else bed.normal(e["x"], e["y"])[0]
                if tr.get("mode") == "nx2d":                # N x 2-D: the boundary of the ray's own plane
                    bb = tr["beta"][e["ray"] % tr["n_beta"]]
                    ev = np.stack([-np.sin(bb), np.cos(bb), np.zeros(len(bb))], axis=1)
                    nrm = nrm - ev * _dot(ev, nrm)[:, None]
                    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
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
                sin_g = np.clip(np.abs(_dot(cr["t"][sel], nrm)), 0.0, 1.0)
                if kind == 1:
                    coef = bed.surface_coefficient(np.arcsin(sin_g))
                else:
                    coef = bed.bottom_coefficient(tr["bottom"], np.arcsin(sin_g), cr["x"][sel], cr["y"][sel])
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
               reflection_phase: str = "exp_plus_iwt", images: bool = True, centre_deg: float | None = None,
               construction: str = "triangle", beam_reach: float = 4.0) -> Arrivals3D:
    """Arrivals at every receiver (bearing, depth, range) of the traced ranges, as Arrivals3D (sim/bellhop3d.py)
    keyed by (i_bearing, i_depth, i_range): complex amplitude (pressure re 1 m, exp(+i omega t), boundary and caustic
    phases folded in), delay, launch declination and azimuth, arrival declination and azimuth (rad; declination + down,
    azimuth from north towards east), bounce counts. Module docstring for the construction; `tube` "fd" (default:
    the triangle's own area on the screen) or "drt" (|J| of the paraxial rays, interpolated). `construction`:
    "triangle" (default), "hat" (geometric hat beams with a pyramidal shape over the fan's quads, Porter (2019) eqs.
    (56)-(58)) or "gaussian" (geometric Gaussian beams, eqs. (61)-(62)); for the beams `tube` does not apply
    (`_assemble_gaussian`)."""
    if construction not in ("triangle", "gaussian", "hat"):
        raise ValueError(f"own3d: construction {construction!r}: triangle, hat or gaussian")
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
        ex = _images(cr, tr, beam_reach if construction == "gaussian" else 1.0)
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
    ctx = dict(cr=cr, out=out, src=src, ranges=ranges, depths=depths, bearings=bearings, alpha=alpha, beta=beta,
               nbeta=nbeta, c_s=c_s, tube=tube, caustic_clip=caustic_clip, reflection_phase=reflection_phase)
    if construction in ("gaussian", "hat"):
        return _assemble_gaussian(ctx, tr, hist, ia, ib, centre, beam_reach if construction == "gaussian" else 1.0,
                                  kernel=construction)
    if tr.get("mode") == "nx2d":
        return _assemble_pairs_nx2d(ctx, tr, hist, Ks, order, nl, ia, ib)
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
    return _assemble(ctx, V, W, Rt[rep], bi, zi, 0.5 * np.abs(det[rep]))


def _assemble_pairs_nx2d(ctx, tr, hist, Ks, order, nl, ia, ib):
    """N x 2-D: each receiver bearing is one ray plane of the fan (the provider traces the fan on the bearings);
    neighbouring declinations of one bounce history that bracket a receiver depth give one arrival, interpolated
    linearly (the 2-D tracer's "pair" construction, own_rays.py, in its plane; the azimuthal tube is R dbeta)."""
    cr, beta, nbeta = ctx["cr"], ctx["beta"], ctx["nbeta"]
    bearings, depths, ranges, out = ctx["bearings"], ctx["depths"], ctx["ranges"], ctx["out"]
    brad = np.radians(bearings)
    jb = np.array([int(np.argmin(np.abs(np.angle(np.exp(1j * (beta - b)))))) for b in brad])
    if np.any(np.abs(np.angle(np.exp(1j * (beta[jb] - brad)))) > 1e-9):
        raise OwnRays3DError("own3d nx2d: the fan's azimuths must include every receiver bearing (trace on the bearings)")
    v0 = np.flatnonzero(ia + 1 < tr["n_alpha"])
    k = hist[v0] * nl + (ia[v0] + 1) * nbeta + ib[v0]
    pos = np.clip(np.searchsorted(Ks, k), 0, len(Ks) - 1)
    ok = Ks[pos] == k
    seg = np.stack([v0[ok], order[pos[ok]]], axis=1)
    od = np.argsort(depths)
    ds_ = depths[od]
    Vs, Ws, Rs, Bs, Zs, Dz = [], [], [], [], [], []
    for b_i, j in enumerate(jb):
        sg = seg[ib[seg[:, 0]] == j]
        if len(sg) == 0:
            continue
        z0, z1 = cr["z"][sg[:, 0]], cr["z"][sg[:, 1]]
        lo = np.searchsorted(ds_, np.minimum(z0, z1), side="left")
        hi = np.searchsorted(ds_, np.maximum(z0, z1), side="left")          # receivers in [lo, hi)
        cnt = np.maximum(hi - lo, 0)
        rep_ = np.repeat(np.arange(len(sg)), cnt)
        kz = lo[rep_] + np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        dz = z1[rep_] - z0[rep_]
        w = np.where(dz != 0.0, (ds_[kz] - z0[rep_]) / np.where(dz != 0.0, dz, 1.0), 0.5)
        Rk = ranges[cr["ir"][sg[rep_, 0]]]
        wet = ds_[kz] < tr["bed"].depth(Rk * np.cos(brad[b_i]) + 0.0 * Rk, Rk * np.sin(brad[b_i]))
        Vs.append(sg[rep_][wet]); Ws.append(np.stack([1.0 - w, w], axis=1)[wet]); Rs.append(Rk[wet])
        Bs.append(np.full(int(wet.sum()), b_i)); Zs.append(od[kz][wet]); Dz.append(np.abs(dz)[wet])
    if not Vs or sum(len(v) for v in Vs) == 0:
        return out
    return _assemble(ctx, np.concatenate(Vs), np.concatenate(Ws), np.concatenate(Rs), np.concatenate(Bs),
                     np.concatenate(Zs), np.concatenate(Dz))


def _spacing(v):
    """Each fan angle's spacing: half the distance between its neighbours (one-sided at the ends)."""
    v = np.asarray(v, float)
    if len(v) < 2:
        return np.ones(len(v))
    d = np.diff(v)
    return 0.5 * (np.r_[d[:1], d] + np.r_[d, d[-1:]])


def _assemble_gaussian(ctx, tr, hist, ia, ib, centre, reach, kernel: str = "gaussian"):
    """Geometric Gaussian beams (Bellhop3D's user guide, section II.C, "confirmed" as a beam type there: a beam about
    each ray whose width follows the ray tube, weight exp(-((n / L1)^2 + (m / L2)^2) / 2), its minimum width held at
    one wavelength; the construction below is ours, no source read). Every ray crossing (with its images) is a beam:
    a receiver offset d on the screen maps to launch-angle offsets (da, db) through the paraxial rays projected along
    the ray onto the screen; the beam's weight there is exp(-((da / sa)^2 + (db / sb)^2) / 2) / (2 pi ka kb), sa, sb the
    fan's local spacings widened by ka, kb >= 1 so that the beam is at least a wavelength wide (so the weights of one
    family sum to one over the fan: Poisson summation, ours); its amplitude the paraxial tube's (c_r / c_s) cos(a_s) /
    max(|J|, lambda^2 / (sa sb)) (the tube's cross-section held at a wavelength squared: finite at a caustic), its delay the corner's second-order delay, its phase the caustic count and boundary coefficients.
    The beams of one bounce history at a receiver whose delays lie within a tenth of a period of the next are joined
    into one arrival (their coherent sum about the |a|-weighted mean delay), as the 2-D tracer joins its hat beams.

    `kernel="hat"`: geometric hat beams in 3-D, the pyramid (1 - |a|)(1 - |b|) for |a|, |b| < 1 over the launch-angle
    offsets a, b in units of the spacing to the neighbouring ray on that side (Porter (2019), J. Acoust. Soc. Am. 146,
    eqs. (56)-(58), "confirmed"; the side-dependent spacing is ours, so that the weights sum to one on a refined fan),
    no widening: ray theory interpolated bilinearly over the fan's quads."""
    cr, out, src, ranges, depths, bearings = ctx["cr"], ctx["out"], ctx["src"], ctx["ranges"], ctx["depths"], ctx["bearings"]
    alpha, beta, nbeta, c_s = ctx["alpha"], ctx["beta"], ctx["nbeta"], ctx["c_s"]
    f = float(tr["frequency"])
    sa, sb = _spacing(alpha)[ia], _spacing(beta)[ib]
    hat = kernel == "hat"
    if hat:
        dA = np.diff(alpha) if len(alpha) > 1 else np.ones(1)
        dB = np.diff(beta) if len(beta) > 1 else np.ones(1)
        a_lo, a_hi = np.r_[dA[:1], dA][ia], np.r_[dA, dA[-1:]][ia]
        hb_lo, hb_hi = np.r_[dB[:1], dB][ib], np.r_[dB, dB[-1:]][ib]
        sa, sb = np.maximum(a_lo, a_hi), np.maximum(hb_lo, hb_hi)
    R = ranges[cr["ir"]]
    th = np.arctan2(cr["y"], cr["x"])
    e_th = np.stack([-np.sin(th), np.cos(th), np.zeros(len(th))], axis=1)
    rhat = np.stack([np.cos(th), np.sin(th), np.zeros(len(th))], axis=1)
    t = cr["t"]
    tr_ = _dot(t, rhat)
    tr_ = np.where(np.abs(tr_) > 1e-9, tr_, 1e-9)

    def proj(v):                                     # along the ray onto the screen's tangent plane: (u, z)
        w = v - t * (_dot(v, rhat) / tr_)[:, None]
        return np.stack([_dot(w, e_th), w[:, 2]], axis=1)
    A = np.stack([proj(cr["dxa"]), proj(cr["dxb"])], axis=2)              # [n, 2 (u, z), 2 (a, b)]
    lam = cr["c"] / f
    Wa = np.linalg.norm(A[:, :, 0], axis=1) * sa
    Wb = np.linalg.norm(A[:, :, 1], axis=1) * sb
    ka = np.ones(len(Wa)) if hat else np.maximum(1.0, lam / np.maximum(Wa, 1e-300))
    kb = np.ones(len(Wb)) if hat else np.maximum(1.0, lam / np.maximum(Wb, 1e-300))
    ea, eb = reach * sa * ka, reach * sb * kb
    half_u = np.abs(A[:, 0, 0]) * ea + np.abs(A[:, 0, 1]) * eb
    half_z = np.abs(A[:, 1, 0]) * ea + np.abs(A[:, 1, 1]) * eb
    u0 = R * np.angle(np.exp(1j * (th - centre)))
    rb = np.angle(np.exp(1j * (np.radians(bearings) - centre)))
    ob = np.argsort(rb)
    rbs = rb[ob]
    od = np.argsort(depths)
    ds_ = depths[od]
    b_lo = np.searchsorted(rbs, (u0 - half_u) / R, side="left")
    b_hi = np.searchsorted(rbs, (u0 + half_u) / R, side="right")
    z_lo = np.searchsorted(ds_, cr["z"] - half_z, side="left")
    z_hi = np.searchsorted(ds_, cr["z"] + half_z, side="right")
    nbx, nzx = np.maximum(b_hi - b_lo, 0), np.maximum(z_hi - z_lo, 0)
    cnt = nbx * nzx
    if cnt.sum() == 0:
        return out
    v = np.repeat(np.arange(len(cnt)), cnt)
    off = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    kbi = b_lo[v] + off // np.maximum(nzx[v], 1)
    kzi = z_lo[v] + off % np.maximum(nzx[v], 1)
    bi, zi = ob[kbi], od[kzi]
    brg = np.radians(bearings[bi])
    Rv = R[v]
    xr = np.stack([src[0] + Rv * np.cos(brg), src[1] + Rv * np.sin(brg), depths[zi]], axis=1)
    wet = depths[zi] < tr["bed"].depth(xr[:, 0] - src[0], xr[:, 1] - src[1])
    xv = np.stack([cr["x"][v] + src[0], cr["y"][v] + src[1], cr["z"][v]], axis=1)
    d = xr - xv
    proj_v = d - t[v] * (_dot(d, rhat[v]) / tr_[v])[:, None]
    dsc = np.stack([_dot(proj_v, e_th[v]), proj_v[:, 2]], axis=1)
    det = A[v, 0, 0] * A[v, 1, 1] - A[v, 0, 1] * A[v, 1, 0]
    okd = np.abs(det) > 1e-12
    det = np.where(okd, det, 1.0)
    da = (A[v, 1, 1] * dsc[:, 0] - A[v, 0, 1] * dsc[:, 1]) / det
    db = (-A[v, 1, 0] * dsc[:, 0] + A[v, 0, 0] * dsc[:, 1]) / det
    if hat:
        ua = np.abs(da) / np.where(da >= 0.0, a_hi[v], a_lo[v])
        ub = np.abs(db) / np.where(db >= 0.0, hb_hi[v], hb_lo[v])
        keep = wet & okd & (ua < 1.0) & (ub < 1.0)
        g = (1.0 - ua) * (1.0 - ub)
    else:
        g = (da / (sa[v] * ka[v])) ** 2 + (db / (sb[v] * kb[v])) ** 2
        keep = wet & okd & (g <= reach * reach)
    v, bi, zi, xr, d, g = v[keep], bi[keep], zi[keep], xr[keep], d[keep], g[keep]
    if len(v) == 0:
        return out
    if hat:
        w = g
    else:
        w = np.exp(-0.5 * g) / (2.0 * np.pi * ka[v] * kb[v] * (1.0 - np.exp(-0.5 * reach * reach)))   # the cut-off tail
    p = t[v] / cr["c"][v][:, None]
    X = np.stack([cr["dxa"][v], cr["dxb"][v], t[v]], axis=2)
    okJ = np.abs(cr["J"][v]) > 1e-3
    coef = np.zeros((len(v), 3))
    if okJ.any():
        coef[okJ] = np.linalg.solve(X[okJ], d[okJ][..., None])[..., 0]
    dp = coef[:, 0:1] * cr["dpa"][v] + coef[:, 1:2] * cr["dpb"][v] + coef[:, 2:3] * cr["gu"][v]
    tau = cr["tau"][v] + _dot(p, d) + 0.5 * _dot(d, dp)
    a_l = alpha[cr["ray"][v] // nbeta]
    j_min = 0.0 if hat else lam[v] ** 2 / (sa[v] * sb[v])   # a Gaussian beam's cross-section held at a wavelength squared
    amp2 = cr["c"][v] * np.cos(a_l) / (c_s * np.maximum(np.maximum(np.abs(cr["J"][v]), j_min), 1e-300))
    slant = np.linalg.norm(xr - src, axis=1)
    amp = np.sqrt(np.minimum(amp2, (ctx["caustic_clip"] / slant) ** 2))
    a = w * amp * cr["refl"][v] * (1j) ** (cr["nc"][v] % 4)
    if ctx["reflection_phase"] == "legacy_d36":
        a = np.conj(a)
    # join: per receiver and bounce history, delays sorted, a new arrival where the gap exceeds a tenth of a period
    node = (bi * len(depths) + zi) * len(ranges) + cr["ir"][v]
    order = np.lexsort((tau, hist[v], node))
    node, hv, tau, a, v = node[order], hist[v][order], tau[order], a[order], v[order]
    new = np.ones(len(node), dtype=bool)
    new[1:] = (node[1:] != node[:-1]) | (hv[1:] != hv[:-1]) | (np.diff(tau) > 0.1 / f)
    starts = np.flatnonzero(new)
    grp = np.cumsum(new) - 1
    mag = np.abs(a)
    wsum = np.add.reduceat(mag, starts)
    wdiv = np.where(wsum > 0, wsum, 1.0)
    tm = np.where(wsum > 0, np.add.reduceat(mag * tau, starts) / wdiv, tau[starts])
    a_g = np.add.reduceat(a * np.exp(-2j * np.pi * f * (tau - tm[grp])), starts)
    al = np.add.reduceat(mag * alpha[cr["ray"][v] // nbeta], starts) / wdiv
    be = np.add.reduceat(mag * beta[cr["ray"][v] % nbeta], starts) / wdiv
    tv = np.stack([np.add.reduceat(mag * t[v][:, k], starts) for k in range(3)], axis=1)
    tv /= np.maximum(np.linalg.norm(tv, axis=1), 1e-300)[:, None]
    ns_, nb_ = cr["ns"][v[starts]], cr["nb"][v[starts]]
    gnode = node[starts]
    cuts = np.flatnonzero(np.r_[True, gnode[1:] != gnode[:-1]])
    for c0, c1 in zip(cuts, np.r_[cuts[1:], len(gnode)]):
        sl = np.arange(c0, c1)
        nd = gnode[c0]
        key = (int(nd) // (len(depths) * len(ranges)), (int(nd) // len(ranges)) % len(depths), int(nd) % len(ranges))
        out.amplitude[key] = a_g[sl]
        out.delay[key] = tm[sl]
        out.source_decl[key] = al[sl]
        out.source_azim[key] = be[sl]
        out.receiver_decl[key] = np.arcsin(np.clip(tv[sl, 2], -1.0, 1.0))
        out.receiver_azim[key] = np.arctan2(tv[sl, 1], tv[sl, 0])
        out.n_surface[key] = ns_[sl].astype(int)
        out.n_bottom[key] = nb_[sl].astype(int)
    return out


def _assemble(ctx, V, W, Rk, bi, zi, size):
    """Arrivals from the simplices (triangles [k, 3] or N x 2-D pairs [k, 2]) that hold a receiver, with their
    weights: second-order delays, the tube (`size`: the triangle's screen area, or the pair's depth span), the
    caustic phase, the angles; written into ctx["out"] per receiver."""
    cr, out, src, ranges, depths, bearings = ctx["cr"], ctx["out"], ctx["src"], ctx["ranges"], ctx["depths"], ctx["bearings"]
    alpha, beta, nbeta, c_s, tube = ctx["alpha"], ctx["beta"], ctx["nbeta"], ctx["c_s"], ctx["tube"]
    caustic_clip, reflection_phase = ctx["caustic_clip"], ctx["reflection_phase"]
    brg = np.radians(bearings[bi])
    xr = np.stack([src[0] + Rk * np.cos(brg), src[1] + Rk * np.sin(brg), depths[zi]], axis=1)
    # delays: each corner's, carried to the receiver to second order, then weighted
    tau = np.zeros(len(V))
    for col in range(V.shape[1]):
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
        rhat = np.stack([np.cos(brg), np.sin(brg)], axis=1)
        tn = np.abs(_dot(tvec[:, 0:2], rhat))
        if V.shape[1] == 3:
            omega = 0.5 * np.abs((aa[:, 1] - aa[:, 0]) * (bb[:, 2] - bb[:, 0]) - (aa[:, 2] - aa[:, 0]) * (bb[:, 1] - bb[:, 0]))
            amp2 = c_r * np.cos(a_launch) * omega / (c_s * np.maximum(size * tn, 1e-300))
        else:                                            # a plane of the N x 2-D fan: per radian of azimuth, R
            amp2 = c_r * np.cos(a_launch) * np.abs(aa[:, 1] - aa[:, 0]) / (c_s * np.maximum(Rk * size * tn, 1e-300))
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


def apply_source_pattern(arr: Arrivals3D, angles_deg, levels_db) -> Arrivals3D:
    """A source beam pattern in launch declination: each arrival's amplitude times 10^(L(alpha_s) / 20), L linear in
    the angle between the given (angle deg, level dB) pairs and held beyond them (Bellhop's `.sbp` file of angle-level
    pairs, The BELLHOP Manual (Porter, 2011), section 4.2, "confirmed" as an option there; the interpolation is
    ours). In place; returns `arr`."""
    a = np.asarray(angles_deg, float)
    lv = np.asarray(levels_db, float)
    if a.ndim != 1 or a.shape != lv.shape or len(a) < 2 or np.any(np.diff(a) <= 0):
        raise ValueError("own3d source pattern: increasing angles (deg) and one level (dB) each, at least two")
    for key in arr.keys():
        if len(arr.amplitude[key]):
            arr.amplitude[key] = arr.amplitude[key] * 10.0 ** (np.interp(np.degrees(arr.source_decl[key]), a, lv) / 20.0)
    return arr


# --- transmission loss on a bearing x depth x range grid -----------------------------------------------------------

TL_KINDS = ("C", "I", "S")


def field(arr: Arrivals3D, kind: str = "C", source_depth: float | None = None, c_source: float | None = None) -> np.ndarray:
    """The pressure magnitude (re 1 m) at every receiver of `arr` [n_bearing, n_depth, n_range] from its arrivals:
    "C" coherent, |sum a exp(-j omega tau)|; "I" incoherent, sqrt(sum |a|^2); "S" semi-coherent, the incoherent sum
    with each arrival's intensity weighted by the source's Lloyd-mirror pattern 2 sin^2(k z_s sin alpha_s) (k at the
    source; its mean over the pattern is 1, so it adds the surface image's interference to the incoherent field: the
    semi-coherent option of Jensen et al., ch. 3, and of Bellhop3D's user guide, section IV.H, "confirmed" as an
    option there; the weight is ours, compared with Bellhop3D's 'S' run as a black box)."""
    if kind not in TL_KINDS:
        raise ValueError(f"own3d: TL kind {kind!r}: one of {TL_KINDS}")
    out = np.zeros((len(arr.bearings), len(arr.depths), len(arr.ranges)))
    w = 2.0 * np.pi * arr.frequency
    for key in arr.keys():
        a, t = arr.amplitude[key], arr.delay[key]
        if len(a) == 0:
            continue
        if kind == "C":
            out[key] = abs(complex(np.sum(a * np.exp(-1j * w * t))))
        elif kind == "I":
            out[key] = math.sqrt(float(np.sum(np.abs(a) ** 2)))
        else:
            if source_depth is None or c_source is None:
                raise ValueError("own3d: the semi-coherent field needs source_depth and c_source")
            k = w / c_source
            lloyd = 2.0 * np.sin(k * source_depth * np.sin(arr.source_decl[key])) ** 2
            out[key] = math.sqrt(float(np.sum(lloyd * np.abs(a) ** 2)))
    return out


def transmission_loss(tr, bearings_deg, depths, kind: str = "C", **arrivals_kw) -> np.ndarray:
    """TL (dB re 1 m) on the traced ranges x `depths` x `bearings_deg` (Bellhop3D's 'C', 'I', 'S' run types on a
    range-depth-bearing grid), [n_bearing, n_depth, n_range]; a receiver no arrival reaches gets +inf."""
    arr = arrivals3d(tr, bearings_deg, depths, **arrivals_kw)
    p = field(arr, kind, float(tr["source"][2]), tr["c_source"])
    with np.errstate(divide="ignore"):
        return -20.0 * np.log10(p)


# --- the provider ----------------------------------------------------------------------------------------------------

PATHS3D = ("bellhop3d", "own3d")
# keys of Bellhop3D's run that `own3d` does not take (refused, so nobody thinks they act)
BELLHOP3D_ONLY_KEYS = ("n_alpha", "n_beta", "grid_step", "max_file_mb", "timeout", "tl_run_type")
OWN3D_KEYS = ("own3d_alpha", "own3d_beta", "own3d_step", "own3d_tube", "own3d_caustic_clip", "own3d_crossings",
              "own3d_ssp_gradient", "own3d_ssp_grid", "own3d_mode", "own3d_construction", "own3d_source_pattern",
              "own3d_altimetry", "own3d_surface_reflection", "own3d_bottom_patches")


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
    across the bearing; default none), `own3d_ssp_grid` ({x, y, z, c}: a 3-D sound-speed field, trilinear, in place of
    the profile; Bellhop3D's 'H' option), `own3d_mode` ("3d", default, or "nx2d": every ray kept in the vertical plane
    of its bearing, N x 2-D through the same machinery; `transmission_loss(..., mode=...)` gives either from one
    provider, and so their difference), `own3d_construction` ("triangle", default; "hat" or "gaussian": geometric
    beams), `own3d_source_pattern` ({angles_deg, levels_db}: a beam pattern in launch declination, Bellhop's `.sbp`),
    `own3d_altimetry` (the sea surface's shape: a sim/bathymetry.py description of its depth, positive down),
    `own3d_surface_reflection` ({grazing_deg, magnitude, phase_deg}: the surface's coefficient, Bellhop's top
    reflection file), `own3d_bottom_patches` ({x, y, index, bottoms}: a bottom type per (x, y) node, the nearest
    node's)."""

    def __init__(self, env, frequency: float, max_range: float, *, own3d_alpha: int = 241, own3d_beta: int = 241,
                 own3d_step: float | None = None, own3d_tube: str = "fd", own3d_caustic_clip: float = 10.0,
                 own3d_crossings: int = 2, own3d_ssp_gradient=None, own3d_ssp_grid=None, own3d_mode: str = "3d",
                 own3d_construction: str = "triangle", own3d_source_pattern=None, own3d_altimetry=None,
                 own3d_surface_reflection=None, own3d_bottom_patches=None, engine: str | None = None, **kw):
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
        if own3d_ssp_grid is not None:
            g = own3d_ssp_grid
            missing = [k for k in ("x", "y", "z", "c") if k not in g]
            if missing:
                raise ValueError(f"propagation.own3d_ssp_grid: needs x, y, z and c (missing {missing})")
            if own3d_ssp_gradient is not None:
                raise ValueError("propagation.own3d_ssp_grid and own3d_ssp_gradient: give one")
            GridMedium3D(g["x"], g["y"], g["z"], g["c"])               # refuse a bad grid now
        self.own3d_ssp_grid = own3d_ssp_grid
        if own3d_mode not in ("3d", "nx2d"):
            raise ValueError(f"propagation.own3d_mode {own3d_mode!r}: 3d or nx2d")
        self.own3d_mode = own3d_mode
        if own3d_construction not in ("triangle", "hat", "gaussian"):
            raise ValueError(f"propagation.own3d_construction {own3d_construction!r}: triangle, hat or gaussian")
        if own3d_mode == "nx2d" and own3d_construction != "triangle":
            raise ValueError("propagation.own3d_construction: N x 2-D (own3d_mode nx2d) takes the triangle (pair) construction")
        self.own3d_construction = own3d_construction
        if own3d_source_pattern is not None:
            sp = own3d_source_pattern
            if not isinstance(sp, dict) or "angles_deg" not in sp or "levels_db" not in sp:
                raise ValueError("propagation.own3d_source_pattern: {angles_deg: [...], levels_db: [...]}")
            apply_source_pattern(Arrivals3D(0.0, np.zeros(3), np.zeros(0), np.zeros(0), np.zeros(0)), sp["angles_deg"], sp["levels_db"])
        self.own3d_source_pattern = own3d_source_pattern
        self.engine = engine
        self._engine_used = None
        self.program = PROGRAM
        self.program_args = []
        self.bottom_table = BottomTable(env, frequency)
        # refuse now what the tracer does not carry
        if getattr(env, "ssp_interpolation", "C") not in profile_interpolations() or str(env.surface).lower() != "vacuum":
            raise OwnRays3DError(f"paths: own3d: profile interpolations {profile_interpolations()} and a pressure-release "
                                 "surface (or own3d_surface_reflection) are carried")
        from .bathymetry import make_bathymetry
        self.own3d_altimetry = None if own3d_altimetry is None else make_bathymetry(own3d_altimetry)
        self.own3d_surface_reflection = None if own3d_surface_reflection is None else reflection_table(own3d_surface_reflection)
        if own3d_bottom_patches is not None:
            _patches(env, frequency, own3d_bottom_patches)                       # refuse a bad table now
        self.own3d_bottom_patches = own3d_bottom_patches

    def _engine_name(self) -> str:
        """'cpp' or 'numpy' (sim/engine.py `resolve`). The C++ engine carries the closed-form beds (plane, seamount,
        ridge, rectilinear grid) and the environment's bottom; a bed it does not carry runs on NumPy, said once."""
        from . import engine as _engine
        name = _engine.resolve(self.engine)
        if name == "cpp":
            if not hasattr(_engine.core, "sim_own_rays3d_trace"):
                if self.engine:
                    raise _engine.EngineUnavailable(
                        f"own3d on the C++ engine needs sim_own_rays3d_trace, which the extension module "
                        f"{_engine._module_file()} lacks (older than the sources): rebuild it, or select engine='numpy'")
                name = "numpy"
            else:
                why = cpp_support(self.bed, self.bottom_table)
                if not why and self.own3d_altimetry is not None and self.own3d_altimetry.flat_depth is None \
                        and getattr(self.own3d_altimetry, "form", None) is None:
                    why = "this altimetry form (a function or a polar table) is evaluated by the NumPy engine only"
                if why:
                    if self.engine == "cpp":
                        raise OwnRays3DError(f"own3d on the C++ engine: {why}")
                    import warnings
                    warnings.warn(f"own3d: {why}; tracing on the NumPy engine", RuntimeWarning, stacklevel=3)
                    name = "numpy"
        return name

    def _eigenray_label(self) -> str:
        return "own3d_" + (self._engine_used or self._engine_name())

    def _run(self, source, bearings, depths, ranges, mode):
        """Trace and make the arrivals at bearings (deg) x depths x ranges (m) from `source` (x, y, z)."""
        bearings = np.atleast_1d(np.asarray(bearings, float))
        centre = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(bearings))))))
        spread = float(np.degrees(np.max(np.abs(np.angle(np.exp(1j * np.radians(bearings - centre))))))) if len(bearings) > 1 else 0.0
        half = 0.5 * self.azimuth_span + spread
        fan_b = bearings if mode == "nx2d" else self.own3d_beta
        self._engine_used = self._engine_name()
        t0 = time.perf_counter()
        tr = trace3d(self.env, self.frequency, source, ranges, bathymetry=self.bed, angles=self.angles,
                     n_alpha=self.own3d_alpha, beta_deg=(centre - half, centre + half), n_beta=fan_b,
                     step=self.own3d_step, ssp_gradient=self.own3d_ssp_gradient, bottom=self.bottom_table,
                     max_crossings=self.own3d_crossings, ssp_grid=self.own3d_ssp_grid, mode=mode, engine=self._engine_used,
                     altimetry=self.own3d_altimetry, surface_reflection=self.own3d_surface_reflection,
                     bottom_patches=self.own3d_bottom_patches)
        arr = arrivals3d(tr, bearings, depths, tube=self.own3d_tube, caustic_clip=self.own3d_caustic_clip,
                         reflection_phase=self.reflection_phase, centre_deg=centre, construction=self.own3d_construction)
        if self.own3d_source_pattern is not None:
            apply_source_pattern(arr, self.own3d_source_pattern["angles_deg"], self.own3d_source_pattern["levels_db"])
        self.runs.append(dict(receivers=len(bearings) * len(depths) * len(ranges), seconds=time.perf_counter() - t0,
                              bytes=0, program=PROGRAM, program_args=[], rays=int(tr["n_rays"]), mode=mode, engine=self._engine_used,
                              trace_seconds=tr["seconds"]))
        return tr, arr

    def _trace(self, key, it, iz, ir) -> None:
        th, zs, rs = np.unique(it), np.unique(iz), np.unique(ir)
        _, arr = self._run(key, th * self.bearing_step, self.depths[zs], self.ranges[rs], self.own3d_mode)
        cache = self._cache.setdefault(key, {})
        for k in arr.keys():
            amp = arr.amplitude[k]
            order = np.argsort(-np.abs(amp))
            cache[(int(th[k[0]]), int(zs[k[1]]), int(rs[k[2]]))] = Merged(
                amp[order], arr.delay[k][order], arr.source_decl[k][order], arr.source_azim[k][order],
                arr.receiver_decl[k][order], arr.receiver_azim[k][order], arr.n_surface[k][order],
                arr.n_bottom[k][order], np.ones(len(amp), dtype=int))

    def transmission_loss(self, source, bearings_deg, depths, ranges, kind: str = "C", mode: str | None = None) -> np.ndarray:
        """TL (dB re 1 m) [n_bearing, n_depth, n_range] on a bearing x depth x range grid about `source` (x, y, z;
        world frame): Bellhop3D's 'C' (coherent), 'I' (incoherent), 'S' (semi-coherent) run types, from the arrivals
        (`field`); `mode` "3d" or "nx2d" (default: the provider's), so one provider gives both and their difference."""
        mode = mode or self.own3d_mode
        tr, arr = self._run(np.asarray(source, float), bearings_deg, np.atleast_1d(np.asarray(depths, float)),
                            np.atleast_1d(np.asarray(ranges, float)), mode)
        with np.errstate(divide="ignore"):
            return -20.0 * np.log10(field(arr, kind, float(source[2]), tr["c_source"]))


def make_eigenray3d_provider(env, options: dict, engine: str | None = None):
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
        return OwnRays3DProvider(env, engine=engine, **opts)
    return Bellhop3DProvider(env, **opts)
