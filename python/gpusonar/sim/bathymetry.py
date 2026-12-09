"""A seabed that is not flat: resolved large-scale relief (a slope, a bank, a ridge).

One description serves the scattering-function reverberation (sim/reverb_relief.py) and
the point-scatterer seafloor of a scene (sim/scene.py), so that both describe the same
bottom. Relief smaller than a resolution cell is not described here: it stays in the
scattering strength (the roughness spectrum w2, gamma2 of sim/bottom.py, or Lambert's mu).

Frame: world NED, depth z positive down. `depth(x, y)` is the seabed's z; the unit normal
of the bed pointing into the water is (D_x, D_y, -1) / sqrt(1 + D_x^2 + D_y^2), and a
facet over a horizontal area dA has area dA sqrt(1 + D_x^2 + D_y^2).
"""

from __future__ import annotations

import numpy as np


class Bathymetry:
    """Seabed depth over the horizontal plane, with its gradient."""

    def __init__(self, depth, gradient=None, step: float = 0.25, flat_depth: float | None = None):
        self._depth, self._gradient, self.step = depth, gradient, float(step)
        # The depth when the bed is exactly level everywhere (then the flat code applies).
        self.flat_depth = flat_depth
        # What made it, for engines that evaluate the closed forms themselves (sim/own_rays3d.py's C++ engine,
        # sonar-0r95): (kind, parameters), or None for a callable.
        self.form = None

    def depth(self, x, y) -> np.ndarray:
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        return np.broadcast_to(np.asarray(self._depth(x, y), dtype=float), x.shape)

    def gradient(self, x, y):
        """(dD/dx, dD/dy): analytic when the description has one, else central differences
        over `step` metres."""
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        if self._gradient is not None:
            gx, gy = self._gradient(x, y)
            return np.broadcast_to(np.asarray(gx, dtype=float), x.shape), np.broadcast_to(np.asarray(gy, dtype=float), x.shape)
        h = self.step
        return ((self.depth(x + h, y) - self.depth(x - h, y)) / (2.0 * h),
                (self.depth(x, y + h) - self.depth(x, y - h)) / (2.0 * h))

    def normal(self, x, y) -> np.ndarray:
        """Unit normals of the bed pointing into the water, [..., 3]."""
        gx, gy = self.gradient(x, y)
        n = np.stack([gx, gy, -np.ones_like(gx)], axis=-1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def area_factor(self, x, y) -> np.ndarray:
        """True facet area over horizontal area: 1 / cos(slope)."""
        gx, gy = self.gradient(x, y)
        return np.sqrt(1.0 + gx * gx + gy * gy)


def plane(depth: float, slope=(0.0, 0.0), point=(0.0, 0.0)) -> Bathymetry:
    """A uniformly sloping bed: `depth` at the horizontal `point`, `slope` = (dD/dx, dD/dy)
    (metres of depth per metre north and east; positive deepens in that direction)."""
    d0, (sx, sy), (px, py) = float(depth), (float(v) for v in slope), (float(v) for v in point)
    bed = Bathymetry(lambda x, y: d0 + sx * (x - px) + sy * (y - py),
                     lambda x, y: (np.full(np.shape(x), sx), np.full(np.shape(x), sy)),
                     flat_depth=d0 if sx == 0.0 and sy == 0.0 else None)
    bed.form = ("plane", (d0, sx, sy, px, py))
    return bed


def seamount(depth: float, height: float, center, sigma: float) -> Bathymetry:
    """A Gaussian seamount on a level bed: depth(x, y) = `depth` - `height` exp(-|p - center|^2 / (2 sigma^2)),
    with its analytic gradient (ours: a smooth, closed-form 3-D feature for the N x 2-D test,
    tests/python/test_seamount_3d.py; the Acoustics Toolbox's Bellhop3D tests have a cone, Seamount/makebty.m,
    and a pair of seamounts, DoubleSeamount). The summit is `depth` - `height` deep; `height` >= `depth` would
    put it through the surface and is refused."""
    d0, h, (cx, cy), s = float(depth), float(height), (float(v) for v in center), float(sigma)
    if not (0.0 <= h < d0) or s <= 0.0:
        raise ValueError("seamount: need 0 <= height < depth (the summit stays under water) and sigma > 0")

    def bump(x, y):
        return h * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * s * s))

    def gradient(x, y):
        b = bump(x, y) / (s * s)
        return b * (x - cx), b * (y - cy)

    bed = Bathymetry(lambda x, y: d0 - bump(x, y), gradient, flat_depth=d0 if h == 0.0 else None)
    bed.form = ("seamount", (d0, h, cx, cy, s))
    return bed


def ridge(depth: float, height: float, point, azimuth_deg: float, sigma: float) -> Bathymetry:
    """A straight Gaussian ridge (`height` > 0) or trough (`height` < 0) on a level bed, with its analytic gradient:
    depth(x, y) = `depth` - `height` exp(-d^2 / (2 sigma^2)), d the horizontal distance from the line through the
    horizontal `point` along `azimuth_deg` (degrees from x = north towards y = east). Ours: a closed-form 3-D feature
    for scenarios whose relief crosses or runs along a bearing (a sill crossing obliquely, a canyon along the look
    direction), in the manner of `seamount`. The crest of a ridge is `depth` - `height` deep (`height` >= `depth` is
    refused); a trough's axis is `depth` + |`height`| deep."""
    d0, h, (px, py), s = float(depth), float(height), (float(v) for v in point), float(sigma)
    if h >= d0 or s <= 0.0:
        raise ValueError("ridge: need height < depth (the crest stays under water) and sigma > 0")
    a = np.radians(float(azimuth_deg))
    nx, ny = -np.sin(a), np.cos(a)                    # the horizontal unit normal to the line

    def across(x, y):
        return (x - px) * nx + (y - py) * ny

    def gradient(x, y):
        d = across(x, y)
        g = h * np.exp(-d * d / (2.0 * s * s)) * d / (s * s)
        return g * nx, g * ny

    bed = Bathymetry(lambda x, y: d0 - h * np.exp(-across(x, y) ** 2 / (2.0 * s * s)), gradient,
                     flat_depth=d0 if h == 0.0 else None)
    bed.form = ("ridge", (d0, h, px, py, nx, ny, s))
    return bed


def profile_along(bed: Bathymetry, origin, azimuth_deg: float, ranges) -> list:
    """The bed's depth profile along one bearing from the horizontal `origin`, as [[range_m, depth_m], ...]: the
    one-profile bed (`propagation.environment.bathymetry`) of the 2-D eigenray tier, i.e. what an N x 2-D run sees on
    that bearing. Depths rounded to 0.1 m (scenario files carry them)."""
    r = np.asarray(ranges, dtype=float)
    a = np.radians(float(azimuth_deg))
    d = bed.depth(float(origin[0]) + r * np.cos(a), float(origin[1]) + r * np.sin(a))
    return [[float(ri), round(float(di), 1)] for ri, di in zip(r, d)]


def cross_bearing_slope(bed: Bathymetry, origin, azimuth, ranges) -> np.ndarray:
    """The bed's slope across a bearing: dD/dn at the points `ranges` (m) from the horizontal `origin` along the
    bearing `azimuth` (radians from x = north towards y = east), n the horizontal unit vector to the bearing's right
    (-sin azimuth, cos azimuth). Positive: the bed deepens to the right. This is the slope an N x 2-D run (one depth
    profile per bearing) cannot see (docs/tasks/PROPAGATION_3D.md, section 3)."""
    r = np.asarray(ranges, dtype=float)
    a = float(azimuth)
    gx, gy = bed.gradient(float(origin[0]) + r * np.cos(a), float(origin[1]) + r * np.sin(a))
    return -gx * np.sin(a) + gy * np.cos(a)


def out_of_plane_turn(cross_slope, grazing) -> np.ndarray:
    """The azimuth (radians) by which a ray in its bearing's vertical plane leaves that plane on reflection from a bed
    of cross-bearing slope `cross_slope` (dD/dn, rise over run) at `grazing` (radians): atan(tan g sin 2 alpha),
    alpha = atan(cross_slope), about 2 g alpha when both are small (ours: the reflection of the direction
    (cos g, 0, sin g) off the normal (0, sin alpha, -cos alpha); docs/tasks/PROPAGATION_3D.md, section 3). Signed as
    `cross_slope`: the reflected ray turns towards the deeper side (positive: to the bearing's right)."""
    alpha = np.arctan(np.asarray(cross_slope, dtype=float))
    return np.arctan(np.tan(np.asarray(grazing, dtype=float)) * np.sin(2.0 * alpha))


def _interp_axis(axis, v):
    """Indices and weight for linear interpolation on an increasing axis, held beyond its ends."""
    v = np.clip(v, axis[0], axis[-1])
    hi = np.clip(np.searchsorted(axis, v, side="right"), 1, max(len(axis) - 1, 1))
    lo = hi - 1
    if len(axis) == 1:
        return lo, lo, np.zeros_like(v)
    return lo, hi, (v - axis[lo]) / (axis[hi] - axis[lo])


def grid(x, y, depth, step: float | None = None) -> Bathymetry:
    """Depth on a rectangular grid, `depth[len(x), len(y)]`, interpolated bilinearly and
    held beyond the edges."""
    x, y, table = np.asarray(x, dtype=float), np.asarray(y, dtype=float), np.asarray(depth, dtype=float)
    if table.shape != (len(x), len(y)) or np.any(np.diff(x) <= 0.0) or np.any(np.diff(y) <= 0.0):
        raise ValueError("bathymetry grid: depth must be [len(x), len(y)] on increasing x and y")

    def fn(px, py):
        i0, i1, fx = _interp_axis(x, px)
        j0, j1, fy = _interp_axis(y, py)
        return ((table[i0, j0] * (1 - fx) + table[i1, j0] * fx) * (1 - fy)
                + (table[i0, j1] * (1 - fx) + table[i1, j1] * fx) * fy)

    spacing = min(np.diff(x).min() if len(x) > 1 else 1.0, np.diff(y).min() if len(y) > 1 else 1.0)
    bed = Bathymetry(fn, step=step or min(0.25 * spacing, 0.25),
                     flat_depth=float(table.flat[0]) if np.all(table == table.flat[0]) else None)
    bed.form = ("grid", (x, y, table))
    return bed


def polar(ranges, depth, azimuth_deg=None, origin=(0.0, 0.0), step: float | None = None) -> Bathymetry:
    """Depth against horizontal range, and optionally azimuth (degrees from x = north
    towards y = east), about a point fixed in the world: `depth[len(ranges)]` or
    `depth[len(azimuth_deg), len(ranges)]`, linear in both, held beyond the last range."""
    ranges, table = np.asarray(ranges, dtype=float), np.asarray(depth, dtype=float)
    if np.any(np.diff(ranges) <= 0.0):
        raise ValueError("bathymetry: range must be increasing")
    if azimuth_deg is None:
        if table.shape != ranges.shape:
            raise ValueError("bathymetry: depth must have one value per range")
        table, az = table[None, :], None
    else:
        az = np.radians(np.asarray(azimuth_deg, dtype=float)) % (2.0 * np.pi)
        if table.shape != (len(az), len(ranges)):
            raise ValueError("bathymetry: depth must have shape [azimuths, ranges]")
        order = np.argsort(az)
        az, table = az[order], table[order]
    ox, oy = float(origin[0]), float(origin[1])

    def fn(px, py):
        dx, dy = px - ox, py - oy
        lo, hi, fr = _interp_axis(ranges, np.hypot(dx, dy))
        if az is None:
            return table[0][lo] * (1 - fr) + table[0][hi] * fr
        a = np.arctan2(dy, dx) % (2.0 * np.pi)
        k1 = np.searchsorted(az, a, side="right") % len(az)
        k0 = (k1 - 1) % len(az)
        span = (az[k1] - az[k0]) % (2.0 * np.pi)
        fa = np.where(span > 0.0, ((a - az[k0]) % (2.0 * np.pi)) / np.where(span > 0.0, span, 1.0), 0.0)
        return ((table[k0, lo] * (1 - fr) + table[k0, hi] * fr) * (1 - fa)
                + (table[k1, lo] * (1 - fr) + table[k1, hi] * fr) * fa)

    spacing = np.diff(ranges).min() if len(ranges) > 1 else 1.0
    return Bathymetry(fn, step=step or min(0.25 * spacing, 0.25),
                      flat_depth=float(table.flat[0]) if np.all(table == table.flat[0]) else None)


def make_bathymetry(spec) -> Bathymetry:
    """A Bathymetry from its description: a Bathymetry, a function depth(x, y), or a mapping

        {plane: {depth, slope: [dD/dx, dD/dy], point: [x, y]}}
        {seamount: {depth, height, center: [x, y], sigma}}        a Gaussian seamount on a level bed
        {ridge: {depth, height, point: [x, y], azimuth_deg, sigma}}  a straight Gaussian ridge (height < 0: a trough)
        {x: [...], y: [...], depth: [[...]]}                      depth[len(x)][len(y)]
        {range: [...], depth: [...], azimuth_deg: [...], origin: [x, y]}

    with an optional `step` (metres) for the numerical gradient of the two tables."""
    if isinstance(spec, Bathymetry):
        return spec
    if callable(spec):
        return Bathymetry(spec)
    if "plane" in spec:
        p = spec["plane"]
        return plane(p["depth"], p.get("slope", (0.0, 0.0)), p.get("point", (0.0, 0.0)))
    if "seamount" in spec:
        m = spec["seamount"]
        return seamount(m["depth"], m["height"], m["center"], m["sigma"])
    if "ridge" in spec:
        m = spec["ridge"]
        return ridge(m["depth"], m["height"], m["point"], m["azimuth_deg"], m["sigma"])
    if "x" in spec and "y" in spec:
        return grid(spec["x"], spec["y"], spec["depth"], spec.get("step"))
    if "range" in spec:
        return polar(spec["range"], spec["depth"], spec.get("azimuth_deg"), spec.get("origin", (0.0, 0.0)), spec.get("step"))
    raise ValueError("bathymetry: give `plane`, `seamount`, `ridge`, `x`/`y`/`depth`, or `range`/`depth`")
