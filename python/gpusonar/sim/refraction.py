"""Curved paths through a depth-only sound-speed profile: the `refracted` fidelity tier (sonar-xp9i, phase 1).

Opt-in and program-free; on both simulator engines since phase 2 (the C++ one is libs/sim refraction.cpp, a one-to-one
port of `solve`, its closed forms and `ray_points`, held equal by tests/python/test_refraction_cpp.py; the provider's
assembly of an eigenray set below, the apparent sensor and the curved shadows are shared Python on both). It answers
the same question as `image_source` (the direct path and the surface and bottom bounce paths, to the order that tier
keeps) for water whose sound speed changes with depth, and hands each path to the rest of the simulator as an
`EigenraySet`: delay, amplitude, launch and arrival directions, bounce counts. Everything downstream (the apparent
positions of the synthesis kernel, beam patterns, the moving platform and Doppler, reverberation, time spreading)
takes the curved path from there. docs/tasks/FLS_REFRACTION.md has what is built, what is not, and what phase 2 ports;
docs/PHYSICS_NOTES.md Sec. 47 has the formulas and their status.

The profile is piecewise linear in depth, so in every layer a ray is an arc of a circle and every quantity is closed
form (no numerical integration). z is depth (down positive), a the grazing angle, p = cos(a) / c the ray parameter
(Snell's constant), s = sin(a) = sqrt(1 - p^2 c^2). Across a layer from z_a to z_b (c_a, c_b at its ends, both on the
ray, p c <= 1) the horizontal distance, the travel time and the arc length are, in forms that stay exact as the
gradient goes to 0 (`layer_terms`; derived in PHYSICS_NOTES Sec. 47.1, `ours`):

    x = p (c_a + c_b) dz / (s_a + s_b)
    t = dz [ L(u) / c_a + L(v) w ],    w = p^2 (c_a + c_b) / ((s_a + s_b)(1 + s_b)),  u = (c_b - c_a) / c_a,
                                        v = w (c_b - c_a),  L(y) = log1p(y) / y
    l = dz K atan2(y, q) / y,          K = s_a + c_a p^2 (c_a + c_b) / (s_a + s_b),  y = p (c_b - c_a) K,
                                        q = s_a s_b + p^2 c_a c_b

A ray of parameter p launched at depth z_s oscillates between the ends of its channel: the nearest depths above and
below z_s where p c = 1 (turning points) or, where none is reached, the surface and the bottom (reflections). Every
path is then a FAMILY: its first direction (up or down) and its number m of contacts with the channel's ends, which
alternate. Its horizontal distance to a field point at z_t is a sum of whole legs between the ends and two partial
legs; an eigenray is a launch angle where that equals the point's horizontal range. Roots are bracketed on a fixed
fan of launch angles (`ANGLE_GRID`) and closed by the Illinois method on the closed form. A contact is a surface or
bottom bounce when the channel's end is that boundary, a turning point otherwise; the bounce order is the image-source
tier's (`max_order`, or its energy rule worked out on the same boundaries), turning points are capped by `max_turns`.

Amplitude (pressure re 1 m, the image-source tier's convention): the ray tube in a stratified medium,

    |A|^2 = (c_r / c_s) cos(a_s) / (R |dX/da_s| |sin a_r|)          (isovelocity: 1 / slant^2)

with dX/da_s by a central difference on the closed form. At a caustic dX/da_s -> 0 and ray theory fails: the amplitude
is clipped at `caustic_clip` times the spherical value at the slant range (the rule of python/gpusonar/raytrace.py and
libs/live), and the arrival is marked; one passage through a caustic (dX/da_s sin a_r changing sign from the direct
ray's) multiplies by +j in the suite's exp(+i omega t) convention (the -pi/2 of the ray-theory literature, conjugated;
an even number of passages is not detected). Bellhop's Gaussian beams are the oracle there
(tests/python/test_refraction.py). Absorption: the kernel applies the site's absorption over c * delay; the provider
multiplies by the difference, at the band centre, between absorption integrated along the arc (the model at each
layer's mid-depth, temperature from `temperature_profile` when given) and the kernel's (`absorption`).
Boundaries: the surface coefficient, and the bottom (constant, fluid or elastic half-space, layered sediment) exactly
as `image_source` applies them, at the grazing angle of the curved ray where it meets the boundary (arccos(p c) there).
"""

from __future__ import annotations

import contextlib
import math
import warnings

import numpy as np

from .bellhop import _kernel_speed  # sonar-iiql: apparent positions at the record's speed

from . import engine as _engine
from .propagation import EigenrayProvider, EigenraySet, ImageSourceProvider, layered_reflection, rayleigh_reflection

TIER = "refracted"


class RefractedEngineUnavailable(_engine.EngineUnavailable):
    """Kept for callers of phase 1 (sonar-xp9i), when the C++ engine refused the tier. Since phase 2 it is raised only
    when the C++ engine is selected and the loaded module lacks the tier's bindings (an older module)."""


_PI = 3.141592653589793
_AI_0 = 0.3550280538878172                      # Ai(0) = 1 / (3^(2/3) Gamma(2/3))
_GAMMA_5_4 = 0.9064024770554771                 # Gamma(5/4)
_XI_A2 = 1.0 / ((2.0 * _PI * _AI_0 * _AI_0) * (2.0 * _PI * _AI_0 * _AI_0))
_PHI_A3 = (9.0 * _PI * _PI) / (64.0 * (_GAMMA_5_4 * _GAMMA_5_4) * (_GAMMA_5_4 * _GAMMA_5_4))
_PEARCEY_FLOOR = _PI / (2.0 * (_GAMMA_5_4 * _GAMMA_5_4))


def _catastrophe_scale(u: float, c: float) -> float:
    if not (u > 0.0):
        return 0.0
    if u <= c:
        r = u / c
        r2 = r * r
        return math.sqrt(math.sqrt(r)) / math.pow(1.0 + r2 * r2, 0.0625)
    w = c / u
    w2 = w * w
    return math.pow(1.0 + w2 * w2, -0.0625)


def solve_on(engine: str | None, prof: "LayeredProfile", zs: float, zt, horizontal_range, max_order: int,
             max_turns: int = 2, caustic_clip: float = 10.0, absorption=None, tol: float = 1e-11,
             frequency: float | None = None):
    """`solve` on the selected engine: NumPy here, or C++ (libs/sim refraction.cpp `solve`, the same arithmetic in the
    same order, its batch of roots closed together as `_illinois` closes them)."""
    if _engine.resolve(engine) == "cpp":
        freq = 0.0 if frequency is None else float(frequency)
        out = _engine.call("sim_refracted_solve", prof.depth, prof.speed, bool(prof.has_bottom), float(zs),
                           np.asarray(zt, dtype=float).ravel(), np.asarray(horizontal_range, dtype=float).ravel(),
                           int(max_order), int(max_turns), float(caustic_clip),
                           None if absorption is None else np.asarray(absorption, dtype=float), float(tol), ANGLE_GRID,
                           freq)
        if out is not None:
            out["kmah"] = out["kmah"].astype(int)
            out["n_caustic"] = out["n_caustic"].astype(int)
        return out
    return solve(prof, zs, zt, horizontal_range, max_order, max_turns, caustic_clip, absorption, tol, frequency)


def ray_points_on(engine: str | None, prof: "LayeredProfile", zs: float, a, d0, m, zt, horizontal_range, n: int = 24):
    """`ray_points` on the selected engine (C++: libs/sim refraction.cpp `ray_points`)."""
    if _engine.resolve(engine) == "cpp":
        flat = [np.asarray(v, dtype=float).ravel() for v in (a, d0, zt, horizontal_range)]
        return _engine.call("sim_refracted_ray_points", prof.depth, prof.speed, bool(prof.has_bottom), float(zs), flat[0],
                            flat[1], np.asarray(m).ravel().astype(np.int64), flat[2], flat[3], int(n))
    return ray_points(prof, zs, a, d0, m, zt, horizontal_range, n)


def _angle_grid() -> np.ndarray:
    """Magnitudes of the launch grazing angle (rad) at which every family is sampled to bracket its roots: dense in
    log near horizontal (a point at nearly the source's depth far away), 0.5 mrad steps to 1.4 rad, dense again
    towards vertical (a point nearly below). Ours: it is a bracketing fan, the roots are closed on the formula."""
    near = np.geomspace(1e-14, 2e-3, 90)
    mid = np.arange(2e-3, 1.4, 5e-4)
    steep = 0.5 * np.pi - np.geomspace(0.5 * np.pi - 1.4, 1e-10, 80)
    return np.unique(np.concatenate([near, mid, steep]))


ANGLE_GRID = _angle_grid()


# --- the profile ---------------------------------------------------------------------------------------------------

class LayeredProfile:
    """c(z), linear between knots, from the surface (z = 0) to the bottom `water_depth` (None: no bottom; the last
    gradient continues to 20 km, and a ray that reaches there is lost). Knots above 0 or below the bottom are cut
    (the speed at the cut interpolated); the first speed is continued to the surface and the last gradient to the
    bottom, as python/gpusonar/raytrace.py `Profile` does."""

    def __init__(self, depth, speed, water_depth: float | None = None):
        d, c = np.asarray(depth, dtype=float).ravel(), np.asarray(speed, dtype=float).ravel()
        if d.size != c.size or d.size < 1 or np.any(np.diff(d) <= 0.0) or not np.all(np.isfinite(c)) or np.any(c <= 0.0):
            raise ValueError("refracted: the profile needs depths that increase and as many positive speeds")
        if d.size == 1:
            d, c = np.array([d[0], d[0] + 1.0]), np.array([c[0], c[0]])
        if d[0] > 0.0:
            d, c = np.concatenate([[0.0], d]), np.concatenate([[c[0]], c])
        elif d[0] < 0.0:
            keep = d > 0.0
            d, c = np.concatenate([[0.0], d[keep]]), np.concatenate([[np.interp(0.0, d, c)], c[keep]])
        self.has_bottom = water_depth is not None
        bottom = float(water_depth) if water_depth is not None else max(d[-1], 0.0) + 2.0e4
        if not bottom > 0.0:
            raise ValueError("refracted: the water depth must be > 0")
        if d[-1] < bottom:
            g = (c[-1] - c[-2]) / (d[-1] - d[-2])
            d, c = np.concatenate([d, [bottom]]), np.concatenate([c, [c[-1] + g * (bottom - d[-1])]])
        elif d[-1] > bottom:
            keep = d < bottom
            d, c = np.concatenate([d[keep], [bottom]]), np.concatenate([c[keep], [np.interp(bottom, d, c)]])
        self.depth, self.speed = d, c
        self.gradient = np.diff(c) / np.diff(d)
        self.bottom = bottom
        self.n_layers = len(self.gradient)

    def c(self, z):
        return np.interp(z, self.depth, self.speed)

    def layer_index(self, z):
        return np.clip(np.searchsorted(self.depth, z, side="right") - 1, 0, self.n_layers - 1)

    @property
    def isovelocity(self) -> bool:
        return bool(np.all(self.speed == self.speed[0]))


# --- closed forms (pure; phase 2 ports these one to one) -----------------------------------------------------------

def _log1p_ratio(y):
    """log1p(y) / y, 1 at y = 0."""
    y = np.asarray(y, dtype=float)
    small = np.abs(y) < 1e-8
    ys = np.where(small, 1.0, y)
    return np.where(small, 1.0 - 0.5 * y, np.log1p(ys) / ys)


def sin_at(ray, c):
    """sin of the grazing angle where the speed is c, for ray = (p, sin^2 a_s, c_s): Snell's law written as
    s^2 = sin^2 a_s - p^2 (c - c_s)(c + c_s), which keeps its precision for nearly horizontal rays (1 - p^2 c^2 does
    not: it loses all of it below a ~ 1e-8). 0 at and beyond a turning point."""
    p, s2, cs = ray
    c = np.asarray(c, dtype=float)
    return np.sqrt(np.maximum(s2 - p * p * (c - cs) * (c + cs), 0.0))


def make_ray(a, c_s: float):
    """(p, sin^2 a, c_s) of launch grazing angles a (rad, magnitude) at a source where the speed is c_s."""
    a = np.asarray(a, dtype=float)
    return np.cos(a) / c_s, np.sin(a) ** 2, float(c_s)


def _ends(ray, ca, cb, zero_a, zero_b, shape):
    sa = sin_at(ray, ca) * np.ones(shape)
    sb = sin_at(ray, cb) * np.ones(shape)
    # At a turning point s is 0 by definition; recovered from the computed turning depth it is ~1e-8 instead, which
    # puts a 1e-5 relative error into x for a ray launched at 1e-3 rad (PHYSICS_NOTES Sec. 47.3).
    if zero_a is not None:
        sa = np.where(zero_a, 0.0, sa)
    if zero_b is not None:
        sb = np.where(zero_b, 0.0, sb)
    return sa, sb


def layer_terms(ray, za, zb, ca, cb, zero_a=None, zero_b=None):
    """(x, t, l): horizontal distance, travel time and arc length of a ray (`make_ray`) across za <= zb inside one
    linear layer, speeds ca at za and cb at zb (module docstring; stable as the gradient goes to 0; a turning point
    at either end, p c = 1, is allowed and is flagged by `zero_a` / `zero_b`, where s is then 0). Arrays broadcast."""
    p, za, zb, ca, cb = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (ray[0], za, zb, ca, cb)))
    dz = zb - za
    sa, sb = _ends(ray, ca, cb, zero_a, zero_b, p.shape)
    pos = dz > 0.0
    den = sa + sb
    den_s = np.where(den > 0.0, den, 1.0)
    x = np.where(pos, p * (ca + cb) * dz / den_s, 0.0)
    w = p * p * (ca + cb) / (den_s * (1.0 + sb))
    t = np.where(pos, dz * (_log1p_ratio((cb - ca) / ca) / ca + _log1p_ratio(w * (cb - ca)) * w), 0.0)
    k = sa + ca * p * p * (ca + cb) / den_s
    y = p * (cb - ca) * k
    q = sa * sb + p * p * ca * cb
    tiny = np.abs(y) < 1e-12
    ratio = np.where(tiny, 1.0 / np.where(q > 0.0, q, 1.0), np.arctan2(y, q) / np.where(tiny, 1.0, y))
    length = np.where(pos, dz * k * ratio, 0.0)
    return x, t, length


def layer_x(ray, za, zb, ca, cb, zero_a=None, zero_b=None):
    """The x of `layer_terms` alone (the bracketing fan needs only it)."""
    dz = np.asarray(zb, dtype=float) - za
    sa, sb = _ends(ray, ca, cb, zero_a, zero_b, np.broadcast(ray[0], dz).shape)
    den = sa + sb
    return np.where(dz > 0.0, ray[0] * (ca + cb) * dz / np.where(den > 0.0, den, 1.0), 0.0)


def leg_terms(prof: LayeredProfile, ray, z1, z2, absorption=None, turn1=None, turn2=None):
    """(x, t, l[, a]) of a monotone traversal between depths z1 <= z2 (arrays, broadcast with the ray's), summed layer
    by layer. With `absorption` (dB/m per layer [n_layers]) also the absorption integrated along the arc (dB).
    `turn1` / `turn2` (bool arrays): z1 / z2 is a turning point of the ray."""
    p, z1, z2 = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (ray[0], z1, z2)))
    x, t, length = np.zeros(p.shape), np.zeros(p.shape), np.zeros(p.shape)
    att = np.zeros(p.shape) if absorption is not None else None
    d, c, g = prof.depth, prof.speed, prof.gradient
    for i in range(prof.n_layers):
        a = np.maximum(z1, d[i])
        b = np.minimum(z2, d[i + 1])
        ok = b > a
        if not ok.any():
            continue
        b = np.where(ok, b, a)
        xi, ti, li = layer_terms(ray, a, b, c[i] + g[i] * (a - d[i]), c[i] + g[i] * (b - d[i]),
                                 None if turn1 is None else turn1 & (a == z1), None if turn2 is None else turn2 & (b == z2))
        x += xi
        t += ti
        length += li
        if att is not None:
            att += absorption[i] * li
    return (x, t, length) if att is None else (x, t, length, att)


def channel(prof: LayeredProfile, ray, zs: float, a=None):
    """(top, bottom, top_turns, bottom_turns): the depths between which a ray (`make_ray`, launch angle magnitudes
    `a`) launched at zs oscillates, and whether each end is a turning point (p c = 1) rather than the surface or the
    bottom."""
    p, s2, cs = ray
    p = np.asarray(p, dtype=float)
    a = np.arccos(np.clip(p * cs, -1.0, 1.0)) if a is None else np.asarray(a, dtype=float)
    d, c, g = prof.depth, prof.speed, prof.gradient

    def turns_at(cj):
        return s2 - p * p * (cj - cs) * (cj + cs) <= 0.0

    def inv_minus(cj):          # 1/p - c_j = (c_s - c_j cos a) / cos a, kept precise for small a
        return (cs - cj + cj * 2.0 * np.sin(0.5 * a) ** 2) / np.maximum(np.cos(a), 1e-300)
    top = np.zeros(p.shape)
    top_turn = np.zeros(p.shape, dtype=bool)
    found = np.zeros(p.shape, dtype=bool)
    js = int(prof.layer_index(zs))
    for j in range(js, -1, -1):                   # upwards: [d_j, min(d_j+1, zs)]
        upper_end = min(d[j + 1], zs)
        hit = ~found & turns_at(c[j])
        if hit.any():
            z_star = np.where(g[j] != 0.0, d[j] + inv_minus(c[j]) / (g[j] if g[j] != 0.0 else 1.0), upper_end)
            top = np.where(hit, np.clip(z_star, d[j], upper_end), top)
            top_turn |= hit
            found |= hit
    bot = np.full(p.shape, prof.bottom)
    bot_turn = np.zeros(p.shape, dtype=bool)
    found = np.zeros(p.shape, dtype=bool)
    jb = int(np.clip(np.searchsorted(d, zs, side="left") - 1, 0, prof.n_layers - 1))
    for j in range(jb, prof.n_layers):            # downwards: [max(d_j, zs), d_j+1]
        lower_start = max(d[j], zs)
        hit = ~found & turns_at(c[j + 1])
        if hit.any():
            z_star = np.where(g[j] != 0.0, d[j] + inv_minus(c[j]) / (g[j] if g[j] != 0.0 else 1.0), lower_start)
            bot = np.where(hit, np.clip(z_star, lower_start, d[j + 1]), bot)
            bot_turn |= hit
            found |= hit
    return top, bot, top_turn, bot_turn


def _contacts(d0, m):
    """(contacts at the top, at the bottom, whether the last contact is the top) of family (d0, m)."""
    m = np.asarray(m)
    up = np.asarray(d0) < 0
    n_top = np.where(up, (m + 1) // 2, m // 2)
    last_top = np.where(m > 0, up ^ (m % 2 == 0), False)
    return n_top, m - n_top, last_top


def family_terms(prof: LayeredProfile, zs: float, a, d0, m, zt, absorption=None):
    """Everything about family (d0, m) at launch grazing angle a (> 0; d0 = -1 up, +1 down) for field depth zt:
    dict of x, t, l (and `att` with `absorption`), valid, n_surface, n_bottom, turns, sin_arrival (signed, + down),
    p. Arrays broadcast; scalar zs. The family's horizontal distance x as a function of a is what eigenrays solve."""
    a, d0, m, zt = np.broadcast_arrays(*(np.asarray(v) for v in (a, d0, m, zt)))
    a = a.astype(float)
    zt = zt.astype(float)
    m = m.astype(int)
    c_s = float(prof.c(zs))
    ray = make_ray(a, c_s)
    p = ray[0]
    top, bot, top_turn, bot_turn = channel(prof, ray, zs, a)
    want_att = absorption is not None
    up_leg = leg_terms(prof, ray, top, np.full(p.shape, zs), absorption, turn1=top_turn)     # zs -> top
    down_leg = leg_terms(prof, ray, np.full(p.shape, zs), bot, absorption, turn2=bot_turn)   # zs -> bottom
    ztc = np.clip(zt, top, bot)
    to_t = leg_terms(prof, ray, top, ztc, absorption, turn1=top_turn, turn2=bot_turn & (ztc >= bot))  # top -> zt
    inside = (zt >= top - 1e-9) & (zt <= bot + 1e-9)
    # the direct family (m = 0) between its two depths in one go: as the difference of two legs from the channel's
    # top it loses everything for a nearly horizontal ray (each leg ~ dz / a, 6e9 m at a = 4e-9 rad)
    lo_d, hi_d = np.minimum(zs, ztc), np.maximum(zs, ztc)
    between = leg_terms(prof, ray, lo_d, hi_d, absorption, turn1=top_turn & (lo_d <= top), turn2=bot_turn & (hi_d >= bot))
    n_top, n_bot, last_top = _contacts(d0, m)
    out = {}
    names = ("x", "t", "l", "att") if want_att else ("x", "t", "l")
    for k, name in enumerate(names):
        s_top, s_bot, t_top = up_leg[k], down_leg[k], to_t[k]
        whole = s_top + s_bot
        t_bot = whole - t_top
        direct = between[k]
        first = np.where(d0 < 0, s_top, s_bot)
        last = np.where(last_top, t_top, t_bot)
        out[name] = np.where(m == 0, direct, first + np.maximum(m - 1, 0) * whole + last)
    direction_ok = np.where(d0 < 0, zt <= zs, zt >= zs)
    lost = (n_bot > 0) & ~bot_turn & (not prof.has_bottom)
    out["valid"] = inside & np.where(m == 0, direction_ok, True) & ~lost & (out["x"] >= 0.0)
    out["n_surface"] = np.where(top_turn, 0, n_top)
    out["n_bottom"] = np.where(bot_turn, 0, n_bot)
    out["turns"] = np.where(top_turn, n_top, 0) + np.where(bot_turn, n_bot, 0)
    d_end = np.where(m % 2 == 0, d0, -d0)
    out["sin_arrival"] = d_end * sin_at(ray, prof.c(ztc))
    out["p"] = p
    return out


# --- the eigenray solver -------------------------------------------------------------------------------------------

def _grid_brackets(prof: LayeredProfile, zs: float, zt: np.ndarray, rng: np.ndarray, families, grid=ANGLE_GRID,
                   zt_direct: np.ndarray | None = None):
    """(index of point, family index, lower angle, upper angle) of every sign change of x - range on the fan."""
    c_s = float(prof.c(zs))
    ray = make_ray(grid, c_s)
    p = ray[0]
    top, bot, top_turn, bot_turn = channel(prof, ray, zs, grid)
    zsv = np.full(p.shape, zs)
    xs_top = leg_terms(prof, ray, top, zsv, turn1=top_turn)[0]
    xs_bot = leg_terms(prof, ray, zsv, bot, turn2=bot_turn)[0]
    whole = xs_top + xs_bot
    # cumulative x from the channel's top to each knot (clipped to the channel)
    nodes = np.stack([leg_terms(prof, ray, top, np.clip(np.full(p.shape, dk), top, bot), turn1=top_turn,
                                turn2=bot_turn & (dk >= bot))[0] for dk in prof.depth], axis=1)
    ray_row = (p[None, :], ray[1][None, :], c_s)
    out = []
    zt_direct = zt if zt_direct is None else zt_direct

    def from_top(z):
        li = prof.layer_index(z[:, 0])
        start = np.clip(prof.depth[li][:, None], top[None, :], bot[None, :])
        ztc = np.clip(z, top[None, :], bot[None, :])
        end = np.maximum(ztc, start)
        part = layer_x(ray_row, start, end, prof.c(start), prof.c(end), top_turn[None, :] & (start == top[None, :]),
                       bot_turn[None, :] & (end >= bot[None, :]))
        return nodes[:, li].T + part, (z >= top[None, :] - 1e-9) & (z <= bot[None, :] + 1e-9)

    for lo_i in range(0, len(zt), 512):
        r = rng[lo_i:lo_i + 512, None]
        z_all = zt[lo_i:lo_i + 512, None]
        z_dir = zt_direct[lo_i:lo_i + 512, None]
        g_all, in_all = from_top(z_all)                                       # x from the top to zt
        moved = bool(np.any(z_dir != z_all))
        g_dir, in_dir = from_top(z_dir) if moved else (g_all, in_all)
        for f, (d0, m) in enumerate(families):
            z, g_zt, inside = (z_dir, g_dir, in_dir) if m == 0 else (z_all, g_all, in_all)
            n_top, n_bot, last_top = _contacts(d0, m)
            if m == 0:
                x = (xs_top[None, :] - g_zt) if d0 < 0 else (g_zt - xs_top[None, :])
                ok = inside & ((z <= zs) if d0 < 0 else (z >= zs))
            else:
                first = xs_top if d0 < 0 else xs_bot
                last = g_zt if last_top else (whole[None, :] - g_zt)
                x = first[None, :] + (m - 1) * whole[None, :] + last
                ok = inside
            f_val = x - r
            pos = f_val > 0.0
            # x is continuous across the angle at which the ray turns exactly at zt (zt clipped to the channel), so a
            # cell with ONE end in the family is kept: its root is checked after it is closed. Before, roots between
            # that angle and the first fan angle beyond it were lost (a gap of metres in range near the turning depth).
            change = (ok[:, :-1] | ok[:, 1:]) & (pos[:, :-1] != pos[:, 1:])
            i_pt, j = np.nonzero(change)
            if len(i_pt):
                out.append(np.column_stack([i_pt + lo_i, np.full(len(i_pt), f), grid[j], grid[j + 1]]))
    return np.concatenate(out) if out else np.zeros((0, 4))


def _illinois(fun, lo, hi, f_lo, f_hi, tol: float, iterations: int = 60):
    """Roots of fun (vectorised) in [lo, hi] with f_lo, f_hi of opposite signs: regula falsi, Illinois variant, with a
    bisection step whenever the secant point would leave the bracket; stops when |f| < tol everywhere."""
    side = np.zeros(lo.shape, dtype=int)
    x = 0.5 * (lo + hi)
    for _ in range(iterations):
        den = f_hi - f_lo
        x = np.where(den != 0.0, (lo * f_hi - hi * f_lo) / np.where(den != 0.0, den, 1.0), 0.5 * (lo + hi))
        bad = ~((x > np.minimum(lo, hi)) & (x < np.maximum(lo, hi)))
        x = np.where(bad, 0.5 * (lo + hi), x)
        fx = fun(x)
        if np.all(np.abs(fx) < tol):
            break
        left = np.sign(fx) == np.sign(f_lo)
        lo, f_lo = np.where(left, x, lo), np.where(left, fx, f_lo)
        hi, f_hi = np.where(left, hi, x), np.where(left, f_hi, fx)
        # Illinois: halve the stale end's value when the same end is kept twice
        f_hi = np.where(left & (side == 1), 0.5 * f_hi, f_hi)
        f_lo = np.where(~left & (side == -1), 0.5 * f_lo, f_lo)
        side = np.where(left, 1, -1)
    return x


def solve(prof: LayeredProfile, zs: float, zt, horizontal_range, max_order: int, max_turns: int = 2,
          caustic_clip: float = 10.0, absorption=None, tol: float = 1e-11, frequency: float | None = None):
    """Eigenrays from depth zs to field points at depths zt [S] and horizontal ranges R [S]: a dict of flat arrays
    over the rays found (`point`, launch angle `a` signed + down, `t`, `l`, `x`, `amplitude` (real, spreading only),
    `sin_arrival`, `n_surface`, `n_bottom`, `turns`, `n_caustic`, `caustic`, `kmah` (0/1), `p`, and `att` (dB) with
    `absorption`), with at most `max_order` surface + bottom bounces and `max_turns` turning points. When `frequency`
    (> 0 Hz) is given in non-isovelocity water, coalescing fold/cusp caustics are regularised at that frequency before
    applying `caustic_clip`. Points are taken as given: the caller keeps them inside the water."""
    zt = np.asarray(zt, dtype=float).ravel()
    rng = np.maximum(np.asarray(horizontal_range, dtype=float).ravel(), 1e-6)
    # A point at the source's own depth: on the family that touches no channel end (m = 0) its distance is 0 for every
    # angle but the horizontal one (isovelocity water), so for that family alone it is moved 1 um off the source's
    # depth (PHYSICS_NOTES 47.3); the families with contacts take it where it is.
    zt_direct = np.where(np.abs(zt - zs) < 1e-6, zs + 1e-6 if zs + 1e-6 <= prof.bottom else zs - 1e-6, zt)
    families = [(d0, m) for m in range(0, max_order + max_turns + 1) for d0 in (-1, 1)]
    br = _grid_brackets(prof, zs, zt, rng, families, zt_direct=zt_direct)
    if len(br) == 0:
        return None
    pt = br[:, 0].astype(int)
    fam = np.asarray(families)[br[:, 1].astype(int)]
    d0, m = fam[:, 0], fam[:, 1]
    lo, hi = br[:, 2], br[:, 3]
    zt_root = np.where(m == 0, zt_direct[pt], zt[pt])

    def f(a):
        return family_terms(prof, zs, a, d0, m, zt_root)["x"] - rng[pt]

    a = _illinois(f, lo.copy(), hi.copy(), f(lo), f(hi), tol=tol * np.maximum(1.0, rng[pt]))
    ft = family_terms(prof, zs, a, d0, m, zt_root, absorption)
    # A path that turns within 1 um of the source's depth is the horizontal launch, where the turning depth is lost to
    # rounding: a copy of the real turning path found at a ~ 1e-13 rad (seen 9e-8 s after it). Dropped.
    ray_r = make_ray(a, float(prof.c(zs)))
    top_r, bot_r, tt_r, bt_r = channel(prof, ray_r, zs, a)
    n_top_r, n_bot_r, _ = _contacts(d0, m)
    degenerate = ((n_top_r > 0) & tt_r & (zs - top_r < 1e-6)) | ((n_bot_r > 0) & bt_r & (bot_r - zs < 1e-6))
    keep = ft["valid"] & ~degenerate & (np.abs(ft["x"] - rng[pt]) < 1e-6 * np.maximum(1.0, rng[pt])) \
        & (ft["n_surface"] + ft["n_bottom"] <= max_order) & (ft["turns"] <= max_turns)
    # dX/da on the closed form, central where both sides stay in the family
    h = np.clip(1e-4 * a, 1e-11, 1e-6)
    h = np.minimum(h, 0.25 * np.minimum(a, 0.5 * np.pi - a))
    xp = family_terms(prof, zs, a + h, d0, m, zt_root)
    xm = family_terms(prof, zs, a - h, d0, m, zt_root)
    deriv = np.where(xp["valid"] & xm["valid"], (xp["x"] - xm["x"]) / (2.0 * h),
                     np.where(xp["valid"], (xp["x"] - ft["x"]) / h, (ft["x"] - xm["x"]) / h))
    c_s, c_r = float(prof.c(zs)), prof.c(zt_root)
    freq = 0.0 if frequency is None else float(frequency)
    wave_caustics = (freq > 0.0) and (not prof.isovelocity)
    signed_a = d0 * a
    # tube width J = dX/d(signed a) sin(arrival), with the mirror flip of each boundary reflection undone: negative on
    # every caustic-free path (isovelocity: always). A turning point is no flip: X and the arrival sine change sign
    # together there (phase 2: phase 1 undid turning points too, which marked every path that turns in a constant
    # gradient, where no caustic forms, as having passed one; Bellhop put no phase on those arrivals,
    # tests/python/test_refraction_limits.py)
    j_tube = deriv * d0 * ft["sin_arrival"] * np.where((ft["n_surface"] + ft["n_bottom"]) % 2 == 0, 1.0, -1.0)
    kmah = (j_tube > 0.0).astype(int)
    turns = ft["turns"]
    post_caustic = np.where(turns % 2 == 1, j_tube > 0.0, j_tube < 0.0).astype(int)
    n_caustic = np.where(turns > 0, (turns - 1) + post_caustic, 0)
    q_go = np.abs(deriv) * np.abs(ft["sin_arrival"])
    denom = rng[pt] * q_go
    intensity = np.where(denom > 0.0, (c_r / c_s) * np.cos(a) / np.where(denom > 0.0, denom, 1.0), np.inf)
    slant = np.hypot(rng[pt], zt_root - zs)
    cap = (caustic_clip / slant) ** 2
    caustic = np.zeros(len(a), dtype=bool) if wave_caustics else (intensity > cap)
    amp = np.sqrt(intensity) if wave_caustics else np.sqrt(np.minimum(intensity, cap))
    out = {"point": pt, "a": signed_a, "t": ft["t"], "l": ft["l"], "x": ft["x"], "amplitude": amp,
           "sin_arrival": ft["sin_arrival"], "n_surface": ft["n_surface"], "n_bottom": ft["n_bottom"],
           "turns": turns, "n_caustic": n_caustic, "caustic": caustic, "kmah": kmah, "p": ft["p"],
           "family_d0": d0, "family_m": m}
    if absorption is not None:
        out["att"] = ft["att"]
    out = {k: v[keep] for k, v in out.items()}
    # one root found in two neighbouring cells (a root on a fan angle): drop the copy
    order = np.lexsort((out["t"], out["n_bottom"], out["n_surface"], out["turns"], out["point"]))
    out = {k: v[order] for k, v in out.items()}
    same = np.zeros(len(order), dtype=bool)
    if len(order) > 1:
        same[1:] = ((out["point"][1:] == out["point"][:-1]) & (out["n_surface"][1:] == out["n_surface"][:-1])
                    & (out["n_bottom"][1:] == out["n_bottom"][:-1]) & (out["turns"][1:] == out["turns"][:-1])
                    & (np.sign(out["sin_arrival"][1:]) == np.sign(out["sin_arrival"][:-1]))
                    & (np.abs(out["t"][1:] - out["t"][:-1]) < 1e-11)
                    & (np.abs(out["a"][1:] - out["a"][:-1]) < 1e-7))
    out = {k: v[~same] for k, v in out.items()}
    if wave_caustics and len(out["point"]) > 0:
        kept_abs_a = a[keep][order][~same]
        kept_q_go = q_go[keep][order][~same]
        omega = 2.0 * _PI * freq
        c_surf = float(prof.c(0.0))
        c_bot = float(prof.c(prof.bottom))
        g_s = abs(float(prof.gradient[int(prof.layer_index(zs))]))
        pts_out = out["point"]
        a_out = out["a"]
        t_out = out["t"]
        amp_out = out["amplitude"]
        sin_out = out["sin_arrival"]
        ns_out = out["n_surface"]
        nb_out = out["n_bottom"]
        nc_out = out["n_caustic"]
        caust_out = out["caustic"]
        p_out = out["p"]
        fm_out = out["family_m"]
        n_out = len(pts_out)
        in_multiplet = np.zeros(n_out, dtype=bool)
        p0 = 0
        while p0 < n_out:
            pt_id = int(pts_out[p0])
            p1 = p0 + 1
            while p1 < n_out and int(pts_out[p1]) == pt_id:
                p1 += 1
            visited = [False] * (p1 - p0)
            for i in range(p0, p1):
                if visited[i - p0]:
                    continue
                ns_i, nb_i = int(ns_out[i]), int(nb_out[i])
                idx = []
                for k in range(i, p1):
                    if (not visited[k - p0]) and int(ns_out[k]) == ns_i and int(nb_out[k]) == nb_i:
                        visited[k - p0] = True
                        idx.append(k)
                if len(idx) >= 2:
                    idx.sort(key=lambda u: float(a_out[u]))
                    j = 0
                    while j < len(idx):
                        if j + 2 < len(idx):
                            i0, i1, i2 = idx[j], idx[j + 1], idx[j + 2]
                            nc0, nc1, nc2 = int(nc_out[i0]), int(nc_out[i1]), int(nc_out[i2])
                            if nc0 == nc2 and abs(nc1 - nc0) == 1 and abs(float(a_out[i2]) - float(a_out[i0])) < 0.35:
                                dphi = omega * abs(float(t_out[i1]) - 0.5 * (float(t_out[i0]) + float(t_out[i2])))
                                if (math.isfinite(float(amp_out[i0])) and math.isfinite(float(amp_out[i1]))
                                        and math.isfinite(float(amp_out[i2])) and dphi > 0.0):
                                    s = _catastrophe_scale(dphi, _PHI_A3)
                                    amp_out[i0] *= s
                                    amp_out[i1] *= s
                                    amp_out[i2] *= s
                                    in_multiplet[i0] = in_multiplet[i1] = in_multiplet[i2] = True
                                    if dphi <= _PHI_A3:
                                        caust_out[i0] = caust_out[i1] = caust_out[i2] = True
                                    j += 3
                                    continue
                        if j + 1 < len(idx):
                            i0, i1 = idx[j], idx[j + 1]
                            nc0, nc1 = int(nc_out[i0]), int(nc_out[i1])
                            sr0, sr1 = float(sin_out[i0]), float(sin_out[i1])
                            same_dir = (sr0 * sr1 >= 0.0) or (max(abs(sr0), abs(sr1)) < 0.2)
                            if abs(nc1 - nc0) == 1 and abs(float(a_out[i1]) - float(a_out[i0])) < 0.35 and same_dir:
                                dphi = omega * abs(float(t_out[i1]) - float(t_out[i0]))
                                xi = math.pow(0.75 * dphi, 2.0 / 3.0)
                                if math.isfinite(float(amp_out[i0])) and math.isfinite(float(amp_out[i1])) and xi > 0.0:
                                    s = _catastrophe_scale(xi, _XI_A2)
                                    amp_out[i0] *= s
                                    amp_out[i1] *= s
                                    in_multiplet[i0] = in_multiplet[i1] = True
                                    if xi <= _XI_A2:
                                        caust_out[i0] = caust_out[i1] = True
                                    j += 2
                                    continue
                        j += 1
            rk = float(rng[pt_id])
            for k in range(p0, p1):
                zt_k = float(zt_direct[pt_id] if int(fm_out[k]) == 0 else zt[pt_id])
                if (not in_multiplet[k]) and (int(ns_out[k]) + int(nb_out[k]) > 0):
                    g_r = abs(float(prof.gradient[int(prof.layer_index(zt_k))]))
                    g_loc = max(g_s, g_r)
                    if g_loc > 0.0:
                        sin_airy = math.pow(4.0 * g_loc / omega, 1.0 / 3.0)
                        sin_ak = math.sin(float(kept_abs_a[k]))
                        sin_rk = abs(float(sin_out[k]))
                        if sin_ak < sin_airy and sin_rk < sin_airy:
                            pk = float(p_out[k])
                            gb_s = math.sqrt(max(1.0 - (pk * c_surf) * (pk * c_surf), 0.0)) if int(ns_out[k]) > 0 else 0.0
                            gb_b = math.sqrt(max(1.0 - (pk * c_bot) * (pk * c_bot), 0.0)) if int(nb_out[k]) > 0 else 0.0
                            gamma_bnd = max(gb_s, gb_b)
                            if gamma_bnd > sin_airy:
                                q_pearcey = _PEARCEY_FLOOR * c_s / math.sqrt(4.0 * omega * g_loc * gamma_bnd)
                                q_gk = float(kept_q_go[k])
                                q_max = max(q_gk, q_pearcey)
                                rq = min(q_gk, q_pearcey) / q_max
                                rq2 = rq * rq
                                q_eff = q_max * math.pow(1.0 + rq2 * rq2, 0.25)
                                cr_k = float(prof.c(zt_k))
                                amp_out[k] = math.sqrt((cr_k / c_s) * math.cos(float(kept_abs_a[k])) / (rk * q_eff))
                                if q_gk <= q_pearcey:
                                    caust_out[k] = True
                slant_k = math.hypot(rk, zt_k - zs)
                cap_amp = caustic_clip / slant_k
                if not (float(amp_out[k]) <= cap_amp):
                    amp_out[k] = cap_amp
                    caust_out[k] = True
            p0 = p1
    return out


def ray_points(prof: LayeredProfile, zs: float, a, d0, m, zt, horizontal_range, n: int = 24):
    """[R, n + 1, 2] (horizontal distance from the source, depth) along each eigenray (launch magnitude a, family
    (d0, m), end depth zt, range R), at n + 1 evenly spaced horizontal distances from 0 to R: the depth at each by
    bisection on the closed form of the leg it lies in (vectorised over rays and samples). The chord between
    neighbouring samples is within (R / n)^2 / (8 rho) of the arc, rho = c / (p |g|) >= c / |g|: 2.3 mm for R = 300 m,
    n = 24, |g| = 1 / s. For walking a curved path through occluders."""
    return _track(prof, zs, a, d0, m, zt, horizontal_range, n)[0]


def caustic_passages(prof: LayeredProfile, zs: float, a, d0, m, zt, k: int = 16, rel_step: float = 1e-5):
    """The number of caustics each eigenray (launch magnitude a, family (d0, m), end depth zt) passes on its way
    (sonar-1b94; D-343's first fault). Along the path, the tube of the partial path (the same family cut at an earlier
    contact count m' and a depth z on its leg), J = dX/da sin(arrival) d0 with each boundary reflection's mirror flip
    undone (the expression `solve` evaluates at the end), is negative leaving the source and changes sign at each
    caustic. It is evaluated at k interior depths of every leg, in the order the ray travels them (closed form: no
    bisection), with dX/da by a central difference on a (1 +- rel_step); a sample where a +- h falls outside the family
    is skipped. Before, only the sign at the end was used (0 or 1 passages: an even number was not seen, and the 3-turn
    path in D-343's channel had the wrong sign). Ours."""
    a = np.asarray(a, dtype=float).ravel()
    d0 = np.asarray(d0, dtype=float).ravel()
    m = np.asarray(m).ravel().astype(int)
    zt = np.asarray(zt, dtype=float).ravel()
    n = len(a)
    if n == 0:
        return np.zeros(0, dtype=int)
    c_s = float(prof.c(zs))
    top, bot, _, _ = channel(prof, make_ray(a, c_s), zs, a)
    up = d0 < 0
    legs = int(m.max()) + 1
    frac = (np.arange(k) + 0.5) / k
    # samples [n, legs, k]: leg 0 from the source to the first contact (or to zt), leg i from contact i to the next
    leg = np.arange(legs)[None, :]
    is_top = up[:, None] ^ (leg % 2 == 0)                        # contact `leg` (1-based) is the channel's top
    start = np.where(leg == 0, zs, np.where(is_top, top[:, None], bot[:, None]))
    first_end = np.where(up, top, bot)[:, None]
    nxt = np.where(leg == 0, first_end, np.where(is_top, bot[:, None], top[:, None]))
    end = np.where(leg == m[:, None], zt[:, None], nxt)
    z = start[..., None] + frac[None, None, :] * (end - start)[..., None]
    shape = z.shape
    rep = lambda v: np.broadcast_to(np.asarray(v)[:, None, None], shape).ravel()      # noqa: E731
    am, dm, zz = rep(a), rep(d0), z.ravel()
    mm = np.broadcast_to(leg[..., None], shape).ravel()
    active = (np.broadcast_to(leg[..., None], shape) <= m[:, None, None]).ravel()
    h = np.minimum(np.maximum(rel_step * am, 1e-9), 0.25 * np.minimum(am, 0.5 * np.pi - am))
    ft = family_terms(prof, zs, am, dm, mm, zz)
    xp = family_terms(prof, zs, am + h, dm, mm, zz)
    xm = family_terms(prof, zs, am - h, dm, mm, zz)
    ok = active & ft["valid"] & xp["valid"] & xm["valid"]
    deriv = (xp["x"] - xm["x"]) / (2.0 * h)
    flip = np.where((ft["n_surface"] + ft["n_bottom"]) % 2 == 0, 1.0, -1.0)
    jt = (deriv * dm * ft["sin_arrival"] * flip).reshape(n, legs * k)
    ok = (ok & (jt.ravel() != 0.0) & np.isfinite(jt.ravel())).reshape(n, legs * k)
    count = np.zeros(n, dtype=int)
    prev = -np.ones(n)
    for col in range(legs * k):
        v = np.sign(jt[:, col])
        flipped = ok[:, col] & (v != prev)
        count += flipped
        prev = np.where(ok[:, col], v, prev)
    return count


def _track(prof: LayeredProfile, zs: float, a, d0, m, zt, horizontal_range, n: int = 24, free: bool = False):
    """(points [R, n + 1, 2], contacts passed [R, n + 1], boundary reflections passed [R, n + 1]) of `ray_points`;
    `free`: the ray's own track to the distance R (no end depth imposed; m should exceed the contacts it makes)."""
    a, d0, zt, rr = (np.asarray(v, dtype=float).ravel() for v in (a, d0, zt, horizontal_range))
    m = np.asarray(m).ravel().astype(int)
    c_s = float(prof.c(zs))
    ray = make_ray(a, c_s)
    top, bot, top_turn, bot_turn = channel(prof, ray, zs, a)
    zsv = np.full(a.shape, zs)
    xs_top = leg_terms(prof, ray, top, zsv, turn1=top_turn)[0]
    xs_bot = leg_terms(prof, ray, zsv, bot, turn2=bot_turn)[0]
    whole = xs_top + xs_bot
    up = d0 < 0
    first = np.where(m == 0, rr, np.where(up, xs_top, xs_bot))
    frac = np.linspace(0.0, 1.0, n + 1)
    r = rr[:, None] * frac[None, :]                                          # [R, n+1]
    j = np.where(r <= first[:, None], 0,
                 1 + np.floor((r - first[:, None]) / np.maximum(whole[:, None], 1e-300)).astype(int))
    j = np.minimum(j, m[:, None])
    offset = np.where(j == 0, r, r - first[:, None] - (j - 1) * whole[:, None])

    def contact(k):                                                          # depth of contact k (1-based)
        is_top = up[:, None] ^ (k % 2 == 0)
        return np.where(is_top, top[:, None], bot[:, None])

    z_a = np.where(j == 0, zs, contact(np.maximum(j, 1)))
    z_b = np.where(j == m[:, None], zt[:, None], contact(j + 1))
    ray2 = (ray[0][:, None] * np.ones_like(r), ray[1][:, None] * np.ones_like(r), c_s)
    tt, bt = top_turn[:, None] & np.ones(r.shape, dtype=bool), bot_turn[:, None] & np.ones(r.shape, dtype=bool)
    tz, bz = top[:, None] * np.ones_like(r), bot[:, None] * np.ones_like(r)
    lo, hi = np.zeros_like(r), np.ones_like(r)                               # fraction of the way from z_a to z_b
    for _ in range(32):                                                      # 2^-32 of a leg's depth span
        mid = 0.5 * (lo + hi)
        z = z_a + mid * (z_b - z_a)
        z1, z2 = np.minimum(z_a, z), np.maximum(z_a, z)
        x = leg_terms(prof, ray2, z1, z2, turn1=(tt & (z1 == tz)) | (bt & (z1 == bz)),
                      turn2=(tt & (z2 == tz)) | (bt & (z2 == bz)))[0]
        below = x < offset
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    depth = z_a + 0.5 * (lo + hi) * (z_b - z_a)
    depth[:, 0] = zs
    if not free:
        depth[:, -1] = zt
    # boundary reflections among the j contacts passed: contacts alternate top / bottom from the first direction
    n_top = np.where(up[:, None], (j + 1) // 2, j // 2)
    n_bnd = np.where(top_turn[:, None], 0, n_top) + np.where(bot_turn[:, None], 0, j - n_top)
    return np.stack([r, depth], axis=-1), j, n_bnd


# --- the provider --------------------------------------------------------------------------------------------------

class RefractedProvider(EigenrayProvider):
    """The `refracted` tier: curved paths through a depth-only profile (module docstring).

    `profile`: {depth: [...], speed: [...]} (m, m/s), piecewise linear; `sound_speed`: the reference speed that turns a
    delay into an apparent position for the synthesis kernel (the environment's, the speed at the sonar; every delay is
    kept exactly whatever it is). The boundaries and the bounce order are the image-source tier's: `surface_z` (0
    only), `bottom_z`, `surface_coefficient`, `bottom` / `bottom_coefficient` (no default, D-104), `max_order` or its
    energy rule (`arrival_floor_db`, `max_order_cap`), `reflection_phase`, `frequency` (layered bottoms). Walls and
    `bottom_slope` are refused (not carried over in phase 1). `max_turns` caps the turning points of a path;
    `caustic_clip` the amplitude at a caustic (times spherical). `absorption`: {model, water: [T, S, depth, pH],
    frequency} to correct the kernel's absorption to the one integrated along the arc; `temperature_profile`:
    {depth: [...], temperature: [...]} for that integral (else the water's one temperature).
    `engine`: the solver's engine ("cpp" or "numpy", sim/engine.py); the rest is shared."""

    tier = TIER

    def __init__(self, sound_speed: float, profile: dict, surface_z: float | None = 0.0, bottom_z: float | None = None,
                 surface_coefficient: complex = -1.0, bottom_coefficient: complex | None = None,
                 max_order: int | None = None, bottom: dict | None = None, engine: str | None = None,
                 arrival_floor_db: float | None = None, max_order_cap: int | None = None,
                 reflection_phase: str = "exp_plus_iwt", frequency: float | None = None, max_turns: int = 2,
                 caustic_clip: float = 10.0, caustic_correction: bool = True, absorption: dict | None = None,
                 temperature_profile: dict | None = None, walls=None, bottom_slope=None, wall_order=None,
                 bathymetry=None, bathymetry_step: float = 2.0, bathymetry_tolerance: float = 1.0e-3):
        if walls or bottom_slope is not None or wall_order is not None:
            raise ValueError("refracted: walls and bottom_slope are not carried over to curved paths in phase 1 (sonar-xp9i; "
                             "docs/tasks/FLS_REFRACTION.md): use image_source for them, or `bathymetry` (a plane or any "
                             "sim/bathymetry.py bed, sonar-mrjd) for a bed that is not level")
        if surface_z not in (0, 0.0, None):
            raise ValueError("refracted: the surface is z = 0 (the profile starts there)")
        if profile is None or "depth" not in profile or "speed" not in profile:
            raise ValueError("refracted: needs `profile` {depth: [...], speed: [...]} (the environment's `profile`)")
        self.engine = engine
        self.sound_speed = float(sound_speed)
        self.profile = LayeredProfile(profile["depth"], profile["speed"], bottom_z)
        self._profile_spec = {"depth": profile["depth"], "speed": profile["speed"]}
        self.surface_z = None if surface_z is None else 0.0
        self.bottom_z = None if bottom_z is None else float(bottom_z)
        self.max_turns = int(max_turns)
        self.caustic_clip = float(caustic_clip)
        self.caustic_correction = bool(caustic_correction)
        self.reflection_phase = reflection_phase
        # The image-source provider at the speed of the water at the bed holds the boundary descriptions (resolved
        # exactly as that tier resolves them) and works out the bounce order by its energy rule.
        c_bed = float(self.profile.c(self.profile.bottom)) if bottom_z is not None else self.sound_speed
        self._image = ImageSourceProvider(c_bed, surface_z=surface_z, bottom_z=bottom_z, surface_coefficient=surface_coefficient,
                                          bottom_coefficient=bottom_coefficient, max_order=max_order, bottom=bottom,
                                          engine="numpy", arrival_floor_db=arrival_floor_db, max_order_cap=max_order_cap,
                                          reflection_phase=reflection_phase, frequency=frequency)
        self.max_order = self._image.max_order
        self.order_used = self.max_order
        self.frequency = self._image.frequency
        self._absorption = None
        self._absorption_inputs = None
        if absorption is not None:
            from .. import acoustics
            model = absorption.get("model", "francois_garrison")
            water = [float(v) for v in absorption["water"]]
            fc = float(absorption["frequency"])
            mid = 0.5 * (self.profile.depth[:-1] + self.profile.depth[1:])
            temp = (np.interp(mid, temperature_profile["depth"], temperature_profile["temperature"])
                    if temperature_profile is not None else np.full(mid.shape, water[0]))
            per_layer = np.array([float(acoustics.absorption(fc, float(tl), water[1], float(zl), water[3], model))
                                  for tl, zl in zip(temp, mid)])
            kernel = float(acoustics.absorption(fc, water[0], water[1], water[2], water[3], model))
            self._absorption = (per_layer, kernel)
            self._absorption_inputs = (model, water, fc, temperature_profile)
        # A bed that is not level (sonar-mrjd, refraction_bed.py): N x 2-D over each bearing's section. A level bed at the
        # water depth is the flat tier itself (the code above, unchanged).
        self.bed = None
        self.bed_plane = False
        self.bathymetry_step = float(bathymetry_step)
        self.bathymetry_tolerance = float(bathymetry_tolerance)
        self._bed_bounces = True
        self._profiles = {}
        if bathymetry is not None:
            from .bathymetry import make_bathymetry
            if bottom_z is None:
                raise ValueError("refracted: `bathymetry` needs the water depth at the sonar (bottom_z, the environment's)")
            if not (self.bathymetry_step > 0.0 and np.isfinite(self.bathymetry_step)) or not (self.bathymetry_tolerance >= 0.0):
                raise ValueError("refracted: bathymetry_step must be > 0 and bathymetry_tolerance >= 0")
            bed = make_bathymetry(bathymetry)
            level = bed.flat_depth is not None and abs(float(bed.flat_depth) - float(bottom_z)) <= 1e-6
            if not level:
                self.bed = bed
                self.bed_plane = isinstance(bathymetry, dict) and "plane" in bathymetry
        self._warned_clamp = False
        self._recent = []
        self.last = None                     # the solver's output of the last call (for tests and the measurement)

    def speed_at(self, z) -> float:
        return float(self.profile.c(z))

    def _engine_name(self) -> str:
        """'cpp' or 'numpy'. A C++ engine on a module without the tier's bindings raises RefractedEngineUnavailable
        (an EngineUnavailable) rather than run NumPy without a word."""
        name = _engine.resolve(self.engine)
        if name == "cpp" and not hasattr(_engine.core, "sim_refracted_solve"):
            raise RefractedEngineUnavailable(
                f"fidelity 'refracted' on the C++ engine needs sim_refracted_solve, which the extension module "
                f"{_engine._module_file()} lacks (older than the sources): rebuild it, or select engine='numpy'")
        return name

    def _bottom_coefficient(self, grazing):
        img = self._image
        c_bed = img.sound_speed
        if img.bottom is None:
            return np.full(np.shape(grazing), img.bottom_coefficient, dtype=complex)
        if img.layers is not None:
            return layered_reflection(grazing, img.frequency, c_bed, img.layers, **img.bottom, convention=img.reflection_phase)
        return rayleigh_reflection(grazing, c_bed, **img.bottom, convention=img.reflection_phase)

    def _caustic_count(self, sol, zs: float) -> np.ndarray:
        """Cumulative KMAH caustic count of each eigenray (D-366): computed directly in `solve` on both engines."""
        del zs
        return np.asarray(sol["n_caustic"], dtype=int)

    def eigenrays(self, source, points) -> EigenraySet:
        _engine.ran("eigenrays", self._engine_name())
        source = np.asarray(source, dtype=float).reshape(3)
        points = np.atleast_2d(np.asarray(points, dtype=float))
        # The simulator asks for the same (source, points) several times a ping (the pairing, the curved shadows):
        # the last few answers are kept (keyed on the exact numbers).
        key = (source.tobytes(), points.shape, hash(points.tobytes()), self._bed_bounces)
        for k, es, sol in self._recent:
            if k == key:
                self.last = sol
                es.sound_speed = _kernel_speed(self, self.sound_speed)    # sonar-iiql: this ping's record speed
                return es
        es = self._eigenrays(source, points)
        self._recent = (self._recent + [(key, es, self.last)])[-4:]
        return es

    def _eigenrays(self, source, points) -> EigenraySet:
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"refracted: field points [S, 3] (or one point [3]) are needed, not shape {points.shape}")
        if self.bed is not None:
            return self._eigenrays_bed(source, points)
        prof = self.profile
        zs = float(np.clip(source[2], 0.0, prof.bottom))
        zt = points[:, 2]
        outside = (zt < -0.01) | (zt > prof.bottom + 0.01)
        if outside.any() and not self._warned_clamp:
            self._warned_clamp = True
            warnings.warn(f"refracted: {int(outside.sum())} field point(s) lie more than 1 cm outside the water (0 to {prof.bottom:g} m); "
                          "they are moved onto the nearest boundary", RuntimeWarning, stacklevel=2)
        zt = np.clip(zt, 0.0, prof.bottom)
        self._last_zt = zt
        horiz = points[:, :2] - source[:2]
        rng = np.linalg.norm(horiz, axis=1)
        unit = np.divide(horiz, rng[:, None], out=np.tile([1.0, 0.0], (len(points), 1)), where=rng[:, None] > 0)
        order = self._image._order_for(source, points) if len(points) else (self.max_order or 0)
        self.order_used = order
        freq = self.frequency if self.caustic_correction else None
        sol = solve_on(self._engine_name(), prof, zs, zt, rng, order, self.max_turns, self.caustic_clip,
                       None if self._absorption is None else self._absorption[0], frequency=freq) if len(points) else None
        self.last = sol
        s = len(points)
        if sol is None or len(sol["point"]) == 0:
            k = 1
            return EigenraySet(delay=np.zeros((s, k)), amplitude=np.zeros((s, k), dtype=complex),
                               launch=np.zeros((s, k, 3)), arrival=np.zeros((s, k, 3)),
                               n_surface=np.zeros((s, k), dtype=int), n_bottom=np.zeros((s, k), dtype=int),
                               valid=np.zeros((s, k), dtype=bool), sound_speed=_kernel_speed(self, self.sound_speed))
        pt = sol["point"]
        counts = np.bincount(pt, minlength=s)
        k = int(counts.max())
        slot = np.zeros(len(pt), dtype=int)
        # earliest first within a point (pt is sorted by point; order by delay inside)
        by = np.lexsort((sol["t"], pt))
        pt_sorted = pt[by]
        start = np.searchsorted(pt_sorted, pt_sorted, side="left")
        slot[by] = np.arange(len(pt)) - start
        cos_a, sin_a = np.cos(sol["a"]), np.sin(sol["a"])
        sin_r = sol["sin_arrival"]
        cos_r = np.sqrt(np.maximum(1.0 - sin_r ** 2, 0.0))
        amp = sol["amplitude"].astype(complex)
        if self._absorption is not None:
            # the arc's absorption against the kernel's over c * delay (band centre)
            amp *= 10.0 ** (-(sol["att"] - self._absorption[1] * self.sound_speed * sol["t"]) / 20.0)
        sign = 1j if self.reflection_phase == "exp_plus_iwt" else -1j
        caustic_idx = sol["n_caustic"] if self.caustic_correction else sol["kmah"]
        amp *= sign ** (caustic_idx % 4)
        c_surface = float(prof.c(0.0))
        g_surf = np.arccos(np.clip(sol["p"] * c_surface, 0.0, 1.0))
        g_bed = np.arccos(np.clip(sol["p"] * float(prof.c(prof.bottom)), 0.0, 1.0))
        coef = np.asarray(self._image.surface_coefficient, dtype=complex) ** sol["n_surface"]
        nb = sol["n_bottom"]
        if np.any(nb > 0):
            coef = coef * np.where(nb > 0, self._bottom_coefficient(g_bed) ** nb, 1.0)
        amp *= coef
        out = EigenraySet(delay=np.zeros((s, k)), amplitude=np.zeros((s, k), dtype=complex),
                          launch=np.zeros((s, k, 3)), arrival=np.zeros((s, k, 3)),
                          n_surface=np.zeros((s, k), dtype=int), n_bottom=np.zeros((s, k), dtype=int),
                          valid=np.zeros((s, k), dtype=bool), sound_speed=_kernel_speed(self, self.sound_speed))
        out.delay[pt, slot] = sol["t"]
        out.amplitude[pt, slot] = amp
        out.launch[pt, slot, :2] = cos_a[:, None] * unit[pt]
        out.launch[pt, slot, 2] = sin_a
        out.arrival[pt, slot, :2] = cos_r[:, None] * unit[pt]
        out.arrival[pt, slot, 2] = sin_r
        out.n_surface[pt, slot] = sol["n_surface"]
        out.n_bottom[pt, slot] = nb
        out.valid[pt, slot] = True
        # extra per-ray facts, beside the record-free EigenraySet fields (dropped by wrappers that rebuild the set)
        grazing_s = np.full((s, k), np.nan)
        grazing_b = np.full((s, k), np.nan)
        grazing_s[pt, slot] = np.where(sol["n_surface"] > 0, g_surf, np.nan)
        grazing_b[pt, slot] = np.where(nb > 0, g_bed, np.nan)
        out.surface_grazing, out.bottom_grazing = grazing_s, grazing_b
        out.turns = np.zeros((s, k), dtype=int)
        out.turns[pt, slot] = sol["turns"]
        out.n_caustic = np.zeros((s, k), dtype=int)
        out.n_caustic[pt, slot] = caustic_idx
        out.caustic = np.zeros((s, k), dtype=bool)
        out.caustic[pt, slot] = sol["caustic"]
        out.path_length = np.zeros((s, k))
        out.path_length[pt, slot] = sol["l"]
        return out

    # --- a bed that is not level (sonar-mrjd) ---------------------------------------------------------------------

    @contextlib.contextmanager
    def bed_bounces(self, on: bool):
        """Within the block, a bed that is not level gives only the paths that touch no bed (`on=False`): the
        reverberation over relief, which leaves bottom-bounce paths out by default (reverb_relief.py), asks for no
        more, and the bed-bounce paths are the costly ones. No effect on a level bed."""
        before = self._bed_bounces
        self._bed_bounces = bool(on)
        try:
            yield self
        finally:
            self._bed_bounces = before

    def _profile_for(self, deepest: float) -> LayeredProfile:
        """The profile extended to the deepest bed of a call (the last gradient continued, as LayeredProfile does)."""
        key = float(deepest)
        if key not in self._profiles:
            prof = self.profile if key <= self.profile.bottom else None
            if prof is None:
                raw = self._profile_spec
                prof = LayeredProfile(raw["depth"], raw["speed"], key)
            per_layer = None
            if self._absorption_inputs is not None:
                per_layer = self._layer_absorption(prof)
            self._profiles = dict(list(self._profiles.items())[-7:])
            self._profiles[key] = (prof, per_layer)
        return self._profiles[key]

    def _layer_absorption(self, prof: LayeredProfile) -> np.ndarray:
        if prof is self.profile:
            return self._absorption[0]
        from .. import acoustics
        model, water, fc, temperature_profile = self._absorption_inputs
        mid = 0.5 * (prof.depth[:-1] + prof.depth[1:])
        temp = (np.interp(mid, temperature_profile["depth"], temperature_profile["temperature"])
                if temperature_profile is not None else np.full(mid.shape, water[0]))
        return np.array([float(acoustics.absorption(fc, float(tl), water[1], float(zl), water[3], model))
                         for tl, zl in zip(temp, mid)])

    def _bed_setup(self, source, points):
        """(sections, section of each point, range, unit bearing, profile, per-layer absorption, zs, zt) of a call."""
        from . import refraction_bed as rb
        horiz = points[:, :2] - source[:2]
        rng = np.linalg.norm(horiz, axis=1)
        unit = np.divide(horiz, rng[:, None], out=np.tile([1.0, 0.0], (len(points), 1)), where=rng[:, None] > 0)
        az = np.round(np.arctan2(unit[:, 1], unit[:, 0]), 9)
        uniq, inv = np.unique(az, return_inverse=True)
        reach = np.zeros(len(uniq))
        np.maximum.at(reach, inv, rng)
        secs = rb.make_sections(self.bed, source[:2], uniq, reach, self.bed_plane, self.bathymetry_step,
                                self.bathymetry_tolerance)
        deepest = max(float(self.bottom_z), secs.hmax, float(np.max(points[:, 2], initial=0.0)))
        prof, per_layer = self._profile_for(deepest)
        local = secs.depth(inv, rng)
        zs = float(np.clip(source[2], 0.0, min(prof.bottom, float(secs.h[0]) if secs.n else prof.bottom)))
        zt = points[:, 2]
        outside = (zt < -0.01) | (zt > local + 0.01)
        if outside.any() and not self._warned_clamp:
            self._warned_clamp = True
            warnings.warn(f"refracted: {int(outside.sum())} field point(s) lie more than 1 cm outside the water (above "
                          "the surface or below the bed's section); they are moved onto the nearest boundary",
                          RuntimeWarning, stacklevel=3)
        # on the bed itself: 1 um above it, so that the path that ends there is not taken for one that meets the bed
        zt = np.clip(zt, 0.0, local - 1e-6)
        return secs, inv, rng, unit, prof, per_layer, zs, zt

    def _eigenrays_bed(self, source, points) -> EigenraySet:
        from . import refraction_bed as rb
        s = len(points)
        empty = EigenraySet(delay=np.zeros((s, 1)), amplitude=np.zeros((s, 1), dtype=complex),
                            launch=np.zeros((s, 1, 3)), arrival=np.zeros((s, 1, 3)),
                            n_surface=np.zeros((s, 1), dtype=int), n_bottom=np.zeros((s, 1), dtype=int),
                            valid=np.zeros((s, 1), dtype=bool), sound_speed=_kernel_speed(self, self.sound_speed))
        if s == 0:
            self.last = None
            return empty
        secs, sec, rng, unit, prof, per_layer, zs, zt = self._bed_setup(source, points)
        self._last_zt = zt
        order = self._image._order_for(source, points)
        self.order_used = order
        freq = self.frequency if self.caustic_correction else None
        sol = rb.solve_bed(self._engine_name(), prof, zs, zt, rng, sec, secs, order, self.max_turns, self.caustic_clip,
                           per_layer, frequency=freq, bed_bounces=self._bed_bounces,
                           relief_fan=not self.bed_plane)
        if sol is not None:
            sol["_bed"] = (secs, prof, zs, zt, rng)
        self.last = sol
        if sol is None or len(sol["point"]) == 0:
            return empty
        pt = sol["point"]
        k = int(np.bincount(pt, minlength=s).max())
        slot = np.zeros(len(pt), dtype=int)
        by = np.lexsort((sol["t"], pt))
        pt_sorted = pt[by]
        start = np.searchsorted(pt_sorted, pt_sorted, side="left")
        slot[by] = np.arange(len(pt)) - start
        cos_a, sin_a = np.cos(sol["a"]), np.sin(sol["a"])
        sin_r = sol["sin_arrival"]
        cos_r = np.sqrt(np.maximum(1.0 - sin_r ** 2, 0.0))
        amp = sol["amplitude"].astype(complex)
        if self._absorption is not None:
            amp *= 10.0 ** (-(sol["att"] - self._absorption[1] * self.sound_speed * sol["t"]) / 20.0)
        sign = 1j if self.reflection_phase == "exp_plus_iwt" else -1j
        caustic_idx = sol["n_caustic"] if self.caustic_correction else sol["kmah"]
        amp *= sign ** (caustic_idx % 4)
        c_surface = float(prof.c(0.0))
        p_surf = np.where(np.isnan(sol["p_surface"]), sol["p"], sol["p_surface"])
        g_surf = np.arccos(np.clip(p_surf * c_surface, 0.0, 1.0))
        coef = np.asarray(self._image.surface_coefficient, dtype=complex) ** sol["n_surface"]
        nb = sol["n_bottom"]
        bg = sol["bed_grazing"]
        if np.any(nb > 0):
            for col in range(bg.shape[1]):
                use = col < nb
                if use.any():
                    gcol = np.where(use, bg[:, col], 0.5 * np.pi)
                    coef = coef * np.where(use, self._bottom_coefficient(np.clip(gcol, 0.0, 0.5 * np.pi)), 1.0)
        amp *= coef
        out = EigenraySet(delay=np.zeros((s, k)), amplitude=np.zeros((s, k), dtype=complex),
                          launch=np.zeros((s, k, 3)), arrival=np.zeros((s, k, 3)),
                          n_surface=np.zeros((s, k), dtype=int), n_bottom=np.zeros((s, k), dtype=int),
                          valid=np.zeros((s, k), dtype=bool), sound_speed=_kernel_speed(self, self.sound_speed))
        out.delay[pt, slot] = sol["t"]
        out.amplitude[pt, slot] = amp
        out.launch[pt, slot, :2] = cos_a[:, None] * unit[pt]
        out.launch[pt, slot, 2] = sin_a
        out.arrival[pt, slot, :2] = cos_r[:, None] * unit[pt]
        out.arrival[pt, slot, 2] = sin_r
        out.n_surface[pt, slot] = sol["n_surface"]
        out.n_bottom[pt, slot] = nb
        out.valid[pt, slot] = True
        grazing_s = np.full((s, k), np.nan)
        grazing_b = np.full((s, k), np.nan)
        grazing_s[pt, slot] = np.where(sol["n_surface"] > 0, g_surf, np.nan)
        # the first bed contact's local grazing angle (each contact's own enters the coefficient above)
        first_bed = bg[:, 0] if bg.shape[1] else np.full(len(pt), np.nan)
        grazing_b[pt, slot] = np.where(nb > 0, first_bed, np.nan)
        out.surface_grazing, out.bottom_grazing = grazing_s, grazing_b
        out.turns = np.zeros((s, k), dtype=int)
        out.turns[pt, slot] = sol["turns"]
        out.n_caustic = np.zeros((s, k), dtype=int)
        out.n_caustic[pt, slot] = caustic_idx
        out.caustic = np.zeros((s, k), dtype=bool)
        out.caustic[pt, slot] = sol["caustic"]
        out.path_length = np.zeros((s, k))
        out.path_length[pt, slot] = sol["l"]
        return out

    def bed_ray_points(self, sol, rows=None, n: int = 16) -> np.ndarray:
        """[R, n + 1, 2] (horizontal distance, depth) along rows `rows` (all: None) of a solution over a bed that is not
        level (`self.last` of the same call), over each ray's own section (refraction_bed.ray_points)."""
        from . import refraction_bed as rb
        secs, prof, zs, zt, rng = sol["_bed"]
        rows = np.arange(len(sol["point"])) if rows is None else np.asarray(rows)
        pt = sol["point"][rows]
        return rb.ray_points(prof, zs, np.abs(sol["a"][rows]), sol["family_d0"][rows], sol["family_m"][rows], zt[pt],
                             rng[pt], sol["sec"][rows], secs, n)

    def earliest_paths(self, source, points, n: int = 16):
        """[S, n + 1, 3] points along the earliest eigenray to each field point (None rows: NaN, no path), for walking
        a curved path through occluders; and [S] bool, whether a path exists."""
        source = np.asarray(source, dtype=float).reshape(3)
        points = np.atleast_2d(np.asarray(points, dtype=float))
        es = self.eigenrays(source, points)
        sol = self.last
        s = len(points)
        out = np.full((s, n + 1, 3), np.nan)
        have = np.zeros(s, dtype=bool)
        if sol is None or len(sol["point"]) == 0:
            return out, have
        first = np.zeros(s, dtype=int) - 1
        best = np.full(s, np.inf)
        for i, (pt, t) in enumerate(zip(sol["point"], sol["t"])):
            if t < best[pt]:
                best[pt], first[pt] = t, i
        rows = np.flatnonzero(first >= 0)
        idx = first[rows]
        prof = self.profile
        zs = float(np.clip(source[2], 0.0, prof.bottom))
        zt = np.clip(points[rows, 2], 0.0, prof.bottom)
        horiz = points[rows, :2] - source[:2]
        rng = np.linalg.norm(horiz, axis=1)
        unit = np.divide(horiz, rng[:, None], out=np.tile([1.0, 0.0], (len(rows), 1)), where=rng[:, None] > 0)
        if "_bed" in sol:
            rz = self.bed_ray_points(sol, idx, n)
        else:
            rz = ray_points_on(self._engine_name(), prof, zs, np.abs(sol["a"][idx]), sol["family_d0"][idx],
                               sol["family_m"][idx], zt, rng, n)
        out[rows, :, :2] = source[:2] + rz[..., 0:1] * unit[:, None, :]
        out[rows, :, 2] = rz[..., 1]
        out[rows, 0] = source
        out[rows, -1] = points[rows]
        have[rows] = True
        del es
        return out, have

    def apparent_sensor(self, source, points) -> np.ndarray:
        """[S, 3] where a straight-line model must put the sensor for each field point to see it as the curved path does:
        back along the earliest eigenray's arrival direction at the point, at the travel-time distance c * delay. The
        scene's per-ping models (aspect-dependent targets, mesh targets, seabed scattering laws) take their incidence
        directions from it (Scene.evaluate `apparent_sensor`). In isovelocity water it is the sensor itself (to
        rounding); where no path reaches a point, the sensor itself (today's straight line)."""
        source = np.asarray(source, dtype=float).reshape(3)
        points = np.atleast_2d(np.asarray(points, dtype=float))
        es = self.eigenrays(source, points)
        d = np.where(es.valid, es.delay, np.inf)
        k = np.argmin(d, axis=1)
        rows = np.arange(len(points))
        have = es.valid[rows, k]
        arrival = es.arrival[rows, k]
        out = points - (self.sound_speed * es.delay[rows, k])[:, None] * arrival
        return np.where(have[:, None], out, source[None, :])
