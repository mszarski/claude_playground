"""Rays and eigenrays through a layered sound-speed profile: our own compact, range-independent calculation.

The profile is piecewise linear in depth, so in every layer a ray is an arc of a circle and everything is closed form.
z is depth (down positive), theta the grazing angle, s = sin(theta) signed (positive: going down), p = cos(theta) / c the
Snell constant of the ray, g = dc/dz of the layer. From Snell's law, d(cos theta) = p g dz and dz = tan(theta) dr:

    ds/dr = -p g            s is linear in range inside a layer, through a turning point (s = 0) as well
    c = sqrt(1 - s^2) / p   which gives the depth, z = z_1 + (c - c_1) / g
    dt = dr / (c cos theta) = p dr / (1 - s^2) = -ds / (g (1 - s^2))
    t_b - t_a = (atanh(s_a) - atanh(s_b)) / g

(g = 0: a straight segment.) A ray is stepped from layer boundary to layer boundary with these, mirrored at the surface
and at the bottom, each reflection counted. Nothing is integrated numerically.

Eigenrays between a source and a receiver are found by shooting a fan of launch angles, bracketing the receiver's depth
at the receiver's range between neighbouring rays with the same reflection history, and closing the bracket by
bisection on the launch angle. Their amplitude is geometric: the power leaving the source in the solid angle
cos(theta_0) d theta_0 d phi crosses, at range r, the area r d phi |dz / d theta_0| d theta_0 cos(theta_r), so

    I(r) / I(1 m) = cos(theta_0) / (r |dz / d theta_0| cos(theta_r)),     p^2 ~ rho c I

(isovelocity: z = r tan(theta_0) gives 1 / R^2). At a caustic dz / d theta_0 -> 0 and geometric acoustics fails: the
amplitude is clipped at `caustic_clip` times the spherical value and the eigenray is marked; the -pi/2 phase of a
caustic is not applied. Surface reflections multiply by `surface_coefficient` (-1), bottom ones by the Rayleigh
coefficient of the given half-space at the ray's grazing angle there (a fluid, or an elastic solid such as rock).

This is the core's own code (no Bellhop source was read or copied; Bellhop is run as a separate program in the tests,
as an oracle for the delays). `ray_depth` here answers the same question as `elevation.ray_depth` (which steps by
Snell's law in small steps) exactly; a test holds the two together.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Profile:
    """c(z), linear between knots, from the surface (z = 0) to `water_depth` (None: no bottom, the last gradient continues)."""

    depth: np.ndarray
    speed: np.ndarray
    water_depth: float | None = None

    def __post_init__(self):
        d, c = np.asarray(self.depth, dtype=float), np.asarray(self.speed, dtype=float)
        if d.ndim != 1 or d.size != c.size or d.size < 1 or np.any(np.diff(d) <= 0.0):
            raise ValueError("profile: depths must increase and be as many as the speeds")
        if d.size == 1:
            d, c = np.array([d[0], d[0] + 1.0]), np.array([c[0], c[0]])
        if d[0] > 0.0:                                   # continued to the surface with the first speed
            d, c = np.concatenate([[0.0], d]), np.concatenate([[c[0]], c])
        bottom = self.water_depth if self.water_depth else max(d[-1], 0.0) + 2.0e4
        if d[-1] < bottom:                               # continued to the bottom with the last gradient
            g = (c[-1] - c[-2]) / (d[-1] - d[-2])
            d, c = np.concatenate([d, [bottom]]), np.concatenate([c, [c[-1] + g * (bottom - d[-1])]])
        elif d[-1] > bottom:
            keep = d < bottom
            d, c = np.concatenate([d[keep], [bottom]]), np.concatenate([c[keep], [np.interp(bottom, d, c)]])
        self.depth, self.speed = d, c
        self.gradient = np.diff(c) / np.diff(d)
        self.bottom = float(bottom)

    def c(self, z):
        return np.interp(z, self.depth, self.speed)

    def layer(self, z: float, down: bool) -> int:
        """Index of the layer a ray at depth z moving down (or up) is in."""
        i = int(np.searchsorted(self.depth, z, side="right" if down else "left")) - 1
        return min(max(i, 0), len(self.gradient) - 1)


@dataclass
class Ray:
    """A ray at the end of `trace`: where it is and how it got there."""

    z: float
    time: float
    s: float                 # sin of the grazing angle there, positive going down
    n_surface: int
    n_bottom: int
    turns: int
    ok: bool = True          # False: it never got there (a horizontal ray in an isovelocity layer)


def trace(profile: Profile, z0: float, launch: float, r_end: float, max_steps: int = 100000, path=None) -> Ray:
    """The ray leaving depth z0 at grazing angle `launch` (rad, positive DOWN), followed to horizontal range `r_end`.
    `path`: a list that receives (r, z, t) at every layer boundary, turning point and reflection."""
    c0 = float(profile.c(z0))
    p = np.cos(launch) / c0
    s = float(np.sin(launch))
    z, r, t = float(z0), 0.0, 0.0
    ns = nb = turns = 0
    d, c, g_all = profile.depth, profile.speed, profile.gradient
    if s == 0.0:                                         # horizontal: it bends towards slower water
        gi = g_all[profile.layer(z, True)]
        if gi == 0.0:
            return Ray(z, float("nan"), 0.0, 0, 0, 0, False)
        s = -1e-12 * np.sign(gi)
    for _ in range(max_steps):
        down = s > 0.0
        i = profile.layer(z, down)
        g, z_lo, z_hi, c_lo, c_hi = g_all[i], d[i], d[i + 1], c[i], c[i + 1]
        reach = True
        if g == 0.0:
            zb = z_hi if down else z_lo
            dr = abs(zb - z) * (p * c_lo) / abs(s)
            if r + dr >= r_end:
                frac = r_end - r
                z_end = z + np.sign(s) * frac * abs(s) / (p * c_lo)
                return Ray(float(z_end), t + frac / (p * c_lo * c_lo), s, ns, nb, turns)
            r, t, z, s_b = r + dr, t + dr / (p * c_lo * c_lo), zb, s
        else:
            # where it leaves the layer: the boundary ahead if it gets there before turning, else the one behind
            if down:
                reach = p * c_hi < 1.0
                s_b = np.sqrt(max(1.0 - (p * c_hi) ** 2, 0.0)) if reach else -np.sqrt(max(1.0 - (p * c_lo) ** 2, 0.0))
                zb = z_hi if reach else z_lo
            else:
                reach = p * c_lo < 1.0
                s_b = -np.sqrt(max(1.0 - (p * c_lo) ** 2, 0.0)) if reach else np.sqrt(max(1.0 - (p * c_hi) ** 2, 0.0))
                zb = z_lo if reach else z_hi
            dr = (s - s_b) / (p * g)
            if r + dr >= r_end:
                s_e = s - p * g * (r_end - r)
                z_end = z_lo + (np.sqrt(max(1.0 - s_e * s_e, 0.0)) / p - c_lo) / g
                if path is not None and s * s_e < 0.0:   # it turned on the way
                    path.append((r + s / (p * g), z_lo + (1.0 / p - c_lo) / g, t + np.arctanh(s) / g))
                return Ray(float(z_end), t + (np.arctanh(s) - np.arctanh(s_e)) / g, float(s_e), ns, nb, turns + int(s * s_e < 0.0))
            if not reach:
                turns += 1
                if path is not None:                     # the turning point itself
                    path.append((r + s / (p * g), z_lo + (1.0 / p - c_lo) / g, t + np.arctanh(s) / g))
            r, t, z = r + dr, t + (np.arctanh(s) - np.arctanh(s_b)) / g, zb
        s = float(s_b)
        if z <= 0.0 and s < 0.0:
            s, ns = -s, ns + 1
        elif z >= profile.bottom and s > 0.0:
            s, nb = -s, nb + 1
        if path is not None:
            path.append((r, z, t))
        if s == 0.0:                                     # grazing a boundary exactly: nudge back into the water
            # turning exactly on a knot inside the water: on in the direction the turn sends it (sonar-winu; before, an
            # upward ray turning on a knot was nudged up again and turned there until max_steps)
            s = 1e-12 if (z <= 0.0 or (0.0 < z < profile.bottom and not down and not reach)) else -1e-12
    return Ray(z, float("nan"), s, ns, nb, turns, False)


def ray_depth(receiver_depth: float, elevation: float, slant_range: float, ssp_depth, ssp_speed, water_depth: float = 0.0,
              sound_speed: float | None = None) -> float:
    """Depth at which an arrival seen at `elevation` (rad, UP positive) at `receiver_depth` started, back along the ray for
    the one-way travel time slant_range / sound_speed (default c(receiver)). A thin call to the chain's own (libs/live
    `ray_depth_arcs`, what `elevation.ray_method: arcs` uses): one implementation. `ray_depth_reference` below is the same
    calculation with this module's Python `trace`, which a test holds it to."""
    from . import _gpusonar as core
    return float(core.ray_depth_arcs(float(receiver_depth), float(elevation), float(slant_range), [float(v) for v in ssp_depth],
                                     [float(v) for v in ssp_speed], float(water_depth or 0.0),
                                     float(sound_speed) if sound_speed is not None else 0.0))


def ray_depth_reference(receiver_depth: float, elevation: float, slant_range: float, ssp_depth, ssp_speed, water_depth: float = 0.0,
                        sound_speed: float | None = None) -> float:
    """`ray_depth` in Python: closed form layer by layer, bisection on range for the travel time."""
    prof = Profile(ssp_depth, ssp_speed, water_depth or None)
    c_ref = float(sound_speed) if (sound_speed is not None and np.isfinite(sound_speed) and sound_speed > 0.0) else float(prof.c(receiver_depth))
    t_want = slant_range / c_ref
    lo, hi = 0.0, slant_range * 1.2 + 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        ray = trace(prof, receiver_depth, -elevation, mid)
        if not ray.ok or ray.time > t_want:
            hi = mid
        else:
            lo = mid
    return trace(prof, receiver_depth, -elevation, 0.5 * (lo + hi)).z


@dataclass
class Eigenray:
    launch: float            # rad at the source, positive down
    arrive: float            # rad at the receiver, positive down (the ray's own direction of travel)
    time: float              # s
    amplitude: complex       # pressure re 1 m from the source (spreading and reflection coefficients; no absorption)
    n_surface: int
    n_bottom: int
    turns: int
    caustic: bool = False    # the spreading was clipped


def _rayleigh(grazing: float, c_water: float, bottom: dict) -> complex:
    from .sim.propagation import rayleigh_reflection
    return complex(rayleigh_reflection(grazing, c_water, float(bottom["speed"]), float(bottom["density"]), float(bottom.get("attenuation", 0.0)),
                                       shear_speed=float(bottom.get("shear_speed", 0.0)), shear_attenuation=float(bottom.get("shear_attenuation", 0.0))))


def eigenrays(profile: Profile, z_source: float, z_receiver: float, range_m: float, max_angle_deg: float = 60.0, n_fan: int = 2401,
              max_bounces: int = 4, surface_coefficient: float = -1.0, bottom: dict | None = None, caustic_clip: float = 10.0) -> list[Eigenray]:
    """Every ray joining a source at depth `z_source` and a receiver at `z_receiver` a horizontal `range_m` apart with at
    most `max_bounces` boundary reflections, earliest first. `bottom`: {speed, density, attenuation} of a fluid half-space,
    with {shear_speed, shear_attenuation} an elastic one (rock; libs/live RayBottom the same)
    (None: bottom-reflected rays are left out, the non-ducting case)."""
    angles = np.radians(np.linspace(-max_angle_deg, max_angle_deg, int(n_fan) | 1))
    angles = angles[np.abs(angles) > 1e-9]
    rays = [trace(profile, z_source, a, range_m) for a in angles]
    c_s, c_r = float(profile.c(z_source)), float(profile.c(z_receiver))
    out = []

    def key(q: Ray):
        return (q.n_surface, q.n_bottom, q.turns, q.s > 0.0)

    def close(a_lo, ray_lo, a_hi, ray_hi, level):
        """Eigenrays with launch angles between two rays of the fan. Where the two have different histories (one has
        reflected or turned and the other not) the interval is halved until its parts have one history each."""
        if not (ray_lo.ok and ray_hi.ok):
            return
        if key(ray_lo) != key(ray_hi):
            if level < 30:
                mid = 0.5 * (a_lo + a_hi)
                ray_mid = trace(profile, z_source, mid, range_m)
                close(a_lo, ray_lo, mid, ray_mid, level + 1)
                close(mid, ray_mid, a_hi, ray_hi, level + 1)
            return
        if (ray_lo.z - z_receiver) * (ray_hi.z - z_receiver) > 0.0:
            return
        if ray_lo.n_surface + ray_lo.n_bottom > max_bounces or (ray_lo.n_bottom and bottom is None):
            return
        lo, hi, f_lo = a_lo, a_hi, ray_lo.z - z_receiver
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            q = trace(profile, z_source, mid, range_m)
            if not q.ok or key(q) != key(ray_lo):
                break
            if (q.z - z_receiver) * f_lo > 0.0:
                lo = mid
            else:
                hi = mid
        launch = 0.5 * (lo + hi)
        q = trace(profile, z_source, launch, range_m)
        if not q.ok or key(q) != key(ray_lo) or abs(q.z - z_receiver) > 0.05:
            return
        # geometric spreading from the two rays that bracket it
        dz_dth = abs(ray_hi.z - ray_lo.z) / (a_hi - a_lo)
        cos_r = max(np.sqrt(max(1.0 - q.s * q.s, 0.0)), 1e-6)
        slant = float(np.hypot(range_m, z_receiver - z_source))
        intensity = np.cos(launch) / (range_m * max(dz_dth, 1e-12) * cos_r)
        caustic = intensity > (caustic_clip / slant) ** 2
        amp = np.sqrt(min(intensity, (caustic_clip / slant) ** 2) * c_r / c_s)
        coeff = complex(surface_coefficient) ** q.n_surface
        if q.n_bottom:
            c_b = float(profile.speed[-1])
            coeff *= _rayleigh(float(np.arccos(min(np.cos(launch) / c_s * c_b, 1.0))), c_b, bottom) ** q.n_bottom
        out.append(Eigenray(float(launch), float(np.arcsin(np.clip(q.s, -1.0, 1.0))), q.time, amp * coeff, q.n_surface, q.n_bottom, q.turns, bool(caustic)))

    for i in range(len(angles) - 1):
        close(angles[i], rays[i], angles[i + 1], rays[i + 1], 0)
    out.sort(key=lambda e: e.time)
    # the same ray found in two neighbouring brackets
    kept = []
    for e in out:
        if not any(abs(e.time - k.time) < 1e-9 and e.n_surface == k.n_surface and e.n_bottom == k.n_bottom for k in kept):
            kept.append(e)
    return kept


def transmission_loss(rays: list[Eigenray], frequency: float | None = None) -> float:
    """dB re 1 m: incoherent (sum of powers) or, with `frequency`, coherent (sum of pressures with their delays' phases)."""
    if not rays:
        return float("inf")
    if frequency is None:
        return float(-10.0 * np.log10(sum(abs(e.amplitude) ** 2 for e in rays)))
    return float(-20.0 * np.log10(max(abs(sum(e.amplitude * np.exp(-2j * np.pi * frequency * e.time) for e in rays)), 1e-300)))


def surface_delay(profile: Profile, z_own: float, z_target: float, range_m: float, **kw):
    """One-way delay (s) of the once-surface-reflected arrival behind the first arrival that touches no boundary, through
    the profile, or None when one of the two does not exist (a shadow: no direct path, or no surface path)."""
    rays = eigenrays(profile, z_own, z_target, range_m, max_bounces=1, **kw)
    direct = [e for e in rays if e.n_surface == 0 and e.n_bottom == 0]
    surf = [e for e in rays if e.n_surface == 1 and e.n_bottom == 0]
    if not direct or not surf:
        return None
    return surf[0].time - direct[0].time


def flat_depth_from_delay(delay: float, z_own: float, range_m: float, sound_speed: float) -> float:
    """The target depth the flat, straight-ray formula gives for a one-way surface delay: the z_t that solves
    sqrt(r^2 + (z_t + z)^2) - sqrt(r^2 + (z_t - z)^2) = c delay (r: horizontal)."""
    lo, hi = 0.0, 1.0e4
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if np.hypot(range_m, mid + z_own) - np.hypot(range_m, mid - z_own) > sound_speed * delay:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


# --- 2-D range-dependent ray tracer (matches libs/live raytrace.hpp SectionRayStepper) ---------------

_MAX_SECTION_THETA = 1.4835298641951802  # 85 deg


class Section2D:
    """2-D vertical slice (r, z) of sound speed, piecewise-linear seabed D(r), and optional seabed geoacoustics."""

    def __init__(
        self,
        range_m,
        depth_m,
        speed_mps,
        bathymetry_m=None,
        water_depth: float | None = None,
        bottom_speed=None,
        bottom_density=None,
        bottom_attenuation=None,
        bottom_shear_speed=None,
        bottom_shear_attenuation=None,
    ):
        self.range = np.asarray(range_m, dtype=float).ravel()
        self.depth = np.asarray(depth_m, dtype=float).ravel()
        if self.range.size < 1 or self.range[0] != 0.0 or not np.all(np.isfinite(self.range)) or np.any(np.diff(self.range) <= 0.0):
            raise ValueError("Section2D: range must start at 0.0 and be finite strictly increasing")
        if self.depth.size < 2 or not np.all(np.isfinite(self.depth)) or np.any(np.diff(self.depth) <= 0.0):
            raise ValueError("Section2D: depth needs two or more finite strictly increasing knots")
        spd = np.asarray(speed_mps, dtype=float).reshape(self.range.size, self.depth.size)
        if not np.all(np.isfinite(spd)) or np.any(spd <= 0.0):
            raise ValueError("Section2D: speeds must be positive and finite")
        self.speed = np.ascontiguousarray(spd)

        wd_def = float(water_depth) if (water_depth is not None and np.isfinite(water_depth) and water_depth > 0.0) else 0.0
        self.default_water_depth = wd_def
        if bathymetry_m is not None and len(bathymetry_m) > 0:
            b = np.asarray(bathymetry_m, dtype=float).ravel()
            if b.size != self.range.size:
                raise ValueError("Section2D: bathymetry length must match range length")
            if wd_def > 0.0:
                b = np.where(np.isfinite(b), b, wd_def)
            any_valid = bool(np.any(np.isfinite(b) & (b > 0.0)))
            all_valid = bool(np.all(np.isfinite(b) & (b > 0.0)))
            if any_valid and not all_valid:
                raise ValueError("Section2D: bathymetry contains invalid depth without water_depth fallback")
            if any_valid:
                self.bathymetry = np.ascontiguousarray(b)
                self.has_bottom = True
                self.max_bottom = float(np.max(b))
            else:
                self.bathymetry = None
                self.has_bottom = False
                self.max_bottom = float(self.depth[-1]) + 20000.0
        elif wd_def > 0.0:
            self.bathymetry = None
            self.has_bottom = True
            self.max_bottom = wd_def
        else:
            self.bathymetry = None
            self.has_bottom = False
            self.max_bottom = float(self.depth[-1]) + 20000.0

        self.bottom_speed = None if bottom_speed is None or len(bottom_speed) == 0 else np.asarray(bottom_speed, dtype=float).ravel()
        self.bottom_density = None if bottom_density is None or len(bottom_density) == 0 else np.asarray(bottom_density, dtype=float).ravel()
        self.bottom_attenuation = None if bottom_attenuation is None or len(bottom_attenuation) == 0 else np.asarray(bottom_attenuation, dtype=float).ravel()
        self.bottom_shear_speed = None if bottom_shear_speed is None or len(bottom_shear_speed) == 0 else np.asarray(bottom_shear_speed, dtype=float).ravel()
        self.bottom_shear_attenuation = None if bottom_shear_attenuation is None or len(bottom_shear_attenuation) == 0 else np.asarray(bottom_shear_attenuation, dtype=float).ravel()

    def is_geometry_range_independent(self, tol: float = 1e-12) -> bool:
        if self.range.size <= 1:
            return True
        if np.max(np.abs(self.speed - self.speed[0:1, :])) > tol:
            return False
        if self.bathymetry is not None and np.max(np.abs(self.bathymetry - self.bathymetry[0])) > tol:
            return False
        return True

    def to_profile(self, ir: int = 0) -> Profile:
        wd = None
        if self.has_bottom:
            wd = float(self.bathymetry[ir]) if self.bathymetry is not None else self.default_water_depth
        return Profile(self.depth, self.speed[min(ir, self.range.size - 1)], wd)

    def eval(self, r: float, z: float) -> tuple[float, float, float]:
        iz = int(np.searchsorted(self.depth, z, side="right")) - 1
        iz = max(0, min(iz, self.depth.size - 2))
        dz_cell = float(self.depth[iz + 1] - self.depth[iz])
        wz = (z - float(self.depth[iz])) / dz_cell
        R = self.range.size
        if R <= 1 or r <= self.range[0] or r >= self.range[-1]:
            ir = 0 if (R <= 1 or r <= self.range[0]) else (R - 1)
            c0 = float(self.speed[ir, iz])
            c1 = float(self.speed[ir, iz + 1])
            return max(c0 + wz * (c1 - c0), 1.0), 0.0, (c1 - c0) / dz_cell
        ir = int(np.searchsorted(self.range, r, side="right")) - 1
        ir = max(0, min(ir, R - 2))
        dr_cell = float(self.range[ir + 1] - self.range[ir])
        wr = (r - float(self.range[ir])) / dr_cell
        c00 = float(self.speed[ir, iz])
        c01 = float(self.speed[ir, iz + 1])
        c10 = float(self.speed[ir + 1, iz])
        c11 = float(self.speed[ir + 1, iz + 1])
        c_lo = c00 + wr * (c10 - c00)
        c_hi = c01 + wr * (c11 - c01)
        return max(c_lo + wz * (c_hi - c_lo), 1.0), ((c10 - c00) + wr * 0.0 + wz * ((c11 - c01) - (c10 - c00))) / dr_cell, (c_hi - c_lo) / dz_cell

    def c(self, r: float, z: float) -> float:
        return self.eval(r, z)[0]

    def eval_bottom(self, r: float) -> tuple[float, float]:
        if not self.has_bottom:
            return self.max_bottom, 0.0
        if self.bathymetry is None:
            return self.default_water_depth, 0.0
        if self.bathymetry.size <= 1 or r <= self.range[0]:
            return float(self.bathymetry[0]), 0.0
        if r >= self.range[-1]:
            return float(self.bathymetry[-1]), 0.0
        ir = int(np.searchsorted(self.range, r, side="right")) - 1
        ir = max(0, min(ir, self.range.size - 2))
        dr = float(self.range[ir + 1] - self.range[ir])
        slope = float(self.bathymetry[ir + 1] - self.bathymetry[ir]) / dr
        return float(self.bathymetry[ir]) + slope * (r - float(self.range[ir])), slope


def _eval_section_cell(sec: Section2D, r: float, z: float, iz: int) -> tuple[float, float, float]:
    dz_cell = float(sec.depth[iz + 1] - sec.depth[iz])
    wz = (z - float(sec.depth[iz])) / dz_cell
    R = sec.range.size
    if R <= 1 or r <= sec.range[0] or r >= sec.range[-1]:
        ir = 0 if (R <= 1 or r <= sec.range[0]) else (R - 1)
        c0 = float(sec.speed[ir, iz])
        c1 = float(sec.speed[ir, iz + 1])
        return max(c0 + wz * (c1 - c0), 1.0), 0.0, (c1 - c0) / dz_cell
    ir = int(np.searchsorted(sec.range, r, side="right")) - 1
    ir = max(0, min(ir, R - 2))
    dr_cell = float(sec.range[ir + 1] - sec.range[ir])
    wr = (r - float(sec.range[ir])) / dr_cell
    c00 = float(sec.speed[ir, iz])
    c01 = float(sec.speed[ir, iz + 1])
    c10 = float(sec.speed[ir + 1, iz])
    c11 = float(sec.speed[ir + 1, iz + 1])
    c_lo = c00 + wr * (c10 - c00)
    c_hi = c01 + wr * (c11 - c01)
    return max(c_lo + wz * (c_hi - c_lo), 1.0), ((c10 - c00) + wz * ((c11 - c01) - (c10 - c00))) / dr_cell, (c_hi - c_lo) / dz_cell


def _rk4_section_step(sec: Section2D, iz_cell: int, r: float, z: float, th: float, t: float, h: float) -> tuple[float, float, float]:
    def rhs(rr: float, zz: float, angle: float) -> tuple[float, float, float]:
        c_val, dcdr, dcdz = _eval_section_cell(sec, rr, zz, iz_cell)
        ca = max(-_MAX_SECTION_THETA, min(_MAX_SECTION_THETA, angle))
        cos_a = float(np.cos(ca))
        tan_a = float(np.tan(ca))
        return tan_a, (tan_a * dcdr - dcdz) / c_val, 1.0 / (c_val * cos_a)

    dz1, dth1, dt1 = rhs(r, z, th)
    dz2, dth2, dt2 = rhs(r + 0.5 * h, z + 0.5 * h * dz1, th + 0.5 * h * dth1)
    dz3, dth3, dt3 = rhs(r + 0.5 * h, z + 0.5 * h * dz2, th + 0.5 * h * dth2)
    dz4, dth4, dt4 = rhs(r + h, z + h * dz3, th + h * dth3)
    return (
        z + (h / 6.0) * (dz1 + 2.0 * dz2 + 2.0 * dz3 + dz4),
        th + (h / 6.0) * (dth1 + 2.0 * dth2 + 2.0 * dth3 + dth4),
        t + (h / 6.0) * (dt1 + 2.0 * dt2 + 2.0 * dt3 + dt4),
    )


def _step_section(sec: Section2D, z0: float, launch: float, r_end: float, t_limit: float, stop_at_time: bool,
                  max_bounces: int = 1 << 30, max_step_m: float = 20.0, max_steps: int = 200000) -> Ray:
    if sec.is_geometry_range_independent():
        prof = sec.to_profile(0)
        if stop_at_time:
            lo, hi = 0.0, max(t_limit * 1600.0 * 1.2 + 1.0, 1.0)
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                ray = trace(prof, z0, launch, mid)
                if not ray.ok or (ray.n_surface + ray.n_bottom) > max_bounces or ray.time > t_limit:
                    hi = mid
                else:
                    lo = mid
            ray = trace(prof, z0, launch, 0.5 * (lo + hi))
            if ray.n_surface + ray.n_bottom > max_bounces:
                return Ray(ray.z, float("nan"), ray.s, ray.n_surface, ray.n_bottom, ray.turns, False)
            return ray
        ray = trace(prof, z0, launch, r_end)
        if ray.n_surface + ray.n_bottom > max_bounces:
            return Ray(ray.z, float("nan"), ray.s, ray.n_surface, ray.n_bottom, ray.turns, False)
        return ray

    r, z, th, t = 0.0, float(z0), float(launch), 0.0
    ns, nb, turns = 0, 0, 0
    d0_start, _ = sec.eval_bottom(0.0)
    if z < 0.0 or (sec.has_bottom and z > d0_start) or abs(th) >= _MAX_SECTION_THETA:
        return Ray(z, float("nan"), float(np.sin(th)), ns, nb, turns, False)

    h_cap = max(0.5, min(25.0, float(max_step_m)))
    steps = 0
    dead = False
    r_knots = sec.range
    while steps < max_steps:
        if stop_at_time and t >= t_limit - 1e-12:
            break
        if not stop_at_time and r >= r_end - 1e-12:
            break
        r_knot = r_end
        if r < r_knots[-1]:
            idx = int(np.searchsorted(r_knots, r + 1e-12, side="right"))
            if idx < r_knots.size:
                r_knot = min(r_knot, float(r_knots[idx]))
        rem = r_knot - r
        if rem <= 1e-12:
            r = r_knot
            continue

        iz = max(0, min(int(np.searchsorted(sec.depth, z, side="right")) - 1, sec.depth.size - 2))
        dz_local = float(sec.depth[iz + 1] - sec.depth[iz])
        d0, slope = sec.eval_bottom(r)
        tan_abs = abs(float(np.tan(th)))
        span = max(min(dz_local, max(d0, 2.0) if sec.has_bottom else dz_local), 1.0)
        h_z = (0.5 * span / tan_abs) if tan_abs > 1e-3 else h_cap
        h = min(rem, max(0.25, min(h_cap, h_z)))
        if rem < 0.25:
            h = rem

        Z = sec.depth.size
        iz_dir = max(0, min(int(np.searchsorted(sec.depth, z, side="right")) - 1, Z - 2))
        if iz_dir > 0 and abs(z - float(sec.depth[iz_dir])) <= 1e-12:
            if th < 0.0:
                iz_dir -= 1
            elif th == 0.0:
                _, _, dcdz_tmp = _eval_section_cell(sec, r, z, iz_dir - 1)
                if dcdz_tmp > 0.0:
                    iz_dir -= 1
        elif th > 0.0 and iz_dir + 1 < Z - 1 and abs(z - float(sec.depth[iz_dir + 1])) <= 1e-12:
            iz_dir += 1

        z1, th1, t1 = _rk4_section_step(sec, iz_dir, r, z, th, t, h)
        if abs(th1) >= _MAX_SECTION_THETA:
            dead = True
            break

        D0 = d0
        D1 = (d0 + slope * h) if sec.has_bottom else sec.max_bottom

        f_dk = 2.0
        z_dk = 0.0
        dk_up = False
        if iz_dir + 1 < Z - 1 and z < float(sec.depth[iz_dir + 1]) - 1e-12 and z1 > float(sec.depth[iz_dir + 1]):
            z_dk = float(sec.depth[iz_dir + 1])
            f_dk = (z_dk - z) / (z1 - z)
            dk_up = False
        elif iz_dir > 0 and z > float(sec.depth[iz_dir]) + 1e-12 and z1 < float(sec.depth[iz_dir]):
            z_dk = float(sec.depth[iz_dir])
            f_dk = (z - z_dk) / (z - z1)
            dk_up = True

        f_surf = 2.0
        if z1 < 0.0:
            f_surf = (z / (z - z1)) if z > 0.0 else 0.0
        f_bot = 2.0
        if sec.has_bottom and z1 > D1:
            denom = (z1 - z) - (D1 - D0)
            f_bot = ((D0 - z) / denom) if (z < D0 and denom > 0.0) else 0.0

        if f_dk < 1.0 and f_dk > 1e-7 and f_dk < f_surf and f_dk < f_bot:
            f_lo, f_hi, f = 0.0, 1.0, 0.5
            for _ in range(22):
                f = 0.5 * (f_lo + f_hi)
                zk, thk, tk = _rk4_section_step(sec, iz_dir, r, z, th, t, f * h)
                err = zk - z_dk
                if abs(err) < 1e-11:
                    break
                if dk_up:
                    if err < 0.0:
                        f_hi = f
                    else:
                        f_lo = f
                else:
                    if err > 0.0:
                        f_hi = f
                    else:
                        f_lo = f
            hh = f * h
            zk, thk, tk = _rk4_section_step(sec, iz_dir, r, z, th, t, hh)
            if stop_at_time and tk >= t_limit:
                tl_lo, tl_hi = 0.0, f
                for _ in range(24):
                    tm = 0.5 * (tl_lo + tl_hi)
                    _, _, tim = _rk4_section_step(sec, iz_dir, r, z, th, t, tm * h)
                    if tim > t_limit:
                        tl_hi = tm
                    else:
                        tl_lo = tm
                fm = 0.5 * (tl_lo + tl_hi)
                z, th, t = _rk4_section_step(sec, iz_dir, r, z, th, t, fm * h)
                r += fm * h
                break
            if (th < 0.0 and thk > 0.0) or (th > 0.0 and thk < 0.0) or (th != 0.0 and thk == 0.0):
                turns += 1
            r += hh
            z, th, t = z_dk, thk, tk
            steps += 1
            continue

        if f_surf <= 1.0 or f_bot <= 1.0:
            hit_surf = f_surf <= f_bot
            f_lo, f_hi, f = 0.0, 1.0, 0.5
            if (hit_surf and z <= 0.0) or ((not hit_surf) and z >= D0):
                f = 0.0
            else:
                for _ in range(24):
                    f = 0.5 * (f_lo + f_hi)
                    hh = f * h
                    zh, thh, _ = _rk4_section_step(sec, iz_dir, r, z, th, t, hh)
                    err = zh if hit_surf else (zh - (D0 + slope * hh))
                    if abs(err) < 1e-11:
                        break
                    if hit_surf:
                        if err < 0.0:
                            f_hi = f
                        else:
                            f_lo = f
                    else:
                        if err > 0.0:
                            f_hi = f
                        else:
                            f_lo = f
            hh = f * h
            z_hit, th_hit, t_hit = _rk4_section_step(sec, iz_dir, r, z, th, t, hh)
            if stop_at_time and t_hit >= t_limit:
                tl_lo, tl_hi = 0.0, f
                for _ in range(24):
                    tm = 0.5 * (tl_lo + tl_hi)
                    _, _, tim = _rk4_section_step(sec, iz_dir, r, z, th, t, tm * h)
                    if tim > t_limit:
                        tl_hi = tm
                    else:
                        tl_lo = tm
                fm = 0.5 * (tl_lo + tl_hi)
                z, th, t = _rk4_section_step(sec, iz_dir, r, z, th, t, fm * h)
                r += fm * h
                break

            r += hh
            t = t_hit
            if hit_surf:
                z = 0.0
                th = -th_hit
                if th <= 0.0:
                    th = 1e-12
                ns += 1
            else:
                alpha = float(np.arctan(slope))
                z = D0 + slope * hh
                th = 2.0 * alpha - th_hit
                if th >= alpha:
                    th = alpha - 1e-12
                nb += 1
            if abs(th) >= _MAX_SECTION_THETA or ns + nb > max_bounces:
                dead = True
                break
            steps += 1
            continue

        if stop_at_time and t1 >= t_limit:
            f_lo, f_hi = 0.0, 1.0
            for _ in range(24):
                fm = 0.5 * (f_lo + f_hi)
                _, _, tim = _rk4_section_step(sec, iz_dir, r, z, th, t, fm * h)
                if tim > t_limit:
                    f_hi = fm
                else:
                    f_lo = fm
            fm = 0.5 * (f_lo + f_hi)
            z_e, th_e, t_e = _rk4_section_step(sec, iz_dir, r, z, th, t, fm * h)
            if (th < 0.0 and th_e > 0.0) or (th > 0.0 and th_e < 0.0) or (th != 0.0 and th_e == 0.0):
                turns += 1
            r += fm * h
            z, th, t = z_e, th_e, t_e
            break

        if (th < 0.0 and th1 > 0.0) or (th > 0.0 and th1 < 0.0) or (th != 0.0 and th1 == 0.0):
            turns += 1
        r += h
        z, th, t = z1, th1, t1
        if not sec.has_bottom and z > sec.max_bottom:
            dead = True
            break
        steps += 1

    if steps >= max_steps:
        dead = True
    return Ray(float(z), float("nan") if dead else float(t), float(np.sin(th)), ns, nb, turns, not dead)


def section_trace(sec: Section2D, z0: float, launch: float, r_end: float, max_bounces: int = 1 << 30,
                  max_step_m: float = 20.0) -> Ray:
    """Single ray through a 2-D range-dependent Section2D."""
    return _step_section(sec, z0, launch, r_end, 0.0, False, max_bounces=max_bounces, max_step_m=max_step_m)


def section_ray_depth(receiver_depth: float, elevation: float, slant_range: float, sec: Section2D,
                      sound_speed: float | None = None, max_step_m: float = 20.0) -> float:
    """C++-backed 2-D section ray_depth (matches section_ray_depth_reference)."""
    from . import _gpusonar as core
    bathy = [] if sec.bathymetry is None else sec.bathymetry.tolist()
    return float(core.ray_depth_arcs_section(
        float(receiver_depth), float(elevation), float(slant_range),
        sec.range.tolist(), sec.depth.tolist(), sec.speed.ravel().tolist(),
        bathy, float(sec.default_water_depth),
        float(sound_speed) if sound_speed is not None else 0.0,
        float(max_step_m),
    ))


def section_ray_depth_reference(receiver_depth: float, elevation: float, slant_range: float, sec: Section2D,
                                sound_speed: float | None = None, max_step_m: float = 20.0) -> float:
    """Pure Python reference implementation of section_ray_depth."""
    c_ref = float(sound_speed) if (sound_speed is not None and np.isfinite(sound_speed) and sound_speed > 0.0) else sec.c(0.0, receiver_depth)
    t_want = float(slant_range) / c_ref
    return _step_section(sec, receiver_depth, -float(elevation), 1.0e9, t_want, True, max_step_m=max_step_m).z


def section_ray_arrives(sec: Section2D, receiver_depth: float, elevation: float, slant_range: float,
                        max_bounces: int, max_depth: float, max_step_m: float = 20.0) -> bool:
    """Whether sound arrives from `elevation` after `slant_range` within `max_bounces` and `max_depth`."""
    r = _step_section(sec, receiver_depth, -float(elevation), max(float(slant_range) * float(np.cos(elevation)), 1.0),
                      0.0, False, max_bounces=max_bounces, max_step_m=max_step_m)
    return bool(r.ok and (r.n_surface + r.n_bottom) <= max_bounces and r.z <= max_depth)
