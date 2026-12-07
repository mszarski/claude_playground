"""The imaging correction for a depth-only sound-speed profile (sonar-xp9i phase 2; opt-in).

Today's chain images with one sound speed per ping (the record's). In a thermocline that misplaces FLS targets by
decimetres and defocuses SAS (docs/tasks/FLS_REFRACTION.md, the measurement). With a profile the backprojection
kernel (libs/recon backproject_kernel.hpp, `BpProfileTable`) takes each leg's travel time through the profile instead:
the earliest path without a surface or bottom contact (direct, or turning in the profile at most `max_turns` times),
as the `refracted` simulator tier finds it (libs/sim refraction.cpp, the C++ port of sim/refraction.py).

Design (D-06's precision rules hold): solving the path per pixel and per element in the kernel would put an iterative
root solve with logarithms and arctangents in double into the innermost loop (slow on GPUs with slow float64, and not
writable in the Metal kernel's double-single arithmetic). Instead this module tabulates, per sensor depth, over (point
depth, horizontal range):

    excess = t - hypot(R, z - zs) / c_ref      (s, float32)
    dsin   = sin(curved launch, + down) - (z - zs) / hypot(R, z - zs)

The kernel computes hypot / c_ref in double exactly as today and adds the small excess interpolated (trilinear),
splits the sum into sample index, fraction and carrier phase in double, and builds the receive leg's direction at the
array from the curved launch angle, so the per-element differential stays D-06's float32 form on that apparent
geometry. In isovelocity water both tables are zero to rounding and the image is today's.

Interpolation error (PHYSICS_NOTES Sec. 47.9; tests/python/test_recon_profile.py): the excess is smooth where the
earliest path is one family and has a kink in its second derivative where the earliest family changes (a path turning
exactly at the point's depth). Bilinear error ~ (dr^2 |d2e/dR2| + dz^2 |d2e/dz2|) / 8; the default steps are set from
the measured error against the exact solve, stated beside them.

`profile_table` builds the tables; `table_for` sizes them for a set of records and image points. A dict, passed to
core.backproject as `refraction=` (the sediment interface's tuple is the other form of that argument).
"""

from __future__ import annotations

import numpy as np

from .. import _gpusonar as core

# Grid steps (m): range, point depth, sensor depth. Chosen from the interpolation error against the exact solve on the
# phase 1 thermoclines (3000 random points each; tests/python/test_recon_profile.py): with these steps and
# DEFAULT_JUMP_TOL the worst one-way error is 5.0e-9 s FLS, 4.1e-9 s SAS (0.21 and 0.18 degree of phase at 120 kHz;
# D-06's budget is 1 degree), and 0.8 % (FLS) and 0.7 % (SAS) of the points fall in cells dropped around a jump.
# Steps of 0.1 m and 0.05 m gave the same worst error (it is set by the jump test, not the steps) at 2.5 times the
# FLS table's build time (40 s against 16 s on one core) and size (29 MB against 12 MB); 0.5 m and 0.1 m let 27
# degrees through at a jump before the jump test existed.
DEFAULT_DR = 0.25
DEFAULT_DZ = 0.05
DEFAULT_DZS = 0.02
# Up to this many distinct sensor depths (a platform at one depth: the transmitter and the array) each get their own
# table, used without interpolation in sensor depth; more (heave, a diving platform) get nodes DEFAULT_DZS apart with
# linear interpolation. Linear interpolation over 0.25 m of sensor depth erred by 2.2e-7 s on the FLS scene (a
# transmitter 0.1 m below the array; measured); over 0.02 m the same curvature gives about 1.5e-9 s (ours, scaled).
MAX_EXACT_DEPTHS = 16
# Second difference of the excess (s) above which the nodes around it are dropped (`_drop_jumps`): a bilinear error
# of up to about an eighth of it.
DEFAULT_JUMP_TOL = 4.0e-8


def _drop_jumps(excess: np.ndarray, dsin: np.ndarray, jump_tol: float):
    """NaN at the nodes around a jump or kink of the excess (second difference along range or depth above `jump_tol`,
    s): where the earliest boundary-free path ends at a boundary (it becomes a bounce path, which the correction does
    not take) or changes family, interpolating across the nodes would mix two paths. The kernel drops a pixel whose
    cell touches a NaN, as at a shadow edge."""
    e = np.asarray(excess, dtype=float)
    bad = ~np.isfinite(e)
    with np.errstate(invalid="ignore"):
        for axis in (0, 1):
            d2 = np.abs(np.diff(e, 2, axis=axis))
            hit = d2 > jump_tol
            sl = [slice(None)] * 2
            for k in range(3):
                sl[axis] = slice(k, e.shape[axis] - 2 + k)
                bad[tuple(sl)] |= hit
    out_e, out_s = excess.copy(), dsin.copy()
    out_e[bad & np.isfinite(e)] = np.nan
    out_s[np.isnan(out_e)] = np.nan
    return out_e, out_s


def _knots(profile: dict, water_depth: float | None):
    """(depth, speed, has_bottom) of the profile as the refracted tier's LayeredProfile builds them."""
    from ..sim.refraction import LayeredProfile
    depth = profile.get("depth", profile.get("depth_m"))
    speed = profile.get("speed", profile.get("speed_m_s"))
    if depth is None or speed is None:
        raise ValueError("sound_speed_profile: needs depth (depth_m) and speed (speed_m_s) lists")
    wd = water_depth if water_depth is not None else profile.get("water_depth", profile.get("water_depth_m"))
    return LayeredProfile(depth, speed, None if wd is None else float(wd))


def profile_table(profile: dict, sensor_depths, c_ref: float, max_range: float, depth_span, *,
                  dr: float = DEFAULT_DR, dz: float = DEFAULT_DZ, dzs: float = DEFAULT_DZS, max_turns: int = 2,
                  water_depth: float | None = None, tol: float = 1e-11, jump_tol: float = DEFAULT_JUMP_TOL,
                  allow_exact: bool = True) -> dict:
    """The kernel's tables for a profile ({depth: [...], speed: [...]}, or depth_m / speed_m_s; water_depth or
    `water_depth` key: the bed, else no bed): a table at each distinct sensor depth (to 1 um) when there are at most
    MAX_EXACT_DEPTHS, else nodes `dzs` apart covering them, point depths over `depth_span` (min, max) in steps `dz`, horizontal
    ranges 0 to `max_range` in steps `dr`; `c_ref` the speed of the straight part (any positive value: the record's).
    `allow_exact` False: nodes `dzs` apart whatever the number of distinct depths (a receiver that moves vertically
    during the echo's flight: the kernel needs every depth in between, not only the listed ends; table_for passes it)."""
    prof = _knots(profile, water_depth)
    zs = np.asarray(sensor_depths, dtype=float).ravel()
    if zs.size == 0 or not np.all(np.isfinite(zs)):
        raise ValueError("profile_table: needs the sensors' depths")
    z_lo, z_hi = (float(v) for v in depth_span)
    z_lo, z_hi = max(0.0, z_lo), min(prof.bottom, z_hi)
    if not z_hi >= z_lo:
        raise ValueError("profile_table: the image's depths lie outside the water")
    if len(prof.depth) <= 64:
        raw_depth = profile.get("depth", profile.get("depth_m"))
        raw_speed = profile.get("speed", profile.get("speed_m_s"))
        wd = water_depth if water_depth is not None else profile.get("water_depth", profile.get("water_depth_m"))
        wd_arg = float("nan") if wd is None else float(wd)
        return core.live_profile_table([float(v) for v in raw_depth], [float(v) for v in raw_speed], wd_arg,
                                       zs.tolist(), float(c_ref), float(max_range), float(z_lo), float(z_hi),
                                       float(dr), float(dz), float(dzs), int(max_turns), float(tol),
                                       float(jump_tol), bool(allow_exact))
    lo, hi = float(zs.min()), float(zs.max())
    distinct = np.unique(np.round(zs, 6))
    exact = allow_exact and len(distinct) <= MAX_EXACT_DEPTHS
    if exact:                                  # a table at each sensor depth, no interpolation in it
        nodes, step = distinct, 1.0
    else:
        n = int(np.ceil((hi - lo) / dzs)) + 1
        nodes = lo + np.arange(n) * dzs
        step = dzs
    nodes = np.clip(nodes, 0.0, prof.bottom)
    nz = int(np.ceil((z_hi - z_lo) / dz)) + 2
    nr = int(np.ceil(max_range / dr)) + 2
    from ..sim.refraction import ANGLE_GRID
    excess = np.empty((len(nodes), nz, nr), dtype=np.float32)
    dsin = np.empty((len(nodes), nz, nr), dtype=np.float32)
    for i, z_s in enumerate(nodes):
        e, s = core.sim_refracted_first_arrival_table(prof.depth, prof.speed, bool(prof.has_bottom), float(z_s),
                                                       float(c_ref), 0.0, float(dr), nr, z_lo, float(dz), nz,
                                                       int(max_turns), ANGLE_GRID, float(tol))
        excess[i], dsin[i] = _drop_jumps(e, s, jump_tol)
    # the largest bend of a launch direction in the tables (rad): widens the kernel's beam pre-tests
    zz = (z_lo + dz * np.arange(nz))[None, :, None] - nodes[:, None, None]
    rr = (dr * np.arange(nr))[None, None, :]
    slant = np.hypot(rr, zz)
    s0 = np.divide(zz, slant, out=np.zeros(np.broadcast_shapes(zz.shape, rr.shape)), where=slant > 0)
    with np.errstate(invalid="ignore"):
        bend = np.abs(np.arcsin(np.clip(s0 + dsin, -1.0, 1.0)) - np.arcsin(s0))
    margin = float(np.nanmax(bend)) if np.isfinite(bend).any() else 0.0
    out = {"excess": excess, "dsin": dsin, "zs0": float(nodes[0]), "dzs": float(step), "z0": z_lo, "dz": float(dz),
            "r0": 0.0, "dr": float(dr), "c_ref": float(c_ref), "knot_z": prof.depth.tolist(),
            "knot_c": prof.speed.tolist(), "angle_margin": margin + 1e-3}
    if exact:
        out["zs_nodes"] = nodes.tolist()
    return out


def _tx_position(record) -> np.ndarray:
    pose = record.geometry.tx_pose
    return np.asarray(pose.position, dtype=float) + core.rotation_ned(*pose.rpy) @ np.asarray(record.geometry.tx.lever_arm,
                                                                                              dtype=float)


def sensor_depths(records, flight: float = 0.0) -> np.ndarray:
    """Depths of every transmitter and receive reference point (the array centre) the kernel will use: at transmit,
    and the reference point `flight` seconds later (its vertical velocity)."""
    out = []
    for r in records:
        ref = np.asarray(r.rx_positions()).mean(axis=0)
        out += [float(ref[2]), float(ref[2] + flight * float(r.geometry.rx_pose.velocity[2])), float(_tx_position(r)[2])]
    return np.asarray(out)


def table_for(records, points: np.ndarray, profile: dict, **kwargs) -> dict:
    """`profile_table` sized for these records and image points [..., 3]: sensor depths from the records, point depths
    and horizontal ranges from the points (with the receive platform's travel during the echo's flight allowed for)."""
    records = list(records)
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if not len(pts):
        raise ValueError("table_for: no finite image points")
    sensors = []
    for r in records:
        sensors.append(np.asarray(r.rx_positions()).mean(axis=0))
        sensors.append(_tx_position(r))
    reach = max(float(np.max(np.hypot(pts[:, 0] - s[0], pts[:, 1] - s[1]))) for s in sensors)
    c_ref = float(records[0].environment.sound_speed)
    flight = 2.0 * np.hypot(reach, float(np.ptp(pts[:, 2])) + 100.0) / (0.9 * c_ref)
    speed = max(float(np.linalg.norm(np.asarray(r.geometry.rx_pose.velocity))) for r in records)
    reach += 0.5 + speed * flight
    # A receiver that moves vertically (or turns) during the flight is at depths between the listed ends: those need
    # nodes dzs apart with linear interpolation, not exact depths, which the kernel would miss between them (sonar-87rm:
    # a fan image with 0.5 m/s of heave was 99.5 % empty before, measured).
    still = all(float(r.geometry.rx_pose.velocity[2]) == 0.0 and not np.any(np.asarray(r.geometry.rx_pose.rates, dtype=float))
                for r in records)
    kwargs.setdefault("allow_exact", still)
    return profile_table(profile, sensor_depths(records, flight), c_ref, reach,
                         (float(pts[:, 2].min()), float(pts[:, 2].max())), **kwargs)
