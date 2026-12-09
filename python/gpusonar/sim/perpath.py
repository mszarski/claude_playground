"""Rigid targets and shadows per eigenray pair (sonar-kvjc, findings 7 and 8; on by default since the owner's decision of
2026-12-04, "switch them on directly in the existing scenes too").

Before, a rigid target (highlights, shapes, a triangle mesh: `Scene.modifiers` entries with a pose) was evaluated once
a ping from the straight lines to the projector and the array, and every eigenray pair of the tier (a surface bounce, a
bottom bounce, a Bellhop path) carried that one amplitude; and a scatterer hidden on the straight line lost every path,
one visible kept every path. Here:

- aspect (`synthesis.per_path_targets`, default true): each rigid target is evaluated again for every pair of
  first-order leg classes (a leg with at most one boundary bounce: the direct leg, the surface-first leg, the
  bottom-first leg, by their bounce counts and the sign of their launch), with the projector and the array placed where
  that leg's straight unfolded line ends (the sensor's image: the point minus the leg's length along its arrival
  direction). A pair with a leg of a higher order keeps the straight-line amplitude of before (said here, not hidden:
  the number of extra evaluations grows as the square of the classes). The leg's direction is taken at the scatterer
  of the target nearest its centroid, as the refracted tier does with its curved paths (scene.py `apparent_sensor`);
- shadows (`synthesis.per_path_shadows`, default true): every leg is tested against every occluder along its own
  unfolded polyline between the flat surface and the flat bottom (image_source: `surface_z`, `bottom_z`; the Bellhop
  tiers: z = 0 and the ocean's depth, the straight-ray unfolding of the ray's launch angle and travel-time length, an
  approximation over a profile), and a pair is kept only when both of its legs are clear. A tier whose legs cannot be
  unfolded that way (`sediment`, tilted planes) keeps the straight-line test of before.

The `free_field` tier (one straight leg: nothing changes) does not use this module. The `refracted` tier has its own
curved aspect and shadows on its EARLIEST path (sim/refraction.py `apparent_sensor`, `earliest_paths`; the simulator's
treatment with `synthesis.per_path_refracted: false`, the default before sonar-rwcl). Since sonar-zbnm (SIM-3) this
module also takes the refracted tier for a caller that asks (`applies(..., refracted=True)`; the simulator asks unless
`synthesis.per_path_refracted: false`, `simulate_ping(per_path_refracted=True)` being the default since sonar-rwcl,
the owner's decision of 2026-12-08): each
leg's virtual sensor is placed back along that ray's own Snell-refracted arrival unit vector at its travel-time
distance (`pair_amplitudes`, the same construction as the straight tiers' unfolded image), and each leg is tested for
shadows along its own curved polyline (`refracted_ray_paths`, every ray of the set, not only the earliest). Both simulator engines: the pairing is the
engine's own (`two_way_paths` on eigenray sets reduced to one outbound and one return ray each), so the C++ and NumPy
engines stay equal; the target evaluation and the shadows are the one NumPy implementation both engines share
(scene.py, mesh_targets.py). Since sonar-rwcl the treatment also runs with `synthesis.exact_ray_doppler` (every
pairing call takes the exact ray-triad velocity of its two legs) and with target pose ticks (`per_path_two_way(...,
with_rows=True)` gives each kept pair's point and rays so the simulator carries the hit time and acceleration onto it);
before, both switched it off. Sources: the geometry is ours; the target models are those of sim/targets.py.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from . import engine as _engine
from .propagation import EigenraySet, pair_eigenrays

PER_PATH_TIERS = ("image_source", "eigenray", "eigenray3d", "sediment")
OPT_IN_TIERS = ("refracted",)
"""Tiers this module takes only when the caller asks (`applies(..., refracted=True)`; sonar-zbnm)."""


def _base(provider):
    seen = 0
    while provider is not None and seen < 8:
        if getattr(provider, "tier", "") in PER_PATH_TIERS + ("free_field", "refracted"):
            return provider
        provider = getattr(provider, "inner", None) or getattr(provider, "reverberation_provider", None)
        seen += 1
    return None


def applies(provider, scene, refracted: bool = False) -> bool:
    """True when the per-path treatment can change something: a tier with more than the straight leg, and a rigid
    target or an occluder in the scene. The refracted tier only with `refracted=True` (opt-in, sonar-zbnm)."""
    base = _base(provider)
    tiers = PER_PATH_TIERS + (OPT_IN_TIERS if refracted else ())
    if base is None or getattr(base, "tier", "") not in tiers:
        return False
    rigid = any(hasattr(obj, "pose") for _f, _n, obj in scene.modifiers)
    return rigid or bool(scene.occluders)


def boundaries(provider):
    """(surface_z, bottom_z) for unfolding legs, or None when the tier's legs are not unfolded between two flat planes."""
    base = _base(provider)
    tier = getattr(base, "tier", "")
    if tier == "image_source":
        if getattr(base, "general", False):
            return None
        return base.surface_z, base.bottom_z
    if tier in ("eigenray", "eigenray3d") and getattr(base, "env", None) is not None:
        bed = getattr(base, "bed", None)
        if tier == "eigenray3d" and bed is not None and getattr(bed, "flat_depth", 0.0) is None:
            return None
        return 0.0, float(base.env.depth)
    return None


def leg_class(es: EigenraySet) -> np.ndarray:
    """[S, K] int: 0 direct (going down), 1 direct (going up), 2 surface first, 3 bottom first, -1 anything of a higher
    order or not valid."""
    ns, nb = es.n_surface, es.n_bottom
    up = es.launch[..., 2] < 0.0
    out = np.full(ns.shape, -1, dtype=int)
    out[(ns == 0) & (nb == 0) & ~up] = 0
    out[(ns == 0) & (nb == 0) & up] = 1
    out[(ns == 1) & (nb == 0)] = 2
    out[(ns == 0) & (nb == 1)] = 3
    return np.where(es.valid, out, -1)


def unfolded_legs(es: EigenraySet, source, surface_z, bottom_z) -> np.ndarray:
    """[S, K, n + 1, 3] polylines from the source to each field point along each ray's unfolded straight line, reflected
    at z = surface_z and z = bottom_z (n = the most bounces of any ray + 1; shorter paths repeat the source first, so the
    last segment always ends at the point)."""
    src = np.asarray(source, dtype=float)
    s, k = es.delay.shape
    nmax = int((es.n_surface + es.n_bottom).max()) if es.delay.size else 0
    L = es.sound_speed * es.delay
    u = es.launch.copy()
    pos = np.broadcast_to(src, (s, k, 3)).copy()
    left = L.copy()
    corners = [pos.copy()]
    for _ in range(nmax):
        # distance to the next plane along u
        with np.errstate(divide="ignore", invalid="ignore"):
            to_s = np.where(u[..., 2] < 0.0, (pos[..., 2] - (surface_z if surface_z is not None else -np.inf)) / -u[..., 2], np.inf)
            to_b = np.where(u[..., 2] > 0.0, ((bottom_z if bottom_z is not None else np.inf) - pos[..., 2]) / u[..., 2], np.inf)
        step = np.minimum(to_s, to_b)
        hit = np.isfinite(step) & (step < left - 1e-9)
        step = np.where(hit, step, left)
        pos = pos + step[..., None] * u
        left = left - step
        u = np.where(hit[..., None], u * np.array([1.0, 1.0, -1.0]), u)
        corners.append(pos.copy())
    pos = pos + left[..., None] * u
    corners.append(pos)
    return np.stack(corners, axis=2)                                  # [S, K, nmax + 2, 3]


def _end_on_points(poly: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Snap each polyline's end onto its field point (the unfolding over a profile does not end exactly there) and put
    zero-length segments first, so the last segment is the one that reaches the point."""
    out = poly.copy()
    out[:, :, -1, :] = points[:, None, :]
    seg = np.linalg.norm(np.diff(out, axis=2), axis=3)               # [S, K, n + 1]
    need = (seg[..., :-1] < 1e-9).any(axis=2)
    if not need.any():
        return out
    sub = out[need]
    valid = seg[need] >= 1e-9
    m_len = valid.shape[1]
    base_idx = np.broadcast_to(np.arange(1, m_len + 1), valid.shape)
    ordered = np.take_along_axis(base_idx, np.argsort(valid, axis=1, kind="stable"), axis=1)
    n_pad = (~valid).sum(axis=1, keepdims=True)
    tail_idx = np.where(np.arange(m_len)[None, :] < n_pad, 0, ordered)
    full_idx = np.concatenate([np.zeros((valid.shape[0], 1), dtype=tail_idx.dtype), tail_idx], axis=1)
    out[need] = np.take_along_axis(sub, full_idx[:, :, None], axis=1)
    return out


def refracted_ray_paths(provider, source, points, n: int = 16):
    """([S, K, n + 1, 3], [S, K] bool): points along EVERY eigenray of the refracted tier's set from `source` to `points`,
    in the set's own column order (the earliest first within a point, as RefractedProvider orders them), each from the
    source to its field point; and whether the ray exists. The generalisation of RefractedProvider.earliest_paths to
    each bounce family (sonar-zbnm), on the provider's own solver engine (`ray_points_on`)."""
    from .refraction import ray_points_on
    base = _base(provider)
    source = np.asarray(source, dtype=float).reshape(3)
    points = np.atleast_2d(np.asarray(points, dtype=float))
    es = base.eigenrays(source, points)
    sol = base.last
    s, k = es.delay.shape
    out = np.full((s, k, n + 1, 3), np.nan)
    have = np.zeros((s, k), dtype=bool)
    if sol is None or len(sol["point"]) == 0:
        return out, have
    pt = np.asarray(sol["point"])
    by = np.lexsort((sol["t"], pt))
    pt_sorted = pt[by]
    start = np.searchsorted(pt_sorted, pt_sorted, side="left")
    slot = np.zeros(len(pt), dtype=int)
    slot[by] = np.arange(len(pt)) - start
    prof = base.profile
    zs = float(np.clip(source[2], 0.0, prof.bottom))
    zt = np.clip(points[pt, 2], 0.0, prof.bottom)
    horiz = points[pt, :2] - source[:2]
    rng = np.linalg.norm(horiz, axis=1)
    unit = np.divide(horiz, rng[:, None], out=np.tile([1.0, 0.0], (len(pt), 1)), where=rng[:, None] > 0)
    if "_bed" in sol:                 # a bed that is not level (sonar-mrjd): each ray over its own section of the bed
        rz = base.bed_ray_points(sol, None, n)
    else:
        rz = ray_points_on(base._engine_name(), prof, zs, np.abs(sol["a"]), sol["family_d0"], sol["family_m"], zt, rng, n)
    poly = np.empty((len(pt), n + 1, 3))
    poly[:, :, :2] = source[:2] + rz[..., 0:1] * unit[:, None, :]
    poly[:, :, 2] = rz[..., 1]
    poly[:, 0] = source
    poly[:, -1] = points[pt]
    out[pt, slot] = poly
    have[pt, slot] = True
    return out, have


def leg_visible(scene, es: EigenraySet, sensor, points, bounds, provider=None) -> np.ndarray:
    """[S, K] bool: each leg clear of every occluder along its unfolded polyline (`bounds` from `boundaries`), or, without
    bounds, the straight line's answer for every leg (as before). With the refracted tier as `provider`: along each
    ray's own curved polyline (`refracted_ray_paths`)."""
    s, k = es.delay.shape
    if not scene.occluders:
        return np.ones((s, k), dtype=bool)
    if provider is not None and getattr(_base(provider), "tier", "") == "refracted":
        poly, have = refracted_ray_paths(provider, sensor, points)
        out = np.ones((s, k), dtype=bool)
        for j in range(min(k, poly.shape[1])):
            out[:, j] = scene.visible_along(poly[:, j], have[:, j], sensor, points)
        return out
    if bounds is None:
        return np.repeat(scene.visible(sensor, points)[:, None], k, axis=1)
    poly = _end_on_points(unfolded_legs(es, sensor, *bounds), np.asarray(points, dtype=float))
    out = np.ones((s, k), dtype=bool)
    for j in range(k):
        have = es.valid[:, j]
        out[:, j] = scene.visible_along(poly[:, j], have, sensor, points)
    return out


def pair_amplitudes(scene, t, tx, rx, points, amplitudes, out: EigenraySet, back: EigenraySet, *, frequency,
                    sound_speed, straight=None) -> np.ndarray:
    """[S, Ko, Kb] complex: each scatterer's amplitude for each pair. Rigid targets are evaluated again for every pair
    of first-order leg classes (module docstring); everything else keeps `amplitudes`."""
    s, ko, kb = len(points), out.delay.shape[1], back.delay.shape[1]
    amp = np.broadcast_to(np.asarray(amplitudes, dtype=complex)[:, None, None], (s, ko, kb)).copy()
    co, cb = leg_class(out), leg_class(back)
    from .targets import PingContext
    normals = scene.normals_at(t)
    velocities = scene.velocities
    base_points, base_amps = scene.at_time(t), scene.amplitudes_at(t)
    for first, count, obj in scene.modifiers:
        if not hasattr(obj, "pose") or count == 0:
            continue
        sl = slice(first, first + count)
        centre = points[sl].mean(axis=0)
        rep = first + int(np.argmin(np.linalg.norm(points[sl] - centre, axis=1)))
        sensors = {}
        for es, cls, src, key in ((out, co, tx, "tx"), (back, cb, rx, "rx")):
            for c in range(4):
                js = np.flatnonzero(cls[rep] == c)
                if len(js):
                    j = js[0]
                    sensors[(key, c)] = points[rep] - es.sound_speed * es.delay[rep, j] * es.arrival[rep, j]
        cache = {}
        for c_out in range(4):
            for c_back in range(4):
                if ("tx", c_out) not in sensors or ("rx", c_back) not in sensors:
                    continue
                ctx = PingContext(float(t), sensors[("tx", c_out)], sensors[("rx", c_back)], frequency, float(sound_speed),
                                  base_points[sl].copy(), base_amps[sl].copy(), velocities[sl].copy(), normals[sl])
                cache[(c_out, c_back)] = np.asarray(obj.evaluate(ctx)[1], dtype=complex)
        # What the scene did to the straight-line amplitudes after the evaluation (a wake curtain, a straight-line
        # shadow) is kept as a factor on every pair.
        if straight is not None:
            st = np.asarray(straight, dtype=complex)[sl]
            factor = np.where(np.abs(st) > 0.0, np.asarray(amplitudes, dtype=complex)[sl] / np.where(np.abs(st) > 0.0, st, 1.0), 1.0)
        else:
            factor = np.ones(count, dtype=complex)
        for (c_out, c_back), a in cache.items():
            a = a * factor
            mask = (co[sl] == c_out)[:, :, None] & (cb[sl] == c_back)[:, None, :]
            block = amp[sl]
            block[mask] = np.broadcast_to(a[:, None, None], block.shape)[mask]
            amp[sl] = block
    return amp


def kept_pairs(out: EigenraySet, back: EigenraySet, amplitudes, lambert=None, normals=None):
    """(point, outbound ray, return ray) index arrays of the pairs `pair_eigenrays` keeps, in its row order (row-major over
    [S, Ko, Kb]): both rays valid and the pair's amplitude, Lambert weight included, not zero. The same mask as
    propagation.pair_eigenrays (NumPy branch; the C++ pairing keeps the same pairs, which the caller checks by count).
    Used to carry per-point quantities (a pose buffer's hit time and acceleration, D-377) onto the kept pairs."""
    a_out, a_back = out.excess_amplitude(), back.excess_amplitude()
    amp = np.asarray(amplitudes, dtype=complex)[:, None, None] * a_out[:, :, None] * a_back[:, None, :]
    if lambert is not None and np.any(lambert):
        sin_in = np.abs(out.arrival[:, :, 2])
        sin_out = np.abs(back.arrival[:, :, 2])
        if normals is not None:
            nrm = np.asarray(normals, dtype=float)
            has = np.isfinite(nrm).all(axis=1)
            n_safe = np.where(has[:, None], nrm, 0.0)
            cos_in = np.maximum(-(out.arrival * n_safe[:, None, :]).sum(axis=2), 0.0)
            cos_out = np.maximum(-(back.arrival * n_safe[:, None, :]).sum(axis=2), 0.0)
            sin_in = np.where(has[:, None], cos_in, sin_in)
            sin_out = np.where(has[:, None], cos_out, sin_out)
        factor = np.sqrt(sin_in[:, :, None] * sin_out[:, None, :])
        amp = np.where(np.asarray(lambert, dtype=bool)[:, None, None], amp * factor, amp)
    valid = out.valid[:, :, None] & back.valid[:, None, :] & (amp != 0)
    return np.nonzero(valid)


def per_path_two_way(provider, scene, t, tx, rx, points, amplitudes, velocities, lambert, normals, *, frequency,
                     sound_speed, aspect: bool, shadows: bool, engine=None, straight=None,
                     exact_ray_doppler: bool = False, target_sound_speed=None, with_rows: bool = False):
    """`two_way_paths` with rigid targets and shadows per eigenray pair (module docstring). `points`, `amplitudes`,
    `velocities` as Scene.evaluate gave them (the straight-line amplitudes, shadows not yet applied). A rigid target's
    per-pair evaluation changes its amplitudes only; its scatterers stay where the straight-line evaluation put them.

    `exact_ray_doppler`, `target_sound_speed`: passed to every pairing call (propagation.pair_eigenrays), so each kept
    pair carries the exact ray-triad velocity of its own two legs (sonar-rwcl; before, the simulator switched the
    per-path treatment off when they were asked for). `with_rows`: also return the kept pairs' (point, outbound ray,
    return ray) indices into the full sets and the two full sets, `(q, p, a, vq, vp, (pt, jo, jb), out, back)`, so that
    the caller can carry per-point pose-buffer hit times and accelerations onto each pair (simulator, D-377)."""
    pair_kw = dict(engine=engine, exact_ray_doppler=bool(exact_ray_doppler), target_sound_speed=target_sound_speed)
    out = provider.eigenrays(tx, points)
    back = provider.eigenrays(rx, points)
    s, ko, kb = len(points), out.delay.shape[1], back.delay.shape[1]
    if aspect:
        amp3 = pair_amplitudes(scene, t, tx, rx, points, amplitudes, out, back, frequency=frequency, sound_speed=sound_speed,
                               straight=straight)
    else:
        amp3 = np.broadcast_to(np.asarray(amplitudes, dtype=complex)[:, None, None], (s, ko, kb)).copy()
    if shadows and scene.occluders:
        bounds = boundaries(provider)
        vis_o = leg_visible(scene, out, tx, points, bounds, provider)
        vis_b = leg_visible(scene, back, rx, points, bounds, provider)
        amp3 = np.where(vis_o[:, :, None] & vis_b[:, None, :], amp3, 0.0)
    # One pairing call per (outbound ray, return ray) index pair, on sets reduced to that pair, so that each kept pair has
    # its own amplitude; the pairing is the engine's own. Pairs whose amplitude is the same for every pair class are
    # done in one call.
    uniform = np.all(amp3 == amp3[:, :1, :1], axis=(1, 2))
    pieces = []
    rows = []
    if np.all(uniform):
        res = pair_eigenrays(out, back, tx, rx, amp3[:, 0, 0], velocities, lambert, normals, **pair_kw)
        if not with_rows:
            return res
        return (*res, kept_pairs(out, back, amp3[:, 0, 0], lambert, normals), out, back)
    valid_o = out.valid & (out.amplitude != 0.0)
    valid_b = back.valid & (back.amplitude != 0.0)
    if _engine.resolve(engine) == "cpp":
        # sonar-7n1z: the loop below in one C++ call (paths.cpp `two_way_paths_by_pair`): the same pairs, the same
        # arithmetic, rows in the loop's order, so the result is the loop's to the bit (tests/python/test_perpath_cpp.py).
        run = (valid_o[:, :, None] & valid_b[:, None, :] & (amp3 != 0.0)).any(axis=0)
        if run.any():
            return _pairs_by_pair_cpp(out, back, tx, rx, amp3, run, velocities, lambert, normals, with_rows,
                                      exact_ray_doppler=bool(exact_ray_doppler), target_sound_speed=target_sound_speed)
    b_cols = [_only(back, jb) if valid_b[:, jb].any() else None for jb in range(kb)]
    for jo in range(ko):
        if not valid_o[:, jo].any():
            continue
        o = _only(out, jo)
        for jb in range(kb):
            b = b_cols[jb]
            if b is None:
                continue
            a_pair = amp3[:, jo, jb]
            if not (valid_o[:, jo] & valid_b[:, jb] & (a_pair != 0.0)).any():
                continue
            pieces.append(pair_eigenrays(o, b, tx, rx, a_pair, velocities, lambert, normals, **pair_kw))
            if with_rows:
                pt = kept_pairs(o, b, a_pair, lambert, normals)[0]
                rows.append((pt, np.full(len(pt), jo), np.full(len(pt), jb)))
    empty_rows = (np.zeros(0, dtype=np.intp),) * 3
    if not pieces:
        res = pair_eigenrays(_only(out, 0), _only(back, 0), tx, rx, np.zeros(s, dtype=complex), velocities, lambert,
                             normals, **pair_kw)
        return (*res, empty_rows, out, back) if with_rows else res
    q = np.concatenate([p[0] for p in pieces])
    p_ = np.concatenate([p[1] for p in pieces])
    a = np.concatenate([p[2] for p in pieces])

    def _cat(i):
        # A piece without a velocity (no motion, no rate on its two rays) next to one with: zeros for it.
        if all(p[i] is None for p in pieces):
            return None
        return np.concatenate([np.zeros((len(p[2]), 3)) if p[i] is None else p[i] for p in pieces])

    vq, vp = _cat(3), _cat(4)
    if not with_rows:
        return q, p_, a, vq, vp
    pt, jo_, jb_ = (np.concatenate([r[i] for r in rows]) for i in range(3))
    return q, p_, a, vq, vp, (pt, jo_, jb_), out, back


def _pairs_by_pair_cpp(out: EigenraySet, back: EigenraySet, tx, rx, amp3, run, velocities, lambert, normals, with_rows,
                       *, exact_ray_doppler: bool, target_sound_speed):
    """`per_path_two_way`'s loop over (outbound ray, return ray) pairs in one call of the C++ engine (sonar-7n1z). Each
    pair is what `pair_eigenrays(_only(out, jo), _only(back, jb), ...)` on the C++ engine gives, with the same choices
    per pair (a velocity at each end when either ray column has a range rate or exact ray Doppler with moving
    scatterers; else the scatterer's velocity when they move; else none) and the rows of all pairs in the loop's order
    (jo, then jb, then the point). Before, the loop made one pairing call per pair: up to Ko x Kb calls a ping."""
    from .propagation import _source3
    _engine.ran("pairing", "cpp")
    moving = velocities is not None and bool(np.any(velocities))
    weighted = lambert is not None and bool(np.any(lambert))
    cols = [None if e.range_rate is None else np.any(e.range_rate, axis=0) for e in (out, back)]
    extra = {}
    if exact_ray_doppler:
        extra = dict(out_n_surface=np.asarray(out.n_surface, dtype=np.int64), out_n_bottom=np.asarray(out.n_bottom, dtype=np.int64),
                     back_n_surface=np.asarray(back.n_surface, dtype=np.int64), back_n_bottom=np.asarray(back.n_bottom, dtype=np.int64))
        if target_sound_speed is not None:
            extra["target_sound_speed"] = np.broadcast_to(np.asarray(target_sound_speed, dtype=float), (out.delay.shape[0],)).copy()
    q, p, a, vq, vp, pt, jo, jb = _engine.call(
        "sim_two_way_paths_by_pair",
        out.delay, out.amplitude, out.launch, out.arrival, out.valid, float(out.sound_speed),
        back.delay, back.amplitude, back.launch, back.arrival, back.valid, float(back.sound_speed),
        _source3(tx), _source3(rx), np.ascontiguousarray(amp3, dtype=complex), np.ascontiguousarray(run, dtype=bool),
        velocities=np.asarray(velocities, dtype=float) if moving else None,
        lambert=np.asarray(lambert, dtype=bool) if weighted else None,
        normals=np.asarray(normals, dtype=float) if weighted and normals is not None else None,
        out_range_rate=None if cols[0] is None else out.range_rate, back_range_rate=None if cols[1] is None else back.range_rate,
        out_rate_cols=cols[0], back_rate_cols=cols[1], exact_ray_doppler=bool(exact_ray_doppler), **extra)
    if not with_rows:
        return q, p, a, vq, vp
    return q, p, a, vq, vp, (pt.astype(np.intp), jo.astype(np.intp), jb.astype(np.intp)), out, back


def _only(es: EigenraySet, j: int) -> EigenraySet:
    """The set with ray j alone (one column)."""
    sel = slice(j, j + 1)
    return dataclasses.replace(es, delay=es.delay[:, sel], amplitude=es.amplitude[:, sel], launch=es.launch[:, sel],
                               arrival=es.arrival[:, sel], n_surface=es.n_surface[:, sel], n_bottom=es.n_bottom[:, sel],
                               valid=es.valid[:, sel],
                               range_rate=None if es.range_rate is None else es.range_rate[:, sel])
