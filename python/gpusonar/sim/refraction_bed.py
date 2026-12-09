"""A bed that is not level under the `refracted` tier's curved paths (sonar-mrjd; docs/tasks/FLS_REFRACTION.md,
"A sloping bed and real bathymetry"; docs/PHYSICS_NOTES.md Sec. 47.11).

N x 2-D, as the `eigenray` tier carries bathymetry: each field point is reached in the vertical plane of its bearing
from the source, over that bearing's SECTION of the bed (`Sections`: depth against horizontal range, piecewise
linear; a plane bed's section is one exact segment, any other bed is sampled every `step` metres and its collinear
runs merged within `tolerance`). The out-of-plane turn of a reflection from a bed that slopes across the bearing is
not carried (a ray stays in its plane), and the spreading across the plane is the cylindrical one about the source
(R, as for a flat bed and as Bellhop's 2-D point source has it).

Between contacts a ray keeps one ray parameter p and is the flat tier's exact arc in each layer (`refraction.py`
closed forms). In a layer of gradient g it is also explicit in the horizontal distance D from a point (z_a, S_a) on it,
S the signed sine of the grazing angle (down positive), C = sqrt(1 - S^2):

    S(D) = S_a - p g D,        z(D) = z_a + D (S_a + S(D)) / (C_a + C(D))           (ours, PHYSICS_NOTES 47.11)

stable as g -> 0. The bed meets a layer piece where G(D) = h(x_a + D) - z(D) first falls to 0 on a bed segment h:
G is convex (g > 0), concave (g < 0) or linear in D, so its only extremum (tan(theta) = the segment's slope m) splits
each segment into at most two monotone pieces and every crossing is found (none is skipped between samples); the
crossing is closed by the Illinois method on G. There the ray reflects about the segment: theta' = 2 beta - theta,
beta = atan(m), local grazing angle theta - beta, p' = cos(theta') / c. A ray turned back towards the source
(cos(theta') <= 0) is lost. The family of a path is still its first direction and its number of contacts (surface,
bed, turning point); after a bed contact the next leg goes the way the reflected ray goes.

The eigenrays: every root of the flat tier's solver over the same profile extended to the deepest bed (shared fan,
`refraction.solve_on`) is a seed. A path that touches no bed is checked by one trace with the bed and kept verbatim
when it is unchanged (its family, contacts and range to 1e-6 relative); a path with a bed contact, or one the relief
now reaches, is closed again on the bed: a Newton-sized bracket around its seed, widened by doubling, then the Illinois
method on x(a) - R (`solve_bed`). What the seeds do not reach is not found: a second path of one family that only the
relief makes (a ridge's face and the bed beyond it) is found only where a seed lies near it.

Engines: `trace` (one evaluation of a family over its section) is NumPy here and C++ in libs/sim refraction_bed.cpp
(`sim_refracted_bed_trace`, the same arithmetic in the same order); the seeds are each engine's flat solver; the rest
(sections, brackets, roots, amplitudes, ray points) is this one shared NumPy code.
"""

from __future__ import annotations

import math

import numpy as np

from . import engine as _engine
from . import refraction as rf

TERMINAL = 1.0e6                   # a section is held level beyond its last vertex: a last vertex this far out (m)
ROOT_TOL = 1e-12                   # |G| (m) at which a crossing of the bed is closed


# --- sections ------------------------------------------------------------------------------------------------------

class Sections:
    """Bed depth against horizontal range along a set of bearings: section g has vertices off[g] .. off[g+1]-1 in
    (r, h), r[off[g]] = 0, increasing, the last one TERMINAL beyond the farthest point (level from the one before)."""

    def __init__(self, off, r, h):
        self.off = np.asarray(off, dtype=np.int64)
        self.r = np.asarray(r, dtype=float)
        self.h = np.asarray(h, dtype=float)
        self.n = len(self.off) - 1
        self.hmin = np.array([self.h[self.off[g]:self.off[g + 1]].min() for g in range(self.n)]) if self.n else np.zeros(0)
        self.hmax = float(self.h.max()) if self.h.size else 0.0
        self.longest = int(np.max(np.diff(self.off))) if self.n else 0

    def depth(self, g, x):
        """Bed depth of section g (array) at horizontal distance x (array)."""
        k = segment(self, g, x)
        r0, r1, h0, h1 = self.r[k], self.r[k + 1], self.h[k], self.h[k + 1]
        return h0 + (h1 - h0) / (r1 - r0) * (x - r0)


def segment(secs: Sections, g, x):
    """Global index k of the segment [r_k, r_k+1] of section g holding x (the last vertex with r <= x, kept to the
    section's last segment): a binary search per element, as std::upper_bound minus one."""
    g = np.asarray(g, dtype=np.int64)
    x = np.asarray(x, dtype=float)
    lo = secs.off[g].copy()
    hi = secs.off[g + 1] - 2
    for _ in range(max(1, int(math.ceil(math.log2(max(secs.longest, 2)))) + 1)):
        mid = (lo + hi + 1) // 2
        go = (lo < hi) & (secs.r[np.minimum(mid, len(secs.r) - 1)] <= x)
        stay = (lo < hi) & ~go
        lo = np.where(go, mid, lo)
        hi = np.where(stay, mid - 1, hi)
    return lo


def _simplify(r, h, tol):
    """Indices of the vertices kept when every run that stays within `tol` (m) of the chord between its ends is
    replaced by that chord (greedy from the first vertex; the ends are kept)."""
    keep = [0]
    i = 0
    n = len(r)
    while i < n - 1:
        j = i + 2
        while j < n:
            seg = slice(i + 1, j)
            chord = h[i] + (h[j] - h[i]) * (r[seg] - r[i]) / (r[j] - r[i])
            if np.any(np.abs(h[seg] - chord) > tol):
                break
            j += 1
        i = j - 1
        keep.append(i)
    return np.asarray(keep)


def make_sections(bed, origin_xy, azimuth, reach, plane: bool, step: float, tolerance: float) -> Sections:
    """One section per bearing `azimuth` (radians from x = north towards y = east), out to `reach` (m) from the
    horizontal `origin_xy`: a plane bed exactly (two vertices); any other bed sampled at every `step` m from the
    origin (fixed ranges: a field point moving along its bearing does not move them) and simplified within
    `tolerance` m."""
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    off, rr, hh = [0], [], []
    for az, rm in zip(np.asarray(azimuth, dtype=float), np.asarray(reach, dtype=float)):
        rm = max(float(rm), 1.0)
        if plane:
            r = np.array([0.0, rm])
        else:
            r = np.arange(0.0, rm + step, step)
            if r[-1] < rm:
                r = np.append(r, rm)
        h = np.asarray(bed.depth(ox + r * math.cos(az), oy + r * math.sin(az)), dtype=float).reshape(-1)
        if not plane and len(r) > 2 and tolerance > 0.0:
            k = _simplify(r, h, tolerance)
            r, h = r[k], h[k]
        r = np.append(r, r[-1] + TERMINAL)
        h = np.append(h, h[-1])
        rr.append(r)
        hh.append(h)
        off.append(off[-1] + len(r))
    if not rr:
        return Sections([0], [], [])
    return Sections(off, np.concatenate(rr), np.concatenate(hh))


# --- the trace -----------------------------------------------------------------------------------------------------

def channel_at(prof, ray, z0, a):
    """`refraction.channel` for a start depth per ray (z0 an array): the same loops, the same arithmetic."""
    p, s2, cs = ray
    p = np.asarray(p, dtype=float)
    s2 = np.asarray(s2, dtype=float)
    cs = np.asarray(cs, dtype=float)
    z0 = np.asarray(z0, dtype=float)
    a = np.asarray(a, dtype=float)
    d, c, g = prof.depth, prof.speed, prof.gradient
    n = prof.n_layers

    def turns_at(cj):
        return s2 - p * p * (cj - cs) * (cj + cs) <= 0.0

    def inv_minus(cj):
        return (cs - cj + cj * 2.0 * np.sin(0.5 * a) ** 2) / np.maximum(np.cos(a), 1e-300)

    js = prof.layer_index(z0)
    top = np.zeros(p.shape)
    top_turn = np.zeros(p.shape, dtype=bool)
    found = np.zeros(p.shape, dtype=bool)
    for j in range(n - 1, -1, -1):
        hit = ~found & (j <= js) & turns_at(c[j])
        if hit.any():
            upper_end = np.minimum(d[j + 1], z0)
            z_star = d[j] + inv_minus(c[j]) / g[j] if g[j] != 0.0 else upper_end
            top = np.where(hit, np.clip(z_star, d[j], upper_end), top)
            top_turn |= hit
            found |= hit
    bot = np.full(p.shape, prof.bottom)
    bot_turn = np.zeros(p.shape, dtype=bool)
    found = np.zeros(p.shape, dtype=bool)
    jb = np.clip(np.searchsorted(d, z0, side="left") - 1, 0, n - 1)
    for j in range(n):
        hit = ~found & (j >= jb) & turns_at(c[j + 1])
        if hit.any():
            lower_start = np.maximum(d[j], z0)
            z_star = d[j] + inv_minus(c[j]) / g[j] if g[j] != 0.0 else lower_start
            bot = np.where(hit, np.clip(z_star, lower_start, d[j + 1]), bot)
            bot_turn |= hit
            found |= hit
    return top, bot, top_turn, bot_turn


def _g_of(dd, sa, ca, za, p, gi, xa, rk, hk, mk):
    """G(D) = h(x_a + D) - z(D) on the segment through (r_k, h_k) of slope m_k (module docstring)."""
    s = sa - p * gi * dd
    c = np.sqrt(np.maximum(1.0 - s * s, 0.0))
    return hk + mk * ((xa + dd) - rk) - (za + dd * (sa + s) / (ca + c))


def _close(lo, hi, f_lo, f_hi, args):
    """Roots of G in [lo, hi] (f_lo > 0 >= f_hi): Illinois, each element frozen once |G| < ROOT_TOL."""
    x = np.where(f_hi == 0.0, hi, 0.5 * (lo + hi))
    done = f_hi == 0.0
    side = np.zeros(lo.shape, dtype=int)
    for _ in range(100):
        if done.all():
            break
        den = f_hi - f_lo
        xn = np.where(den != 0.0, (lo * f_hi - hi * f_lo) / np.where(den != 0.0, den, 1.0), 0.5 * (lo + hi))
        bad = ~((xn > np.minimum(lo, hi)) & (xn < np.maximum(lo, hi)))
        xn = np.where(bad, 0.5 * (lo + hi), xn)
        fx = _g_of(xn, *args)
        x = np.where(done, x, xn)
        now = ~done & (np.abs(fx) < ROOT_TOL)
        done = done | now
        left = np.sign(fx) == np.sign(f_lo)
        upd = ~done
        lo_n, flo_n = np.where(left, xn, lo), np.where(left, fx, f_lo)
        hi_n, fhi_n = np.where(left, hi, xn), np.where(left, f_hi, fx)
        fhi_n = np.where(left & (side == 1), 0.5 * fhi_n, fhi_n)
        flo_n = np.where(~left & (side == -1), 0.5 * flo_n, flo_n)
        lo, f_lo = np.where(upd, lo_n, lo), np.where(upd, flo_n, f_lo)
        hi, f_hi = np.where(upd, hi_n, hi), np.where(upd, fhi_n, f_hi)
        side = np.where(upd, np.where(left, 1, -1), side)
    return x


def _piece_hits(secs, sec, xa, span, za, zmax, sa, ca, p, gi, excl0):
    """First crossing of the bed by each ray's layer piece (arrays over the candidate rays): (hit, D, slope)."""
    nr = len(xa)
    hit = np.zeros(nr, dtype=bool)
    d_hit = np.zeros(nr)
    m_hit = np.zeros(nr)
    k0 = segment(secs, sec, xa)
    k1 = segment(secs, sec, xa + span)
    o = 0
    while True:
        k = k0 + o
        act = ~hit & (k <= k1)
        if not act.any():
            break
        idx = np.flatnonzero(act)
        kk = k[idx]
        rk, rk1, hk, hk1 = secs.r[kk], secs.r[kk + 1], secs.h[kk], secs.h[kk + 1]
        near = np.minimum(hk, hk1) <= zmax[idx]
        if near.any():
            idx, rk, rk1, hk, hk1, kk = idx[near], rk[near], rk1[near], hk[near], hk1[near], kk[near]
            mk = (hk1 - hk) / (rk1 - rk)
            xa_i, sp_i = xa[idx], span[idx]
            dlo = np.maximum(0.0, rk - xa_i)
            dhi = np.minimum(sp_i, rk1 - xa_i)
            args = (sa[idx], ca[idx], za[idx], p[idx], gi[idx], xa_i, rk, hk, mk)
            excl = excl0[idx] & (dlo == 0.0) & (o == 0)
            g_lo = _g_of(dlo, *args)
            g_hi = _g_of(dhi, *args)
            g_i = gi[idx]
            s_star = mk / np.sqrt(1.0 + mk * mk)
            d_star = np.where(g_i != 0.0, (sa[idx] - s_star) / np.where(g_i != 0.0, p[idx] * g_i, 1.0), -1.0)
            inner = (g_i != 0.0) & (d_star > dlo) & (d_star < dhi)
            g_m = np.where(inner, _g_of(np.where(inner, d_star, dlo), *args), 1.0)
            at_left = (g_lo <= 0.0) & ~excl & (dhi >= dlo)
            b1 = ~at_left & inner & (g_m <= 0.0)
            b2 = ~at_left & ~b1 & inner & (g_hi <= 0.0)
            b3 = ~at_left & ~inner & (g_hi <= 0.0) & (dhi > dlo)
            br = b1 | b2 | b3
            root = np.where(at_left, dlo, 0.0)
            if br.any():
                lo = np.where(b2, d_star, dlo)[br]
                hi = np.where(b1, d_star, dhi)[br]
                f_lo = np.where(b2, g_m, g_lo)[br]
                f_hi = np.where(b1, g_m, g_hi)[br]
                sub = tuple(v[br] for v in args)
                root[br] = _close(lo, hi, f_lo, f_hi, sub)
            got = at_left | br
            hit[idx[got]] = True
            d_hit[idx[got]] = root[got]
            m_hit[idx[got]] = mk[got]
        o += 1
    return hit, d_hit, m_hit


def trace(prof, zs: float, a, d0, m, zt, sec, secs: Sections, absorption=None, n_bed: int = 0, record: bool = False):
    """Family (d0, m) of launch grazing angle a (> 0) to depth zt over section `sec` of `secs` (arrays broadcast; scalar
    zs): dict of x, t, l, att (with `absorption`), valid, n_surface, n_bottom, turns, sin_arrival (signed, + down),
    p (the last leg's), p_surface (the ray parameter at its first surface contact, NaN without), bed_grazing [N, n_bed]
    (the local grazing angle of each bed contact, rad, NaN beyond). `record`: also `breaks` [N, B, 5] (x, z, S, p, g)
    at the start of every layer piece and the end, for `ray_points`. The module docstring has the algorithm."""
    a, d0, m, zt, sec = np.broadcast_arrays(*(np.asarray(v) for v in (a, d0, m, zt, sec)))
    a = a.astype(float).ravel()
    d0 = d0.astype(int).ravel()
    m = m.astype(int).ravel()
    zt = zt.astype(float).ravel()
    sec = sec.astype(np.int64).ravel()
    n = len(a)
    d, cc, gg = prof.depth, prof.speed, prof.gradient
    nl = prof.n_layers
    c_s = float(prof.c(zs))
    ray_p, ray_s2 = rf.make_ray(a, c_s)[:2]
    ray_cs = np.full(n, c_s)
    ang = a.copy()
    top, bot, top_turn, bot_turn = rf.channel(prof, rf.make_ray(a, c_s), zs, a)
    top, bot = np.array(top, dtype=float), np.array(bot, dtype=float)
    top_turn, bot_turn = np.array(top_turn, dtype=bool), np.array(bot_turn, dtype=bool)
    sigma = np.where(d0 < 0, -1.0, 1.0)
    x0 = np.zeros(n)
    z0 = np.full(n, float(zs))
    start_turn = np.zeros(n, dtype=bool)
    start_bed = np.zeros(n, dtype=bool)
    alive = np.ones(n, dtype=bool)
    tt, ll, aa = np.zeros(n), np.zeros(n), np.zeros(n)
    ns, nb, nt = np.zeros(n, dtype=int), np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    p_surf = np.full(n, np.nan)
    bed_g = np.full((n, max(int(n_bed), 0)), np.nan)
    out_x, out_valid, out_sin = np.full(n, np.nan), np.zeros(n, dtype=bool), np.zeros(n)
    out_t, out_l, out_a, out_p = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    breaks = [] if record else None
    hmin = secs.hmin[sec] if secs.n else np.zeros(n)
    legs = int(m.max()) + 1 if n else 0
    for leg in range(legs):
        act = alive & (leg <= m)
        if not act.any():
            break
        last = act & (leg == m)
        up = sigma < 0.0
        z_end = np.where(up, top, bot)
        end_turn = np.where(up, top_turn, bot_turn)
        lo_s, hi_s = np.minimum(z0, z_end), np.maximum(z0, z_end)
        reach = last & (zt >= lo_s - 1e-9) & (zt <= hi_s + 1e-9)
        z_stop = np.where(reach, np.clip(zt, lo_s, hi_s), z_end)
        stop_turn = end_turn & (z_stop == z_end)
        lo_l, hi_l = np.minimum(z0, z_stop), np.maximum(z0, z_stop)
        ray = (ray_p, ray_s2, ray_cs)
        hit = np.zeros(n, dtype=bool)
        xh, zh, sh, ch_, mh = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        xa = x0.copy()
        first_piece = np.ones(n, dtype=bool)
        for q in range(nl):
            i = np.where(up, nl - 1 - q, q)
            pa = np.maximum(lo_l, d[i])
            pb = np.minimum(hi_l, d[i + 1])
            has = act & ~hit & (pb > pa)
            if not has.any():
                continue
            ci, gi_l, di = cc[i], gg[i], d[i]
            c_lo = ci + gi_l * (pa - di)
            c_hi = ci + gi_l * (pb - di)
            zero_lo = (start_turn & (pa == z0)) | (stop_turn & (pa == z_stop))
            zero_hi = (start_turn & (pb == z0)) | (stop_turn & (pb == z_stop))
            span = rf.layer_x(ray, pa, pb, c_lo, c_hi, zero_lo, zero_hi)
            za = np.where(up, pb, pa)
            c_a = np.where(up, c_hi, c_lo)
            zero_a = np.where(up, zero_hi, zero_lo)
            s_a = sigma * np.where(zero_a, 0.0, rf.sin_at(ray, c_a))
            c_ang = np.sqrt(np.maximum(1.0 - s_a * s_a, 0.0))
            if record:
                breaks.append(np.where(has[:, None], np.stack([xa, za, s_a, ray_p, gi_l], axis=1), np.nan))
            cand = has & (pb >= hmin)
            if cand.any():
                idx = np.flatnonzero(cand)
                excl0 = start_bed[idx] & first_piece[idx]
                h_, dh, mk = _piece_hits(secs, sec[idx], xa[idx], span[idx], za[idx], pb[idx], s_a[idx], c_ang[idx],
                                         ray_p[idx], gi_l[idx], excl0)
                j = idx[h_]
                if len(j):
                    dd = dh[h_]
                    s_h = s_a[j] - ray_p[j] * gi_l[j] * dd
                    c_h = np.sqrt(np.maximum(1.0 - s_h * s_h, 0.0))
                    hit[j] = True
                    xh[j] = xa[j] + dd
                    zh[j] = np.clip(za[j] + dd * (s_a[j] + s_h) / (c_ang[j] + c_h), pa[j], pb[j])
                    sh[j], ch_[j], mh[j] = s_h, c_h, mk[h_]
            xa = np.where(has & ~hit, xa + span, xa)
            first_piece = first_piece & ~has
        # A leg that reaches the floor (the deepest bed of every section) without a crossing found meets the bed there
        # to rounding (G = 0 at its end): a contact at its end.
        floor = act & ~hit & ~up & ~end_turn & (z_stop == z_end)
        if floor.any():
            j = np.flatnonzero(floor)
            s_h = sigma[j] * rf.sin_at((ray_p[j], ray_s2[j], ray_cs[j]), prof.c(z_end[j]))
            k = segment(secs, sec[j], xa[j])
            hit[j] = True
            xh[j], zh[j], sh[j] = xa[j], z_end[j], s_h
            ch_[j] = np.sqrt(np.maximum(1.0 - s_h * s_h, 0.0))
            mh[j] = (secs.h[k + 1] - secs.h[k]) / (secs.r[k + 1] - secs.r[k])
        z_leg = np.where(hit, zh, z_stop)
        lo2, hi2 = np.minimum(z0, z_leg), np.maximum(z0, z_leg)
        t1 = (start_turn & (lo2 == z0)) | (stop_turn & ~hit & (lo2 == z_stop))
        t2 = (start_turn & (hi2 == z0)) | (stop_turn & ~hit & (hi2 == z_stop))
        terms = rf.leg_terms(prof, ray, lo2, hi2, absorption, turn1=t1, turn2=t2)
        x_next = np.where(hit, xh, x0 + terms[0])
        tt = np.where(act, tt + terms[1], tt)
        ll = np.where(act, ll + terms[2], ll)
        if absorption is not None:
            aa = np.where(act, aa + terms[3], aa)
        if record:
            fin = last
            breaks.append(np.where(fin[:, None], np.stack([x_next, z_leg, np.full(n, np.nan), ray_p, np.zeros(n)], axis=1),
                                   np.nan))
        # the last leg: the family's reading at zt
        out_x = np.where(last, x_next, out_x)
        out_valid = np.where(last, reach & ~hit, out_valid)
        out_sin = np.where(last, sigma * rf.sin_at(ray, prof.c(z_leg)), out_sin)
        out_t = np.where(last, tt, out_t)
        out_l = np.where(last, ll, out_l)
        out_a = np.where(last, aa, out_a)
        out_p = np.where(last, ray_p, out_p)
        # contacts
        cont = act & ~last
        bedc = cont & hit
        turnc = cont & ~hit & end_turn
        surfc = cont & ~hit & ~end_turn & up
        floorc = cont & ~hit & ~end_turn & ~up
        alive = alive & ~floorc
        nt = np.where(turnc, nt + 1, nt)
        p_surf = np.where(surfc & np.isnan(p_surf), ray_p, p_surf)
        ns = np.where(surfc, ns + 1, ns)
        sigma = np.where(turnc, -sigma, np.where(surfc, 1.0, sigma))
        start_turn = np.where(cont, turnc, start_turn)
        start_bed = np.where(cont, bedc, start_bed)
        z0 = np.where(cont, z_leg, z0)
        x0 = np.where(cont, x_next, x0)
        if bedc.any():
            j = np.flatnonzero(bedc)
            th = np.arctan2(sh[j], ch_[j])
            beta = np.arctan(mh[j])
            th_new = 2.0 * beta - th
            if bed_g.shape[1]:
                col = nb[j]
                ok = col < bed_g.shape[1]
                bed_g[j[ok], col[ok]] = th[ok] - beta[ok]
            nb[j] += 1
            cos_new = np.cos(th_new)
            lost = ~(cos_new > 0.0)
            alive[j[lost]] = False
            c_h = prof.c(zh[j])
            sin_new = np.sin(th_new)
            ray_p[j] = cos_new / c_h
            ray_s2[j] = sin_new * sin_new
            ray_cs[j] = c_h
            ang[j] = np.abs(th_new)
            sigma[j] = np.where(th_new > 0.0, 1.0, -1.0)
            tp, bt, tpt, btt = channel_at(prof, (ray_p[j], ray_s2[j], ray_cs[j]), zh[j], ang[j])
            top[j], bot[j], top_turn[j], bot_turn[j] = tp, bt, tpt, btt
    valid = out_valid & alive & (out_x >= 0.0)
    out = {"x": np.where(alive, out_x, np.nan), "t": out_t, "l": out_l, "valid": valid, "n_surface": ns,
           "n_bottom": nb, "turns": nt, "sin_arrival": out_sin, "p": out_p, "p_surface": p_surf, "bed_grazing": bed_g}
    if absorption is not None:
        out["att"] = out_a
    if record:
        out["breaks"] = np.stack(breaks, axis=1) if breaks else np.full((n, 0, 5), np.nan)
    return out


def trace_on(engine, prof, zs, a, d0, m, zt, sec, secs: Sections, absorption=None, n_bed: int = 0):
    """`trace` on the selected engine (C++: libs/sim refraction_bed.cpp `bed_trace`)."""
    if _engine.resolve(engine) == "cpp" and hasattr(_engine.core, "sim_refracted_bed_trace"):
        a, d0, m, zt, sec = (np.asarray(v).ravel() for v in np.broadcast_arrays(*(np.asarray(v) for v in (a, d0, m, zt, sec))))
        out = _engine.call("sim_refracted_bed_trace", prof.depth, prof.speed, float(zs), a.astype(float),
                           d0.astype(np.int64), m.astype(np.int64), zt.astype(float), sec.astype(np.int64), secs.off,
                           secs.r, secs.h, secs.hmin, None if absorption is None else np.asarray(absorption, dtype=float),
                           int(n_bed))
        for k in ("n_surface", "n_bottom", "turns"):
            out[k] = out[k].astype(int)
        out["valid"] = out["valid"].astype(bool)
        return out
    return trace(prof, zs, a, d0, m, zt, sec, secs, absorption, n_bed)


# --- the eigenrays -------------------------------------------------------------------------------------------------

def _x_of(engine, prof, zs, a, d0, m, zt, sec, secs):
    o = trace_on(engine, prof, zs, a, d0, m, zt, sec, secs)
    return np.where(o["valid"], o["x"], np.nan), o


def solve_bed(engine, prof, zs: float, zt, horizontal_range, sec, secs: Sections, max_order: int, max_turns: int = 2,
              caustic_clip: float = 10.0, absorption=None, tol: float = 1e-11, frequency: float | None = None,
              bed_bounces: bool = True, relief_fan: bool = False):
    """Eigenrays from depth zs to field points (zt, R) over their sections (`sec` per point): the dict of
    `refraction.solve`, with `bed_grazing` [N, max_order] (rad), `p_surface` and `refined` (closed again on the bed;
    False: the flat solver's row, unchanged). `bed_bounces=False`: only the paths that touch no bed (the rest is
    neither looked for nor returned). `relief_fan`: also bracket every family with a contact on `FAN` (a bed other than a
    plane: its vertices make x(a) jump and fold)."""
    zt = np.asarray(zt, dtype=float).ravel()
    rng = np.maximum(np.asarray(horizontal_range, dtype=float).ravel(), 1e-6)
    sec = np.asarray(sec, dtype=np.int64).ravel()
    n_bed = max(int(max_order), 0)
    seeds = rf.solve_on(engine, prof, zs, zt, rng, max_order, max_turns, caustic_clip, absorption, tol, frequency)
    if seeds is None or len(seeds["point"]) == 0:
        return None
    zt_direct = np.where(np.abs(zt - zs) < 1e-6, zs + 1e-6 if zs + 1e-6 <= prof.bottom else zs - 1e-6, zt)
    pt = np.asarray(seeds["point"])
    d0 = np.asarray(seeds["family_d0"]).astype(int)
    m = np.asarray(seeds["family_m"]).astype(int)
    a0 = np.abs(np.asarray(seeds["a"], dtype=float))
    zr = np.where(m == 0, zt_direct[pt], zt[pt])
    r_pt = rng[pt]
    # 1. the paths that touch no bed: one trace each, kept verbatim when the bed changes nothing
    flat_nb = np.asarray(seeds["n_bottom"]) > 0
    check = ~flat_nb
    keep_flat = np.zeros(len(pt), dtype=bool)
    if check.any():
        j = np.flatnonzero(check)
        o = trace_on(engine, prof, zs, a0[j], d0[j], m[j], zr[j], sec[pt[j]], secs)
        same = (o["valid"] & (o["n_surface"] == np.asarray(seeds["n_surface"])[j]) & (o["n_bottom"] == 0)
                & (o["turns"] == np.asarray(seeds["turns"])[j])
                & (np.abs(o["x"] - r_pt[j]) < 1e-6 * np.maximum(1.0, r_pt[j])))
        keep_flat[j[same]] = True
    refine = ~keep_flat if bed_bounces else np.zeros(len(pt), dtype=bool)
    flat_rows = {k: np.asarray(v)[keep_flat] for k, v in seeds.items()}
    flat_rows["bed_grazing"] = np.full((int(keep_flat.sum()), n_bed), np.nan)
    flat_rows["p_surface"] = np.where(flat_rows["n_surface"] > 0, flat_rows["p"], np.nan)
    flat_rows["refined"] = np.zeros(int(keep_flat.sum()), dtype=bool)
    flat_rows["sec"] = sec[flat_rows["point"]]
    extra = (fan_brackets(engine, prof, zs, zt, zt_direct, rng, sec, secs, max_order, max_turns)
             if (relief_fan and bed_bounces) else None)
    new = (_refine(engine, prof, zs, np.flatnonzero(refine), pt, d0, m, a0, zr, r_pt, sec, secs, max_order, max_turns,
                   caustic_clip, absorption, tol, frequency, n_bed, zt_direct, zt, rng, extra)
           if (refine.any() or extra is not None) else None)
    if new is None:
        return flat_rows if len(flat_rows["point"]) else None
    rows = {k: np.concatenate([flat_rows[k], new[k]]) for k in flat_rows if k in new}
    order = np.lexsort((rows["t"], rows["n_bottom"], rows["n_surface"], rows["turns"], rows["point"]))
    rows = {k: v[order] for k, v in rows.items()}
    same = np.zeros(len(order), dtype=bool)
    if len(order) > 1:
        same[1:] = ((rows["point"][1:] == rows["point"][:-1]) & (rows["n_surface"][1:] == rows["n_surface"][:-1])
                    & (rows["n_bottom"][1:] == rows["n_bottom"][:-1]) & (rows["turns"][1:] == rows["turns"][:-1])
                    & (np.sign(rows["sin_arrival"][1:]) == np.sign(rows["sin_arrival"][:-1]))
                    & (np.abs(rows["t"][1:] - rows["t"][:-1]) < 1e-11)
                    & (np.abs(rows["a"][1:] - rows["a"][:-1]) < 1e-7))
    return {k: v[~same] for k, v in rows.items()}


def _brackets(engine, prof, zs, a0, d0, m, zr, r, sec, secs):
    """Brackets [lo, hi] of x(a) - R about each seed angle a0: a Newton-sized step from the seed (central slope over
    1e-6 rad), widened by doubling (12 times) until x - R changes sign; NaN where none is found."""
    lim_lo, lim_hi = 1e-12, 0.5 * np.pi - 1e-10
    f0 = _x_of(engine, prof, zs, a0, d0, m, zr, sec, secs)[0] - r
    h = np.minimum(1e-6, 0.25 * np.minimum(a0, 0.5 * np.pi - a0))
    fp = _x_of(engine, prof, zs, a0 + h, d0, m, zr, sec, secs)[0] - r
    fm = _x_of(engine, prof, zs, a0 - h, d0, m, zr, sec, secs)[0] - r
    slope = np.where(np.isfinite(fp) & np.isfinite(fm), (fp - fm) / (2.0 * h),
                     np.where(np.isfinite(fp), (fp - f0) / h, (f0 - fm) / h))
    newton = np.where(np.isfinite(slope) & (slope != 0.0), -f0 / np.where(slope != 0.0, slope, 1.0), np.nan)
    first = np.where(np.isfinite(newton), 1.5 * newton, np.where(np.isfinite(f0), 1e-3, np.nan))
    step = np.where(np.abs(first) < 1e-9, np.copysign(1e-9, first), first)
    lo = np.full(a0.shape, np.nan)
    hi = np.full(a0.shape, np.nan)
    f_lo = np.full(a0.shape, np.nan)
    f_hi = np.full(a0.shape, np.nan)
    exact = np.isfinite(f0) & (f0 == 0.0)
    lo[exact], hi[exact], f_lo[exact], f_hi[exact] = a0[exact], a0[exact], 0.0, 0.0
    prev_a, prev_f = a0.copy(), f0.copy()
    todo = np.isfinite(f0) & ~exact & np.isfinite(step)
    for k in range(13):
        if not todo.any():
            break
        j = np.flatnonzero(todo)
        ak = np.clip(a0[j] + step[j] * (2.0 ** k), lim_lo, lim_hi)
        fk = _x_of(engine, prof, zs, ak, d0[j], m[j], zr[j], sec[j], secs)[0] - r[j]
        change = np.isfinite(fk) & np.isfinite(prev_f[j]) & (np.sign(fk) != np.sign(prev_f[j]))
        g = j[change]
        lo[g] = np.minimum(prev_a[j][change], ak[change])
        hi[g] = np.maximum(prev_a[j][change], ak[change])
        f_lo[g] = np.where(prev_a[j][change] < ak[change], prev_f[j][change], fk[change])
        f_hi[g] = np.where(prev_a[j][change] < ak[change], fk[change], prev_f[j][change])
        todo[g] = False
        stuck = ~change & ((ak <= lim_lo) | (ak >= lim_hi) | ~np.isfinite(fk))
        todo[j[stuck]] = False
        keep = ~change & ~stuck
        prev_a[j[keep]], prev_f[j[keep]] = ak[keep], fk[keep]
    # where the widening met an angle outside the family (or the limits) first: the sign change on the relief fan
    # (`FAN`) nearest the seed
    miss = np.flatnonzero(~np.isfinite(lo))
    if len(miss):
        nf = len(FAN)
        rows = np.repeat(miss, nf)
        aa = np.tile(FAN, len(miss))
        ff = (_x_of(engine, prof, zs, aa, d0[rows], m[rows], zr[rows], sec[rows], secs)[0] - r[rows]).reshape(len(miss), nf)
        fin = np.isfinite(ff)
        chg = fin[:, :-1] & fin[:, 1:] & ((ff[:, :-1] > 0.0) != (ff[:, 1:] > 0.0))
        dist = np.where(chg, np.abs(0.5 * (FAN[:-1] + FAN[1:])[None, :] - a0[miss][:, None]), np.inf)
        best = np.argmin(dist, axis=1)
        got = np.isfinite(dist[np.arange(len(miss)), best])
        g, b = miss[got], best[got]
        lo[g], hi[g] = FAN[b], FAN[b + 1]
        f_lo[g], f_hi[g] = ff[got, b], ff[got, b + 1]
    return lo, hi, f_lo, f_hi


FAN = np.concatenate([np.geomspace(1e-3, 1.5e-2, 8), np.arange(0.02, 1.4, 0.01)])
"""The launch angles (rad) of the relief fan (`fan_brackets`): every family's x(a) - R is sampled there for a bed other
than a plane, whose vertices make x(a) jump and fold (two paths of one family, from a face and the bed beyond). Ours."""


def fan_brackets(engine, prof, zs, zt, zt_direct, rng, sec, secs, max_order, max_turns, fan=FAN):
    """(point, d0, m, end depth, range, lo, hi, f_lo, f_hi) of every sign change of x(a) - R between neighbouring fan
    angles where either end is a valid path, for the families with a contact (m >= 1)."""
    n = len(zt)
    fams = [(d0, m) for m in range(1, max_order + max_turns + 1) for d0 in (-1, 1)]
    nf = len(fan)
    P, F, A = np.meshgrid(np.arange(n), np.arange(len(fams)), np.arange(nf), indexing="ij")
    P, F, A = P.ravel(), F.ravel(), A.ravel()
    d0 = np.array([f[0] for f in fams])[F]
    m = np.array([f[1] for f in fams])[F]
    o = trace_on(engine, prof, zs, fan[A], d0, m, zt[P], sec[P], secs)
    f = (np.where(o["valid"], o["x"], np.nan) - rng[P]).reshape(n, len(fams), nf)
    ok = o["valid"].reshape(n, len(fams), nf)
    fin = np.isfinite(f)
    change = (ok[..., :-1] | ok[..., 1:]) & fin[..., :-1] & fin[..., 1:] & ((f[..., :-1] > 0.0) != (f[..., 1:] > 0.0))
    i, j, k = np.nonzero(change)
    if len(i) == 0:
        return None
    d0s = np.array([fams[q][0] for q in j])
    ms = np.array([fams[q][1] for q in j])
    return (i, d0s, ms, zt[i], rng[i], fan[k], fan[k + 1], f[i, j, k], f[i, j, k + 1])


def _refine(engine, prof, zs, rows, pt, d0, m, a0, zr, r_pt, sec, secs, max_order, max_turns, caustic_clip, absorption,
            tol, frequency, n_bed, zt_direct, zt, rng_all, extra=None):
    pt, d0, m, a0, zr, r = pt[rows], d0[rows], m[rows], a0[rows], zr[rows], r_pt[rows]
    sc = sec[pt]
    lo, hi, f_lo, f_hi = _brackets(engine, prof, zs, a0, d0, m, zr, r, sc, secs)
    ok = np.isfinite(lo) & np.isfinite(hi)
    pt, d0, m, zr, r, sc, lo, hi, f_lo, f_hi = (v[ok] for v in (pt, d0, m, zr, r, sc, lo, hi, f_lo, f_hi))
    if extra is not None:
        e_pt, e_d0, e_m, e_zr, e_r, e_lo, e_hi, e_flo, e_fhi = extra
        pt, d0, m, zr, r = (np.concatenate([u, v]) for u, v in ((pt, e_pt), (d0, e_d0), (m, e_m), (zr, e_zr), (r, e_r)))
        lo, hi, f_lo, f_hi = (np.concatenate([u, v]) for u, v in ((lo, e_lo), (hi, e_hi), (f_lo, e_flo), (f_hi, e_fhi)))
        sc = sec[pt]
    if len(pt) == 0:
        return None
    root = np.where(lo == hi, lo, 0.5 * (lo + hi))
    br = lo < hi
    if br.any():
        def fun(aa):
            return _x_of(engine, prof, zs, aa, d0[br], m[br], zr[br], sc[br], secs)[0] - r[br]
        root[br] = rf._illinois(fun, lo[br].copy(), hi[br].copy(), f_lo[br].copy(), f_hi[br].copy(),
                                tol=tol * np.maximum(1.0, r[br]))
    a = root
    ft = trace_on(engine, prof, zs, a, d0, m, zr, sc, secs, absorption, n_bed)
    keep = (ft["valid"] & np.isfinite(ft["x"]) & (np.abs(ft["x"] - r) < 1e-6 * np.maximum(1.0, r))
            & (ft["n_surface"] + ft["n_bottom"] <= max_order) & (ft["turns"] <= max_turns))
    h = np.clip(1e-4 * a, 1e-11, 1e-6)
    h = np.minimum(h, 0.25 * np.minimum(a, 0.5 * np.pi - a))
    xp = trace_on(engine, prof, zs, a + h, d0, m, zr, sc, secs)
    xm = trace_on(engine, prof, zs, a - h, d0, m, zr, sc, secs)
    deriv = np.where(xp["valid"] & xm["valid"], (xp["x"] - xm["x"]) / (2.0 * h),
                     np.where(xp["valid"], (xp["x"] - ft["x"]) / h, (ft["x"] - xm["x"]) / h))
    c_s = float(prof.c(zs))
    c_r = prof.c(zr)
    freq = 0.0 if frequency is None else float(frequency)
    wave_caustics = (freq > 0.0) and (not prof.isovelocity)
    j_tube = deriv * d0 * ft["sin_arrival"] * np.where((ft["n_surface"] + ft["n_bottom"]) % 2 == 0, 1.0, -1.0)
    kmah = (j_tube > 0.0).astype(int)
    turns = ft["turns"]
    post = np.where(turns % 2 == 1, j_tube > 0.0, j_tube < 0.0).astype(int)
    n_caustic = np.where(turns > 0, (turns - 1) + post, 0)
    q_go = np.abs(deriv) * np.abs(ft["sin_arrival"])
    denom = r * q_go
    with np.errstate(invalid="ignore", divide="ignore"):
        intensity = np.where(denom > 0.0, (c_r / c_s) * np.cos(a) / np.where(denom > 0.0, denom, 1.0), np.inf)
    slant = np.hypot(r, zr - zs)
    cap = (caustic_clip / slant) ** 2
    caustic = np.zeros(len(a), dtype=bool) if wave_caustics else (intensity > cap)
    amp = np.sqrt(intensity) if wave_caustics else np.sqrt(np.minimum(intensity, cap))
    out = {"point": pt, "a": d0 * a, "t": ft["t"], "l": ft["l"], "x": ft["x"], "amplitude": amp,
           "sin_arrival": ft["sin_arrival"], "n_surface": ft["n_surface"], "n_bottom": ft["n_bottom"], "turns": turns,
           "n_caustic": n_caustic, "caustic": caustic, "kmah": kmah, "p": ft["p"], "family_d0": d0, "family_m": m,
           "bed_grazing": ft["bed_grazing"], "p_surface": ft["p_surface"], "refined": np.ones(len(a), dtype=bool),
           "sec": sc, "_abs_a": a, "_q_go": q_go}
    if absorption is not None:
        out["att"] = ft["att"]
    keep &= ~np.isnan(amp)
    out = {k: v[keep] for k, v in out.items()}
    if wave_caustics and len(out["point"]):
        _wave_caustics(out, prof, zs, zt_direct, zt, rng_all, freq, caustic_clip)
    out.pop("_abs_a")
    out.pop("_q_go")
    return out


def _wave_caustics(out, prof, zs, zt_direct, zt, rng, freq, caustic_clip):
    """`refraction.solve`'s regularisation of coalescing caustics at `freq`, on the rows closed on the bed (in place):
    the same rules; the grazing angle at a bed contact is the local one (the largest of the path's), not arccos(p c)."""
    order = np.lexsort((out["t"], out["n_bottom"], out["n_surface"], out["turns"], out["point"]))
    for k in list(out):
        out[k] = out[k][order]
    omega = 2.0 * rf._PI * freq
    c_s = float(prof.c(zs))
    c_surf = float(prof.c(0.0))
    g_s = abs(float(prof.gradient[int(prof.layer_index(zs))]))
    pts, a_out, t_out, amp = out["point"], out["a"], out["t"], out["amplitude"]
    sin_out, ns_out, nb_out, nc_out = out["sin_arrival"], out["n_surface"], out["n_bottom"], out["n_caustic"]
    caust, fm_out, abs_a, q_go = out["caustic"], out["family_m"], out["_abs_a"], out["_q_go"]
    bg = out["bed_grazing"]
    bed_max = np.max(np.where(np.isnan(bg), 0.0, bg), axis=1) if bg.shape[1] else np.zeros(len(pts))
    bed_sin = np.sin(bed_max)
    n_out = len(pts)
    in_multiplet = np.zeros(n_out, dtype=bool)
    p0 = 0
    while p0 < n_out:
        pt_id = int(pts[p0])
        p1 = p0 + 1
        while p1 < n_out and int(pts[p1]) == pt_id:
            p1 += 1
        visited = [False] * (p1 - p0)
        for i in range(p0, p1):
            if visited[i - p0]:
                continue
            idx = []
            for k in range(i, p1):
                if not visited[k - p0] and int(ns_out[k]) == int(ns_out[i]) and int(nb_out[k]) == int(nb_out[i]):
                    visited[k - p0] = True
                    idx.append(k)
            if len(idx) >= 2:
                idx.sort(key=lambda u: float(a_out[u]))
                j = 0
                while j < len(idx):
                    if j + 2 < len(idx):
                        i0, i1, i2 = idx[j], idx[j + 1], idx[j + 2]
                        if (int(nc_out[i0]) == int(nc_out[i2]) and abs(int(nc_out[i1]) - int(nc_out[i0])) == 1
                                and abs(float(a_out[i2]) - float(a_out[i0])) < 0.35):
                            dphi = omega * abs(float(t_out[i1]) - 0.5 * (float(t_out[i0]) + float(t_out[i2])))
                            if dphi > 0.0:
                                s = rf._catastrophe_scale(dphi, rf._PHI_A3)
                                amp[i0] *= s
                                amp[i1] *= s
                                amp[i2] *= s
                                in_multiplet[[i0, i1, i2]] = True
                                if dphi <= rf._PHI_A3:
                                    caust[[i0, i1, i2]] = True
                                j += 3
                                continue
                    if j + 1 < len(idx):
                        i0, i1 = idx[j], idx[j + 1]
                        sr0, sr1 = float(sin_out[i0]), float(sin_out[i1])
                        same_dir = (sr0 * sr1 >= 0.0) or (max(abs(sr0), abs(sr1)) < 0.2)
                        if (abs(int(nc_out[i1]) - int(nc_out[i0])) == 1 and abs(float(a_out[i1]) - float(a_out[i0])) < 0.35
                                and same_dir):
                            dphi = omega * abs(float(t_out[i1]) - float(t_out[i0]))
                            xi = math.pow(0.75 * dphi, 2.0 / 3.0)
                            if xi > 0.0:
                                s = rf._catastrophe_scale(xi, rf._XI_A2)
                                amp[i0] *= s
                                amp[i1] *= s
                                in_multiplet[[i0, i1]] = True
                                if xi <= rf._XI_A2:
                                    caust[[i0, i1]] = True
                                j += 2
                                continue
                    j += 1
        for k in range(p0, p1):
            zt_k = float(zt_direct[pt_id] if int(fm_out[k]) == 0 else zt[pt_id])
            if (not in_multiplet[k]) and (int(ns_out[k]) + int(nb_out[k]) > 0):
                g_r = abs(float(prof.gradient[int(prof.layer_index(zt_k))]))
                g_loc = max(g_s, g_r)
                if g_loc > 0.0:
                    sin_airy = math.pow(4.0 * g_loc / omega, 1.0 / 3.0)
                    if math.sin(float(abs_a[k])) < sin_airy and abs(float(sin_out[k])) < sin_airy:
                        pk = float(out["p_surface"][k]) if int(ns_out[k]) > 0 else 0.0
                        gb_s = math.sqrt(max(1.0 - (pk * c_surf) * (pk * c_surf), 0.0)) if int(ns_out[k]) > 0 else 0.0
                        gb_b = float(bed_sin[k]) if int(nb_out[k]) > 0 else 0.0
                        gamma_bnd = max(gb_s, gb_b)
                        if gamma_bnd > sin_airy:
                            q_pearcey = rf._PEARCEY_FLOOR * c_s / math.sqrt(4.0 * omega * g_loc * gamma_bnd)
                            q_gk = float(q_go[k])
                            q_max = max(q_gk, q_pearcey)
                            rq = min(q_gk, q_pearcey) / q_max
                            q_eff = q_max * math.pow(1.0 + rq ** 4, 0.25)
                            r_k = float(rng[pt_id])
                            amp[k] = math.sqrt((float(prof.c(zt_k)) / c_s) * math.cos(float(abs_a[k])) / (r_k * q_eff))
                            if q_gk <= q_pearcey:
                                caust[k] = True
            slant_k = math.hypot(float(rng[pt_id]), zt_k - zs)
            cap_amp = caustic_clip / slant_k
            if not (float(amp[k]) <= cap_amp):
                amp[k] = cap_amp
                caust[k] = True
        p0 = p1


# --- ray points ----------------------------------------------------------------------------------------------------

def ray_points(prof, zs: float, a, d0, m, zt, horizontal_range, sec, secs: Sections, n: int = 24):
    """[R, n + 1, 2] (horizontal distance, depth) along each eigenray over its section, at n + 1 evenly spaced distances
    from 0 to R: from the trace's piece starts, the depth at each distance explicit in the layer's arc (S(D), z(D) of
    the module docstring; no bisection). Shared NumPy for both engines (the rays are each engine's)."""
    rr = np.asarray(horizontal_range, dtype=float).ravel()
    o = trace(prof, zs, a, d0, m, zt, sec, secs, record=True)
    br = o["breaks"]                                           # [R, B, 5]
    nr = len(rr)
    frac = np.linspace(0.0, 1.0, n + 1)
    xs = rr[:, None] * frac[None, :]
    bx = np.where(np.isnan(br[..., 0]), np.inf, br[..., 0])
    # the last piece start at or before each sample (piece starts are in travel order, x non-decreasing)
    idx = np.zeros(xs.shape, dtype=int)
    for b in range(br.shape[1]):
        ok = np.isfinite(br[:, b, 2])[:, None] & (bx[:, b][:, None] <= xs)
        idx = np.where(ok, b, idx)
    rows = np.arange(nr)[:, None]
    xa, za, sa, p, gi = (br[rows, idx, k] for k in range(5))
    dd = xs - xa
    s = sa - p * gi * dd
    c_a = np.sqrt(np.maximum(1.0 - sa * sa, 0.0))
    c = np.sqrt(np.maximum(1.0 - s * s, 0.0))
    den = c_a + c
    z = za + dd * (sa + s) / np.where(den > 0.0, den, 1.0)
    z = np.where(np.isfinite(z), z, za)
    z[:, 0] = zs
    z[:, -1] = np.asarray(zt, dtype=float).ravel()
    return np.stack([xs, z], axis=-1)
