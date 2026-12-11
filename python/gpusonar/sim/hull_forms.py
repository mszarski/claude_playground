"""Parametric hull forms as triangle meshes: a small craft and a round-bilge displacement hull (sonar-ba7d).

The owner (2026-12-09): "Build a proper small-craft hull mesh." The procedural `ship_hull` (sim/mesh_targets.py,
unchanged) is wall-sided with a flat bottom: seen from below it returns little, and at exact horizontal beam aspect its
sides are one large plate. These forms are built from sections (stations), so real offsets can be dropped in later:

* `small_craft_hull`: a planing / semi-displacement motor boat: hard chine (or a bilge radius), deadrise rising toward
  the bow, flared topsides, a raked stem, sheer, a transom; optional skeg, shaft, propeller (disc or bladed), rudder
  and a cabin; `waterline_cut` keeps the part below the waterline (a boat afloat) and closes it with a waterplane lid
  that returns nothing (reflection 0) but still hides what is behind it.
* `displacement_hull`: a round-bilge trawler / coaster: bilge radius, flare at the bow, flare or tumblehome along the
  side, raked stem, transom or pointed (cruiser-like) stern; optional deckhouse, cargo hold and mast laid out as
  `ship_hull` lays them out, and the same appendages.

The form tables live in `configs/meshes/hull_forms.yaml` (ours, unconfirmed except the Wigley parent form, eq. 2.14 of
Buttle et al. 2022, arXiv:2205.01870, `confirmed`; see the file). Mesh generation is Python only: both mesh engines
(NumPy and C++, and the CUDA kernel) take the same triangles. Body frame NED: +x bow, +y starboard, +z down; the
waterline at z = 0 for `reference: waterline`, the lowest point at z = 0 for `reference: keel`.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

HULL_FORMS_FILE = "meshes/hull_forms.yaml"
_TABLE_KEYS = ("half_beam", "keel", "sheer", "deadrise_deg", "bilge_radius", "flare_deg")
FORM_KEYS = _TABLE_KEYS + ("section", "stem_rake_deg", "stem_extent", "depth_over_draft", "appendages", "cabin", "wreck")


def hull_forms() -> dict:
    """The form table `configs/meshes/hull_forms.yaml` (first config root that has it)."""
    from ..config import config_dirs, load_yaml
    for root in config_dirs():
        path = Path(root) / HULL_FORMS_FILE
        if path.exists():
            return load_yaml(path)
    raise FileNotFoundError(f"hull form table {HULL_FORMS_FILE} not found under the config roots")


def hull_form(name: str, overrides: dict | None = None) -> dict:
    """The named form with an item's overrides applied (a key of FORM_KEYS replaces the form's; `appendages`,
    `cabin` and `wreck` mappings merge one level down)."""
    forms = hull_forms().get("forms", {})
    if name not in forms:
        raise ValueError(f"hull form {name!r} is not in {HULL_FORMS_FILE} (known: {sorted(forms)})")
    p = copy.deepcopy(forms[name])
    for k, v in (overrides or {}).items():
        if k not in FORM_KEYS:
            raise ValueError(f"hull form: unknown key {k!r}; known {list(FORM_KEYS)}")
        if k in ("appendages", "cabin", "wreck") and isinstance(v, dict) and isinstance(p.get(k), dict):
            for kk, vv in v.items():
                if isinstance(vv, dict) and isinstance(p[k].get(kk), dict):
                    p[k][kk].update(vv)
                else:
                    p[k][kk] = vv
        else:
            p[k] = copy.deepcopy(v)
    if p.get("section", "round_bilge") not in ("round_bilge", "wigley"):
        raise ValueError("hull form: section must be 'round_bilge' or 'wigley'")
    return p


# --- station tables ---------------------------------------------------------------------------------------------

def _pchip(xk: np.ndarray, yk: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Monotone piecewise-cubic Hermite interpolation (Fritsch and Carlson 1980, the standard PCHIP slopes; `ours` as
    coded): no overshoot between table values, so a half-breadth table never dips below zero or bulges past its
    points. Constant beyond the ends."""
    xk, yk = np.asarray(xk, dtype=float), np.asarray(yk, dtype=float)
    x = np.clip(np.asarray(x, dtype=float), xk[0], xk[-1])
    if len(xk) == 1:
        return np.full(x.shape, yk[0])
    h = np.diff(xk)
    if np.any(h <= 0.0):
        raise ValueError("hull form table: stations must increase")
    delta = np.diff(yk) / h
    d = np.zeros_like(yk)
    if len(xk) == 2:
        d[:] = delta[0]
    else:
        for i in range(1, len(xk) - 1):
            if delta[i - 1] * delta[i] > 0.0:
                w1, w2 = 2.0 * h[i] + h[i - 1], h[i] + 2.0 * h[i - 1]
                d[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])
        for j, hh, hn, dl, dn in ((0, h[0], h[1], delta[0], delta[1]), (-1, h[-1], h[-2], delta[-1], delta[-2])):
            e = ((2.0 * hh + hn) * dl - hh * dn) / (hh + hn)
            if np.sign(e) != np.sign(dl):
                e = 0.0
            elif np.sign(dl) != np.sign(dn) and abs(e) > abs(3.0 * dl):
                e = 3.0 * dl
            d[j] = e
    i = np.clip(np.searchsorted(xk, x, side="right") - 1, 0, len(xk) - 2)
    t = (x - xk[i]) / h[i]
    t2, t3 = t * t, t * t * t
    return ((2 * t3 - 3 * t2 + 1) * yk[i] + (t3 - 2 * t2 + t) * h[i] * d[i]
            + (-2 * t3 + 3 * t2) * yk[i + 1] + (t3 - t2) * h[i] * d[i + 1])


def wigley_half_beam(u, parallel_fwd: float = 0.0, parallel_aft: float = 0.0, transom: float = 0.0) -> np.ndarray:
    """Half-breadth over B/2 at station u (0 stern, 1 bow): Wigley's 1 - 4 x^2 (Buttle et al. 2022, eq. 2.14,
    `confirmed`) when there is no parallel middle body and no transom; otherwise (ours) the parabola runs from the
    end of the parallel middle body (`parallel_*` in half-lengths) to the stem, and aft to the stern where `transom`
    of the half-breadth is kept (with parallel_aft = 1 and transom = 1: the transom-stern variant, eq. 2.15)."""
    xi = 2.0 * np.asarray(u, dtype=float) - 1.0                   # -1 stern .. +1 bow
    pf, pa, tr = float(parallel_fwd), float(parallel_aft), float(transom)
    fwd = np.clip((xi - pf) / max(1.0 - pf, 1e-12), 0.0, 1.0)
    aft = np.clip((-xi - pa) / max(1.0 - pa, 1e-12), 0.0, 1.0)
    out = np.where(xi >= 0.0, 1.0 - fwd ** 2, tr + (1.0 - tr) * (1.0 - aft ** 2))
    return np.where(xi >= 1.0 - 1e-12, 0.0, out)


def station_curve(spec, u) -> np.ndarray:
    """A form table at stations u: [[u, value], ...] (PCHIP), a single number (constant), or {model: wigley, ...}."""
    u = np.asarray(u, dtype=float)
    if isinstance(spec, dict):
        spec = dict(spec)
        if spec.pop("model", None) != "wigley":
            raise ValueError("hull form table: a mapping must be {model: wigley, parallel_fwd, parallel_aft, transom}")
        return wigley_half_beam(u, **{k: float(v) for k, v in spec.items()})
    if np.isscalar(spec):
        return np.full(u.shape, float(spec))
    arr = np.asarray(spec, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("hull form table: [[u, value], ...]")
    return _pchip(arr[:, 0], arr[:, 1], u)


# --- the shell ---------------------------------------------------------------------------------------------------

class _Shell:
    """The hull surface (u along, w round the section from the keel (0) to the deck edge (1)) of one form."""

    def __init__(self, L: float, B: float, T: float, D: float, p: dict):
        self.L, self.B, self.T, self.D, self.p = float(L), float(B), float(T), float(D), p
        if not (L > 0 and B > 0 and T > 0 and D >= T):
            raise ValueError("hull form: need length, beam, draft > 0 and depth >= draft")
        self.section = p.get("section", "round_bilge")
        us = np.linspace(0.0, 1.0, 201)
        self.has_arc = self.section == "round_bilge" and float(np.max(station_curve(p["bilge_radius"], us))) > 0.0
        self.has_freeboard = (self.D - self.T) > 0.0
        self.rake = np.tan(np.radians(float(p.get("stem_rake_deg", 0.0))))
        self.extent = float(p.get("stem_extent", 0.12))
        if self.section == "wigley":
            self.breaks = [0.0, 0.75, 1.0] if self.has_freeboard else [0.0, 1.0]
        elif self.has_arc:
            self.breaks = [0.0, 0.35, 0.55, 1.0]
        else:
            self.breaks = [0.0, 0.5, 1.0]

    def stations(self, u):
        p, u = self.p, np.asarray(u, dtype=float)
        b = 0.5 * self.B * np.maximum(station_curve(p["half_beam"], u), 0.0)
        t = self.T * station_curve(p["keel"], u)
        zt = -(self.D - self.T) * station_curve(p["sheer"], u)
        beta = np.radians(station_curve(p["deadrise_deg"], u))
        r = self.T * np.maximum(station_curve(p["bilge_radius"], u), 0.0)
        phi = np.radians(station_curve(p["flare_deg"], u))
        # the flare fades out over the last few per cent of half-breadth so that the stem closes to a line (ours)
        phi = phi * np.clip(b / (0.075 * self.B), 0.0, 1.0)
        return b, t, zt, beta, r, phi

    def section_yz(self, U, W):
        """(y >= 0, z) of the starboard section at (U, W) (broadcast arrays)."""
        U, W = np.broadcast_arrays(np.asarray(U, dtype=float), np.asarray(W, dtype=float))
        b, t, zt, beta, r, phi = self.stations(U)
        if self.section == "wigley":
            ww = self.breaks[1]
            s = np.clip(W / ww, 0.0, 1.0)
            z_lo = t * (1.0 - s)                                   # keel (s=0) to the waterline (s=1)
            y_lo = b * (1.0 - (z_lo / np.maximum(t, 1e-300)) ** 2)
            if not self.has_freeboard:
                return y_lo, z_lo
            q = np.clip((W - ww) / (1.0 - ww), 0.0, 1.0)
            z_hi = q * zt
            y_hi = b + (-z_hi) * np.tan(phi)
            return np.where(W <= ww, y_lo, y_hi), np.where(W <= ww, z_lo, z_hi)
        cb, sb, cp, sp = np.cos(beta), np.sin(beta), np.cos(phi), np.sin(phi)
        zc = t - b * np.tan(beta)                                 # chine (hard corner) before the fillet
        zc = np.maximum(zc, zt)                                   # never above the deck edge
        len_b = np.hypot(b, t - zc)
        len_s = np.maximum(zc - zt, 0.0) / np.maximum(cp, 1e-12)
        theta = 0.5 * np.pi - beta - phi
        if np.any(theta <= 0.0):
            raise ValueError("hull form: deadrise + flare must stay under 90 degrees")
        lt = np.minimum(r * np.tan(0.5 * theta), 0.45 * np.minimum(len_b, len_s))
        r_eff = lt / np.maximum(np.tan(0.5 * theta), 1e-12)
        # In (y, up = -z): bottom direction d1 = (cb, sb), side direction d2 = (sp, cp).
        cy, cu = b, -zc
        t1y, t1u = cy - cb * lt, cu - sb * lt
        t2y, t2u = cy + sp * lt, cu + cp * lt
        topy, topu = b + (zc - zt) * np.tan(phi), -zt
        w1, w2 = (self.breaks[1], self.breaks[2]) if self.has_arc else (self.breaks[1], self.breaks[1])
        # bottom: keel (0, -t) -> T1
        s = np.clip(W / w1, 0.0, 1.0)
        y = s * t1y
        up = -t + s * (t1u + t)
        if self.has_arc:
            oy, ou = t1y - sb * r_eff, t1u + cb * r_eff
            a = (beta - 0.5 * np.pi) + np.clip((W - w1) / (w2 - w1), 0.0, 1.0) * theta
            ay, au = oy + r_eff * np.cos(a), ou + r_eff * np.sin(a)
            arc = (W > w1) & (W <= w2)
            y, up = np.where(arc, ay, y), np.where(arc, au, up)
        q = np.clip((W - w2) / (1.0 - w2), 0.0, 1.0)
        side = W > w2
        y = np.where(side, t2y + q * (topy - t2y), y)
        up = np.where(side, t2u + q * (topu - t2u), up)
        return np.maximum(y, 0.0), -up

    def x_of(self, U, Z):
        """Station x with the stem rake: forward above the waterline, cut back below it, faded in over the bow."""
        s = np.clip((np.asarray(U, dtype=float) - (1.0 - self.extent)) / max(self.extent, 1e-12), 0.0, 1.0)
        return (np.asarray(U, dtype=float) - 0.5) * self.L + s * (-np.asarray(Z, dtype=float)) * self.rake

    def __call__(self, U, W):
        y, z = self.section_yz(U, W)
        x = self.x_of(U, z)
        return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def _grid(breaks, n: int) -> np.ndarray:
    """Parameter samples with every break point included, about n intervals in all."""
    out = []
    for a, b in zip(breaks[:-1], breaks[1:]):
        k = max(2, int(round(n * (b - a))))
        out.append(np.linspace(a, b, k + 1)[:-1])
    out.append([breaks[-1]])
    return np.concatenate(out)


def _orient(tris: np.ndarray, verts: np.ndarray, want: np.ndarray) -> np.ndarray:
    """Flip triangles whose normal points against `want` (per-triangle or one vector)."""
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    if len(tris) == 0:
        return tris
    n = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    flip = np.einsum("ij,ij->i", n, np.broadcast_to(want, n.shape)) < 0.0
    tris = tris.copy()
    tris[flip] = tris[flip][:, [0, 2, 1]]
    return tris


def hull_shell(L, B, T, D, p: dict, *, n_stations: int = 24, n_girth: int = 12,
               max_sagitta_m: float | None = None, hold: tuple | None = None):
    """Closed hull (shell, deck, transom) as (vertices, faces, shell): the station grid starts at `n_stations` x
    `n_girth` and is bisected where a facet leaves the surface by more than `max_sagitta_m` (`_refine_tensor_grid`).
    `hold` = (x0, x1, half_width): deck strips whose middle lies in that span are split into walkways beside it (the
    hold itself is built by the caller), as `ship_hull` does; the deck is then open there by design."""
    from .mesh_targets import _refine_tensor_grid
    sh = _Shell(L, B, T, D, p)
    u = np.linspace(0.0, 1.0, max(int(n_stations), 8) + 1)
    w = _grid(sh.breaks, max(int(n_girth), 4))
    if max_sagitta_m is not None:
        u, w = _refine_tensor_grid(sh, u, w, float(max_sagitta_m))
        # keep the section's break points (the chine and the ends of the fillet) as grid lines
        w = np.unique(np.concatenate([w, sh.breaks]))
    UU, WW = np.meshgrid(u, w, indexing="ij")
    P = sh(UU, WW)                                            # [nu, nw, 3]
    nu, nw = P.shape[0], P.shape[1]
    stb = P.reshape(-1, 3)
    prt = stb * np.array([1.0, -1.0, 1.0])
    # deck centre line points (one per station)
    top = P[:, -1, :]
    ctr = np.column_stack([top[:, 0], np.zeros(nu), top[:, 2]])
    verts = np.vstack([stb, prt, ctr])
    n_g = nu * nw

    def sid(i, k):
        return i * nw + k

    faces = []
    for i in range(nu - 1):
        for k in range(nw - 1):
            s00, s10, s01, s11 = sid(i, k), sid(i + 1, k), sid(i, k + 1), sid(i + 1, k + 1)
            faces += [[s00, s10, s11], [s00, s11, s01]]
            faces += [[n_g + s00, n_g + s11, n_g + s10], [n_g + s00, n_g + s01, n_g + s11]]
    shell_f = np.asarray(faces, dtype=np.int64)
    # deck: strips from port edge through the centre line to the starboard edge (outward normal -z)
    deck = []
    for i in range(nu - 1):
        sa, sb_, pa, pb = sid(i, nw - 1), sid(i + 1, nw - 1), n_g + sid(i, nw - 1), n_g + sid(i + 1, nw - 1)
        ca, cb = 2 * n_g + i, 2 * n_g + i + 1
        if hold is not None:
            xm = 0.5 * (top[i, 0] + top[i + 1, 0])
            x0, x1, hw = hold
            if x0 < xm < x1 and min(top[i, 1], top[i + 1, 1]) > hw + 0.05:
                base = len(verts) + 0
                extra = np.array([[top[i, 0], -hw, top[i, 2]], [top[i + 1, 0], -hw, top[i + 1, 2]],
                                  [top[i, 0], hw, top[i, 2]], [top[i + 1, 0], hw, top[i + 1, 2]]])
                verts = np.vstack([verts, extra])
                deck += [[pa, base, base + 1], [pa, base + 1, pb], [base + 2, sa, sb_], [base + 2, sb_, base + 3]]
                continue
        deck += [[pa, ca, cb], [pa, cb, pb], [ca, sa, sb_], [ca, sb_, cb]]
    deck_f = _orient(deck, verts, np.array([0.0, 0.0, -1.0]))
    # transom: a fan from the deck centre at the stern over the starboard and port sections (outward -x)
    tr = []
    if P[0, :, 1].max() > 1e-9:
        c0 = 2 * n_g
        for k in range(nw - 1):
            tr += [[c0, sid(0, k), sid(0, k + 1)], [c0, n_g + sid(0, k), n_g + sid(0, k + 1)]]
    tr_f = _orient(tr, verts, np.array([-1.0, 0.0, 0.0]))
    all_f = np.vstack([shell_f, deck_f, tr_f]) if len(tr_f) else np.vstack([shell_f, deck_f])
    return verts, all_f, sh


# --- clipping at the waterline -------------------------------------------------------------------------------------

def _triangulate_loop(xy: np.ndarray) -> list[list[int]]:
    """Ear clipping of a simple polygon (indices into `xy`, counter-clockwise or clockwise); `ours`, O(n^2)."""
    idx = list(range(len(xy)))
    area = 0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1])
    sgn = 1.0 if area > 0.0 else -1.0
    out = []
    guard = 0
    while len(idx) > 3 and guard < 10 * len(xy) * len(xy):
        guard += 1
        n = len(idx)
        pts = xy[idx]
        prv, nxt = np.roll(pts, 1, axis=0), np.roll(pts, -1, axis=0)
        cross = (pts[:, 0] - prv[:, 0]) * (nxt[:, 1] - pts[:, 1]) - (pts[:, 1] - prv[:, 1]) * (nxt[:, 0] - pts[:, 0])
        convex = sgn * cross > 1e-15
        cut = None
        for j in np.argsort(-sgn * cross):                    # the fattest convex corner first
            if not convex[j]:
                continue
            a, b, c = prv[j], pts[j], nxt[j]
            others = np.delete(np.arange(n), [(j - 1) % n, j, (j + 1) % n])
            q = pts[others]
            d1 = (b[0] - a[0]) * (q[:, 1] - a[1]) - (b[1] - a[1]) * (q[:, 0] - a[0])
            d2 = (c[0] - b[0]) * (q[:, 1] - b[1]) - (c[1] - b[1]) * (q[:, 0] - b[0])
            d3 = (a[0] - c[0]) * (q[:, 1] - c[1]) - (a[1] - c[1]) * (q[:, 0] - c[0])
            inside = (sgn * d1 >= -1e-15) & (sgn * d2 >= -1e-15) & (sgn * d3 >= -1e-15)
            # a vertex sitting on the ear's corner (a repeated point) does not block it
            same = np.all(np.isclose(q, a) | np.isclose(q, b) | np.isclose(q, c), axis=1)
            if not np.any(inside & ~same):
                cut = j
                break
        if cut is None:                                        # degenerate rest: fan it
            break
        out.append([idx[(cut - 1) % n], idx[cut], idx[(cut + 1) % n]])
        del idx[cut]
    for j in range(1, len(idx) - 1):
        out.append([idx[0], idx[j], idx[j + 1]])
    return out


def clip_below_waterline(verts: np.ndarray, faces: np.ndarray, refl: np.ndarray, *, lid_reflection: complex = 0.0,
                         eps: float = 1e-9):
    """Keep the part of a closed mesh at z >= 0 (NED: in the water) and close the cut with a waterplane lid (normal
    -z) of reflection `lid_reflection` (default 0: the lid returns nothing but still blocks rays, so the boat stays a
    closed body for shadowing and SBR). Returns (vertices, faces, reflection). `ours`."""
    v = np.asarray(verts, dtype=float).copy()
    v[np.abs(v[:, 2]) < eps, 2] = 0.0
    new_v = [v]
    n_v = len(v)
    cache: dict = {}

    def cut(a, b):
        key = (min(a, b), max(a, b))
        if key not in cache:
            pa, pb = v[a], v[b]
            s = pa[2] / (pa[2] - pb[2])
            p = pa + s * (pb - pa)
            p[2] = 0.0
            nonlocal n_v
            new_v.append(p[None, :])
            cache[key] = n_v
            n_v += 1
        return cache[key]

    out_f, out_r = [], []
    z = v[:, 2]
    for f, r in zip(faces, refl):
        zf = z[f]
        if np.all(zf >= 0.0):
            out_f.append(list(f))
            out_r.append(r)
            continue
        if np.all(zf <= 0.0):
            continue
        poly = []
        for j in range(3):
            a, b = int(f[j]), int(f[(j + 1) % 3])
            ina, inb = z[a] >= 0.0, z[b] >= 0.0
            if ina:
                poly.append(a)
            if (z[a] > 0.0 and z[b] < 0.0) or (z[a] < 0.0 and z[b] > 0.0):
                poly.append(cut(a, b))
        for j in range(1, len(poly) - 1):
            out_f.append([poly[0], poly[j], poly[j + 1]])
            out_r.append(r)
    V = np.vstack(new_v)
    F = np.asarray(out_f, dtype=np.int64)
    used = np.unique(F)
    remap = np.full(len(V), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    V, F = V[used], remap[F]
    R = np.asarray(out_r, dtype=np.complex128)
    from .mesh_targets import _deduplicate_vertices
    V, F = _deduplicate_vertices(V, F)
    a2 = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    keep = (a2 > 1e-14) & (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    F, R = F[keep], R[keep]
    # open directed edges -> loops; the lid runs each boundary edge the other way
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    und = np.sort(e, axis=1)
    _, inv, cnt = np.unique(und, axis=0, return_inverse=True, return_counts=True)
    open_e = e[cnt[inv.ravel()] == 1]
    nxt = {int(b): int(a) for a, b in open_e}                 # reversed: b -> a
    lids = []
    seen = set()
    for start in list(nxt):
        if start in seen:
            continue
        loop, cur = [], start
        while cur not in seen and cur in nxt:
            seen.add(cur)
            loop.append(cur)
            cur = nxt[cur]
        if len(loop) >= 3:
            for tri in _triangulate_loop(V[loop][:, :2]):
                lids.append([loop[tri[0]], loop[tri[1]], loop[tri[2]]])
    if lids:
        L = np.asarray(lids, dtype=np.int64)
        # orientation follows the reversed boundary; it must face up (-z)
        L = _orient(L, V, np.array([0.0, 0.0, -1.0]))
        F = np.vstack([F, L])
        R = np.concatenate([R, np.full(len(L), complex(lid_reflection))])
    return V, F, R


# --- parts ----------------------------------------------------------------------------------------------------------

def _box(cls, x0, x1, y0, y1, z0, z1, refl):
    return cls.box(x1 - x0, y1 - y0, z1 - z0, centre=(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)), reflection=refl)


def _open_box_walls(cls, x0, x1, y0, y1, z_lo, z_hi, *, refl, inward=False, cap_z=None, nx=3, ny=2, nz=2):
    """Vertical 4-wall collar between z_lo and z_hi with an optional horizontal cap (the same parts as `ship_hull`'s
    deckhouse, coaming and hold; copied here so that `ship_hull` stays untouched)."""
    xs, ys, zs = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1), np.linspace(z_lo, z_hi, nz + 1)
    sub = []

    def patch(uv, vv, fn, want):
        uu, ww = np.meshgrid(uv, vv, indexing="ij")
        pts = fn(uu, ww).reshape(-1, 3)
        nu_, nv_ = len(uv), len(vv)
        tri = []
        for iu in range(nu_ - 1):
            for iv in range(nv_ - 1):
                a0, a1, a2, a3 = iu * nv_ + iv, (iu + 1) * nv_ + iv, (iu + 1) * nv_ + iv + 1, iu * nv_ + iv + 1
                tri += [[a0, a1, a2], [a0, a2, a3]]
        return cls(pts, _orient(tri, pts, want), reflection=refl)

    walls = [(xs, zs, lambda a, b: np.stack([a, np.full_like(a, y0), b], -1), [0.0, -1.0, 0.0]),
             (xs, zs, lambda a, b: np.stack([a, np.full_like(a, y1), b], -1), [0.0, 1.0, 0.0]),
             (ys, zs, lambda a, b: np.stack([np.full_like(a, x0), a, b], -1), [-1.0, 0.0, 0.0]),
             (ys, zs, lambda a, b: np.stack([np.full_like(a, x1), a, b], -1), [1.0, 0.0, 0.0])]
    for uv, vv, fn, want in walls:
        want = -np.asarray(want) if inward else np.asarray(want)
        sub.append(patch(uv, vv, fn, want))
    if cap_z is not None:
        sub.append(patch(xs, ys, lambda a, b: np.stack([a, b, np.full_like(a, cap_z)], -1), np.array([0.0, 0.0, -1.0])))
    return cls.merge(sub)


def _blade(cls, hub_r, tip_r, chord, thick, pitch_deg, angle, centre, refl):
    """One flat propeller blade: a thin box from the hub to the tip, turned by its pitch about its own radial axis and
    set at `angle` round the shaft (x) axis (`ours`: a flat-plate blade, no camber or skew)."""
    m = cls.box(thick, chord, tip_r - hub_r, centre=(0.0, 0.0, -0.5 * (hub_r + tip_r)), reflection=refl)
    p = np.radians(pitch_deg)
    rz = np.array([[np.cos(p), -np.sin(p), 0.0], [np.sin(p), np.cos(p), 0.0], [0.0, 0.0, 1.0]])
    ca, sa = np.cos(angle), np.sin(angle)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]])
    return m.transformed(origin=centre, rotation=rx @ rz)


def naca00_half_thickness(xi, t_over_c: float) -> np.ndarray:
    """Half-thickness over the chord of a symmetric NACA four-digit section at xi = x / c from the leading edge, the
    closed-trailing-edge form: 5 t (0.2969 sqrt(xi) - 0.1260 xi - 0.3516 xi^2 + 0.2843 xi^3 - 0.1036 xi^4) (Jacobs,
    Ward and Pinkerton 1933, NACA Report 460, `unconfirmed`: not read here, the standard textbook form; the last
    coefficient -0.1036 in place of -0.1015 closes the trailing edge, `via secondary`)."""
    xi = np.clip(np.asarray(xi, dtype=float), 0.0, 1.0)
    return 5.0 * float(t_over_c) * (0.2969 * np.sqrt(xi) - 0.1260 * xi - 0.3516 * xi ** 2 + 0.2843 * xi ** 3
                                    - 0.1036 * xi ** 4)


def _foil(cls, x_le, chord, z0, z1, t_over_c, refl, sag=None):
    """A vertical extruded symmetric foil (a skeg, keel or rudder; `ours`: no taper, sweep or tip shape): the NACA
    section in the (x, y) plane, leading edge at x_le pointing +x, from z0 to z1, closed by flat top and bottom caps.
    A foil and not a flat plate: its sides are curved in plan, so at beam aspect it returns from a line, not a plate."""
    n = 48
    if sag is not None:
        # chord points enough that the chord between samples leaves the section by at most `sag` near mid-chord
        r_min = chord / max(10.0 * float(t_over_c), 1e-6)            # a rough radius of curvature there (ours)
        n = max(n, int(np.ceil(np.pi * chord / np.sqrt(8.0 * r_min * float(sag)) / 4.0)))
    beta = np.linspace(0.0, np.pi, n + 1)
    xi = 0.5 * (1.0 - np.cos(beta))                                   # cosine spacing, dense at both ends
    yh = naca00_half_thickness(xi, t_over_c) * chord
    yh[0] = yh[-1] = 0.0
    xs = x_le - xi * chord
    ring = np.vstack([np.column_stack([xs, yh]), np.column_stack([xs[-2:0:-1], -yh[-2:0:-1]])])   # closed outline
    m_ = len(ring)
    top = np.column_stack([ring, np.full(m_, z0)])
    bot = np.column_stack([ring, np.full(m_, z1)])
    c = ring.mean(axis=0)
    verts = np.vstack([top, bot, [[c[0], c[1], z0], [c[0], c[1], z1]]])
    faces = []
    for i in range(m_):
        j = (i + 1) % m_
        faces += [[i, j, m_ + j], [i, m_ + j, m_ + i], [2 * m_, j, i], [2 * m_ + 1, m_ + i, m_ + j]]
    f = np.asarray(faces, dtype=np.int64)
    m = cls(verts, f, reflection=refl)
    # orient outward from the foil's own axis (the section is convex)
    centre = np.array([c[0], c[1], 0.5 * (z0 + z1)])
    want = m.centroids - centre
    return cls(verts, _orient(f, verts, want), reflection=refl)


def _appendages(cls, sh: _Shell, p: dict, refl, *, keel: bool, rudder: bool, shaft: bool, propeller: str | None,
                sag: float | None) -> list:
    """Skeg, shaft, propeller and rudder as closed solids under the stern (each its own closed shell; their tops sink
    into the hull, which hides them)."""
    from .mesh_targets import TriangleMesh
    a = p.get("appendages") or {}
    L, T = sh.L, sh.T
    parts = []

    def keel_z(u):
        return float(sh.stations(np.array([u]))[1][0])

    def x_at(u):
        return (u - 0.5) * L

    sk = a.get("skeg", {})
    if keel and sk:
        u0, u1 = float(sk["x0"]), float(sk["x1"])
        zk = max(keel_z(u0), keel_z(u1))
        parts.append(_foil(cls, x_at(u1), (u1 - u0) * L, zk - 0.15 * T, zk + float(sk["depth"]) * T,
                           float(sk["thickness"]), refl, sag))
    pr, sf, ru = a.get("propeller", {}), a.get("shaft", {}), a.get("rudder", {})
    dia = float(pr.get("diameter", 0.6)) * T
    up = float(sf.get("x_prop", 0.06))
    hub_x = x_at(up)
    hub_z = keel_z(up) + 0.55 * dia                            # the disc's top just under the keel line
    if shaft and sf:
        ue = float(sf["x_exit"])
        p0 = np.array([x_at(ue), 0.0, keel_z(ue) - 0.05 * T])
        p1 = np.array([hub_x, 0.0, hub_z])
        ax = p1 - p0
        parts.append(TriangleMesh.cylinder_hull(float(np.linalg.norm(ax)), float(sf["radius_m"]), n_azimuth=8,
                                                axis=ax, centre=0.5 * (p0 + p1), reflection=refl, max_sagitta_m=sag))
    if propeller:
        r_tip = 0.5 * dia
        r_hub = float(pr.get("hub", 0.22)) * r_tip
        hub_len = max(float(pr.get("chord", 0.3)) * dia * 0.8, 2.0 * float(pr.get("thickness_m", 0.012)))
        if propeller == "disc":
            parts.append(TriangleMesh.cylinder_hull(max(float(pr.get("thickness_m", 0.012)) * 3.0, 0.02), r_tip,
                                                    n_azimuth=16, centre=(hub_x, 0.0, hub_z), reflection=refl,
                                                    max_sagitta_m=sag))
        elif propeller == "bladed":
            parts.append(TriangleMesh.cylinder_hull(hub_len, r_hub, n_azimuth=10, centre=(hub_x, 0.0, hub_z),
                                                    reflection=refl, max_sagitta_m=sag))
            nb = int(pr.get("blades", 3))
            for j in range(nb):
                parts.append(_blade(cls, 0.8 * r_hub, r_tip, float(pr.get("chord", 0.3)) * dia,
                                    float(pr.get("thickness_m", 0.012)), float(pr.get("pitch_deg", 25.0)),
                                    2.0 * np.pi * j / nb, np.array([hub_x, 0.0, hub_z]), refl))
        else:
            raise ValueError("hull: propeller must be 'disc', 'bladed' or false")
    if rudder and ru:
        ur = float(ru["x"])
        chord = float(ru["chord"]) * L
        h = float(ru["height"]) * dia
        xr0 = x_at(ur) - chord
        zr0 = keel_z(max(ur, 0.0)) - 0.25 * T
        parts.append(_foil(cls, xr0 + chord, chord, zr0, hub_z + 0.5 * h, float(ru["thickness"]), refl, sag))
    return parts


def build_hull(cls, kind: str, *, length_m: float, beam_m: float, draft_m: float | None = None,
               depth_m: float | None = None, form: str | None = None, form_overrides: dict | None = None,
               keel: bool = False, rudder: bool = False, shaft: bool = False, propeller=False, cabin: bool = False,
               deckhouse: bool = False, cargo_hold: bool = False, mast: bool = False, deckhouse_position: str = "aft",
               waterline_cut: bool = False, reference: str = "waterline", n_stations: int = 24, n_girth: int = 12,
               reflection: complex = 1.0, max_sagitta_m: float | None = None):
    """Build a hull form (see the module docstring); `kind` is `small_craft` or `displacement` (and names the default
    form). For a displacement hull with only `depth_m`, the draft is depth / depth_over_draft (the form's)."""
    from .mesh_targets import TriangleMesh
    if reference not in ("waterline", "keel", "deck"):
        raise ValueError("hull: reference must be 'waterline', 'keel' or 'deck'")
    p = hull_form(form or kind, form_overrides)
    L, B = float(length_m), float(beam_m)
    ratio = float(p.get("depth_over_draft", 1.6))
    if draft_m is None and depth_m is None:
        raise ValueError("hull: give draft_m or depth_m")
    T = float(draft_m) if draft_m is not None else float(depth_m) / ratio
    D = float(depth_m) if depth_m is not None else T * ratio
    sag = None if max_sagitta_m is None else float(max_sagitta_m)
    refl = complex(reflection)
    hold = None
    if deckhouse_position not in ("aft", "midship"):
        raise ValueError("hull: deckhouse_position must be 'aft' or 'midship'")
    if deckhouse_position == "midship" and cargo_hold and deckhouse:
        raise ValueError("hull: a midship deckhouse takes the place of the cargo hold; set cargo_hold: false")
    hold_x0, hold_x1, hold_hw = -0.02 * L, 0.28 * L, 0.27 * B
    if cargo_hold:
        hold = (hold_x0, hold_x1, hold_hw)
    verts, faces, sh = hull_shell(L, B, T, D, p, n_stations=n_stations, n_girth=n_girth, max_sagitta_m=sag, hold=hold)
    hull = cls(verts, faces, reflection=refl)
    parts = [hull]
    parts += _appendages(cls, sh, p, refl, keel=keel, rudder=rudder, shaft=shaft,
                         propeller=(propeller if propeller else None), sag=sag)

    def deck_z(x):
        u = np.clip(np.asarray(x, dtype=float) / L + 0.5, 0.0, 1.0)
        return sh.stations(u)[2]

    if cabin:
        c = p.get("cabin") or {}
        x0, x1 = (float(c["x0"]) - 0.5) * L, (float(c["x1"]) - 0.5) * L
        zl = float(np.max(deck_z(np.linspace(x0, x1, 9)))) + 0.05 * T
        hw = 0.5 * float(c["width"]) * B
        z_top = float(deck_z(0.5 * (x0 + x1))) - float(c["height"]) * (D - T)
        parts.append(_box(cls, x0, x1, -hw, hw, z_top, zl, refl))
    zd = float(deck_z(0.0))
    if cargo_hold:
        coam_h, hold_drop, wall_t = 0.16 * (D), 0.42 * (D), 0.035 * B
        zh = float(np.max(deck_z(np.linspace(hold_x0, hold_x1, 9))))
        parts.append(_open_box_walls(cls, hold_x0 - wall_t, hold_x1 + wall_t, -hold_hw - wall_t, hold_hw + wall_t,
                                     zh, zd - coam_h, refl=refl, nx=5, ny=3, nz=1))
        parts.append(_open_box_walls(cls, hold_x0, hold_x1, -hold_hw, hold_hw, zd + hold_drop, zd - coam_h,
                                     refl=refl, inward=True, cap_z=zd + hold_drop, nx=5, ny=3, nz=2))
    dx = 0.0 if deckhouse_position == "aft" else 0.21 * L
    mast_x = -0.16 * L + dx
    mast_base = zd
    if deckhouse:
        h1, h2 = 0.46 * D, 0.34 * D
        xa, xb = -0.34 * L + dx, -0.08 * L + dx
        zl = float(np.max(deck_z(np.linspace(xa, xb, 9))))
        zm = float(deck_z(0.5 * (xa + xb)))
        parts.append(_open_box_walls(cls, xa, xb, -0.32 * B, 0.32 * B, zl, zm - h1, refl=refl, cap_z=zm - h1,
                                     nx=5, ny=4, nz=2))
        parts.append(_open_box_walls(cls, -0.24 * L + dx, -0.10 * L + dx, -0.24 * B, 0.24 * B, zm - h1, zm - h1 - h2,
                                     refl=refl, cap_z=zm - h1 - h2, nx=3, ny=3, nz=2))
        mast_base = zm - h1 - h2
    if mast:
        mh = 0.65 * D
        parts.append(TriangleMesh.cylinder_hull(mh, max(0.022 * B, 0.08), n_azimuth=10, axis=(0.0, 0.0, -1.0),
                                                centre=(mast_x, 0.0, mast_base - 0.5 * mh), reflection=refl,
                                                max_sagitta_m=sag))
        parts.append(TriangleMesh.cylinder_hull(0.32 * B, max(0.012 * B, 0.05), n_azimuth=8, axis=(0.0, 1.0, 0.0),
                                                centre=(mast_x, 0.0, mast_base - 0.78 * mh), reflection=refl,
                                                max_sagitta_m=sag))
    merged = TriangleMesh.merge(parts)
    keep = merged.areas > 1e-12
    # a face and its mirror image on the centre plane (a zero-thickness fin where the keel line meets a stem without
    # rake) cancel: both copies go
    key = np.sort(merged.faces, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    keep &= cnt[inv.ravel()] == 1
    if not np.all(keep):
        merged = cls(merged.vertices, merged.faces[keep], reflection=merged.reflection[keep])
    if waterline_cut:
        V, F, R = clip_below_waterline(merged.vertices, merged.faces, merged.reflection)
        merged = cls(V, F, reflection=R)
    if reference == "keel":
        merged = merged.transformed(origin=(0.0, 0.0, -float(merged.vertices[:, 2].max())))
    elif reference == "deck":
        merged = merged.transformed(origin=(0.0, 0.0, -zd))
    return merged


def clip_above_bed(verts: np.ndarray, faces: np.ndarray, refl: np.ndarray, *, z_bed: float = 0.0, eps: float = 1e-9):
    """Keep the part of a mesh at z <= z_bed (NED: above the seabed) and clip triangles crossing z = z_bed.
    Unlike `clip_below_waterline`, no lid is added (the open wreck sits on the seabed `seafloor` item). `ours`."""
    v = np.asarray(verts, dtype=float).copy()
    zb = float(z_bed)
    v[np.abs(v[:, 2] - zb) < eps, 2] = zb
    z = v[:, 2] - zb
    new_v = [v]
    n_v = len(v)
    cache: dict = {}

    def cut(a: int, b: int) -> int:
        key = (min(a, b), max(a, b))
        if key not in cache:
            pa, pb = v[a], v[b]
            s = (pa[2] - zb) / (pa[2] - pb[2])
            p = pa + s * (pb - pa)
            p[2] = zb
            nonlocal n_v
            new_v.append(p[None, :])
            cache[key] = n_v
            n_v += 1
        return cache[key]

    out_f, out_r = [], []
    for f, r in zip(faces, refl):
        zf = z[f]
        if np.all(zf <= 0.0):
            out_f.append([int(f[0]), int(f[1]), int(f[2])])
            out_r.append(r)
            continue
        if np.all(zf >= 0.0):
            continue
        poly = []
        for j in range(3):
            a, b = int(f[j]), int(f[(j + 1) % 3])
            if z[a] <= 0.0:
                poly.append(a)
            if (z[a] < 0.0 and z[b] > 0.0) or (z[a] > 0.0 and z[b] < 0.0):
                poly.append(cut(a, b))
        for j in range(1, len(poly) - 1):
            out_f.append([poly[0], poly[j], poly[j + 1]])
            out_r.append(r)

    if not out_f:
        return np.zeros((0, 3), dtype=float), np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.complex128)
    V = np.vstack(new_v)
    F = np.asarray(out_f, dtype=np.int64)
    used = np.unique(F)
    remap = np.full(len(V), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    V, F = V[used], remap[F]
    R = np.asarray(out_r, dtype=np.complex128)
    a2 = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    keep = (a2 > 1e-14) & (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    return V, F[keep], R[keep]


def _closed_grid_strip(cls, p_out: np.ndarray, p_in: np.ndarray, refl: complex):
    """Closed outward-oriented 3-D shell strip between `p_out` [nu, nw, 3] and `p_in` [nu, nw, 3]. `ours`."""
    nu, nw, _ = p_out.shape
    verts = np.vstack([p_out.reshape(-1, 3), p_in.reshape(-1, 3)])
    n_p = nu * nw

    def pid(i: int, k: int) -> int:
        return i * nw + k

    # Opposite main faces
    f_out, w_out = [], []
    f_in, w_in = [], []
    diff = p_out - p_in
    for i in range(nu - 1):
        for k in range(nw - 1):
            a0, a1, a2, a3 = pid(i, k), pid(i + 1, k), pid(i + 1, k + 1), pid(i, k + 1)
            b0, b1, b2, b3 = n_p + a0, n_p + a1, n_p + a2, n_p + a3
            d = 0.25 * (diff[i, k] + diff[i + 1, k] + diff[i + 1, k + 1] + diff[i, k + 1])
            f_out += [[a0, a1, a2], [a0, a2, a3]]
            w_out += [d, d]
            f_in += [[b0, b2, b1], [b0, b3, b2]]
            w_in += [-d, -d]

    # Boundary skirts
    f_u0, w_u0, f_u1, w_u1 = [], [], [], []
    du0 = 0.5 * (p_out[0] + p_in[0]) - 0.5 * (p_out[1] + p_in[1])
    du1 = 0.5 * (p_out[-1] + p_in[-1]) - 0.5 * (p_out[-2] + p_in[-2])
    for k in range(nw - 1):
        a0, a1 = pid(0, k), pid(0, k + 1)
        b0, b1 = n_p + a0, n_p + a1
        f_u0 += [[a0, a1, b1], [a0, b1, b0]]
        d0 = 0.5 * (du0[k] + du0[k + 1])
        w_u0 += [d0, d0]
        c0, c1 = pid(nu - 1, k), pid(nu - 1, k + 1)
        d0_, d1_ = n_p + c0, n_p + c1
        f_u1 += [[c0, d0_, d1_], [c0, d1_, c1]]
        d1 = 0.5 * (du1[k] + du1[k + 1])
        w_u1 += [d1, d1]

    f_w0, w_w0, f_w1, w_w1 = [], [], [], []
    dw0 = 0.5 * (p_out[:, 0] + p_in[:, 0]) - 0.5 * (p_out[:, 1] + p_in[:, 1])
    dw1 = 0.5 * (p_out[:, -1] + p_in[:, -1]) - 0.5 * (p_out[:, -2] + p_in[:, -2])
    for i in range(nu - 1):
        a0, a1 = pid(i, 0), pid(i + 1, 0)
        b0, b1 = n_p + a0, n_p + a1
        f_w0 += [[a0, b0, b1], [a0, b1, a1]]
        d0 = 0.5 * (dw0[i] + dw0[i + 1])
        w_w0 += [d0, d0]
        c0, c1 = pid(i, nw - 1), pid(i + 1, nw - 1)
        d0_, d1_ = n_p + c0, n_p + c1
        f_w1 += [[c0, c1, d1_], [c0, d1_, d0_]]
        d1 = 0.5 * (dw1[i] + dw1[i + 1])
        w_w1 += [d1, d1]

    parts = [
        _orient(f_out, verts, np.asarray(w_out)),
        _orient(f_in, verts, np.asarray(w_in)),
        _orient(f_u0, verts, np.asarray(w_u0)),
        _orient(f_u1, verts, np.asarray(w_u1)),
        _orient(f_w0, verts, np.asarray(w_w0)),
        _orient(f_w1, verts, np.asarray(w_w1)),
    ]
    faces = np.vstack([p for p in parts if len(p)])
    m = cls(verts, faces, reflection=refl)
    keep = m.areas > 1e-12
    if not np.all(keep):
        m = cls(m.vertices, m.faces[keep], reflection=m.reflection[keep])
    return m


def _rot_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """NED ZYX rotation matrix from (roll, pitch, yaw) in radians."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    return rz @ ry @ rx


def build_broken_wreck(cls, *, length_m: float = 22.0, beam_m: float = 5.6, depth_m: float = 3.2,
                       draft_m: float | None = None, burial_depth_m: float | None = None,
                       debris_count: int | None = None, seed: int = 1,
                       form: str = "broken_wreck", form_overrides: dict | None = None,
                       reference: str = "keel", n_stations: int = 24, n_girth: int = 12,
                       reflection: complex = 1.0, max_sagitta_m: float | None = None):
    """Build a broken upright steel wreck mesh (`broken_wreck` in `configs/meshes/hull_forms.yaml`, `ours, unconfirmed`):
    based on the displacement hull lines with deck plating removed, continuous port & starboard gunwale L-rails,
    side plating cut in seeded random gaps (leaving open and half-collapsed bays for a comb-like shadow), transverse
    frames and broken deck beams as ribs, collapsed interior clutter, partial burial clipped at z <= 0, and a seeded
    debris field around the hull."""
    if reference not in ("keel", "waterline", "deck"):
        raise ValueError("broken_wreck: reference must be 'keel', 'waterline' or 'deck'")
    p = hull_form(form, form_overrides)
    w_cfg = dict(p.get("wreck") or {})
    L, B, D = float(length_m), float(beam_m), float(depth_m)
    ratio = float(p.get("depth_over_draft", 1.6))
    T = float(draft_m) if draft_m is not None else D / ratio

    burial = float(burial_depth_m) if burial_depth_m is not None else float(w_cfg.get("burial_fraction", 0.25)) * D
    if burial < 0.0 or burial >= 0.9 * D:
        raise ValueError(f"broken_wreck: burial_depth_m ({burial}) must be in [0, 0.9 * depth_m)")

    t_plate = float(w_cfg.get("plate_thickness_m", 0.05))
    gw_h = float(w_cfg.get("gunwale_height", 0.14)) * D
    gw_w = float(w_cfg.get("gunwale_width_m", 0.24))
    n_frames = max(int(w_cfg.get("n_frames", 22)), 6)
    frame_web = float(w_cfg.get("frame_web_m", 0.20))
    frame_t = float(w_cfg.get("frame_thickness_m", 0.09))
    gap_frac = float(w_cfg.get("side_gap_fraction", 0.45))
    part_frac = float(w_cfg.get("side_partial_fraction", 0.25))
    broken_beam_frac = float(w_cfg.get("broken_beam_fraction", 0.55))
    missing_beam_frac = float(w_cfg.get("missing_beam_fraction", 0.25))
    clutter_n = max(int(w_cfg.get("interior_clutter_count", 18)), 0)
    n_debris = int(debris_count) if debris_count is not None else int(w_cfg.get("debris_count", 42))
    deb_min = float(w_cfg.get("debris_min_dist_m", 0.35))
    deb_max = float(w_cfg.get("debris_max_dist_m", 4.5))
    deb_sz = w_cfg.get("debris_size_range_m", [0.25, 0.95])
    deb_lo, deb_hi = float(deb_sz[0]), float(deb_sz[1])

    rng = np.random.default_rng(int(seed))
    refl = complex(reflection)
    sh = _Shell(L, B, T, D, p)
    # Shift unburied keel (z_shell = T) to 0, then sink by `burial` so mudline is at z = 0.
    z_shift = -T + burial

    def eval_shell(u_arr, w_arr, side: float = 1.0):
        P = sh(u_arr, w_arr)
        P[..., 1] = side * np.maximum(P[..., 1], 0.004)
        P[..., 2] = P[..., 2] + z_shift
        return P

    # Estimate w where z sits at sheer + gw_h (for gunwale bottom)
    u_gun_n = max(int(n_stations), 48)
    if max_sagitta_m is not None:
        # Refine longitudinally within reasonable bounds for curved gunwales
        u_gun_n = min(max(u_gun_n, int(np.ceil(L / max(0.35, 12.0 * float(max_sagitta_m))))), 80)
    u_gun = np.linspace(0.0, 1.0, u_gun_n + 1)

    def gunwale_w_lo(u_vals):
        # Solve approximately for w where z(u, w) = z_sheer(u) + gw_h
        ws = np.linspace(0.4, 1.0, 25)
        UU, WW = np.meshgrid(u_vals, ws, indexing="ij")
        ZZ = eval_shell(UU, WW)[..., 2]
        z_target = ZZ[:, -1] + gw_h
        out = np.empty(len(u_vals))
        for i in range(len(u_vals)):
            out[i] = float(np.interp(z_target[i], ZZ[i][::-1], ws[::-1]))
        return np.clip(out, 0.45, 0.94)

    hull_parts = []

    # 1. Continuous port & starboard gunwales (vertical sheer strake + inward top flange)
    w_lo_gun = gunwale_w_lo(u_gun)
    # Subtle weathered rail undulation along u (zero at ends so stem/transom stay aligned)
    dz_jitter = rng.normal(0.0, 0.025 * gw_h, size=len(u_gun))
    dz_jitter[0] = dz_jitter[-1] = 0.0
    for side in (-1.0, 1.0):
        # Vertical sheer strake from w_lo_gun to 1.0
        ws_v = np.linspace(0.0, 1.0, 4)
        UU = np.broadcast_to(u_gun[:, None], (len(u_gun), len(ws_v)))
        WW = w_lo_gun[:, None] + (1.0 - w_lo_gun[:, None]) * ws_v[None, :]
        P_out = eval_shell(UU, WW, side=side)
        P_out[:, -1, 2] += dz_jitter
        P_in = P_out.copy()
        P_in[..., 1] = side * np.maximum(np.abs(P_out[..., 1]) - t_plate, 0.002)
        hull_parts.append(_closed_grid_strip(cls, P_out, P_in, refl))

        # Inward horizontal top flange at sheer (overlaps top 5 mm of sheer strake, slight 1 cm outer rub-rail lip)
        P_top_edge = P_out[:, -1, :]  # [nu, 3]
        y_abs = np.abs(P_top_edge[:, 1])
        w_eff = np.minimum(gw_w, 0.55 * y_abs)
        y_lip = side * (y_abs + 0.01)
        y_in = side * np.maximum(y_abs - w_eff, 0.002)
        P_flange_top = np.stack([
            np.stack([P_top_edge[:, 0], y_lip, P_top_edge[:, 2] - 0.5 * t_plate], axis=-1),
            np.stack([P_top_edge[:, 0], y_in, P_top_edge[:, 2] - 0.5 * t_plate], axis=-1),
        ], axis=1)
        P_flange_bot = P_flange_top.copy()
        P_flange_bot[..., 2] += t_plate
        hull_parts.append(_closed_grid_strip(cls, P_flange_top, P_flange_bot, refl))

    # Stern transom gunwale bar connecting port to starboard at u = 0
    P0_top = eval_shell(np.array([0.0]), np.array([1.0]))[0]
    y0_abs = abs(float(P0_top[1]))
    if y0_abs > 0.1:
        z0_top = float(P0_top[2])
        hull_parts.append(_box(cls, P0_top[0] - 0.005, P0_top[0] + t_plate * 1.4, -y0_abs + 0.005, y0_abs - 0.005,
                               z0_top + 0.005, z0_top + gw_h, refl))

    # 2. Side plating in seeded random bays (intact, partial lower collapsed, or open gap)
    u_frames = np.linspace(0.0, 1.0, n_frames)
    w_lo_frames = gunwale_w_lo(u_frames)
    n_bays = n_frames - 1
    nw_bay = max(int(n_girth), 8)
    nu_bay = 4
    for j in range(n_bays):
        u0, u1 = float(u_frames[j]), float(u_frames[j + 1])
        wl0, wl1 = float(w_lo_frames[j]), float(w_lo_frames[j + 1])
        for side in (-1.0, 1.0):
            # Keep the bow stem bay intact so the bow profile holds together
            if j == n_bays - 1:
                state = "intact"
            else:
                r = float(rng.random())
                if r < gap_frac:
                    state = "open"
                elif r < gap_frac + part_frac:
                    state = "partial"
                else:
                    state = "intact"
            if state == "open":
                continue
            ub = np.linspace(u0 + 0.002, u1 - 0.002, nu_bay + 1)
            if state == "intact":
                w_hi = np.linspace(wl0, wl1, len(ub))
            else:
                wh0 = float(rng.uniform(0.38, 0.70)) * wl0
                wh1 = float(np.clip(wh0 + rng.uniform(-0.12, 0.12), 0.30, 0.76)) * wl1
                w_hi = np.linspace(wh0, wh1, len(ub))
            ws = np.linspace(0.0, 1.0, nw_bay + 1)
            UU = np.broadcast_to(ub[:, None], (len(ub), len(ws)))
            WW = w_hi[:, None] * ws[None, :]
            P_out = eval_shell(UU, WW, side=side)
            # Subtle per-bay plate buckling / seam offset
            buckle = float(rng.uniform(-0.025, 0.025))
            P_out[..., 1] += side * buckle * np.sin(np.pi * ws[None, :])
            P_out[..., 1] = side * np.maximum(np.abs(P_out[..., 1]), 0.004)
            P_in = P_out.copy()
            P_in[..., 1] = side * np.maximum(np.abs(P_out[..., 1]) - t_plate, 0.002)
            hull_parts.append(_closed_grid_strip(cls, P_out, P_in, refl))

    # 3. Transverse frames (ribs) + broken/intact deck beams
    du_rib = 0.5 * frame_t / max(L, 1e-6)
    nw_rib = max(int(n_girth), 10)
    ws_rib = np.linspace(0.0, 1.0, nw_rib + 1)
    for j in range(n_frames):
        uj = float(u_frames[j])
        ua, ub = max(0.0, uj - du_rib), min(1.0, uj + du_rib)
        if ub - ua <= 1e-6:
            continue
        ur = np.array([ua, ub])
        for side in (-1.0, 1.0):
            # Side rib (occasionally broken slightly short below gunwale)
            w_rib_max = 0.99 if (j in (0, n_frames - 1) or rng.random() > 0.15) else float(rng.uniform(0.78, 0.92))
            UU, WW = np.meshgrid(ur, ws_rib * w_rib_max, indexing="ij")
            P_r_out = eval_shell(UU, WW, side=side)
            P_r_out[..., 1] = side * np.maximum(np.abs(P_r_out[..., 1]) - t_plate - 0.005, 0.004)
            P_r_in = P_r_out.copy()
            P_r_in[..., 1] = side * np.maximum(np.abs(P_r_out[..., 1]) - frame_web, 0.002)
            hull_parts.append(_closed_grid_strip(cls, P_r_out, P_r_in, refl))

        # Transverse deck beams across the open deck at interior stations
        if 0 < j < n_frames - 1:
            P_top = eval_shell(np.array([uj]), np.array([1.0]))[0]
            y_rib = max(abs(float(P_top[1])) - t_plate, 0.0)
            if y_rib < 0.25:
                continue
            z_beam = float(P_top[2]) + 0.06 * D
            x_beam = float(P_top[0])
            rb = float(rng.random())
            beam_h = max(0.10, 0.045 * D)
            beam_w = max(0.08, frame_t)
            if rb < missing_beam_frac:
                pass
            elif rb < missing_beam_frac + broken_beam_frac:
                # Broken drooping stubs on port & starboard
                for side in (-1.0, 1.0):
                    if rng.random() < 0.20:
                        continue
                    stub_len = float(rng.uniform(0.20, 0.55)) * y_rib
                    droop = float(np.radians(rng.uniform(8.0, 36.0)))
                    yaw = float(np.radians(rng.uniform(-12.0, 12.0)))
                    stub = cls.box(beam_w, stub_len, beam_h, reflection=refl)
                    # Pivot at the gunwale end (y = -side * stub_len/2 in local coords)
                    stub = stub.transformed(origin=(0.0, -side * 0.5 * stub_len, 0.0))
                    rot = _rot_rpy(side * droop, 0.0, yaw)
                    stub = stub.transformed(origin=(x_beam, side * y_rib, z_beam), rotation=rot)
                    hull_parts.append(stub)
            else:
                # Intact sagging transverse deck beam (two slightly sagged halves)
                sag_z = float(rng.uniform(0.04, 0.14)) * D
                half_len = float(np.hypot(y_rib, sag_z))
                droop = float(np.arctan2(sag_z, y_rib))
                for side in (-1.0, 1.0):
                    bm = cls.box(beam_w, half_len, beam_h, reflection=refl)
                    bm = bm.transformed(origin=(0.0, -side * 0.5 * half_len, 0.0))
                    bm = bm.transformed(origin=(x_beam, side * y_rib, z_beam), rotation=_rot_rpy(side * droop, 0.0, 0.0))
                    hull_parts.append(bm)

    # 4. Collapsed interior clutter (fallen deck/bulkhead plates, girders, machinery blocks inside the hold)
    for k in range(clutter_n):
        uc = float(rng.uniform(0.12, 0.85))
        bc = float(0.5 * B * max(station_curve(p["half_beam"], np.array([uc]))[0], 0.0))
        if bc < 0.4:
            continue
        yc = float(rng.uniform(-0.60, 0.60)) * bc
        xc = (uc - 0.5) * L
        kind_c = k % 5
        if kind_c == 0:
            # Machinery / boiler block resting in the hold
            lx, ly, lz = float(rng.uniform(0.7, 1.4)), float(rng.uniform(0.5, 1.0)), float(rng.uniform(0.45, 0.85))
        elif kind_c == 1:
            # Broken longitudinal girder
            lx, ly, lz = float(rng.uniform(1.2, 2.4)), float(rng.uniform(0.10, 0.20)), float(rng.uniform(0.14, 0.28))
        else:
            # Collapsed deck / bulkhead plate
            lx, ly, lz = float(rng.uniform(0.6, 1.6)), float(rng.uniform(0.4, 1.0)), t_plate * 1.3
        zc = -float(rng.uniform(0.05, max(0.25, 0.35 * (D - burial)))) - 0.5 * lz
        rot = _rot_rpy(float(rng.uniform(-0.48, 0.48)), float(rng.uniform(-0.48, 0.48)), float(rng.uniform(0.0, 2.0 * np.pi)))
        hull_parts.append(cls.box(lx, ly, lz, reflection=refl).transformed(origin=(xc, yc, zc), rotation=rot))

    # Low broken midship bulkhead / coaming remnant inside the hold
    if D - burial > 0.8:
        xm = float(rng.uniform(-0.10, 0.10)) * L
        bh_w = 0.55 * B
        bh_h = min(0.75, 0.42 * (D - burial))
        hull_parts.append(cls.box(t_plate * 1.8, bh_w, bh_h, centre=(xm, 0.0, -0.5 * bh_h), reflection=refl))

    hull_merged = cls.merge(hull_parts, deduplicate=False)
    V_h, F_h, R_h = clip_above_bed(hull_merged.vertices, hull_merged.faces, hull_merged.reflection, z_bed=0.0)
    parts = [cls(V_h, F_h, reflection=R_h)]

    # 5. Seeded debris field around the hull (small tilted 3-D pieces resting proud on z = 0)
    for _ in range(n_debris):
        ud = float(rng.uniform(-0.08, 1.08))
        b_u = float(0.5 * B * max(station_curve(p["half_beam"], np.array([np.clip(ud, 0.0, 1.0)]))[0], 0.0))
        xd = (ud - 0.5) * L
        if ud < 0.0 or ud > 1.0 or rng.random() < 0.14:
            # Off bow or stern
            if 0.0 <= ud <= 1.0:
                xd = (1.0 if rng.random() < 0.5 else -1.0) * (0.5 * L + float(rng.uniform(deb_min, deb_max)))
            yd = float(rng.uniform(-0.65 * B, 0.65 * B))
        else:
            side = -1.0 if rng.random() < 0.5 else 1.0
            dist = deb_min + (deb_max - deb_min) * (float(rng.random()) ** 1.5)
            yd = side * (b_u + dist)
        lx = float(rng.uniform(deb_lo, deb_hi))
        ly = lx * float(rng.uniform(0.35, 0.80))
        lz = float(rng.uniform(0.06, 0.22))
        rot = _rot_rpy(float(rng.uniform(-0.35, 0.35)), float(rng.uniform(-0.35, 0.35)), float(rng.uniform(0.0, 2.0 * np.pi)))
        piece = cls.box(lx, ly, lz, reflection=refl).transformed(rotation=rot)
        # Seat lowest corner on the bed z = 0 so piece lies proud at z <= 0 with exact 12 faces
        z_max_local = float(piece.vertices[:, 2].max())
        parts.append(piece.transformed(origin=(xd, yd, -z_max_local)))

    merged = cls.merge(parts, deduplicate=False)
    keep = merged.areas > 1e-12
    if not np.all(keep):
        merged = cls(merged.vertices, merged.faces[keep], reflection=merged.reflection[keep])
    if reference == "waterline":
        merged = merged.transformed(origin=(0.0, 0.0, T - burial))
    elif reference == "deck":
        zd_bed = float(sh.stations(np.array([0.5]))[2][0]) + z_shift
        merged = merged.transformed(origin=(0.0, 0.0, -zd_bed))
    return merged

