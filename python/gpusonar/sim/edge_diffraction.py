"""First-order edge diffraction of rigid wedges by secondary edge sources (sonar-r6hk), opt-in for mesh targets.

Source: U. P. Svensson, R. I. Fred and J. Vanderkooy, "An analytic secondary source model of edge diffraction
impulse responses", J. Acoust. Soc. Am. 106 (5), 2331-2344 (1999) [SFV99]; reading note
`docs/references/edge_diffraction_svensson_1999.md`. Status words (`docs/REFERENCES.md`):

  * Infinite rigid wedge, Biot-Tolstoy impulse response as [SFV99] prints it, eqs. (1)-(4) (`confirmed`; the
    Biot-Tolstoy solution itself `via secondary`): h(tau) = -(c nu / 2 pi) beta(tau) / (rS rR sinh eta(tau))
    H(tau - tau0), nu = pi / theta_w, beta = sum of four sin[nu(pi +- thS +- thR)] / (cosh(nu eta) - cos[...]).
  * Secondary edge sources, eqs. (19), (21), (35) (`confirmed`): an element dz of the edge at z contributes
    dh = -(nu / 4 pi) beta(alpha, gamma, thS, thR) dz / (m l), delayed by (m + l) / c; m, l = distances from the
    source and the receiver to the element; cosh(nu eta) from eq. (36) (`confirmed`), y = (m l + (z - zS)(z - zR))
    / (rS rR) by eq. (A7) (`confirmed`, written here with the source's own z).
  * Rigid wedges only; first order only (no edge-to-edge diffraction, eq. (37) not built); the wedge faces must be
    plane near the edge. The faces' `reflection` scales the edge term by the mean of the two faces' values: `ours`.
  * Geometric acoustics (the specular image of each facet, amplitude 1 / (m + l) for a point source) plus the edge
    term is [SFV99]'s decomposition of the field (Sec. I: h = h_GA + h_diffr). It replaces physical optics for a mesh
    when `edge_diffraction` is on, so the edge's return is not counted twice (`ours`: the combination).

As scatterers (`ours`): the simulator gives each point the two legs' spherical spreading 1 / (m l) and the delay
(m + l) / c, so an element is a point at the edge with the real, frequency-independent amplitude
-(nu / 4 pi) beta dz, and a facet's specular image a point at the reflection point with amplitude m l / (m + l).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def cosh_nu_eta(y: np.ndarray, nu: np.ndarray | float) -> np.ndarray:
    """cosh(nu eta) with eta = acosh(y), from A = y + sqrt(y^2 - 1): (A^nu + A^-nu) / 2 ([SFV99] eq. (36))."""
    y = np.maximum(np.asarray(y, dtype=float), 1.0)
    a = y + np.sqrt(np.maximum(y * y - 1.0, 0.0))
    return 0.5 * (a ** nu + a ** (-np.asarray(nu, dtype=float)))


def btm_beta(nu, th_s, th_r, cosh_nueta) -> np.ndarray:
    """beta = sum over the four sign pairs of sin[nu(pi +- thS +- thR)] / (cosh(nu eta) - cos[nu(pi +- thS +- thR)])
    ([SFV99] eqs. (2)-(3), rigid wedge; thS, thR measured from one face through the fluid, 0..theta_w)."""
    out = 0.0
    for s1 in (1.0, -1.0):
        for s2 in (1.0, -1.0):
            arg = nu * (np.pi + s1 * th_s + s2 * th_r)
            out = out + np.sin(arg) / (cosh_nueta - np.cos(arg))
    return out


def btm_beta_x(nu, th_s, th_r, x) -> np.ndarray:
    """beta of [SFV99] eqs. (2)-(3) from x = y - 1 = cosh(eta) - 1 >= 0, in a form without cancellation:
    cosh(nu eta) - cos(phi) = 2 sinh^2(nu eta / 2) + 2 sin^2(phi / 2), eta = log1p(x + sqrt(x (2 + x))) (`ours`:
    algebra on eq. (36)). Needed far from the edge, where y - 1 is below double precision's resolution of y."""
    x = np.maximum(np.asarray(x, dtype=float), 0.0)
    eta = np.log1p(x + np.sqrt(x * (2.0 + x)))
    sh = np.sinh(0.5 * nu * eta)
    den0 = 2.0 * sh * sh
    out = 0.0
    for s1 in (1.0, -1.0):
        for s2 in (1.0, -1.0):
            arg = nu * (np.pi + s1 * th_s + s2 * th_r)
            sn = np.sin(0.5 * arg)
            out = out + np.sin(arg) / (den0 + 2.0 * sn * sn)
    return out


def y_minus_one(r_s, r_r, a, b) -> np.ndarray:
    """y - 1 for an edge point at a = z - zS, b = z - zR from the source's and receiver's feet on the edge, y from
    [SFV99] eq. (A7). Exact rearrangement (`ours`): with P = rS rR and Q = rS b + rR a (zero at the apex point),
    P x^2 + 2 (P - a b) x - Q^2 / P = 0, solved in the form that does not cancel."""
    p = r_s * r_r
    q = r_s * b + r_r * a
    c = p - a * b
    root = np.sqrt(c * c + q * q)
    return np.where(c > 0.0, q * q / (p * np.maximum(c + root, 1e-300)), (root - c) / p)


def infinite_wedge_ir(tau, r_s, th_s, z_s, r_r, th_r, z_r, theta_w, c=1500.0) -> np.ndarray:
    """Biot-Tolstoy impulse response of an infinite rigid wedge as [SFV99] eqs. (1)-(4) print it (1/s per unit source
    signal); zero before tau0 = L0 / c, L0 = sqrt((rS + rR)^2 + (zR - zS)^2)."""
    tau = np.asarray(tau, dtype=float)
    nu = np.pi / float(theta_w)
    dz2 = (float(z_r) - float(z_s)) ** 2
    y = ((c * tau) ** 2 - (r_s * r_s + r_r * r_r + dz2)) / (2.0 * r_s * r_r)
    l0 = np.sqrt((r_s + r_r) ** 2 + dz2)
    ok = (c * tau > l0) & (y > 1.0)
    ys = np.where(ok, y, 2.0)
    sinh_eta = np.sqrt(ys * ys - 1.0)
    beta = btm_beta(nu, th_s, th_r, cosh_nu_eta(ys, nu))
    return np.where(ok, -(c * nu / (2.0 * np.pi)) * beta / (r_s * r_r * sinh_eta), 0.0)


@dataclass
class MeshEdges:
    """The diffracting edges of a triangle mesh: endpoints [E, 3], unit direction [E, 3], the reference face's
    in-plane unit vector into that face (u1) and its outward normal (n1), the fluid's open angle theta_w [E] and the
    edge's reflection factor [E]."""
    p0: np.ndarray
    p1: np.ndarray
    axis: np.ndarray
    u1: np.ndarray
    n1: np.ndarray
    theta_w: np.ndarray
    reflection: np.ndarray

    @property
    def n_edges(self) -> int:
        return int(len(self.p0))

    @property
    def length(self) -> np.ndarray:
        return np.linalg.norm(self.p1 - self.p0, axis=1)


def mesh_edges(mesh, min_dihedral_deg: float = 0.5) -> MeshEdges:
    """Edges of `mesh` that diffract: open edges (used by one face: a thin plate's edge, open angle 2 pi) and edges
    shared by two faces whose normals differ by more than `min_dihedral_deg` (convex: open angle pi + delta;
    concave: pi - delta, delta = angle between the outward normals). Coplanar seams and edges used by more than two
    faces are left out (`ours`)."""
    f = np.asarray(mesh.faces, dtype=np.int64)
    nf = len(f)
    if nf == 0:
        z = np.zeros((0, 3))
        return MeshEdges(z, z, z, z, z, np.zeros(0), np.zeros(0, dtype=np.complex128))
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    opp = np.concatenate([f[:, 2], f[:, 0], f[:, 1]])
    face = np.tile(np.arange(nf), 3)
    key = np.sort(e, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    order = np.argsort(inv, kind="stable")
    starts = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    v = mesh.vertices
    nrm = mesh.normals
    refl = mesh.reflection
    rows_p0, rows_p1, rows_f1, rows_tw, rows_refl = [], [], [], [], []
    one = np.nonzero(cnt == 1)[0]
    i1 = order[starts[one]]
    rows_p0.append(v[e[i1, 0]]); rows_p1.append(v[e[i1, 1]]); rows_f1.append(face[i1])
    rows_tw.append(np.full(len(one), 2.0 * np.pi)); rows_refl.append(refl[face[i1]])
    two = np.nonzero(cnt == 2)[0]
    a = order[starts[two]]
    b = order[starts[two] + 1]
    fa, fb = face[a], face[b]
    cosd = np.clip(np.einsum("ij,ij->i", nrm[fa], nrm[fb]), -1.0, 1.0)
    delta = np.arccos(cosd)
    keep = delta > np.radians(float(min_dihedral_deg))
    a, b, fa, fb, delta = a[keep], b[keep], fa[keep], fb[keep], delta[keep]
    convex = np.einsum("ij,ij->i", v[opp[b]] - v[e[a, 0]], nrm[fa]) < 0.0
    rows_p0.append(v[e[a, 0]]); rows_p1.append(v[e[a, 1]]); rows_f1.append(fa)
    rows_tw.append(np.where(convex, np.pi + delta, np.pi - delta))
    rows_refl.append(0.5 * (refl[fa] + refl[fb]))
    p0 = np.vstack(rows_p0)
    p1 = np.vstack(rows_p1)
    f1 = np.concatenate(rows_f1)
    axis = (p1 - p0) / np.maximum(np.linalg.norm(p1 - p0, axis=1, keepdims=True), 1e-300)
    n1 = nrm[f1]
    u1 = np.cross(n1, axis)
    cen = mesh.centroids[f1]
    flip = np.einsum("ij,ij->i", cen - p0, u1) < 0.0           # u1 points from the edge into face 1
    u1[flip] *= -1.0
    return MeshEdges(p0, p1, axis, u1, n1, np.concatenate(rows_tw), np.concatenate(rows_refl))


def _cyl(points, p0, axis, u1, n1):
    """(r, theta, z) of points in each edge's frame: z along the axis from p0, theta from face 1 towards its normal."""
    d = points - p0
    z = np.einsum("...c,...c->...", d, axis)
    perp = d - z[..., None] * axis
    r = np.linalg.norm(perp, axis=-1)
    th = np.mod(np.arctan2(np.einsum("...c,...c->...", perp, n1), np.einsum("...c,...c->...", perp, u1)), 2.0 * np.pi)
    return r, th, z


def _grade_offsets(dz_max: float, grade: float, dz_min_frac: float) -> np.ndarray:
    steps = [dz_max * dz_min_frac]
    while steps[-1] < dz_max:
        steps.append(steps[-1] * grade)
    return np.cumsum(steps)


def edge_element_counts(edges: MeshEdges, dz_max: float, *, grade: float = 1.25,
                        dz_min_frac: float = 1.0e-3) -> np.ndarray:
    """Elements per edge, fixed for a given dz_max whatever the geometry (so a mesh returns as many points on every
    ping): ceil(L / dz_max) uniform elements plus the graded ones around the apex point."""
    g = len(_grade_offsets(dz_max, grade, dz_min_frac))
    return np.maximum(np.ceil(edges.length / dz_max).astype(np.int64), 1) + 2 * g + 1


def edge_sources(edges: MeshEdges, tx, rx, dz_max: float, *, grade: float = 1.25,
                 dz_min_frac: float = 1.0e-3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Secondary edge sources for a projector at `tx` and a receiver at `rx` ([SFV99] eq. (35)): element midpoints
    [N, 3], scatterer amplitudes [N] (complex, real-valued: -(nu / 4 pi) beta dz times the edge's reflection) and the
    edge index [N]. Midpoint rule per element ([SFV99] eq. (34)); uniform elements of at most `dz_max` plus elements
    graded geometrically from dz_max * dz_min_frac around the apex point (the point of the shortest path, where the
    integrand peaks; [SFV99] Sec. II discusses the singularity there; the grading is `ours`). N is
    `edge_element_counts(...).sum()` on every call; an edge where the projector or receiver lies inside the solid
    (theta outside 0..theta_w) or on the edge line returns zero amplitudes."""
    tx = np.asarray(tx, dtype=float)
    rx = np.asarray(rx, dtype=float)
    if edges.n_edges == 0:
        return np.zeros((0, 3)), np.zeros(0, dtype=np.complex128), np.zeros(0, dtype=np.int64)
    rs, ths, zs = _cyl(tx[None, :], edges.p0, edges.axis, edges.u1, edges.n1)
    rr, thr, zr = _cyl(rx[None, :], edges.p0, edges.axis, edges.u1, edges.n1)
    tw = edges.theta_w
    ok = (ths <= tw) & (thr <= tw) & (rs > 1e-9) & (rr > 1e-9)
    lengths = edges.length
    offs = _grade_offsets(float(dz_max), grade, dz_min_frac)
    counts = edge_element_counts(edges, float(dz_max), grade=grade, dz_min_frac=dz_min_frac)
    pts, amps, idx = [], [], []
    for j in range(edges.n_edges):
        L = float(lengths[j])
        n_uni = int(counts[j]) - 2 * len(offs) - 1
        rsum = rs[j] + rr[j]
        z_apex = zs[j] + (zr[j] - zs[j]) * rs[j] / rsum if rsum > 0.0 else 0.5 * L
        za = float(np.clip(z_apex, 0.0, L))
        nodes = np.sort(np.concatenate([np.linspace(0.0, L, n_uni + 1), np.clip(za + offs, 0.0, L),
                                        np.clip(za - offs, 0.0, L), [za]]))
        zm = 0.5 * (nodes[:-1] + nodes[1:])
        dz = np.diff(nodes)
        pts.append(edges.p0[j] + zm[:, None] * edges.axis[j])
        idx.append(np.full(len(zm), j, dtype=np.int64))
        if not ok[j]:
            amps.append(np.zeros(len(zm)))
            continue
        m = np.sqrt(rs[j] ** 2 + (zm - zs[j]) ** 2)
        l = np.sqrt(rr[j] ** 2 + (zm - zr[j]) ** 2)
        nu = np.pi / tw[j]
        x = y_minus_one(rs[j], rr[j], zm - zs[j], zm - zr[j])                  # eq. (A7), y - 1 without cancellation
        beta = btm_beta_x(nu, ths[j], thr[j], x)
        amps.append(np.where(dz > 0.0, -(nu / (4.0 * np.pi)) * beta * dz, 0.0) * edges.reflection[j])
    return np.vstack(pts), np.concatenate(amps).astype(np.complex128), np.concatenate(idx)


def facet_images(mesh, tx, rx) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Geometric-acoustics specular reflection of each facet for a point projector and receiver: the reflection point
    (where the line from the projector's image to the receiver crosses the facet's plane, when it lies inside the
    facet and both are on the facet's front side), its scatterer amplitude m l / (m + l) times the facet's reflection
    (so that with the legs' spreading the pressure is 1 / (m + l), the image source), and the facet index (`ours`)."""
    tx = np.asarray(tx, dtype=float)
    rx = np.asarray(rx, dtype=float)
    n = mesh.normals
    ds = np.einsum("fc,fc->f", tx[None, :] - mesh.v0, n)
    dr = np.einsum("fc,fc->f", rx[None, :] - mesh.v0, n)
    front = (ds > 0.0) & (dr > 0.0)
    if mesh.two_sided:
        back = (ds < 0.0) & (dr < 0.0)
        front = front | back
    t = ds / np.where(np.abs(ds + dr) > 0.0, ds + dr, 1.0)
    img = tx[None, :] - 2.0 * ds[:, None] * n
    p = img + t[:, None] * (rx[None, :] - img)
    # inside the triangle (barycentric)
    e1 = mesh.v1 - mesh.v0
    e2 = mesh.v2 - mesh.v0
    w = p - mesh.v0
    d11 = np.einsum("fc,fc->f", e1, e1)
    d12 = np.einsum("fc,fc->f", e1, e2)
    d22 = np.einsum("fc,fc->f", e2, e2)
    dw1 = np.einsum("fc,fc->f", w, e1)
    dw2 = np.einsum("fc,fc->f", w, e2)
    den = np.where(np.abs(d11 * d22 - d12 * d12) > 0.0, d11 * d22 - d12 * d12, 1.0)
    bu = (d22 * dw1 - d12 * dw2) / den
    bv = (d11 * dw2 - d12 * dw1) / den
    inside = front & (bu >= 0.0) & (bv >= 0.0) & (bu + bv <= 1.0)
    idx = np.nonzero(inside)[0]
    if len(idx) > 1:
        # A reflection point on an edge or vertex shared by coplanar facets is one image, not one per facet.
        scale = max(float(np.abs(mesh.vertices).max()), 1.0) * 1.0e-9
        key = np.round(np.column_stack([p[idx] / scale, n[idx] * 1.0e6]))
        _, first = np.unique(key, axis=0, return_index=True)
        idx = idx[np.sort(first)]
    m = np.linalg.norm(p[idx] - tx[None, :], axis=1)
    l = np.linalg.norm(p[idx] - rx[None, :], axis=1)
    amp = (m * l / np.maximum(m + l, 1e-300)) * mesh.reflection[idx]
    return p[idx], amp.astype(np.complex128), idx
