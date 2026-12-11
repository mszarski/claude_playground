"""Triangle-mesh targets in the Kirchhoff (physical optics) approximation, with a vectorized
linear bounding volume hierarchy (LBVH) for self-shadowing, multi-bounce shooting-and-bouncing
rays (SBR) on concave corners, and geometric seabed shadow casting.

Sources, equations and status words (`docs/ASSUMPTIONS_AND_REFERENCES.md`):
  * E. Lavia, J. D. Gonzalez and S. Blanc, "Modelling high-frequency backscattering from a mesh
    of curved surfaces using Kirchhoff approximation" (2018), arXiv:1805.06945v2, Eq. (1)
    (`confirmed`, opened for `sim/targets.py`):
        f = (i k / 2 pi) Int_lit exp(2 i k khat.x) khat.n dS,   TS = 20 log10 |f|,
    conjugated here to `gpusonar`'s `exp(+i omega t)` signal convention (`FLAT_PHASE = +1j`),
    with the symmetric reciprocal bistatic obliquity `(n . (s + r)) / (2 lambda)` (`ours`,
    matching `sim/targets.py` `_flat_amplitude`).
  * W. B. Gordon, "Far-field approximations to the Kirchhoff-Helmholtz representations of
    scattered fields", IEEE Trans. Antennas Propag. AP-23(5):690-694, 1975 (`via secondary`,
    closed-form reduction of planar-polygon Fourier/Kirchhoff surface integrals; the
    permutation-symmetric barycentric `sinc` + 4th-order Taylor derivation in
    `triangle_phase_integral` is `ours`, verified against `targets.PlateGlint` and numerical
    quadrature of Lavia Eq. 1).
  * H. Ling, R.-C. Chou and S.-W. Lee, "Shooting and bouncing rays: calculating the RCS of an
    arbitrarily shaped cavity", IEEE Trans. Antennas Propag. 37(2):194-205, 1989 (`via
    secondary`); scalar acoustic collimated ray-tube projection, exit-facet Kirchhoff integral
    and virtual mirror-image path placement (`sbr_bounces >= 2`, opt-in) are `ours`, verified
    against the analytical 90-deg dihedral (`A_eff(phi) = 2 a b sin(pi/4 - |phi|)`, Knott,
    Shaeffer and Tuley, Radar Cross Section, Eq. 6.26, `via secondary`) and triangular
    trihedral (`sigma_max = 4 pi a^4 / (3 lambda^2)`, Eq. 6.32, `via secondary`) formulas.
  * T. Moller and B. Trumbore, "Fast, minimum storage ray-triangle intersection", J. Graphics
    Tools 2(1):21-28, 1997 (`via secondary`), and 30-bit Morton-code linear BVH ordering
    (Lauterbach et al., Eurographics 2009, `via secondary`; the complete binary heap AABB build
    and wavefront traversal in `MeshBVH` are `ours`).
  * The mesh PO/SBR/shadow design here, in NumPy for underwater `exp(+i omega t)` acoustics, is
    `ours`. A related idea (mesh scattering with PO and SBR) is in `NVIDIA/cuRF` v0.1.0
    (`Apache-2.0`), read at README / architecture-document level only (docs/OPEN_SOURCE.md 3.15);
    whether any of its source files was opened is not recorded. No cuRF code is copied.
"""

from __future__ import annotations

import contextvars
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Sequence

import numpy as np

from .. import _gpusonar as core
from . import engine as sim_engine
from .targets import FLAT_PHASE, Shape, _directions, _far_field_message, _unit


MESH_BACKENDS = ("host", "cuda", "metal", "auto")
# sonar-7n1z: where the C++ engine runs the PO and SBR kernels in the ping being simulated (None: the host). Set by
# simulate_ping from `synthesis.mesh_backend` (opt-in; the host is the default and the reference), read by MeshShape.
_device: contextvars.ContextVar = contextvars.ContextVar("gpusonar_mesh_backend", default=None)


def resolve_mesh_backend(choice, backend) -> "core.Backend | None":
    """`synthesis.mesh_backend` for a ping simulated on `backend`: "host" (default) -> None (the host kernels, the
    reference); "cuda" -> CUDA, "metal" -> Metal (sonar-jc0k; each refused by the binding on a build without it);
    "auto" -> the ping's own backend when that is CUDA or Metal, else the host."""
    name = "host" if choice is None else str(choice).lower()
    if name not in MESH_BACKENDS:
        raise ValueError(f"synthesis.mesh_backend: {choice!r} (one of {', '.join(MESH_BACKENDS)})")
    if name == "cuda" or (name == "auto" and backend == core.Backend.Cuda):
        return core.Backend.Cuda
    if name == "metal" or (name == "auto" and backend == core.Backend.Metal):
        return core.Backend.Metal
    return None


def set_device(backend) -> None:
    """Run the C++ mesh kernels of what follows (this ping) on `backend` (None or Host: the host)."""
    _device.set(None if backend is None or backend == core.Backend.Host else backend)


def set_device_for_ping(backend) -> None:
    """The simulator's hook (simulate_ping, sonar-7n1z): the C++ mesh kernels of this ping on the ping's own backend when
    that is CUDA or Metal (the owner, 2026-12-09: device paths by default; Metal: sonar-jc0k), else on the host.
    GPUSONAR_MESH_BACKEND=host keeps them on the host whatever the ping's backend (for checking);
    GPUSONAR_MESH_BACKEND=metal_emulation runs the Metal kernels' arithmetic on the host (a test hook)."""
    choice = "host" if os.environ.get("GPUSONAR_MESH_BACKEND", "").lower() == "host" else "auto"
    set_device(resolve_mesh_backend(choice, backend))


def _device_kw() -> dict:
    if os.environ.get("GPUSONAR_MESH_BACKEND", "").lower() == "metal_emulation":
        return {"metal_arithmetic": True}
    b = _device.get()
    return {} if b is None else {"backend": b}


def have_cpp_mesh() -> bool:
    """True when the compiled `_gpusonar` extension includes the C++20 + OpenMP mesh kernels."""
    return hasattr(core, "sim_mesh_bvh_build")


def _use_cpp_mesh(engine: str | None = None) -> bool:
    if engine is not None:
        resolved = sim_engine.resolve(engine)
        if resolved == "numpy":
            return False
        if not have_cpp_mesh():
            raise sim_engine.StaleModuleError(
                "the loaded _gpusonar module lacks sim_mesh_bvh_build; rebuild _gpusonar or pass engine='numpy'"
            )
        return True
    env = os.environ.get("GPUSONAR_SIM_ENGINE", "").strip().lower()
    if env == "numpy":
        return False
    if env == "cpp" and not have_cpp_mesh():
        sim_engine.resolve("cpp")
    return have_cpp_mesh()


# --- closed-form planar-triangle Kirchhoff integral -------------------------------------------

def triangle_phase_integral(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray,
                            areas: np.ndarray, q: np.ndarray, *,
                            engine: str | None = None) -> np.ndarray:
    """Exact surface integral I_Delta(q) = integral_Delta exp(+i q . (x - x_c)) dS over F
    planar triangles (v0, v1, v2) of area `areas` [F] and centroid `x_c = (v0 + v1 + v2) / 3`
    (Gordon 1975 IEEE Trans. AP-23(5):690-694 `via secondary`; symmetric barycentric `sinc`
    and 4th-order Taylor derivation `ours`, feeding Lavia et al. 2018 arXiv:1805.06945 Eq. 1
    `confirmed`).

    `q` may be shape [3] or [F, 3] (rad/m). Uses a permutation-symmetric `sinc` reduction
    ordered by the closest vertex-phase pair so edge-aligned wavevectors (`phi_b == phi_c` at
    large `|q| L`) have zero cancellation, with a smooth 4th-order Taylor polynomial when all
    three vertex phases lie within 1e-2 rad (`I_Delta(0) = A`).
    """
    v0 = np.asarray(v0, dtype=float)
    v1 = np.asarray(v1, dtype=float)
    v2 = np.asarray(v2, dtype=float)
    areas = np.asarray(areas, dtype=float)
    q = np.asarray(q, dtype=float)
    if len(areas) == 0:
        return np.zeros(0, dtype=np.complex128)
    if _use_cpp_mesh(engine):
        return core.sim_triangle_phase_integral(v0, v1, v2, areas, q)
    xc = (v0 + v1 + v2) / 3.0
    dv = np.stack([v0 - xc, v1 - xc, v2 - xc], axis=1)                # [F, 3, 3]
    if q.ndim == 1:
        phi = dv @ q                                                  # [F, 3]
    else:
        phi = np.einsum("fvc,fc->fv", dv, q)                          # [F, 3]

    # Symmetric in the three vertex phases: sort per triangle so (phi_b, phi_c) is the closest
    # pair and phi_a is the opposite extreme. Then |w1|, |w2| >= (2/3) |dphi|.
    ps = np.sort(phi, axis=1)
    upper_closer = (ps[:, 2] - ps[:, 1]) <= (ps[:, 1] - ps[:, 0])
    phi_a = np.where(upper_closer, ps[:, 0], ps[:, 2])
    phi_b = np.where(upper_closer, ps[:, 1], ps[:, 0])
    phi_c = np.where(upper_closer, ps[:, 2], ps[:, 1])

    mu = 0.5 * (phi_b + phi_c)
    delta = phi_c - phi_b
    dphi = mu - phi_a
    w1 = phi_b - phi_a
    w2 = phi_c - phi_a

    big = np.abs(dphi) > 1e-2
    denom = np.where(big, w1 * w2, 1.0)
    dphi_s = np.where(big, dphi, 0.0)
    delta_s = np.where(big, delta, 0.0)
    phi_a_s = np.where(big, phi_a, 0.0)
    exact = (2.0 * areas * np.exp(1j * phi_a_s)
             * (np.exp(1j * dphi_s) * (np.cos(0.5 * delta_s) - 1j * dphi_s * np.sinc(0.5 * delta_s / np.pi)) - 1.0)
             / denom)

    s2 = phi[:, 0] ** 2 + phi[:, 1] ** 2 + phi[:, 2] ** 2
    p3 = phi[:, 0] * phi[:, 1] * phi[:, 2]
    taylor = areas * (1.0 - s2 / 24.0 - 1j * (p3 / 60.0) + (s2 ** 2) / 1440.0)
    return np.where(big, exact, taylor)


# --- triangle mesh representation & procedural / OBJ builders ---------------------------------

def _deduplicate_vertices(vertices: np.ndarray, faces: np.ndarray, tol: float = 1e-9) -> tuple[np.ndarray, np.ndarray]:
    if len(vertices) == 0:
        return vertices.reshape(0, 3), faces.reshape(0, 3)
    quant = np.rint(vertices / tol).astype(np.int64)
    _, unique_idx, inv = np.unique(quant, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(unique_idx)
    remap = np.empty_like(order)
    remap[order] = np.arange(len(unique_idx))
    new_verts = vertices[unique_idx[order]]
    new_faces = remap[inv[faces]]
    return new_verts, new_faces


def _edge_use_counts(faces: np.ndarray) -> tuple[int, int]:
    if len(faces) == 0:
        return 0, 0
    e = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, c = np.unique(e, axis=0, return_counts=True)
    return int((c == 1).sum()), int((c > 2).sum())


def _repair_t_junctions(verts: np.ndarray, faces: np.ndarray, refl: np.ndarray, *, tol: float,
                        max_rounds: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split every face whose edge has a hanging vertex of the mesh on it (a T-junction), so that neighbours that
    were split differently share their edges again (sonar-r6hk, `ours`).

    `subdivide` splits each triangle on its own: when one triangle bisects an edge and its neighbour does not, the
    midpoint is a vertex of one side only and the edge reads as two open edges and one longer open edge: a crack
    (the `manta_mine` of `sas_uhf_mesh_shipwreck` had 3 such edges). Only open (once-used) edges are looked at, so
    a mesh without T-junctions comes back unchanged, face for face. The split keeps winding, area and reflection.
    """
    for _ in range(max_rounds):
        if len(faces) == 0:
            break
        e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        key = np.sort(e, axis=1)
        _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        open_e = np.nonzero(cnt[inv.ravel()] == 1)[0]
        if len(open_e) == 0:
            break
        cand = np.unique(e[open_e].ravel())                  # vertices on the open boundary
        cp = verts[cand]
        splits: dict[int, tuple[int, int]] = {}              # face -> (local edge, vertex)
        n_f = len(faces)
        for ei in open_e:
            f, loc = int(ei % n_f), int(ei // n_f)
            if f in splits:
                continue
            a, b = e[ei]
            pa, pb = verts[a], verts[b]
            d = pb - pa
            l2 = float(d @ d)
            if l2 <= 0.0:
                continue
            t = (cp - pa) @ d / l2
            off = np.linalg.norm(cp - (pa + t[:, None] * d), axis=1)
            ok = (t > 1e-6) & (t < 1.0 - 1e-6) & (off < tol) & (cand != a) & (cand != b)
            if np.any(ok):
                j = np.nonzero(ok)[0]
                splits[f] = (loc, int(cand[j[np.argmin(np.abs(t[j] - 0.5))]]))
        if not splits:
            break
        keep = np.ones(n_f, dtype=bool)
        new_f, new_r = [], []
        for f, (loc, m) in splits.items():
            keep[f] = False
            tri = faces[f]
            p, q, r = tri[loc], tri[(loc + 1) % 3], tri[(loc + 2) % 3]   # the split edge is (p, q)
            new_f += [[p, m, r], [m, q, r]]
            new_r += [refl[f], refl[f]]
        faces = np.vstack([faces[keep], np.asarray(new_f, dtype=np.int64)])
        refl = np.concatenate([refl[keep], np.asarray(new_r, dtype=np.complex128)])
    return verts, faces, refl


def _azimuth_count(n_azimuth: int, radius_m: float, max_sagitta_m: float | None, minimum: int) -> int:
    """Facets around a circle of `radius_m`: at least `n_azimuth`, and enough that a chord departs from the arc by at
    most `max_sagitta_m` (sagitta R (1 - cos(pi / n)), geometry; sonar-r6hk, `ours`)."""
    n = max(int(n_azimuth), minimum)
    if max_sagitta_m is not None and radius_m > 0.0:
        s = float(max_sagitta_m)
        if s <= 0.0:
            raise ValueError("max_sagitta_m must be positive")
        if s < radius_m:
            n = max(n, int(np.ceil(np.pi / np.arccos(1.0 - s / radius_m))))
    return n


def _refine_tensor_grid(surface, u: np.ndarray, w: np.ndarray, max_sagitta_m: float, *,
                        min_step: float = 1.0e-4, max_rounds: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Bisect the intervals of a tensor parameter grid (u, w) until the surface point at each interval's middle lies
    within `max_sagitta_m` of the straight chord between its ends, along both parameters and at every sample of
    the other (sonar-r6hk, `ours`). `surface(U, W) -> [..., 3]`. Intervals shorter than `min_step` (in the unit
    parameter) are not split, which bounds the count at a point where the curvature is unbounded (a sharp stem)."""
    u = np.asarray(u, dtype=float)
    w = np.asarray(w, dtype=float)
    tol = float(max_sagitta_m)
    if tol <= 0.0:
        raise ValueError("max_sagitta_m must be positive")
    for _ in range(max_rounds):
        changed = False
        for axis in (0, 1):
            a, other = (u, w) if axis == 0 else (w, u)
            mid = 0.5 * (a[:-1] + a[1:])

            def ev(vals):
                return surface(vals[:, None], other[None, :]) if axis == 0 else surface(other[None, :], vals[:, None])

            p0, p1, pm = ev(a[:-1]), ev(a[1:]), ev(mid)
            c = p1 - p0
            d = pm - p0
            c2 = np.maximum(np.einsum("...c,...c->...", c, c), 1e-300)
            perp = d - (np.einsum("...c,...c->...", d, c) / c2)[..., None] * c
            dev = np.linalg.norm(perp, axis=-1).max(axis=1)
            need = (dev > tol) & (np.diff(a) > 2.0 * min_step)
            if np.any(need):
                a = np.sort(np.concatenate([a, mid[need]]))
                changed = True
                if axis == 0:
                    u = a
                else:
                    w = a
        if not changed:
            break
    return u, w


def _rotation_align(from_vec, to_vec) -> np.ndarray:
    """3x3 Rodrigues rotation matrix mapping unit vector `from_vec` onto `to_vec` (`ours`)."""
    a = _unit(from_vec).reshape(3)
    b = _unit(to_vec).reshape(3)
    c = float(np.dot(a, b))
    if c > 1.0 - 1e-12:
        return np.eye(3)
    if c < -1.0 + 1e-12:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = _unit(np.cross(a, ortho))
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (s * s))


class TriangleMesh:
    """An indexed 3-D triangle mesh with right-hand outward facet normals (`ours`; procedural
    shapes and Wavefront `.obj` loader for `MeshShape` Kirchhoff/PO + SBR scattering)."""

    def __init__(self, vertices, faces, *, reflection: complex | np.ndarray = 1.0, two_sided: bool = False):
        verts = np.asarray(vertices, dtype=float)
        if verts.ndim != 2 or verts.shape[1] != 3:
            raise ValueError("TriangleMesh: vertices must have shape [V, 3]")
        tri = np.asarray(faces, dtype=np.int64)
        if tri.ndim != 2 or tri.shape[1] != 3:
            raise ValueError("TriangleMesh: faces must have shape [F, 3]")
        if len(tri) and (tri.min() < 0 or tri.max() >= len(verts)):
            raise ValueError("TriangleMesh: face vertex index out of range")
        self.vertices = verts.copy()
        self.faces = tri.copy()
        self.two_sided = bool(two_sided)
        ref = np.asarray(reflection, dtype=np.complex128)
        if ref.ndim == 0:
            self.reflection = np.full(len(self.faces), complex(ref), dtype=np.complex128)
        else:
            if len(ref) != len(self.faces):
                raise ValueError(f"TriangleMesh: reflection length {len(ref)} != n_faces {len(self.faces)}")
            self.reflection = ref.copy()

        self.v0 = self.vertices[self.faces[:, 0]] if len(self.faces) else np.zeros((0, 3))
        self.v1 = self.vertices[self.faces[:, 1]] if len(self.faces) else np.zeros((0, 3))
        self.v2 = self.vertices[self.faces[:, 2]] if len(self.faces) else np.zeros((0, 3))
        e1 = self.v1 - self.v0
        e2 = self.v2 - self.v0
        e3 = self.v2 - self.v1
        cross = np.cross(e1, e2)
        twice_area = np.linalg.norm(cross, axis=1)
        self.areas = 0.5 * twice_area
        self.normals = cross / np.maximum(twice_area[:, None], 1e-30)
        self.centroids = (self.v0 + self.v1 + self.v2) / 3.0
        self.max_edge = (np.maximum(np.linalg.norm(e1, axis=1),
                         np.maximum(np.linalg.norm(e2, axis=1), np.linalg.norm(e3, axis=1)))
                         if len(self.faces) else np.zeros(0))
        self.bbox_min = np.minimum(self.v0, np.minimum(self.v1, self.v2))
        self.bbox_max = np.maximum(self.v0, np.maximum(self.v1, self.v2))
        self._bvh: MeshBVH | None = None

    @property
    def n_vertices(self) -> int:
        return int(len(self.vertices))

    @property
    def n_faces(self) -> int:
        return int(len(self.faces))

    @property
    def total_area(self) -> float:
        return float(self.areas.sum())

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if len(self.vertices) == 0:
            return np.zeros(3), np.zeros(3)
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    @property
    def bvh(self) -> "MeshBVH":
        if self._bvh is None:
            self._bvh = MeshBVH(self)
        return self._bvh

    def transformed(self, origin=(0.0, 0.0, 0.0), rotation: np.ndarray | None = None,
                    scale: float | Sequence[float] = 1.0) -> "TriangleMesh":
        verts = self.vertices * np.asarray(scale, dtype=float)
        faces = self.faces
        if rotation is not None:
            rot = np.asarray(rotation, dtype=float)
            verts = verts @ rot.T
            if np.linalg.det(rot) < 0.0:
                faces = faces[:, [0, 2, 1]]
        if np.any(np.asarray(origin, dtype=float) != 0.0):
            verts = verts + np.asarray(origin, dtype=float)
        return TriangleMesh(verts, faces, reflection=self.reflection, two_sided=self.two_sided)

    @classmethod
    def merge(cls, meshes: Sequence["TriangleMesh"], *, deduplicate: bool = True) -> "TriangleMesh":
        if not meshes:
            return cls(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
        v_list, f_list, r_list = [], [], []
        offset = 0
        two_sided = any(m.two_sided for m in meshes)
        for m in meshes:
            if m.n_faces == 0:
                continue
            v_list.append(m.vertices)
            f_list.append(m.faces + offset)
            r_list.append(m.reflection)
            offset += m.n_vertices
        if not f_list:
            return cls(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), two_sided=two_sided)
        verts = np.vstack(v_list)
        faces = np.vstack(f_list)
        refl = np.concatenate(r_list)
        if deduplicate:
            verts, faces = _deduplicate_vertices(verts, faces)
        return cls(verts, faces, reflection=refl, two_sided=two_sided)

    def subdivide_uniform(self, levels: int = 1) -> "TriangleMesh":
        """Uniform 4-way midpoint subdivision repeated `levels` times."""
        verts, faces, refl = self.vertices, self.faces, self.reflection
        for _ in range(int(levels)):
            if len(faces) == 0:
                break
            va, vb, vc = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
            m01 = 0.5 * (va + vb)
            m12 = 0.5 * (vb + vc)
            m20 = 0.5 * (vc + va)
            n_f = len(faces)
            base = len(verts)
            verts = np.vstack([verts, m01, m12, m20])
            i01 = base + np.arange(n_f)
            i12 = base + n_f + np.arange(n_f)
            i20 = base + 2 * n_f + np.arange(n_f)
            f0 = np.column_stack([faces[:, 0], i01, i20])
            f1 = np.column_stack([i01, faces[:, 1], i12])
            f2 = np.column_stack([i20, i12, faces[:, 2]])
            f3 = np.column_stack([i01, i12, i20])
            faces = np.vstack([f0, f1, f2, f3])
            refl = np.tile(refl, 4)
            verts, faces = _deduplicate_vertices(verts, faces)
        return TriangleMesh(verts, faces, reflection=refl, two_sided=self.two_sided)

    def subdivide(self, max_edge_m: float) -> "TriangleMesh":
        """Recursively split any triangle whose longest edge exceeds `max_edge_m` (m),
        preserving right-hand outward normals, reflection coefficients, and total area."""
        limit = float(max_edge_m)
        if limit <= 0.0:
            raise ValueError("subdivide: max_edge_m must be positive")
        if self.n_faces == 0 or float(self.max_edge.max()) <= limit * (1.0 + 1e-12):
            return self
        v0, v1, v2 = self.v0.copy(), self.v1.copy(), self.v2.copy()
        refl = self.reflection.copy()
        for _ in range(32):
            l01 = np.linalg.norm(v1 - v0, axis=1)
            l12 = np.linalg.norm(v2 - v1, axis=1)
            l20 = np.linalg.norm(v0 - v2, axis=1)
            longest = np.maximum(l01, np.maximum(l12, l20))
            need = longest > limit * (1.0 + 1e-12)
            if not np.any(need):
                break
            keep = ~need
            parts_v0 = [v0[keep]]
            parts_v1 = [v1[keep]]
            parts_v2 = [v2[keep]]
            parts_r = [refl[keep]]

            # Triangles where all 3 edges exceed `limit`: 4-way split preserves aspect ratio.
            four = need & (l01 > limit) & (l12 > limit) & (l20 > limit)
            if np.any(four):
                a, b, c, rf = v0[four], v1[four], v2[four], refl[four]
                m01, m12, m20 = 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)
                parts_v0.extend([a, m01, m20, m01])
                parts_v1.extend([m01, b, m12, m12])
                parts_v2.extend([m20, m12, c, m20])
                parts_r.extend([rf, rf, rf, rf])

            # Remaining oversized triangles: bisect longest edge cleanly (preserving orientation).
            two = need & ~four
            if np.any(two):
                a, b, c, rf = v0[two], v1[two], v2[two], refl[two]
                e01, e12, e20 = l01[two], l12[two], l20[two]
                which = np.argmax(np.column_stack([e01, e12, e20]), axis=1)
                # Cyclically rotate (a, b, c) so the longest edge is (pa, pb), preserving winding.
                pa = np.where(which[:, None] == 0, a, np.where(which[:, None] == 1, b, c))
                pb = np.where(which[:, None] == 0, b, np.where(which[:, None] == 1, c, a))
                pc = np.where(which[:, None] == 0, c, np.where(which[:, None] == 1, a, b))
                mid = 0.5 * (pa + pb)
                parts_v0.extend([pa, mid])
                parts_v1.extend([mid, pb])
                parts_v2.extend([pc, pc])
                parts_r.extend([rf, rf])

            v0 = np.vstack(parts_v0)
            v1 = np.vstack(parts_v1)
            v2 = np.vstack(parts_v2)
            refl = np.concatenate(parts_r)

        raw_verts = np.empty((3 * len(v0), 3), dtype=float)
        raw_verts[0::3] = v0
        raw_verts[1::3] = v1
        raw_verts[2::3] = v2
        raw_faces = np.arange(3 * len(v0), dtype=np.int64).reshape(-1, 3)
        tol = min(1e-9, 1e-5 * limit)
        verts, faces = _deduplicate_vertices(raw_verts, raw_faces, tol=tol)
        verts, faces, refl = _repair_t_junctions(verts, faces, refl, tol=1e-6 * limit)
        return TriangleMesh(verts, faces, reflection=refl, two_sided=self.two_sided)

    def boundary_edges(self) -> int:
        """Number of edges used by exactly one face (0 for a closed, watertight mesh)."""
        return _edge_use_counts(self.faces)[0]

    def nonmanifold_edges(self) -> int:
        """Number of edges used by more than two faces."""
        return _edge_use_counts(self.faces)[1]

    # -- Wavefront .obj I/O --

    @classmethod
    def from_obj(cls, path_or_text: str | Path, *, reflection: complex = 1.0,
                 two_sided: bool = False, scale: float = 1.0) -> "TriangleMesh":
        """Load a Wavefront `.obj` mesh from a file path or multiline text string,
        fan-triangulating quads and polygons."""
        if isinstance(path_or_text, Path):
            text = path_or_text.read_text(encoding="utf-8")
        elif isinstance(path_or_text, str):
            stripped = path_or_text.strip()
            if "\n" not in stripped and (stripped.lower().endswith(".obj") or Path(stripped).exists()):
                text = Path(stripped).read_text(encoding="utf-8")
            else:
                text = path_or_text
        else:
            raise TypeError("from_obj expects a Path or str")

        verts: list[list[float]] = []
        faces: list[list[int]] = []
        for raw_line in text.splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            tag = parts[0]
            if tag == "v" and len(parts) >= 4:
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif tag == "f" and len(parts) >= 4:
                idx = []
                n_v = len(verts)
                for tok in parts[1:]:
                    vi = int(tok.split("/")[0])
                    idx.append(vi - 1 if vi > 0 else n_v + vi)
                for k in range(1, len(idx) - 1):
                    faces.append([idx[0], idx[k], idx[k + 1]])
        if not verts or not faces:
            raise ValueError("from_obj: no vertices/faces found in OBJ input")
        v_arr = np.asarray(verts, dtype=float) * float(scale)
        f_arr = np.asarray(faces, dtype=np.int64)
        return cls(v_arr, f_arr, reflection=reflection, two_sided=two_sided)

    def to_obj(self) -> str:
        """Serialize the mesh to Wavefront `.obj` format."""
        lines = ["# gpusonar TriangleMesh"]
        for x, y, z in self.vertices:
            lines.append(f"v {x:.9g} {y:.9g} {z:.9g}")
        for i, j, k in self.faces + 1:
            lines.append(f"f {int(i)} {int(j)} {int(k)}")
        return "\n".join(lines) + "\n"

    # -- Procedural constructors --

    @classmethod
    def plate(cls, lx: float, ly: float, *, normal=(0.0, 0.0, 1.0), centre=(0.0, 0.0, 0.0),
              reflection: complex = 1.0, two_sided: bool = False) -> "TriangleMesh":
        """Flat rectangular plate of dimensions `lx` x `ly` (m). Default normal is `+z`,
        matching `PlateGlint([-lx/2, -ly/2, 0], [lx, 0, 0], [0, ly, 0])`."""
        hx, hy = 0.5 * float(lx), 0.5 * float(ly)
        verts = np.array([[-hx, -hy, 0.0], [hx, -hy, 0.0], [hx, hy, 0.0], [-hx, hy, 0.0]], dtype=float)
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        mesh = cls(verts, faces, reflection=reflection, two_sided=two_sided)
        rot = _rotation_align([0.0, 0.0, 1.0], normal)
        if not np.allclose(rot, np.eye(3)) or np.any(np.asarray(centre, dtype=float) != 0.0):
            mesh = mesh.transformed(origin=centre, rotation=rot)
        return mesh

    @classmethod
    def box(cls, lx: float, ly: float, lz: float, *, centre=(0.0, 0.0, 0.0),
            reflection: complex = 1.0) -> "TriangleMesh":
        """Closed axis-aligned rectangular box `lx` x `ly` x `lz` (m) with 12 outward triangles."""
        hx, hy, hz = 0.5 * float(lx), 0.5 * float(ly), 0.5 * float(lz)
        c = np.asarray(centre, dtype=float)
        verts = c + np.array([
            [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
            [-hx, -hy,  hz], [hx, -hy,  hz], [hx, hy,  hz], [-hx, hy,  hz],
        ], dtype=float)
        faces = np.array([
            [0, 3, 2], [0, 2, 1],   # -z (top in NED)
            [4, 5, 6], [4, 6, 7],   # +z (bottom in NED)
            [0, 1, 5], [0, 5, 4],   # -y (port)
            [3, 7, 6], [3, 6, 2],   # +y (starboard)
            [0, 4, 7], [0, 7, 3],   # -x (aft)
            [1, 2, 6], [1, 6, 5],   # +x (fore)
        ], dtype=np.int64)
        return cls(verts, faces, reflection=reflection)

    @classmethod
    def dihedral(cls, leg_m: float, height_m: float, angle_deg: float = 90.0, *,
                 centre=(0.0, 0.0, 0.0), reflection: complex = 1.0,
                 two_sided: bool = False) -> "TriangleMesh":
        """Dihedral corner reflector: two rectangular plates (`leg_m` x `height_m`) meeting along
        the z-axis hinge `(0, 0, z)` and opening symmetrically towards `+x` with interior angle
        `angle_deg` (default 90 deg; faces have inward-opening normals towards `+x`)."""
        leg, hz = float(leg_m), 0.5 * float(height_m)
        half = 0.5 * np.radians(float(angle_deg))
        ca, sa = float(np.cos(half)), float(np.sin(half))
        c = np.asarray(centre, dtype=float)
        # Hinge: v0 (z=-hz), v1 (z=+hz); port tip (-y): v2, v3; starboard tip (+y): v4, v5.
        verts = c + np.array([
            [0.0, 0.0, -hz],
            [0.0, 0.0,  hz],
            [leg * ca, -leg * sa, -hz],
            [leg * ca, -leg * sa,  hz],
            [leg * ca,  leg * sa, -hz],
            [leg * ca,  leg * sa,  hz],
        ], dtype=float)
        # Normals point into the opening (+x): port face normal (+sin, +cos, 0), starboard (+sin, -cos, 0).
        faces = np.array([
            [0, 1, 3], [0, 3, 2],   # port plate: (0,0,2hz) x (leg*ca, -leg*sa, 2hz) -> (+2hz*leg*sa, +2hz*leg*ca, 0)
            [0, 4, 5], [0, 5, 1],   # stbd plate: (leg*ca, leg*sa, 0) x (0, 0, 2hz) -> (+2hz*leg*sa, -2hz*leg*ca, 0)
        ], dtype=np.int64)
        return cls(verts, faces, reflection=reflection, two_sided=two_sided)

    @classmethod
    def trihedral(cls, edge_m: float, *, boresight=(1.0, 0.0, 0.0), apex=(0.0, 0.0, 0.0),
                  reflection: complex = 1.0, two_sided: bool = False) -> "TriangleMesh":
        """Triangular trihedral corner reflector: three mutually orthogonal right-triangle faces
        of leg `edge_m` meeting at `apex`, rotated so the symmetry axis `(1, 1, 1)/sqrt(3)`
        points along `boresight` (default `+x`)."""
        e = float(edge_m)
        verts = np.array([[0.0, 0.0, 0.0], [e, 0.0, 0.0], [0.0, e, 0.0], [0.0, 0.0, e]], dtype=float)
        faces = np.array([
            [0, 1, 2],   # normal +z (0, 0, +1)
            [0, 2, 3],   # normal +x (+1, 0, 0)
            [0, 3, 1],   # normal +y (0, +1, 0)
        ], dtype=np.int64)
        mesh = cls(verts, faces, reflection=reflection, two_sided=two_sided)
        rot = _rotation_align([1.0, 1.0, 1.0], boresight)
        return mesh.transformed(origin=apex, rotation=rot)

    @classmethod
    def cylinder_hull(cls, length_m: float, radius_m: float, n_azimuth: int = 24, *,
                      caps: bool = True, axis=(1.0, 0.0, 0.0), centre=(0.0, 0.0, 0.0),
                      reflection: complex = 1.0, max_sagitta_m: float | None = None) -> "TriangleMesh":
        """Faceted cylindrical hull of length `length_m` and radius `radius_m` with outward normals.
        `max_sagitta_m` raises the azimuth count so no facet departs from the circle by more (sonar-r6hk)."""
        n_az = _azimuth_count(n_azimuth, float(radius_m), max_sagitta_m, 6)
        hl, rad = 0.5 * float(length_m), float(radius_m)
        phi = np.arange(n_az) * (2.0 * np.pi / n_az)
        cy, cz = rad * np.cos(phi), rad * np.sin(phi)
        ring_aft = np.column_stack([np.full(n_az, -hl), cy, cz])
        ring_fore = np.column_stack([np.full(n_az, hl), cy, cz])
        verts_list = [ring_aft, ring_fore]
        faces_list = []
        for i in range(n_az):
            j = (i + 1) % n_az
            # Outward radial normal: along (-hl->+hl) x (+phi) = (+x) x (-sin, cos) -> (0, cos, sin)?
            # Check: e1 = (2hl, 0, 0), e2 = (0, -rad*dphi*sin, rad*dphi*cos) -> e1 x e2 = (0, -2hl*rad*cos, -2hl*rad*sin) -> inward!
            # So wind (aft_i, aft_j, fore_j) -> e1 x e2 = e_phi x e_x = (0, +cos, +sin) outward!
            faces_list.append([i, j, n_az + j])
            faces_list.append([i, n_az + j, n_az + i])
        if caps:
            iaft = 2 * n_az
            ifore = 2 * n_az + 1
            verts_list.append(np.array([[-hl, 0.0, 0.0], [hl, 0.0, 0.0]]))
            for i in range(n_az):
                j = (i + 1) % n_az
                faces_list.append([iaft, j, i])                  # normal -x
                faces_list.append([ifore, n_az + i, n_az + j])   # normal +x
        mesh = cls(np.vstack(verts_list), np.asarray(faces_list, dtype=np.int64), reflection=reflection)
        rot = _rotation_align([1.0, 0.0, 0.0], axis)
        if not np.allclose(rot, np.eye(3)) or np.any(np.asarray(centre, dtype=float) != 0.0):
            mesh = mesh.transformed(origin=centre, rotation=rot)
        return mesh

    @classmethod
    def manta_mine(cls, radius_bottom_m: float = 0.49, radius_top_m: float = 0.22,
                   height_m: float = 0.47, n_azimuth: int = 24, *,
                   reflection: complex = 1.0, max_sagitta_m: float | None = None) -> "TriangleMesh":
        """Proud truncated-cone bottom mine in NED body coordinates: flat circular base of
        `radius_bottom_m` at `z = 0` (resting on the seabed), sloped conical casing rising to
        `z = -height_m` (`radius_top_m`), and a flat topfuze plate (normals strictly outward).
        `max_sagitta_m` raises the azimuth count so no facet departs from the cone by more (sonar-r6hk); the casing
        is straight along its generator, so only the azimuth is refined."""
        rb, rt, h = float(radius_bottom_m), float(radius_top_m), float(height_m)
        n_az = _azimuth_count(n_azimuth, max(rb, rt), max_sagitta_m, 8)
        rm = 0.5 * (rb + rt)
        phi = np.arange(n_az) * (2.0 * np.pi / n_az)
        cp, sp = np.cos(phi), np.sin(phi)
        bot = np.column_stack([rb * cp, rb * sp, np.zeros(n_az)])
        mid = np.column_stack([rm * cp, rm * sp, np.full(n_az, -0.5 * h)])
        top = np.column_stack([rt * cp, rt * sp, np.full(n_az, -h)])
        centres = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -h]], dtype=float)
        verts = np.vstack([bot, mid, top, centres])
        ibot_c, itop_c = 3 * n_az, 3 * n_az + 1
        faces = []
        for i in range(n_az):
            j = (i + 1) % n_az
            # Lower frustum band (bot -> mid): e_up = mid_i - bot_i = ((rm-rb)cp, (rm-rb)sp, -h/2);
            # e_phi = (-rb sp, rb cp, 0); e_up x e_phi = (+h/2 rb cp, +h/2 rb sp, (rm-rb)rb < 0) -> outward & upward (-z)!
            faces.append([i, n_az + i, n_az + j])
            faces.append([i, n_az + j, j])
            # Upper frustum band (mid -> top)
            faces.append([n_az + i, 2 * n_az + i, 2 * n_az + j])
            faces.append([n_az + i, 2 * n_az + j, n_az + j])
            # Bottom base cap at z = 0 (outward normal +z: (cp_i, sp_i, 0) x (cp_j, sp_j, 0) = +z)
            faces.append([ibot_c, i, j])
            # Top cap at z = -h (outward normal -z)
            faces.append([itop_c, 2 * n_az + j, 2 * n_az + i])
        return cls(verts, np.asarray(faces, dtype=np.int64), reflection=reflection)

    @classmethod
    def ship_hull(cls, length_m: float = 18.0, beam_m: float = 4.5, depth_m: float = 3.0,
                  deckhouse: bool = True, cargo_hold: bool = True, mast: bool = True,
                  n_stations: int = 20, n_waterlines: int = 8, *,
                  reference: str = "keel", reflection: complex = 1.0,
                  max_sagitta_m: float | None = None, deckhouse_position: str = "aft") -> "TriangleMesh":
        """Multi-part procedural shipwreck / vessel mesh in NED body coordinates (`+x` bow,
        `+y` starboard, `+z` down).

        With `reference="keel"` (default, upright on the seabed at `z = 0`), the keel sits at
        `z = 0`, the flat main deck is at `z = -depth_m`, and the cargo-hold coaming, two-tier
        bridge/wheelhouse superstructure, and mast rise further into `-z`, forming exact 90-deg
        dihedral corners with the main deck for 2-bounce SBR. With `reference="deck"`, the main
        deck is at `z = 0` and the keel at `z = +depth_m`.

        `max_sagitta_m` (sonar-r6hk, `ours`): the `n_stations` x `n_waterlines` grid of the shell is the starting grid,
        bisected where a facet departs from the curved shell by more than this (`_refine_tensor_grid`); the mast and
        yard get the same bound. `deckhouse_position`: "aft" (default, as before) or "midship" (a bridge amidships,
        which takes the place of the cargo hold: `cargo_hold` must then be false). The hull is illustrative.
        """
        if reference not in ("keel", "deck"):
            raise ValueError("ship_hull: reference must be 'keel' or 'deck'")
        if deckhouse_position not in ("aft", "midship"):
            raise ValueError("ship_hull: deckhouse_position must be 'aft' or 'midship'")
        if deckhouse_position == "midship" and cargo_hold and deckhouse:
            raise ValueError("ship_hull: a midship deckhouse takes the place of the cargo hold; set cargo_hold: false")
        L, B, D = float(length_m), float(beam_m), float(depth_m)
        ns = max(int(n_stations), 8)
        nw = max(int(n_waterlines), 4)
        half_b = 0.5 * B
        z_keel, z_deck = 0.0, -D

        # 1. Outer hull shell: flared bow, curved bilge strakes, flat transom at x = -L/2.
        u = np.linspace(0.0, 1.0, ns + 1)            # 0 = stern (-L/2), 1 = bow (+L/2)
        w = np.linspace(0.0, 1.0, nw + 1)            # 0 = keel (z=0), 1 = deck sheer (z=-D)

        def planform_half_beam(u_val, w_val):
            # Full midbody with transom stern (~0.56 half-beam at deck) and fine raked/flared bow.
            stern_taper = 0.56 + 0.44 * np.sin(0.5 * np.pi * np.clip(u_val / 0.28, 0.0, 1.0))
            bow_arg = np.clip((1.0 - u_val) / 0.36, 0.0, 1.0)
            bow_taper = np.power(bow_arg, 0.68)
            env = np.where(u_val < 0.28, stern_taper, np.where(u_val > 0.64, bow_taper, 1.0))
            # Bilge rounding from keel (w=0) to topside (w=1), plus bow flare near upper waterlines.
            keel_flat = 0.06 * np.sin(np.pi * np.clip(u_val, 0.0, 1.0))
            bilge = keel_flat + (1.0 - keel_flat) * np.power(w_val, 0.42)
            flare = 1.0 + 0.16 * np.clip((u_val - 0.62) / 0.38, 0.0, 1.0) * (w_val ** 1.5)
            val = half_b * env * bilge * flare
            return np.where(u_val >= 1.0 - 1e-12, 0.0, val)

        def shell(UU, WW):
            YY = planform_half_beam(UU, WW)
            ZZ = z_keel + WW * (z_deck - z_keel) + 0.0 * UU
            # Rake the bow stem slightly forward from keel to deck for realistic bow profile.
            XX = (UU - 0.5) * L + np.clip((UU - 0.80) / 0.20, 0.0, 1.0) * (WW - 0.3) * (0.045 * L)
            return np.stack(np.broadcast_arrays(XX, YY, ZZ), axis=-1)

        if max_sagitta_m is not None:
            u, w = _refine_tensor_grid(shell, u, w, float(max_sagitta_m))
            ns, nw = len(u) - 1, len(w) - 1
        UU, WW = np.meshgrid(u, w, indexing="ij")    # [ns+1, nw+1]
        _p = shell(UU, WW)
        XX, YY, ZZ = _p[..., 0], _p[..., 1], _p[..., 2]

        stbd_verts = np.column_stack([XX.ravel(), YY.ravel(), ZZ.ravel()])
        port_verts = np.column_stack([XX.ravel(), -YY.ravel(), ZZ.ravel()])
        n_grid = len(stbd_verts)
        hull_verts = np.vstack([stbd_verts, port_verts])
        hull_faces = []

        def gid(side_offset: int, i: int, k: int) -> int:
            return side_offset + i * (nw + 1) + k

        for i in range(ns):
            for k in range(nw):
                # Starboard (+y outward): e_x = (+dx, .., 0), e_up = (0, .., -dz); e_x x e_up = (.., +dx*dz, ..) -> +y!
                s00, s10 = gid(0, i, k), gid(0, i + 1, k)
                s01, s11 = gid(0, i, k + 1), gid(0, i + 1, k + 1)
                if not (i == ns - 1 and k == 0 and YY[ns, 0] == 0.0 and YY[ns, 1] == 0.0):
                    hull_faces.append([s00, s10, s11])
                hull_faces.append([s00, s11, s01])
                # Port (-y outward): opposite winding
                p00, p10 = gid(n_grid, i, k), gid(n_grid, i + 1, k)
                p01, p11 = gid(n_grid, i, k + 1), gid(n_grid, i + 1, k + 1)
                if not (i == ns - 1 and k == 0 and YY[ns, 0] == 0.0 and YY[ns, 1] == 0.0):
                    hull_faces.append([p00, p11, p10])
                hull_faces.append([p00, p01, p11])
            # Flat keel bottom strip between port k=0 and stbd k=0 (outward normal +z)
            if YY[i, 0] > 1e-6 or YY[i + 1, 0] > 1e-6:
                s0, s1 = gid(0, i, 0), gid(0, i + 1, 0)
                p0, p1 = gid(n_grid, i, 0), gid(n_grid, i + 1, 0)
                hull_faces.append([p0, p1, s1])
                hull_faces.append([p0, s1, s0])

        # Transom stern plate at i = 0 (outward normal -x)
        for k in range(nw):
            s0, s1 = gid(0, 0, k), gid(0, 0, k + 1)
            p0, p1 = gid(n_grid, 0, k), gid(n_grid, 0, k + 1)
            hull_faces.append([p0, s0, s1])
            hull_faces.append([p0, s1, p1])

        parts: list[TriangleMesh] = [cls(hull_verts, np.asarray(hull_faces, dtype=np.int64), reflection=reflection)]

        # Aft centerline skeg / rudder-post fin under the stern counter
        skeg_h = 0.28 * D
        skeg = cls.box(0.14 * L, 0.05 * B, skeg_h,
                       centre=(-0.40 * L, 0.0, -0.5 * skeg_h), reflection=reflection)
        parts.append(skeg)

        # 2. Main deck at z = z_deck (outward normal -z), with optional recessed cargo hold & coaming.
        hold_x0, hold_x1 = -0.02 * L, 0.28 * L
        hold_hw = 0.27 * B
        for i in range(ns):
            xa, xb = float(XX[i, nw]), float(XX[i + 1, nw])
            ya, yb = float(YY[i, nw]), float(YY[i + 1, nw])
            xm = 0.5 * (xa + xb)
            in_hold = cargo_hold and (xm > hold_x0) and (xm < hold_x1) and (min(ya, yb) > hold_hw + 0.05)
            if in_hold:
                # Port and starboard side-deck walkways flanking the open cargo hold
                dv = np.array([
                    [xa, -ya, z_deck], [xb, -yb, z_deck], [xb, -hold_hw, z_deck], [xa, -hold_hw, z_deck],
                    [xa, hold_hw, z_deck], [xb, hold_hw, z_deck], [xb, yb, z_deck], [xa, yb, z_deck],
                ], dtype=float)
                df = np.array([[0, 2, 1], [0, 3, 2], [4, 6, 5], [4, 7, 6]], dtype=np.int64)
                parts.append(cls(dv, df, reflection=reflection))
            else:
                # Full-width deck strip (split at centerline y=0 into 4 triangles for fine facet sizing)
                dv = np.array([
                    [xa, -ya, z_deck], [xb, -yb, z_deck],
                    [xa, 0.0, z_deck], [xb, 0.0, z_deck],
                    [xa, ya, z_deck], [xb, yb, z_deck],
                ], dtype=float)
                # Outward normal -z: e_x = (+dx, 0, 0), e_y = (0, +dy, 0) -> e_x x e_y = +z, so wind (0, 2, 3), (0, 3, 1) -> e_y x e_x = -z!
                df = []
                if ya > 1e-6 or yb > 1e-6:
                    df.extend([[0, 2, 3], [0, 3, 1], [2, 4, 5], [2, 5, 3]])
                if df:
                    parts.append(cls(dv, np.asarray(df, dtype=np.int64), reflection=reflection))

        def open_box_walls(x0, x1, y0, y1, z_lo, z_hi, *, inward: bool = False, cap_z: float | None = None,
                           nx: int = 3, ny: int = 2, nz: int = 2) -> TriangleMesh:
            """Subdivided vertical 4-wall collar between z_lo and z_hi (with optional horizontal cap)."""
            xs = np.linspace(x0, x1, nx + 1)
            ys = np.linspace(y0, y1, ny + 1)
            zs = np.linspace(z_lo, z_hi, nz + 1)          # z_lo > z_hi when rising into -z
            sub: list[TriangleMesh] = []

            def grid_patch(u_vals, v_vals, eval_fn, flip: bool):
                uu, vv = np.meshgrid(u_vals, v_vals, indexing="ij")
                pts = eval_fn(uu, vv).reshape(-1, 3)
                nu_, nv_ = len(u_vals), len(v_vals)
                tri_l = []
                for iu in range(nu_ - 1):
                    for iv in range(nv_ - 1):
                        a0 = iu * nv_ + iv
                        a1 = (iu + 1) * nv_ + iv
                        a2 = (iu + 1) * nv_ + (iv + 1)
                        a3 = iu * nv_ + (iv + 1)
                        if flip:
                            tri_l.extend([[a0, a2, a1], [a0, a3, a2]])
                        else:
                            tri_l.extend([[a0, a1, a2], [a0, a2, a3]])
                m = cls(pts, np.asarray(tri_l, dtype=np.int64), reflection=reflection)
                return m

            # Check normal directions analytically using centroid offset from box centre!
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            walls = [
                (xs, zs, lambda u_, v_: np.stack([u_, np.full_like(u_, y0), v_], axis=-1), np.array([0.0, -1.0, 0.0])),
                (xs, zs, lambda u_, v_: np.stack([u_, np.full_like(u_, y1), v_], axis=-1), np.array([0.0, 1.0, 0.0])),
                (ys, zs, lambda u_, v_: np.stack([np.full_like(u_, x0), u_, v_], axis=-1), np.array([-1.0, 0.0, 0.0])),
                (ys, zs, lambda u_, v_: np.stack([np.full_like(u_, x1), u_, v_], axis=-1), np.array([1.0, 0.0, 0.0])),
            ]
            for u_v, v_v, fn, want_out in walls:
                want = -want_out if inward else want_out
                m = grid_patch(u_v, v_v, fn, flip=False)
                if float(np.dot(m.normals[0], want)) < 0.0:
                    m = grid_patch(u_v, v_v, fn, flip=True)
                sub.append(m)
            if cap_z is not None:
                want_z = np.array([0.0, 0.0, -1.0])       # upward (-z) into water column
                m = grid_patch(xs, ys, lambda u_, v_: np.stack([u_, v_, np.full_like(u_, cap_z)], axis=-1), flip=False)
                if float(np.dot(m.normals[0], want_z)) < 0.0:
                    m = grid_patch(xs, ys, lambda u_, v_: np.stack([u_, v_, np.full_like(u_, cap_z)], axis=-1), flip=True)
                sub.append(m)
            _ = cx, cy
            return cls.merge(sub)

        if cargo_hold:
            coam_h = 0.16 * D
            hold_drop = 0.42 * D
            wall_t = 0.035 * B
            # Outer hatch coaming (outward normals -> 90-deg dihedral with main deck!)
            parts.append(open_box_walls(hold_x0 - wall_t, hold_x1 + wall_t, -hold_hw - wall_t, hold_hw + wall_t,
                                        z_deck, z_deck - coam_h, inward=False, nx=5, ny=3, nz=1))
            # Inner recessed hold bulkheads + hold floor (inward normals + upward floor -> interior dihedrals!)
            parts.append(open_box_walls(hold_x0, hold_x1, -hold_hw, hold_hw,
                                        z_deck + hold_drop, z_deck - coam_h, inward=True,
                                        cap_z=z_deck + hold_drop, nx=5, ny=3, nz=2))

        dx = 0.0 if deckhouse_position == "aft" else 0.21 * L      # midship: lower deckhouse centred at x = 0
        if deckhouse:
            # Lower deckhouse & upper wheelhouse: vertical walls perpendicular to main deck (90-deg SBR corner!)
            dh_h1 = 0.46 * D
            dh_h2 = 0.34 * D
            parts.append(open_box_walls(-0.34 * L + dx, -0.08 * L + dx, -0.32 * B, 0.32 * B,
                                        z_deck, z_deck - dh_h1, inward=False, cap_z=z_deck - dh_h1,
                                        nx=5, ny=4, nz=2))
            parts.append(open_box_walls(-0.24 * L + dx, -0.10 * L + dx, -0.24 * B, 0.24 * B,
                                        z_deck - dh_h1, z_deck - dh_h1 - dh_h2, inward=False,
                                        cap_z=z_deck - dh_h1 - dh_h2, nx=3, ny=3, nz=2))
            mast_base_z = z_deck - dh_h1 - dh_h2
            mast_x = -0.16 * L + dx
        else:
            mast_base_z = z_deck
            mast_x = -0.16 * L + dx

        if mast:
            mast_h = 0.65 * D
            pole = cls.cylinder_hull(mast_h, max(0.022 * B, 0.08), n_azimuth=10, caps=True,
                                     axis=(0.0, 0.0, -1.0),
                                     centre=(mast_x, 0.0, mast_base_z - 0.5 * mast_h),
                                     reflection=reflection, max_sagitta_m=max_sagitta_m)
            yard = cls.cylinder_hull(0.32 * B, max(0.012 * B, 0.05), n_azimuth=8, caps=True,
                                     axis=(0.0, 1.0, 0.0),
                                     centre=(mast_x, 0.0, mast_base_z - 0.78 * mast_h),
                                     reflection=reflection, max_sagitta_m=max_sagitta_m)
            parts.extend([pole, yard])

        merged = cls.merge(parts)
        # Filter any accidental zero-area sliver triangles.
        keep = merged.areas > 1e-10
        if not np.all(keep):
            merged = cls(merged.vertices, merged.faces[keep],
                         reflection=merged.reflection[keep], two_sided=merged.two_sided)
        if reference == "deck":
            merged = merged.transformed(origin=(0.0, 0.0, D))
        return merged


    @classmethod
    def small_craft_hull(cls, length_m: float = 12.0, beam_m: float = 3.6, draft_m: float = 0.8, *,
                         depth_m: float | None = None, form: str = "small_craft", form_overrides: dict | None = None,
                         keel: bool = False, rudder: bool = False, shaft: bool = False, propeller=False,
                         cabin: bool = False, waterline_cut: bool = True, reference: str = "waterline",
                         n_stations: int = 24, n_girth: int = 12, reflection: complex = 1.0,
                         max_sagitta_m: float | None = None) -> "TriangleMesh":
        """A planing / semi-displacement small craft from the form table (sonar-ba7d, `sim/hull_forms.py`): hard chine,
        deadrise, flare, raked stem, sheer, transom; optional skeg (`keel`), `rudder`, `shaft`, `propeller` ('disc' or
        'bladed') and `cabin`. With `waterline_cut` (default) only the part in the water is kept, closed by a
        waterplane lid of reflection 0. Body frame NED, origin amidships on the waterline. Illustrative."""
        from .hull_forms import build_hull
        return build_hull(cls, "small_craft", length_m=length_m, beam_m=beam_m, draft_m=draft_m, depth_m=depth_m,
                          form=form, form_overrides=form_overrides, keel=keel, rudder=rudder, shaft=shaft,
                          propeller=propeller, cabin=cabin, waterline_cut=waterline_cut, reference=reference,
                          n_stations=n_stations, n_girth=n_girth, reflection=reflection, max_sagitta_m=max_sagitta_m)

    @classmethod
    def displacement_hull(cls, length_m: float = 18.0, beam_m: float = 4.5, depth_m: float = 3.0, *,
                          draft_m: float | None = None, form: str = "displacement", form_overrides: dict | None = None,
                          deckhouse: bool = True, cargo_hold: bool = True, mast: bool = True,
                          deckhouse_position: str = "aft", keel: bool = False, rudder: bool = False,
                          shaft: bool = False, propeller=False, waterline_cut: bool = False, reference: str = "keel",
                          n_stations: int = 24, n_girth: int = 12, reflection: complex = 1.0,
                          max_sagitta_m: float | None = None) -> "TriangleMesh":
        """A round-bilge displacement hull (trawler / coaster) from the form table (sonar-ba7d, `sim/hull_forms.py`):
        bilge radius, flare at the bow, raked stem, sheer, transom; deckhouse, cargo hold and mast laid out as
        `ship_hull` lays them out, the same appendages as `small_craft_hull`. `reference: keel` (default) puts the
        lowest point at z = 0 (a wreck upright on the bed). Illustrative."""
        from .hull_forms import build_hull
        return build_hull(cls, "displacement", length_m=length_m, beam_m=beam_m, draft_m=draft_m, depth_m=depth_m,
                          form=form, form_overrides=form_overrides, keel=keel, rudder=rudder, shaft=shaft,
                          propeller=propeller, deckhouse=deckhouse, cargo_hold=cargo_hold, mast=mast,
                          deckhouse_position=deckhouse_position, waterline_cut=waterline_cut, reference=reference,
                          n_stations=n_stations, n_girth=n_girth, reflection=reflection, max_sagitta_m=max_sagitta_m)

    @classmethod
    def broken_wreck_hull(cls, length_m: float = 22.0, beam_m: float = 5.6, depth_m: float = 3.2, *,
                          draft_m: float | None = None, burial_depth_m: float | None = None,
                          debris_count: int | None = None, seed: int = 1,
                          form: str = "broken_wreck", form_overrides: dict | None = None,
                          reference: str = "keel", n_stations: int = 24, n_girth: int = 12,
                          reflection: complex = 1.0, max_sagitta_m: float | None = None) -> "TriangleMesh":
        """A broken upright steel wreck from the `broken_wreck` form table (`sim/hull_forms.py`, `ours, unconfirmed`):
        displacement hull lines with open collapsed deck, continuous port/starboard gunwale L-rails, seeded random
        side-plating gaps for comb-like shadows, transverse frames & broken deck beams, collapsed interior clutter,
        partial burial clipped at z <= 0, and a seeded debris field around the hull."""
        from .hull_forms import build_broken_wreck
        return build_broken_wreck(cls, length_m=length_m, beam_m=beam_m, depth_m=depth_m, draft_m=draft_m,
                                  burial_depth_m=burial_depth_m, debris_count=debris_count, seed=seed,
                                  form=form, form_overrides=form_overrides, reference=reference,
                                  n_stations=n_stations, n_girth=n_girth, reflection=reflection,
                                  max_sagitta_m=max_sagitta_m)



# --- vectorized Morton-sorted linear bounding volume hierarchy (LBVH) ------------------------

def _expand_bits_10(v: np.ndarray) -> np.ndarray:
    x = v.astype(np.uint32) & np.uint32(0x3FF)
    x = (x | (x << np.uint32(16))) & np.uint32(0x030000FF)
    x = (x | (x << np.uint32(8))) & np.uint32(0x0300F00F)
    x = (x | (x << np.uint32(4))) & np.uint32(0x030C30C3)
    x = (x | (x << np.uint32(2))) & np.uint32(0x09249249)
    return x


def _morton_codes_30(points: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    span = np.maximum(hi - lo, 1e-12)
    normed = np.clip((points - lo) / span, 0.0, 1.0)
    q = np.clip(np.floor(normed * 1024.0), 0.0, 1023.0).astype(np.uint32)
    return (_expand_bits_10(q[:, 0]) << np.uint32(2)) | (_expand_bits_10(q[:, 1]) << np.uint32(1)) | _expand_bits_10(q[:, 2])


def _moller_trumbore_pairs(origins: np.ndarray, dirs: np.ndarray,
                           v0: np.ndarray, e1: np.ndarray, e2: np.ndarray,
                           t_min: np.ndarray | float, t_max: np.ndarray | float,
                           bary_eps: float = 1e-9) -> tuple[np.ndarray, np.ndarray]:
    """Batched Moller-Trumbore intersection (Moller and Trumbore 1997, J. Graphics Tools 2(1):21-28,
    `via secondary`; vectorized NumPy pair kernel `ours`) on paired rays (`origins [K, 3]`,
    `dirs [K, 3]`) and triangles (`v0 [K, 3]`, `e1 [K, 3]`, `e2 [K, 3]`). Returns `(hit [K], t [K])`."""
    h = np.cross(dirs, e2)
    det = np.einsum("kc,kc->k", e1, h)
    scale = (np.linalg.norm(dirs, axis=1)
             * np.linalg.norm(e1, axis=1)
             * np.linalg.norm(e2, axis=1))
    valid = np.abs(det) > 1e-12 * np.maximum(scale, 1e-30)
    inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)
    s = origins - v0
    u = inv_det * np.einsum("kc,kc->k", s, h)
    valid &= (u >= -bary_eps) & (u <= 1.0 + bary_eps)
    q = np.cross(s, e1)
    v = inv_det * np.einsum("kc,kc->k", dirs, q)
    valid &= (v >= -bary_eps) & (u + v <= 1.0 + bary_eps)
    t = inv_det * np.einsum("kc,kc->k", e2, q)
    valid &= (t > t_min) & (t < t_max)
    return valid, t


class MeshBVH:
    """30-bit Morton-sorted complete binary AABB hierarchy in C++20 + OpenMP (`libs/sim/src/mesh_targets.cpp`),
    with an identical vectorized NumPy fallback (Lauterbach et al. 2009 LBVH ordering `via secondary`;
    heap layout, stack-based C++ traversal, and wavefront NumPy traversal `ours`)."""

    AABB_PAD = 1e-9
    RAY_CHUNK = 32768

    def __init__(self, mesh: TriangleMesh):
        self.mesh = mesh
        n_f = mesh.n_faces
        self.n_faces = n_f
        self._cpp_bvh = None
        self._np_ready = False
        self._order: np.ndarray | None = None
        self._bmin: np.ndarray | None = None
        self._bmax: np.ndarray | None = None
        self._v0: np.ndarray | None = None
        self._e1: np.ndarray | None = None
        self._e2: np.ndarray | None = None
        if n_f == 0:
            self.depth = 0
            self.leaf_base = 1
            self._order = np.zeros(0, dtype=np.int64)
            self._bmin = np.full((2, 3), np.inf)
            self._bmax = np.full((2, 3), -np.inf)
            self._v0 = np.zeros((0, 3))
            self._e1 = np.zeros((0, 3))
            self._e2 = np.zeros((0, 3))
            self._np_ready = True
            return

        depth = 0
        while (1 << depth) < n_f:
            depth += 1
        self.depth = depth
        self.leaf_base = 1 << depth
        if not _use_cpp_mesh(None):
            self._ensure_numpy()

    def _get_cpp_bvh(self):
        if self._cpp_bvh is None:
            m = self.mesh
            lo, hi = m.bounds
            max_e = float(m.max_edge.max()) if m.n_faces > 0 else 0.0
            self._cpp_bvh = core.sim_mesh_bvh_build(
                m.v0, m.v1, m.v2, m.areas, m.normals, m.centroids,
                m.bbox_min, m.bbox_max, m.reflection,
                (float(lo[0]), float(lo[1]), float(lo[2])),
                (float(hi[0]), float(hi[1]), float(hi[2])),
                max_e, bool(m.two_sided),
            )
        return self._cpp_bvh

    def _ensure_numpy(self) -> None:
        if self._np_ready:
            return
        mesh = self.mesh
        n_f = self.n_faces
        lo, hi = mesh.bounds
        codes = _morton_codes_30(mesh.centroids, lo, hi)
        order = np.argsort(codes, kind="stable")
        self._order = order
        self._v0 = mesh.v0[order]
        self._e1 = (mesh.v1 - mesh.v0)[order]
        self._e2 = (mesh.v2 - mesh.v0)[order]

        leaf_base = self.leaf_base
        bmin = np.full((2 * leaf_base, 3), np.inf, dtype=float)
        bmax = np.full((2 * leaf_base, 3), -np.inf, dtype=float)
        bmin[leaf_base:leaf_base + n_f] = mesh.bbox_min[order] - self.AABB_PAD
        bmax[leaf_base:leaf_base + n_f] = mesh.bbox_max[order] + self.AABB_PAD

        level = leaf_base >> 1
        while level >= 1:
            bmin[level:2 * level] = np.minimum(bmin[2 * level:4 * level:2],
                                               bmin[2 * level + 1:4 * level:2])
            bmax[level:2 * level] = np.maximum(bmax[2 * level:4 * level:2],
                                               bmax[2 * level + 1:4 * level:2])
            level >>= 1
        self._bmin = bmin
        self._bmax = bmax
        self._np_ready = True

    @property
    def order(self) -> np.ndarray:
        self._ensure_numpy()
        assert self._order is not None
        return self._order

    @property
    def bmin(self) -> np.ndarray:
        self._ensure_numpy()
        assert self._bmin is not None
        return self._bmin

    @property
    def bmax(self) -> np.ndarray:
        self._ensure_numpy()
        assert self._bmax is not None
        return self._bmax

    @property
    def v0(self) -> np.ndarray:
        self._ensure_numpy()
        assert self._v0 is not None
        return self._v0

    @property
    def e1(self) -> np.ndarray:
        self._ensure_numpy()
        assert self._e1 is not None
        return self._e1

    @property
    def e2(self) -> np.ndarray:
        self._ensure_numpy()
        assert self._e2 is not None
        return self._e2

    @staticmethod
    def _slab_test(orig: np.ndarray, inv_d: np.ndarray, nz: np.ndarray,
                   bmin: np.ndarray, bmax: np.ndarray,
                   t_min: float, t_max: np.ndarray | float) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            t0 = (bmin - orig) * inv_d
            t1 = (bmax - orig) * inv_d
        inside = (orig >= bmin) & (orig <= bmax)
        near = np.where(nz, np.minimum(t0, t1), np.where(inside, -np.inf, np.inf))
        far = np.where(nz, np.maximum(t0, t1), np.where(inside, np.inf, -np.inf))
        enter = np.maximum(near[:, 0], np.maximum(near[:, 1], near[:, 2]))
        leave = np.minimum(far[:, 0], np.minimum(far[:, 1], far[:, 2]))
        return (enter <= leave) & (leave >= t_min) & (enter <= t_max)

    def _candidate_leaves(self, origins: np.ndarray, dirs: np.ndarray,
                          t_min: float, t_max: float) -> tuple[np.ndarray, np.ndarray]:
        """Return `(ray_idx, sorted_leaf_idx)` pairs whose leaf AABBs intersect the rays."""
        n_r = len(origins)
        if n_r == 0 or self.n_faces == 0:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty

        self._ensure_numpy()
        bmin, bmax = self._bmin, self._bmax
        assert bmin is not None and bmax is not None
        nz = np.abs(dirs) > 1e-30
        inv_d = np.where(nz, 1.0 / np.where(nz, dirs, 1.0), 0.0)

        root_hit = self._slab_test(origins, inv_d, nz,
                                   bmin[1][None, :], bmax[1][None, :], t_min, t_max)
        ray_ids = np.nonzero(root_hit)[0]
        if len(ray_ids) == 0:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty
        node_ids = np.ones(len(ray_ids), dtype=np.int64)

        for _ in range(self.depth):
            left = 2 * node_ids
            right = left + 1
            cand_rays = np.concatenate([ray_ids, ray_ids])
            cand_nodes = np.concatenate([left, right])
            hit = self._slab_test(origins[cand_rays], inv_d[cand_rays], nz[cand_rays],
                                  bmin[cand_nodes], bmax[cand_nodes], t_min, t_max)
            ray_ids = cand_rays[hit]
            node_ids = cand_nodes[hit]
            if len(ray_ids) == 0:
                break

        leaf_idx = node_ids - self.leaf_base
        valid_leaf = (leaf_idx >= 0) & (leaf_idx < self.n_faces)
        return ray_ids[valid_leaf], leaf_idx[valid_leaf]

    def occluded(self, origins, targets, *, t_min: float = 1e-5, t_max: float = 1.0 - 1e-4,
                 ignore_face: np.ndarray | None = None,
                 engine: str | None = None) -> np.ndarray:
        """`[N]` bool: True where the open segment `origins + t (targets - origins)`,
        `t in (t_min, t_max)`, hits at least one mesh triangle."""
        org_raw = np.atleast_2d(np.asarray(origins, dtype=float))
        tgt_raw = np.atleast_2d(np.asarray(targets, dtype=float))
        n_r = max(len(org_raw), len(tgt_raw)) if (len(org_raw) and len(tgt_raw)) else 0
        if n_r == 0 or self.n_faces == 0:
            return np.zeros(n_r, dtype=bool)
        if _use_cpp_mesh(engine):
            ign_arr = (None if ignore_face is None
                       else np.atleast_1d(np.asarray(ignore_face, dtype=np.int64)))
            return core.sim_mesh_bvh_occluded(
                self._get_cpp_bvh(), org_raw, tgt_raw, float(t_min), float(t_max), ign_arr
            )
        out = np.zeros(n_r, dtype=bool)
        self._ensure_numpy()
        org = np.broadcast_to(org_raw, (n_r, 3))
        tgt = np.broadcast_to(tgt_raw, (n_r, 3))
        ign = None if ignore_face is None else np.broadcast_to(np.asarray(ignore_face, dtype=np.int64), (n_r,))
        for s0 in range(0, n_r, self.RAY_CHUNK):
            s1 = min(s0 + self.RAY_CHUNK, n_r)
            o_c = org[s0:s1]
            d_c = tgt[s0:s1] - o_c
            r_id, l_id = self._candidate_leaves(o_c, d_c, t_min, t_max)
            if len(r_id) == 0:
                continue
            if ign is not None:
                orig_face = self.order[l_id]
                keep = orig_face != ign[s0:s1][r_id]
                r_id, l_id = r_id[keep], l_id[keep]
                if len(r_id) == 0:
                    continue
            hit, _ = _moller_trumbore_pairs(o_c[r_id], d_c[r_id],
                                            self.v0[l_id], self.e1[l_id], self.e2[l_id],
                                            t_min, t_max)
            if np.any(hit):
                out[s0 + r_id[hit]] = True
        return out

    def first_hit(self, origins, directions, *, t_min: float = 1e-5, t_max: float = np.inf,
                  ignore_face: np.ndarray | None = None,
                  engine: str | None = None):
        """Closest intersection along `origins + t * directions` (`t in (t_min, t_max)`).

        Returns `(hit [N] bool, t [N] float, face [N] int64, point [N, 3] float)`.
        """
        org_raw = np.atleast_2d(np.asarray(origins, dtype=float))
        dir_raw = np.atleast_2d(np.asarray(directions, dtype=float))
        n_r = max(len(org_raw), len(dir_raw)) if (len(org_raw) and len(dir_raw)) else 0
        if n_r == 0 or self.n_faces == 0:
            return (np.zeros(n_r, dtype=bool), np.full(n_r, np.inf, dtype=float),
                    np.full(n_r, -1, dtype=np.int64), np.zeros((n_r, 3)))
        if _use_cpp_mesh(engine):
            ign_arr = (None if ignore_face is None
                       else np.atleast_1d(np.asarray(ignore_face, dtype=np.int64)))
            return core.sim_mesh_bvh_first_hit(
                self._get_cpp_bvh(), org_raw, dir_raw, float(t_min), float(t_max), ign_arr
            )
        best_t = np.full(n_r, np.inf, dtype=float)
        best_face = np.full(n_r, -1, dtype=np.int64)
        self._ensure_numpy()
        org = np.broadcast_to(org_raw, (n_r, 3))
        dirs = np.broadcast_to(dir_raw, (n_r, 3))
        ign = None if ignore_face is None else np.broadcast_to(np.asarray(ignore_face, dtype=np.int64), (n_r,))
        for s0 in range(0, n_r, self.RAY_CHUNK):
            s1 = min(s0 + self.RAY_CHUNK, n_r)
            o_c, d_c = org[s0:s1], dirs[s0:s1]
            r_id, l_id = self._candidate_leaves(o_c, d_c, t_min, t_max)
            if len(r_id) == 0:
                continue
            orig_face = self.order[l_id]
            if ign is not None:
                keep = orig_face != ign[s0:s1][r_id]
                r_id, l_id, orig_face = r_id[keep], l_id[keep], orig_face[keep]
                if len(r_id) == 0:
                    continue
            hit, t_val = _moller_trumbore_pairs(o_c[r_id], d_c[r_id],
                                                self.v0[l_id], self.e1[l_id], self.e2[l_id],
                                                t_min, t_max)
            if not np.any(hit):
                continue
            hr, ht, hf = r_id[hit], t_val[hit], orig_face[hit]
            # Sort by descending t so the last write per ray in slice assignment is the smallest t!
            desc = np.argsort(ht)[::-1]
            sub_t = best_t[s0:s1]
            sub_f = best_face[s0:s1]
            sub_t[hr[desc]] = ht[desc]
            sub_f[hr[desc]] = hf[desc]
        hit_mask = np.isfinite(best_t)
        pts = np.where(hit_mask[:, None], org + np.where(hit_mask, best_t, 0.0)[:, None] * dirs, org)
        return hit_mask, best_t, best_face, pts

    def brute_force_occluded(self, origins, targets, *, t_min: float = 1e-5,
                             t_max: float = 1.0 - 1e-4) -> np.ndarray:
        """All-pairs Moller-Trumbore reference check (for verifying `MeshBVH.occluded`)."""
        org_raw = np.atleast_2d(np.asarray(origins, dtype=float))
        tgt_raw = np.atleast_2d(np.asarray(targets, dtype=float))
        n_r = max(len(org_raw), len(tgt_raw)) if (len(org_raw) and len(tgt_raw)) else 0
        out = np.zeros(n_r, dtype=bool)
        if n_r == 0 or self.n_faces == 0:
            return out
        org = np.broadcast_to(org_raw, (n_r, 3))
        tgt = np.broadcast_to(tgt_raw, (n_r, 3))
        dirs = tgt - org
        e1 = self.mesh.v1 - self.mesh.v0
        e2 = self.mesh.v2 - self.mesh.v0
        for i in range(n_r):
            o_rep = np.broadcast_to(org[i], (self.n_faces, 3))
            d_rep = np.broadcast_to(dirs[i], (self.n_faces, 3))
            hit, _ = _moller_trumbore_pairs(o_rep, d_rep, self.mesh.v0, e1, e2, t_min, t_max)
            out[i] = bool(np.any(hit))
        return out


# --- Kirchhoff / PO + multi-bounce SBR target shape ------------------------------------------

def _virtual_bounce_points(p_start: np.ndarray, p_end: np.ndarray, total_path: np.ndarray,
                           d_tx_img: np.ndarray, d_rx: np.ndarray,
                           tx: np.ndarray, rx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Place each multi-bounce return at the virtual image point along its bisector so that
    `||tx - p_virt|| + ||rx - p_virt|| == total_path`, and return `(p_virt, spreading_scale)`."""
    moved = 0.5 * (p_start + p_end)
    for _ in range(4):
        s, r = _directions(moved, tx, rx)
        b = s + r
        now = np.linalg.norm(tx - moved, axis=1) + np.linalg.norm(rx - moved, axis=1)
        b_norm = np.maximum(np.linalg.norm(b, axis=1), 1e-6)
        moved = moved - (b / b_norm[:, None]) * ((total_path - now) / b_norm)[:, None]
    r_tx_v = np.linalg.norm(tx - moved, axis=1)
    r_rx_v = np.linalg.norm(rx - moved, axis=1)
    scale = (r_tx_v * r_rx_v) / np.maximum(d_tx_img * d_rx, 1e-30)
    return moved, scale


def _default_sbr_mesh(mesh: TriangleMesh, sbr_max_edge_m: float | None,
                      sbr_subdivisions: int | None, target_tubes: int = 1200) -> TriangleMesh:
    if sbr_max_edge_m is not None:
        return mesh.subdivide(float(sbr_max_edge_m))
    if sbr_subdivisions is not None:
        return mesh.subdivide_uniform(int(sbr_subdivisions))
    if mesh.n_faces == 0:
        return mesh
    edge = max(float(np.sqrt(2.0 * max(mesh.total_area, 1e-12) / float(target_tubes))), 1e-4)
    if float(mesh.max_edge.max()) > edge:
        return mesh.subdivide(edge)
    return mesh


@dataclass
class MeshShape(Shape):
    """A triangle mesh scattering by 1-bounce Helmholtz-Kirchhoff / physical optics (Lavia et al.
    2018 arXiv:1805.06945 Eq. 1 `confirmed`, conjugated to `exp(+i omega t)` with `FLAT_PHASE = +1j`;
    Gordon 1975 IEEE Trans. AP-23(5):690-694 planar-polygon integral `via secondary` / `ours`) on lit
    unoccluded facets, plus opt-in multi-bounce shooting-and-bouncing rays (`sbr_bounces >= 2`;
    Ling, Chou and Lee 1989 IEEE Trans. AP-37(2):194-205 `via secondary`; scalar acoustic ray-tube
    formulation `ours`; a related idea in `NVIDIA/cuRF` v0.1.0, Apache-2.0, README level only:
    docs/OPEN_SOURCE.md 3.15)."""

    mesh: TriangleMesh
    self_shadow: bool = True
    sbr_bounces: int = 1
    sbr_max_edge_m: float | None = None
    sbr_subdivisions: int | None = None
    cast_shadow: bool = True
    roughness_rms_m: float = 0.0
    roughness_bounces: str = "first"
    edge_diffraction: bool = False
    edge_min_dihedral_deg: float = 0.5
    edge_element_m: float | None = None

    def __post_init__(self):
        if int(self.sbr_bounces) < 1:
            raise ValueError("MeshShape: sbr_bounces must be >= 1")
        self.roughness_rms_m = float(self.roughness_rms_m or 0.0)
        if self.roughness_rms_m < 0.0:
            raise ValueError("MeshShape: roughness_rms_m must be >= 0")
        self.roughness_bounces = str(self.roughness_bounces or "first")
        if self.roughness_bounces not in ("first", "all"):
            raise ValueError("MeshShape: roughness_bounces must be 'first' (single-bounce facets only, the default) "
                             "or 'all' (also every SBR bounce)")
        self.sbr_bounces = int(self.sbr_bounces)
        self.sbr_mesh = (_default_sbr_mesh(self.mesh, self.sbr_max_edge_m, self.sbr_subdivisions)
                         if self.sbr_bounces >= 2 else None)
        self.n_po = self.mesh.n_faces
        self.n_sbr = 0 if self.sbr_mesh is None else self.sbr_mesh.n_faces
        self.edges = None
        self._edge_count_cache: dict = {}
        if self.edge_diffraction:
            from .edge_diffraction import mesh_edges
            self.edges = mesh_edges(self.mesh, float(self.edge_min_dihedral_deg))
            if self.edge_element_m is None:
                raise ValueError("MeshShape: edge_diffraction needs edge_element_m (m; about a quarter of the "
                                 "shortest wavelength, so the edge elements sum coherently)")
            from .edge_diffraction import edge_element_counts
            self.n_edge = int(edge_element_counts(self.edges, float(self.edge_element_m)).sum())
        else:
            self.n_edge = 0
        self.n = self.n_po + self.n_edge + self.n_sbr

    def _roughness_factor(self, tx: np.ndarray, rx: np.ndarray, k: float) -> np.ndarray | float:
        """Coherent (specular) field factor of a facet with Gaussian height roughness of rms `roughness_rms_m`:
        chi = exp(-(k C sigma)^2 / 2), C = -(cos theta_1 + cos theta_2), so the coherent intensity is
        I_0 exp(-g), g = k^2 sigma^2 C^2 (Jafari et al. 2005, arXiv:physics/0504149, Eqs. 2 and 11, `confirmed`;
        after Ogilvy, Theory of Wave Scattering from Random Rough Surfaces, `via secondary`). Here
        k C = -k n.(s + r) with the facet normal and the unit vectors to projector and receiver (`ours`: per facet,
        at its centroid). Monostatic at normal incidence: exp(-2 k^2 sigma^2). With `roughness_bounces: all` the SBR
        tubes take the same factor at every bounce (`_sbr_evaluate`, sonar-h5es). The energy taken from the facets is
        not put back: the diffuse part is the separate Lambert layer (`material` / `diffuse`), not energy-balanced."""
        if self.roughness_rms_m <= 0.0:
            return 1.0
        m = self.mesh
        s_dir, r_dir = _directions(m.centroids, tx, rx)
        kc = k * np.einsum("fc,fc->f", s_dir + r_dir, m.normals)
        return np.exp(-0.5 * (kc * self.roughness_rms_m) ** 2)

    def _ga_btm_evaluate(self, tx: np.ndarray, rx: np.ndarray, k: float, *,
                         engine: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Opt-in `edge_diffraction` (sonar-r6hk): geometric acoustics (each facet's specular image) plus first-order
        edge diffraction by secondary edge sources (Svensson, Fred and Vanderkooy 1999, J. Acoust. Soc. Am. 106 (5),
        2331-2344, eqs. (1)-(4), (21), (35), (36), `confirmed`; `sim/edge_diffraction.py`), in place of physical optics
        for this mesh, so the edges are not counted twice. Returns n_faces image slots (the facet centroid and 0 where
        a facet has no image) followed by the edge elements. NumPy only (the BVH shadow test may run in C++)."""
        from .edge_diffraction import edge_sources, facet_images
        m = self.mesh
        pts = m.centroids.copy()
        amp = np.zeros(m.n_faces, dtype=np.complex128)
        ip, ia, ii = facet_images(m, tx, rx)
        if len(ii) and self.self_shadow:
            lift = 1.0e-6 * max(float(m.max_edge.max()), 1.0)
            q = ip + lift * m.normals[ii] * np.sign(np.einsum("fc,fc->f", tx[None, :] - ip, m.normals[ii]))[:, None]
            vis = ~(m.bvh.occluded(tx, q, ignore_face=ii, engine=engine) | m.bvh.occluded(rx, q, ignore_face=ii, engine=engine))
            ip, ia, ii = ip[vis], ia[vis], ii[vis]
        pts[ii] = ip
        amp[ii] = ia
        e_pts, e_amp, e_idx = edge_sources(self.edges, tx, rx, float(self.edge_element_m))
        if len(e_idx) and self.self_shadow:
            ed = self.edges
            tw = ed.theta_w[e_idx]
            bis = np.cos(0.5 * tw)[:, None] * ed.u1[e_idx] + np.sin(0.5 * tw)[:, None] * ed.n1[e_idx]
            q = e_pts + 1.0e-5 * bis
            live = np.nonzero(e_amp != 0.0)[0]
            if len(live):
                occ = m.bvh.occluded(tx, q[live], engine=engine) | m.bvh.occluded(rx, q[live], engine=engine)
                e_amp[live[occ]] = 0.0
        return np.vstack([pts, e_pts]), np.concatenate([amp, e_amp])

    def _po_evaluate(self, tx: np.ndarray, rx: np.ndarray, k: float, *,
                     engine: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        if self.edge_diffraction:
            return self._ga_btm_evaluate(tx, rx, k, engine=engine)
        pts, amp = self._po_evaluate_smooth(tx, rx, k, engine=engine)
        if self.roughness_rms_m > 0.0 and len(amp):
            amp = amp * self._roughness_factor(tx, rx, k)
        return pts, amp

    def _po_evaluate_smooth(self, tx: np.ndarray, rx: np.ndarray, k: float, *,
                            engine: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        m = self.mesh
        if m.n_faces == 0:
            return np.zeros((0, 3)), np.zeros(0, dtype=np.complex128)
        if _use_cpp_mesh(engine):
            return core.sim_mesh_po_evaluate(
                m.bvh._get_cpp_bvh(),
                (float(tx[0]), float(tx[1]), float(tx[2])),
                (float(rx[0]), float(rx[1]), float(rx[2])),
                float(k), bool(self.self_shadow), **_device_kw(),
            )
        pts = m.centroids
        s, r = _directions(pts, tx, rx)
        cs = np.einsum("fc,fc->f", s, m.normals)
        cr = np.einsum("fc,fc->f", r, m.normals)
        lit_front = (cs > 0.0) & (cr > 0.0)
        lit_back = (cs < 0.0) & (cr < 0.0) if m.two_sided else np.zeros(m.n_faces, dtype=bool)
        lit = lit_front | lit_back
        amp = np.zeros(m.n_faces, dtype=np.complex128)
        if not np.any(lit):
            return pts.copy(), amp

        idx = np.nonzero(lit)[0]
        if self.self_shadow:
            occ_tx = m.bvh.occluded(tx, pts[idx], ignore_face=idx, engine="numpy")
            occ_rx = (occ_tx if np.allclose(tx, rx)
                      else m.bvh.occluded(rx, pts[idx], ignore_face=idx, engine="numpy"))
            idx = idx[~(occ_tx | occ_rx)]
            if len(idx) == 0:
                return pts.copy(), amp

        sign = np.where(lit_front[idx], 1.0, -1.0)
        obliquity = 0.5 * sign * (cs[idx] + cr[idx])
        q = k * (s[idx] + r[idx])
        integral = triangle_phase_integral(m.v0[idx], m.v1[idx], m.v2[idx], m.areas[idx], q, engine="numpy")
        amp[idx] = FLAT_PHASE * m.reflection[idx] * (k / (2.0 * np.pi)) * obliquity * integral
        return pts.copy(), amp

    def _sbr_evaluate(self, tx: np.ndarray, rx: np.ndarray, k: float, *,
                      engine: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        sm = self.sbr_mesh
        assert sm is not None
        n_m = sm.n_faces
        if n_m == 0:
            return sm.centroids.copy(), np.zeros(0, dtype=np.complex128)
        # Opt-in per-bounce roughness (`roughness_bounces: all`, sonar-h5es): each tube's amplitude takes
        # exp(-sigma^2 sum_b (k n_b.(k_out,b - k_in,b))^2 / 2), the single-bounce facet factor of `_roughness_factor`
        # (Jafari et al. 2005 eq. 2, `confirmed`) at every bounce's own geometry; the last bounce's out direction is the
        # receiver's. Multiplying the bounces' coherent factors is `ours`.
        sbr_sigma = self.roughness_rms_m if self.roughness_bounces == "all" else 0.0
        if _use_cpp_mesh(engine):
            return core.sim_mesh_sbr_evaluate(
                self.mesh.bvh._get_cpp_bvh(),
                sm.v0, sm.v1, sm.v2, sm.normals, sm.centroids, sm.reflection,
                bool(sm.two_sided),
                (float(tx[0]), float(tx[1]), float(tx[2])),
                (float(rx[0]), float(rx[1]), float(rx[2])),
                float(k), int(self.sbr_bounces), bool(self.self_shadow), **_device_kw(),
                **({"roughness_rms_m": sbr_sigma} if sbr_sigma > 0.0 else {}),
            )
        out_pts = sm.centroids.copy()
        out_amp = np.zeros(n_m, dtype=np.complex128)

        bvh = self.mesh.bvh
        # Tiny irrational barycentric perturbation (~1e-6) prevents rays on symmetric sub-triangles
        # from hitting a 2-face hinge edge at tau == 0 and skipping one of the two corner reflections.
        p1 = (1.0 / 3.0 + 1.3e-6) * sm.v0 + (1.0 / 3.0 - 0.7e-6) * sm.v1 + (1.0 / 3.0 - 0.6e-6) * sm.v2
        s1, _ = _directions(p1, tx, rx)
        cs1 = np.einsum("fc,fc->f", s1, sm.normals)
        lit1 = (cs1 > 1e-6) | ((cs1 < -1e-6) if sm.two_sided else False)
        active = np.nonzero(lit1)[0]
        if len(active) == 0:
            return out_pts, out_amp

        n1_sign = np.where(cs1[active] > 0.0, 1.0, -1.0)
        n1 = sm.normals[active] * n1_sign[:, None]
        lift = max(1e-5, 1e-5 * float(self.mesh.max_edge.max()))
        if self.self_shadow:
            occ1 = bvh.occluded(tx, p1[active] + lift * n1, t_min=1e-6, t_max=1.0 - 1e-6, engine="numpy")
            active = active[~occ1]
            n1 = n1[~occ1]
            if len(active) == 0:
                return out_pts, out_amp

        # Initial ray-tube state at bounce 1
        tube_slot = active.copy()
        pos = p1[active]
        p_first = pos.copy()
        d1_vec = pos - tx[None, :]
        d1 = np.linalg.norm(d1_vec, axis=1)
        k_in = d1_vec / np.maximum(d1[:, None], 1e-30)
        k_dir = k_in - 2.0 * np.einsum("rc,rc->r", k_in, n1)[:, None] * n1
        rho = sm.reflection[active].copy()
        rough_q2 = (2.0 * k * np.einsum("rc,rc->r", k_in, n1)) ** 2 if sbr_sigma > 0.0 else None
        internal_len = np.zeros(len(active), dtype=float)
        cur_face = np.full(len(active), -1, dtype=np.int64)

        # Corner offsets of each sub-triangle around its centroid on facet 1
        c1 = sm.centroids[active]
        w0 = sm.v0[active] - c1
        w1 = sm.v1[active] - c1
        w2 = sm.v2[active] - c1

        for bounce in range(2, self.sbr_bounces + 1):
            ray_origin = pos + lift * n1 if bounce == 2 else pos
            ign = None if bounce == 2 else cur_face
            hit_tmin = 1e-6 if bounce == 2 else 1e-9
            hit, tau, face_b, p_b = bvh.first_hit(ray_origin, k_dir, t_min=hit_tmin, ignore_face=ign, engine="numpy")
            if not np.any(hit):
                break
            if bounce == 2:
                # Correct tau for the tiny normal lift: true segment from `pos` to `p_b`.
                tau = np.linalg.norm(p_b - pos, axis=1)

            nb_raw = self.mesh.normals[face_b[hit]]
            cos_b = -np.einsum("rc,rc->r", k_dir[hit], nb_raw)
            front = cos_b > 1e-6
            back = (cos_b < -1e-6) if self.mesh.two_sided else np.zeros_like(front)
            valid_b = front | back
            if not np.any(valid_b):
                break

            sub = np.nonzero(hit)[0][valid_b]
            nb_sign = np.where(front[valid_b], 1.0, -1.0)
            nb = nb_raw[valid_b] * nb_sign[:, None]
            kb_in = k_dir[sub]
            kb_dot_n = np.einsum("rc,rc->r", kb_in, nb)            # negative (< -1e-6)

            # Project ray-tube corner offsets along kb_in onto facet b's plane
            w0 = w0[sub] - (np.einsum("rc,rc->r", w0[sub], nb) / kb_dot_n)[:, None] * kb_in
            w1 = w1[sub] - (np.einsum("rc,rc->r", w1[sub], nb) / kb_dot_n)[:, None] * kb_in
            w2 = w2[sub] - (np.einsum("rc,rc->r", w2[sub], nb) / kb_dot_n)[:, None] * kb_in

            pos = p_b[sub]
            cur_face = face_b[sub]
            internal_len = internal_len[sub] + tau[sub]
            d1 = d1[sub]
            p_first = p_first[sub]
            tube_slot = tube_slot[sub]
            rho = rho[sub] * self.mesh.reflection[cur_face]
            if rough_q2 is not None:
                rough_q2 = rough_q2[sub]
            k_out = kb_in - 2.0 * kb_dot_n[:, None] * nb
            k_dir = k_out

            # Determine which rays exit at this bounce vs continue to bounce + 1
            if bounce < self.sbr_bounces:
                next_hit, _, _, _ = bvh.first_hit(pos, k_out, t_min=1e-9, ignore_face=cur_face, engine="numpy")
                exits = ~next_hit
            else:
                exits = np.ones(len(pos), dtype=bool)

            if np.any(exits):
                ex = np.nonzero(exits)[0]
                p_ex = pos[ex]
                n_ex = nb[ex]
                r_vec = rx[None, :] - p_ex
                d_rx = np.linalg.norm(r_vec, axis=1)
                r_hat = r_vec / np.maximum(d_rx[:, None], 1e-30)
                cr_ex = np.einsum("rc,rc->r", r_hat, n_ex)
                vis_rx = cr_ex > 1e-6
                if self.self_shadow and np.any(vis_rx):
                    occ_rx = bvh.occluded(p_ex[vis_rx], rx, t_min=1e-6, t_max=1.0 - 1e-5,
                                          ignore_face=cur_face[ex][vis_rx], engine="numpy")
                    vis_idx = np.nonzero(vis_rx)[0]
                    vis_rx[vis_idx[occ_rx]] = False
                if np.any(vis_rx):
                    ok = ex[vis_rx]
                    p_ok = pos[ok]
                    n_ok = nb[ok]
                    r_ok = r_hat[vis_rx]
                    kin_ok = kb_in[ok]
                    kout_ok = k_out[ok]
                    ew0, ew1, ew2 = w0[ok], w1[ok], w2[ok]
                    area_b = 0.5 * np.linalg.norm(np.cross(ew1 - ew0, ew2 - ew0), axis=1)
                    q_sbr = k * (r_ok - kout_ok)
                    integ = triangle_phase_integral(ew0, ew1, ew2, area_b, q_sbr, engine="numpy")
                    obliq = 0.5 * np.einsum("rc,rc->r", -kin_ok + r_ok, n_ok)
                    tot_path = d1[ok] + internal_len[ok] + d_rx[vis_rx]
                    p_virt, sp_scale = _virtual_bounce_points(
                        p_first[ok], p_ok, tot_path, d1[ok] + internal_len[ok], d_rx[vis_rx], tx, rx)
                    slots = tube_slot[ok]
                    out_pts[slots] = p_virt
                    out_amp[slots] = FLAT_PHASE * rho[ok] * (k / (2.0 * np.pi)) * obliq * integ * sp_scale
                    if rough_q2 is not None:
                        q2_ok = rough_q2[ok] + (2.0 * k * obliq) ** 2
                        out_amp[slots] = out_amp[slots] * np.exp(-0.5 * sbr_sigma ** 2 * q2_ok)

            if bounce < self.sbr_bounces:
                cont = np.nonzero(~exits)[0]
                if len(cont) == 0:
                    break
                pos = pos[cont]
                cur_face = cur_face[cont]
                internal_len = internal_len[cont]
                d1 = d1[cont]
                p_first = p_first[cont]
                tube_slot = tube_slot[cont]
                rho = rho[cont]
                if rough_q2 is not None:
                    rough_q2 = rough_q2[cont] + (2.0 * k * kb_dot_n[cont]) ** 2
                k_dir = k_dir[cont]
                w0, w1, w2 = w0[cont], w1[cont], w2[cont]

        return out_pts, out_amp

    def evaluate(self, tx, rx, k, *, engine: str | None = None):
        tx_a = np.asarray(tx, dtype=float)
        rx_a = np.asarray(rx, dtype=float)
        po_pts, po_amp = self._po_evaluate(tx_a, rx_a, float(k), engine=engine)
        if self.sbr_bounces < 2:
            return po_pts, po_amp
        sbr_pts, sbr_amp = self._sbr_evaluate(tx_a, rx_a, float(k), engine=engine)
        return np.vstack([po_pts, sbr_pts]), np.concatenate([po_amp, sbr_amp])

    def nominal(self):
        out = [self.mesh.centroids]
        if self.edges is not None:
            from .edge_diffraction import edge_element_counts
            mid = 0.5 * (self.edges.p0 + self.edges.p1)
            out.append(np.repeat(mid, edge_element_counts(self.edges, float(self.edge_element_m)), axis=0))
        if self.sbr_mesh is not None:
            out.append(self.sbr_mesh.centroids)
        return np.vstack(out)

    def checks(self, tx, rx, k):
        if self.mesh.n_faces == 0:
            return []
        lo, hi = self.mesh.bounds
        centre = 0.5 * (lo + hi)
        max_e = float(self.mesh.max_edge.max())
        return _far_field_message("mesh facet", max_e, np.asarray(tx, dtype=float),
                                  np.asarray(rx, dtype=float), centre, float(k))

    def occluder(self):
        if not self.cast_shadow:
            return None
        return ("mesh", self.mesh, None)


def mesh_surface_points(mesh: TriangleMesh, density: float, rng: np.random.Generator, *,
                        lift_m: float = 2.0e-3,
                        max_down_cos: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Random points on the facets of `mesh`, `density` per square metre (area-weighted facet
    choice, uniform barycentric position), each lifted `lift_m` along its facet's normal so the
    shadow test does not stop on its own facet. Returns (positions [n, 3], normals [n, 3]).

    The opt-in diffuse (rough-surface) term of a mesh target (`diffuse:` on a `type: mesh` scene
    item, sonar-6w61, `ours`): a Lambert point layer on the mesh, the same point-scatterer model as
    the seabed and the point-sampled shapes, added to the specular Kirchhoff facets. Without it a
    mesh whose facets are many wavelengths across returns only near the specular direction.

    `max_down_cos` (sonar-r6hk): facets whose normal points down (NED +z) with a cosine above it get no points,
    e.g. the base of a mine or the keel strip of a wreck resting on the bed, which no water touches (`ours`).
    """
    if density <= 0.0:
        raise ValueError("mesh diffuse: density must be positive")
    if mesh.n_faces == 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    weight = mesh.areas.copy()
    # Facets that return nothing (reflection 0: the waterplane lid of a hull cut at the waterline, sonar-ba7d) carry
    # no points either; no shipped mesh had such a facet before.
    weight[np.abs(mesh.reflection) == 0.0] = 0.0
    if max_down_cos is not None:
        weight[mesh.normals[:, 2] > float(max_down_cos)] = 0.0
    n = int(round(float(weight.sum()) * float(density)))
    if n == 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    face = rng.choice(mesh.n_faces, size=n, p=weight / weight.sum())
    u, v = rng.uniform(0.0, 1.0, n), rng.uniform(0.0, 1.0, n)
    flip = u + v > 1.0
    u, v = np.where(flip, 1.0 - u, u), np.where(flip, 1.0 - v, v)
    v0 = mesh.v0[face]
    pts = v0 + u[:, None] * (mesh.v1[face] - v0) + v[:, None] * (mesh.v2[face] - v0)
    nrm = mesh.normals[face]
    pts = pts + float(lift_m) * nrm
    # Not lifted below the mesh's lowest vertex (NED: largest z), so an object resting on the bed keeps its
    # points above it (sonar-r6hk).
    pts[:, 2] = np.minimum(pts[:, 2], float(mesh.vertices[:, 2].max()))
    return pts, nrm.copy()


MESH_MATERIALS_FILE = "materials/mesh_materials.yaml"
_MATERIAL_KEYS = ("diffuse_mu_db", "diffuse_density", "roughness_rms_m", "roughness", "roughness_bounces",
                  "edge_diffraction", "status", "note")


def mesh_materials() -> dict:
    """The mesh material table, `configs/materials/mesh_materials.yaml` (first config root that has it; sonar-r6hk).
    Returns {"materials": {name: {...}}, "diffuse_density": float, "diffuse_lift_m": float}."""
    from ..config import config_dirs, load_yaml
    for root in config_dirs():
        path = Path(root) / MESH_MATERIALS_FILE
        if path.exists():
            return load_yaml(path)
    raise FileNotFoundError(f"mesh material table {MESH_MATERIALS_FILE} not found under the config roots")


def mesh_material(item: dict) -> dict | None:
    """The material of a `type: mesh` scene item: `material: <name>` (a row of the table) or an inline mapping with
    the same keys; None without one. Unknown names and keys raise."""
    mat = item.get("material")
    if mat is None or mat is False:
        return None
    if isinstance(mat, str):
        table = mesh_materials().get("materials", {})
        if mat not in table:
            raise ValueError(f"mesh material {mat!r} is not in {MESH_MATERIALS_FILE} (known: {sorted(table)})")
        mat = table[mat]
    if not isinstance(mat, dict):
        raise ValueError("mesh material: a name from the table or a mapping")
    bad = sorted(set(mat) - set(_MATERIAL_KEYS))
    if bad:
        raise ValueError(f"mesh material: unknown keys {bad}; known {list(_MATERIAL_KEYS)}")
    return dict(mat)


def mesh_diffuse_settings(item: dict) -> dict | None:
    """The diffuse (Lambert) layer of a mesh item: {mu_db, density, lift_m}, or None when it has none.

    The material gives `diffuse_mu_db` (and may give `diffuse_density`); the table gives the default density and
    lift; an item's own `diffuse:` mapping overrides any of them, and `diffuse: false` switches the layer off even
    when the material has one (sonar-r6hk). Without `material` and `diffuse` there is no layer (as before)."""
    own = item.get("diffuse")
    if own is False:
        return None
    mat = mesh_material(item)
    if not own and (mat is None or mat.get("diffuse_mu_db") is None):
        return None
    out: dict = {}
    if mat is not None and mat.get("diffuse_mu_db") is not None:
        table = mesh_materials()
        out = {"mu_db": float(mat["diffuse_mu_db"]),
               "density": float(mat.get("diffuse_density", table.get("diffuse_density", 1000.0))),
               "lift_m": float(table.get("diffuse_lift_m", 2.0e-3)),
               "max_down_cos": table.get("diffuse_max_down_cos")}
    if isinstance(own, dict):
        out.update(own)
    out.setdefault("mu_db", -20.0)
    out.setdefault("density", 5000.0)
    out.setdefault("lift_m", 2.0e-3)
    return out


def hull_roughness_rms(condition: str) -> float:
    """Facet rms roughness (m) of a named hull condition (sonar-h5es): the table `roughness_conditions` of
    `configs/materials/mesh_materials.yaml` gives Schultz (2007) Table I (Biofouling 23 (5), p. 336, `confirmed`):
    the average hull roughness Rt50 (maximum peak-to-trough height over a 50 mm sampling length, um), with the
    equivalent sand roughness ks and the NSTM fouling rating beside it. The rms height the facet model needs is
    Rt50 x `roughness_rt50_to_rms` (the table's factor; `ours`: Schultz gives no rms and no relation between the
    measures; see the table's comments and `docs/references/hull_roughness_schultz_2007.md`). ks is not used."""
    table = mesh_materials()
    conds = table.get("roughness_conditions") or {}
    if condition not in conds:
        raise ValueError(f"hull roughness condition {condition!r} is not in {MESH_MATERIALS_FILE} "
                         f"(known: {sorted(conds)})")
    factor = float(table["roughness_rt50_to_rms"])
    return float(conds[condition]["rt50_um"]) * 1.0e-6 * factor


def _own_roughness(d: dict, where: str) -> float | None:
    """`roughness_rms_m` (m) or `roughness` (a named condition) of one mapping; both at once is an error."""
    rms, cond = d.get("roughness_rms_m"), d.get("roughness")
    if rms is not None and cond is not None:
        raise ValueError(f"{where}: give `roughness_rms_m` or `roughness`, not both")
    if rms is not None:
        return float(rms)
    if cond is not None:
        return hull_roughness_rms(str(cond))
    return None


def mesh_roughness(item: dict) -> float:
    """Facet rms roughness (m) of a mesh item: its own `roughness_rms_m` or named `roughness` condition, else its
    material's, else 0 (smooth). Opt-in: no shipped scene or material sets either (sonar-r6hk, sonar-h5es)."""
    own = _own_roughness(item, "mesh item")
    if own is not None:
        return own
    mat = mesh_material(item)
    if mat is not None:
        m = _own_roughness(mat, "mesh material")
        if m is not None:
            return m
    return 0.0


def mesh_roughness_bounces(item: dict) -> str:
    """Which bounces of a mesh item take its facet roughness (sonar-h5es): `first` (the single-bounce PO facets only;
    the default, the behaviour before) or `all` (also every bounce of the SBR ray tubes): its own `roughness_bounces`,
    else its material's, else `first`."""
    v = item.get("roughness_bounces")
    if v is None:
        mat = mesh_material(item)
        v = mat.get("roughness_bounces") if mat is not None else None
    v = "first" if v is None else str(v)
    if v not in ("first", "all"):
        raise ValueError(f"mesh item: roughness_bounces must be 'first' or 'all', not {v!r}")
    return v


def mesh_edge_diffraction(item: dict) -> bool:
    """Opt-in first-order edge diffraction of a mesh item (sonar-r6hk): its own `edge_diffraction`, else its
    material's, else off."""
    if item.get("edge_diffraction") is not None:
        return bool(item["edge_diffraction"])
    mat = mesh_material(item)
    return bool(mat.get("edge_diffraction", False)) if mat is not None else False


def _resolve_obj_path(src):
    """A scene's `obj:` / `file:` path as given when it exists (absolute, or relative to the working directory), else
    relative to the config roots in order (configs/, then GPUSONAR_CONFIG_PATH and added roots: `config.config_dirs`),
    so a shipped scenario can name `meshes/<name>.obj` (sonar-xp9i). A path found nowhere raises FileNotFoundError
    naming where it was looked for (before, it was read as OBJ text and failed with "no vertices/faces")."""
    p = Path(str(src))
    if p.exists():
        return p
    from ..config import config_dirs
    tried = [p]
    for root in config_dirs():
        q = Path(root) / p
        if q.exists():
            return q
        tried.append(q)
    raise FileNotFoundError(f"mesh obj file {str(src)!r} not found; looked at {', '.join(str(t) for t in tried)}")


def mesh_from_config(item: dict) -> TriangleMesh:
    """Build a `TriangleMesh` from a scene item or target shape mapping."""
    refl = complex(item.get("reflection", 1.0))
    two_sided = bool(item.get("two_sided", False))
    scale = float(item.get("scale", 1.0))

    if item.get("mesh_object") is not None and isinstance(item["mesh_object"], TriangleMesh):
        mesh = item["mesh_object"]
    elif item.get("obj") is not None or item.get("file") is not None or item.get("obj_text") is not None:
        src = item.get("obj") if item.get("obj") is not None else (
            item.get("file") if item.get("file") is not None else item["obj_text"])
        if item.get("obj_text") is None:
            src = _resolve_obj_path(src)
        mesh = TriangleMesh.from_obj(src, reflection=refl, two_sided=two_sided, scale=scale)
    elif item.get("vertices") is not None and item.get("faces") is not None:
        mesh = TriangleMesh(np.asarray(item["vertices"], dtype=float) * scale,
                            item["faces"], reflection=refl, two_sided=two_sided)
    else:
        kind = str(item.get("primitive") or item.get("shape") or item.get("geometry") or "").lower()
        if kind == "mesh":
            kind = str(item.get("mesh_kind") or item.get("primitive") or "").lower()
        sag = None if item.get("max_sagitta_m") is None else float(item["max_sagitta_m"])
        if kind == "plate":
            lx = float(item.get("lx", item.get("length", 1.0)))
            ly = float(item.get("ly", item.get("width", lx)))
            mesh = TriangleMesh.plate(lx, ly, normal=item.get("normal", (0.0, 0.0, 1.0)),
                                      centre=item.get("centre", (0.0, 0.0, 0.0)),
                                      reflection=refl, two_sided=two_sided)
        elif kind == "box":
            if "size" in item:
                lx, ly, lz = (float(v) for v in item["size"])
            else:
                lx = float(item["lx"])
                ly = float(item["ly"])
                lz = float(item["lz"])
            mesh = TriangleMesh.box(lx, ly, lz, centre=item.get("centre", (0.0, 0.0, 0.0)), reflection=refl)
        elif kind == "dihedral":
            leg = float(item.get("leg_m", item.get("leg", 0.5)))
            height = float(item.get("height_m", item.get("height", leg)))
            angle = float(item.get("angle_deg", 90.0))
            mesh = TriangleMesh.dihedral(leg, height, angle_deg=angle,
                                         centre=item.get("centre", (0.0, 0.0, 0.0)),
                                         reflection=refl, two_sided=two_sided)
        elif kind == "trihedral":
            edge = float(item.get("edge_m", item.get("edge", 0.5)))
            mesh = TriangleMesh.trihedral(edge, boresight=item.get("boresight", (1.0, 0.0, 0.0)),
                                          apex=item.get("apex", item.get("centre", (0.0, 0.0, 0.0))),
                                          reflection=refl, two_sided=two_sided)
        elif kind == "cylinder_hull":
            length = float(item.get("length_m", item.get("length", 2.0)))
            radius = float(item.get("radius_m", item.get("radius", 0.25)))
            mesh = TriangleMesh.cylinder_hull(length, radius, n_azimuth=int(item.get("n_azimuth", 24)),
                                              caps=bool(item.get("caps", True)),
                                              axis=item.get("axis", (1.0, 0.0, 0.0)),
                                              centre=item.get("centre", (0.0, 0.0, 0.0)),
                                              reflection=refl, max_sagitta_m=sag)
        elif kind == "manta_mine":
            mesh = TriangleMesh.manta_mine(
                radius_bottom_m=float(item.get("radius_bottom_m", 0.49)),
                radius_top_m=float(item.get("radius_top_m", 0.22)),
                height_m=float(item.get("height_m", 0.47)),
                n_azimuth=int(item.get("n_azimuth", 24)),
                reflection=refl, max_sagitta_m=sag,
            )
        elif kind == "ship_hull":
            mesh = TriangleMesh.ship_hull(
                length_m=float(item.get("length_m", item.get("length", 18.0))),
                beam_m=float(item.get("beam_m", item.get("beam", 4.5))),
                depth_m=float(item.get("depth_m", item.get("depth", 3.0))),
                deckhouse=bool(item.get("deckhouse", True)),
                cargo_hold=bool(item.get("cargo_hold", True)),
                mast=bool(item.get("mast", True)),
                n_stations=int(item.get("n_stations", 20)),
                n_waterlines=int(item.get("n_waterlines", 8)),
                reference=str(item.get("reference", "keel")),
                reflection=refl, max_sagitta_m=sag,
                deckhouse_position=str(item.get("deckhouse_position", "aft")),
            )
        elif kind in ("small_craft_hull", "displacement_hull"):
            small = kind == "small_craft_hull"
            kw = dict(length_m=float(item.get("length_m", item.get("length", 12.0 if small else 18.0))),
                      beam_m=float(item.get("beam_m", item.get("beam", 3.6 if small else 4.5))),
                      form=str(item.get("form", "small_craft" if small else "displacement")),
                      form_overrides=item.get("hull_form"),
                      keel=bool(item.get("keel", False)), rudder=bool(item.get("rudder", False)),
                      shaft=bool(item.get("shaft", False)), propeller=item.get("propeller", False) or False,
                      waterline_cut=bool(item.get("waterline_cut", small)),
                      reference=str(item.get("reference", "waterline" if small else "keel")),
                      n_stations=int(item.get("n_stations", 24)), n_girth=int(item.get("n_girth", 12)),
                      reflection=refl, max_sagitta_m=sag)
            draft = item.get("draft_m", item.get("draft"))
            depth = item.get("depth_m", item.get("depth"))
            if small:
                mesh = TriangleMesh.small_craft_hull(draft_m=float(draft if draft is not None else 0.8),
                                                     depth_m=None if depth is None else float(depth),
                                                     cabin=bool(item.get("cabin", False)), **kw)
            else:
                mesh = TriangleMesh.displacement_hull(depth_m=float(depth if depth is not None else 3.0),
                                                      draft_m=None if draft is None else float(draft),
                                                      deckhouse=bool(item.get("deckhouse", True)),
                                                      cargo_hold=bool(item.get("cargo_hold", True)),
                                                      mast=bool(item.get("mast", True)),
                                                      deckhouse_position=str(item.get("deckhouse_position", "aft")),
                                                      **kw)
        elif kind == "broken_wreck_hull":
            draft = item.get("draft_m", item.get("draft"))
            depth = item.get("depth_m", item.get("depth"))
            burial = item.get("burial_depth_m")
            deb_cnt = item.get("debris_count")
            mesh = TriangleMesh.broken_wreck_hull(
                length_m=float(item.get("length_m", item.get("length", 22.0))),
                beam_m=float(item.get("beam_m", item.get("beam", 5.6))),
                depth_m=float(depth if depth is not None else 3.2),
                draft_m=None if draft is None else float(draft),
                burial_depth_m=None if burial is None else float(burial),
                debris_count=None if deb_cnt is None else int(deb_cnt),
                seed=int(item.get("seed", 1)),
                form=str(item.get("form", "broken_wreck")),
                form_overrides=item.get("hull_form"),
                reference=str(item.get("reference", "keel")),
                n_stations=int(item.get("n_stations", 24)),
                n_girth=int(item.get("n_girth", 12)),
                reflection=refl,
                max_sagitta_m=sag,
            )
        else:
            raise ValueError(f"mesh_from_config: unknown or missing mesh specification in {sorted(item)}")

    if item.get("max_edge_m") is not None:
        mesh = mesh.subdivide(float(item["max_edge_m"]))
    return mesh
