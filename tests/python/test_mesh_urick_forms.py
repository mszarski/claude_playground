"""The mesh echo model (physical optics, `sim/mesh_targets.py`) against the closed-form target strengths of simple
forms in Urick, Principles of Underwater Sound, Table 9.1 (pp. 303-305; reading note
`docs/references/target_strength_urick.md`; sonar-r6hk). Finely tessellated meshes, diffuse layer off, far field,
monostatic, both mesh engines. Lengths in metres, so 10 log t is re 1 m (the table's t is re 1 yd when its lengths
are in yards; the chapter's conversion is -0.78 dB, p. 292, and it does not enter here).

Forms of Table 9.1 not tested here, and why: small sphere, thin cylinder, small circular plate and the small elongated
body (ka << 1, Rayleigh scattering, outside physical optics); infinitely long cylinder, infinite plate and infinite
strip (near-field or infinite forms); the aspect averages (disk, smooth convex object: an average over all directions,
which the sphere test covers through its isotropy); the conical tip (an edge/tip diffraction result, which PO does
not hold, docs/tasks/SAS_IMAGE_QUALITY.md section 7).
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import j1

from gpusonar.sim.mesh_targets import MeshShape, TriangleMesh, have_cpp_mesh

C = 1500.0
F = 100.0e3
K = 2.0 * np.pi * F / C
LAM = C / F
R_FAR = 1.0e6                        # far beyond L^2 / lambda of every form here (at most 67 m)

ENGINES = ["numpy", pytest.param("cpp", marks=pytest.mark.skipif(not have_cpp_mesh(), reason="no C++ mesh kernels"))]


def icosphere(levels: int) -> TriangleMesh:
    t = (1.0 + 5.0 ** 0.5) / 2.0
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], dtype=float)
    f = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
                  [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5],
                  [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]], dtype=np.int64)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    for _ in range(levels):
        m = TriangleMesh(v, f).subdivide_uniform(1)
        v = m.vertices / np.linalg.norm(m.vertices, axis=1, keepdims=True)
        f = m.faces
    mesh = TriangleMesh(v, f)
    assert np.all(np.einsum("fc,fc->f", mesh.centroids, mesh.normals) > 0.0)      # outward
    return mesh


def disc(radius: float, n: int = 720) -> TriangleMesh:
    phi = np.arange(n) * 2.0 * np.pi / n
    v = np.vstack([[0.0, 0.0, 0.0], np.column_stack([radius * np.cos(phi), radius * np.sin(phi), np.zeros(n)])])
    f = np.array([[0, 1 + i, 1 + (i + 1) % n] for i in range(n)], dtype=np.int64)      # normal +z
    return TriangleMesh(v, f)


def ts_db(shape: MeshShape, direction, engine: str) -> float:
    """Monostatic far-field target strength 20 log10 |f| (dB re 1 m) towards the unit `direction`."""
    d = np.asarray(direction, dtype=float)
    tx = R_FAR * d / np.linalg.norm(d)
    pts, amp = shape.evaluate(tx, tx, K, engine=engine)
    leg = np.linalg.norm(tx - pts, axis=1)
    f = np.sum(amp * (R_FAR / leg) ** 2 * np.exp(-2j * K * (leg - R_FAR)))
    return float(20.0 * np.log10(max(abs(f), 1e-300)))


@pytest.mark.parametrize("engine", ENGINES)
def test_large_sphere(engine):
    # Table 9.1 "Sphere, Large": t = a^2 / 4, any direction, ka >> 1, r > a. a = 0.5 m, ka = 209.
    a = 0.5
    sph = MeshShape(icosphere(6).transformed(scale=a), self_shadow=False)     # 81920 facets, sagitta lambda/900
    want = 10.0 * np.log10(a * a / 4.0)
    for d in ([1.0, 0.0, 0.0], [0.3, -0.5, 0.81], [0.0, 0.0, -1.0]):
        got = ts_db(sph, d, engine)
        # Measured (ours): -12.13 / -11.99 / -12.13 dB against -12.04 (within 0.1 dB); 20480 facets were 0.5 dB low
        # on axis (-12.54) and 5120 facets 0.7 dB high: the faceted sphere converges to a^2/4 as the facets shrink
        # against the specular Fresnel zone (radius about sqrt(lambda a / 4) = 4.3 cm). PO's own shadow-boundary term
        # is about 1/(2ka) = 0.2 % in amplitude. Bound 0.25 dB.
        assert got == pytest.approx(want, abs=0.25), (d, got, want)


@pytest.mark.parametrize("engine", ENGINES)
def test_ellipsoid_along_an_axis(engine):
    # Table 9.1 "Ellipsoid": t = (b c / 2a)^2, incidence parallel to axis a, ka, kb, kc >> 1.
    a, b, c = 0.6, 0.3, 0.25
    ell = MeshShape(icosphere(5).transformed(scale=(a, b, c)), self_shadow=False)
    want = 20.0 * np.log10(b * c / (2.0 * a))
    assert ts_db(ell, [1.0, 0.0, 0.0], engine) == pytest.approx(want, abs=0.3)
    # along b the same form with the axes renamed: (a c / 2 b)^2
    assert ts_db(ell, [0.0, 1.0, 0.0], engine) == pytest.approx(20.0 * np.log10(a * c / (2.0 * b)), abs=0.3)


@pytest.mark.parametrize("engine", ENGINES)
def test_finite_cylinder_broadside_and_off_broadside(engine):
    # Table 9.1 "Cylinder, Finite": t = a L^2 / 2 lambda normal to the axis, and
    # t = a L^2 / 2 lambda (sin beta / beta)^2 cos^2 theta at theta from the normal, beta = k L sin theta.
    L, a = 1.0, 0.25
    # A faceted cylinder converges slowly to the smooth one (ours, measured at broadside and two roll angles about the
    # axis): sagitta lambda/32 -0.30 to -0.53 dB, lambda/128 -0.43 to +0.19 dB, lambda/512 -0.17 to +0.15 dB.
    cyl = MeshShape(TriangleMesh.cylinder_hull(L, a, caps=True, max_sagitta_m=LAM / 512.0), self_shadow=False)
    t0 = a * L * L / (2.0 * LAM)
    for roll in (0.0, 0.37, 13.0):
        r = np.radians(roll)
        assert ts_db(cyl, [0.0, np.cos(r), np.sin(r)], engine) == pytest.approx(10.0 * np.log10(t0), abs=0.3)
    for th_deg in (0.2, 0.6, 1.0):
        th = np.radians(th_deg)
        beta = K * L * np.sin(th)
        want = 10.0 * np.log10(t0 * (np.sin(beta) / beta) ** 2 * np.cos(th) ** 2)
        got = ts_db(cyl, [np.sin(th), np.cos(th), 0.0], engine)
        # away from the sinc's nulls; the end caps and the cylinder's ends add PO edge terms the formula lacks
        assert got == pytest.approx(want, abs=0.5), (th_deg, got, want)


@pytest.mark.parametrize("engine", ENGINES)
def test_rectangular_plate(engine):
    # Table 9.1 "Plate, Finite, Any shape": t = (A / lambda)^2 normal to the plate; "Rectangular":
    # t = (a b / lambda)^2 (sin beta / beta)^2 cos^2 theta at theta in the plane containing side a, beta = k a sin theta.
    sa, sb = 0.5, 0.3
    plate = MeshShape(TriangleMesh.plate(sa, sb, normal=(0.0, 0.0, -1.0)).subdivide(0.02), self_shadow=False)
    assert ts_db(plate, [0.0, 0.0, -1.0], engine) == pytest.approx(20.0 * np.log10(sa * sb / LAM), abs=0.05)
    for th_deg in (0.5, 1.2, 3.9, 9.8):
        th = np.radians(th_deg)
        beta = K * sa * np.sin(th)
        want = 10.0 * np.log10((sa * sb / LAM) ** 2 * (np.sin(beta) / beta) ** 2 * np.cos(th) ** 2)
        got = ts_db(plate, [np.sin(th), 0.0, -np.cos(th)], engine)
        assert got == pytest.approx(want, abs=0.05), (th_deg, got, want)


@pytest.mark.parametrize("engine", ENGINES)
def test_circular_plate(engine):
    # Table 9.1 "Circular": t = (pi a^2 / lambda)^2 (2 J1(beta) / beta)^2 cos^2 theta, beta = 2 k a sin theta.
    a = 0.2
    d = MeshShape(disc(a), self_shadow=False)
    area = d.mesh.total_area                         # the 720-gon: 0.001 % below pi a^2
    assert area == pytest.approx(np.pi * a * a, rel=2e-5)
    assert ts_db(d, [0.0, 0.0, 1.0], engine) == pytest.approx(20.0 * np.log10(np.pi * a * a / LAM), abs=0.05)
    for th_deg in (0.5, 1.0, 4.0):
        th = np.radians(th_deg)
        beta = 2.0 * K * a * np.sin(th)
        want = 10.0 * np.log10((np.pi * a * a / LAM) ** 2 * (2.0 * j1(beta) / beta) ** 2 * np.cos(th) ** 2)
        got = ts_db(d, [np.sin(th), 0.0, np.cos(th)], engine)
        assert got == pytest.approx(want, abs=0.05), (th_deg, got, want)


@pytest.mark.parametrize("engine", ENGINES)
def test_triangular_corner_reflector_on_axis(engine):
    # Table 9.1 "Triangular corner reflector": t = L^4 / (3 lambda^2) (1 - 0.00076 theta^2)^2 at theta from the
    # axis of symmetry (theta = 0 here), L = edge length; dimensions large against lambda. Three-bounce SBR.
    L = 0.36
    tri = MeshShape(TriangleMesh.trihedral(L), sbr_bounces=3, sbr_subdivisions=4, self_shadow=True)
    want = 10.0 * np.log10(L ** 4 / (3.0 * LAM * LAM))
    assert ts_db(tri, [1.0, 0.0, 0.0], engine) == pytest.approx(want, abs=0.3)
