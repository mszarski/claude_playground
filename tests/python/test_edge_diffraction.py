"""First-order edge diffraction by secondary edge sources (Svensson, Fred and Vanderkooy 1999, J. Acoust. Soc. Am.
106 (5), 2331-2344; `python/gpusonar/sim/edge_diffraction.py`; reading note
`docs/references/edge_diffraction_svensson_1999.md`; sonar-r6hk), and the opt-in `edge_diffraction` mode of mesh
targets (geometric acoustics plus edge diffraction in place of physical optics). The kernel is NumPy only; the mesh
mode's shadow test runs on either mesh engine."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from gpusonar.sim import edge_diffraction as ed
from gpusonar.sim.mesh_targets import MeshShape, TriangleMesh, have_cpp_mesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_mesh_urick_forms import disc  # noqa: E402

ENGINES = ["numpy", pytest.param("cpp", marks=pytest.mark.skipif(not have_cpp_mesh(), reason="no C++ mesh kernels"))]


def _transfer(pts, amp, tx, rx, k):
    m = np.linalg.norm(pts - tx, axis=1)
    l = np.linalg.norm(pts - rx, axis=1)
    return complex(np.sum(amp * np.exp(-1j * k * (m + l)) / (m * l)))


def _straight_edge(theta_w, half_length=5.0):
    return ed.MeshEdges(p0=np.array([[0.0, 0.0, -half_length]]), p1=np.array([[0.0, 0.0, half_length]]),
                        axis=np.array([[0.0, 0.0, 1.0]]), u1=np.array([[1.0, 0.0, 0.0]]),
                        n1=np.array([[0.0, 1.0, 0.0]]), theta_w=np.array([float(theta_w)]),
                        reflection=np.array([1.0 + 0.0j]))


def _cyl_point(r, th_deg, z=0.0):
    th = np.radians(th_deg)
    return np.array([r * np.cos(th), r * np.sin(th), z])


@pytest.mark.parametrize("d,tmatrix,eq47", [(1.1, -1.221, -1.238), (1.5, -1.273, -1.294), (3.0, -1.243, -1.249),
                                            (5.0, -1.163, -1.173), (10.0, -1.093, -1.094)])
def test_rigid_disc_on_axis_against_eq47_and_the_t_matrix(d, tmatrix, eq47):
    # [SFV99] eq. (47) and Table I (p. 2339): first-order diffraction of a rigid disc of radius 1 m, source and
    # receiver together on the axis at height d, normalized to the specular reflection 1 / (2d). Table I prints
    # "1.238" without its sign at 1.1 m (eq. (47) gives -1.2377). Our edges: the 720-gon's open boundary (nu = 1/2).
    mesh = disc(1.0, 720)
    edges = ed.mesh_edges(mesh)
    assert edges.n_edges == 720 and np.allclose(edges.theta_w, 2.0 * np.pi)
    s = np.array([0.0, 0.0, d])
    pts, amp, _ = ed.edge_sources(edges, s, s, 0.005)
    r = np.linalg.norm(pts - s, axis=1)
    assert np.ptp(r) < 1e-4                                          # one arrival: the impulse of eq. (47)
    norm = float(np.sum(amp / (r * r)).real) * 2.0 * d
    l = np.hypot(1.0, d)
    assert norm == pytest.approx(-d * (1.0 + l) / l ** 2, rel=2e-3)   # eq. (47), the polygon against the circle
    assert norm == pytest.approx(eq47, abs=1.5e-3)                     # Table I's eq. (47) column, as printed
    assert norm == pytest.approx(tmatrix, rel=0.025)                   # the paper's T-matrix reference: within 2.3 %


@pytest.mark.parametrize("theta_w_deg,th_s,th_r", [(360.0, 15.0, 300.0), (360.0, 15.0, 196.0), (270.0, 15.0, 200.0),
                                                   (270.0, 40.0, 100.0)])
def test_secondary_sources_reproduce_the_infinite_wedge(theta_w_deg, th_s, th_r):
    # [SFV99] Sec. III.A: the secondary-source sum against the Biot-Tolstoy impulse response eq. (1) of the same
    # wedge (thin plate: Fig. 5(a) geometry, rS = rR = 0.25 m, c = 344 m/s, edge +-5 m; and a 90-degree solid
    # corner). Both are cut where the edge ends; transfer functions at 0.2, 2 and 10 kHz agree within 0.02 dB and
    # 0.2 degrees (the paper: 0.001 dB with its sampling). An implementation check: eq. (35) is derived from eq. (1).
    c = 344.0
    tw = np.radians(theta_w_deg)
    edges = _straight_edge(tw)
    s, r = _cyl_point(0.25, th_s), _cyl_point(0.25, th_r)
    pts, amp, _ = ed.edge_sources(edges, s, r, 0.002, dz_min_frac=1e-4)
    tau0 = 0.5 / c
    tau_end = 2.0 * np.hypot(0.25, 5.0) / c
    u = np.linspace(0.0, np.sqrt(tau_end - tau0), 400001)[1:]       # tau = tau0 + u^2 takes out the 1/sqrt onset
    tau = tau0 + u * u
    h = ed.infinite_wedge_ir(tau, 0.25, np.radians(th_s), 0.0, 0.25, np.radians(th_r), 0.0, tw, c=c)
    for f in (200.0, 2000.0, 10000.0):
        k = 2.0 * np.pi * f / c
        exact = np.trapezoid(h * np.exp(-2j * np.pi * f * tau) * 2.0 * u, u)
        ours = _transfer(pts, amp, s, r, k)
        assert 20.0 * np.log10(abs(ours) / abs(exact)) == pytest.approx(0.0, abs=0.02), f
        assert np.degrees(np.angle(ours / exact)) == pytest.approx(0.0, abs=0.2), f


def test_reciprocity_and_equal_branches():
    box = TriangleMesh.box(0.8, 0.5, 0.3)
    edges = ed.mesh_edges(box)
    assert edges.n_edges == 12 and np.allclose(edges.theta_w, 1.5 * np.pi)     # the face diagonals are coplanar
    # each edge's second face lies at theta = theta_w in the edge's frame (theta from face 1 through the fluid)
    rng = np.random.default_rng(5)
    k = 2.0 * np.pi * 40.0e3 / 1500.0
    for _ in range(4):
        a = rng.normal(size=3) * 3.0
        b = rng.normal(size=3) * 3.0
        pa, aa, _ = ed.edge_sources(edges, a, b, 0.005)
        pb, ab, _ = ed.edge_sources(edges, b, a, 0.005)
        assert _transfer(pa, aa, a, b, k) == pytest.approx(_transfer(pb, ab, b, a, k), rel=1e-9)
    # eq. (20): on a long edge the two branches either side of the apex contribute equally
    e = _straight_edge(2.0 * np.pi)
    s, r = _cyl_point(0.3, 20.0, 0.0), _cyl_point(0.4, 250.0, 0.7)
    pts, amp, _ = ed.edge_sources(e, s, r, 0.001, dz_min_frac=1e-4)
    m = np.linalg.norm(pts - s, axis=1)
    l = np.linalg.norm(pts - r, axis=1)
    z_apex = 0.7 * 0.3 / 0.7
    t = (m + l)
    lo, hi = pts[:, 2] < z_apex, pts[:, 2] >= z_apex
    for t_max in (2.0, 4.0):                                # same total delay window on each branch
        wl, wh = lo & (t < t_max), hi & (t < t_max)
        assert np.sum((amp / (m * l))[wl]).real == pytest.approx(np.sum((amp / (m * l))[wh]).real, rel=0.02)


def test_geometric_reflection_plus_edge_is_continuous_across_the_reflection_boundary():
    # A half-plane (thin plate edge along z, face at theta = 0 towards +x) and a source at thetaS = 30 degrees: the
    # specular reflection exists for thetaR < 150 degrees and vanishes beyond. GA alone jumps by its full amplitude
    # there; with the edge term the total is continuous ([SFV99] Sec. I: the diffraction makes up the GA
    # discontinuities). 3 kHz, c = 1500 m/s, receivers 0.3 degrees either side.
    c, f = 1500.0, 3000.0
    k = 2.0 * np.pi * f / c
    e = _straight_edge(2.0 * np.pi, half_length=20.0)
    s = _cyl_point(1.0, 30.0)
    img = s * np.array([1.0, -1.0, 1.0])                         # the image across the face plane y = 0
    totals, ga_size = [], None
    for th_r, lit in ((149.7, True), (150.3, False)):
        r = _cyl_point(1.0, th_r)
        pts, amp, _ = ed.edge_sources(e, s, r, 0.002, dz_min_frac=1e-5)
        h = _transfer(pts, amp, s, r, k)
        L = np.linalg.norm(r - img)
        ga = np.exp(-1j * k * L) / L
        ga_size = abs(ga)
        totals.append(h + (ga if lit else 0.0))
    assert abs(totals[0] - totals[1]) < 0.05 * ga_size


@pytest.mark.parametrize("engine", ENGINES)
def test_mesh_mode_plate_far_field_near_the_main_lobe(engine):
    # A 0.5 m x 0.3 m thin plate at 100 kHz, monostatic far field, a little off normal: no specular image (its point
    # lies off the plate), so the echo is the edges' alone. Near the main lobe it equals the physical-optics form of
    # Urick Table 9.1 (rectangular plate, (ab/lambda)^2 (sin beta / beta)^2 cos^2 theta) within 0.3 dB; further
    # out the two differ (physical optics is not exact there, [SFV99] p. 2331), printed, not asserted.
    lam = 1500.0 / 100.0e3
    k = 2.0 * np.pi / lam
    sa, sb = 0.5, 0.3
    plate = TriangleMesh.plate(sa, sb, normal=(0.0, 0.0, -1.0)).subdivide(0.1)
    shape = MeshShape(plate, self_shadow=True, edge_diffraction=True, edge_element_m=lam / 4.0)
    assert shape.n == plate.n_faces + int(ed.edge_element_counts(shape.edges, lam / 4.0).sum())
    po = MeshShape(plate, self_shadow=False)
    R = 1.0e4
    for th_deg, assert_it in ((0.5, True), (1.2, True), (3.9, False), (9.8, False)):
        th = np.radians(th_deg)
        tx = R * np.array([np.sin(th), 0.0, -np.cos(th)])
        p, a = shape.evaluate(tx, tx, k, engine=engine)
        assert len(a) == shape.n
        ts = 20.0 * np.log10(abs(_transfer(p, a, tx, tx, k)) * R * R)
        beta = k * sa * np.sin(th)
        urick = 10.0 * np.log10((sa * sb / lam) ** 2 * (np.sin(beta) / beta) ** 2 * np.cos(th) ** 2)
        pp, pa = po.evaluate(tx, tx, k, engine=engine)
        ts_po = 20.0 * np.log10(abs(_transfer(pp, pa, tx, tx, k)) * R * R)
        print(f"theta {th_deg}: GA+edges {ts:.2f} dB, PO {ts_po:.2f} dB, Urick (PO form) {urick:.2f} dB")
        if assert_it:
            assert ts == pytest.approx(urick, abs=0.3)


def test_off_by_default_and_from_config():
    from gpusonar.sim.targets import MeshTarget
    item = {"type": "mesh", "shape": "box", "size": [1.0, 1.0, 1.0], "origin": [0.0, 0.0, 10.0]}
    plain = MeshTarget.from_config(dict(item))
    assert plain.mesh_shape.edge_diffraction is False and plain.mesh_shape.n == plain.mesh_shape.mesh.n_faces
    on = MeshTarget.from_config(dict(item, edge_diffraction=True, edge_element_m=0.01))
    assert on.mesh_shape.edges.n_edges == 12 and on.mesh_shape.n > on.mesh_shape.mesh.n_faces
    with pytest.raises(ValueError, match="edge_element_m"):
        MeshTarget.from_config(dict(item, edge_diffraction=True))


def test_box_normal_incidence_cancels_to_the_plate_value_and_counts_one_image():
    # Straight above the middle of a box's top face (on the diagonal shared by its two triangles), far field: the
    # specular image of the infinite plane (amplitude R/2) and the face's four edges cancel to the finite plate's
    # (A / lambda)^2 of Urick Table 9.1 (any-shape plate, normal incidence). The image on the shared diagonal is
    # counted once (a reflection point on a seam between coplanar facets is one image).
    lam = 0.015
    k = 2.0 * np.pi / lam
    box = TriangleMesh.box(0.6, 0.4, 0.3)
    tx = np.array([0.0, 0.0, -1.0e4])
    _, _, ii = ed.facet_images(box, tx, tx)
    assert len(ii) == 1
    shape = MeshShape(box, self_shadow=True, edge_diffraction=True, edge_element_m=lam / 4.0)
    p, a = shape.evaluate(tx, tx, k)
    ts = 20.0 * np.log10(abs(_transfer(p, a, tx, tx, k)) * 1.0e8)
    assert ts == pytest.approx(20.0 * np.log10(0.6 * 0.4 / lam), abs=0.1)
