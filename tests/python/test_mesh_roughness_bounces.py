"""Opt-in per-bounce facet roughness on the SBR ray tubes (`roughness_bounces: all`, sonar-h5es).

The single-bounce facet factor is chi = exp(-(k sigma n.(s + r))^2 / 2) (Jafari et al. 2005, arXiv:physics/0504149,
eq. 2, `confirmed`; `MeshShape._roughness_factor`). With `roughness_bounces: all` every bounce b of a ray tube takes
that factor at its own geometry, k n_b.(k_out,b - k_in,b) with the last bounce's out direction the receiver's, and a
tube's amplitude takes the product (`ours`: the product over bounces is our step; the per-bounce form is the confirmed
single-bounce one). At a specular bounce n.(k_out - k_in) = 2 cos theta_b, so each bounce gives
exp(-2 (k sigma cos theta_b)^2).

Check used here (ours): a corner reflector whose faces are mutually orthogonal only flips the sign of one component
of the ray direction at each bounce, so on face i the local cosine is |d_i| of the incident direction d, and a tube
that visits the faces S loses exp(-2 (k sigma)^2 sum_{i in S} d_i^2): exp(-2 (k sigma)^2) for a trihedral's
three-bounce tubes (the d_i^2 sum to 1), exp(-2 (k sigma)^2 (d_a^2 + d_b^2)) for a dihedral's (cos^2 of the
elevation out of the plane normal to its hinge).
"""

import numpy as np
import pytest

from gpusonar.sim import mesh_targets as mt

K = 2.0 * np.pi * 330.0e3 / 1500.0
SIGMA = 0.2e-3
R_FAR = 1.0e6
ENGINES = ["numpy", pytest.param("cpp", marks=pytest.mark.skipif(not mt.have_cpp_mesh(),
                                                                 reason="the C++ mesh kernels are not in the module"))]


def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def _dihedral():
    # opening towards +x, hinge along z; face normals (sin 45, +-cos 45, 0)
    return mt.TriangleMesh.dihedral(0.45, 0.35)


def _trihedral():
    # faces with normals +x, +y, +z (boresight (1, 1, 1): the identity rotation)
    return mt.TriangleMesh.trihedral(0.40, boresight=(1.0, 1.0, 1.0))


def _split(shape, tx, engine, **kw):
    s = mt.MeshShape(shape, **kw)
    pts, amp = s.evaluate(tx, tx, K, engine=engine)
    return pts, amp, s.n_po


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("mesh_fn,bounces,d", [(_dihedral, 2, (1.0, 0.3, 0.2)), (_trihedral, 3, (1.0, 0.8, 0.6))])
def test_default_and_first_are_todays_result_bit_for_bit(engine, mesh_fn, bounces, d):
    mesh = mesh_fn()
    tx = R_FAR * _unit(d)
    kw = dict(self_shadow=True, sbr_bounces=bounces, sbr_subdivisions=3)
    p0, a0, n_po = _split(mesh, tx, engine, **kw)
    assert np.any(a0[n_po:] != 0.0), "the case must exercise SBR"
    # all bounces but no roughness: the same as today, to the bit
    p1, a1, _ = _split(mesh, tx, engine, roughness_bounces="all", **kw)
    assert np.array_equal(p0, p1) and np.array_equal(a0, a1)
    # roughness with the switch at its default (`first`): SBR untouched to the bit, PO takes the single-bounce factor
    p2, a2, _ = _split(mesh, tx, engine, roughness_rms_m=SIGMA, **kw)
    assert np.array_equal(p0, p2) and np.array_equal(a0[n_po:], a2[n_po:])
    p3, a3, _ = _split(mesh, tx, engine, roughness_rms_m=SIGMA, roughness_bounces="first", **kw)
    assert np.array_equal(a2, a3)


def _subset_sums(d, faces, min_size):
    from itertools import combinations
    out = set()
    for n in range(min_size, len(faces) + 1):
        for c in combinations(faces, n):
            out.add(round(sum(d[i] for i in c), 12))
    return np.array(sorted(out))


@pytest.mark.parametrize("engine", ENGINES)
def test_trihedral_tubes_lose_the_factor_at_each_bounce(engine):
    mesh = _trihedral()
    for d in ((1.0, 0.8, 0.6), (1.0, 1.0, 1.0), (0.7, 1.0, 0.5)):
        u = _unit(d)
        tx = R_FAR * u
        kw = dict(self_shadow=True, sbr_bounces=3, sbr_subdivisions=4)
        _, a0, n_po = _split(mesh, tx, engine, **kw)
        _, a1, _ = _split(mesh, tx, engine, roughness_rms_m=SIGMA, roughness_bounces="all", **kw)
        s0, s1 = a0[n_po:], a1[n_po:]
        lit = np.abs(s0) > 1e-12 * np.abs(s0).max()
        assert lit.sum() > 10
        expo = -np.log(np.abs(s1[lit]) / np.abs(s0[lit])) / (2.0 * (K * SIGMA) ** 2)   # sum of cos^2 over bounces
        allowed = _subset_sums(u ** 2, [0, 1, 2], 2)
        nearest = allowed[np.argmin(np.abs(expo[:, None] - allowed[None, :]), axis=1)]
        assert np.max(np.abs(expo - nearest)) < 1e-6, (d, np.unique(np.round(expo, 6)))
        assert np.any(np.abs(expo - 1.0) < 1e-6), "three-bounce tubes: the cosines' squares sum to 1"
        # the phases are untouched: only the magnitude moves
        assert np.allclose(np.angle(s1[lit]), np.angle(s0[lit]), atol=1e-9)


@pytest.mark.parametrize("engine", ENGINES)
def test_dihedral_tubes_lose_cos2_of_the_elevation(engine):
    mesh = _dihedral()
    na = np.array([np.sin(np.pi / 4), np.cos(np.pi / 4), 0.0])
    nb = np.array([np.sin(np.pi / 4), -np.cos(np.pi / 4), 0.0])
    for d in ((1.0, 0.3, 0.0), (1.0, -0.2, 0.25), (1.0, 0.1, -0.4)):
        u = _unit(d)
        tx = R_FAR * u
        kw = dict(self_shadow=True, sbr_bounces=2, sbr_max_edge_m=0.03)
        _, a0, n_po = _split(mesh, tx, engine, **kw)
        _, a1, _ = _split(mesh, tx, engine, roughness_rms_m=SIGMA, roughness_bounces="all", **kw)
        s0, s1 = a0[n_po:], a1[n_po:]
        lit = np.abs(s0) > 1e-12 * np.abs(s0).max()
        assert lit.sum() > 10
        want = (u @ na) ** 2 + (u @ nb) ** 2                  # = 1 - u_z^2: cos^2 of the elevation
        ratio = np.abs(s1[lit]) / np.abs(s0[lit])
        assert np.allclose(ratio, np.exp(-2.0 * (K * SIGMA) ** 2 * want), rtol=1e-6), d
        # and it is the product of the two bounces' own factors, each exp(-2 (k sigma cos theta_b)^2)
        fa, fb = np.exp(-2.0 * (K * SIGMA * (u @ na)) ** 2), np.exp(-2.0 * (K * SIGMA * (u @ nb)) ** 2)
        assert np.allclose(ratio, fa * fb, rtol=1e-6)


@pytest.mark.parametrize("label,mesh_fn,kw,tx,rx", [
    ("dihedral", _dihedral, dict(sbr_bounces=2, sbr_max_edge_m=0.03), (18.0, 3.2, -1.5), (18.0, 3.2, -1.5)),
    ("trihedral_bistatic", lambda: mt.TriangleMesh.trihedral(0.40), dict(sbr_bounces=3, sbr_subdivisions=3),
     (22.0, 2.5, -3.0), (22.0, 2.1, -2.8)),
    ("ship_hull_3bounce", lambda: mt.TriangleMesh.ship_hull(), dict(sbr_bounces=3),
     (-4.5, -45.0, -14.0), (-3.8, -44.6, -13.9)),
])
def test_engines_equal_with_per_bounce_roughness(label, mesh_fn, kw, tx, rx):
    if not mt.have_cpp_mesh():
        pytest.skip("the C++ mesh kernels are not in the module")
    s = mt.MeshShape(mesh_fn(), roughness_rms_m=SIGMA, roughness_bounces="all", **kw)
    tx, rx = np.asarray(tx, float), np.asarray(rx, float)
    p_c, a_c = s.evaluate(tx, rx, K, engine="cpp")
    p_n, a_n = s.evaluate(tx, rx, K, engine="numpy")
    smooth = mt.MeshShape(mesh_fn(), **kw).evaluate(tx, rx, K, engine="numpy")[1]
    assert np.abs(a_n[s.n_po:]).max() > 0.0 and not np.allclose(a_n[s.n_po:], smooth[s.n_po:]), label
    rel = lambda a, b: float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))
    assert rel(p_c, p_n) < 1e-12 and rel(a_c, a_n) < 1e-12, label      # the existing mesh parity bound


def test_the_switch_is_validated_and_reaches_the_shape():
    from gpusonar.sim.targets import shapes_from_config
    base = {"shape": "mesh", "primitive": "dihedral", "leg_m": 0.45, "height_m": 0.35, "sbr_bounces": 2}
    assert shapes_from_config(dict(base))[0].roughness_bounces == "first"
    s = shapes_from_config(dict(base, roughness="heavy_slime", roughness_bounces="all"))[0]
    assert s.roughness_bounces == "all" and s.roughness_rms_m > 0.0
    s = shapes_from_config(dict(base, material={"roughness": "heavy_slime", "roughness_bounces": "all"}))[0]
    assert s.roughness_bounces == "all"
    assert mt.mesh_roughness_bounces(dict(base, roughness_bounces="first",
                                          material={"roughness_bounces": "all"})) == "first"
    with pytest.raises(ValueError, match="first"):
        mt.mesh_roughness_bounces(dict(base, roughness_bounces="some"))
    with pytest.raises(ValueError, match="first"):
        mt.MeshShape(_dihedral(), roughness_bounces="every")
