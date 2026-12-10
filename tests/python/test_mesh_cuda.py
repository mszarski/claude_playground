"""The mesh physical-optics and SBR kernels on CUDA (sonar-7n1z) against the host kernels they mirror.

libs/sim/src/mesh_cuda.cu repeats MeshBvh::po_evaluate / sbr_evaluate (mesh_targets.cpp) for the device, one thread a
facet or a ray tube, in double precision. It is not the host to the bit: the device contracts multiply-adds and has its
own sin/cos, so a few last bits differ, and a ray that grazes a triangle edge to within those bits can be judged
blocked on one and clear on the other. Stated tolerance (ours): the scattering points to 1e-9 m; every facet's or
tube's amplitude within 1e-9 of the largest, except at most 0.1 % of them (edge-grazing occlusion decisions); the
coherent sum of all amplitudes within 1e-6 relative. The device tests skip without a CUDA device (they run in the GPU
job); the selection tests run everywhere.
"""

import copy

import numpy as np
import pytest

import gpusonar as gs
from gpusonar.sim import mesh_targets as mt

core = gs.core
cuda = pytest.mark.skipif(not core.cuda_available(), reason="no CUDA device")
K = 2.0 * np.pi * 120e3 / 1500.0

CASES = [
    ("box_po", lambda: mt.MeshShape(mt.TriangleMesh.box(2.0, 1.0, 0.6), sbr_bounces=1),
     np.array([-6.0, 3.0, -2.0]), np.array([-5.8, 3.1, -2.0])),
    # The geometry of test_mesh_targets.py's dihedral case (opening towards +x; a first version put the sonar behind
    # it, at x = -8.7, where nothing is lit on the host or the device).
    ("dihedral_2bounce", lambda: mt.MeshShape(mt.TriangleMesh.dihedral(0.45, 0.35), sbr_bounces=2, sbr_max_edge_m=0.03),
     np.array([18.0, 3.2, -1.5]), np.array([18.0, 3.2, -1.5])),
    ("trihedral_3bounce_bistatic", lambda: mt.MeshShape(mt.TriangleMesh.trihedral(0.40), sbr_bounces=3, sbr_subdivisions=3),
     np.array([22.0, 2.5, -3.0]), np.array([22.0, 2.1, -2.8])),
    ("ship_hull_3bounce", lambda: mt.MeshShape(mt.TriangleMesh.ship_hull().subdivide(0.55), sbr_bounces=3),
     np.array([-4.5, -45.0, -14.0]), np.array([-3.8, -44.6, -13.9])),
]


def _close(host, dev, label):
    (p_h, a_h), (p_d, a_d) = host, dev
    assert p_h.shape == p_d.shape and a_h.shape == a_d.shape, label
    peak = float(np.max(np.abs(a_h)))
    if peak == 0.0:                    # nothing lit on the host (e.g. a dihedral seen only through its SBR bounce)
        assert np.all(a_d == 0.0), label
        assert np.max(np.abs(p_d - p_h)) <= 1e-9, label
        return 0.0
    bad = np.abs(a_d - a_h) > 1e-9 * peak
    assert bad.mean() <= 1e-3, f"{label}: {int(bad.sum())} of {len(bad)} amplitudes differ"
    good = ~bad
    assert np.max(np.abs(p_d[good] - p_h[good])) <= 1e-9, label
    assert abs(a_d.sum() - a_h.sum()) <= 1e-6 * np.abs(a_h).sum(), label
    return peak


@cuda
@pytest.mark.parametrize("label,shape_fn,tx,rx", CASES, ids=[c[0] for c in CASES])
def test_po_and_sbr_on_cuda_match_the_host(label, shape_fn, tx, rx):
    shape = shape_fn()
    m = shape.mesh
    bvh = m.bvh._get_cpp_bvh()
    t3, r3 = tuple(map(float, tx)), tuple(map(float, rx))
    host = core.sim_mesh_po_evaluate(bvh, t3, r3, K, True)
    dev = core.sim_mesh_po_evaluate(bvh, t3, r3, K, True, backend=core.Backend.Cuda)
    lit = _close(tuple(map(np.asarray, host)), tuple(map(np.asarray, dev)), label + " PO")
    sbr_lit = 0.0
    if shape.sbr_bounces >= 2:
        sm = shape.sbr_mesh
        args = (bvh, sm.v0, sm.v1, sm.v2, sm.normals, sm.centroids, sm.reflection, bool(sm.two_sided), t3, r3, K,
                int(shape.sbr_bounces), True)
        host = core.sim_mesh_sbr_evaluate(*args)
        dev = core.sim_mesh_sbr_evaluate(*args, backend=core.Backend.Cuda)
        sbr_lit = _close(tuple(map(np.asarray, host)), tuple(map(np.asarray, dev)), label + " SBR")
        assert sbr_lit > 0.0, f"{label}: the multi-bounce return is zero on the host: the case does not exercise SBR"
        lit += sbr_lit
    assert lit > 0.0, f"{label}: nothing lit on the host, PO or SBR: the case tests nothing"


@cuda
@pytest.mark.parametrize("label,shape_fn,tx,rx", [c for c in CASES if c[0] != "box_po"],
                         ids=[c[0] for c in CASES if c[0] != "box_po"])
def test_sbr_per_bounce_roughness_on_cuda_matches_the_host(label, shape_fn, tx, rx):
    """Opt-in `roughness_bounces: all` (sonar-h5es): the device kernel takes the same per-bounce factor as the host."""
    shape = shape_fn()
    bvh = shape.mesh.bvh._get_cpp_bvh()
    t3, r3 = tuple(map(float, tx)), tuple(map(float, rx))
    sm = shape.sbr_mesh
    args = (bvh, sm.v0, sm.v1, sm.v2, sm.normals, sm.centroids, sm.reflection, bool(sm.two_sided), t3, r3, K,
            int(shape.sbr_bounces), True)
    host = core.sim_mesh_sbr_evaluate(*args, roughness_rms_m=0.2e-3)
    dev = core.sim_mesh_sbr_evaluate(*args, backend=core.Backend.Cuda, roughness_rms_m=0.2e-3)
    assert _close(tuple(map(np.asarray, host)), tuple(map(np.asarray, dev)), label + " SBR rough") > 0.0
    smooth = np.asarray(core.sim_mesh_sbr_evaluate(*args)[1])
    assert not np.allclose(np.asarray(host[1]), smooth), f"{label}: the roughness did not reach the tubes"


def test_mesh_backend_choice_is_resolved_and_checked():
    assert mt.resolve_mesh_backend(None, core.Backend.Cuda) is None              # default: the host kernels
    assert mt.resolve_mesh_backend("host", core.Backend.Cuda) is None
    assert mt.resolve_mesh_backend("auto", core.Backend.Host) is None
    assert mt.resolve_mesh_backend("auto", core.Backend.Cuda) == core.Backend.Cuda
    assert mt.resolve_mesh_backend("cuda", core.Backend.Host) == core.Backend.Cuda
    with pytest.raises(ValueError, match="mesh_backend"):
        mt.resolve_mesh_backend("gpu", core.Backend.Host)


@pytest.mark.skipif(core.cuda_available(), reason="checks the refusal on a build or machine without CUDA")
def test_cuda_mesh_kernels_are_refused_without_cuda_not_run_on_the_host():
    shape = mt.MeshShape(mt.TriangleMesh.box(2.0, 1.0, 0.6), sbr_bounces=1)
    with pytest.raises(RuntimeError):
        core.sim_mesh_po_evaluate(shape.mesh.bvh._get_cpp_bvh(), (-6.0, 3.0, -2.0), (-5.8, 3.1, -2.0), K, True,
                                  backend=core.Backend.Cuda)
    with pytest.raises(RuntimeError, match="without the Metal backend"):   # sonar-jc0k: a Metal version exists now
        core.sim_mesh_po_evaluate(shape.mesh.bvh._get_cpp_bvh(), (-6.0, 3.0, -2.0), (-5.8, 3.1, -2.0), K, True,
                                  backend=core.Backend.Metal)
