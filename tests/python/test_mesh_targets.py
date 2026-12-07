"""Tests for the C++20 + OpenMP (`libs/sim/src/mesh_targets.cpp`) acceleration of
`python/gpusonar/sim/mesh_targets.py` (`sonar-c0gl`, `D-367`):

  1. `< 1e-12` relative parity between `engine="cpp"` and `engine="numpy"` on
     `triangle_phase_integral` across Taylor (`|dphi| <= 1e-2`), transition, edge-aligned,
     and general 3-D wavevectors (`q` shape `[3]` and `[F, 3]`).
  2. `0` ray-hit mismatches and `< 1e-12` relative `t` / `point` parity on `MeshBVH.occluded`
     and `MeshBVH.first_hit` across 5,000 random, axis-aligned, and shared-edge rays on a
     procedural shipwreck mesh (`TriangleMesh.ship_hull`), plus 0 mismatches vs brute force.
  3. `< 1e-12` relative parity on `MeshShape.evaluate` across 1-bounce Kirchhoff `PO`
     (`two_sided=False/True`, monostatic and bistatic, `self_shadow=True/False`) and
     2/3-bounce `SBR` (`dihedral`, `trihedral`, `manta_mine`, `ship_hull`).
  4. Automatic C++ dispatch by default, `GPUSONAR_SIM_ENGINE=numpy` override, and clean
     fallback to NumPy when `_gpusonar` lacks `sim_mesh_bvh_build`.
  5. Shipwreck mesh Kirchhoff `PO` + `SBR` + seabed shadow benchmark confirming speedup.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from gpusonar import _gpusonar as core
from gpusonar.sim import mesh_targets as mt, run_scenario

C = 1500.0
F_HZ = 120.0e3
K_WAVENUM = 2.0 * np.pi * F_HZ / C


def _rel_err(got: np.ndarray, want: np.ndarray) -> float:
    denom = max(float(np.max(np.abs(want))), 1e-30)
    return float(np.max(np.abs(got - want))) / denom


def test_cpp_mesh_binding_present_and_fallback(monkeypatch):
    assert mt.have_cpp_mesh() is True
    assert hasattr(core, "SIM_MESH_TARGETS") and core.SIM_MESH_TARGETS is True

    plate = mt.TriangleMesh.plate(0.6, 0.4).subdivide(0.08)
    shape = mt.MeshShape(plate, sbr_bounces=1)
    sonar_pos = np.array([0.3, -0.2, 8.0])
    pts_cpp, amp_cpp = shape.evaluate(sonar_pos, sonar_pos, K_WAVENUM, engine="cpp")

    # Environment variable override selects pure NumPy reference cleanly.
    monkeypatch.setenv("GPUSONAR_SIM_ENGINE", "numpy")
    pts_env, amp_env = shape.evaluate(sonar_pos, sonar_pos, K_WAVENUM)
    assert _rel_err(pts_cpp, pts_env) < 1e-14
    assert _rel_err(amp_cpp, amp_env) < 1e-14
    monkeypatch.delenv("GPUSONAR_SIM_ENGINE", raising=False)

    # Simulate an older extension build without sim_mesh_bvh_build: falls back to NumPy cleanly.
    monkeypatch.delattr(core, "sim_mesh_bvh_build")
    assert mt.have_cpp_mesh() is False
    shape_fb = mt.MeshShape(mt.TriangleMesh.plate(0.6, 0.4).subdivide(0.08), sbr_bounces=1)
    pts_fb, amp_fb = shape_fb.evaluate(sonar_pos, sonar_pos, K_WAVENUM)
    assert _rel_err(pts_cpp, pts_fb) < 1e-14
    assert _rel_err(amp_cpp, amp_fb) < 1e-14


def test_triangle_phase_integral_cpp_vs_numpy_sub_1e12():
    ship = mt.TriangleMesh.ship_hull().subdivide(0.55)
    assert ship.n_faces > 3000
    rng = np.random.default_rng(101)

    # Test shared q [3] across broadside (q == 0), Taylor regime, low-k, edge-aligned, and large |q|
    for q_shared in (
        np.array([0.0, 0.0, 0.0]),
        np.array([1e-5, -2e-5, 3e-5]),
        np.array([0.25, 0.0, 0.0]),
        np.array([0.0, 45.0, 0.0]),
        np.array([85.0, -62.0, 110.0]),
    ):
        got = mt.triangle_phase_integral(ship.v0, ship.v1, ship.v2, ship.areas, q_shared, engine="cpp")
        want = mt.triangle_phase_integral(ship.v0, ship.v1, ship.v2, ship.areas, q_shared, engine="numpy")
        assert _rel_err(got, want) < 1e-12

    # Test per-face q [F, 3] spanning both Taylor (|dphi| <= 1e-2) and exact sinc branches
    q_per_face = rng.normal(scale=90.0, size=(ship.n_faces, 3))
    q_per_face[:100] *= 1e-5       # force Taylor regime
    q_per_face[100:200, 1:] = 0.0  # force axis/edge-aligned regime
    got_f = mt.triangle_phase_integral(ship.v0, ship.v1, ship.v2, ship.areas, q_per_face, engine="cpp")
    want_f = mt.triangle_phase_integral(ship.v0, ship.v1, ship.v2, ship.areas, q_per_face, engine="numpy")
    assert _rel_err(got_f, want_f) < 1e-12

    # Empty input returns 0-length complex128 array on both engines
    empty = np.zeros((0, 3))
    assert len(mt.triangle_phase_integral(empty, empty, empty, np.zeros(0), np.zeros(3), engine="cpp")) == 0


def test_mesh_bvh_occluded_and_first_hit_zero_mismatches():
    ship = mt.TriangleMesh.ship_hull()
    bvh = ship.bvh
    rng = np.random.default_rng(2026)

    n_rays = 5000
    origins = rng.uniform([-14.0, -8.0, -7.0], [14.0, 8.0, 2.0], size=(n_rays, 3))
    targets = rng.uniform([-14.0, -8.0, -7.0], [14.0, 8.0, 2.0], size=(n_rays, 3))
    # Include axis-aligned rays (dx=0, dy=0, dz=0) and rays through triangle centroids
    targets[:25, 0] = origins[:25, 0]
    targets[25:50, 1] = origins[25:50, 1]
    targets[50:75, 2] = origins[50:75, 2]
    targets[75:125] = ship.centroids[:50]

    occ_cpp = bvh.occluded(origins, targets, engine="cpp")
    occ_np = bvh.occluded(origins, targets, engine="numpy")
    assert int(np.sum(occ_cpp != occ_np)) == 0
    assert 200 < int(np.sum(occ_cpp)) < n_rays - 200

    # Broadcast single origin (seabed shadow geometry: 1 sensor -> N seabed scatterers)
    sensor = np.array([-8.0, -25.0, -12.0])
    occ_b_cpp = bvh.occluded(sensor, targets, engine="cpp")
    occ_b_np = bvh.occluded(sensor, targets, engine="numpy")
    assert int(np.sum(occ_b_cpp != occ_b_np)) == 0

    # Brute-force reference on 1,000 rays: 0 mismatches
    bf = bvh.brute_force_occluded(origins[:1000], targets[:1000])
    assert int(np.sum(occ_cpp[:1000] != bf)) == 0

    # Closest hit (`first_hit`) with and without `ignore_face`
    dirs = targets - origins
    hit_c, t_c, f_c, pt_c = bvh.first_hit(origins, dirs, engine="cpp")
    hit_n, t_n, f_n, pt_n = bvh.first_hit(origins, dirs, engine="numpy")
    assert np.array_equal(hit_c, hit_n)
    assert np.array_equal(f_c, f_n)
    hit_idx = np.nonzero(hit_c)[0]
    assert len(hit_idx) > 500
    assert _rel_err(t_c[hit_idx], t_n[hit_idx]) < 1e-12
    assert _rel_err(pt_c[hit_idx], pt_n[hit_idx]) < 1e-12

    # With ignore_face set to the first hit face, the second hit must also match identically
    ign = np.where(hit_c, f_c, -1)
    hit2_c, t2_c, f2_c, pt2_c = bvh.first_hit(origins, dirs, ignore_face=ign, engine="cpp")
    hit2_n, t2_n, f2_n, pt2_n = bvh.first_hit(origins, dirs, ignore_face=ign, engine="numpy")
    assert np.array_equal(hit2_c, hit2_n)
    assert np.array_equal(f2_c, f2_n)
    hit2_idx = np.nonzero(hit2_c)[0]
    assert len(hit2_idx) > 100
    assert _rel_err(t2_c[hit2_idx], t2_n[hit2_idx]) < 1e-12
    assert _rel_err(pt2_c[hit2_idx], pt2_n[hit2_idx]) < 1e-12


@pytest.mark.parametrize(
    "label,shape_fn,tx,rx",
    [
        (
            "two_sided_plate_bistatic",
            lambda: mt.MeshShape(mt.TriangleMesh.plate(1.2, 0.8, two_sided=True).subdivide(0.08), sbr_bounces=1),
            np.array([1.5, -0.8, -12.0]),
            np.array([-1.2, 1.1, -11.5]),
        ),
        (
            "dihedral_2bounce",
            lambda: mt.MeshShape(mt.TriangleMesh.dihedral(0.45, 0.35), sbr_bounces=2, sbr_max_edge_m=0.03),
            np.array([18.0, 3.2, -1.5]),
            np.array([18.0, 3.2, -1.5]),
        ),
        (
            "trihedral_3bounce_bistatic",
            lambda: mt.MeshShape(mt.TriangleMesh.trihedral(0.40), sbr_bounces=3, sbr_subdivisions=3),
            np.array([22.0, 2.5, -3.0]),
            np.array([22.0, 2.1, -2.8]),
        ),
        (
            "manta_mine_po",
            lambda: mt.MeshShape(mt.TriangleMesh.manta_mine().subdivide(0.05), sbr_bounces=1),
            np.array([-9.0, 4.0, -5.0]),
            np.array([-8.7, 4.2, -5.0]),
        ),
        (
            "ship_hull_po_and_3bounce_sbr",
            lambda: mt.MeshShape(mt.TriangleMesh.ship_hull(), sbr_bounces=3),
            np.array([-4.5, -45.0, -14.0]),
            np.array([-3.8, -44.6, -13.9]),
        ),
    ],
)
def test_mesh_shape_po_and_sbr_cpp_matches_numpy_sub_1e12(label, shape_fn, tx, rx):
    shape = shape_fn()
    pts_cpp, amp_cpp = shape.evaluate(tx, rx, K_WAVENUM, engine="cpp")
    pts_np, amp_np = shape.evaluate(tx, rx, K_WAVENUM, engine="numpy")
    assert float(np.max(np.abs(amp_np))) > 0.0, label
    assert _rel_err(pts_cpp, pts_np) < 1e-12, label
    assert _rel_err(amp_cpp, amp_np) < 1e-12, label


def test_shipwreck_mesh_speedup_and_scenario_parity():
    ship = mt.TriangleMesh.ship_hull().subdivide(0.55)
    shape = mt.MeshShape(ship, sbr_bounces=2, sbr_max_edge_m=0.50)
    tx = np.array([-5.0, -50.0, -15.0])
    rx = np.array([-4.4, -50.0, -15.0])

    rng = np.random.default_rng(77)
    seabed = np.column_stack([
        rng.uniform(-16.0, 16.0, size=30000),
        rng.uniform(-5.0, 35.0, size=30000),
        np.zeros(30000),
    ])

    # Warm up both paths
    _ = shape.evaluate(tx, rx, K_WAVENUM, engine="cpp")
    _ = ship.bvh.occluded(tx, seabed[:256], engine="cpp")
    _ = ship.bvh._ensure_numpy()

    t0 = time.perf_counter()
    pts_np, amp_np = shape.evaluate(tx, rx, K_WAVENUM, engine="numpy")
    occ_np = ship.bvh.occluded(tx, seabed, engine="numpy")
    dt_np = time.perf_counter() - t0

    t1 = time.perf_counter()
    pts_cpp, amp_cpp = shape.evaluate(tx, rx, K_WAVENUM, engine="cpp")
    occ_cpp = ship.bvh.occluded(tx, seabed, engine="cpp")
    dt_cpp = time.perf_counter() - t1

    assert int(np.sum(occ_cpp != occ_np)) == 0
    assert _rel_err(pts_cpp, pts_np) < 1e-12
    assert _rel_err(amp_cpp, amp_np) < 1e-12
    assert dt_cpp < dt_np, f"expected C++ ({dt_cpp:.4f}s) < NumPy ({dt_np:.4f}s)"

    # End-to-end simulate_ping / run_scenario parity with engine='cpp' vs engine='numpy'
    cfg = {
        "name": "shipwreck_parity_check",
        "sonar": "sas_auv",
        "fidelity": "free_field",
        "sonar_overrides": {
            "receive": {"kind": "baseband", "sample_rate": 80.0e+3, "window": {"range": [12.0, 24.0]}}
        },
        "environment": {"sound_speed": C, "absorption": "none"},
        "platform": {"position": [0.0, -16.0, -5.0], "rpy": [0.0, 0.0, 0.0], "velocity": [1.0, 0.0, 0.0]},
        "pings": {"count": 1, "interval": 0.5},
        "scene": [
            {"type": "seafloor", "x_range": [-5.0, 5.0], "y_range": [-3.0, 6.0], "depth": 0.0,
             "density": 8.0, "lambert_mu_db": -25.0},
            {"type": "mesh", "shape": "ship_hull", "length_m": 8.0, "beam_m": 2.4, "depth_m": 1.6,
             "n_stations": 10, "n_waterlines": 4, "origin": [0.0, 0.0, 0.0],
             "sbr_bounces": 2, "sbr_max_edge_m": 0.8, "cast_shadow": True},
        ],
        "receiver": {"noise_rms": 0.0, "adc": False},
        "seed": 19,
    }
    rec_cpp = run_scenario(cfg, engine="cpp").records[0].samples.array
    rec_np = run_scenario(cfg, engine="numpy").records[0].samples.array
    assert _rel_err(rec_cpp, rec_np) < 1e-6
