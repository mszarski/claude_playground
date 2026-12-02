"""Tests for portable LBVH triangle-mesh Kirchhoff/PO + multi-bounce SBR target scattering,
procedural/OBJ meshes, and target-cast seabed acoustic shadows (`sim/mesh_targets.py`,
`sim/targets.py`, `sim/scene.py`)."""

from __future__ import annotations

import numpy as np
import pytest

from gpusonar import recon
from gpusonar.sim import Scene, build_scene, make_pose, mesh_targets as mt, run_scenario, simulate_ping, targets
from gpusonar.sonar import SonarModel

C = 1500.0
F = 100.0e3
K = 2.0 * np.pi * F / C
LAM = C / F


def far_field(points: np.ndarray, amplitudes: np.ndarray, tx: np.ndarray, rx: np.ndarray,
              k: float = K, ref: np.ndarray = np.zeros(3)) -> complex:
    """Coherent far-field scattering amplitude referred to `ref` (`exp(+i w t)` convention)."""
    leg_t = np.linalg.norm(tx - points, axis=1)
    leg_r = np.linalg.norm(rx - points, axis=1)
    ref_t = float(np.linalg.norm(tx - ref))
    ref_r = float(np.linalg.norm(rx - ref))
    return complex(np.sum(
        amplitudes * (ref_t * ref_r) / (leg_t * leg_r) * np.exp(-1j * k * (leg_t + leg_r - ref_t - ref_r))
    ))


def amp_db(val: complex) -> float:
    return float(20.0 * np.log10(max(abs(val), 1e-30)))


# --- 1. Gordon planar-triangle Kirchhoff integral & PlateGlint parity -------------------------

def test_plate_mesh_matches_plate_glint_across_aspects_and_subdivision():
    lx, ly = 0.42, 0.28
    plate_glint = targets.PlateGlint([-lx / 2, -ly / 2, 0.0], [lx, 0.0, 0.0], [0.0, ly, 0.0])
    mesh_coarse = mt.TriangleMesh.plate(lx, ly)
    mesh_fine = mesh_coarse.subdivide(0.045)
    assert mesh_coarse.n_faces == 2
    assert mesh_fine.n_faces > 80 and float(mesh_fine.max_edge.max()) <= 0.045 * (1.0 + 1e-9)
    assert mesh_fine.total_area == pytest.approx(lx * ly, rel=1e-12)

    shape_coarse = mt.MeshShape(mesh_coarse)
    shape_fine = mt.MeshShape(mesh_fine)

    # Test broadside (0 deg -> exact Taylor limit q_parallel == 0), edge-aligned directions
    # (where two triangle vertices share exact phase at large k L), and 3-D oblique directions.
    test_dirs = [
        [0.0, 0.0, 1.0],
        [1e-5, 0.0, 1.0],
        [0.02, 0.0, 1.0],          # along x edge
        [0.0, 0.03, 1.0],          # along y edge
        [0.04, 0.04 * (lx / ly), 1.0],
        [0.06, -0.03, 1.0],
        [0.15, 0.08, 1.0],
        [-0.25, 0.18, 0.95],
    ]
    for d_raw in test_dirs:
        d = np.asarray(d_raw, dtype=float)
        d /= np.linalg.norm(d)
        sonar = 2.0e6 * d
        want = far_field(*plate_glint.evaluate(sonar, sonar, K), sonar, sonar)
        got_c = far_field(*shape_coarse.evaluate(sonar, sonar, K), sonar, sonar)
        got_f = far_field(*shape_fine.evaluate(sonar, sonar, K), sonar, sonar)
        if abs(want) > 1e-2 * (lx * ly / LAM):
            assert abs(amp_db(got_c) - amp_db(want)) < 0.05
            assert abs(amp_db(got_f) - amp_db(want)) < 0.05
        assert got_c == pytest.approx(want, rel=2e-4, abs=1e-5 * (lx * ly / LAM))
        assert got_f == pytest.approx(want, rel=2e-4, abs=1e-5 * (lx * ly / LAM))

    # Broadside subdivision invariance (FLAT_PHASE = +1j and Gordon Taylor limit at 0 deg)
    zenith = np.array([0.0, 0.0, 1.0e8])
    f_c = far_field(*shape_coarse.evaluate(zenith, zenith, K), zenith, zenith)
    f_f = far_field(*shape_fine.evaluate(zenith, zenith, K), zenith, zenith)
    assert f_c == pytest.approx(1j * (lx * ly / LAM), rel=1e-6)
    assert abs(f_f - f_c) / abs(f_c) < 1e-6

    # Back-side illumination returns zero unless two_sided=True
    nadir = np.array([0.0, 0.0, -1.0e6])
    assert np.all(shape_coarse.evaluate(nadir, nadir, K)[1] == 0.0)
    two_sided = mt.MeshShape(mt.TriangleMesh.plate(lx, ly, two_sided=True))
    assert abs(far_field(*two_sided.evaluate(nadir, nadir, K), nadir, nadir)) == pytest.approx(lx * ly / LAM, rel=1e-5)

    # Near-field Fresnel convergence: subdivided mesh at 1.5 m matches resolved PlateGlint
    near_sonar = np.array([0.05, -0.02, 1.5])
    resolved_plate = targets.PlateGlint([-lx / 2, -ly / 2, 0.0], [lx, 0.0, 0.0], [0.0, ly, 0.0],
                                        resolved=True, spacing=LAM / 2.5)
    fine_near = mt.MeshShape(mesh_coarse.subdivide(LAM * 0.8))
    p_ref, a_ref = resolved_plate.evaluate(near_sonar, near_sonar, K)
    p_msh, a_msh = fine_near.evaluate(near_sonar, near_sonar, K)
    r_ref = np.linalg.norm(near_sonar - p_ref, axis=1)
    r_msh = np.linalg.norm(near_sonar - p_msh, axis=1)
    echo_ref = np.sum(a_ref / (r_ref ** 2) * np.exp(-2j * K * r_ref))
    echo_msh = np.sum(a_msh / (r_msh ** 2) * np.exp(-2j * K * r_msh))
    assert abs(amp_db(echo_msh) - amp_db(echo_ref)) < 0.15


# --- 2. 90-deg Dihedral 2-bounce SBR & 3-D Trihedral corner retroreflection ------------------

def test_dihedral_2bounce_sbr_broad_angle_retroreflection():
    leg, height = 0.35, 0.30
    dih = mt.TriangleMesh.dihedral(leg, height, angle_deg=90.0)
    po_only = mt.MeshShape(dih, sbr_bounces=1)
    po_sbr = mt.MeshShape(dih, sbr_bounces=2, sbr_max_edge_m=0.025)

    # Azimuthal scan in xy plane around corner symmetry axis (+x = 0 deg).
    # Note: plate normals sit at +-45 deg, so az_deg in [0, 20] deg is 25..45 deg off-normal!
    for az_deg in (-30.0, -20.0, -10.0, 0.0, 10.0, 15.0, 20.0, 30.0):
        phi = np.radians(az_deg)
        sonar = 1.0e5 * np.array([np.cos(phi), np.sin(phi), 0.0])
        f_po = far_field(*po_only.evaluate(sonar, sonar, K), sonar, sonar)
        f_sbr = far_field(*po_sbr.evaluate(sonar, sonar, K), sonar, sonar)

        # Analytical 90-deg dihedral effective aperture: A_eff(phi) = 2 * leg * height * sin(45 deg - |phi|)
        a_eff = 2.0 * leg * height * np.sin(np.radians(45.0 - abs(az_deg)))
        want_sbr_db = 20.0 * np.log10(a_eff / LAM)
        got_sbr_db = amp_db(f_sbr)
        got_po_db = amp_db(f_po)

        assert abs(got_sbr_db - want_sbr_db) < 0.25, (az_deg, got_sbr_db, want_sbr_db)
        assert got_sbr_db - got_po_db > 22.0, (az_deg, got_sbr_db, got_po_db)

    # Virtual bounce scatterer range at boresight lands at the hinge (x = 0), path == 2 sqrt(R^2 + z^2)
    r0 = 20.0
    sonar_near = np.array([r0, 0.0, 0.0])
    pts, amps = po_sbr.evaluate(sonar_near, sonar_near, K)
    sbr_pts, sbr_amps = pts[po_sbr.n_po:], amps[po_sbr.n_po:]
    lit_mask = np.abs(sbr_amps) > 0
    assert np.any(lit_mask)
    two_way = 2.0 * np.linalg.norm(sonar_near - sbr_pts[lit_mask], axis=1)
    want_hinge_path = 2.0 * np.hypot(r0, sbr_pts[lit_mask, 2])
    assert np.allclose(two_way, want_hinge_path, atol=8e-3)


def test_trihedral_retroreflects_in_3d():
    edge = 0.36
    tri = mt.TriangleMesh.trihedral(edge)
    po_only = mt.MeshShape(tri, sbr_bounces=1)
    sbr3 = mt.MeshShape(tri, sbr_bounces=3, sbr_subdivisions=4)

    # Boresight (+x) matches exact analytical triangular trihedral aperture A_eff = edge^2 / sqrt(3)
    # (sigma_max = 4 pi edge^4 / (3 lambda^2) -> |f| = edge^2 / (sqrt(3) lambda))
    a_eff_0 = (edge ** 2) / np.sqrt(3.0)
    want_0_db = 20.0 * np.log10(a_eff_0 / LAM)
    sonar0 = np.array([1.0e5, 0.0, 0.0])
    f0_po = far_field(*po_only.evaluate(sonar0, sonar0, K), sonar0, sonar0)
    f0_sbr = far_field(*sbr3.evaluate(sonar0, sonar0, K), sonar0, sonar0)
    assert abs(amp_db(f0_sbr) - want_0_db) < 0.25
    assert amp_db(f0_sbr) - amp_db(f0_po) > 25.0

    # Skew 3-D directions (off-axis in BOTH azimuth and elevation simultaneously)
    for az_deg, el_deg in ((12.0, 10.0), (-14.0, 8.0), (9.0, -13.0), (-10.0, -11.0)):
        az, el = np.radians(az_deg), np.radians(el_deg)
        d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), -np.sin(el)])
        sonar = 1.0e5 * d
        f_po = far_field(*po_only.evaluate(sonar, sonar, K), sonar, sonar)
        f_sbr = far_field(*sbr3.evaluate(sonar, sonar, K), sonar, sonar)
        assert amp_db(f_sbr) - amp_db(f_po) > 18.0, (az_deg, el_deg, amp_db(f_sbr), amp_db(f_po))


# --- 3. Wavefront .obj round-trip, procedural hulls/mines, & LBVH vs brute-force -------------

def test_obj_round_trip_and_lbvh_matches_brute_force_zero_mismatches(tmp_path):
    # Quad + polygon + v/vt/vn + negative index Wavefront OBJ input
    obj_text = """
    # Wavefront OBJ test cube (1 x 1 x 1 around origin)
    v -0.5 -0.5 -0.5
    v  0.5 -0.5 -0.5
    v  0.5  0.5 -0.5
    v -0.5  0.5 -0.5
    v -0.5 -0.5  0.5
    v  0.5 -0.5  0.5
    v  0.5  0.5  0.5
    v -0.5  0.5  0.5
    vt 0.0 0.0
    vn 0.0 0.0 1.0
    f 1/1/1 4/1/1 3/1/1 2/1/1
    f 5//1 6//1 7//1 8//1
    f 1 2 6 5
    f -5 -1 -2 -6
    f 1 5 8 4
    f 2 3 7 6
    """
    cube = mt.TriangleMesh.from_obj(obj_text)
    assert cube.n_vertices == 8 and cube.n_faces == 12
    assert cube.total_area == pytest.approx(6.0, rel=1e-12)

    obj_path = tmp_path / "mine.obj"
    mine = mt.TriangleMesh.manta_mine()
    obj_path.write_text(mine.to_obj(), encoding="utf-8")
    mine_rt = mt.TriangleMesh.from_obj(obj_path)
    assert mine_rt.n_faces == mine.n_faces
    assert mine_rt.total_area == pytest.approx(mine.total_area, rel=1e-6)
    lo, hi = mine.bounds
    assert lo[2] == pytest.approx(-0.47) and hi[2] == pytest.approx(0.0)

    # Procedural ship_hull (~800..2000 outward facets, deckhouse + cargo hold + mast)
    ship = mt.TriangleMesh.ship_hull()
    assert 800 <= ship.n_faces <= 2000
    assert np.all(ship.areas > 0.0)
    s_lo, s_hi = ship.bounds
    assert s_hi[2] == pytest.approx(0.0, abs=1e-6) and s_lo[2] < -4.5

    # Broadside elevated sonar on ship_hull: 2-bounce SBR (deckhouse-to-deck 90-deg corner) > PO alone
    sonar_port = np.array([-3.0, -60.0, -15.0])
    ship_po = mt.MeshShape(ship, sbr_bounces=1)
    ship_sbr = mt.MeshShape(ship, sbr_bounces=2)
    e_po = np.sum(np.abs(ship_po.evaluate(sonar_port, sonar_port, K)[1]) ** 2)
    e_sbr = np.sum(np.abs(ship_sbr.evaluate(sonar_port, sonar_port, K)[1]) ** 2)
    assert e_sbr > 1.25 * e_po

    # 1,000 random 3-D rays (including axis-aligned and diagonal-grazing rays) on ship_hull BVH: 0 mismatches
    rng = np.random.default_rng(42)
    origins = rng.uniform([-15.0, -10.0, -10.0], [15.0, 10.0, 4.0], size=(1000, 3))
    targets_r = rng.uniform([-15.0, -10.0, -10.0], [15.0, 10.0, 4.0], size=(1000, 3))
    # Force 20 rays to be strictly axis-aligned (dx=0 or dy=0 or dz=0)
    targets_r[:10, 0] = origins[:10, 0]
    targets_r[10:20, 1] = origins[10:20, 1]
    bvh_occ = ship.bvh.occluded(origins, targets_r)
    bf_occ = ship.bvh.brute_force_occluded(origins, targets_r)
    assert int(np.sum(bvh_occ != bf_occ)) == 0
    assert 50 < int(np.sum(bvh_occ)) < 950


# --- 4. End-to-end FLS run_scenario with `type: "mesh"` box & seabed acoustic shadow ----------

def test_end_to_end_mesh_box_highlight_and_seabed_acoustic_shadow():
    # FLS at (0, 0, -1.2) looking along +x over a flat seafloor at z = 0;
    # proud 0.6 x 0.7 x 0.6 m mesh box resting on z = 0 at x = 5.0 m.
    base_cfg = {
        "name": "mesh_box_shadow_fls",
        "sonar": "fls_300k",
        "fidelity": "free_field",
        "sonar_overrides": {
            "receive": {
                "kind": "baseband",
                "sample_rate": 150.0e+3,
                "window": {"range": [3.2, 10.2]},
                "tvg": None,
            }
        },
        "environment": {"sound_speed": C, "absorption": "none"},
        "platform": {"position": [0.0, 0.0, -1.2], "rpy": [0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0]},
        "pings": {"count": 1, "interval": 1.0},
        "scene": [
            {
                "type": "seafloor",
                "label": "seabed",
                "x_range": [3.5, 9.8],
                "y_range": [-2.2, 2.2],
                "depth": 0.0,
                "density": 280.0,
                "lambert_mu_db": -25.0,
            },
            {
                "type": "mesh",
                "label": "crate",
                "shape": "box",
                "size": [0.6, 0.7, 0.6],
                "origin": [5.0, 0.0, -0.3],
                "max_edge_m": 0.02,
                "cast_shadow": True,
                "sbr_bounces": 1,
            },
        ],
        "receiver": {"noise_rms": 0.0, "adc": False},
        "seed": 7,
    }

    res_cpp = run_scenario(base_cfg, engine="cpp")
    res_np = run_scenario(base_cfg, engine="numpy")
    a_cpp = res_cpp.records[0].samples.array
    a_np = res_np.records[0].samples.array
    assert np.allclose(a_cpp, a_np, rtol=1e-5, atol=1e-6 * float(np.abs(a_cpp).max()))

    ranges = np.arange(3.8, 9.4, 0.025)
    bearings = np.radians(np.arange(-16.0, 16.01, 0.25))
    img = recon.fan_image(res_cpp.records, ranges, bearings, interp="linear")
    power = np.abs(img.image) ** 2
    rr, bb = np.meshgrid(ranges, bearings, indexing="ij")
    xg, yg = rr * np.cos(bb), rr * np.sin(bb)

    # Geometric shadow zone behind the 0.6 m tall box from z = -1.2 m extends from x = 5.3 m to x = 9.9 m!
    shadow = (xg > 6.0) & (xg < 8.8) & (np.abs(yg) < 0.22)
    beside = (xg > 6.0) & (xg < 8.8) & (np.abs(yg) > 0.9) & (np.abs(yg) < 1.8)
    front_wall = (xg > 4.65) & (xg < 5.05) & (np.abs(yg) < 0.30)

    shadow_drop_db = float(10.0 * np.log10(power[beside].mean() / max(power[shadow].mean(), 1e-30)))
    highlight_gain_db = float(10.0 * np.log10(power[front_wall].max() / power[beside].mean()))
    assert shadow_drop_db > 12.0, shadow_drop_db
    assert highlight_gain_db > 15.0, highlight_gain_db

    # With cast_shadow=False (the opt-in default), the seabed behind the box stays fully lit!
    no_shadow_cfg = {
        **base_cfg,
        "scene": [base_cfg["scene"][0], {**base_cfg["scene"][1], "cast_shadow": False}],
    }
    res_lit = run_scenario(no_shadow_cfg, engine="cpp")
    power_lit = np.abs(recon.fan_image(res_lit.records, ranges, bearings, interp="linear").image) ** 2
    lit_diff_db = abs(float(10.0 * np.log10(power_lit[beside].mean() / power_lit[shadow].mean())))
    assert lit_diff_db < 3.5

    # Config constructors for manta_mine and ship_hull also build cleanly through build_scene
    multi = build_scene([
        {"type": "mesh", "shape": "manta_mine", "origin": [6.0, -1.0, 0.0], "cast_shadow": True},
        {"type": "mesh", "shape": "ship_hull", "origin": [12.0, 2.0, 0.0], "heading_deg": 25.0,
         "cast_shadow": True, "sbr_bounces": 2},
    ], np.random.default_rng(0))
    assert len(multi.occluders) == 2 and all(o[0] == "mesh" for o in multi.occluders)


def test_sas_mesh_target_highlight_and_seabed_shadow():
    # Side-looking SAS flying along +x at altitude 3.0 m (z = -3.0), looking starboard (+y) at y = 8..15 m
    # Fresnel zone at 10 m and 100 kHz (lambda = 15 mm) is sqrt(lambda R) = 0.39 m, so max_edge_m = 0.20 m
    # gives exact Gordon planar-triangle coherence in ~160 facets (< 1 s on host CPU).
    sas_cfg = {
        "name": "mesh_box_shadow_sas",
        "sonar": "sas_auv",
        "fidelity": "free_field",
        "sonar_overrides": {
            "receive": {"kind": "baseband", "sample_rate": 100.0e+3, "window": {"range": [7.5, 16.5]}},
        },
        "environment": {"sound_speed": C, "absorption": "none"},
        "platform": {"position": [-0.72, 0.0, -3.0], "rpy": [0.0, 0.0, 0.0], "velocity": [1.2, 0.0, 0.0]},
        "pings": {"count": 7, "interval": 0.2},
        "scene": [
            {
                "type": "seafloor",
                "label": "seabed",
                "x_range": [-1.8, 1.8],
                "y_range": [8.2, 15.2],
                "depth": 0.0,
                "density": 55.0,
                "lambert_mu_db": -25.0,
            },
            {
                "type": "mesh",
                "label": "proud_box",
                "shape": "box",
                "size": [0.8, 0.8, 0.9],
                "origin": [0.0, 10.0, -0.45],
                "max_edge_m": 0.20,
                "cast_shadow": True,
            },
        ],
        "receiver": {"noise_rms": 0.0, "adc": False},
        "seed": 13,
    }
    res = run_scenario(sas_cfg, engine="cpp")
    recon.prepare(res.records)
    xs = np.arange(-1.3, 1.31, 0.06)
    ys = np.arange(9.0, 14.6, 0.06)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    grid = np.stack([xx, yy, np.zeros_like(xx)], axis=-1)
    power = np.abs(recon.sas_image(res.records, grid, interp="linear")) ** 2

    # Behind the 0.9 m tall box at y = 10.0 from z = -3.0 m, shadow extends from y = 10.4 to y ~ 14.4 m!
    shadow = (np.abs(xx) < 0.28) & (yy > 10.9) & (yy < 13.6)
    beside = (np.abs(xx) > 0.75) & (np.abs(xx) < 1.25) & (yy > 10.9) & (yy < 13.6)
    highlight = (np.abs(xx) < 0.45) & (yy > 9.4) & (yy < 10.1)

    sas_drop_db = float(10.0 * np.log10(power[beside].mean() / max(power[shadow].mean(), 1e-30)))
    sas_gain_db = float(10.0 * np.log10(power[highlight].max() / power[beside].mean()))
    assert sas_drop_db > 10.0, sas_drop_db
    assert sas_gain_db > 12.0, sas_gain_db

