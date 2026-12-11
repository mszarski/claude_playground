"""Broken steel wreck hull form (`broken_wreck` in configs/meshes/hull_forms.yaml; sim/hull_forms.py).

Tests written first:
1. Mesh generator determinism with seed (same seed -> bit-equal; different seed -> different gaps/debris).
2. Structural features: open collapsed deck (no continuous deck lid), continuous port & starboard gunwales,
   seeded random side-plating gaps (some bays open, some blocked), transverse frames/ribs present,
   partial burial clipping cleanly at z <= 0, and exact seeded debris count around the hull.
3. Engine parity: NumPy and C++ MeshShape evaluate the exact same triangles.
4. Formed SAS image features (using ratios): two bright along-ship gunwale lines brighter than the
   collapsed interior between them, hull mean > sunlit seabed mean by a clear margin, and a comb-like
   shadow behind the wreck with gaps (not a uniform solid dark block).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import gpusonar as gs
from gpusonar import recon
from gpusonar.config import load_scenario_config
from gpusonar.sim import mesh_targets as mt
from gpusonar.sim.hull_forms import hull_form
from gpusonar.sim import run_scenario

ENGINES = ["numpy", pytest.param("cpp", marks=pytest.mark.skipif(not mt.have_cpp_mesh(),
                                                                 reason="the C++ mesh kernels are not in the module"))]


def test_broken_wreck_form_is_in_yaml_and_deterministic_with_seed():
    p = hull_form("broken_wreck")
    assert "wreck" in p and p["section"] == "round_bilge"
    a = mt.TriangleMesh.broken_wreck_hull(22.0, 5.6, 3.2, seed=7)
    b = mt.TriangleMesh.broken_wreck_hull(22.0, 5.6, 3.2, seed=7)
    c = mt.TriangleMesh.broken_wreck_hull(22.0, 5.6, 3.2, seed=8)
    assert np.array_equal(a.vertices, b.vertices)
    assert np.array_equal(a.faces, b.faces)
    assert np.array_equal(a.reflection, b.reflection)
    assert not (a.n_faces == c.n_faces and np.array_equal(a.vertices, c.vertices))
    assert a.nonmanifold_edges() == 0
    assert a.bounds[1][2] <= 1e-9  # clipped cleanly at the bed (z = 0)


def test_broken_wreck_has_open_deck_gunwales_gaps_ribs_burial_and_debris():
    bare = mt.TriangleMesh.broken_wreck_hull(22.0, 5.6, 3.2, burial_depth_m=0.8, debris_count=0, seed=11)
    with_debris = mt.TriangleMesh.broken_wreck_hull(22.0, 5.6, 3.2, burial_depth_m=0.8, debris_count=36, seed=11)

    # 1. Debris count: each debris piece adds 12 triangles (a closed 3-D plate/box fragment proud of z = 0)
    #    and lies outside or around the main hull footprint.
    assert with_debris.n_faces == bare.n_faces + 36 * 12
    assert with_debris.bounds[1][2] <= 1e-9

    # 2. Burial parameter clips below the bed and lowers the remaining freeboard height.
    shallow = mt.TriangleMesh.broken_wreck_hull(22.0, 5.6, 3.2, burial_depth_m=0.2, debris_count=0, seed=11)
    deep = mt.TriangleMesh.broken_wreck_hull(22.0, 5.6, 3.2, burial_depth_m=1.4, debris_count=0, seed=11)
    assert shallow.bounds[1][2] <= 1e-9 and deep.bounds[1][2] <= 1e-9
    h_shallow = -float(shallow.bounds[0][2])
    h_deep = -float(deep.bounds[0][2])
    assert h_shallow - h_deep == pytest.approx(1.2, abs=0.15)

    # 3. Continuous port and starboard gunwales near sheer height across the hull length.
    bvh = mt.MeshBVH(bare)
    xs = np.linspace(-8.0, 8.0, 17)
    sheer_z = float(bare.bounds[0][2])
    for side_sign in (-1.0, 1.0):
        hits = 0
        for xv in xs:
            # Fire vertical ray downward onto the gunwale strip near y = +-2.8 m
            origins = np.column_stack([np.full(9, xv), side_sign * np.linspace(1.6, 3.0, 9), np.full(9, sheer_z - 1.0)])
            targets = origins + np.array([0.0, 0.0, 2.5])
            if np.any(bvh.occluded(origins, targets, t_min=1e-4, t_max=1.0)):
                hits += 1
        assert hits >= 15  # continuous gunwale rail along the length

    # 4. Open collapsed deck: most vertical rays into the midship hold (between gunwales, away from ribs)
    #    pass straight through without hitting deck plating.
    hold_x = np.linspace(-6.0, 6.0, 49)
    hold_y = np.linspace(-1.0, 1.0, 9)
    HX, HY = np.meshgrid(hold_x, hold_y, indexing="ij")
    o_hold = np.column_stack([HX.ravel(), HY.ravel(), np.full(HX.size, -5.0)])
    t_hold = np.column_stack([HX.ravel(), HY.ravel(), np.full(HX.size, -0.05)])
    blocked_hold = bvh.occluded(o_hold, t_hold, t_min=1e-4, t_max=1.0)
    assert float(blocked_hold.mean()) < 0.55  # mostly open interior (ribs + clutter only, no solid deck)

    # 5. Side plating missing in random sections (comb-like): horizontal rays at mid-wall height along
    #    the hull hit intact plating in some bays and pass freely through gaps in other bays.
    ray_x = np.linspace(-8.5, 8.5, 69)
    o_side = np.column_stack([ray_x, np.full_like(ray_x, -6.0), np.full_like(ray_x, -1.0)])
    t_side = np.column_stack([ray_x, np.full_like(ray_x, 0.0), np.full_like(ray_x, -1.0)])
    hit_side = bvh.occluded(o_side, t_side, t_min=1e-4, t_max=1.0)
    assert 0.15 < float(hit_side.mean()) < 0.85  # neither a solid wall nor completely missing

    # 6. Ribs present inside the hold (transverse ribs rise higher than z = -0.3 near the sides)
    rib_pts = bare.centroids[(np.abs(bare.centroids[:, 0]) < 8.0) & (np.abs(bare.centroids[:, 1]) > 1.2)
                             & (np.abs(bare.centroids[:, 1]) < 2.5) & (bare.centroids[:, 2] < -0.5)]
    assert len(rib_pts) > 20


@pytest.mark.parametrize("engine", ENGINES)
def test_broken_wreck_both_engines_evaluate_same_triangles(engine):
    m = mt.mesh_from_config({"shape": "broken_wreck_hull", "length_m": 16.0, "beam_m": 4.2, "depth_m": 2.6,
                             "burial_depth_m": 0.6, "debris_count": 20, "seed": 5})
    k = 2.0 * np.pi * 330.0e3 / 1500.0
    tx = np.array([0.0, -44.0, -16.0])
    s = mt.MeshShape(m, self_shadow=True, sbr_bounces=2)
    p_np, a_np = s.evaluate(tx, tx, k, engine="numpy")
    p_e, a_e = s.evaluate(tx, tx, k, engine=engine)
    assert np.allclose(p_np, p_e)
    assert np.allclose(a_np, a_e, rtol=1e-9, atol=1e-14 * max(float(np.abs(a_np).max()), 1e-30))


def test_broken_wreck_sas_image_has_two_gunwale_lines_bright_hull_and_gapped_shadow():
    """Form an SAS strip over a broken_wreck_hull on sas_minsas120 and check image-level structural ratios:
    - near and far gunwale lines are brighter than the collapsed interior between them;
    - hull mean > sunlit seabed mean by a margin;
    - shadow region behind the wreck has gaps (darkest vs brightest along-track slices differ clearly).
    """
    cfg = load_scenario_config("sas_minsas_mesh_shipwreck")
    # Compact SAS strip (8 pings centered on x = 20 m, thinned bed) so the test runs fast on 1-core CPU
    cfg["platform"]["legs"] = [{"start": [20.0 - 7 * 0.544 / 2, 0.0, 24.0], "heading_deg": 0.0, "pings": 8}]
    cfg["sonar_overrides"]["receive"]["window"] = {"range": [37.0, 60.0]}
    cfg["receiver"] = {"adc": False, "ambient_noise": {"model": "wenz"}, "self_noise": True}
    cfg["scene"] = [
        {"type": "seafloor", "label": "seabed", "x_range": [10.0, 30.0], "y_range": [35.0, 56.0],
         "depth": 40.0, "density": 40.0, "lambert_mu_db": -26.0},
        {"type": "mesh", "label": "wreck_hull", "shape": "broken_wreck_hull",
         "origin": [20.0, 44.0, 40.0], "heading_deg": 0.0,
         "length_m": 16.0, "beam_m": 4.4, "depth_m": 2.8,
         "burial_depth_m": 0.65, "debris_count": 24, "seed": 42, "n_stations": 18, "n_girth": 8,
         "reflection": 0.85, "sbr_bounces": 2, "sbr_max_edge_m": 0.80, "cast_shadow": True,
         "material": "corroded_steel", "diffuse": {"density": 35.0}},
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = run_scenario(cfg, backend=gs.core.Backend.Host)
    recon.prepare(res.records, window="hamming", backend=gs.core.Backend.Host)
    x = np.arange(11.0, 29.0, 0.08)
    y = np.arange(37.0, 53.0, 0.08)
    X, Y = np.meshgrid(x, y, indexing="ij")
    pts = np.stack([X, Y, np.full_like(X, 40.0)], axis=-1)
    power = np.abs(recon.sas_image(res.records, pts, interp="linear", fov_factor=1.6,
                                   directivity_weight=True, replica_window="hamming",
                                   backend=gs.core.Backend.Host)) ** 2

    # 1. Sunlit bed reference (ahead of wreck & debris)
    sunlit = power[(X >= 13.0) & (X <= 27.0) & (Y >= 37.2) & (Y <= 39.0)]
    bed_mean = float(sunlit.mean())
    assert bed_mean > 0.0

    # 2. Hull mean > sunlit bed mean by a margin (ratio > 3.0)
    hull_box = power[(X >= 13.0) & (X <= 27.0) & (Y >= 41.5) & (Y <= 46.5)]
    hull_over_bed = float(hull_box.mean()) / bed_mean

    # 3. Two bright along-ship gunwale lines (near y ~ 41.8 +- 0.55 and far y ~ 46.2 +- 0.55)
    #    both stand out above the open collapsed interior between them (y ~ 43.3..44.7)
    mid_x = (X >= 14.0) & (X <= 26.0)
    near_line = power[mid_x & (Y >= 41.2) & (Y <= 42.4)]
    far_line = power[mid_x & (Y >= 45.6) & (Y <= 46.8)]
    interior = power[mid_x & (Y >= 43.3) & (Y <= 44.7)]
    near_p90 = float(np.percentile(near_line, 90))
    far_p90 = float(np.percentile(far_line, 90))
    int_med = float(np.median(interior))

    # 4. Shadow region behind the wreck (y = 47.0..49.5) has comb-like gaps, not a solid block:
    sh_mask_x = (x >= 13.0) & (x <= 27.0)
    sh_mask_y = (y >= 47.0) & (y <= 49.5)
    sh_profile_x = power[np.ix_(sh_mask_x, sh_mask_y)].mean(axis=1)
    sh_p15_ratio = float(np.percentile(sh_profile_x, 15)) / bed_mean
    # Comb: some along-track columns of the shadow band are dark (< 0.2 of the sunlit bed) and some lit through
    # the side-plating gaps (> 0.3 of it), in at least two separate runs. Fractions of columns, not a ratio of percentiles (that divides by an
    # exact zero when the darkest columns are fully shadowed: GPU job 6b1b48ed7e960a4a63359a51 printed 1.9e24).
    sh_dark_frac = float(np.mean(sh_profile_x < 0.2 * bed_mean))
    lit = sh_profile_x > 0.3 * bed_mean
    sh_lit_frac = float(np.mean(lit))
    sh_lit_runs = int(np.count_nonzero(lit[1:] & ~lit[:-1]) + int(lit[0]))
    print(f"hull/bed={hull_over_bed:.2f}, near_p90/int={near_p90/max(int_med,1e-30):.2f}, "
          f"far_p90/int={far_p90/max(int_med,1e-30):.2f}, near/bed={near_p90/bed_mean:.2f}, "
          f"far/bed={far_p90/bed_mean:.2f}, sh_p15/bed={sh_p15_ratio:.3f}, "
          f"sh_dark_frac={sh_dark_frac:.2f}, sh_lit_frac={sh_lit_frac:.2f}, sh_lit_runs={sh_lit_runs}")

    assert hull_over_bed > 3.0
    assert near_p90 > 1.5 * int_med
    assert far_p90 > 1.5 * int_med
    assert near_p90 > 3.0 * bed_mean
    assert far_p90 > 2.0 * bed_mean
    assert sh_p15_ratio < 0.45
    assert sh_dark_frac >= 0.2   # a shadow exists
    assert sh_lit_frac >= 0.1    # and it is broken by lit gaps
    assert sh_lit_runs >= 2      # several teeth, not one opening
