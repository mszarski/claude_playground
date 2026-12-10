"""Parametric hull forms (`small_craft_hull`, `displacement_hull`; sim/hull_forms.py, sonar-ba7d).

The owner (2026-12-09): "Build a proper small-craft hull mesh. Dont we need that for sas as well?" Checked here (ours):
the meshes are closed and consistently oriented (every directed edge has its reverse once), outward (positive volume),
of the asked size; the Wigley form is the formula of Buttle et al. (2022), arXiv:2205.01870, eq. (2.14), `confirmed`;
the tessellation follows `max_sagitta_m` / `max_edge_m`; a boat cut at the waterline keeps only wetted facets and
closes them with a lid of reflection 0; the appendages are there and closed; both mesh engines evaluate the same
triangles to round-off; a translating mesh may carry a diffuse layer (its points move with it) and a turning one may
not; the `type: boat` item's `hull_mesh` puts a moving small-craft mesh in place of its Lambert hull and keeps its wake;
the mesh boat returns toward a sonar 7.6 degrees below at beam aspect where the wall-sided `ship_hull` does not.
"""

import numpy as np
import pytest

from gpusonar.sim import mesh_targets as mt
from gpusonar.sim.hull_forms import _pchip, clip_below_waterline, hull_form, wigley_half_beam
from gpusonar.sim.scene import build_scene

ENGINES = ["numpy", pytest.param("cpp", marks=pytest.mark.skipif(not mt.have_cpp_mesh(),
                                                                 reason="the C++ mesh kernels are not in the module"))]


def volume(m):
    return float(np.sum(np.einsum("ij,ij->i", m.v0, np.cross(m.v1, m.v2))) / 6.0)


def closed_and_oriented(m):
    e = np.vstack([m.faces[:, [0, 1]], m.faces[:, [1, 2]], m.faces[:, [2, 0]]])
    d = {tuple(x) for x in e.tolist()}
    once = len(d) == len(e)                                       # no directed edge twice
    paired = all((b, a) in d for a, b in d)                       # every edge has its reverse
    return once and paired and m.boundary_edges() == 0 and m.nonmanifold_edges() == 0


SMALL = dict(length_m=12.0, beam_m=3.6, draft_m=0.8)


@pytest.mark.parametrize("kw", [dict(), dict(waterline_cut=False), dict(max_sagitta_m=1.1e-3),
                                dict(keel=True, rudder=True, shaft=True, propeller="bladed"),
                                dict(keel=True, rudder=True, shaft=True, propeller="disc", cabin=True, waterline_cut=False)])
def test_small_craft_is_closed_outward_and_of_its_size(kw):
    m = mt.TriangleMesh.small_craft_hull(**SMALL, **kw)
    assert closed_and_oriented(m)
    assert volume(m) > 0.0
    lo, hi = m.bounds
    if kw.get("waterline_cut", True):
        assert lo[2] == pytest.approx(0.0, abs=1e-9)              # nothing above the waterline
        assert np.abs(m.reflection[m.reflection == 0]).size > 0     # the lid
        lid = m.reflection == 0
        assert np.all(m.normals[lid, 2] < -0.999)                   # facing up, out of the water
        assert np.all(np.abs(m.centroids[lid, 2]) < 1e-9)
    else:
        assert lo[2] < -0.5                                         # topsides and sheer above the waterline
    aft_limit = -6.0 - (0.5 if kw.get('rudder') else 1e-9)         # transom at -L/2; rudder projects slightly aft
    assert aft_limit <= lo[0] and hi[0] <= 6.0 + 2.0
    assert hi[1] == pytest.approx(-lo[1]) and 1.8 <= hi[1] <= 2.2    # symmetric; chine half-beam 1.8 m, flare above it
    if not kw:
        assert hi[2] == pytest.approx(0.8)                          # the keel at the draft


def test_waterline_cut_keeps_the_wetted_hull_exactly():
    full = mt.TriangleMesh.small_craft_hull(**SMALL, waterline_cut=False)
    cut = mt.TriangleMesh.small_craft_hull(**SMALL)
    wet = cut.reflection != 0
    # wetted area: the facets below the waterline of the full hull, clipped
    v, f, r = clip_below_waterline(full.vertices, full.faces, full.reflection, lid_reflection=0.5)
    m2 = mt.TriangleMesh(v, f, reflection=r)
    assert cut.areas[wet].sum() == pytest.approx(m2.areas[m2.reflection != 0.5].sum(), rel=1e-12)
    assert cut.areas[wet].sum() < full.total_area
    # the lid closes the waterplane: its area is the waterplane area, the hull's volume is below it
    assert 0.0 < volume(cut) < volume(full)


def test_wigley_form_is_the_published_formula():
    # Buttle et al. (2022) eq. (2.14): Y = +-(beta/2)(1 - z^2/delta^2)(1 - 4 x^2), lengths over L (confirmed)
    L, beta, delta = 1.0, 0.1, 0.0667
    m = mt.TriangleMesh.small_craft_hull(L, beta, delta, depth_m=delta, form="wigley", waterline_cut=False,
                                         max_sagitta_m=2.0e-5)
    x, y, z = m.vertices.T
    hull = (np.abs(z) > 1e-12) | (np.abs(y) > 1e-12)               # skip the deck centre line
    want = 0.5 * beta * (1.0 - (z / delta) ** 2) * (1.0 - 4.0 * x ** 2)
    assert np.max(np.abs(np.abs(y[hull]) - want[hull])) < 1e-12
    assert closed_and_oriented(m)
    # volume of the formula: beta * (2/3) * (2 delta / 3) (ours, integral); the facets lie inside the convex surface
    assert volume(m) == pytest.approx(beta * (2.0 / 3.0) * (2.0 * delta / 3.0), rel=2e-3)
    assert wigley_half_beam(np.array([0.0, 0.25, 0.5, 1.0])) == pytest.approx([0.0, 0.75, 1.0, 0.0])


def test_pchip_does_not_overshoot_its_table():
    xk, yk = np.array([0.0, 0.2, 0.45, 0.7, 0.85, 0.95, 1.0]), np.array([0.9, 0.97, 1.0, 0.93, 0.72, 0.4, 0.0])
    x = np.linspace(0, 1, 2001)
    y = _pchip(xk, yk, x)
    assert np.allclose(_pchip(xk, yk, xk), yk) and y.min() >= 0.0 and y.max() <= 1.0 + 1e-12


def test_displacement_hull_has_round_bilges_and_its_superstructure():
    bare = mt.TriangleMesh.displacement_hull(18.0, 4.5, 3.0, deckhouse=False, cargo_hold=False, mast=False)
    assert closed_and_oriented(bare) and volume(bare) > 0.0
    lo, hi = bare.bounds
    assert lo[2] < -3.0                                             # the sheer rises at the bow above the 3 m depth
    assert hi[2] == pytest.approx(0.0)                              # keel reference: lowest point on z = 0
    # midship section: flat bottom, then a bilge of radius 0.35 T, then a wall side: no facet of the bilge is
    # horizontal or vertical
    p = hull_form("displacement")
    T = 3.0 / p["depth_over_draft"]
    mid = np.abs(bare.centroids[:, 0]) < 1.5                       # midship station panels span ~1 m longitudinally
    nz = bare.normals[mid, 2]
    bilge = mid & (bare.normals[:, 2] > 0.2) & (bare.normals[:, 2] < 0.95) & (np.abs(bare.normals[:, 1]) > 0.2)
    assert bilge.sum() >= 4, nz
    assert 0.05 * T < np.ptp(bare.centroids[bilge, 2]) < 0.5 * T
    full = mt.TriangleMesh.displacement_hull(18.0, 4.5, 3.0)
    assert full.nonmanifold_edges() == 0
    assert full.bounds[0][2] < lo[2] - 2.0                          # deckhouse and mast above the deck
    with pytest.raises(ValueError):
        mt.TriangleMesh.displacement_hull(deckhouse_position="midship")


def test_sagitta_and_edge_control_the_tessellation():
    coarse = mt.TriangleMesh.displacement_hull(18.0, 4.5, 3.0, deckhouse=False, cargo_hold=False, mast=False)
    fine = mt.TriangleMesh.displacement_hull(18.0, 4.5, 3.0, deckhouse=False, cargo_hold=False, mast=False,
                                             max_sagitta_m=1.5e-3)
    assert fine.n_faces > 3 * coarse.n_faces
    assert closed_and_oriented(fine)
    assert abs(volume(fine) - volume(coarse)) / volume(fine) < 0.02
    m = mt.mesh_from_config({"shape": "small_craft_hull", "length_m": 9.0, "beam_m": 3.0, "draft_m": 0.6,
                             "max_edge_m": 0.4})
    assert m.max_edge.max() <= 0.4 * (1 + 1e-9) and closed_and_oriented(m)


def test_appendages_are_there():
    bare = mt.TriangleMesh.small_craft_hull(**SMALL)
    disc = mt.TriangleMesh.small_craft_hull(**SMALL, propeller="disc")
    bladed = mt.TriangleMesh.small_craft_hull(**SMALL, propeller="bladed", shaft=True, rudder=True, keel=True)
    assert disc.bounds[1][2] > bare.bounds[1][2] + 0.4               # the disc hangs under the keel line
    assert bladed.n_faces > bare.n_faces + 3 * 12                    # hub, three blades, shaft, rudder, skeg
    assert closed_and_oriented(bladed)
    with pytest.raises(ValueError):
        mt.TriangleMesh.small_craft_hull(**SMALL, propeller="ducted")


def test_mesh_from_config_builds_both_forms_and_overrides():
    a = mt.mesh_from_config({"shape": "small_craft_hull", "length_m": 10.0, "beam_m": 3.2, "draft_m": 0.6})
    b = mt.mesh_from_config({"shape": "small_craft_hull", "length_m": 10.0, "beam_m": 3.2, "draft_m": 0.6,
                             "hull_form": {"deadrise_deg": 25.0}})
    assert a.n_faces > 0 and not np.allclose(a.areas.sum(), b.areas.sum())
    d = mt.mesh_from_config({"shape": "displacement_hull", "length_m": 22.0, "beam_m": 5.6, "depth_m": 3.2,
                             "deckhouse_position": "midship", "cargo_hold": False})
    assert d.bounds[1][0] - d.bounds[0][0] > 22.0
    with pytest.raises(ValueError):
        hull_form("small_craft", {"no_such_key": 1})
    with pytest.raises(ValueError):
        hull_form("no_such_form")


@pytest.mark.parametrize("engine", ENGINES)
def test_both_engines_take_the_same_triangles(engine):
    m = mt.TriangleMesh.small_craft_hull(**SMALL, propeller="bladed", shaft=True, rudder=True)
    k = 2.0 * np.pi * 170.0e3 / 1500.0
    tx = np.array([150.0 * np.cos(np.radians(7.6)) * 0.3, 150.0 * np.cos(np.radians(7.6)), 20.0])
    s = mt.MeshShape(m, self_shadow=True, sbr_bounces=2)
    p_np, a_np = s.evaluate(tx, tx, k, engine="numpy")
    p_e, a_e = s.evaluate(tx, tx, k, engine=engine)
    assert np.allclose(p_np, p_e) and np.allclose(a_np, a_e, rtol=1e-9, atol=1e-15 * np.abs(a_np).max())
    # the lid (reflection 0) returns nothing
    lid = np.nonzero(m.reflection == 0)[0]
    assert np.all(a_e[lid] == 0)


def test_a_translating_mesh_carries_its_diffuse_layer():
    item = {"type": "mesh", "label": "boat", "shape": "small_craft_hull", "length_m": 9.0, "beam_m": 3.0,
            "draft_m": 0.6, "origin": [100.0, 0.0, 0.0], "velocity": [2.0, 1.0, 0.0], "cast_shadow": False,
            "diffuse": {"mu_db": -25.0, "density": 200.0, "max_down_cos": None}}
    sc = build_scene([item], np.random.default_rng(3))
    lam = sc.lambert
    assert lam.sum() > 1000
    assert np.allclose(sc.velocities[lam], [2.0, 1.0, 0.0])
    assert np.all(sc.positions[lam, 2] >= 0.0)                       # none on the lid or above the water
    with pytest.raises(ValueError, match="only translate"):
        build_scene([dict(item, turn_rate_deg=2.0)], np.random.default_rng(3))


def test_boat_item_with_hull_mesh_keeps_the_wake_and_drops_the_lambert_hull():
    boat = {"type": "boat", "label": "b", "origin": [300.0, -110.0, 0.0], "length": 10.0, "beam": 3.2, "draft": 0.6,
            "keel_depth": 1.2, "heading_deg": 85.0, "velocity": [0.35, 3.98, 0.0], "count": 250,
            "wake": {"length": 60.0, "count": 150, "strength_db_per_m": -22.0}}
    lam = build_scene([boat], np.random.default_rng(1))
    mesh = build_scene([dict(boat, hull_mesh={"sbr_bounces": 2})], np.random.default_rng(1))
    assert len(lam.modifiers) == 0 and len(mesh.modifiers) == 1      # the hull is a moving target now
    assert mesh.label_masks()["b_wake"].sum() == 150
    assert "b" not in mesh.label_masks() or mesh.label_masks()["b"].sum() == mesh.modifiers[0][1]
    tgt = mesh.modifiers[0][2]
    assert np.allclose(tgt.velocity, [0.35, 3.98, 0.0])
    m = tgt.mesh_shape.mesh
    assert m.bounds[1][2] == pytest.approx(0.6 + 1.2, abs=0.05)      # the skeg reaches the keel depth
    assert tgt.mesh_shape.sbr_bounces == 2


def _boat_ts(item):
    from gpusonar.sim import run_scenario
    import warnings
    warnings.simplefilter("ignore")

    def cfg(scene):
        return {"name": "boat_ts", "sonar": "fls_170k_cross", "fidelity": "free_field",
                "sonar_overrides": {"receive": {"kind": "baseband", "sample_rate": 40000.0, "window": {"range": [120.0, 180.0]}}},
                "environment": {"base": "coastal_12c", "absorption": "francois_garrison"},
                "platform": {"position": [0.0, 0.0, 20.0], "rpy": [0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0]},
                "pings": {"count": 1, "interval": 1.0}, "scene": scene, "receiver": {"adc": False}, "seed": 1}

    def e(scene):
        return float(np.sum(np.abs(np.asarray(run_scenario(cfg(scene)).records[0].samples.array)) ** 2))
    return 10.0 * np.log10(e([item]) / e([{"type": "points", "label": "r", "positions": [[150.0, 0.0, 0.4]],
                                          "target_strength_db": 0.0}]))


def test_small_craft_returns_toward_a_sonar_below_where_ship_hull_does_not():
    """The FLS boat case at beam aspect (tools/hull_form_ts.py boat): the wall-sided ship_hull -15.4 dB, the small
    craft about +4 dB (measured 4.4; docs/tasks/SAS_IMAGE_QUALITY.md section 14). Bounds ours: the new form at least
    15 dB above the old and within 10 dB of the scene's intended +5 dB."""
    base = {"type": "mesh", "label": "boat", "origin": [150.0, 0.0, 0.0], "heading_deg": 90.0, "reflection": 0.85,
            "sbr_bounces": 2, "cast_shadow": False}
    old = _boat_ts(dict(base, shape="ship_hull", length_m=12.0, beam_m=3.6, depth_m=0.8, deckhouse=False,
                        cargo_hold=False, mast=False, reference="deck"))
    new = _boat_ts(dict(base, shape="small_craft_hull", length_m=12.0, beam_m=3.6, draft_m=0.8, max_sagitta_m=1.1e-3))
    assert new > old + 15.0
    assert -5.0 < new < 15.0


def test_showcase_hull_form_option_swaps_only_the_ship_hulls(monkeypatch):
    """tools/mesh_scenarios_showcase.py --hull-form displacement (the wreck proposal's GPU job, sonar-ba7d): scene
    copies in memory; the shipped scene is untouched."""
    import importlib.util
    import pathlib
    from gpusonar.config import load_scenario_config
    path = pathlib.Path(__file__).resolve().parents[2] / "tools" / "mesh_scenarios_showcase.py"
    spec = importlib.util.spec_from_file_location("mesh_scenarios_showcase_hf", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = load_scenario_config("fls_120k_mesh_shipwreck")
    monkeypatch.setitem(mod.HULL_FORM, "form", "displacement")
    out = mod._apply_hull_override(cfg)
    hulls = [it for it in out["scene"] if it.get("label") == "wreck_hull"]
    assert hulls and all(it["shape"] == "displacement_hull" and "n_waterlines" not in it for it in hulls)
    assert [it["shape"] for it in cfg["scene"] if it.get("label") == "wreck_hull"] == ["ship_hull"]
    mines = [(a, b) for a, b in zip(cfg["scene"], out["scene"]) if a.get("label") != "wreck_hull"]
    assert all(a == b for a, b in mines)
    mt.mesh_from_config(hulls[0])                                    # builds
