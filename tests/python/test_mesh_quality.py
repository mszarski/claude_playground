"""Mesh quality (sonar-r6hk): watertight shipped meshes, the T-junction repair of `subdivide`, curvature-driven
tessellation (`max_sagitta_m`), mesh materials (`material:` gives the diffuse layer), facet roughness
(`roughness_rms_m`, or a named hull condition `roughness` from Schultz 2007 Table I, sonar-h5es), and distinct hulls in the shipped scenes. Geometry checks only, plus one-ping evaluations;
no records are synthesised."""

from __future__ import annotations

import glob
import os

import numpy as np
import pytest
import yaml

from gpusonar.config import load_scenario_config
from gpusonar.sim.mesh_targets import (MeshShape, TriangleMesh, _refine_tensor_grid, have_cpp_mesh, hull_roughness_rms,
                                       mesh_diffuse_settings, mesh_from_config, mesh_materials, mesh_roughness)
from gpusonar.sim.scene import build_scene

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
CLOSED = {"manta_mine", "box", "cylinder_hull", "small_craft_hull"}   # solids: must be watertight
OPEN = {"ship_hull", "dihedral", "trihedral", "plate", "displacement_hull", "broken_wreck_hull"}   # open by design (thin walls, plates, hold)

# The scenes whose wreck and mine meshes carry a material since sonar-r6hk (the owner's decision of 2026-12-08).
MATERIAL_SCENES = ["fls_120k_mesh_shipwreck", "fls_330k_mesh_shipwreck", "fls_400k_mesh_shipwreck",
                   "fls_750k_mesh_harbour_hull", "sas_minsas_mesh_shipwreck", "sas_uhf_mesh_shipwreck",
                   "fls_120k_sea_state_mine", "sas_auv_mesh_multipath"]


def _shipped_mesh_items():
    out = []
    for path in sorted(glob.glob(os.path.join(ROOT, "configs", "scenarios", "*.yaml"))):
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        for item in cfg.get("scene") or []:
            if item.get("type") == "mesh":
                out.append((os.path.basename(path)[:-5], item))
            elif item.get("type") == "boat" and item.get("hull_mesh"):     # a boat's mesh hull (sonar-ba7d)
                from gpusonar.sim.scene import boat_mesh_item
                out.append((os.path.basename(path)[:-5], boat_mesh_item(item)))
    return out


ITEMS = _shipped_mesh_items()


@pytest.mark.parametrize("scene,item", ITEMS, ids=[f"{s}-{i['label']}" for s, i in ITEMS])
def test_every_shipped_mesh_is_watertight_where_it_should_be(scene, item):
    mesh = mesh_from_config(item)
    assert mesh.n_faces > 0
    assert mesh.nonmanifold_edges() == 0, f"{scene}/{item['label']}: an edge shared by more than two faces"
    kind = item.get("shape") or ("obj" if item.get("obj") else None)
    if kind in CLOSED or kind == "obj":
        # before sonar-r6hk the manta mines of sas_uhf_mesh_shipwreck had 3 open edges (a crack)
        assert mesh.boundary_edges() == 0, f"{scene}/{item['label']}: {mesh.boundary_edges()} open edges"
        lo, hi = mesh.bounds
        centre = 0.5 * (lo + hi)
        vol = np.einsum("fc,fc->f", mesh.centroids - centre, mesh.normals) @ mesh.areas / 3.0
        assert vol > 0.0, "outward normals"
    else:
        assert kind in OPEN, f"unexpected mesh kind {kind!r}: add it to CLOSED or OPEN"


def test_subdivide_repairs_the_cracked_mine_and_leaves_clean_meshes_alone():
    raw = TriangleMesh.manta_mine(0.5, 0.32, 0.48, n_azimuth=32)
    assert raw.boundary_edges() == 0
    fine = raw.subdivide(0.16)                             # the sas_uhf_mesh_shipwreck mine
    assert fine.boundary_edges() == 0 and fine.nonmanifold_edges() == 0
    assert fine.total_area == pytest.approx(raw.total_area, rel=1e-12)
    assert float(fine.max_edge.max()) <= 0.16 * (1.0 + 1e-9)
    # a subdivision without T-junctions is not touched by the repair: same faces as a plain split
    box = TriangleMesh.box(1.2, 1.2, 1.2).subdivide(0.3)
    assert box.boundary_edges() == 0 and box.n_faces == 384


def test_azimuth_count_follows_the_sagitta():
    for s in (1.5e-3, 0.55e-3, 0.25e-3):
        m = TriangleMesh.manta_mine(0.5, 0.32, 0.48, n_azimuth=24, max_sagitta_m=s)
        n_az = (m.n_vertices - 2) // 3
        assert 0.5 * (1.0 - np.cos(np.pi / n_az)) <= s           # chord sagitta of the base ring
        assert 0.5 * (1.0 - np.cos(np.pi / (n_az - 1))) > s       # and no more facets than needed
        assert m.boundary_edges() == 0
    assert TriangleMesh.manta_mine(n_azimuth=24).n_faces == TriangleMesh.manta_mine(n_azimuth=24, max_sagitta_m=None).n_faces


def test_tensor_grid_refinement_bounds_the_chord_error_of_a_curved_surface():
    radius = 2.0

    def cylinder(u, w):                                    # u: angle over a half turn, w: along the axis
        th = np.pi * u
        return np.stack(np.broadcast_arrays(radius * np.cos(th), radius * np.sin(th), 3.0 * w), axis=-1)

    u, w = _refine_tensor_grid(cylinder, np.linspace(0.0, 1.0, 5), np.linspace(0.0, 1.0, 3), 1.0e-3)
    dth = np.pi * np.diff(u)
    assert np.all(radius * (1.0 - np.cos(0.5 * dth)) <= 1.0e-3 * 1.0001)
    assert len(w) == 3                                     # straight along the axis: not refined
    assert len(u) < 100


def test_ship_hull_sagitta_refines_the_shell_with_bounded_cost():
    base = TriangleMesh.ship_hull(n_stations=28, n_waterlines=10)
    fine = TriangleMesh.ship_hull(n_stations=28, n_waterlines=10, max_sagitta_m=0.25e-3)
    assert fine.n_faces > 4 * base.n_faces
    assert fine.n_faces < 60_000                           # 750 kHz lambda/8 on an 18 m hull (measured 41,770)
    assert fine.total_area == pytest.approx(base.total_area, rel=0.02)
    assert fine.nonmanifold_edges() == 0


def test_midship_deckhouse_and_hull_variety():
    aft = TriangleMesh.ship_hull(cargo_hold=False)
    mid = TriangleMesh.ship_hull(cargo_hold=False, deckhouse_position="midship")
    top = lambda m: m.centroids[m.centroids[:, 2] < -3.0 - 1.0]          # above the deckhouse's first tier
    assert top(aft)[:, 0].mean() < -2.0 < top(mid)[:, 0].mean()
    with pytest.raises(ValueError, match="cargo_hold"):
        TriangleMesh.ship_hull(deckhouse_position="midship")
    hulls = {}
    for scene in MATERIAL_SCENES:
        for item in load_scenario_config(scene)["scene"]:
            if item.get("shape") in ("ship_hull", "broken_wreck_hull"):
                hulls[scene] = (item["shape"], item["length_m"], item["beam_m"], item["depth_m"],
                                item.get("deckhouse_position", "aft"), item.get("cargo_hold", True))
    assert len(set(hulls.values())) >= 4, hulls
    assert hulls["sas_minsas_mesh_shipwreck"][1:3] == hulls["sas_uhf_mesh_shipwreck"][1:3]   # same L x B, broken_wreck vs ship_hull
    assert hulls["sas_minsas_mesh_shipwreck"] != hulls["fls_120k_mesh_shipwreck"]


def test_material_table_and_settings():
    table = mesh_materials()
    mats = table["materials"]
    assert mats["corroded_steel"]["diffuse_mu_db"] == -20.0
    assert mats["concrete"]["diffuse_mu_db"] == -20.0
    assert mats["smooth_casing"]["diffuse_mu_db"] == -25.0
    assert all("unconfirmed" in m["status"] for m in mats.values())
    item = {"type": "mesh", "shape": "manta_mine", "material": "smooth_casing"}
    d = mesh_diffuse_settings(item)
    assert d["mu_db"] == -25.0 and d["density"] == table["diffuse_density"]
    assert mesh_diffuse_settings(dict(item, diffuse={"density": 2500.0}))["density"] == 2500.0
    assert mesh_diffuse_settings(dict(item, diffuse=False)) is None
    assert mesh_diffuse_settings({"type": "mesh", "shape": "manta_mine"}) is None
    assert mesh_diffuse_settings(dict(item, material={"diffuse_mu_db": -30.0}))["mu_db"] == -30.0
    with pytest.raises(ValueError, match="not in"):
        mesh_diffuse_settings(dict(item, material="teak"))
    with pytest.raises(ValueError, match="unknown keys"):
        mesh_diffuse_settings(dict(item, material={"mu": -3.0}))
    assert mesh_roughness(item) == 0.0
    assert mesh_roughness(dict(item, roughness_rms_m=1.0e-3)) == 1.0e-3


@pytest.mark.parametrize("scene", MATERIAL_SCENES)
def test_shipped_wrecks_and_mines_carry_a_material_and_get_the_diffuse_layer(scene):
    cfg = load_scenario_config(scene)
    items = [it for it in cfg["scene"] if it.get("shape") in ("ship_hull", "broken_wreck_hull", "manta_mine")]
    assert items
    for it in items:
        want = "corroded_steel" if it["shape"] in ("ship_hull", "broken_wreck_hull") else "smooth_casing"
        assert it.get("material") == want, f"{scene}/{it['label']}"
        assert float(it["max_sagitta_m"]) > 0.0
    mine = next((it for it in items if it["shape"] == "manta_mine"), items[0])
    plain = build_scene([dict(mine, material=None, diffuse=None)], np.random.default_rng(1))
    rough = build_scene([dict(mine)], np.random.default_rng(1))
    assert len(rough) > len(plain) and rough.lambert.any()
    bed = float(cfg["environment"]["water_depth"])
    assert float(rough.positions[:, 2].max()) <= bed + 1e-9      # no point below a mine resting on the bed


@pytest.mark.parametrize("engine", ["numpy", "cpp"])
def test_facet_roughness_scales_the_specular_return(engine):
    if engine == "cpp" and not have_cpp_mesh():
        pytest.skip("the C++ mesh kernels are not in the loaded module")
    k = 2.0 * np.pi * 330.0e3 / 1500.0
    plate = TriangleMesh.plate(0.5, 0.5, normal=(0.0, 0.0, -1.0))
    tx = np.array([0.0, 0.0, -40.0])                                    # straight above: normal incidence
    smooth = MeshShape(plate, self_shadow=False).evaluate(tx, tx, k, engine=engine)[1]
    for sigma in (0.3e-3, 1.0e-3):
        rough = MeshShape(plate, self_shadow=False, roughness_rms_m=sigma).evaluate(tx, tx, k, engine=engine)[1]
        ratio = abs(rough.sum()) / abs(smooth.sum())
        assert ratio == pytest.approx(np.exp(-2.0 * (k * sigma) ** 2), rel=1e-4)   # Jafari et al. 2005 Eq. 2 (centroids slightly off axis)
    tilted = np.array([30.0, 0.0, -40.0])
    r0 = MeshShape(plate, self_shadow=False, roughness_rms_m=1.0e-3).evaluate(tilted, tilted, k, engine=engine)[1]
    r1 = MeshShape(plate, self_shadow=False).evaluate(tilted, tilted, k, engine=engine)[1]
    cos_t = 40.0 / 50.0
    assert np.allclose(r0, r1 * np.exp(-2.0 * (k * 1.0e-3 * cos_t) ** 2), rtol=2e-2)   # per-facet centroids


# Schultz, M. P. (2007), Biofouling 23 (5), 331-341, Table I, p. 336 (read on the page, sonar-h5es):
# condition -> (NSTM rating, ks in um, Rt50 in um), as printed.
SCHULTZ_2007_TABLE_I = {
    "hydraulically_smooth": ("0", 0.0, 0.0),
    "as_applied_af_coating": ("0", 30.0, 150.0),
    "deteriorated_coating_or_light_slime": ("10-20", 100.0, 300.0),
    "heavy_slime": ("30", 300.0, 600.0),
    "small_calcareous_fouling_or_weed": ("40-60", 1000.0, 1000.0),
    "medium_calcareous_fouling": ("70-80", 3000.0, 3000.0),
    "heavy_calcareous_fouling": ("90-100", 10000.0, 10000.0),
}


def test_hull_roughness_conditions_are_schultz_2007_table_1():
    table = mesh_materials()
    conds = table["roughness_conditions"]
    assert set(conds) == set(SCHULTZ_2007_TABLE_I)
    for name, (nstm, ks, rt50) in SCHULTZ_2007_TABLE_I.items():
        row = conds[name]
        assert (row["nstm_rating"], float(row["ks_um"]), float(row["rt50_um"])) == (nstm, ks, rt50), name
    # Rt50 -> rms: ours (a sinusoid's 1 / (2 sqrt 2)), inside the hard bound rms <= Rt / 2
    assert table["roughness_rt50_to_rms"] == pytest.approx(1.0 / (2.0 * np.sqrt(2.0)), abs=1e-3)
    assert 0.0 < table["roughness_rt50_to_rms"] <= 0.5


def test_a_named_hull_condition_sets_the_facet_rms():
    factor = mesh_materials()["roughness_rt50_to_rms"]
    item = {"type": "mesh", "shape": "plate", "lx": 1.0, "ly": 1.0}
    assert mesh_roughness(item) == 0.0                                   # opt-in: smooth without it
    for name, (_, _, rt50) in SCHULTZ_2007_TABLE_I.items():
        want = rt50 * 1.0e-6 * factor
        assert hull_roughness_rms(name) == pytest.approx(want)
        assert mesh_roughness(dict(item, roughness=name)) == pytest.approx(want)
        assert mesh_roughness(dict(item, material={"roughness": name})) == pytest.approx(want)
    # the item's own value wins over its material's; the explicit rms still works
    assert mesh_roughness(dict(item, roughness="heavy_slime", material={"roughness": "heavy_calcareous_fouling"})) \
        == pytest.approx(600.0e-6 * factor)
    assert mesh_roughness(dict(item, roughness_rms_m=1.0e-3, material={"roughness": "heavy_slime"})) == 1.0e-3
    with pytest.raises(ValueError, match="not both"):
        mesh_roughness(dict(item, roughness="heavy_slime", roughness_rms_m=1.0e-3))
    with pytest.raises(ValueError, match="not in"):
        mesh_roughness(dict(item, roughness="barnacle_reef"))
    # and it reaches the model: the MeshShape a scene item builds carries that rms
    from gpusonar.sim.targets import shapes_from_config
    shape = shapes_from_config({"shape": "mesh", "primitive": "plate", "lx": 1.0, "ly": 1.0,
                                "roughness": "small_calcareous_fouling_or_weed"})[0]
    assert shape.roughness_rms_m == pytest.approx(1000.0e-6 * factor)
    k = 2.0 * np.pi * 330.0e3 / 1500.0
    tx = np.array([0.0, 0.0, -40.0])
    plate = TriangleMesh.plate(0.5, 0.5, normal=(0.0, 0.0, -1.0))
    smooth = abs(MeshShape(plate, self_shadow=False).evaluate(tx, tx, k, engine="numpy")[1].sum())
    rough = abs(MeshShape(plate, self_shadow=False, roughness_rms_m=shape.roughness_rms_m)
                .evaluate(tx, tx, k, engine="numpy")[1].sum())
    assert rough / smooth == pytest.approx(np.exp(-2.0 * (k * shape.roughness_rms_m) ** 2), rel=1e-4)


def test_no_shipped_scene_or_material_sets_a_roughness():
    """Opt-in only (sonar-h5es): a default roughness on the shipped hulls waits on the owner."""
    for scene, item in ITEMS:
        assert item.get("roughness") is None and item.get("roughness_rms_m") is None, scene
    for name, mat in mesh_materials()["materials"].items():
        assert mat.get("roughness") is None and mat.get("roughness_rms_m") is None, name
