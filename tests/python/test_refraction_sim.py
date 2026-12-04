"""sonar-xp9i phase 1: the `refracted` tier inside the simulator. Isovelocity equals today for each feature the curved
paths reach (pairing and synthesis, boundaries and time spreading, reverberation, the scene's per-ping models,
shadows), what changes in the thermocline, and the scenes (point, mesh and OBJ-file targets, each with its
isovelocity twin). Every test that runs the tier runs on both simulator engines (the `engine` fixture: NumPy, and C++
since phase 2; tests/python/test_refraction_cpp.py holds the two equal directly). Tolerances are set from the measured worst case with the margin stated beside each."""

import copy
import warnings

import numpy as np
import pytest

from gpusonar.config import load_scenario_config
from gpusonar.sim import engine as sim_engine
from gpusonar.sim import refraction as rf
from gpusonar.sim import reverb
from gpusonar.sim.propagation import ImageSourceProvider, make_provider
from gpusonar.sim.scene import Scene
from gpusonar.sim.simulator import run_scenario

THERMO = {"depth": [0.0, 18.0, 25.0, 60.0], "speed": [1512.0, 1512.3, 1497.3, 1497.0]}
C_SONAR = 1499.443                                  # the thermocline's speed at 24 m (the scenes' sonar depth)
ISO = {"depth": [0.0, 60.0], "speed": [C_SONAR, C_SONAR]}
BOTTOM = {"speed": 1650.0, "density": 1.9, "attenuation": 0.8}
SONAR = np.array([0.0, 0.0, 24.0])


@pytest.fixture(params=["numpy", "cpp"])
def engine(request):
    """Both simulator engines (sonar-xp9i phase 2): the C++ one needs a module with the tier's bindings."""
    if request.param == "cpp" and not (sim_engine.HAVE_CPP and hasattr(sim_engine.core, "sim_refracted_solve")):
        pytest.skip("the C++ simulator engine with the refracted tier is not in this module")
    return request.param


def run(cfg, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run_scenario(cfg, **kw)


def points_only(name, positions, pings=1, fidelity=None):
    cfg = copy.deepcopy(load_scenario_config(name, None, expand=False))
    cfg["scene"] = [{"type": "points", "label": f"p{i}", "positions": [list(p)], "target_strength_db": 0.0} for i, p in enumerate(positions)]
    cfg["reverberation"] = []
    cfg["pings"] = {"count": pings, "interval": 0.5}
    if fidelity:
        cfg["fidelity"] = fidelity
    return cfg


def samples(result):
    return np.stack([np.asarray(r.samples.array) for r in result.records])


# --- the engine --------------------------------------------------------------------------------------------------

def test_both_engines_run_the_tier_and_say_so():
    """Phase 1 refused the tier on the C++ engine (this test then checked the refusal); since phase 2 the default
    engine runs it, and the record names the engine of the eigenrays."""
    cfg = points_only("fls_120k_thermocline", [[150.0, 0.0, 30.0]])
    for eng in ("numpy",) + (("cpp",) if sim_engine.HAVE_CPP and hasattr(sim_engine.core, "sim_refracted_solve") else ()):
        res = run(cfg, engine=eng)
        assert f'"eigenrays": "{eng}"' in res.records[0].metadata.extra_json, eng
    if sim_engine.resolve(None) == "cpp":
        assert '"eigenrays": "cpp"' in run(cfg).records[0].metadata.extra_json


# --- isovelocity equals today -------------------------------------------------------------------------------------

def test_isovelocity_record_equals_the_image_source_tiers(engine):
    """The isovelocity twin's record (points at the three spheres, one ping) through the refracted tier against the
    image-source tier in the same water. Without absorption: the same samples to 2e-5 of the peak (measured 1.6e-6;
    the eigenrays agree to 1.1e-12 s and 5e-6 in amplitude). With Francois-Garrison absorption the refracted tier
    integrates it along the arc at each layer's depth while the kernel uses the one reference depth (24 m): that
    moves the record by 2.2e-3 of the peak (measured; 0.02 dB), which is the depth term and nothing else; held
    under 5e-3."""
    pts = [[200.0, -20.0, 45.0], [150.0, 20.0, 8.0], [260.0, 0.0, 24.0]]
    for model, tol in (("none", 2e-5), ("francois_garrison", 5e-3)):
        ca = points_only("fls_120k_thermocline_iso", pts, fidelity="image_source")
        cb = points_only("fls_120k_thermocline_iso", pts)
        ca["absorption"] = cb["absorption"] = model
        a, b = samples(run(ca, engine=engine)), samples(run(cb, engine=engine))
        err = np.max(np.abs(a - b)) / np.max(np.abs(a))
        assert err < tol, (model, err)


def test_time_spread_takes_the_curved_grazing_angle(engine):
    """Time spreading (rough boundaries, sim/timespread.py) splits each bounce into a coherent part exp(-Gamma^2),
    Gamma = 2 k h sin(grazing): with the refracted tier the grazing angle is the curved ray's at the boundary. In
    isovelocity water that is the image-source tier's (same coherent amplitudes to 1e-6, measured 4e-9)."""
    from gpusonar.sim import timespread
    spread = {"surface": {"rms_height": 0.05}, "taps": 2, "seed": 1}
    pts = np.array([[150.0, 10.0, 8.0], [250.0, -30.0, 40.0], [90.0, 5.0, 20.0]])
    kw = dict(bottom_z=60.0, bottom=BOTTOM, max_order=1)
    iso = timespread.wrap(ImageSourceProvider(C_SONAR, engine=engine, **kw), spread, frequency=120.0e3)
    ref = timespread.wrap(rf.RefractedProvider(C_SONAR, ISO, engine=engine, **kw), spread, frequency=120.0e3)
    a, b = iso.eigenrays(SONAR, pts), ref.eigenrays(SONAR, pts)

    def coherent(es):
        out = {}
        for i in range(len(pts)):
            for k in np.flatnonzero(es.valid[i]):
                if es.n_surface[i, k] == 1 and es.n_bottom[i, k] == 0 and abs(es.delay[i, k] - es.delay[i][es.valid[i]].min()) < 0.05:
                    out.setdefault(i, []).append((es.delay[i, k], es.amplitude[i, k]))
        return {i: min(v, key=lambda x: x[0])[1] for i, v in out.items()}
    ca, cb = coherent(a), coherent(b)
    assert ca.keys() == cb.keys() and len(ca) == 3
    for i in ca:
        assert abs(cb[i] - ca[i]) < 1e-6 * abs(ca[i])
    # in the thermocline the surface bounce's coherent factor is the one at the curved ray's grazing angle
    th_inner = rf.RefractedProvider(C_SONAR, THERMO, engine=engine, **kw)
    th = timespread.wrap(th_inner, spread, frequency=120.0e3)
    es0 = th_inner.eigenrays(SONAR, pts)
    es1 = th.eigenrays(SONAR, pts)
    k_w = 2.0 * np.pi * 120.0e3 / THERMO["speed"][0]
    for i in range(len(pts)):
        for k in np.flatnonzero(es0.valid[i] & (es0.n_surface[i] == 1) & (es0.n_bottom[i] == 0)):
            g = es0.surface_grazing[i, k]
            want = np.exp(-(2.0 * k_w * 0.05 * np.sin(g)) ** 2 / 2.0)
            j = int(np.flatnonzero(np.isclose(es1.delay[i], es0.delay[i, k], rtol=0, atol=1e-12))[0])
            assert abs(es1.amplitude[i, j]) == pytest.approx(want * abs(es0.amplitude[i, k]), rel=1e-6)


# --- reverberation -------------------------------------------------------------------------------------------------

def _rev(provider, boundary_z, times):
    return reverb.reverberation_power(provider, SONAR, boundary_z, times, -27.0)


def test_reverberation_isovelocity_equals_and_shadow_is_dark(engine):
    """Scattering-function reverberation integrates the patches the provider's paths reach: in isovelocity water the
    refracted tier gives the image-source tier's power against time (to 1e-6 relative); under a surface gradient
    (1530 to 1490 m/s over the top 20 m, ours, illustrative) a sonar at 30 m reaches the surface directly only out to
    216 m (measured), so surface reverberation stops at the two-way time of that edge (0.29 s), while the
    image-source tier lights the whole surface. In the scenes' thermocline the surface and the bed are lit
    everywhere within 300 m (the limiting ray from 24 m reaches the surface about 1.8 km out)."""
    times = np.arange(0.02, 0.42, 1e-3)
    kw = dict(bottom_z=60.0, bottom=BOTTOM, max_order=0)
    iso = ImageSourceProvider(C_SONAR, engine=engine, **kw)
    ref_iso = rf.RefractedProvider(C_SONAR, ISO, engine=engine, **kw)
    for z in (0.0, 60.0):
        a, b = _rev(iso, z, times), _rev(ref_iso, z, times)
        assert np.max(np.abs(a - b)) < 1e-6 * np.max(a), z
    src = np.array([0.0, 0.0, 30.0])
    grad = rf.RefractedProvider(1490.0, {"depth": [0.0, 20.0, 60.0], "speed": [1530.0, 1490.0, 1490.0]}, engine=engine, **kw)
    rings = np.linspace(5.0, 300.0, 300)
    es = grad.eigenrays(src, np.column_stack([rings, np.zeros_like(rings), np.zeros_like(rings)]))
    lit = es.valid.any(axis=1)
    edge = rings[lit].max()
    assert np.all(lit[rings <= edge]) and 200.0 < edge < 230.0
    t_edge = 2.0 * es.delay[lit].max()
    surf = reverb.reverberation_power(grad, src, 0.0, times, -27.0)
    flat = reverb.reverberation_power(ImageSourceProvider(1490.0, engine=engine, **kw), src, 0.0, times, -27.0)
    late = times > t_edge + 0.002
    assert np.all(surf[late] == 0.0) and np.all(flat[late] > 0.0) and np.any(surf > 0.0)
    th = rf.RefractedProvider(C_SONAR, THERMO, engine=engine, **kw)
    for z in (0.0, 60.0):
        assert np.all(_rev(th, z, times)[(times > 0.05) & (times < 0.38)] > 0.0), z


# --- the scene's per-ping models and shadows ---------------------------------------------------------------------

def test_apparent_sensor_is_the_sensor_in_isovelocity_water(engine):
    """Measured 1.1e-9 m from the sensor; tolerance 1e-6 m."""
    prov = rf.RefractedProvider(C_SONAR, ISO, bottom_z=60.0, bottom=BOTTOM, max_order=1, engine=engine)
    pts = np.column_stack([np.linspace(20.0, 290.0, 30), np.linspace(-50.0, 60.0, 30), np.linspace(1.0, 59.0, 30)])
    assert np.max(np.abs(prov.apparent_sensor(SONAR, pts) - SONAR)) < 1e-6
    th = rf.RefractedProvider(C_SONAR, THERMO, bottom_z=60.0, bottom=BOTTOM, max_order=1, engine=engine)
    seen = th.apparent_sensor(SONAR, pts) - pts
    straight = SONAR - pts
    cosang = np.sum(seen * straight, axis=1) / np.linalg.norm(seen, axis=1) / np.linalg.norm(straight, axis=1)
    assert np.degrees(np.arccos(np.clip(cosang, -1, 1))).max() > 1.0      # the curved incidence differs by degrees


def test_seabed_scattering_law_takes_the_curved_angles(engine):
    """A seabed of fluid-sediment scatterers (sim/targets.py SedimentScatterers: the cross section at each scatterer's
    own grazing angles): with the refracted tier the angles it is given are the curved paths' at the bed (the
    provider's arrival direction there), not the straight lines'; in isovelocity water the amplitudes are today's
    (1e-9 relative). For a sonar at 10 m above the thermocline the angles at the bed 100-140 m ahead move by up to 0.41
    degree (measured; held above 0.3), which changes this law's strength by at most 0.03 dB (measured): small here,
    but on the curved angle."""
    from gpusonar.sim.scene import build_scene
    from gpusonar.sim.targets import PingContext
    item = [{"type": "seafloor", "label": "bed", "x_range": [100.0, 140.0], "y_range": [-5.0, 5.0], "density": 0.2,
             "depth": 60.0, "model": "fluid_sediment", "sediment": "medium_sand"}]
    scene = build_scene(item, np.random.default_rng(1))
    first, count, law = scene.modifiers[0]
    tx = np.array([0.0, 0.0, 10.0])
    rx = tx + [0.0, 0.0, 0.1]
    base = scene.evaluate(0.0, tx, rx, frequency=120.0e3, sound_speed=1512.17)[1]
    iso = rf.RefractedProvider(1512.17, {"depth": [0.0, 60.0], "speed": [1512.17, 1512.17]}, bottom_z=60.0, bottom=BOTTOM,
                               max_order=0, engine=engine)
    same = scene.evaluate(0.0, tx, rx, frequency=120.0e3, sound_speed=1512.17, apparent_sensor=iso.apparent_sensor)[1]
    assert np.max(np.abs(same - base) / np.abs(base)) < 1e-9
    th = rf.RefractedProvider(1512.17, THERMO, bottom_z=60.0, bottom=BOTTOM, max_order=0, engine=engine)
    pts = scene.positions[first:first + count]
    ctx = PingContext(0.0, th.apparent_sensor(tx, pts), th.apparent_sensor(rx, pts), 120.0e3, 1512.17, pts,
                      scene.amplitudes[first:first + count], scene.velocities[first:first + count], scene.normals[first:first + count])
    _, sin_in, _ = law.cross_section(ctx)
    es = th.eigenrays(tx, pts)
    k = np.argmin(np.where(es.valid, es.delay, np.inf), axis=1)
    sin_curved = np.abs(es.arrival[np.arange(len(pts)), k, 2])
    assert np.max(np.abs(sin_in - sin_curved)) < 1e-9
    sin_straight = (60.0 - tx[2]) / np.linalg.norm(pts - tx, axis=1)
    assert np.degrees(np.max(np.abs(np.arcsin(sin_in) - np.arcsin(sin_straight)))) > 0.3
    bent = scene.evaluate(0.0, tx, rx, frequency=120.0e3, sound_speed=1512.17, apparent_sensor=th.apparent_sensor)[1]
    assert not np.allclose(bent, base, rtol=1e-6, atol=0.0)


def test_shadow_walks_the_curved_path(engine):
    """A sphere occluder on the straight line from the sonar to a point hides it in isovelocity water (and
    `visible_along` equals `visible` there); in the thermocline the curved path to a point in the mixed layer passes
    below the sphere, so the point is seen, and a sphere put on the curved path hides it where the straight line is
    clear."""
    target = np.array([[150.0, 0.0, 8.0]])
    on_line = SONAR + 0.5 * (target[0] - SONAR)
    iso = rf.RefractedProvider(C_SONAR, ISO, bottom_z=60.0, bottom=BOTTOM, max_order=1, engine=engine)
    th = rf.RefractedProvider(C_SONAR, THERMO, bottom_z=60.0, bottom=BOTTOM, max_order=1, engine=engine)
    paths, have = th.earliest_paths(SONAR, target)
    mid = paths[0, paths.shape[1] // 2]
    assert abs(mid[2] - on_line[2]) > 0.6           # the curved path passes 0.75 m from the straight line's middle
    for centre, straight_seen, curved_seen in ((on_line, False, True), (mid, True, False)):
        scene = Scene()
        scene.add_points(target, np.ones(1, dtype=complex), (0.0, 0.0, 0.0), "t")
        scene.occluders.append(("sphere", tuple(centre), 0.3))
        assert scene.visible(SONAR, target)[0] == straight_seen
        assert scene.visible_along(*iso.earliest_paths(SONAR, target), SONAR, target)[0] == straight_seen
        assert scene.visible_along(paths, have, SONAR, target)[0] == curved_seen


# --- the scenes ----------------------------------------------------------------------------------------------------

THERMO_SCENES = ("fls_120k_thermocline", "fls_120k_thermocline_mesh", "fls_120k_thermocline_obj")


@pytest.mark.parametrize("name", THERMO_SCENES)
def test_twin_differs_only_in_the_profile(name):
    a, b = load_scenario_config(name, None, expand=False), load_scenario_config(name + "_iso", None, expand=False)
    assert a["fidelity"] == b["fidelity"] == "refracted"
    for key in ("sonar", "sonar_overrides", "propagation", "platform", "pings", "scene", "reverberation", "receiver", "seed"):
        assert a.get(key) == b.get(key), key
    ea, eb = dict(a["environment"]), dict(b["environment"])
    pa, pb = ea.pop("profile"), eb.pop("profile")
    ea.pop("note"), eb.pop("note")
    assert ea == eb and pa["depth_m"] == pb["depth_m"]
    assert np.interp(24.0, pa["depth_m"], pa["speed_m_s"]) == pytest.approx(pb["speed_m_s"][0], abs=1e-3)
    assert len(set(pb["speed_m_s"])) == 1


def test_thermocline_scene_targets_are_where_it_says(engine):
    """Below, above and in the shadow zone, by the scene's own provider: the shadow sphere has no direct path (only
    bounce paths), the other two have one."""
    cfg = load_scenario_config("fls_120k_thermocline")
    prov = make_provider(cfg["fidelity"], cfg["environment"]["sound_speed"], cfg["propagation"], engine=engine)
    centres = {i["label"]: i["centre"] for i in cfg["scene"]}
    for label, has_direct in (("below_thermocline", True), ("above_thermocline", True), ("shadow_zone", False)):
        es = prov.eigenrays(cfg["platform"]["position"], np.array([centres[label]], dtype=float))
        direct = es.valid[0] & (es.n_surface[0] == 0) & (es.n_bottom[0] == 0)
        assert bool(direct.any()) == has_direct, label
        assert es.valid[0].any(), label
    assert centres["shadow_zone"][0] > cfg["truth"]["shadow_boundary_m"]


def test_point_scenes_run_with_the_profile(engine):
    for name in ("fls_120k_thermocline", "fls_120k_thermocline_iso"):
        res = run(name, overrides={"pings": {"count": 1, "interval": 0.5}}, engine=engine)
        x = samples(res)
        assert np.all(np.isfinite(x)) and np.max(np.abs(x)) > 0.0


@pytest.mark.parametrize("name", ["fls_120k_thermocline_obj", "fls_120k_thermocline_obj_iso"])
def test_obj_file_scene_loads_through_the_yaml_and_runs(name, engine):
    """The owner's addition (2026-12-03): the scene reads its mesh from configs/meshes/finned_cylinder.obj through the
    scenario's `obj:` key (resolved against the config roots, not the working directory) and runs end to end, with
    the profile and in isovelocity water."""
    from gpusonar.sim.mesh_targets import TriangleMesh, mesh_from_config
    cfg = load_scenario_config(name, None, expand=False)
    item = [i for i in cfg["scene"] if i["type"] == "mesh"][0]
    assert item["obj"] == "meshes/finned_cylinder.obj"
    mesh = mesh_from_config(item)
    assert mesh.n_faces == 1464 and isinstance(mesh, TriangleMesh)
    res = run(name, overrides={"pings": {"count": 1, "interval": 0.5}}, engine=engine)
    x = samples(res)
    assert np.all(np.isfinite(x)) and np.max(np.abs(x)) > 0.0


def test_obj_path_end_to_end_on_todays_tiers():
    """A gap independent of sonar-xp9i: before it no shipped scenario read a mesh from an OBJ file, so the YAML path
    was not exercised end to end. The OBJ scene's twin on today's image-source tier and default engine runs."""
    cfg = load_scenario_config("fls_120k_thermocline_obj_iso", None, expand=False)
    cfg = copy.deepcopy(cfg)
    cfg["fidelity"] = "image_source"
    cfg["pings"] = {"count": 1, "interval": 0.5}
    cfg["reverberation"] = []
    x = samples(run(cfg))
    assert np.all(np.isfinite(x)) and np.max(np.abs(x)) > 0.0


def _obj_vs_memory(profiled: bool, engine):
    from gpusonar.sim.mesh_targets import TriangleMesh, _resolve_obj_path
    name = "fls_120k_thermocline_obj" + ("" if profiled else "_iso")
    cfg = copy.deepcopy(load_scenario_config(name, None, expand=False))
    cfg["pings"] = {"count": 1, "interval": 0.5}
    cfg["reverberation"] = []
    cfg["scene"] = [i for i in cfg["scene"] if i["type"] == "mesh"]           # the mesh alone: a quick record
    loaded = TriangleMesh.from_obj(_resolve_obj_path("meshes/finned_cylinder.obj"))
    mem = copy.deepcopy(cfg)
    item = dict(mem["scene"][0])
    item.pop("obj")
    item["vertices"], item["faces"] = loaded.vertices.tolist(), loaded.faces.tolist()
    mem["scene"] = [item]
    return samples(run(cfg, engine=engine)), samples(run(mem, engine=engine))


@pytest.mark.parametrize("profiled", [True, False])
def test_obj_mesh_equals_the_same_mesh_built_in_memory(profiled, engine):
    a, b = _obj_vs_memory(profiled, engine)
    assert np.max(np.abs(a)) > 0.0
    assert np.array_equal(a, b)


def test_obj_mesh_shadow_on_the_bed_follows_the_curved_path(engine):
    """The finned cylinder's MeshBVH shadow on the seabed scatterers behind it: some bed scatterers are hidden in both
    waters, and the hidden sets differ (the curved paths pass the cylinder elsewhere than the straight lines)."""
    from gpusonar.sim.scene import build_scene
    hidden = {}
    for name in ("fls_120k_thermocline_obj", "fls_120k_thermocline_obj_iso"):
        cfg = load_scenario_config(name)
        scene = build_scene(cfg["scene"], np.random.default_rng(int(cfg["seed"])))
        prov = make_provider(cfg["fidelity"], cfg["environment"]["sound_speed"], cfg["propagation"], engine=engine)
        pts = scene.evaluate(0.0, SONAR, SONAR, frequency=120.0e3, sound_speed=C_SONAR, apparent_sensor=prov.apparent_sensor)[0]
        bed = np.flatnonzero(np.isclose(pts[:, 2], 60.0))
        seen = scene.visible_along(*prov.earliest_paths(SONAR, pts), SONAR, pts)
        hidden[name] = set(bed[~seen[bed]].tolist())
        assert len(hidden[name]) > 0, name
    assert hidden["fls_120k_thermocline_obj"] != hidden["fls_120k_thermocline_obj_iso"]


@pytest.mark.parametrize("name", ["fls_120k_thermocline_mesh", "fls_120k_thermocline_mesh_iso"])
def test_mesh_scene_runs_with_the_profile(name, engine):
    cfg = copy.deepcopy(load_scenario_config(name, None, expand=False))
    cfg["pings"] = {"count": 1, "interval": 0.5}
    cfg["reverberation"] = []
    x = samples(run(cfg, engine=engine))
    assert np.all(np.isfinite(x)) and np.max(np.abs(x)) > 0.0
