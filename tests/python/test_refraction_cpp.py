"""sonar-xp9i phase 2: the `refracted` tier's two simulator engines are equal.

libs/sim refraction.cpp is a one-to-one port of python/gpusonar/sim/refraction.py (`solve`, its closed forms, its batch
of Illinois roots, `ray_points`). Held here on the same inputs, at the tolerances phase 1 wrote down
(docs/tasks/FLS_REFRACTION.md, the port list): delays 1e-12 s, amplitudes 1e-9 relative, records the REVERB_TOL of
test_sim_cpp.py (5e-6 of the peak). Measured 2026-12-04 on this machine: the same rays in the same order with the same
integer fields; delays within 3.3e-16 s, launch angles, amplitudes and arrival sines identical to the bit, absorption
within 3.6e-15 dB, ray points identical (2000 points a case; the cases below)."""

import copy
import warnings

import numpy as np
import pytest

from gpusonar.config import load_scenario_config
from gpusonar.sim import engine as sim_engine
from gpusonar.sim import refraction as rf
from gpusonar.sim.simulator import run_scenario

pytestmark = pytest.mark.skipif(not (sim_engine.HAVE_CPP and hasattr(sim_engine.core, "sim_refracted_solve")),
                                reason="the C++ simulator engine with the refracted tier is not in this module")

THERMO_Z = [0.0, 18.0, 25.0, 60.0]
THERMO_C = [1512.0, 1512.3, 1497.3, 1497.0]
REVERB_TOL = 5e-6                                     # tests/python/test_sim_cpp.py


def _cases():
    rng = np.random.default_rng(3)
    n = 600
    r = rng.uniform(5.0, 300.0, n)
    z = rng.uniform(0.0, 60.0, n)
    z[:4], z[4:7], z[7:10] = 24.0, 0.0, 60.0            # at the source's depth, on the surface, on the bed
    return {
        "thermocline": (rf.LayeredProfile(THERMO_Z, THERMO_C, 60.0), 24.0, z, r, 1, 2),
        "isovelocity": (rf.LayeredProfile([0.0, 60.0], [1500.0, 1500.0], 60.0), 20.0, z, r, 2, 2),
        "duct_caustics": (rf.LayeredProfile([0.0, 60.0], [1500.0, 1503.0], 60.0), 10.0, np.full(200, 10.0),
                          np.linspace(200.0, 2000.0, 200), 0, 3),
        "constant_gradient": (rf.LayeredProfile([0.0, 400.0], [1500.0, 1700.0], 400.0), 50.0, z * 6.0, r, 0, 1),
        "no_bottom": (rf.LayeredProfile(THERMO_Z, THERMO_C, None), 10.0, z, r, 1, 2),
    }


CASES = _cases()


@pytest.mark.parametrize("name", list(CASES))
def test_solve_is_the_same_on_both_engines(name):
    prof, zs, zt, r, max_order, max_turns = CASES[name]
    absorption = np.linspace(0.02, 0.04, prof.n_layers)
    a = rf.solve_on("numpy", prof, zs, zt, r, max_order, max_turns, absorption=absorption)
    b = rf.solve_on("cpp", prof, zs, zt, r, max_order, max_turns, absorption=absorption)
    assert set(a) == set(b)
    assert len(a["t"]) == len(b["t"]) > 0
    for k in ("point", "n_surface", "n_bottom", "turns", "n_caustic", "family_d0", "family_m", "kmah", "caustic"):
        assert np.array_equal(np.asarray(a[k]).astype(int), np.asarray(b[k]).astype(int)), k
    assert np.max(np.abs(a["t"] - b["t"])) < 1e-12
    assert np.max(np.abs(a["amplitude"] - b["amplitude"]) / a["amplitude"]) < 1e-9
    for k in ("a", "sin_arrival", "p"):
        assert np.max(np.abs(a[k] - b[k])) < 1e-12, k
    for k in ("x", "l"):
        assert np.max(np.abs(a[k] - b[k])) < 1e-9, k
    assert np.max(np.abs(a["att"] - b["att"])) < 1e-9


@pytest.mark.parametrize("case", [
    ("gradient_duct_cusp", [0.0, 60.0], [1500.0, 1530.0], 10.0, np.full(50, 10.0), np.linspace(200.0, 600.0, 50), 2, 8, 1000.0),
    ("sound_channel_folds", [0.0, 30.0, 60.0], [1620.0, 1500.0, 1620.0], 20.0, np.full(40, 20.0), np.linspace(200.0, 1200.0, 40), 2, 8, 1000.0),
])
def test_solve_with_frequency_caustic_regularization_is_equal_on_both_engines(case):
    label, depth, speed, zs, zt, r, max_order, max_turns, fc = case
    prof = rf.LayeredProfile(depth, speed, depth[-1])
    a = rf.solve_on("numpy", prof, zs, zt, r, max_order, max_turns, frequency=fc)
    b = rf.solve_on("cpp", prof, zs, zt, r, max_order, max_turns, frequency=fc)
    assert set(a) == set(b) and len(a["t"]) == len(b["t"]) > 0, label
    assert int(np.sum(a["caustic"])) > 0, label
    for k in ("point", "n_surface", "n_bottom", "turns", "n_caustic", "family_d0", "family_m", "kmah", "caustic"):
        assert np.array_equal(np.asarray(a[k]).astype(int), np.asarray(b[k]).astype(int)), (label, k)
    for k in ("t", "amplitude", "a", "sin_arrival", "p", "x", "l"):
        assert np.max(np.abs(a[k] - b[k])) < 1e-12, (label, k)


def test_no_bracket_is_none_on_both_engines():
    prof = rf.LayeredProfile(THERMO_Z, THERMO_C, 60.0)
    # nothing is bracketed for a zero-order, zero-turn solve to a point above a sonar whose upward rays all turn
    for eng in ("numpy", "cpp"):
        out = rf.solve_on(eng, prof, 24.0, np.array([24.0]), np.array([1.0e5]), 0, 0)
        assert out is None or len(out["t"]) == 0


@pytest.mark.parametrize("name", ["thermocline", "duct_caustics", "no_bottom"])
def test_ray_points_are_the_same_on_both_engines(name):
    prof, zs, zt, r, max_order, max_turns = CASES[name]
    sol = rf.solve_on("numpy", prof, zs, zt, r, max_order, max_turns)
    k = slice(0, 300)
    args = (prof, zs, np.abs(sol["a"][k]), sol["family_d0"][k], sol["family_m"][k], zt[sol["point"][k]], r[sol["point"][k]], 16)
    p_np, p_cpp = rf.ray_points_on("numpy", *args), rf.ray_points_on("cpp", *args)
    assert p_np.shape == p_cpp.shape
    assert np.max(np.abs(p_np - p_cpp)) < 1e-9


def test_provider_outputs_are_the_same_on_both_engines():
    """The eigenray sets (boundaries, caustic phase, absorption along the arc), the apparent sensor and the curved
    paths of the shadows: the assembly is shared Python, the solver is the engine's."""
    kw = dict(bottom_z=60.0, bottom={"speed": 1650.0, "density": 1.9, "attenuation": 0.8}, max_order=1,
              absorption={"model": "francois_garrison", "water": [10.0, 35.0, 24.0, 8.0], "frequency": 120.0e3})
    rng = np.random.default_rng(5)
    pts = np.column_stack([rng.uniform(5.0, 300.0, 300), rng.uniform(-100.0, 100.0, 300), rng.uniform(0.0, 60.0, 300)])
    src = np.array([0.0, 0.0, 24.0])
    out = {}
    for eng in ("numpy", "cpp"):
        prov = rf.RefractedProvider(1499.443, {"depth": THERMO_Z, "speed": THERMO_C}, engine=eng, **kw)
        es = prov.eigenrays(src, pts)
        out[eng] = (es, prov.apparent_sensor(src, pts), prov.earliest_paths(src, pts))
    (a, sa, (pa, ha)), (b, sb, (pb, hb)) = out["numpy"], out["cpp"]
    assert np.array_equal(a.valid, b.valid) and np.array_equal(a.n_surface, b.n_surface)
    assert np.max(np.abs(a.delay - b.delay)) < 1e-12
    ok = a.valid
    assert np.max(np.abs(a.amplitude[ok] - b.amplitude[ok]) / np.abs(a.amplitude[ok])) < 1e-9
    assert np.max(np.abs(a.launch - b.launch)) < 1e-12 and np.max(np.abs(a.arrival - b.arrival)) < 1e-12
    assert np.max(np.abs(sa - sb)) < 1e-9
    assert np.array_equal(ha, hb) and np.allclose(pa[ha], pb[hb], rtol=0.0, atol=1e-9)


def _points_only(name, positions):
    cfg = copy.deepcopy(load_scenario_config(name, None, expand=False))
    cfg["scene"] = [{"type": "points", "label": f"p{i}", "positions": [list(p)], "target_strength_db": 0.0}
                    for i, p in enumerate(positions)]
    cfg["reverberation"] = []
    cfg["pings"] = {"count": 1, "interval": 0.5}
    return cfg


def _records(cfg, eng):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = run_scenario(cfg, engine=eng)
    return np.stack([np.asarray(r.samples.array) for r in res.records])


@pytest.mark.parametrize("name", ["fls_120k_thermocline", "fls_120k_thermocline_iso", "fls_120k_cross_narrow_thermocline"])
def test_point_scene_records_are_the_same_on_both_engines(name):
    """The scene's three spheres as points (the measurement's set-up), one ping: within REVERB_TOL of the peak. The
    Mills cross's narrow mode (sonar-v3at): ping 0 is its -7.5 deg steered line, the cone pattern on curved paths."""
    cfg = _points_only(name, [[200.0, -20.0, 45.0], [150.0, 20.0, 8.0], [260.0, 0.0, 24.0]])
    a, b = _records(cfg, "numpy"), _records(cfg, "cpp")
    assert np.max(np.abs(a)) > 0.0
    assert np.max(np.abs(a - b)) < REVERB_TOL * np.max(np.abs(a))


def test_mesh_scene_records_are_the_same_on_both_engines():
    """The OBJ scene's finned cylinder alone (curved incidence on the mesh, shadows along the curved paths)."""
    cfg = copy.deepcopy(load_scenario_config("fls_120k_thermocline_obj", None, expand=False))
    cfg["pings"] = {"count": 1, "interval": 0.5}
    cfg["reverberation"] = []
    cfg["scene"] = [i for i in cfg["scene"] if i["type"] == "mesh"]
    a, b = _records(cfg, "numpy"), _records(cfg, "cpp")
    assert np.max(np.abs(a)) > 0.0
    assert np.max(np.abs(a - b)) < REVERB_TOL * np.max(np.abs(a))
