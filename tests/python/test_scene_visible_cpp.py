"""Scene.visible's sphere, box and capsule shadow tests in C++ (sonar-7n1z) against the NumPy code they replace.

On the C++ engine `Scene.visible` hands its sphere, box and capsule occluders to `sim_scene_visible`
(libs/sim/src/occluders.cpp, OpenMP over points); meshes keep their own BVH test. The C++ repeats NumPy's arithmetic in
NumPy's order, so the answers must be NumPy's for every scatterer (np.array_equal), including points that graze an
occluder, sit on a box face or lie inside one, segments parallel to a box face, and a sensor inside a box. The shipped
dense SAS survey is checked the same way on its 6.2 M bed points (GPUSONAR_VISIBLE_SURVEY=1: a minute of NumPy)."""

import os

import numpy as np
import pytest

from gpusonar.sim import engine as sim_engine
from gpusonar.sim.scene import Scene

pytestmark = pytest.mark.skipif(not sim_engine.HAVE_CPP, reason="the module has no C++ simulator")


def _scene_with_occluders():
    sc = Scene()
    sc.occluders = [
        ("sphere", [5.0, 40.0, 20.0], 3.0),
        ("box", [-4.0, 60.0, 30.0], [6.0, 64.0, 38.0]),
        ("capsule", ([10.0, 50.0, 35.0], [18.0, 56.0, 36.0]), 1.2),
        ("capsule", ([0.0, 30.0, 38.0], [0.0, 30.0, 34.0]), 0.1),          # a vertical mast
        ("box", [20.0, 20.0, 39.5], [20.5, 20.5, 40.0]),                    # a small cube on the bed
    ]
    return sc


def _points(rng, n):
    pts = np.column_stack([rng.uniform(-20, 30, n), rng.uniform(10, 80, n), rng.uniform(15, 40, n)])
    pts[:50, 2] = 38.0                                         # on the top face of the box
    pts[50:100] = [5.0, 43.0, 20.0]                            # on the sphere
    pts[100:150, 1] = 62.0
    pts[100:150, 2] = 34.0                                     # inside the box
    pts[150:200] = [0.0, 30.0, 36.0]                           # on the mast's axis
    return pts


@pytest.mark.parametrize("sensor", [(0.0, 0.0, 28.0), (0.0, 62.0, 28.0), (1.0, 62.0, 34.0), (5.0, 40.0, 10.0)],
                         ids=["outside", "level_with_box_face", "inside_box", "below_sphere"])
def test_cpp_shadows_are_numpy_s(sensor, monkeypatch):
    sc = _scene_with_occluders()
    pts = _points(np.random.default_rng(3), 60000)
    got = sc.visible(sensor, pts)
    monkeypatch.setenv("GPUSONAR_SIM_ENGINE", "numpy")
    want = sc.visible(sensor, pts)
    if sensor == (1.0, 62.0, 34.0):
        assert not want.any()                                  # a sensor inside a box: every segment starts in it
    else:
        assert 0 < want.sum() < len(want)                      # some shadowed, some not
    assert np.array_equal(got, want)


def test_the_cpp_call_is_made_on_the_cpp_engine(monkeypatch):
    sc = _scene_with_occluders()
    calls = []
    real = sim_engine.call
    monkeypatch.setattr(sim_engine, "call", lambda name, *a, **k: (calls.append(name), real(name, *a, **k))[1])
    sc.visible((0.0, 0.0, 28.0), _points(np.random.default_rng(4), 100))
    assert calls == ["sim_scene_visible"]


@pytest.mark.skipif(not os.environ.get("GPUSONAR_VISIBLE_SURVEY"), reason="GPUSONAR_VISIBLE_SURVEY=1: the dense survey")
def test_the_dense_survey_bed_is_shadowed_as_numpy_does(monkeypatch):
    from gpusonar.config import load_scenario_config
    from gpusonar.sim.simulator import build_scene
    cfg = load_scenario_config("sas_minsas_survey", expand=False)
    scene = build_scene(cfg["scene"], np.random.default_rng(int(cfg.get("seed", 0))))
    pts = scene.at_time(0.0)
    for sensor in ((0.0, 0.0, 28.0), (0.0, 40.0, 28.0), (40.0, 60.0, 28.0)):
        monkeypatch.delenv("GPUSONAR_SIM_ENGINE", raising=False)
        got = scene.visible(sensor, pts)
        monkeypatch.setenv("GPUSONAR_SIM_ENGINE", "numpy")
        want = scene.visible(sensor, pts)
        assert np.array_equal(got, want), f"{int((got != want).sum())} of {len(want)} differ"
