"""The scenes added for the equivalence fixes (sonar-kvjc; the owner, 2026-12-04: "add tests and scenarios that use the
functionality"). Each shows its fix acting: the record with the fix (the default) is not the record with the fix's
opt-out key, and the two simulator engines give the same record (to rounding) with the fix on."""

import warnings

import numpy as np
import pytest

from gpusonar.config import load_scenario_config
from gpusonar.sim import engine as sim_engine
from gpusonar.sim.simulator import run_scenario


def _cpp():
    try:
        sim_engine.resolve("cpp")
        return True
    except Exception:                                   # noqa: BLE001
        return False


def _record(name, overrides=None, engine="numpy"):
    over = {"pings": {"count": 1}}
    for k, v in (overrides or {}).items():
        over[k] = v
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = load_scenario_config(name, over, expand=False)
        return np.asarray(run_scenario(cfg, engine=engine).records[0].samples.array)


def _moved(a, b):
    return float(np.max(np.abs(a - b))) / max(float(np.max(np.abs(b))), 1e-300)


CASES = [
    ("fls_120k_sea_state_mine", {"propagation": {"wind_speed": None}}, "coherent surface loss"),
    ("fls_120k_sea_state_mine", {"synthesis": {"per_path_targets": False, "per_path_shadows": False}}, "per-path mesh and shadow"),
    ("sas_auv_mesh_multipath", {"synthesis": {"per_path_targets": False, "per_path_shadows": False}}, "per-path mesh"),
    ("sas_auv_mesh_multipath", {"propagation": {"wind_speed": None}}, "coherent surface loss"),
    ("popoto_trial_sea_state_bubble", {"time_spread": {"surface": {"bubble_loss_db": None}}}, "the site's bubble law"),
    ("popoto_trial_sea_state_bubble", {"synthesis": {"per_path_targets": False}}, "per-path mesh (long range)"),
]


@pytest.mark.parametrize("name,opt_out,what", CASES, ids=[f"{n}-{w}" for n, _, w in CASES])
def test_each_new_scene_shows_its_fix_acting(name, opt_out, what):
    on, off = _record(name), _record(name, opt_out)
    assert on.shape == off.shape and np.max(np.abs(on)) > 0.0
    assert _moved(on, off) > 1e-3, f"{name}: {what} does not move the record"


@pytest.mark.parametrize("name", sorted({c[0] for c in CASES}))
def test_the_two_engines_agree_on_the_new_scenes(name):
    if not _cpp():
        pytest.skip("the C++ simulator is not in the loaded module")
    a, b = _record(name, engine="numpy"), _record(name, engine="cpp")
    assert _moved(b, a) < 1e-6


def test_the_inline_elastic_layered_bottom_reaches_bellhop():
    from gpusonar.sim.bellhop import find_bellhop
    if find_bellhop() is None:
        pytest.skip("no Bellhop program (the build's, GPUSONAR_BELLHOP or PATH)")
    cfg = load_scenario_config("flank_elastic_layered_bottom")
    ocean = cfg["propagation"]["environment"]
    assert ocean["bottom_shear_speed"] == 1000.0 and len(ocean["layers"]) == 1
    on = _record("flank_elastic_layered_bottom")
    off = _record("flank_elastic_layered_bottom", {"propagation": {"environment": {
        "bottom_shear_speed": None, "bottom_shear_attenuation": None, "layers": None}}})
    assert _moved(on, off) > 1e-3
