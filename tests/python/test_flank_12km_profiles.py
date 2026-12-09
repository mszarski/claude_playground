"""The 12 km headline over depth-varying profiles (sonar-h8wx; the owner, 2026-12-08: "make the 12km headline case a varying
profile one too, i think site scenes are the important ones").

`flank_12km_summer_profile` and `flank_12km_winter_profile` are `flank_12km` (the constant-speed control, unchanged) with only
the environment changed. Cheap checks, no record synthesised: the files differ from the control only where they should, the
profile reaches the eigenray provider, and the one-way eigenrays from the array to the ship at 12 km move from the control's
in the direction the water says (measured here, ours: control 64 arrivals, -67.24 dB, a direct arrival first; summer 50
arrivals, -68.67 dB, every arrival with 6 or more bottom bounces: the thermocline bends the near-surface paths into the bed;
winter 64 arrivals, -65.48 dB, first arrival 89 ms later in the slower water)."""

import copy
import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pytest

from gpusonar.config import load_scenario_config

ROOT = Path(__file__).resolve().parents[2]
SCENES = {"flank_12km_summer_profile": "shelf_100m_sand_summer_profile", "flank_12km_winter_profile": "shelf_100m_sand_winter_profile"}


@pytest.mark.parametrize("name", sorted(SCENES))
def test_a_profile_scene_is_the_control_with_another_environment(name):
    a = copy.deepcopy(load_scenario_config("flank_12km", expand=False))
    b = copy.deepcopy(load_scenario_config(name, expand=False))
    assert b["environment"]["base"] == SCENES[name] and a["environment"]["base"] == "shelf_100m_sand_12c"
    assert b["propagation"]["paths"] == "own" and b["propagation"]["wind_speed"] == 0.0           # the control's flat surface
    assert b["propagation"]["n_beams"] == {"flank_12km_summer_profile": 26402, "flank_12km_winter_profile": 13201}[name]   # converged (L4 ladder)
    assert set(a["environment_overrides"]) == set(b["environment_overrides"]) == {"propagation.wind_speed"}   # reasons differ in words
    for c in (a, b):
        c.pop("name"), c["environment"].pop("base"), c.pop("environment_overrides"), c["propagation"].pop("n_beams", None), c["propagation"].pop("max_arrivals_cap", None)
    assert a == b


@pytest.mark.parametrize("name", sorted(SCENES))
def test_the_profile_reaches_the_eigenray_tier(name):
    cfg = load_scenario_config(name)
    ocean = cfg["propagation"]["environment"]
    assert ocean["depth"] == 100.0 and len(ocean["ssp_depth"]) >= 2 and np.ptp(ocean["ssp_speed"]) > 1.0
    assert ocean["bottom_speed"] == 1650.0                                       # the control's sand
    ctl = load_scenario_config("flank_12km")["propagation"]["environment"]
    assert "ssp_speed" not in ctl or np.ptp(ctl["ssp_speed"]) == 0.0


def _rays(name):
    spec = importlib.util.spec_from_file_location("eigenray_wind_paths", ROOT / "tools" / "eigenray_wind_paths.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    raw = load_scenario_config(name, expand=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p, _ = tool.provider_of(raw)
        es = p.eigenrays(np.asarray(raw["platform"]["position"], dtype=float), np.asarray([tool.first_point(raw)]))
    a2 = np.abs(es.amplitude[0]) ** 2 * es.valid[0]
    on = a2 > 0
    return {"total_db": 10.0 * np.log10(a2.sum()), "first_delay": float(es.delay[0][on].min()), "min_bottom": int(es.n_bottom[0][on].min())}


def test_the_arrivals_at_12km_move_with_the_water():
    pytest.importorskip("gpusonar._gpusonar")
    ctl, summer, winter = (_rays(n) for n in ("flank_12km", "flank_12km_summer_profile", "flank_12km_winter_profile"))
    assert ctl["min_bottom"] == 0                                    # constant speed: a direct / surface path reaches the ship
    assert summer["min_bottom"] >= 2                                 # downward-refracting: no path reaches it without the bed
    assert summer["total_db"] < ctl["total_db"] < winter["total_db"]  # the surface duct carries more, the thermocline less
    assert winter["first_delay"] > ctl["first_delay"] + 0.05         # slower water (1480-1482 against 1496.8 m/s): later
