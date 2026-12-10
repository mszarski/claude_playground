"""The record's sound speed is the speed at the array (sonar-iiql; the owner, 2026-12-09: "i think the record should be the
speed at the array").

`docs/RECORD_FORMAT.md` says `environment/sound_speed` is the speed at the sonar; with a profile the simulator wrote the
profile at the environment's reference depth (the surface by default) instead: 6.5 m/s off at Boston summer's 10 m.
Held here: with a profile the record's speed is the profile (the local one) at the receive pose's depth, ping by ping;
without one nothing changes; every tier's apparent positions follow that speed (sim/bellhop.py _kernel_speed), so the
echoes keep the eigenrays' own delays; the validator's 2 m/s rule is met by construction.
"""
import numpy as np
import pytest

import gpusonar as gs
from gpusonar.sonar import SonarModel

core = gs.core
PROFILE = {"depth": [0.0, 10.0, 30.0, 80.0], "speed": [1510.0, 1503.5, 1480.0, 1468.0]}


def _pose(z):
    p = core.Pose()
    p.position = (0.0, 0.0, float(z))
    return p


def test_with_a_profile_the_record_speed_is_the_profile_at_the_array():
    sonar = SonarModel.load("flank_long_range")
    for z in (5.0, 10.0, 22.5):
        rec = sonar.make_record(_pose(z), environment={"sound_speed": 1510.0, "profile": PROFILE})
        assert rec.environment.sound_speed == pytest.approx(float(np.interp(z, PROFILE["depth"], PROFILE["speed"])), abs=1e-12)
        assert not [i for i in core.validate(rec).issues if i.field == "environment.profile_speed"]


def test_without_a_profile_nothing_changes():
    sonar = SonarModel.load("flank_long_range")
    a = sonar.make_record(_pose(10.0), environment={"sound_speed": 1496.82})
    assert a.environment.sound_speed == 1496.82


def test_apparent_positions_follow_the_ping_s_record_speed():
    """The refracted tier's provider is made with the environment's speed; inside a ping its eigenray sets carry the
    record's (the speed at the array), so the kernel's distance-to-time gives back the eigenrays' delays."""
    from gpusonar.sim import bellhop
    from gpusonar.sim.propagation import make_provider
    prov = make_provider("refracted", 1510.0, {"profile": {"depth": PROFILE["depth"], "speed": PROFILE["speed"]},
                                                "surface_z": 0.0, "bottom_z": 80.0, "max_order": 1,
                                                "bottom": {"speed": 1650.0, "density": 1.9, "attenuation": 0.8}})
    pts = np.array([[0.0, 300.0, 20.0]])
    assert prov.eigenrays(np.array([0.0, 0.0, 10.0]), pts).sound_speed == 1510.0       # outside a ping: as before
    token = bellhop.KERNEL_SPEED.set(1503.5)
    try:
        assert prov.eigenrays(np.array([0.0, 0.0, 10.0]), pts).sound_speed == 1503.5
    finally:
        bellhop.KERNEL_SPEED.reset(token)


def test_a_simulated_profile_ping_states_the_array_speed():
    """tests/python/data/scenes/fls_120k_live_thermocline.yaml (refracted tier, the array at 24 m in a thermocline)."""
    import pathlib
    from gpusonar.config import load_yaml
    from gpusonar.sim import run_scenario
    path = pathlib.Path(__file__).parent / "data" / "scenes" / "fls_120k_live_thermocline.yaml"
    cfg = load_yaml(path)
    cfg["pings"] = dict(cfg.get("pings") or {}, count=1)
    rec = run_scenario(cfg).records[0]
    prof = cfg["environment"]["profile"]
    z = float(rec.geometry.rx_pose.position[2])
    assert rec.environment.sound_speed == pytest.approx(float(np.interp(z, prof["depth_m"], prof["speed_m_s"])), abs=1e-9)
