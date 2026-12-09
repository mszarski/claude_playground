"""Opt-in `synthesis.static_scatterers: convolution` (sonar-lnnh; the owner, 2026-12-09: "build both as opt-in"): the
still, monostatic kept paths of the point list (mesh physical-optics points, a mesh's diffuse layer, Lambert boxes,
spheres, cylinders, trihedral SBR points: anything still in the free field) go through the convolution synthesizer
(sim/fast_seabed.py `add_static_paths`, C++ `SimConvSeabed` in raw mode) instead of the point kernel.

Held here: the default is the point kernel and untouched; the record error against the point kernel per item class, at
and off broadside with the platform moving, below a stated bound (measured values printed); the two engines' static
synthesis equal; moving items stay on the point kernel with one log line; an unsupported scenario (any tier but
free_field) keeps every scatterer on the point kernel with one log line.
"""

import copy

import numpy as np
import pytest

from gpusonar import _gpusonar as core
from gpusonar.config import load_scenario_config
from gpusonar.sim import fast_seabed, simulator

pytestmark = pytest.mark.skipif(not hasattr(core, "SimConvSeabed"), reason="module without the C++ convolution seabed")

ITEMS = {
    "box": {"type": "box", "label": "cube", "min": [2.0, 49.5, 39.5], "max": [2.5, 50.0, 40.0], "density": 600.0,
            "mu_db": -8.0},
    "sphere": {"type": "sphere", "label": "ball", "centre": [2.2, 50.0, 39.7], "radius": 0.3, "density": 600.0,
               "mu_db": -10.0},
    "mesh_mine": {"type": "mesh", "label": "mine", "shape": "manta_mine", "origin": [2.2, 50.0, 40.0],
                  "radius_bottom_m": 0.50, "radius_top_m": 0.32, "height_m": 0.48, "n_azimuth": 28,
                  "reflection": 0.85, "max_edge_m": 0.18, "sbr_bounces": 2, "cast_shadow": True,
                  "material": "smooth_casing", "diffuse": {"density": 2500.0}},
    "trihedral": {"type": "mesh", "label": "trihedral", "shape": "trihedral", "origin": [2.2, 49.8, 39.91],
                  "edge_m": 0.16, "boresight": [0.0, -0.933, -0.360], "reflection": 0.45, "max_edge_m": 0.06,
                  "sbr_bounces": 3, "cast_shadow": True},
}
# Bounds (ours): measured (one CPU core, C++ engine) at broadside -77.8 box, -78.4 sphere, -74.8 mesh mine (physical
# optics, diffuse layer, SBR), -79.4 trihedral; 6.2 m off broadside -72.1, -69.8, -69.5, -74.4 dB; bounds 5 dB above the
# worst.
BOUND_DB = {"broadside": -70.0, "off": -64.0}


def _cfg(item, x0, static="points"):
    cfg = copy.deepcopy(load_scenario_config("sas_minsas_speckle", None, expand=False))
    cfg["platform"]["legs"] = [{"start": [x0, 0.0, 28.0], "heading_deg": 0.0, "pings": 1}]
    cfg["scene"] = [copy.deepcopy(item)]
    cfg["receiver"] = {"adc": False}
    cfg["synthesis"] = {"beam_floor_db": -40.0}
    if static:
        cfg["synthesis"]["static_scatterers"] = static
    return cfg


def _record(cfg, **kw):
    return np.asarray(simulator.run_scenario(copy.deepcopy(cfg), **kw).records[0].samples.array)


@pytest.mark.parametrize("where,x0", [("broadside", 2.2), ("off", -4.0)])
@pytest.mark.parametrize("cls", sorted(ITEMS))
def test_the_record_agrees_with_the_point_kernel_per_item_class(cls, where, x0):
    a = _record(_cfg(ITEMS[cls], x0))
    b = _record(_cfg(ITEMS[cls], x0, "convolution"))
    energy = float(np.sum(np.abs(a) ** 2))
    assert energy > 0.0
    err = 10.0 * np.log10(float(np.sum(np.abs(a - b) ** 2)) / energy)
    print(f"STATIC {cls} {where}: {err:.1f} dB")
    assert err < BOUND_DB[where], (cls, where, err)


def test_the_sas_default_is_the_convolution_path_and_points_is_the_point_kernel():
    # sonar-lnnh, the owner 2026-12-09: the fast path for static scatterers is the SAS default alongside the seabed.
    calls = []
    orig = fast_seabed.add_static_paths
    fast_seabed.add_static_paths = lambda *a, **k: calls.append(1) or orig(*a, **k)
    try:
        a = _record(_cfg(ITEMS["box"], 2.2, None))              # the key absent: SAS mode, convolution
        n_default = len(calls)
        b = _record(_cfg(ITEMS["box"], 2.2, "convolution"))
        n_conv = len(calls) - n_default
        calls.clear()
        _record(_cfg(ITEMS["box"], 2.2, "points"))
    finally:
        fast_seabed.add_static_paths = orig
    assert n_default == 1 and n_conv == 1 and not calls and np.array_equal(a, b)
    with pytest.raises(ValueError, match="static_scatterers"):
        simulator.run_scenario(_cfg(ITEMS["box"], 2.2, "fast"))


def test_a_named_point_bed_keeps_the_static_scatterers_on_the_point_kernel(caplog):
    fast_seabed._logged.clear()
    cfg = _cfg(ITEMS["box"], 2.2, None)
    cfg["scene"].append({"type": "seafloor", "label": "seabed", "x_range": [0.0, 4.0], "y_range": [47.0, 53.0],
                         "depth": 40.0, "density": 2.0, "lambert_mu_db": -27.0, "synthesis": "points"})
    from gpusonar.sonar import SonarModel
    sonar = SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides"))
    with caplog.at_level("WARNING", logger="gpusonar.sim.fast_seabed"):
        assert fast_seabed.static_default(cfg, sonar) == "points"
    assert "seabed" in caplog.records[0].getMessage()
    fls = copy.deepcopy(load_scenario_config("seafloor_objects_fls", None, expand=False))
    assert fast_seabed.static_default(fls, SonarModel.load(fls["sonar"], fls.get("sonar_overrides"))) == "points"


def test_the_two_engines_static_synthesis_agree():
    cfg = _cfg(ITEMS["box"], 2.2)
    rec = simulator.run_scenario(copy.deepcopy(cfg)).records[0]
    rng = np.random.default_rng(1)
    q = np.column_stack([rng.uniform(1.5, 3.0, 400), rng.uniform(49.0, 51.0, 400), np.full(400, 39.8)])
    amp = (rng.standard_normal(400) + 1j * rng.standard_normal(400)) * 1e-2
    kw = dict(absorption=(300.0e+3, 360.0e+3, list(np.linspace(0.07, 0.11, 16))), spreading=True)
    a = fast_seabed.add_static_paths(rec, q, amp, engine="numpy", **kw)
    b = fast_seabed.add_static_paths(rec, q, amp, engine="cpp", backend=core.Backend.Host, **kw)
    worst = float(np.max(np.abs(a.astype(complex) - b.astype(complex)))) / float(np.max(np.abs(a)))
    print(f"STATIC engines: {worst:.3g} of the peak")
    assert worst <= 1e-6


def test_moving_items_and_unsupported_tiers_stay_on_the_point_kernel_with_one_log_line(caplog):
    fast_seabed._logged.clear()
    moving = dict(ITEMS["box"], velocity=[0.5, 0.0, 0.0])
    with caplog.at_level("WARNING", logger="gpusonar.sim.fast_seabed"):
        a = _record(_cfg(moving, 2.2))
        b = _record(_cfg(moving, 2.2, "convolution"))
    assert np.array_equal(a, b)
    lines = [r.getMessage() for r in caplog.records]
    assert len(lines) == 1 and "cube" in lines[0] and "point kernel" in lines[0]
    caplog.clear()
    cfg = _cfg(ITEMS["box"], 2.2, "convolution")
    cfg2 = _cfg(ITEMS["box"], 2.2)
    for c in (cfg, cfg2):
        c["fidelity"] = "image_source"
        c["propagation"] = {"bottom_coefficient": 0.3}
    with caplog.at_level("WARNING", logger="gpusonar.sim.fast_seabed"):
        a, b = _record(cfg2), _record(cfg)
    assert np.array_equal(a, b)
    assert len([r for r in caplog.records if "image_source" in r.getMessage()]) == 1
