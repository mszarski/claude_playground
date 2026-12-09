"""The reverberation laws on the C++ engine (sonar-7n1z) against the Python laws (the NumPy engine's, the reference).

`simulator.reverberation_item_strength` now returns, on the C++ engine, a closure over the D-378 C++ laws
(`sim/laws_cpp.py`). For every law it wires and the item forms the shipped scenes use (and the opt-in variants), the
closure must give the Python law's values to 1e-10 relative (measured here: 1.09e-11 at worst, the default small-slope
sediment law near 0.5 deg grazing; the surface laws 1e-12 or better; D-378 stated 7e-14 on its own grids), keep the
Python closure's signature (an `azimuth` argument for bistatic laws), and the NumPy engine must keep the Python law."""

import warnings

import numpy as np
import pytest

from gpusonar.sim import engine as sim_engine
from gpusonar.sim import laws_cpp
from gpusonar.sim.reverb_bistatic import takes_azimuth
from gpusonar.sim.simulator import reverberation_item_strength

pytestmark = pytest.mark.skipif(not sim_engine.HAVE_CPP, reason="the module has no C++ simulator")

ENV = {"sound_speed": 1500.0}
G = np.radians(np.linspace(0.5, 89.5, 37))
ITEMS = [
    {"model": "chapman_harris", "wind_speed": 8.0},
    {"model": "chapman_harris", "wind_speed": 14.0, "cap": "bubble_saturation", "bistatic_rule": "mean_angle"},
    {"model": "kraus_surface", "wind_speed": 6.0},
    {"model": "searay_bottom", "bottom_type": "sand"},
    {"model": "searay_bottom", "bottom_type": "mud", "bistatic_rule": "mean_angle"},
    {"model": "bubble_layer_surface", "wind_speed": 10.0},
    {"model": "bubble_layer_surface", "wind_speed": 4.0, "extinction": "apl_1994", "facet_attenuation": False},
    {"model": "dahl_1999_bistatic", "wind_speed": 9.0},
    {"model": "dahl_1999_bistatic", "wind_speed": 9.0, "subtract_coherent": True},
    {"model": "bragg_capillary", "wind_speed": 7.0},
    {"model": "fluid_sediment", "sediment": "medium_sand", "boundary_z": 40.0},
    {"model": "fluid_sediment", "sediment": "medium_sand", "boundary_z": 40.0, "roughness_model": "perturbation"},
    {"model": "fluid_sediment", "sediment": "medium_sand", "boundary_z": 40.0, "geometry": "bistatic"},
    {"model": "fluid_sediment", "sediment": "williams_jackson_1998_panama_city", "boundary_z": 40.0,
     "roughness_model": "williams_jackson_1998", "volume_model": "williams_jackson_1998", "geometry": "bistatic"},
]


def _law(item, fc, monkeypatch, engine):
    monkeypatch.setenv("GPUSONAR_SIM_ENGINE", engine)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return reverberation_item_strength(dict(item), fc, ENV)[1]


@pytest.mark.parametrize("item", ITEMS, ids=lambda it: "-".join(f"{v}" for v in it.values())[:60])
@pytest.mark.parametrize("fc", [12.0e3, 120.0e3])
def test_the_cpp_engine_law_is_the_python_law(item, fc, monkeypatch):
    py = _law(item, fc, monkeypatch, "numpy")
    cpp = _law(item, fc, monkeypatch, "cpp")
    assert cpp is not py                                   # the C++ closure, not the Python law
    assert takes_azimuth(cpp) == takes_azimuth(py)
    gi, go = G[:, None], G[None, :]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if takes_azimuth(py):
            for az in (np.pi, 2.0, 0.7):
                a, b = np.asarray(cpp(gi, go, az)), np.asarray(py(gi, go, az))
                assert np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)) <= 1e-10
        a, b = np.asarray(cpp(gi, go)), np.asarray(py(gi, go))
    assert np.all(np.isfinite(b)) and np.any(b > 0)
    assert np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)) <= 1e-10


def test_python_laws_switch_keeps_python_on_the_cpp_engine(monkeypatch):
    monkeypatch.setenv("GPUSONAR_SIM_LAWS", "python")
    py = _law(ITEMS[0], 12.0e3, monkeypatch, "cpp")
    assert py.__module__.endswith("surface")


def test_items_without_a_cpp_twin_keep_their_law(monkeypatch):
    item = {"model": "volume", "layer": [10.0, 20.0], "sv_db": -70.0}
    assert laws_cpp._surface_kw(item) is None and laws_cpp._bottom_kw(item) is None
    assert _law(item, 12.0e3, monkeypatch, "cpp") is not None


@pytest.mark.parametrize("engine", ["numpy", "cpp"])
def test_the_python_laws_range_warnings_are_given_on_both_engines(engine, monkeypatch):
    """The Python laws are lazy (their range warnings come when evaluated); on the C++ engine the C++ closure replaced
    the law and the warnings were lost (found by test_surface_dahl_1997's scenario test, wave-10 integration). Now the
    Python law is evaluated once when the item becomes a law: the warnings are given on both engines."""
    monkeypatch.setenv("GPUSONAR_SIM_ENGINE", engine)
    item = {"model": "bubble_layer_surface", "boundary_z": 0.0, "wind_speed": 8.0, "extinction": "dahl_1997"}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        law = reverberation_item_strength(dict(item), 300.0e+3, ENV)[1]
        law(G, G)                                          # the evaluation the reverberation makes
    said = [str(w.message) for w in caught]
    assert any("dahl_1997" in m and "26.5-70 kHz" in m for m in said), said
    assert any("bubble_layer_surface_db" in m for m in said), said


@pytest.mark.parametrize("opt", [{"roughness_model": "mourad_jackson_1989"}, {"volume_model": "mourad_jackson_1989"}])
def test_an_option_the_cpp_laws_do_not_know_keeps_the_python_law(opt, monkeypatch):
    """Mourad and Jackson (1989) is a Python-only opt-in term: on the C++ engine its item keeps the Python law (it raised
    `unknown roughness_model` in the C++ law before; test_reverberation.py's MJ89 test, wave-10 integration)."""
    item = dict({"model": "fluid_sediment", "boundary_z": 20.0, "sediment": "medium_sand"}, **opt)
    assert laws_cpp._bottom_kw(item) is None
    py = _law(item, 30.0e+3, monkeypatch, "numpy")
    cpp = _law(item, 30.0e+3, monkeypatch, "cpp")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = np.radians([10.0, 30.0])
        assert np.array_equal(np.asarray(cpp(g, g)), np.asarray(py(g, g)))
