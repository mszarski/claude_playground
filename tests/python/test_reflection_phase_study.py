"""Tests for D-272 (`M-1` reflection phase convention fix and `tools/reflection_phase_study.py`)."""

import importlib.util
import pathlib

import numpy as np
import pytest

import gpusonar as gs
from gpusonar.sim import ImageSourceProvider, SedimentProvider, bottom, make_provider, rayleigh_reflection

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load_tool():
    spec = importlib.util.spec_from_file_location(
        "reflection_phase_study", ROOT / "tools" / "reflection_phase_study.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_reflection_phase_matches_exact_pekeris_modes_and_cpp_parity(tmp_path):
    mod = _load_tool()
    sand = mod.compare_reflection_curve("medium_sand")
    assert sand["critical_grazing_deg"] > 20.0
    assert sand["max_abs_modulus_diff"] < 1e-15
    assert sand["subcritical_max_phase_diff_deg"] > 90.0
    # Default exp(+i omega t) has positive sub-critical phase advance (+Phi); legacy_d36 has -Phi.
    assert sand["sample_default_phase_deg"][0] > 20.0
    assert sand["sample_legacy_phase_deg"][0] == pytest.approx(-sand["sample_default_phase_deg"][0])

    # Exact 3-D Pekeris Helmholtz normal-mode solver (independent of exp(+-i omega t)):
    pk = mod.pekeris_normal_mode_crosscheck(1000.0)
    assert pk["default_exp_plus_iwt_median_err_db"] < 0.75
    assert pk["legacy_d36_median_err_db"] > 3.5
    assert pk["default_exp_plus_iwt_rms_err_db"] * 3.0 < pk["legacy_d36_rms_err_db"]

    # C++ sim, C++ live, and Python all agree bit-for-bit on fluid and elastic bottoms in both modes.
    for name in ("medium_sand", "rock"):
        hs = bottom.halfspace(name, 1500.0)
        g = np.radians([3.0, 10.0, 22.0, 50.0, 85.0])
        py_def = rayleigh_reflection(g, 1500.0, **hs)
        py_leg = rayleigh_reflection(g, 1500.0, **hs, convention="legacy_d36")
        cpp_def = gs.core.sim_rayleigh_reflection(g, 1500.0, **hs)
        cpp_leg = gs.core.sim_rayleigh_reflection(g, 1500.0, **hs, legacy_phase=True)
        np.testing.assert_allclose(cpp_def, py_def, rtol=0, atol=1e-14)
        np.testing.assert_allclose(cpp_leg, py_leg, rtol=0, atol=1e-14)
        np.testing.assert_allclose(cpp_def, np.conj(cpp_leg), rtol=0, atol=0)
        np.testing.assert_allclose(py_def, np.conj(py_leg), rtol=0, atol=0)
        for gi, want in zip(g, py_def):
            live_val = gs.core.live_rayleigh_reflection(
                float(gi), 1500.0, hs["speed"], hs["density"], hs["attenuation"],
                hs.get("shear_speed", 0.0), hs.get("shear_attenuation", 0.0),
            )
            assert live_val == pytest.approx(complex(want), abs=1e-14)

    # Providers honour reflection_phase='legacy_d36' across numpy and cpp engines, and refuse unknown names.
    pts = np.array([[800.0, 0.0, 60.0], [1500.0, 100.0, 40.0]])
    src = np.array([0.0, 0.0, 30.0])
    for mode in ("exp_plus_iwt", "legacy_d36"):
        e_np = ImageSourceProvider(1500.0, 0.0, 100.0, bottom={"sediment": "medium_sand"}, max_order=4,
                                   engine="numpy", reflection_phase=mode).eigenrays(src, pts)
        e_cpp = ImageSourceProvider(1500.0, 0.0, 100.0, bottom={"sediment": "medium_sand"}, max_order=4,
                                    engine="cpp", reflection_phase=mode).eigenrays(src, pts)
        np.testing.assert_allclose(e_cpp.amplitude, e_np.amplitude, rtol=1e-13, atol=1e-15)
        s_np = SedimentProvider(1500.0, None, 0.0, penetration="fluid", bottom={"sediment": "medium_sand"},
                                frequency=20e3, engine="numpy", reflection_phase=mode).eigenrays([0.0, 0.0, -2.0], [[0.5, 0.0, 0.3]])
        s_cpp = SedimentProvider(1500.0, None, 0.0, penetration="fluid", bottom={"sediment": "medium_sand"},
                                 frequency=20e3, engine="cpp", reflection_phase=mode).eigenrays([0.0, 0.0, -2.0], [[0.5, 0.0, 0.3]])
        np.testing.assert_allclose(s_cpp.amplitude, s_np.amplitude, rtol=1e-13, atol=1e-15)
    with pytest.raises(ValueError, match="reflection_phase"):
        make_provider("image_source", 1500.0, {"bottom_z": 100.0, "bottom": {"sediment": "medium_sand"}, "reflection_phase": "wrong"})

    out_json = tmp_path / "study.json"
    assert mod.main(["--json", str(out_json)]) == 0
    assert out_json.exists()
