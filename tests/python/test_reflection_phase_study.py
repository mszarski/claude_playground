"""Tests for `tools/reflection_phase_study.py` (M-1 convention diagnostic; read-only)."""

import importlib.util
import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load_tool():
    spec = importlib.util.spec_from_file_location(
        "reflection_phase_study", ROOT / "tools" / "reflection_phase_study.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_reflection_phase_study_quantifies_subcritical_conjugation_and_preserves_modulus(tmp_path):
    mod = _load_tool()
    sand = mod.compare_reflection_curve("medium_sand")
    assert sand["critical_grazing_deg"] > 20.0
    assert sand["max_abs_modulus_diff"] < 1e-15
    assert sand["subcritical_max_phase_diff_deg"] > 90.0
    # Sub-critical shipped phase is negative (exp(-i omega t)); conjugated into exp(+i omega t) is positive.
    assert sand["sample_shipped_phase_deg"][0] < -20.0
    assert sand["sample_conjugated_phase_deg"][0] == pytest.approx(-sand["sample_shipped_phase_deg"][0])

    silt = mod.compare_reflection_curve("fine_silt")
    assert silt["critical_grazing_deg"] == 0.0
    assert silt["max_abs_modulus_diff"] < 1e-15
    assert abs(silt["sample_shipped_phase_deg"][-1]) < 5.0

    out_json = tmp_path / "study.json"
    assert mod.main(["--json", str(out_json)]) == 0
    assert out_json.exists()
    ch = mod.compare_channel_tl(100.0, 30.0, 98.0, "medium_sand", 5000.0)
    assert np.isfinite(ch["rms_tl_diff_db"]) and ch["max_abs_tl_diff_db"] > 0.5
