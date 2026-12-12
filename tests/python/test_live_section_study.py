"""Keep wider matching diagnostics separate from the primary score."""
import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools"))
    module = importlib.import_module("live_section_study")
    monkeypatch.setattr(module, "array_frame", lambda _: (np.zeros(3), *np.eye(3)))
    return module


@pytest.mark.parametrize("distance,primary,wide", [(60, True, True), (90, False, True),
                                                   (120, False, True), (121, False, False)])
def test_secondary_radius_does_not_change_primary(study, distance, primary, wide):
    truth = {"centre": (np.zeros(3), np.zeros(3))}
    report = {"detections": [{"range_m": distance, "bearing_deg": 0}]}
    result = study.score(report, None, truth, 0, 60, diagnostic_gate=120)
    diagnostic = result.pop("diagnostic")
    assert result == study.score(report, None, truth, 0, 60)
    assert bool(result["matches"]) == primary
    assert diagnostic["gate_m"] == 120
    assert bool(diagnostic["matches"]) == wide
    assert diagnostic["nearest_xy_m"] == {"centre": distance}


def test_secondary_radius_counts_a_detection_only_once(study):
    truth = {key: (np.zeros(3), np.zeros(3)) for key in ("a", "b")}
    for detections in ([], [{"range_m": 90, "bearing_deg": 0}]):
        result = study.score({"detections": detections}, None, truth, 0, 60, diagnostic_gate=120)
        assert result["missed"] == ["a", "b"]
        assert len(result["diagnostic"]["matches"]) == len(detections)
        if not detections:
            assert result["diagnostic"]["nearest_xy_m"] == {"a": None, "b": None}


def test_study_reports_no_bed_even_when_the_section_is_consistent(study):
    det = dict(range_m=100, bearing_deg=0, environment_section="record",
               environment_check="consistent", range_mapping="flat_no_bed")
    row = study.score({"detections": [det]}, None, {"a": (np.zeros(3), np.zeros(3))}, 0, 60)
    assert row["checks"] == ["consistent"]
    assert row["range_mapping"] == ["flat_no_bed"]


def test_shipped_study_scenes_supply_depth(study):
    names = set(study.candidates())
    assert {"flank_12km_ocean_front", "flank_12km_ocean_front_wind"} <= names
    for name in names:
        env = study.load_scenario_config(name)["environment"]
        assert env.get("water_depth", 0) > 0, name
