"""sonar-5scv / D-360: per-scale false-alarm budgets (`cfar.cell_false_alarms_per_ping`, `cfar.hull_false_alarms_per_ping`),
promoted to `buildspec.LONG_RANGE_CFAR` (`cal_s350e7` + `tail_span_m: 60.0`), and POP-3 false-alarm / margin preservation checks.

Long-range configuration (`buildspec.LONG_RANGE_CFAR`) sets `hull_span_m: 100.0, hull_highlights: 5, noise_model: map,
false_alarms_per_ping: 3.5e-5, cell_false_alarms_per_ping: 5.0e-6, hull_false_alarms_per_ping: 2.0e-6, tail_span_m: 60.0`.
When `cell_false_alarms_per_ping` and/or `hull_false_alarms_per_ping` are given under `cell_statistic: multiscale`, those scales
take their stated budgets independently rather than splitting `false_alarms_per_ping`, decoupling extended-scale false-alarm
calibration from the point-echo `sample` threshold and link-budget planning margin (`buildspec.detection`).
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

import gpusonar as gs
from gpusonar import buildspec as bs, live
from gpusonar.config import config_dir, load_scenario_config, load_yaml
from gpusonar.sonar import SonarModel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

core = gs.core

D349_CFAR = {
    "hull_span_m": 100.0,
    "hull_highlights": 5,
    "noise_model": "map",
    "false_alarms_per_ping": 2.0e-4,
}


@pytest.fixture(scope="module")
def deep_template():
    sonar = bs.names(bs.load("popoto_face_3x32"))["sonar"]
    overrides = load_scenario_config("popoto_12km_deep_sea_state_5", expand=False)["sonar_overrides"]
    return SonarModel.load(sonar, overrides).make_record(core.Pose(), environment={"sound_speed": 1500.0})


def test_shipped_long_range_and_non_long_range_defaults_are_untouched():
    """D-360 (`cal_s350e7` + `tail_span_m: 60.0`) is the shipped long-range default; FLS, SAS, static and test-AUV deployments remain untouched."""
    assert bs.LONG_RANGE_CFAR == {
        "hull_span_m": 100.0,
        "hull_highlights": 5,
        "noise_model": "map",
        "false_alarms_per_ping": 3.5e-5,
        "cell_false_alarms_per_ping": 5.0e-6,
        "hull_false_alarms_per_ping": 2.0e-6,
        "tail_span_m": 60.0,
    }
    assert live.DEFAULTS["cfar"]["cell_false_alarms_per_ping"] is None
    assert live.DEFAULTS["cfar"]["hull_false_alarms_per_ping"] is None

    # Short-range / FLS / static deployments carry neither key and keep their defaults.
    for name in ("popoto_static_2row", "popoto_test_auv_1row", "fls_auv"):
        p = config_dir() / "deploy" / f"{name}.yaml"
        if p.exists():
            d = load_yaml(p)
            cfar = (d.get("chain") or {}).get("cfar") or {}
            assert "cell_false_alarms_per_ping" not in cfar
            assert "hull_false_alarms_per_ping" not in cfar


def test_per_scale_budgets_conserve_each_budget_and_leave_unset_plans_identical(deep_template):
    """Unset: bit-for-bit identical to D-349. Set (including deployed D-360): each scale's tests * pfa equals its own budget,
    `tail_span_m: 60.0` shifts no threshold (`0.000000 dB`), and disabling `hull_span_m` when `hull_false_alarms_per_ping`
    is given leaves the sample and cell thresholds unchanged."""
    base_cfg = {
        "bearings_deg": [-60.0, 60.0, 0.5],
        "elevation": {},
        "cfar": dict(D349_CFAR),
    }
    p_d349 = live.detector_plan(deep_template, base_cfg, rows=3, noise_looks=4.56)
    assert p_d349.get("cell_false_alarms_per_ping") is None
    assert p_d349.get("hull_false_alarms_per_ping") is None

    # Deployed D-360 (`cal_s350e7` + `tail_span_m: 60.0`) has exact 0.000000 dB threshold shift vs `tail_span_m: 0.0`.
    p_d360 = live.detector_plan(deep_template, dict(base_cfg, cfar=dict(bs.LONG_RANGE_CFAR)), rows=3, noise_looks=4.56)
    p_cal = live.detector_plan(deep_template, dict(base_cfg, cfar=dict(bs.LONG_RANGE_CFAR, tail_span_m=0.0)), rows=3, noise_looks=4.56)
    assert p_d360["scales"] == p_cal["scales"] and p_d360["hull"] == p_cal["hull"]
    assert p_d360["scales"][0]["tests"] * p_d360["scales"][0]["pfa"] == pytest.approx(3.5e-5, rel=1e-9)
    assert p_d360["scales"][1]["tests"] * p_d360["scales"][1]["pfa"] == pytest.approx(5.0e-6, rel=1e-9)
    assert p_d360["hull"]["tests"] * p_d360["hull"]["pfa"] == pytest.approx(2.0e-6, rel=1e-9)

    # Hull given its own budget: sample and cell_mean split false_alarms_per_ping / 2, unaffected by hull_span_m.
    hull_sep_cfg = copy.deepcopy(base_cfg)
    hull_sep_cfg["cfar"]["hull_false_alarms_per_ping"] = 2.0e-6
    p_hsep = live.detector_plan(deep_template, hull_sep_cfg, rows=3, noise_looks=4.56)
    assert p_hsep["hull_false_alarms_per_ping"] == pytest.approx(2.0e-6)
    assert p_hsep["hull"]["tests"] * p_hsep["hull"]["pfa"] == pytest.approx(2.0e-6, rel=1e-9)
    assert p_hsep["scales"][0]["tests"] * p_hsep["scales"][0]["pfa"] == pytest.approx(1.0e-4, rel=1e-9)
    assert p_hsep["scales"][1]["tests"] * p_hsep["scales"][1]["pfa"] == pytest.approx(1.0e-4, rel=1e-9)
    assert p_hsep["hull"]["factor"] > p_d349["hull"]["factor"]

    nohull_sep_cfg = copy.deepcopy(hull_sep_cfg)
    nohull_sep_cfg["cfar"]["hull_span_m"] = 0.0
    p_nhsep = live.detector_plan(deep_template, nohull_sep_cfg, rows=3, noise_looks=4.56)
    assert p_nhsep["scales"][0]["factor"] == pytest.approx(p_hsep["scales"][0]["factor"], rel=1e-12)
    assert p_nhsep["scales"][1]["factor"] == pytest.approx(p_hsep["scales"][1]["factor"], rel=1e-12)

    # Both cell and hull given their own budgets: false_alarms_per_ping is the sample test's exact budget.
    all_sep_cfg = copy.deepcopy(base_cfg)
    all_sep_cfg["cfar"].update(
        false_alarms_per_ping=2.0e-4 / 3.0,
        cell_false_alarms_per_ping=5.0e-6,
        hull_false_alarms_per_ping=2.0e-6,
    )
    p_all = live.detector_plan(deep_template, all_sep_cfg, rows=3, noise_looks=4.56)
    assert p_all["scales"][0]["factor"] == pytest.approx(p_d349["scales"][0]["factor"], rel=1e-12)
    assert p_all["scales"][1]["tests"] * p_all["scales"][1]["pfa"] == pytest.approx(5.0e-6, rel=1e-9)
    assert p_all["hull"]["tests"] * p_all["hull"]["pfa"] == pytest.approx(2.0e-6, rel=1e-9)
    assert p_all["scales"][1]["factor"] > p_d349["scales"][1]["factor"]
    assert p_all["hull"]["factor"] > p_d349["hull"]["factor"]


def test_three_row_planning_threshold_preserves_margin_when_cell_and_hull_are_tightened():
    """On popoto_face_3x32 and popoto_face_3x32_ss5, tightening cell_false_alarms_per_ping and hull_false_alarms_per_ping
    alone costs 0.000 dB on the 3-row point-echo planning threshold (`buildspec.detection`), disabling `hull_span_m` on
    deployed D-360 moves the planning threshold by 0.000000 dB, and raising the sample budget above D-349's 6.67e-5 share
    recovers point-echo planning margin directly."""
    for bname in ("popoto_face_3x32", "popoto_face_3x32_ss5"):
        spec_d360 = bs.load(bname)
        th_d360 = bs.detection(bs.derive(spec_d360))["threshold_db"]

        spec_no_tail = copy.deepcopy(spec_d360)
        spec_no_tail.setdefault("operation", {})["chain"] = {"cfar": {"tail_span_m": 0.0}}
        assert bs.detection(bs.derive(spec_no_tail))["threshold_db"] == pytest.approx(th_d360, abs=1e-12)

        spec_no_hull = copy.deepcopy(spec_d360)
        spec_no_hull.setdefault("operation", {})["chain"] = {"cfar": {"hull_span_m": 0.0}}
        assert bs.detection(bs.derive(spec_no_hull))["threshold_db"] == pytest.approx(th_d360, abs=1e-12)

        spec_d349 = copy.deepcopy(spec_d360)
        spec_d349.setdefault("operation", {})["chain"] = {
            "cfar": {
                "false_alarms_per_ping": 2.0e-4,
                "cell_false_alarms_per_ping": None,
                "hull_false_alarms_per_ping": None,
                "tail_span_m": 0.0,
            }
        }
        th_d349 = bs.detection(bs.derive(spec_d349))["threshold_db"]

        spec_cal = copy.deepcopy(spec_d360)
        spec_cal.setdefault("operation", {})["chain"] = {
            "cfar": {
                "false_alarms_per_ping": 2.0e-4 / 3.0,
                "cell_false_alarms_per_ping": 5.0e-6,
                "hull_false_alarms_per_ping": 2.0e-6,
            }
        }
        th_cal = bs.detection(bs.derive(spec_cal))["threshold_db"]
        assert th_cal == pytest.approx(th_d349, abs=1e-4)

        spec_rec = copy.deepcopy(spec_d360)
        spec_rec.setdefault("operation", {})["chain"] = {
            "cfar": {
                "false_alarms_per_ping": 1.5e-4,
                "cell_false_alarms_per_ping": 5.0e-6,
                "hull_false_alarms_per_ping": 2.0e-6,
            }
        }
        th_rec = bs.detection(bs.derive(spec_rec))["threshold_db"]
        assert th_d349 - th_rec > 0.135


def test_detector_search_factor_chain_budget_sums_active_per_scale_budgets():
    import detector_search_factor as dsf

    assert dsf.chain_budget({"cfar": {"false_alarms_per_ping": 2.0e-4, "hull_span_m": 100.0}}) == pytest.approx(2.0e-4)
    assert dsf.chain_budget(
        {
            "cfar": {
                "false_alarms_per_ping": 6.667e-5,
                "cell_false_alarms_per_ping": 5.0e-6,
                "hull_false_alarms_per_ping": 2.0e-6,
                "hull_span_m": 100.0,
            }
        }
    ) == pytest.approx(7.367e-5)
    assert dsf.chain_budget(
        {
            "cfar": {
                "false_alarms_per_ping": 6.667e-5,
                "cell_false_alarms_per_ping": 5.0e-6,
                "hull_false_alarms_per_ping": 2.0e-6,
                "hull_span_m": 0.0,
            }
        }
    ) == pytest.approx(7.167e-5)


def test_committed_5scv_measurements_and_proof_hold_pop3_and_preserve_margin():
    """Pins the committed sonar-5scv deep-site 10,000-ping proof, 5-seed 12 km acceptance, and trade-study margins."""
    import json

    fa_dir = ROOT / "docs" / "tasks" / "falsealarm_5scv"
    ts_m = json.loads((fa_dir / "trade_study_margins.json").read_text())
    d12 = json.loads((fa_dir / "deep12_5seed.json").read_text())

    # 1. Trade-study margins: cal_s333e6 recovers all 10 D-349 cells; cal_s667e7 loses 0; cal_s350e7 saves half of b5e5's loss
    # and keeps deep SS5 3x96|2k|1s|200dB large_submerged held (+0.095 dB vs -0.018 dB at b5e5).
    flips = ts_m["flips_summary_vs_d349"]
    assert flips["cal_s333e6"]["d349_10_cells_recovered"] == 10
    assert flips["cal_s333e6"]["main_lost"] == 0
    assert flips["cal_s150e6"]["d349_10_cells_recovered"] == 5
    assert flips["cal_s150e6"]["main_lost"] == 0
    assert flips["cal_s667e7"]["main_lost"] == 0
    assert flips["cal_s667e7"]["credit_lost"] == 0
    assert flips["cal_s350e7"]["main_lost"] == 4
    assert flips["b5e5"]["main_lost"] == 8
    deep_guard = next(c for c in ts_m["d349_key_cells"] if c["section"] == "grid:deep_ss5_guard")
    assert deep_guard["held"]["cal_s350e7"] is True
    assert deep_guard["held"]["b5e5"] is False

    # 2. Five-seed (61..65) 12 km acceptance: nohull fails 3 of 5 seeds on SS5; cal_s350e7 holds all 5 seeds on both builds
    # with 30/30 & 30/30 hulls on SS3 and 29/30 & 28/30 hulls on SS5, and Python == C++ within 1e-5 dB.
    assert d12["popoto_face_3x32_ss5"]["nohull"]["failed_seeds"] == [62, 63, 64]
    for bname in ("popoto_face_3x32", "popoto_face_3x32_ss5"):
        assert d12[bname]["cal_s350e7"]["failed_seeds"] == []
        assert d12[bname]["cal_s350e7"]["false_detections_bg"] == 0
    assert d12["popoto_face_3x32"]["cal_s350e7"]["targets"]["closing"]["hits"] == 30
    assert d12["popoto_face_3x32"]["cal_s350e7"]["targets"]["oblique"]["hits"] == 30
    assert d12["popoto_face_3x32_ss5"]["cal_s350e7"]["targets"]["closing"]["hits"] == 29
    assert d12["popoto_face_3x32_ss5"]["cal_s350e7"]["targets"]["oblique"]["hits"] == 28
    assert d12["popoto_face_3x32"]["cal_s350e7"]["python_cpp_max_margin_diff_db"] < 1.0e-5

    # 3. 10,000-ping deep-site proof (pooled from disjoint 5,000-ping parts on D-349's exact seeds).
    import detector_search_factor as dsf

    p_base = dsf.pool(
        [
            json.loads((fa_dir / "base_a.json").read_text()),
            json.loads((fa_dir / "base_b.json").read_text()),
        ]
    )
    committed_base = json.loads((fa_dir / "pooled_base.json").read_text())
    assert p_base == committed_base
    b_res = committed_base["popoto_face_3x32"]
    assert b_res["pings"] == 10000
    assert b_res["found"] == 9  # matches D-349 exactly on the same seeds
    assert b_res["variants"]["b1e4"]["proof"]["shows_requirement_95"] is False
    assert b_res["variants"]["cal_s350e7"]["found"] == 4
    assert b_res["variants"]["cal_s350e7"]["proof"]["shows_requirement_95"] is True
    assert b_res["variants"]["cal_s350e7"]["proof"]["rate_upper_95_one_sided"] <= 1.0e-3

    p_alt = dsf.pool(
        [
            json.loads((fa_dir / "alt_a.json").read_text()),
            json.loads((fa_dir / "alt_b.json").read_text()),
        ]
    )
    committed_alt = json.loads((fa_dir / "pooled_alt.json").read_text())
    assert p_alt == committed_alt
    a_res = committed_alt["popoto_face_3x32_ss5"]
    assert a_res["pings"] == 10000
    assert a_res["found"] == 6  # matches D-349 exactly on the same seeds
    assert a_res["variants"]["cal_s150e6"]["proof"]["shows_requirement_95"] is True
    assert a_res["variants"]["cal_s667e7"]["proof"]["shows_requirement_95"] is True
    assert a_res["variants"]["cal_s350e7"]["found"] == 3
    assert a_res["variants"]["cal_s350e7"]["proof"]["shows_requirement_95"] is True
    assert a_res["variants"]["cal_s350e7"]["proof"]["rate_upper_95_one_sided"] <= 1.0e-3

