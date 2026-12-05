"""The own eigenray tracer (`paths: own`, sim/own_rays.py) against Bellhop, the program it may replace (sonar-1b94).

A permanent test (the owner, 2026-12-04: "Keep bellhop support though, for credibility"). Bellhop is run as a separate
program (GPL-3), never read; it skips without one (GPUSONAR_BELLHOP, or the CMake build's built-in program) and
fails then under GPUSONAR_REQUIRE_ORACLES=1. The per-scene table is tools/own_rays_vs_bellhop.py's
(docs/own_rays_vs_bellhop.json); its whole run over the 34 scenes is opt-in here (GPUSONAR_OWN_RAYS_ALL=1, about an
hour on one core) and the committed table is checked for completeness without it."""

from __future__ import annotations

import json
import os
import pathlib
import sys

import numpy as np
import pytest

from gpusonar.sim import bellhop as bh
from gpusonar.sim import own_rays as orr

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

needs_bellhop = pytest.mark.skipif(bh.find_bellhop() is None, reason="Bellhop not available (GPUSONAR_BELLHOP)")


def _cases():
    return {
        "isovelocity": bh.OceanEnvironment(depth=100.0, sound_speed=1500.0, bottom_speed=1700.0, bottom_density=1.8,
                                           bottom_attenuation=0.5),
        "two_layer": bh.OceanEnvironment(depth=100.0, ssp_depth=[0.0, 30.0, 100.0], ssp_speed=[1510.0, 1505.0, 1490.0],
                                         bottom_speed=1700.0, bottom_density=1.8, bottom_attenuation=0.5),
        "slope": bh.OceanEnvironment(depth=150.0, ssp_depth=[0.0, 30.0, 150.0], ssp_speed=[1510.0, 1505.0, 1490.0],
                                     bottom_speed=1650.0, bottom_density=1.8, bottom_attenuation=0.5,
                                     bathymetry=[[0.0, 100.0], [2000.0, 150.0], [4000.0, 80.0]]),
        "range_dependent": bh.OceanEnvironment(depth=120.0, ssp_depth=[0.0, 40.0, 120.0], ssp_range=[0.0, 2000.0, 4000.0],
                                               ssp_speed_by_range=[[1512.0, 1500.0, 1494.0], [1506.0, 1501.0, 1494.0],
                                                                   [1500.0, 1499.0, 1496.0]],
                                               bottom_speed=1700.0, bottom_density=1.9, bottom_attenuation=0.4),
    }


# Bounds (measured, ours, 2 kHz, source 30 m, 10 receiver depths x 20 ranges to 4 km, the default fan; recorded in
# docs/RESULTS.md "The own eigenray tracer against Bellhop"): set at about 1.5 times the worst case measured.
BOUNDS = {"tl_incoherent_db_median": 0.4, "tl_incoherent_db_p90_abs": 2.0, "delay_s_p50": 2e-6, "level_db_p50": 0.3,
          "phase_deg_p50": 2.0, "matched_share": 0.85}


@needs_bellhop
@pytest.mark.parametrize("case", sorted(_cases()))
def test_canonical_waters_against_bellhop(case):
    from own_rays_vs_bellhop import compare_arrivals
    env = _cases()[case]
    rd, rr = np.arange(5.0, 100.0, 10.0), np.arange(200.0, 4001.0, 200.0)
    a_bh = bh.run_bellhop(env, 2000.0, 30.0, rd, rr, executable=bh.find_bellhop())
    a_own = orr.arrivals(env, 2000.0, 30.0, rd, rr)
    wet = rd[:, None] < (env.depth_at(rr)[None, :] - 10.0)
    m = compare_arrivals(a_own, a_bh, wet)
    print(case, json.dumps(m))
    assert abs(m["tl_incoherent_db_median"]) < BOUNDS["tl_incoherent_db_median"], m
    assert m["tl_incoherent_db_p90_abs"] < BOUNDS["tl_incoherent_db_p90_abs"], m
    assert m["delay_s_p50"] < BOUNDS["delay_s_p50"] and m["level_db_p50"] < BOUNDS["level_db_p50"], m
    assert m["phase_deg_p50"] < BOUNDS["phase_deg_p50"] and m["matched_share"] > BOUNDS["matched_share"], m


def test_the_committed_table_covers_every_eigenray_scene():
    """docs/own_rays_vs_bellhop.json holds a row for each scenario at the `eigenray` tier (a refusal is a row with its
    error), worst first, and every row that ran names its numbers."""
    from eigenray_tl_check import eigenray_scenarios
    doc = json.loads((ROOT / "docs" / "own_rays_vs_bellhop.json").read_text())
    rows = doc["scenarios"]
    assert sorted(r["scenario"] for r in rows) == sorted(eigenray_scenarios())
    ran = [r for r in rows if "error" not in r]
    worst = [abs(r["target_coherent_db_own_minus_bellhop"]) for r in ran]
    assert worst == sorted(worst, reverse=True)
    for r in ran:
        for key in ("target_incoherent_db_own_minus_bellhop", "tl_incoherent_db_median", "seconds_bellhop", "seconds_own"):
            assert r.get(key) is not None, (r["scenario"], key)


@needs_bellhop
@pytest.mark.skipif(os.environ.get("GPUSONAR_OWN_RAYS_ALL", "") in ("", "0"),
                    reason="the whole harness over the 34 eigenray scenes takes about an hour on a core: GPUSONAR_OWN_RAYS_ALL=1")
def test_the_harness_reproduces_the_committed_table():
    from own_rays_vs_bellhop import main
    doc = json.loads((ROOT / "docs" / "own_rays_vs_bellhop.json").read_text())
    committed = {r["scenario"]: r for r in doc["scenarios"]}
    for rec in main(["--engine", "numpy"]):
        old = committed[rec["scenario"]]
        if "error" in old or "error" in rec:
            assert ("error" in old) == ("error" in rec), rec
            continue
        assert abs(rec["target_incoherent_db_own_minus_bellhop"] - old["target_incoherent_db_own_minus_bellhop"]) < 0.05, rec
