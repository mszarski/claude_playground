"""Tests for the Bellhop n_beams convergence study (`sonar-k1gh`: `tools/bellhop_nbeams_study.py` and
`docs/benchmarks/bellhop_nbeams_before_after.json`).

Verifies:
1. The committed JSON covers all 10 previously unconverged shipped `eigenray` scenarios sorted worst-first, with complete
   ladder, before (`shipped`) -> after (`converged`) -> `own` arrival-grid and end-to-end `LiveChain` (`engine="cpp"`)
   metrics, and that under D-361 all 35 shipped `eigenray` scenarios set `propagation.paths: own` and all 10 previously
   unconverged scenarios carry their converged `n_beams` (`docs/benchmarks/bellhop_nbeams_before_after.json`).
2. Live execution of `bellhop_nbeams_study.run_one_scene(..., quick=True)` on a fast trial scene (`fjord_static_trial_3row`,
   150 m range, starting at converged `n_beams: 600`) reproduces the schema and consistent target/chain numbers against
   `bellhop.exe` and `paths: own`.
"""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

from gpusonar.config import load_yaml
from gpusonar.sim import bellhop as bh

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import bellhop_nbeams_study as study  # noqa: E402

needs_bellhop = pytest.mark.skipif(bh.find_bellhop() is None, reason="Bellhop not available (GPUSONAR_BELLHOP)")

CONVERGED_NBEAMS = {
    "flank_12km_ocean_front": 8040,
    "ssp_front_testauv_trial_1row": 1172,
    "fjord_testauv_trial_1row": 11200,
    "fjord_static_trial_3row": 600,
    "fjord_static_trial_2row": 42560,
    "ssp_thermocline_static_trial_3row": 5320,
    "flank_env_summer_mud_60m": 20804,
    "flank_env_winter_sand_200m": 18402,
    "flank_ridge_nx2d": 21682,
    "ssp_front_static_trial_2row": 5320,
}


def test_shipped_eigenray_scenarios_use_own_paths_and_converged_nbeams():
    """Owner decision D-361: all 35 shipped `eigenray` scenarios set `propagation.paths == "own"`, and all 10 previously
    unconverged scenes carry their converged `n_beams` from `docs/benchmarks/bellhop_nbeams_before_after.json` for
    `paths: bellhop`."""
    from eigenray_tl_check import eigenray_scenarios

    names = eigenray_scenarios()
    # 67 files state `fidelity: eigenray` (35 at D-361; sonar-umqd's twins and wave 10's scenes since, the last four
    # sonar-pygu's three option twins and sonar-iiql's unmeasured-profile scene); three more inherit it through `base:`
    # (70 in docs/system_summary.json).
    assert len(names) == 67
    for name in names:
        raw = load_yaml(ROOT / "configs" / "scenarios" / f"{name}.yaml")
        prop = raw.get("propagation") or {}
        assert prop.get("paths") == "own", (name, prop)
    assert set(CONVERGED_NBEAMS) == set(study.UNCONVERGED_SCENES)
    committed = {
        r["scenario"]: int(r["converged_beams"])
        for r in json.loads((ROOT / "docs" / "benchmarks" / "bellhop_nbeams_before_after.json").read_text())["scenarios"]
    }
    assert CONVERGED_NBEAMS == committed
    for name, want_beams in CONVERGED_NBEAMS.items():
        raw = load_yaml(ROOT / "configs" / "scenarios" / f"{name}.yaml")
        prop = raw.get("propagation") or {}
        assert prop.get("n_beams") == want_beams, (name, prop)


@pytest.mark.skipif(
    not __import__("os").environ.get("GPUSONAR_NBEAMS_STUDY_UPLOAD"),
    reason="opt-in GPU study capture (set GPUSONAR_NBEAMS_STUDY_UPLOAD=<prefix>)",
)
def test_opt_in_gpu_study_and_parity_upload():
    """Opt-in capture of `docs/own_rays_vs_bellhop.json` (`--engine cpp`) and
    `docs/benchmarks/bellhop_nbeams_before_after.json` (`--backend cuda --engine cpp`) on an L4 GPU job."""
    import os
    from huggingface_hub import HfApi
    import own_rays_vs_bellhop

    prefix = os.environ["GPUSONAR_NBEAMS_STUDY_UPLOAD"].strip("/")
    repo = os.environ.get("GPUSONAR_UPLOAD_REPO", "mszarski/gpusonar-ci")
    only_scenes = os.environ.get("GPUSONAR_NBEAMS_SCENARIOS", "").strip()
    api = HfApi()

    if not only_scenes:
        parity_out = ROOT / "docs" / "own_rays_vs_bellhop.json"
        own_rays_vs_bellhop.main(["--engine", "cpp", "--out", str(parity_out)])
        api.upload_file(
            path_or_fileobj=str(parity_out),
            path_in_repo=f"{prefix}/own_rays_vs_bellhop.json",
            repo_id=repo,
            repo_type="dataset",
        )

    nbeams_out = ROOT / "docs" / "benchmarks" / "bellhop_nbeams_before_after.json"
    if only_scenes and nbeams_out.exists():
        existing = {r["scenario"]: r for r in json.loads(nbeams_out.read_text())["scenarios"]}
        updated = study.main(["--scenarios", only_scenes, "--backend", "cuda", "--engine", "cpp"])
        for rec in updated:
            existing[rec["scenario"]] = rec
        study._write_json(nbeams_out, list(existing.values()), "cuda", "cpp")
    else:
        study.main(["--backend", "cuda", "--engine", "cpp", "--out", str(nbeams_out)])
    api.upload_file(
        path_or_fileobj=str(nbeams_out),
        path_in_repo=f"{prefix}/bellhop_nbeams_before_after.json",
        repo_id=repo,
        repo_type="dataset",
    )


def test_committed_before_after_json_is_complete_and_sorted_worst_first():
    path = ROOT / "docs" / "benchmarks" / "bellhop_nbeams_before_after.json"
    assert path.exists(), "missing docs/benchmarks/bellhop_nbeams_before_after.json"
    doc = json.loads(path.read_text())
    rows = doc["scenarios"]
    assert sorted(r["scenario"] for r in rows) == sorted(study.UNCONVERGED_SCENES)
    # Worst-first ordering check
    severities = [study._severity(r)[0] for r in rows]
    assert severities == sorted(severities, reverse=True), severities
    # fjord_testauv_trial_1row extended past 5600
    fjord_1row = next(r for r in rows if r["scenario"] == "fjord_testauv_trial_1row")
    assert max(rung["beams"] for rung in fjord_1row["ladder"]) > 5600

    for r in rows:
        assert r["converged_beams"] > r["shipped_beams"]
        assert len(r["ladder"]) >= 4
        for variant in ("shipped", "converged", "own"):
            v = r["variants"][variant]
            assert v["grid_seconds"] > 0.0
            assert v["target_incoherent_db"] is not None and v["target_coherent_db"] is not None
            e2e = v["end_to_end"]
            for key in ("pings", "total_detections", "primary_target_detections", "confirmed_tracks_last_ping",
                        "median_target_snr_db", "sim_seconds"):
                assert key in e2e, (r["scenario"], variant, key)
            assert e2e["pings"] == r["pings_configured"]
            assert e2e["sim_seconds"] > 0.0
        for dkey in ("converged_minus_shipped", "own_minus_converged", "own_minus_shipped"):
            d = r["diffs"][dkey]
            for mkey in ("target_incoherent_db", "target_coherent_db", "grid_median_db", "grid_p90_db"):
                assert d[mkey] is not None, (r["scenario"], dkey, mkey)


@needs_bellhop
def test_study_tool_runs_quick_end_to_end_on_short_range_scene(tmp_path):
    out_json = tmp_path / "quick.json"
    rows = study.main([
        "--scenarios", "fjord_static_trial_3row",
        "--backend", "host",
        "--engine", "cpp",
        "--pings", "1",
        "--quick",
        "--out", str(out_json),
    ])
    assert len(rows) == 1 and out_json.exists()
    rec = rows[0]
    assert rec["scenario"] == "fjord_static_trial_3row"
    assert rec["shipped_beams"] == 600 and rec["converged_beams"] == 600 and rec["is_converged"] is True
    for variant in ("shipped", "converged", "own"):
        e2e = rec["variants"][variant]["end_to_end"]
        assert e2e["pings"] == 1
        assert e2e["primary_target_detections"] == 1
        assert e2e["median_target_snr_db"] > 20.0
        assert abs(e2e["median_bearing_error_deg"]) < 1.0
