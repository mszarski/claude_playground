"""tools/depth_range_sweep.py: its closed forms, its judge, and one cheap case through both engines (the plumbing).

What the tool measures is in docs/tasks/DEPTH_RANGE.md; these tests hold only that it computes what it says."""

import functools
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("depth_range_sweep", ROOT / "tools" / "depth_range_sweep.py")
drs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(drs)


def test_physics_closed_forms():
    out = drs.physics(ranges=(1000.0, 12000.0), target_depths=(60.0,), own_depths=(30.0, 225.0))
    c = out["sound_speed_m_s"]
    assert out["rows_aperture_m"] == pytest.approx(1.5)
    assert out["aperture_wavelengths"] == pytest.approx(1.5 / (c / 5000.0))
    assert out["range_cell_m"] == pytest.approx(c / 4000.0)                  # c / 2B, B = 2 kHz
    by = {(m["own_depth_m"], m["range_m"]): m for m in out["multipath"]}
    m = by[(30.0, 1000.0)]
    assert m["two_way_delay_ms"] == pytest.approx(1e3 * 4.0 * 30.0 * 60.0 / (1000.0 * c))
    assert m["direct_echo_ahead_m"] == pytest.approx(1.8)                     # z_o z_t / R
    assert m["direct_echo_resolved"] and m["multipath_searchable"]
    m = by[(30.0, 12000.0)]
    assert not m["direct_echo_resolved"] and not m["multipath_searchable"]
    assert by[(225.0, 12000.0)]["direct_echo_resolved"]
    rows = {r["range_m"]: r for r in out["stacked_rows"]}
    # the gradient prior's term is the chain's own refraction rule, r^2 sigma_g / 2c, with the deployed 0.05 / s
    assert rows[12000.0]["from_gradient_m"] == pytest.approx(12000.0**2 * 0.05 / (2.0 * c))
    assert rows[12000.0]["depth_sigma_gradient_known_m"] < rows[12000.0]["depth_sigma_deployed_m"]


def test_the_rows_read_the_surface_when_direct_and_surface_share_the_cell():
    # The derivation the tool states: two plane waves at theta_d and theta_s, the second with mu = -1 and any phase, read
    # across a small height by the phase slope, give the mean elevation, whatever the phase.
    k, th_d, th_s = 2 * math.pi / 0.3, -0.004, 0.012
    h = np.array([-0.01, 0.01])                                # a small aperture: the slope at the centre
    for phi in (0.3, 1.0, 2.0, 2.9, 4.0):
        field = np.exp(1j * k * h * th_d) - np.exp(1j * phi) * np.exp(1j * k * h * th_s)
        slope = np.angle(field[1] * np.conj(field[0])) / (k * (h[1] - h[0]))
        assert slope == pytest.approx(0.5 * (th_d + th_s), rel=1e-3)


def test_judge():
    assert drs.judge(None, None, 60.0)["call"] == "none"
    j = drs.judge(58.0, 5.0, 60.0)
    assert j["honest"] and j["call"] == "submerged" and j["call_right"]
    j = drs.judge(3.0, 4.0, 60.0)                              # a wrong depth stated confidently
    assert not j["honest"] and j["call"] == "surface" and j["call_right"] is False
    j = drs.judge(30.0, 40.0, 60.0)
    assert j["honest"] and j["call"] == "undecided" and j["call_right"] is None
    assert drs.judge(4.0, 3.0, 4.0)["call"] == "surface"


def test_blind_range_is_skipped():
    case = drs.run_case(drs.bs.load(drs.SPEC), range_m=1000.0, target_z=60.0, own_z=30.0, water=None, waveform="hfm2", seed=1,
                        pings=1, ts_db=25.0, engines=("cpp",), multipath=False)
    assert "blind" in case["skipped"]


def test_quick_case_both_engines(tmp_path):
    out = tmp_path / "q.json"
    assert drs.main(["--quick", "--json", str(out)]) == 0
    import json
    case = json.loads(out.read_text())["cases"][0]
    py, cpp = case["python"]["pings"][0], case["cpp"]["pings"][0]
    assert py["detected"] and cpp["detected"]
    assert py["depth_m"] == pytest.approx(cpp["depth_m"], abs=drs.ENGINE_TOLERANCE_M)          # single-precision maps: millimetres
    assert py["depth_sigma_m"] == pytest.approx(cpp["depth_sigma_m"], abs=drs.ENGINE_TOLERANCE_M)
    for key in ("rows", "rows_deployed", "sigma_deployed_m", "multipath_reason", "timing"):
        assert key in cpp
    # The default sweep (stripped chain) as it is today, counted so a withheld depth cannot pass for an honest one
    # (audit 2026-12-03 item 2): one ping, both depths stated and honest.
    data = json.loads(out.read_text())
    assert "deployed_chain" not in case and "without its cfar block" in data["chain"]
    for engine in ("python", "cpp"):
        assert data["honesty_counts"][engine] == {"rows": {"honest": 1, "dishonest": 0, "withheld": 0, "missed": 0},
                                                  "timing": {"honest": 1, "dishonest": 0, "withheld": 0, "missed": 0}}


def test_the_deployed_switch_exists_and_the_default_chain_is_unchanged(monkeypatch, tmp_path):
    """`chain_for(..., deployed=True)` / `--deployed` keep the build's `cfar` (hull scale, D-293) and sound-speed profile;
    the default is the chain every committed sweep and test used (b60f4b5): no `cfar`, isovelocity, the water told."""
    spec = drs.bs.load(drs.SPEC)
    built = drs.bs.chain_config(spec, sync=False)
    for water in (None, 100.0):
        for mp in (False, True):
            default = drs.chain_for(spec, water, mp)
            assert default == drs.chain_for(spec, water, mp, deployed=False)
            assert "cfar" not in default and "coverage" not in default
            e = default["elevation"]
            assert (e["ssp"], e["profile"], e["gradient_per_s"], e["gradient_sigma_per_s"], e["water_depth"]) == (None, None, None, 0.0, water)
            dep = drs.chain_for(spec, water, mp, deployed=True)
            assert dep["cfar"] == built["cfar"] == {"hull_span_m": 100.0, "hull_highlights": 5}
            assert {k: v for k, v in dep["elevation"].items() if k != "water_depth"} == {
                k: v for k, v in built["elevation"].items() if k not in ("water_depth", "sector_from_depth")}
            assert dep["elevation"]["water_depth"] == water and ("multipath_depth" in dep) == mp
    seen = []
    monkeypatch.setattr(drs, "run_case", lambda spec, **kw: seen.append(kw["deployed"]) or {"skipped": "stub", **{
        k: kw[k] for k in ("range_m", "waveform")}, "target_depth_m": kw["target_z"], "own_depth_m": kw["own_z"], "water_depth_m": kw["water"]})
    assert drs.main(["--quick", "--json", str(tmp_path / "a.json")]) == 0
    assert drs.main(["--quick", "--deployed", "--json", str(tmp_path / "b.json")]) == 0
    assert seen == [False, True]


def test_honesty_counts_tell_withheld_from_honest():
    case = {"cpp": {"pings": [
        {"detected": True, "rows": drs.judge(58.0, 5.0, 60.0), "timing": drs.judge(None, None, 60.0), "multipath_reason": "below_search_floor"},
        {"detected": True, "rows": drs.judge(3.0, 4.0, 60.0)},
        {"detected": False}]}}
    got = drs.honesty_counts([case, {"skipped": "blind"}])
    assert got == {"rows": {"honest": 1, "dishonest": 1, "withheld": 0, "missed": 1},
                   "timing": {"honest": 0, "dishonest": 0, "withheld": 2, "missed": 1}}     # the stage ran on the case: every ping counts


def test_the_gpu_job_has_the_mode():
    job = (ROOT / "tools" / "gpu_job.sh").read_text()
    assert 'GPUSONAR_JOB:-tests}" = "depthrange"' in job and "tools/depth_range_sweep.py --backend cuda" in job
    for sweep in ("deep_own225:--water deep --own 225", "deep_own30:--water deep --own 30", "shelf100_own30:--water 100 --own 30"):
        assert sweep in job
    common = job.split('common="${GPUSONAR_DEPTHRANGE_ARGS:-')[1].split('}"')[0].split()
    ap_args = common + ["--water", "deep", "--own", "225"]                 # the job's arguments parse as the tool's
    flags = {a for a in ap_args if a.startswith("--")}
    assert flags <= {"--ranges", "--depths", "--waveform", "--pings", "--seeds", "--multipath", "--water", "--own"}


@functools.lru_cache(maxsize=None)
def _rows_depths(range_m, target_z=60.0, ts_db=10.0, pings=2):
    """The face's deployed stacked-row chain (told the water, as its self-test is) on the 1 s linear sweep in 100 m of water,
    own depth 30 m, a target at `range_m` and `target_z` (the trial's 3 degree roll), with the attitude history navigation sends."""
    case = drs.run_case(drs.bs.load(drs.SPEC), range_m=range_m, target_z=target_z, own_z=30.0, water=100.0, waveform="lfm1", seed=1, pings=pings,
                        ts_db=ts_db, engines=("python", "cpp"), multipath=False, attitude="trial")
    return case["python"]["pings"], case["cpp"]["pings"]


SHALLOW = [(1000.0, 60.0, 10.0), (1700.0, 60.0, 10.0), (1700.0, 4.0, 25.0)]      # range, depth, target strength


@pytest.mark.parametrize("range_m, target_z, ts_db", SHALLOW)
def test_the_engines_agree_on_the_shallow_cases(range_m, target_z, ts_db):
    py, cpp = _rows_depths(range_m, target_z, ts_db)
    for a, b in zip(py, cpp):
        assert a["detected"] and b["detected"]
        assert a["depth_m"] == pytest.approx(b["depth_m"], abs=drs.ENGINE_TOLERANCE_M) and a["depth_sigma_m"] == pytest.approx(b["depth_sigma_m"], abs=drs.ENGINE_TOLERANCE_M)
        assert a.get("multipath_term_m") == (pytest.approx(b["multipath_term_m"], abs=drs.ENGINE_TOLERANCE_M) if b.get("multipath_term_m") is not None else None)


@pytest.mark.parametrize("range_m, target_z, ts_db", SHALLOW)
def test_stacked_row_depth_is_honest_in_shallow_water(range_m, target_z, ts_db):
    pings = _rows_depths(range_m, target_z, ts_db)[1]
    assert all(p["rows"]["honest"] for p in pings), [(round(p["depth_m"], 1), round(p["depth_sigma_m"], 1), p.get("multipath_term_m")) for p in pings]


def test_stacked_row_depth_is_honest_when_direct_merges_as_a_shoulder():
    case = drs.run_case(drs.bs.load(drs.SPEC), range_m=1700.0, target_z=30.0, own_z=30.0, water=None, waveform="lfm1", seed=1,
                        pings=2, ts_db=10.0, engines=("python", "cpp"), multipath=False)
    for eng in ("python", "cpp"):
        assert all(p["rows"]["honest"] and p["rows"]["call_right"] is not False for p in case[eng]["pings"]), case[eng]["pings"]


@functools.lru_cache(maxsize=None)
def _ship_timing(range_m):
    """The multipath-timing stage as a build would deploy it (rays, flagged depths withheld) on a ship-sized point 4 m deep,
    the sonar 225 m deep in deep water (the planner's own depth at the deep site), 1 s linear sweep, one ping."""
    case = drs.run_case(drs.bs.load(drs.SPEC), range_m=range_m, target_z=4.0, own_z=225.0, water=None, waveform="lfm1", seed=1, pings=1,
                        ts_db=25.0, engines=("python", "cpp"), multipath=True)
    return case["python"]["pings"][0], case["cpp"]["pings"][0]


@pytest.mark.parametrize("range_m, target_z, own_z", [(1700.0, 4.0, 225.0), (2000.0, 4.0, 225.0), (3000.0, 4.0, 225.0), (2000.0, 30.0, 30.0)])
def test_multipath_timing_is_honest_above_its_search_floor(range_m, target_z, own_z):
    case = drs.run_case(drs.bs.load(drs.SPEC), range_m=range_m, target_z=target_z, own_z=own_z, water=None, waveform="lfm1", seed=1, pings=1,
                        ts_db=25.0, engines=("python", "cpp"), multipath=True)
    py, cpp = case["python"]["pings"][0], case["cpp"]["pings"][0]
    assert py.get("multipath_depth_m") == (pytest.approx(cpp["multipath_depth_m"], abs=drs.ENGINE_TOLERANCE_M) if cpp.get("multipath_depth_m") is not None else None)
    assert py.get("multipath_reason") == cpp.get("multipath_reason") == "below_search_floor"
    assert cpp["timing"]["honest"] is not False, (cpp.get("multipath_depth_m"), cpp.get("multipath_sigma_m"))
    # `honest is not False` passes a WITHHELD depth (D-268 removed the strict xfails): what this case gives is said here,
    # counted (audit 2026-12-03): the timing depth is withheld, not honest; the stacked rows state an honest depth.
    for engine in ("python", "cpp"):
        assert drs.honesty_counts([case], engine) == {"rows": {"honest": 1, "dishonest": 0, "withheld": 0, "missed": 0},
                                                      "timing": {"honest": 0, "dishonest": 0, "withheld": 1, "missed": 0}}, engine


def test_multipath_timing_shallow_bottom_grid_and_steep_three_row_steering():
    spec = drs.bs.load(drs.SPEC)
    # F3a: in 100 m sand water with bottom enabled, [0, 37.5 m) is searched via the bottom bounce rather than aliasing 4 m to 67 m.
    shallow = drs.run_case(spec, range_m=2000.0, target_z=4.0, own_z=30.0, water=100.0, waveform="lfm1", seed=1, pings=1,
                           ts_db=25.0, engines=("python", "cpp"), multipath=True)
    for eng in ("python", "cpp"):
        p = shallow[eng]["pings"][0]
        assert p["timing"]["honest"] is not False, (eng, p.get("multipath_depth_m"), p.get("multipath_sigma_m"), p.get("multipath_reason"))
    # F3b: on the 3-row face at 3 km, z = 300 m, per-arrival vertical steering eliminates the 2.1 m carrier-fringe slip.
    steep = drs.run_case(spec, range_m=3000.0, target_z=300.0, own_z=225.0, water=None, waveform="lfm1", seed=1, pings=1,
                         ts_db=25.0, engines=("python", "cpp"), multipath=True)
    for eng in ("python", "cpp"):
        p = steep[eng]["pings"][0]
        assert p["timing"]["honest"] is True and abs(p["multipath_depth_m"] - 300.0) < 0.5, (eng, p)


def test_surface_pair_ghost_detection_is_honest_and_withholds_secondary_multipath_depth():
    """F4 (sonar-ehf2): at 2 km from 225 m own depth, a 300 m target's surface-bounce pair arrives ~33.7 m behind the
    direct echo (> merge_m) as a secondary detection on the same bearing. Neither stacked rows nor multipath_depth may
    claim a confident false depth on that delayed bounce."""
    spec = drs.bs.load(drs.SPEC)
    sc, pos = drs.scenario(spec, range_m=2000.0, target_z=300.0, own_z=225.0, water=None, waveform="lfm1", seed=1, pings=1, ts_db=25.0)
    records = drs.bs.gpusonar.sim.run_scenario(sc).records if hasattr(drs.bs, "gpusonar") else __import__("gpusonar.sim", fromlist=["run_scenario"]).run_scenario(sc).records
    for r in records:
        drs.attitude_history(r, drs.DURATION["lfm1"])
    chain = drs.chain_for(spec, None, True)
    from gpusonar.live import LiveChain
    reps = {}
    for eng in ("python", "cpp"):
        with LiveChain(dict(chain, engine=eng, backend="host")) as live:
            reps[eng] = live.process(records[0].copy())
        det, rng, ghosts = drs.nearest(reps[eng], reps[eng]["ownship_xyz"], pos)
        assert det is not None and abs(det["depth_m"] - 300.0) < 2.0 and det["depth_sigma_m"] < 10.0
        assert det["depth_multipath_m"] == pytest.approx(300.0, abs=0.5)
        assert len(ghosts) >= 1
        for g in ghosts:
            assert drs.judge(g.get("depth_m"), g.get("depth_sigma_m"), 300.0)["honest"] is not False, (eng, g)
            assert g.get("depth_multipath_m") is None and g.get("multipath_reason") == "secondary_arrival", (eng, g)
    for da, db in zip(reps["python"]["detections"], reps["cpp"]["detections"]):
        assert (da.get("depth_multipath_m") is None) == (db.get("depth_multipath_m") is None)
        assert da.get("multipath_reason") == db.get("multipath_reason")
        if da.get("depth_sigma_m") is not None:
            assert da["depth_sigma_m"] == pytest.approx(db["depth_sigma_m"], abs=drs.ENGINE_TOLERANCE_M)

