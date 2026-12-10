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
            assert dep["cfar"] == built["cfar"] == drs.bs.LONG_RANGE_CFAR       # D-360
            assert {k: v for k, v in dep["elevation"].items() if k != "water_depth"} == {
                k: v for k, v in built["elevation"].items() if k not in ("water_depth", "sector_from_depth")}
            assert dep["elevation"]["water_depth"] == water and ("multipath_depth" in dep) == mp
    seen = []
    monkeypatch.setattr(drs, "run_case", lambda spec, **kw: seen.append(kw["deployed"]) or {"skipped": "stub", **{
        k: kw[k] for k in ("range_m", "waveform")}, "target_depth_m": kw["target_z"], "own_depth_m": kw["own_z"], "water_depth_m": kw["water"]})
    assert drs.main(["--quick", "--json", str(tmp_path / "a.json")]) == 0
    assert drs.main(["--quick", "--deployed", "--json", str(tmp_path / "b.json")]) == 0
    assert seen == [False, True]


def test_the_gpu_job_can_run_a_few_files():
    """sonar-winu: GPUSONAR_ONLY runs the named files only (and GPUSONAR_ONLY_CTEST the named C++ suites), said in --help."""
    job = (ROOT / "tools" / "gpu_job.sh").read_text()
    assert 'if [ -n "${GPUSONAR_ONLY:-}" ]; then' in job and "$GPUSONAR_ONLY ${GPUSONAR_ONLY_ARGS:-}" in job
    assert job.index('if [ -n "${GPUSONAR_ONLY:-}" ]; then') < job.index('shard_files="tests/python"')
    assert "GPUSONAR_ONLY=" in job.split("set -euo pipefail")[0] and "GPUSONAR_ONLY_CTEST" in job.split("set -euo pipefail")[0]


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



# --- the deployed chain in three waters (sonar-gjtk) ---------------------------------------------------------------------
# Before (package 7, 2026-12-03, tools/depth_range_sweep.py --deployed: the climatology with a cast's sigma, no own-ship
# reading): a ship 4 m deep read 88.3 +- 40.7, 124.7 +- 54.5 and 258.8 +- 38.4 m "submerged" at 1.7, 2 and 3 km from 225 m;
# timing 238.3 +- 10.0 (the ship at 3 km), 410.2 +- 28.0 and 350.7 +- 14.5 m (300 m targets at 3 and 2 km). All dishonest.


THREE_WATERS = [  # range, target depth, own depth, water depth, pings, target strength, multipath
    (1700.0, 4.0, 225.0, None, 1, 25.0, True), (2000.0, 4.0, 225.0, None, 1, 25.0, True), (3000.0, 4.0, 225.0, None, 1, 25.0, True),
    (3000.0, 300.0, 225.0, None, 1, 25.0, True), (2000.0, 300.0, 225.0, None, 1, 25.0, True), (1700.0, 60.0, 30.0, 100.0, 1, 10.0, False)]


@functools.lru_cache(maxsize=None)
def _water_case(kind, range_m, target_z, own_z, water, pings, ts_db, multipath):
    return drs.run_case(drs.bs.load(drs.SPEC), range_m=range_m, target_z=target_z, own_z=own_z, water=water, waveform="lfm1", seed=1, pings=pings,
                        ts_db=ts_db, engines=("python", "cpp"), multipath=multipath, water_kind=kind)


MULTIPATH_TERM_JITTER = 0.01       # relative; see _sigma_equal


def _sigma_equal(p, q, tol):
    """The depth sigma of two runs of one ping (two engines, or host and CUDA). The angle's and the bending's parts agree to
    `tol`. The term for echoes sharing the range cell (multipath_term_m, libs/live elevation_multipath.cpp) is compared to
    MULTIPATH_TERM_JITTER of itself. History: D-324 loosened this to 10 % because the term was not a continuous function of
    the slant range (on THREE_WATERS[0] 96.855 m, and 90.103 m with the range 1e-5 smaller); the CUDA build's
    single-precision maps move the inputs by that much. sonar-winu made it continuous (a 1e-4 relative change of the range,
    the elevation or its sigma moves it by at most 0.23 % there, and by at most 0.34 % in a 1e-4 step anywhere within
    +-1.5 %: tests/python/test_multipath_sigma.py::test_the_term_is_continuous_in_its_inputs); 1 % leaves room for inputs
    that differ by a few 1e-4. Still looser than the 0.01 m this comparison had before the suite of 2026-12-03."""
    a, b = float(p["depth_sigma_m"]), float(q["depth_sigma_m"])
    ta, tb = float(p.get("multipath_term_m") or 0.0), float(q.get("multipath_term_m") or 0.0)
    if not ta and not tb:
        return a == pytest.approx(b, abs=tol)
    rest = lambda s_, t_: float(np.sqrt(max(s_ * s_ - t_ * t_, 0.0)))  # noqa: E731
    return rest(a, ta) == pytest.approx(rest(b, tb), abs=max(tol, 1e-3 * a)) and ta == pytest.approx(tb, rel=MULTIPATH_TERM_JITTER)


def _honest_and_equal(case, target_z):
    for p, q in zip(case["python"]["pings"], case["cpp"]["pings"]):
        assert p["detected"] and q["detected"]
        assert p["depth_m"] == pytest.approx(q["depth_m"], abs=drs.ENGINE_TOLERANCE_M) and _sigma_equal(p, q, drs.ENGINE_TOLERANCE_M), (p["depth_sigma_m"], q["depth_sigma_m"])
        assert q["rows"]["honest"] is True, (q["depth_m"], q["depth_sigma_m"])
        assert q["rows"]["call_right"] is not False, q["rows"]
        if "timing" in q:
            assert (p.get("multipath_depth_m") is None) == (q.get("multipath_depth_m") is None) and p.get("multipath_reason") == q.get("multipath_reason")
            if q.get("multipath_depth_m") is not None:
                assert p["multipath_depth_m"] == pytest.approx(q["multipath_depth_m"], abs=drs.ENGINE_TOLERANCE_M)
            assert q["timing"]["honest"] is not False and q["timing"]["call_right"] is not False, (q.get("multipath_depth_m"), q.get("multipath_sigma_m"))
    for engine in ("python", "cpp"):
        n = drs.honesty_counts([case], engine)
        assert all(v["dishonest"] == 0 for v in n.values()), n


@pytest.mark.parametrize("case", THREE_WATERS)
def test_the_deployed_chain_is_honest_in_water_its_climatology_does_not_describe(case):
    """(ii) Isovelocity water, the shipped build (`source: climatology`, the climatological spread), the vehicle's own sensor
    reading 1500 m/s: no dishonest depth, the ship never called submerged, both engines equal; the own-ship check finds the
    misfit (8.4 m/s at 225 m, 9.4 m/s at 30 m) within the spread."""
    got = _water_case("climatology", *case)
    _honest_and_equal(got, case[1])
    prof = got["cpp"]["pings"][0]["profile"]
    assert prof["rung"] == "supplied" and prof["svs_check"] == "consistent" and abs(prof["svs_misfit_m_s"]) > 8.0
    if case[1] < 6.0:
        assert all(p["rows"]["call"] != "submerged" for p in got["cpp"]["pings"])


@pytest.mark.parametrize("case", THREE_WATERS[:3] + THREE_WATERS[5:])
def test_the_deployed_chain_without_a_profile_is_honest(case):
    """(iii) `source: none`: the gradient prior, no profile in the report's rung."""
    got = _water_case("none", *case)
    _honest_and_equal(got, case[1])
    assert got["cpp"]["pings"][0]["profile"] is None or got["cpp"]["pings"][0]["profile"]["rung"] in ("local", "prior")


@pytest.mark.skipif(__import__("gpusonar.sim.bellhop", fromlist=["find_bellhop"]).find_bellhop() is None, reason="Bellhop not available (GPUSONAR_BELLHOP): the water is the profile's")
@pytest.mark.parametrize("case", [THREE_WATERS[0], THREE_WATERS[3], THREE_WATERS[4]])
def test_the_deployed_chain_is_honest_and_tighter_in_water_its_cast_describes(case):
    """(i) Water the profile describes (Bellhop through it), the chain told it is a cast by this vehicle (`measured`, the
    cast's sigma): honest, both engines equal, and a narrower stacked-row sigma than the climatology's in (ii)."""
    got = _water_case("measured", *case)
    _honest_and_equal(got, case[1])
    assert got["cpp"]["pings"][0]["profile"]["svs_check"] == "consistent"
    wide = _water_case("climatology", *case)
    assert got["cpp"]["pings"][0]["depth_sigma_m"] < wide["cpp"]["pings"][0]["depth_sigma_m"]


@pytest.mark.skipif(__import__("gpusonar.sim.bellhop", fromlist=["find_bellhop"]).find_bellhop() is None, reason="Bellhop not available (GPUSONAR_BELLHOP): the water is the profile's")
def test_a_cast_s_sigma_grows_with_range_and_with_distance_from_the_cast():
    """The range-from-cast rule on Bellhop pings (150 m target, vehicle at 225 m, the face's profile): the same detection's
    refraction sigma grows from no growth to the cast at the vehicle to the cast 10 km away, and with range (1.7 to 5 km).
    At 12 km this water puts the target in the profile's shadow (no direct path): no detection to judge, said so."""
    rows = drs.cast_growth(drs.bs.load(drs.SPEC))
    by = {r["range_m"]: r for r in rows}
    for r in (1700.0, 5000.0):
        s = {k: by[r][k]["cpp"]["refraction_sigma_m"] for k in ("no_growth", "cast_here", "cast_10km_away")}
        # 1.7 km is strictly increasing throughout. At 5 km (el=8.64 deg, z0=331.6 m) both no_growth and cast_here reach the sea
        # surface (z=0) across +-1 sigma, so both are capped at the same surface ceiling dz = z0, the detection depth the row
        # reports (D-410's `<=`, made exact in D-413); only the cast 10 km away is strictly larger. The rows do not carry the
        # input sound-speed sigma, so its growth (0.5 -> 0.92 m/s) is not asserted here.
        if r < 3000.0:
            assert s["no_growth"] < s["cast_here"] < s["cast_10km_away"], (r, s)
        else:
            for k in ("no_growth", "cast_here"):
                z0 = by[r][k]["cpp"]["depth_m"]
                assert s[k] == pytest.approx(z0, rel=1e-6), (r, k, s[k], z0)
            assert s["cast_here"] > 0.0 and s["cast_10km_away"] > s["cast_here"], (r, s)
        for k in s:
            # D-321 (projector at the bottom centre): the 5 km sigma is 526 m here and the engines differ by 0.0102 m on it (2e-5 of it;
            # their elevation maps differ in single precision). A sigma is compared to 1e-4 of itself, as test_multipath_sigma does;
            # the absolute 0.01 m stays for the small ones. A looser check than before for sigmas above 100 m, said plainly.
            assert by[r][k]["python"]["refraction_sigma_m"] == pytest.approx(s[k], rel=1e-4, abs=drs.ENGINE_TOLERANCE_M)
            assert by[r][k]["cpp"]["rows"]["honest"] is True
    assert by[5000.0]["cast_here"]["cpp"]["refraction_sigma_m"] > by[1700.0]["cast_here"]["cpp"]["refraction_sigma_m"]
    assert by[12000.0]["cast_here"]["cpp"] is None


@pytest.mark.parametrize("case", [THREE_WATERS[2], THREE_WATERS[3]])
def test_without_the_own_ship_reading_the_climatology_gives_no_timing_depth(case):
    """The shipped build in isovelocity water with no own-ship sound speed in the records (the climatology then cannot be
    anchored): the stacked rows stay honest, and the timing stage gives no depth (`profile_unanchored`). Before that rule,
    with the spread and cap of sonar-gjtk alone, it stated the ship 4 m deep at 3 km as 238.3 +- 15.3 m."""
    rng, z, own, water, pings, ts, mp = case
    got = drs.run_case(drs.bs.load(drs.SPEC), range_m=rng, target_z=z, own_z=own, water=water, waveform="lfm1", seed=1, pings=pings, ts_db=ts,
                       engines=("python", "cpp"), multipath=mp, deployed=True, svs=False)
    _honest_and_equal(got, z)
    for engine in ("python", "cpp"):
        p = got[engine]["pings"][0]
        assert p["multipath_depth_m"] is None and p["multipath_reason"] == "profile_unanchored", (engine, p.get("multipath_reason"))
        assert p["profile"]["svs_check"] == "unmeasured"


@pytest.mark.skipif(not __import__("gpusonar").core.cuda_available(), reason="no CUDA device: the CUDA path runs in the GPU job")
@pytest.mark.parametrize("kind", ["climatology", "none"])
def test_the_deployed_depth_and_sigma_are_the_same_on_cuda_as_on_the_host(kind):
    """The profile, the ray arcs and the depth sigma are host code on every backend (sonar-gjtk: no kernel holds a profile);
    the device forms the rows' elevation map. So the deployed chain's depth, sigma, honesty and call on CUDA are the host's,
    to the single-precision maps' millimetres (ENGINE_TOLERANCE_M x 10), both engines."""
    case = THREE_WATERS[0]
    host = _water_case(kind, *case)
    rng, z, own, water, pings, ts, mp = case
    dev = drs.run_case(drs.bs.load(drs.SPEC), range_m=rng, target_z=z, own_z=own, water=water, waveform="lfm1", seed=1, pings=pings, ts_db=ts,
                       engines=("python", "cpp"), multipath=mp, water_kind=kind, backend="cuda")
    for engine in ("python", "cpp"):
        for a, b in zip(host[engine]["pings"], dev[engine]["pings"]):
            assert a["detected"] and b["detected"]
            for name, p in (("host", a), ("cuda", b)):            # what each engine and backend hands the depth sigma (-s; sonar-winu)
                print(f"\n{kind} {engine} {name}: range error {p['first_range_error_m']!r} m, elevation {p['elevation_deg']!r} deg, "
                      f"depth {p['depth_m']!r} m, sigma {p['depth_sigma_m']!r} m, term {p.get('multipath_term_m')!r} m")
            assert b["depth_m"] == pytest.approx(a["depth_m"], abs=10 * drs.ENGINE_TOLERANCE_M), engine
            assert _sigma_equal(b, a, 10 * drs.ENGINE_TOLERANCE_M), (engine, b["depth_sigma_m"], a["depth_sigma_m"])
            assert (b["rows"]["honest"], b["rows"]["call"]) == (a["rows"]["honest"], a["rows"]["call"])
            assert b.get("multipath_reason") == a.get("multipath_reason")
