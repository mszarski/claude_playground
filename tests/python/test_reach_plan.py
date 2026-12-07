"""The depth planner's own-depth rule (sonar-9c0x). The owner, 2026-12-04: "i think you can set the depth in the shelf case for
maximum reach as long as its clear how to calculate or plan that with an exampel/documentation/implementation"; then, on what
reach should mean: "option 1, continuous coverage".

The rule (gpusonar.depthplan.OWN_DEPTH_RULE, choose_own_depth): the recommended own depth is the one with the best worst-depth
margin at the range of interest, unless that best margin is negative at every own depth; then it is the own depth with the
largest reach. Reach is continuous coverage on the planner's range grid: the last range before the first range with margin < 0,
counted from the first grid range (0 when the first is not held). The farthest range held at all (gaps allowed; D-294's "reach")
is reported as `farthest_range_held_m` and decides nothing. The trade study's `--plan-by reach` uses the same functions.

Held here: continuous reach and the farthest range held on synthetic rows; the rule on synthetic grids (both branches, the
boundary, the ties); the trade study's reach mode is the planner's; the committed plan (docs/design/popoto_depth_planner.json)
follows the rule entry by entry; every plan that keeps its own depth is bit for bit the plan on the main branch before this
package (tests/python/data/depth_plan_before_9c0x.json), with D-294's reach now named `farthest_range_held_m`; the shelf
`xl_auv` case; the runnable example (`tools/popoto_depth_planner.py --by-depth`); the worked example in docs/handoff/EXAMPLES.md.
"""

import importlib.util
import json
import pathlib
import re
import sys

import numpy as np
import pytest

from gpusonar import buildspec as bs
from gpusonar import depthplan

ROOT = pathlib.Path(__file__).resolve().parents[2]
PLAN_JSON = ROOT / "docs" / "design" / "popoto_depth_planner.json"
BEFORE_JSON = ROOT / "tests" / "python" / "data" / "depth_plan_before_9c0x.json"
BEFORE_D349_JSON = ROOT / "tests" / "python" / "data" / "depth_plan_before_d349.json"   # the committed plans just before D-349
EXAMPLES = ROOT / "docs" / "handoff" / "EXAMPLES.md"
sys.path.insert(0, str(ROOT / "tools"))

REACH_KEYS = ("reach_m", "reach_noise_only_m", "reach_limited_by")     # the fields whose meaning changed (continuous coverage)


def tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RR = np.array([1000.0, 2000.0, 3000.0, 4000.0, 5000.0])
I_R = 4                                                   # the range of interest: the last range


# --- continuous reach and the farthest range held ------------------------------------------------------------------------

@pytest.mark.parametrize("row, reach, farthest", [
    ([-1.0, 2.0, 3.0, 1.0, 0.5], 0.0, 5000.0),            # a gap at the start: no reach, however far the rest holds
    ([2.0, 1.0, -0.5, 3.0, -1.0], 2000.0, 4000.0),        # a gap in the middle: the reach stops before it
    ([2.0, 1.0, 0.0, 3.0, 0.5], 5000.0, 5000.0),          # all held (0 dB counts as held): the last grid range
    ([-2.0, -1.0, -0.5, -3.0, -1.0], 0.0, 0.0),           # none held
    ([-2.0, -1.0, -0.5, 0.4, -1.0], 0.0, 4000.0),         # one lobe far out: the farthest range held, not reach
])
def test_continuous_reach_and_the_farthest_range_held(row, reach, farthest):
    assert depthplan.continuous_reach(row, RR) == reach
    assert depthplan.farthest_range_held(row, RR) == farthest


def test_the_reach_key_is_the_grid_reach_then_the_margin_no_interpolated_crossing():
    assert depthplan.reach_key([2.0, 1.0, -1.0, 9.0, 9.0], RR, I_R) == (2000.0, 9.0)
    assert depthplan.reach_key([2.0, 1.0, 1.0, 1.0, 1.0], RR, I_R) == (5000.0, 1.0)
    assert depthplan.reach_key([-1.0, 1.0, 1.0, 1.0, 1.0], RR, I_R) == (0.0, 1.0)


# --- the rule on synthetic grids -----------------------------------------------------------------------------------------

def test_negative_everywhere_at_the_range_of_interest_switches_to_reach():
    m = np.array([[3.0, 2.0, -1.0, -2.0, -3.0],          # 0: best margin at 5 km (-3.0), reach 2 km
                  [5.0, 4.0, 3.0, 1.0, -6.0],            # 1: reach 4 km, worse at 5 km
                  [-1.0, 5.0, 5.0, 5.0, -4.0]])          # 2: held 2 to 4 km but not at the first range: reach 0
    k, crit = depthplan.choose_own_depth(m, RR, I_R)
    assert (k, crit) == (1, depthplan.CRITERION_REACH)
    assert depthplan.best_by_margin(m, I_R) == 0


def test_a_far_lobe_does_not_win():
    m = np.array([[3.0, 2.0, 1.0, -2.0, -3.0],           # 0: reach 3 km, nothing farther
                  [-1.0, -1.0, -1.0, 0.5, -4.0]])        # 1: one lobe at 4 km (D-294's reach would pick it)
    assert depthplan.choose_own_depth(m, RR, I_R) == (0, depthplan.CRITERION_REACH)


def test_held_somewhere_keeps_the_margin_criterion_and_zero_counts_as_held():
    m = np.array([[3.0, 2.0, 1.0, 0.5, 0.0],             # exactly 0 dB at 5 km: held
                  [9.0, 9.0, 9.0, 9.0, -0.1]])
    assert depthplan.choose_own_depth(m, RR, I_R) == (0, depthplan.CRITERION_MARGIN)
    m2 = np.array([[1.0, 1.0, 1.0, 1.0, -5.0], [8.0, -8.0, 8.0, 8.0, 2.0], [9.0, 9.0, 9.0, 9.0, 1.0]])
    assert depthplan.choose_own_depth(m2, RR, I_R) == (1, depthplan.CRITERION_MARGIN)       # the margin, not the reach, decides


def test_reach_ties_go_to_the_margin_then_the_shallower():
    a = np.array([[2.0, 2.0, 1.0, -9.0, -6.0],           # reach 3 km, crossing nearer 3 km
                  [2.0, 2.0, 9.0, -1.0, -7.0]])          # reach 3 km, crossing nearer 4 km: not interpolated, so the margin decides
    assert depthplan.best_by_reach(a, RR, I_R) == 0
    c = np.array([[2.0, 2.0, 1.0, -1.0, -7.0]] * 3)       # a full tie: the shallowest (the first)
    assert depthplan.best_by_reach(c, RR, I_R) == 0
    d = np.full((3, 5), -2.0)
    d[:, I_R] = [-5.0, -3.0, -4.0]                        # nothing held anywhere: the best margin at the range of interest
    assert depthplan.best_by_reach(d, RR, I_R) == 1 == depthplan.best_by_margin(d, I_R)


def test_the_trade_studys_plan_by_reach_is_the_planners_rule():
    t = tool("popoto_trade_study")
    rng = np.random.default_rng(9)
    rr = np.linspace(1000.0, 12700.0, 17)
    own = np.arange(22.0)
    for trial in range(200):
        m = rng.normal(0.0, 6.0, size=(22, 17)) + np.linspace(6.0, -1.5 * (trial % 7), 17)
        if trial % 5 == 0:
            m = np.round(m)                               # ties on the grid
        want = depthplan.best_by_reach(m, rr, 16)
        for plan_by, k in (("reach", want), ("margin", int(np.argmax(m[:, 16])))):
            b = t._best(m, own, rr, 16, plan_by=plan_by)
            assert b["_k"] == k
            assert b["reach_m"] == depthplan.continuous_reach(m[k], rr) and b["farthest_range_held_m"] == depthplan.farthest_range_held(m[k], rr)


# --- the committed plan ------------------------------------------------------------------------------------------------

def _entries():
    R = json.loads(PLAN_JSON.read_text())
    for build, B in R["builds"].items():
        for site, P in B["plans"].items():
            if "skipped" in P:
                continue
            for name, c in P["classes"].items():
                if "skipped" not in c:
                    yield build, site, name, P, c


def test_every_committed_plan_entry_follows_the_rule_and_names_its_criterion():
    n = {depthplan.CRITERION_MARGIN: 0, depthplan.CRITERION_REACH: 0}
    for build, site, name, P, c in _entries():
        own, at = P["own_depths_m"], np.asarray(c["margin_at_range_worst_db"])
        reach, far = np.asarray(c["reach_by_own_depth_m"]), np.asarray(c["farthest_range_held_by_own_depth_m"])
        r, mp, rp = c["recommended"], c["margin_planned"], c["reach_planned"]
        where = (build, site, name)
        assert np.all(reach <= far), where
        assert mp["own_depth_m"] == own[int(np.argmax(at))] and mp["margin_db"] == at.max(), where
        assert rp["reach_m"] == reach.max(), where
        assert r["reach_m"] == reach[own.index(r["own_depth_m"])] and r["farthest_range_held_m"] == far[own.index(r["own_depth_m"])], where
        if at.max() >= 0.0:
            assert r["criterion"] == depthplan.CRITERION_MARGIN, where
            assert {k: v for k, v in r.items() if k != "criterion"} == mp, where
        else:
            assert r["criterion"] == depthplan.CRITERION_REACH, where
            assert r["own_depth_m"] == rp["own_depth_m"] and r["reach_m"] == reach.max() and r["margin_db"] == rp["margin_db"], where
        n[r["criterion"]] += 1
    assert n[depthplan.CRITERION_REACH] > 0 and n[depthplan.CRITERION_MARGIN] > 0


def test_plans_that_keep_their_depth_are_the_main_branchs_bit_for_bit():
    """Against docs/design/popoto_depth_planner.json on the main branch before this package (the fixture): every plan whose
    recommended own depth did not move has every field as it was, except the three whose meaning changed (`reach_m`,
    `reach_noise_only_m`, `reach_limited_by`); D-294's reach is there as `farthest_range_held_m`, bit for bit; and where the
    class has no gap nearer than its farthest range held, the reach and what limits it are as they were.

    D-349 (said plainly): the planner file this compares is now the one committed just before D-349
    (tests/python/data/depth_plan_before_d349.json), not the current one: D-349's budget of 2e-4 a ping moves every long-range
    margin, which is no part of sonar-9c0x. The assertions are unchanged; what D-349 moved is held, as strictly, by the next test."""
    before = json.loads(BEFORE_JSON.read_text())["plans"]
    moved, kept = [], 0
    for key, c in json.loads(BEFORE_D349_JSON.read_text())["plans"].items():
        build, site, name = key.split("|")
        old = before[key]
        r, o = c["recommended"], old["recommended"]
        assert c["margin_at_range_worst_db"] == old["margin_at_range_worst_db"], (build, site, name)
        assert c["farthest_range_held_by_own_depth_m"] == old["reach_by_own_depth_m"], (build, site, name)
        if r["own_depth_m"] != o["own_depth_m"]:
            moved.append((build, site, name))
            continue
        kept += 1
        for k, v in o.items():
            if k not in REACH_KEYS:
                assert r[k] == v, (build, site, name, k)
        assert r["farthest_range_held_m"] == o["reach_m"], (build, site, name)
        if not r["nearer_gaps"]:
            assert r["reach_m"] == o["reach_m"] and r.get("reach_limited_by") == o.get("reach_limited_by"), (build, site, name)
    assert kept + len(moved) == len(before) == 117
    assert len(moved) == 29, moved                     # the before -> after table of the report (main -> sonar-9c0x)


# D-349 + D-360: the long-range plans at the detector's D-360 budget (`cal_s350e7` + `tail_span_m: 60.0`; 2e-4 under D-349)
# with the measured noise model, against the committed plans just before D-349 (the fixture). Every long-range build's threshold
# rises (buildspec.detection: +0.28..+0.31 dB under D-349, +0.38..+0.46 dB cumulative under D-360), so every margin on the grid
# falls by one amount a plan (to within the reverberation term's combination); the short-range builds keep their detector and are
# bit for bit. Fourteen plans chosen by reach change their own depth against the pre-D-349 fixture (eight at D-349, six more at D-360).
D349_MOVED = {
    ("popoto_face_1x32", "deep_no_bottom_return", "xl_auv"),
    ("popoto_face_1x32", "deep_no_bottom_return_sea_state_5", "ship"),
    ("popoto_face_1x32", "deep_no_bottom_return_sea_state_5", "xl_auv"),
    ("popoto_face_1x32", "winter_200m_sand_profile", "xl_auv"),
    ("popoto_face_1x32", "ladder_1", "xl_auv"),
    ("popoto_face_1x32", "ladder_4", "xl_auv"),
    ("popoto_face_2x32", "deep_no_bottom_return", "xl_auv"),
    ("popoto_face_2x32", "deep_no_bottom_return_sea_state_5", "ship"),
    ("popoto_face_2x32", "deep_no_bottom_return_sea_state_5", "xl_auv"),
    ("popoto_face_2x32", "winter_200m_sand_profile", "xl_auv"),
    ("popoto_face_2x32", "ladder_3", "xl_auv"),
    ("popoto_face_3x32", "deep_no_bottom_return", "xl_auv"),
    ("popoto_face_3x32", "winter_200m_sand_profile", "xl_auv"),
    ("popoto_face_3x32", "ladder_3", "xl_auv"),
}


def test_d349_moves_every_long_range_plan_by_its_threshold_alone():
    before = json.loads(BEFORE_D349_JSON.read_text())["plans"]
    moved, n = set(), 0
    for build, site, name, P, c in _entries():
        old = before[f"{build}|{site}|{name}"]
        new_m, old_m = np.asarray(c["margin_at_range_worst_db"], float), np.asarray(old["margin_at_range_worst_db"], float)
        long_range = build.startswith("popoto_face")                            # receive windows to 12.7 km: buildspec.LONG_RANGE_CFAR
        if not long_range:
            # Equal to 1e-12 relative (last-ULP float64 difference across host CPUs, as in test_the_shelf_plan_now_equals_the_committed_entry);
            # integers, depths and names stay exact.
            _same(c["margin_at_range_worst_db"], old["margin_at_range_worst_db"], (build, site, name, "margin_at_range_worst_db"))
            _same(c["recommended"], old["recommended"], (build, site, name, "recommended"))
            continue
        d = new_m - old_m
        assert d.max() - d.min() < 0.005, (build, site, name)                   # one shift a plan (within reverberation combination)
        assert -0.47 < d.mean() < -0.37, (build, site, name, d.mean())          # cumulative D-349 + D-360 threshold rise, 0.38 to 0.46 dB
        r, o = c["recommended"], old["recommended"]
        if r["own_depth_m"] != o["own_depth_m"]:
            moved.add((build, site, name))
            assert r["criterion"] == depthplan.CRITERION_REACH, (build, site, name)
        elif r["criterion"] == depthplan.CRITERION_MARGIN:
            k = P["own_depths_m"].index(r["own_depth_m"])
            assert r["margin_db"] - o["margin_db"] == pytest.approx(d[k], abs=0.005), (build, site, name)
        n += 1
    assert moved == D349_MOVED and n == 90                 # 3 face builds x 10 sites x 3 classes


def test_the_shelf_xl_auv_case_on_the_shipped_face():
    """Over the 100 m shelf the +5 dB class is held at 12 km at no own depth on the 3 x 32 face, so the plan is by reach; with
    reach as continuous coverage the largest is 1.80 km (four own depths tie on the grid since D-360: 33, 41, 45, 57 m; five at
    D-349, six before), and the tie goes to the best margin at 12 km: 33 m, the margin-planned depth itself, so nothing moves.
    The lone 8.34 km lobe at 13 m (+0.12 dB under D-349) falls just below 0 dB under D-360, so both reach and farthest range at 13 m are 0."""
    P = json.loads(PLAN_JSON.read_text())["builds"]["popoto_face_3x32"]["plans"]["shelf_100m_sand"]
    x = P["classes"]["xl_auv"]
    own = P["own_depths_m"]
    assert max(x["margin_at_range_worst_db"]) < 0.0
    assert x["recommended"]["criterion"] == "reach"
    assert x["recommended"]["own_depth_m"] == x["margin_planned"]["own_depth_m"] == 33.0
    assert x["recommended"]["reach_m"] == max(x["reach_by_own_depth_m"]) == 1800.0
    assert x["reach_by_own_depth_m"][own.index(13.0)] == 0.0 and x["farthest_range_held_by_own_depth_m"][own.index(13.0)] == 0.0
    for other in ("ship", "large_submerged"):
        assert P["classes"][other]["recommended"]["criterion"] == "margin_at_range_of_interest"


@pytest.fixture(scope="module")
def shelf_plan():
    spec = bs.load("popoto_face_3x32")
    env = next(e for e in bs.environments_of(spec) if e["name"] == "shelf_100m_sand")
    return depthplan.plan(bs.derive(spec), env, bs.target_classes_of(spec, range_m=12000.0))


def _same(got, want, where):
    if isinstance(want, dict):
        assert isinstance(got, dict) and got.keys() == want.keys(), where
        for k in want:
            _same(got[k], want[k], where + (k,))
    elif isinstance(want, list):
        assert isinstance(got, list) and len(got) == len(want), where
        for i, (g, w) in enumerate(zip(got, want)):
            _same(g, w, where + (i,))
    elif isinstance(want, float) and isinstance(got, float):
        assert got == pytest.approx(want, rel=1e-12, abs=0.0), where
    else:
        assert got == want, where


def test_the_shelf_plan_now_equals_the_committed_entry(shelf_plan):
    committed = json.loads(PLAN_JSON.read_text())["builds"]["popoto_face_3x32"]["plans"]["shelf_100m_sand"]["classes"]
    for name, c in shelf_plan["classes"].items():
        for key in ("recommended", "margin_planned", "reach_planned", "reach_by_own_depth_m", "farthest_range_held_by_own_depth_m", "margin_at_range_worst_db"):
            # Equal to 1e-12 relative, not bit for bit: the A10G job's last digit differs from the L4's and this
            # machine's in two decibel sums (suite of 2026-12-04, shard 2); integers, depths and names stay exact.
            _same(json.loads(json.dumps(c[key], default=float)), committed[name][key], (name, key))
    x = shelf_plan["classes"]["xl_auv"]
    worst, rr = np.asarray(x["margin_worst_db"]), shelf_plan["ranges_m"]
    assert x["reach_by_own_depth_m"] == [depthplan.continuous_reach(w, rr) for w in worst]
    assert depthplan.best_by_reach(worst, rr, rr.index(12000.0)) == shelf_plan["own_depths_m"].index(x["recommended"]["own_depth_m"])


# --- the runnable example and the worked example -------------------------------------------------------------------------

def test_the_by_depth_command_prints_the_planners_answer(shelf_plan, capsys):
    planner = tool("popoto_depth_planner")
    assert planner.main(["--build", "popoto_face_3x32", "--environment", "shelf_100m_sand", "--by-depth", "xl_auv", "--no-figure"]) == 0
    out = capsys.readouterr().out
    x = shelf_plan["classes"]["xl_auv"]
    r, mp = x["recommended"], x["margin_planned"]
    assert f"criterion: reach; recommended own depth {r['own_depth_m']:g} m: margin at 12.0 km {r['margin_db']:+.2f} dB, reach {r['reach_m'] / 1e3:.1f} km" in out
    assert f"margin-planned: {mp['own_depth_m']:g} m, {mp['margin_db']:+.2f} dB, reach {mp['reach_m'] / 1e3:.1f} km" in out
    rows = {}
    for line in out.splitlines():
        m = re.match(r"\| (\d+) \| ([+-]\d+\.\d\d) \| ([+-]\d+\.\d\d) \| ([+-]\d+\.\d\d) \| (\d+\.\d) \| (\d+\.\d) \| (\d+) of (\d+) \| ([^|]*) \|$", line)
        if m:
            rows[float(m[1])] = (float(m[4]), float(m[5]), float(m[6]), int(m[7]), int(m[8]), m[9].strip())
    own = shelf_plan["own_depths_m"]
    assert sorted(rows) == own
    worst = np.asarray(x["margin_worst_db"])
    for i, z in enumerate(own):
        mg, rch, far, n_held, n_in, _ = rows[z]
        assert mg == pytest.approx(x["margin_at_range_worst_db"][i], abs=0.006)
        assert rch == pytest.approx(x["reach_by_own_depth_m"][i] / 1e3, abs=0.051)
        assert far == pytest.approx(x["farthest_range_held_by_own_depth_m"][i] / 1e3, abs=0.051)
        k = sum(1 for v in shelf_plan["ranges_m"] if 0 < x["farthest_range_held_by_own_depth_m"][i] and v <= x["farthest_range_held_by_own_depth_m"][i])
        assert (n_held, n_in) == (int((worst[i][:k] >= 0.0).sum()), k)
    assert [z for z, v in rows.items() if "RECOMMENDED" in v[5]] == [r["own_depth_m"]]
    assert [z for z, v in rows.items() if v[5].startswith("margin")] == [mp["own_depth_m"]]
    # the margin against range at 5 and 33 m (the shallowest and the chosen/farthest-held depth; 13 m's lone lobe fell below 0 dB at D-360) is printed
    for z in (5.0, 33.0):
        line = next(l for l in out.splitlines() if l.startswith(f"| {z:g} | ") and l.count("|") == len(shelf_plan["ranges_m"]) + 2)
        vals = [float(v) for v in line.strip("|").split("|")[1:]]
        assert vals == pytest.approx(list(worst[own.index(z)]), abs=0.006)


def test_the_worked_example_quotes_the_plan(shelf_plan):
    """docs/handoff/EXAMPLES.md section 13: every figure in its tables of candidate depths is the committed plan's, and its
    margin-against-range rows are the planner's grid."""
    text = EXAMPLES.read_text()
    sec = text.split("## 13. Own depth by reach", 1)[1].split("\n## ", 1)[0]
    P = json.loads(PLAN_JSON.read_text())["builds"]["popoto_face_3x32"]["plans"]["shelf_100m_sand"]
    x = P["classes"]["xl_auv"]
    rows = re.findall(r"^\| (\d+) m \| ([+-]\d+\.\d\d) dB \| ([+-]\d+\.\d\d) dB \| ([+-]\d+\.\d\d) dB \| ([+-]\d+\.\d\d) dB \| (\d+\.\d\d) km \| (\d+\.\d\d) km \|", sec, re.M)
    assert len(rows) >= 3
    for z, free, f, noise, mg, reach, far in rows:
        k = P["own_depths_m"].index(float(z))
        assert float(free) == pytest.approx(x["free_field_margin_db"], abs=0.006)
        assert float(f) == pytest.approx(x["factor_at_range_worst_db"][k], abs=0.006)
        assert float(noise) == pytest.approx(x["free_field_margin_db"] + x["factor_at_range_worst_db"][k], abs=0.006)
        assert float(mg) == pytest.approx(x["margin_at_range_worst_db"][k], abs=0.006)
        assert float(reach) == pytest.approx(x["reach_by_own_depth_m"][k] / 1e3, abs=0.006)
        assert float(far) == pytest.approx(x["farthest_range_held_by_own_depth_m"][k] / 1e3, abs=0.006)
    assert {float(r[0]) for r in rows} >= {5.0, 13.0, 33.0}
    grid, own = np.asarray(shelf_plan["classes"]["xl_auv"]["margin_worst_db"]), shelf_plan["own_depths_m"]
    n = 0
    for line in sec.splitlines():
        m = re.match(r"^\| (\d+) m \(range\) \|(.*)\|$", line)
        if m:
            vals = [float(v) for v in m[2].split("|")]
            assert vals == pytest.approx(list(grid[own.index(float(m[1]))]), abs=0.006)
            n += 1
    assert n == 3
    assert f"**{x['recommended']['own_depth_m']:g} m**" in sec and f"{x['recommended']['reach_m'] / 1e3:.2f} km" in sec
    assert "tools/popoto_depth_planner.py --build popoto_face_3x32 --environment shelf_100m_sand --by-depth xl_auv" in sec
    assert "depthplan.by_own_depth" in sec and "OWN_DEPTH_RULE" in sec
