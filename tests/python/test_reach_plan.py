"""The depth planner's own-depth rule (sonar-9c0x; the owner, 2026-12-04: "i think you can set the depth in the shelf case for
maximum reach as long as its clear how to calculate or plan that with an exampel/documentation/implementation").

The rule (gpusonar.depthplan.OWN_DEPTH_RULE, choose_own_depth): the recommended own depth is the one with the best worst-depth
margin at the range of interest, unless that best margin is negative at every own depth; then it is the own depth with the
farthest reach, by the trade study's existing `--plan-by reach` definition (sonar-b1p0, D-294). The plan names the criterion
and keeps the margin-planned and reach-planned depths beside it.

Held here: the rule on synthetic grids (both branches, the boundary, the ties); that the reach rule is the trade study's one
(not a second definition); that the committed plan (docs/design/popoto_depth_planner.json) follows the rule entry by entry, and
that every class held at its range of interest keeps the plan it had (`recommended` == `margin_planned`); the shelf `xl_auv`
case planned again equals the committed entry and its chosen depth is the argmax of reach over the planner's grid; the
runnable example (`tools/popoto_depth_planner.py --by-depth`) prints the planner's own answer; and the worked example in
docs/handoff/EXAMPLES.md quotes the plan's numbers.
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
EXAMPLES = ROOT / "docs" / "handoff" / "EXAMPLES.md"
sys.path.insert(0, str(ROOT / "tools"))


def tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RR = np.array([1000.0, 2000.0, 3000.0, 4000.0, 5000.0])
I_R = 4                                                   # the range of interest: the last range


# --- the rule on synthetic grids -----------------------------------------------------------------------------------------

def test_negative_everywhere_at_the_range_of_interest_switches_to_reach():
    m = np.array([[3.0, 2.0, -1.0, -2.0, -3.0],          # 0: best margin at 5 km (-3.0), reach 2 km
                  [5.0, 4.0, 3.0, 1.0, -6.0],            # 1: reach 4 km, worse at 5 km
                  [-1.0, -1.0, -1.0, -1.0, -4.0]])       # 2: nothing held
    k, crit = depthplan.choose_own_depth(m, RR, I_R)
    assert (k, crit) == (1, depthplan.CRITERION_REACH)
    assert depthplan.best_by_margin(m, I_R) == 0


def test_held_somewhere_keeps_the_margin_criterion_and_zero_counts_as_held():
    m = np.array([[3.0, 2.0, 1.0, 0.5, 0.0],             # exactly 0 dB at 5 km: held, reach 5 km
                  [9.0, 9.0, 9.0, 9.0, -0.1]])
    assert depthplan.choose_own_depth(m, RR, I_R) == (0, depthplan.CRITERION_MARGIN)
    m2 = np.array([[1.0, 1.0, 1.0, 1.0, -5.0], [8.0, 8.0, 8.0, 8.0, 2.0], [9.0, 9.0, 9.0, 9.0, 1.0]])
    assert depthplan.choose_own_depth(m2, RR, I_R) == (1, depthplan.CRITERION_MARGIN)       # the margin, not the reach, decides


def test_reach_ties_go_to_the_interpolated_crossing_then_the_margin_then_the_shallower():
    a = np.array([[2.0, 2.0, 1.0, -9.0, -9.0],           # reach 3 km, crossing 3.1 km
                  [2.0, 2.0, 9.0, -1.0, -9.0]])          # reach 3 km, crossing 3.9 km
    assert depthplan.best_by_reach(a, RR, I_R) == 1
    b = np.array([[2.0, 2.0, 1.0, -1.0, -8.0],           # same reach and crossing, worse at 5 km
                  [2.0, 2.0, 1.0, -1.0, -7.0]])
    assert depthplan.best_by_reach(b, RR, I_R) == 1
    c = np.array([[2.0, 2.0, 1.0, -1.0, -7.0]] * 3)       # a full tie: the shallowest (the first)
    assert depthplan.best_by_reach(c, RR, I_R) == 0
    d = np.full((3, 5), -2.0)
    d[:, I_R] = [-5.0, -3.0, -4.0]                        # nothing held anywhere: the best margin at the range of interest
    assert depthplan.best_by_reach(d, RR, I_R) == 1 == depthplan.best_by_margin(d, I_R)


def _trade_study_reach_rule_before_sonar_9c0x(m, own, rr, i_r):
    """tools/popoto_trade_study.py `_best(plan_by='reach')` as it was written in sonar-b1p0 (D-294), copied unchanged: the
    definition the planner adopts, kept here to show it is the same one and not a second."""
    def score(j: int):
        idx = np.flatnonzero(m[j] >= 0.0)
        if not idx.size:
            return (0.0, 0.0, float(m[j, i_r]))
        last = int(idx[-1])
        grid_r = float(rr[last])
        interp_r = grid_r
        if last + 1 < len(rr) and m[j, last] > m[j, last + 1]:
            interp_r += float((rr[last + 1] - rr[last]) * m[j, last] / (m[j, last] - m[j, last + 1]))
        return (grid_r, interp_r, float(m[j, i_r]))
    return max(range(len(own)), key=score)


def test_the_reach_rule_is_the_trade_studys_plan_by_reach():
    t = tool("popoto_trade_study")
    rng = np.random.default_rng(9)
    rr = np.linspace(1000.0, 12700.0, 17)
    own = np.arange(22.0)
    for trial in range(300):
        m = rng.normal(0.0, 6.0, size=(22, 17)) - np.linspace(0.0, 1.5 * (trial % 7), 17)
        if trial % 5 == 0:
            m = np.round(m)                               # ties on the grid
        want = _trade_study_reach_rule_before_sonar_9c0x(m, own, rr, 16)
        assert depthplan.best_by_reach(m, rr, 16) == want
        assert t._best(m, own, rr, 16, plan_by="reach")["_k"] == want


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
        own, at, reach = P["own_depths_m"], np.asarray(c["margin_at_range_worst_db"]), np.asarray(c["reach_by_own_depth_m"])
        r, mp, rp = c["recommended"], c["margin_planned"], c["reach_planned"]
        where = (build, site, name)
        assert mp["own_depth_m"] == own[int(np.argmax(at))] and mp["margin_db"] == at.max(), where
        assert rp["reach_m"] == reach.max(), where
        if at.max() >= 0.0:
            assert r["criterion"] == depthplan.CRITERION_MARGIN, where
            assert {k: v for k, v in r.items() if k != "criterion"} == mp, where       # a class held keeps its plan, every field
        else:
            assert r["criterion"] == depthplan.CRITERION_REACH, where
            assert r["own_depth_m"] == rp["own_depth_m"] and r["reach_m"] == reach.max() and r["margin_db"] == rp["margin_db"], where
            assert r["reach_m"] >= mp["reach_m"], where
        n[r["criterion"]] += 1
    assert n[depthplan.CRITERION_REACH] > 0 and n[depthplan.CRITERION_MARGIN] > 0


def test_the_shelf_xl_auv_case_is_planned_by_reach_on_the_shipped_face():
    """Over the 100 m shelf the +5 dB class is held at 12 km at no own depth on the 3 x 32 face: the plan is by reach, and the
    chosen depth is the argmax of reach over the planner's own-depth grid; the margin-planned depth is kept beside it."""
    c = json.loads(PLAN_JSON.read_text())["builds"]["popoto_face_3x32"]["plans"]["shelf_100m_sand"]
    P, x = c, c["classes"]["xl_auv"]
    assert max(x["margin_at_range_worst_db"]) < 0.0
    assert x["recommended"]["criterion"] == "reach"
    reach = x["reach_by_own_depth_m"]
    assert x["recommended"]["own_depth_m"] == P["own_depths_m"][int(np.argmax(reach))]
    assert x["recommended"]["reach_m"] == max(reach) > x["margin_planned"]["reach_m"]
    assert x["margin_planned"]["own_depth_m"] != x["recommended"]["own_depth_m"]
    for other in ("ship", "large_submerged"):                    # held at 12 km there: unchanged criterion
        assert P["classes"][other]["recommended"]["criterion"] == "margin_at_range_of_interest"


@pytest.fixture(scope="module")
def shelf_plan():
    spec = bs.load("popoto_face_3x32")
    env = next(e for e in bs.environments_of(spec) if e["name"] == "shelf_100m_sand")
    return depthplan.plan(bs.derive(spec), env, bs.target_classes_of(spec, range_m=12000.0))


def test_the_shelf_plan_now_equals_the_committed_entry(shelf_plan):
    committed = json.loads(PLAN_JSON.read_text())["builds"]["popoto_face_3x32"]["plans"]["shelf_100m_sand"]["classes"]
    for name, c in shelf_plan["classes"].items():
        for key in ("recommended", "margin_planned", "reach_planned", "reach_by_own_depth_m", "margin_at_range_worst_db"):
            assert json.loads(json.dumps(c[key], default=float)) == committed[name][key], (name, key)     # bit for bit
    x = shelf_plan["classes"]["xl_auv"]
    k = int(np.argmax(x["reach_by_own_depth_m"]))
    worst = np.asarray(x["margin_worst_db"])
    assert depthplan.best_by_reach(worst, shelf_plan["ranges_m"], shelf_plan["ranges_m"].index(12000.0)) == k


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
        m = re.match(r"\| (\d+) \| ([+-]\d+\.\d\d) \| ([+-]\d+\.\d\d) \| ([+-]\d+\.\d\d) \| (\d+\.\d) \| (\d+) of (\d+) \| ([^|]*) \|$", line)
        if m:
            rows[float(m[1])] = (float(m[4]), float(m[5]), m[8].strip(), int(m[6]), int(m[7]))
    assert sorted(rows) == shelf_plan["own_depths_m"]
    for z, mg, rch in zip(shelf_plan["own_depths_m"], x["margin_at_range_worst_db"], x["reach_by_own_depth_m"]):
        assert rows[z][0] == pytest.approx(mg, abs=0.006) and rows[z][1] == pytest.approx(rch / 1e3, abs=0.051)
    assert [z for z, v in rows.items() if "RECOMMENDED" in v[2]] == [r["own_depth_m"]]
    # what the reach rests on, printed: at the recommended depth the margin is >= 0 at the reach and how many nearer ranges
    worst = np.asarray(x["margin_worst_db"])
    k = shelf_plan["own_depths_m"].index(r["own_depth_m"])
    n_in = sum(1 for v in shelf_plan["ranges_m"] if v <= r["reach_m"])
    assert rows[r["own_depth_m"]][3:] == (int((worst[k][:n_in] >= 0.0).sum()), n_in)
    assert [z for z, v in rows.items() if v[2].startswith("margin")] == [mp["own_depth_m"]]
    # the shelf's other classes are held at 12 km: the plan text marks no "by reach" for them
    assert "(by reach; best margin at" in out and out.count("(by reach; best margin at") == 1


def test_the_worked_example_quotes_the_plan():
    """docs/handoff/EXAMPLES.md, *Own depth by reach*: every figure in its table of candidate depths is the committed plan's."""
    text = EXAMPLES.read_text()
    sec = text.split("## 13. Own depth by reach", 1)[1].split("\n## ", 1)[0]
    P = json.loads(PLAN_JSON.read_text())["builds"]["popoto_face_3x32"]["plans"]["shelf_100m_sand"]
    x = P["classes"]["xl_auv"]
    rows = re.findall(r"^\| (\d+) m \| ([+-]\d+\.\d\d) dB \| ([+-]\d+\.\d\d) dB \| ([+-]\d+\.\d\d) dB \| ([+-]\d+\.\d\d) dB \| (\d+\.\d\d) km \|", sec, re.M)
    assert len(rows) >= 3
    for z, free, f, noise, mg, reach in rows:
        k = P["own_depths_m"].index(float(z))
        assert float(free) == pytest.approx(x["free_field_margin_db"], abs=0.006)
        assert float(f) == pytest.approx(x["factor_at_range_worst_db"][k], abs=0.006)
        assert float(noise) == pytest.approx(x["free_field_margin_db"] + x["factor_at_range_worst_db"][k], abs=0.006)
        assert float(mg) == pytest.approx(x["margin_at_range_worst_db"][k], abs=0.006)
        assert float(reach) == pytest.approx(x["reach_by_own_depth_m"][k] / 1e3, abs=0.006)
    zs = {float(r[0]) for r in rows}
    assert {x["recommended"]["own_depth_m"], x["margin_planned"]["own_depth_m"]} <= zs
    assert f"**{x['recommended']['own_depth_m']:g} m**" in sec and f"{x['recommended']['reach_m'] / 1e3:.2f} km" in sec
    assert "tools/popoto_depth_planner.py --build popoto_face_3x32 --environment shelf_100m_sand --by-depth xl_auv" in sec
    assert "depthplan.by_own_depth" in sec and "OWN_DEPTH_RULE" in sec
