"""Claims printed beside their evidence (audit 2026-12-03). FLK-3 stays "met" and the sea-state-5 alternate stays a working
alternate, as the owner set them; these tests pin, beside each claim, what it rests on and what was not measured, so the
evidence cannot drift from the files it is read from:

- FLK-3: seeds, pings, hits out of pings per case, target-free pings, the measured own depth, the excluded site and why, and
  the planner's own depth per class per site with "not run" where one depth for both classes was never run
  (tools/reference_plan.py: flk3_evidence; printed in docs/DESIGN.md by tools/design_report.py).
- The sea-state-5 source pair: 0.19 m apart (owner-approved; axis and spacing unconfirmed) and its off-axis loss.
- The hull detector's false-alarm evidence and costs, the depth figure's assumptions, the wake-hop wording, the record-format
  reader, and the real-data calibration notes.
"""
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))


def tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def text(rel):
    return (ROOT / rel).read_text()


def flat(s):
    return " ".join(s.split())


@pytest.fixture(scope="module")
def rp():
    return tool("reference_plan")


@pytest.fixture(scope="module")
def X(rp):
    """A small stand-in for reference_plan.twelve_km_by_site() (which takes over a minute): the measured cases as that function
    takes them from doppler_deep12_eval.json, and three sites: one measured deep site, one where both classes share a depth,
    and the excluded shadow site."""
    M = json.loads(text("docs/tasks/doppler_deep12_eval.json"))
    acc = M["acceptance"]
    alt = acc.get("candidate_ss5_hfm4p203") or acc["alternate"]
    rows = {("deep_no_bottom_return", "large_submerged"): {"own_depth_m": 245.0},
            ("deep_no_bottom_return", "ship"): {"own_depth_m": 225.0},
            ("shelf_100m_sand", "large_submerged"): {"own_depth_m": 5.0},
            ("shelf_100m_sand", "ship"): {"own_depth_m": 5.0},
            ("summer_60m_mud_profile", "large_submerged"): {"own_depth_m": 38.0},
            ("summer_60m_mud_profile", "ship"): {"own_depth_m": 5.0}}
    return {"designs": {"baseline": {"measured": acc["baseline"]}, "alternate": {"measured": alt}},
            "sites": ["deep_no_bottom_return", "shelf_100m_sand", "summer_60m_mud_profile"], "rows": rows,
            "alternate_rows": {}, "shadow_sites": ["summer_60m_mud_profile"]}


def test_flk3_evidence_data(rp, X):
    E = rp.flk3_evidence(X)
    b, a = E["measured"]["baseline"], E["measured"]["alternate"]
    assert (b["case"], a["case"]) == ("ss3_baseline", "ss5_hfm4p203")
    assert b["seeds"] == a["seeds"] == 1
    # hits out of pings per target, as doppler_deep12_eval.json holds them (D-260: 6 pings a case)
    assert all(n == 6 for _, n in b["hits"].values()) and all(n == 6 for _, n in a["hits"].values())
    # run again with the projector at the bottom centre (D-321; job 6b11d909eac0109646acabb5): oblique 4 -> 5 of 6
    assert a["hits"]["closing"] == (5, 6) and a["hits"]["oblique"] == (5, 6)
    assert (b["target_free_pings"], b["false_detections"]) == (4, 0)
    assert (a["target_free_pings"], a["false_detections"]) == (4, 0)
    # the measured scenes hold the array at one depth (225 m) for every target
    assert b["own_depth_m"] == a["own_depth_m"] == 225.0
    assert "summer_60m_mud_profile" in E["excluded"] and "Q55" in E["excluded"]["summer_60m_mud_profile"]
    assert E["sites"]["deep_no_bottom_return"]["one_depth_for_both"] == "not run"
    assert E["sites"]["shelf_100m_sand"]["one_depth_for_both"] == "the same depth"
    assert E["sites"]["deep_no_bottom_return"]["baseline_own_depth_m"] == {"large_submerged": 245.0, "ship": 225.0}


def test_flk3_evidence_text(rp, X):
    t = rp.flk3_evidence_text(X)
    # sonar-esy9: "about 3000 pings are needed; one seed gives no spread" is replaced by the measured count and the five
    # seeds on the deployed chain (docs/tasks/audit_measurements.json; test_the_measured_false_alarms_and_seeds_are_said_beside_met)
    for s in ("Evidence behind \"met\"", "1 seed", "`closing` 5 of 6 pings", "`oblique` 5 of 6 pings",
              "0 false detections in 4 target-free pings", "own depth 225 m for every target",
              "`summer_60m_mud_profile` (", "(one depth for both classes: not run)", "False alarms at the default budget, measured",
              "Five seeds on the deployed chain"):
        assert s in t, s
    assert "about 3000 pings are needed" not in t


def test_design_md_prints_the_evidence_beside_met():
    d = text("docs/DESIGN.md")
    row = next(ln for ln in d.splitlines() if ln.startswith("| FLK-3 |"))
    assert row.rstrip().endswith("|")
    # D-360 (`cal_s350e7` + `tail_span_m: 60.0`): FLK-3 is `met` (`4 in 10000` SS3 `9.15e-04 <= 1e-3`, `3 in 10000` SS5 `7.75e-04 <= 1e-3`).
    assert "yes (within accepted non-shadow scope): **Evidence behind \"met\"" in row
    # The owner, 2026-12-09: FLK-3 reads "partly met" (range errors with real-site summer profiles; tools/design_report.py FLK3_PROFILE_PARTIAL).
    assert "**partly (the owner, 2026-12-09): met on the constant-speed case" in row
    assert "**partly: detection yes (within accepted non-shadow scope); false alarms NO at the deep 12 km site**" not in row
    pooled = json.loads(text("docs/tasks/audit_measurements.json"))["false_alarm"]["flank_face_3x32"]["pings"]
    for s in ("1 seed", "4 target-free pings", "not run", f"{pooled} target-free pings", "4 in 10000", "3 in 10000",
              "falsealarm_5scv", "summer_60m_mud_profile"):
        assert s in row, s
    assert "D-257 / Q67" not in d and "<= 2.5" not in d


def test_ss5_pair_spacing_and_off_axis_loss():
    pc = tool("projector_candidates")
    (pair,) = [s for s in pc.SOURCE_ARRAYS if s["model"] == "2 x Massa TR-1075D"]   # superseded 2026-12-03, kept as history
    assert pair["spacing_m"] == 0.19 and "unconfirmed" in pair["axis"]
    expect = {(30, 4.0e+3): -3.1, (30, 5.0e+3): -5.3, (30, 6.0e+3): -8.7,
              (60, 4.0e+3): -14.4, (60, 5.0e+3): -16.4, (60, 6.0e+3): -6.4}
    for (ang, f), db in expect.items():
        got = pc.pair_array_factor_db(0.19, f, ang)
        assert round(got, 1) == db, (ang, f, got)
        assert pc.pair_array_factor_db(0.19, f, -ang) == pytest.approx(got)
        # the same formula written out: in-phase pair, c = 1500 m/s
        assert got == pytest.approx(20 * math.log10(abs(math.cos(math.pi * 0.19 * f * math.sin(math.radians(ang)) / 1500.0))))
    assert pc.pair_array_factor_db(0.19, 5.0e+3, 0) == pytest.approx(0.0)
    for s in ("-3.1 / -5.3 / -8.7 dB at +/-30 deg", "-14.4 / -16.4 / -6.4 dB at +/-60 deg"):
        assert s in pair["note"]
    assert pair["superseded"] and "SUPERSEDED" in pair["note"]
    y = flat(text("configs/builds/flank_face_3x32_ss5.yaml"))
    assert "0.19 m" in y and "unconfirmed" in y and "-16.4" in y and "SUPERSEDED" in y
    assert "-16.4" in text("README.md") and "superseded" in flat(text("README.md")).lower()


def test_no_code_path_reads_the_pair_spacing_except_its_report():
    """The spacing is a candidate's description: nothing in the core or the configs reads it, so moving 0.15 -> 0.19 moves no
    simulated or processed result."""
    hits = []
    for p in list((ROOT / "python").rglob("*.py")) + list((ROOT / "libs").rglob("*.[ch]pp")) + list((ROOT / "configs").rglob("*.yaml")):
        if "spacing_m" in p.read_text(errors="ignore") and "source_array" in p.read_text(errors="ignore"):
            hits.append(p)
    assert hits == []


def test_hull_span_evidence_and_costs_beside_the_default():
    dep = flat(text("configs/deploy/flank_vehicle.yaml"))
    for s in ("D-288", "D-293", "Q67", "0 in 4", "3000", "ss3_baseline", "ss5_hfm4p203", "100 m", "52.2"):
        assert s in dep, s
    row = next(ln for ln in text("docs/DEPLOYMENT.md").splitlines() if "`chain.cfar.hull_span_m`" in ln)
    for s in ("3000", "52.2", "100 m", "D-293"):
        assert s in row, s
    for rel in ("tools/reference_plan.py", "tools/design_report.py", "README.md", "python/gpusonar/buildspec.py"):
        t = text(rel)
        assert "D-257 / Q67" not in t and "<= 2.5" not in t, rel


def test_depth_figure_states_its_assumptions():
    t = flat(text("docs/tasks/DEPTH_RANGE.md"))
    assert "What the 12 km pre-mission profile figure assumed" in t
    for s in ("148.8", "16.4", "109 m", "7 to 29 m"):
        assert s in t, s
    r = flat(text("README.md"))
    assert "109 m" in r


def test_wording_corrections():
    r = flat(text("README.md"))
    # D-297 keeps one false mover (seed 42): the hop rule demotes wake-hop movers, it does not remove every one
    assert "eliminat" not in r.lower()
    assert "demotes" in r
    # the 1.0.0 reader checks only the major version and does not validate waveform_type (libs/io/src/record_file.cpp)
    rf = flat(text("docs/RECORD_FORMAT.md"))
    assert "binary rejects `waveform_type = 4`" not in rf
    assert "does **not** reject a `1.1.0` file" in rf


@pytest.mark.parametrize("name", ["open_4hydrophone_watermark_uacr", "open_array_32plus_swellex96",
                                  "open_fls_multifreq_oculus_aris", "open_sas_insas_picmus"])
def test_calibration_json_carries_its_limits(name):
    d = json.loads(text(f"docs/calibration/{name}.json"))
    notes = d.get("notes_2026_12_03")
    assert isinstance(notes, dict) and notes


def test_the_alternates_five_seeds_are_said_beside_met(rp, X):
    """D-325 (the owner, 2026-12-03): the sea-state-5 alternate held on D-260's one seed; over seeds 61 to 65 it holds `closing`
    on 21 of 30 and `oblique` on 19 of 30 pings and fails the acceptance at seed 62 (docs/tasks/face3x40_deep12_eval.json). The
    evidence beside FLK-3's "met" says so, from the file."""
    t = rp.alternate_five_seeds_text()
    assert "over 5 seeds" in t and "`closing` 21 of 30 pings" in t and "`oblique` 19 of 30 pings" in t
    assert "fails at seed 62" in t and "rests on D-260's one seed (D-325)" in t
    assert t in rp.flk3_evidence_text(X)                         # sonar-esy9: the deployed chain's five seeds follow it
    assert t.strip() in (ROOT / "docs" / "DESIGN.md").read_text()


def test_the_measured_false_alarms_and_seeds_are_said_beside_met(rp, X):
    """sonar-esy9 (docs/tasks/audit_measurements.json): the false-alarm count on the deployed chain at the deep site, its exact
    interval and what it says of `false_alarms_per_ping <= 0.001`; the five seeds with and without the hull scale; one own
    depth for both classes. Each number from the file; the text is in DESIGN.md beside "met"."""
    A = json.loads(text("docs/tasks/audit_measurements.json"))
    t = rp.flk3_evidence_text(X)
    for b, r in A["false_alarm"].items():
        assert f"`{b}` at sea state" in t and f"{r['found']} false detections in {r['pings']} target-free pings" in t, b
        assert f"95 % upper bound {r['rate_upper_95_one_sided']:.1e} a ping" in t, b
        if r["rate_95"][0] > 1e-3:
            assert f"exact interval {r['rate_95'][0]:.1e} to {r['rate_95'][1]:.1e}" in t and "contradicts `false_alarms_per_ping <= 0.001`" in t, b
    for b, arms in A["deep12"]["runs"].items():
        on, off = arms["hull"], arms["nohull"]
        assert f"`closing` {on['targets']['closing']['detected']} of 30, `oblique` {on['targets']['oblique']['detected']} of 30" in t, b
        assert f"without the hull scale (the same records): `closing` {off['targets']['closing']['detected']} of 30, " \
               f"`oblique` {off['targets']['oblique']['detected']} of 30 pings" in t, b
    for b, pl in A["planner"].items():
        assert f"both together best at {pl['together_own_depth_m']:.0f} m" in t, b
    d = flat(text("docs/DESIGN.md"))
    assert flat(rp.false_alarm_text()) in d and flat(rp.audit_measurements_text()) in d
