"""What stacked rows gain against the site's reverberation: an opt-in of the depth planner, the performance surface
term and the coverage picture (`reverberation_rows_gain`; depthplan.rows_gain_against_reverberation). The default is
bound A, 0 dB (D-227's assumption: reverberation arrives by the echo's own multipath; ours), and every default output
is as before.

The figures checked against are the trade study's (docs/design/popoto_trade_study.json, `rows_measurement`; ours,
simulated with the bistatic reverberation generator, one site, 3 pings; run again on 2026-12-03 with the projector at the
bottom centre of the face, D-321): today's chain gains 2.47 dB (2 rows) and 3.44 dB (3 rows; 3.38 before) against the shelf's
reverberation, and with that gain the +5 dB class's farthest range held (gaps allowed; reach before sonar-9c0x) from the 3 x 32 face at the own depth of its best 12 km margin (33 m; 5 m with
the projector at [4, 0, 0]) moves from 1.78 km (bound A) to 5.68 km (4.90 to 8.80 km before D-321; 2.56 to 8.02 km under
legacy_d36). The gain is an input, not physics of the code.

"""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from gpusonar import buildspec as bs
from gpusonar import coverage, depthplan
from gpusonar import reverb_budget as rb

ROOT = Path(__file__).resolve().parents[2]
STUDY = json.loads((ROOT / "docs" / "design" / "popoto_trade_study.json").read_text())["rows_measurement"]
SHIPPED_PLANS = json.loads((ROOT / "docs" / "design" / "popoto_depth_planner.json").read_text())["builds"]
SHELF = "shelf_100m_sand"


@pytest.fixture(scope="module")
def shelf3():
    """The 3 x 32 face over the shelf: the default plan and the plan with the study's measured gain (one cache: the
    factor and the reverberation level do not depend on the rows' gain)."""
    # D-256: the shipped face sends the 2 s hyperbolic sweep; the study's figures held here (docs/design/popoto_trade_study.json,
    # `shelf_with_measured_gain`, and the reaches below) are of the grid's 1 s linear sweep, stated here, on the build as it is
    # otherwise (D-293's `hull_span_m: 100.0`, D-321's projector: the study was run again with both on 2026-12-03;
    # `shelf3_shipped` below tests the shipped 2 s sweep).
    spec = copy.deepcopy(bs.load("popoto_face_3x32"))
    spec["projector"]["waveform"] = {"type": "lfm", "duration_s": 1.0, "window_alpha": 0.1}
    d = bs.derive(spec)
    env = next(e for e in bs.environments_of(spec) if e["name"] == SHELF)
    classes = bs.target_classes_of(spec, range_m=12000.0)
    cache = {}
    g = STUDY["subsets"]["3"]["chain_gain_db"]
    plans = {"default": depthplan.plan(d, env, classes, cache=cache),
             "none": depthplan.plan(d, env, classes, cache=cache, reverberation_rows_gain="none"),
             "measured": depthplan.plan(d, env, classes, cache=cache, reverberation_rows_gain=g),
             "incoherent": depthplan.plan(d, env, classes, cache=cache, reverberation_rows_gain="incoherent")}
    return d, env, classes, plans, g


def test_settings_resolve():
    det3 = {"rows": 3, "rows_gain_db": 3.99}
    det1 = {"rows": 1, "rows_gain_db": 0.0}
    assert depthplan.rows_gain_against_reverberation(None, det3)[0] == 0.0
    assert depthplan.rows_gain_against_reverberation("none", det3)[0] == 0.0
    assert depthplan.rows_gain_against_reverberation("incoherent", det3)[0] == 3.99
    assert depthplan.rows_gain_against_reverberation(2.5, det3)[0] == 2.5
    assert depthplan.rows_gain_against_reverberation(2.5, det1)[0] == 0.0           # one row: nothing to gain
    assert depthplan.rows_gain_against_reverberation("incoherent", det1)[0] == 0.0
    for bad in ("coherent", -1.0, float("nan"), True, [3.0]):
        with pytest.raises(ValueError, match="reverberation_rows_gain"):
            depthplan.rows_gain_against_reverberation(bad, det3)


def test_incoherent_is_the_detectors_own_rows_gain():
    """`incoherent` = buildspec.detection's rows gain (the rows' reverberation as independent looks, as the noise):
    4.02 dB for three rows of 32 and 2.56 for two since D-349 (3.99 and 2.54 before; the study's `chain_rows_gain_db_against_noise`), below bound B's
    10 log10(rows), and above the measured 3.47 / 2.49 dB (the rows' reverberation is partly correlated)."""
    for rows, spec in ((3, "popoto_face_3x32"), (2, "popoto_face_2x32")):
        det = bs.detection(bs.derive(bs.load(spec)))
        g = depthplan.rows_gain_against_reverberation("incoherent", det)[0]
        assert g == pytest.approx(STUDY["chain_rows_gain_db_against_noise"][str(rows)], abs=0.01)
        assert STUDY["subsets"][str(rows)]["chain_gain_db"] < g < 10.0 * np.log10(rows)


@pytest.fixture(scope="module")
def shelf3_shipped():
    """The 3 x 32 face as shipped (D-256: the 2 s hyperbolic sweep), the default plan and "none": what
    docs/design/popoto_depth_planner.json holds."""
    spec = bs.load("popoto_face_3x32")          # as shipped: the projector at the bottom centre of the face (D-321); the
    d = bs.derive(spec)                         # committed files were run again there (popoto_depth_planner.json, 2026-12-03)
    env = next(e for e in bs.environments_of(spec) if e["name"] == SHELF)
    classes = bs.target_classes_of(spec, range_m=12000.0)
    cache = {}
    return {"default": depthplan.plan(d, env, classes, cache=cache), "none": depthplan.plan(d, env, classes, cache=cache, reverberation_rows_gain="none")}


def test_default_plan_is_unchanged(shelf3_shipped):
    """Bound A by default: the plan with no setting, with "none", and the shipped docs/design/popoto_depth_planner.json
    agree (the shipped file's numbers to 1e-9 relative), and the reverberation block states 0 dB as before."""
    P = shelf3_shipped
    a, n = P["default"], P["none"]
    assert a["reverberation"]["rows_gain_against_reverberation_db"] == 0.0
    assert "rows_gain_against_reverberation" not in a["reverberation"]
    shipped = SHIPPED_PLANS["popoto_face_3x32"]["plans"][SHELF]
    for name, c in a["classes"].items():
        np.testing.assert_array_equal(c["margin_worst_db"], n["classes"][name]["margin_worst_db"])
        r, s = c["recommended"], shipped["classes"][name]["recommended"]
        for k in ("own_depth_m", "margin_db", "reach_m", "margin_noise_only_db", "reach_noise_only_m", "factor_db"):
            assert r[k] == pytest.approx(s[k], rel=1e-9, abs=1e-12), (name, k)
        assert r["limited_by"] == s["limited_by"]
        np.testing.assert_allclose(c["margin_at_range_worst_db"], shipped["classes"][name]["margin_at_range_worst_db"], rtol=1e-9, atol=1e-12)


def test_measured_gain_moves_the_reach_as_the_study_reports(shelf3):
    """With the study's measured 3.47 dB the +5 dB class's reach from the 3 x 32 face over the shelf moves from bound A's
    1.78 km to 2.56 km (the farthest range held, gaps allowed; continuous coverage 0 -> 2.56 km) at the same own depth of the best
    12 km margin (33 m), and its margin at 12 km from -5.53 to -4.81 dB. Before D-349 (budget 1e-3): 3.44 dB, 1.78 -> 5.68 km,
    -5.25 -> -4.53 dB
    (docs/design/popoto_trade_study.json, shelf_with_measured_gain, run again at the bottom-centre projector, D-321; before:
    3.38 dB, 4.90 -> 8.80 km at 5 m, -2.95 -> -2.24 dB). The ship, noise-limited, barely moves."""
    _, _, _, P, g = shelf3
    want = STUDY["shelf_with_measured_gain"]["3x32"]
    # sonar-9c0x (the owner, 2026-12-04): the class is held at 12 km at no own depth, so the planner now RECOMMENDS the depth of
    # the farthest reach; the trade study's bound A is the best 12 km margin, which the plan keeps as `margin_planned`. Changed
    # 2026-12-04, said plainly: these pins read `recommended` before and read `margin_planned` now, with the same numbers.
    for bound, plan in (("A", P["default"]), ("chain_measured", P["measured"])):
        assert plan["classes"]["xl_auv"]["recommended"]["criterion"] == "reach"
        assert plan["classes"]["xl_auv"]["recommended"]["reach_m"] >= plan["classes"]["xl_auv"]["margin_planned"]["reach_m"]
        r = depthplan.at_range_of_interest(plan["classes"]["xl_auv"])
        w = want["xl_auv"][bound]
        # the study's `reach_m` was written before reach meant continuous coverage (the owner, 2026-12-04): it is the farthest
        # range held, gaps allowed, which the plan now names `farthest_range_held_m` (changed, said plainly: read reach_m before)
        # D-349: the study's rows block was run again and now writes both fields (continuous `reach_m`, `farthest_range_held_m`)
        assert r["own_depth_m"] == w["own_depth_m"] and r["farthest_range_held_m"] == w["farthest_range_held_m"], (bound, r["farthest_range_held_m"], w)
        assert r["reach_m"] == w["reach_m"], (bound, r["reach_m"], w)
        assert r["margin_db"] == pytest.approx(w["margin_db"], abs=0.01)
    assert P["default"]["classes"]["xl_auv"]["margin_planned"]["farthest_range_held_m"] == pytest.approx(1780.0)   # 4900 m before D-321
    # D-349 (2e-4 a ping), said plainly: 5680 -> 2560 m (the 5.68 km lobe is no longer held); 8800 m before D-321
    assert P["measured"]["classes"]["xl_auv"]["margin_planned"]["farthest_range_held_m"] == pytest.approx(2560.0)
    # continuous coverage at 33 m (sonar-9c0x): none at all with bound A (the first range, 1.0 km, is not held), 2.56 km with
    # the measured gain; the depth of the largest reach: 57 and 13 m (1.78 and 5.68 km; 49 m both, 1.78 and 6.46 km, before D-349)
    assert P["default"]["classes"]["xl_auv"]["margin_planned"]["reach_m"] == 0.0
    assert P["measured"]["classes"]["xl_auv"]["margin_planned"]["reach_m"] == pytest.approx(2560.0)
    # D-349, said plainly: the depth of the largest reach moves, (49 m, 1.78 km) -> (57 m, 1.78 km) with bound A and
    # (49 m, 6.46 km) -> (13 m, 5.68 km) with the measured gain; D-360 (cal_s350e7, measured 3.52 dB): (13 m, 5.68 km) -> (49 m, 5.68 km)
    assert tuple(P["default"]["classes"]["xl_auv"]["recommended"][f] for f in ("own_depth_m", "reach_m")) == (57.0, 1780.0)
    assert tuple(P["measured"]["classes"]["xl_auv"]["recommended"][f] for f in ("own_depth_m", "reach_m")) == (49.0, 5680.0)
    assert P["default"]["classes"]["xl_auv"]["margin_planned"]["own_depth_m"] == 33.0                      # 5 m before D-321
    assert P["measured"]["reverberation"]["rows_gain_against_reverberation_db"] == g
    assert P["measured"]["reverberation"]["rows_gain_against_reverberation"]["setting"] == g
    ship_a, ship_m = (P[k]["classes"]["ship"]["recommended"]["margin_db"] for k in ("default", "measured"))
    assert 0.0 <= ship_m - ship_a <= 1.0 and ship_m == pytest.approx(want["ship"]["chain_measured"]["margin_db"], abs=0.01)
    # never above noise-only, never below bound A, at every own depth and range
    for name, c in P["measured"]["classes"].items():
        m, a = np.asarray(c["margin_worst_db"]), np.asarray(P["default"]["classes"][name]["margin_worst_db"])
        assert np.all(m >= a - 1e-12)
        r = c["recommended"]
        assert r["margin_db"] <= r["margin_noise_only_db"] + 1e-12
    # The incoherent gain (4.02 dB) is above the measured (3.47 dB), so its margins are never lower. Changed for D-349, said plainly:
    # this compared the two `recommended` margins, which since sonar-9c0x sit at the depth of the largest reach (here 13 m with the
    # measured gain, another depth with the incoherent) and are not comparable; it held by coincidence before D-349. It now compares
    # the best 12 km margins (`margin_planned`, as the pins above), and every own depth and range besides.
    inc = P["incoherent"]["classes"]["xl_auv"]
    assert inc["margin_planned"]["margin_db"] >= P["measured"]["classes"]["xl_auv"]["margin_planned"]["margin_db"]
    assert np.all(np.asarray(inc["margin_worst_db"]) >= np.asarray(P["measured"]["classes"]["xl_auv"]["margin_worst_db"]) - 1e-12)


def test_surface_term_takes_the_same_setting(shelf3):
    """buildspec.performance's surface term: the default as before; with g, one row's SNR is combine(SNR + G, SRR + g) - G
    and srr_db stays one row's."""
    d, env, classes, _, g = shelf3
    xl = [c for c in classes if c["name"] == "xl_auv"]
    a = bs.performance(d, environment=env, own_depth_m=65.0, classes=xl)["surface"]
    n = bs.performance(d, environment=env, own_depth_m=65.0, classes=xl, reverberation_rows_gain="none")["surface"]
    b = bs.performance(d, environment=env, own_depth_m=65.0, classes=xl, reverberation_rows_gain=g)["surface"]
    assert a == n and "rows_gain_against_reverberation_db" not in a and b["rows_gain_against_reverberation_db"] == g
    G = bs.detection(d)["rows_gain_db"]
    ca, cb = a["classes"]["xl_auv"], b["classes"]["xl_auv"]
    assert ca["srr_db"] == cb["srr_db"] and ca["snr_noise_only_db"] == cb["snr_noise_only_db"]
    for r, srr in ca["srr_db"].items():
        n_db = ca["snr_noise_only_db"][r]
        assert cb["snr_db"][r] == pytest.approx(float(rb.with_reverberation(n_db + G, srr + g) - G), abs=1e-9)
        assert cb["snr_db"][r] >= ca["snr_db"][r]


def test_coverage_picture_takes_the_gain():
    """The C++ coverage picture: `rows_gain_against_reverberation_db` adds g to the echo over reverberation; absent or 0
    the field is bit for bit the default; a negative or non-number value is refused."""
    sand = {"speed": 1650.0, "density": 1.9, "attenuation": 0.8}
    cfg = {"budget": {"source_level_db": 197.0, "noise_spectrum_db": 51.5, "array_gain_db": 15.0, "absorption_db_per_km": 0.32},
           "bottom": sand, "reverberation": {"items": [{"mu_db": -27.0}], "frequency_hz": 5000.0, "rows_gain_db": 3.99}}
    sonar = {"f_centre": 5000.0, "bandwidth": 2000.0, "pulse": 1.0, "beam_integral": 0.05}
    w, r = coverage.water([0.0, 100.0], [1500.0, 1500.0]), [2000.0, 6000.0, 12000.0]
    f0 = coverage.field(w, 100.0, 50.0, [40.0], r, cfg, sonar)
    cfg["reverberation"]["rows_gain_against_reverberation_db"] = 0.0
    fz = coverage.field(w, 100.0, 50.0, [40.0], r, cfg, sonar)
    np.testing.assert_array_equal(f0["snr_0db_target_db"], fz["snr_0db_target_db"])
    cfg["reverberation"]["rows_gain_against_reverberation_db"] = 3.38
    f3 = coverage.field(w, 100.0, 50.0, [40.0], r, cfg, sonar)
    n, s0 = f0["snr_noise_only_0db_target_db"][0], f0["snr_0db_target_db"][0]
    srr = -10.0 * np.log10(10.0 ** (-(s0 + 3.99) / 10.0) - 10.0 ** (-(n + 3.99) / 10.0))      # one row's, from the default
    assert np.allclose(f3["snr_0db_target_db"][0], rb.with_reverberation(n + 3.99, srr + 3.38) - 3.99, atol=1e-6)
    assert np.all(f3["snr_0db_target_db"][0] > s0) and np.all(f3["snr_0db_target_db"][0] <= n + 1e-9)
    assert coverage.cpp_options(cfg)["reverb_rows_gain_against_reverb_db"] == 3.38
    for bad in (-1.0, "incoherent"):
        cfg["reverberation"]["rows_gain_against_reverberation_db"] = bad
        with pytest.raises(ValueError, match="rows_gain_against_reverberation_db"):
            coverage.cpp_options(cfg)


def test_a_builds_coverage_block_writes_the_setting_only_when_asked():
    spec = bs.load("popoto_face_3x32")
    default = coverage.of_build(spec, {"environment": SHELF})
    assert "rows_gain_against_reverberation_db" not in default["reverberation"]
    assert coverage.of_build(spec, {"environment": SHELF, "reverberation_rows_gain": "none"}) == default
    inc = coverage.of_build(spec, {"environment": SHELF, "reverberation_rows_gain": "incoherent"})
    assert inc["reverberation"]["rows_gain_against_reverberation_db"] == pytest.approx(bs.detection(bs.derive(spec))["rows_gain_db"], abs=0.01)
    assert coverage.of_build(spec, {"environment": SHELF, "reverberation_rows_gain": 3.38})["reverberation"]["rows_gain_against_reverberation_db"] == 3.38
    one = coverage.of_build(bs.load("popoto_face_1x32"), {"environment": SHELF, "reverberation_rows_gain": 3.38})
    assert "rows_gain_against_reverberation_db" not in one["reverberation"]
    with pytest.raises(ValueError, match="reverberation_rows_gain"):
        coverage.of_build(spec, {"environment": SHELF, "reverberation_rows_gain": "coherent"})
    with pytest.raises(ValueError, match="environment"):
        coverage.of_build(spec, {"environment": SHELF, "rows_gain": 3.0})


def test_reach_limited_by_says_what_limits_the_reach(shelf3):
    """D-227's defect: `limited_by` is judged at the range of interest (12 km), so it reads "noise" for the +5 dB class over
    the shelf although reverberation cut its farthest range held from 8.02 km (noise only) to 1.78 km at its own depth of 33 m (10.36 to 4.90 km at
    5 m with the projector at [4, 0, 0], before D-321). `reach_limited_by` judges the
    same rule (the term costs more than 3 dB) at the reported reach. The existing fields are as before (the test above)."""
    d, env, classes, P, _ = shelf3
    xl = P["default"]["classes"]["xl_auv"]["margin_planned"]          # the best 12 km margin's depth (33 m); sonar-9c0x recommends by reach
    assert xl["limited_by"] == "noise" and xl["reach_limited_by"] == "reverberation"
    assert xl["farthest_range_held_m"] == 1780.0 and xl["reach_noise_only_m"] == 8020.0     # 4900 and 10360 m before D-321
    assert xl["reach_m"] == 0.0                         # continuous coverage (sonar-9c0x): the first range, 1.0 km, is not held at 33 m
    assert P["default"]["classes"]["ship"]["recommended"]["reach_limited_by"] == "noise"      # 12.7 km, the grid's end
    noise = depthplan.plan(d, env, classes, cache={}, reverberation=False)
    assert all("reach_limited_by" not in c["recommended"] and "limited_by" not in c["recommended"] for c in noise["classes"].values())
    rr = np.asarray(P["default"]["ranges_m"])
    for key in ("default", "measured"):
        for name, c in P[key]["classes"].items():
            r = c["recommended"]
            k_own = P[key]["own_depths_m"].index(r["own_depth_m"])
            k = int(np.argmin(np.abs(rr - r["reach_m"]))) if r["reach_m"] > 0 else 0
            cost = noise["classes"][name]["margin_worst_db"][k_own][k] - c["margin_worst_db"][k_own][k]
            assert r["reach_limited_by"] == ("reverberation" if cost > 3.0 else "noise"), (key, name, cost)
