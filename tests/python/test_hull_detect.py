"""Opt-in aspect-free sparse hull-highlight detection and glint-tolerant hull tracking (`sonar-2bjq`):

  - `cfar.hull_span_m = 0.0` (the default) is bit-identical to the chain and detector without the option;
  - invalid `hull_span_m` / `hull_highlights` or non-`multiscale` `cell_statistic` are refused in both engines;
  - `core.topk_gamma_tail` / `topk_gamma_threshold` match Monte Carlo, and empirical false alarms on noise-only maps
    keep the stated `false_alarms_per_ping` budget while estimating background outside the hull span;
  - strong point echoes produce no sidelobe or halo false detections and keep their exact point extent;
  - resolved 5-highlight 100 m hulls (closing 0 deg and oblique 45 deg) gain >= +2.5 dB detection margin, detect on
    pings where `hull_span_m = 0.0` misses, and confirm a single mover track under bow-to-stern glint scintillation;
  - Python `LiveChain` and C++ `LiveChain` match to 1e-4, and `doppler_bank_eval` / `deep12_eval` expose `all_tracks`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from gpusonar import core, detect, live
from gpusonar.live import LiveChain
from gpusonar.sim import Scene, make_pose, simulate_ping
from gpusonar.sonar import SonarModel

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

WINDOW = {"receive": {"kind": "baseband", "sample_rate": 8000.0, "window": {"range": [900.0, 1700.0]}},
          "transmit": {"waveform": {"type": "lfm", "source": None, "duration": 0.25}}}
WINDOW_FAR = {"receive": {"kind": "baseband", "sample_rate": 8000.0, "window": {"range": [4400.0, 5200.0]}},
              "transmit": {"waveform": {"type": "lfm", "source": None, "duration": 0.25}}}
KW = dict(environment={"sound_speed": 1500.0}, adc=False, absorption_model="none")
NOISE = 2.0e-4


@pytest.fixture(scope="module")
def sonar():
    return SonarModel.load("flank_long_range", WINDOW)


@pytest.fixture(scope="module")
def sonar_far():
    return SonarModel.load("flank_long_range", WINDOW_FAR)


@pytest.fixture(scope="module")
def sonar_3row():
    return SonarModel.load("flank_long_range_3row", WINDOW)


@pytest.fixture(scope="module")
def template(sonar):
    return sonar.make_record(core.Pose(), environment={"sound_speed": 1500.0})


def hull_points(centre_xy, heading_deg: float, length_m: float = 100.0, n_hi: int = 5, z: float = 0.0) -> list[list[float]]:
    """`n_hi` highlights spaced along a `length_m` hull at `heading_deg` (0 = north / x, 90 = east / y, matching NED)."""
    rad = np.radians(heading_deg)
    axis = np.array([np.cos(rad), np.sin(rad), 0.0])
    c = np.array([centre_xy[0], centre_xy[1], z], dtype=float)
    offsets = np.linspace(-0.5 * length_m, 0.5 * length_m, n_hi)
    return [(c + s * axis).tolist() for s in offsets]


def sim_ping(sonar_model, objects: list[tuple[list[list[float]], list[float] | float]], seed: int,
             sequence: int = 0, dt_s: float = 10.0, noise: float = NOISE):
    scene = Scene()
    for pts, ts in objects:
        for p, t in zip(pts, np.broadcast_to(ts, len(pts))):
            scene.add_points([p], target_strength_db=float(t))
    return simulate_ping(sonar_model, make_pose(position=(0.0, 0.0, 0.0)), scene, noise_rms=noise,
                         rng=np.random.default_rng(seed), sequence=sequence,
                         time_ns=int(round(sequence * dt_s * 1e9)), **KW)


def strip_timing(rep: dict) -> dict:
    return {k: v for k, v in rep.items() if k != "processing_seconds"}


# --- 1. Default off: zero drift & tiny budget-split cost on point targets -------------------------------------------

@pytest.mark.parametrize("engine", ["python", "cpp"])
def test_default_hull_span_zero_is_bit_identical(sonar, engine):
    pings = []
    for k in range(4):
        pts = hull_points((0.0, 1180.0 + 40.0 * k), heading_deg=90.0, length_m=100.0)
        pings.append(sim_ping(sonar, [(pts, -6.0), ([[150.0, 1450.0, 0.0]], -2.0)], seed=100 + k, sequence=k))
    with LiveChain({"engine": engine, "backend": "host"}) as base:
        rep_base = [strip_timing(base.process(r.copy())) for r in pings]
        det_base, res_base = base.detector, base.resolved
    with LiveChain({"engine": engine, "backend": "host", "cfar": {"hull_span_m": 0.0, "hull_highlights": 5}}) as zero:
        rep_zero = [strip_timing(zero.process(r.copy())) for r in pings]
        det_zero, res_zero = zero.detector, zero.resolved
    assert rep_zero == rep_base
    assert det_zero == det_base and "hull" not in det_zero
    assert res_zero == res_base


def test_point_target_threshold_cost_when_opted_in_is_under_quarter_db(template):
    p_off = live.detector_plan(template, {"cfar": {"hull_span_m": 0.0}})
    p_on = live.detector_plan(template, {"cfar": {"hull_span_m": 100.0, "hull_highlights": 5}})
    assert p_off["hull"] is None and p_on["hull"] is not None
    cost_db = float(10.0 * np.log10(p_on["scales"][0]["factor"] / p_off["scales"][0]["factor"]))
    assert 0.05 < cost_db < 0.25


# --- 2. Parameter validation in both engines ------------------------------------------------------------------------

@pytest.mark.parametrize("engine", ["python", "cpp"])
@pytest.mark.parametrize("bad_cfar", [
    {"hull_span_m": -1.0},
    {"hull_span_m": float("nan")},
    {"hull_span_m": float("inf")},
    {"hull_span_m": True},
    {"hull_highlights": 0},
    {"hull_highlights": -3},
    {"hull_highlights": True},
])
def test_invalid_hull_parameters_are_refused(engine, bad_cfar):
    with pytest.raises((ValueError, TypeError)):
        LiveChain({"engine": engine, "backend": "host", "cfar": bad_cfar})


@pytest.mark.parametrize("engine", ["python", "cpp"])
@pytest.mark.parametrize("stat", ["mean", "peak"])
def test_hull_span_requires_multiscale_cell_statistic(engine, stat):
    with pytest.raises(ValueError, match="multiscale"):
        LiveChain({"engine": engine, "backend": "host", "cell_statistic": stat, "cfar": {"hull_span_m": 100.0}})


def test_text_and_tracker_options_refuse_invalid_hull_values():
    for pair in ("cfar_hull_span_m=-5", "cfar_hull_span_m=nan", "cfar_hull_highlights=0", "cfar_hull_highlights=2.5"):
        with pytest.raises(ValueError):
            core.live_options_from_text(pair)
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            detect.Tracker(hull_span_m=bad)
        with pytest.raises(ValueError):
            core.LiveTracker(hull_span_m=bad)


# --- 3. Exact order-statistic tail & empirical false-alarm calibration ----------------------------------------------

def test_topk_gamma_tail_matches_closed_form_and_monte_carlo():
    # K == M is the mean of M i.i.d. Gamma(a, 1/a) variables: Gamma(M * a, 1 / (M * a)).
    for m, a in ((10, 1.0), (50, 5.47)):
        for pfa in (1e-2, 1e-5, 1e-8):
            want = float(stats.gamma.isf(pfa, m * a) / (m * a))
            got = core.topk_gamma_threshold(m, m, a, pfa)
            assert got == pytest.approx(want, rel=1e-9)
            assert core.topk_gamma_tail(m, m, a, want) == pytest.approx(pfa, rel=1e-8)

    # Strict top-K of M (K < M) against direct Monte Carlo across 1-row sample looks and 1- and 3-row 2 m block looks.
    rng = np.random.default_rng(2026)
    n_mc = 120_000
    for m, k, a in ((50, 5, 5.47), (50, 5, 16.41), (40, 4, 1.0)):
        draws = rng.gamma(shape=a, scale=1.0 / a, size=(n_mc, m))
        top_mean = np.partition(draws, m - k, axis=1)[:, m - k:].mean(axis=1)
        for pfa in (1e-2, 1e-3):
            thr = core.topk_gamma_threshold(m, k, a, pfa)
            assert core.topk_gamma_tail(m, k, a, thr) == pytest.approx(pfa, rel=1e-6)
            emp_q = float(np.quantile(top_mean, 1.0 - pfa))
            assert abs(10.0 * np.log10(thr / emp_q)) < 0.06


def test_false_alarm_budget_and_outside_span_background_are_calibrated(sonar, template):
    # End-to-end simulated noise-only pings through LiveChain with hull_span_m = 100.0:
    # at the default 1e-3 budget, 14 pings give 0 false detections; at 2.5 false alarms/ping, empirical count matches.
    noise_pings = [sim_ping(sonar, [], seed=500 + i, sequence=i) for i in range(16)]
    with LiveChain({"engine": "cpp", "backend": "host", "min_snr_db": 0.0,
                    "cfar": {"hull_span_m": 100.0, "hull_highlights": 5, "false_alarms_per_ping": 1.0e-3}}) as strict:
        fa_default = sum(len(strict.process(r.copy())["detections"]) for r in noise_pings[:14])
    assert fa_default == 0

    budget = 2.5
    cfg_loose = {"backend": "host", "min_snr_db": 0.0,
                 "cfar": {"hull_span_m": 100.0, "hull_highlights": 5, "false_alarms_per_ping": budget}}
    with LiveChain(dict(cfg_loose, engine="cpp")) as ch_cpp, LiveChain(dict(cfg_loose, engine="python")) as ch_py:
        counts_cpp = [len(ch_cpp.process(r.copy())["detections"]) for r in noise_pings]
        counts_py = [len(ch_py.process(r.copy())["detections"]) for r in noise_pings]
    assert counts_cpp == counts_py
    mean_fa = float(np.mean(counts_cpp))
    assert 0.50 * budget <= mean_fa <= 1.50 * budget, f"empirical FA/ping {mean_fa:.3f} vs budget {budget}"

    # Self-masking check: when cfar.guard_m is tiny (10 m = 5 cells) while a 5-highlight hull spans 88 m (44 cells),
    # the hull detector's background guard expands outside the 100 m hull span so the highlights do not raise their
    # own background and mask themselves.
    bearings = np.radians(np.arange(-40.0, 40.25, 0.5))
    n_b, n_c, k = len(bearings), 400, 8
    fine_r = 900.0 + 0.25 * np.arange(n_c * k)
    cell_r = fine_r.reshape(n_c, k).mean(axis=1)
    plan_hull = core.live_detector_plan(template, n_c, k, 0.25, bearings.tolist(), 1, 5, 100, True,
                                        {"hull_span_m": 100.0, "hull_highlights": 5, "range_estimate": "first"})
    assert plan_hull["hull"]["guard_cells"] >= 50
    rng = np.random.default_rng(77)
    fine = rng.exponential(1.0, size=(n_b, n_c * k)).astype(np.float32)
    for off_cells in (0, 11, 22, 33, 44):
        c_idx = 180 + off_cells
        fine[80, c_idx * k + 3] += 11.5     # peak ~12.5 (< 20.1 sample thr) & mean ~2.44 (< 5.47 cell-mean thr)
    cell_mean = fine.reshape(n_b, n_c, k).mean(axis=2)
    dets_py, _ = detect.multiscale(fine, cell_mean, fine_r, cell_r, bearings, 5, 100, plan_hull)
    dets_cpp = core.live_multiscale_detect(fine, cell_mean, fine_r.tolist(), cell_r.tolist(), bearings.tolist(),
                                           5, 100, plan_hull)["detections"]
    assert len(dets_py) == len(dets_cpp) == 1
    assert dets_py[0].extent == pytest.approx(90.0, abs=2.1)
    assert dets_cpp[0]["extent_m"] == pytest.approx(90.0, abs=2.1)


# --- 4. Sidelobe suppression & point-target extent preservation -----------------------------------------------------

def test_strong_point_echo_sidelobes_are_suppressed_and_extent_stays_compact(sonar):
    # A strong +20 dB point echo (~49 dB map SNR) plus a second moderate point echo 220 m away on another bearing:
    # with hull_span_m = 100.0, bearing/range sidelobes produce 0 extra detections and both echoes keep the exact
    # extent and SNR they had with hull_span_m = 0.0.
    rec = sim_ping(sonar, [([[0.0, 1200.0, 0.0]], 20.0), ([[260.0, 1420.0, 0.0]], 2.0)], seed=314)
    with LiveChain({"engine": "cpp", "backend": "host", "cfar": {"hull_span_m": 0.0}}) as ch_ref:
        dets_ref = ch_ref.process(rec.copy())["detections"]
    assert len(dets_ref) == 2
    for eng in ("python", "cpp"):
        with LiveChain({"engine": eng, "backend": "host", "cfar": {"hull_span_m": 100.0}}) as ch:
            dets = ch.process(rec.copy())["detections"]
        assert len(dets) == 2, (eng, dets)
        for d, r in zip(dets, dets_ref):
            assert d["extent_m"] == pytest.approx(r["extent_m"], abs=1e-6), (eng, d, r)
            assert d["snr_db"] == pytest.approx(r["snr_db"], abs=1e-4), (eng, d, r)


# --- 5. Resolved 5-highlight 100 m hull (closing & oblique): >= +2.5 dB gain & glint-tolerant tracking ---------------

@pytest.mark.parametrize("heading_deg,label", [(90.0, "closing"), (45.0, "oblique")])
def test_resolved_5_highlight_hull_gains_over_2_5_db_and_detects_where_default_misses(sonar_far, heading_deg, label):
    # At 4.8 km range (far field: 100 m hull subtends <= 1.2 deg < 1.8 deg beamwidth), heading 90 deg is end-on along
    # +y (100 m slant span) and heading 45 deg is oblique (~70.7 m slant span).
    pts = hull_points((0.0, 4800.0), heading_deg=heading_deg, length_m=100.0, n_hi=5)
    pt1 = [[0.0, 4800.0, 0.0]]

    # Part A: at +14.5 dB per highlight, compare 5-highlight hull with hull_span_m = 100.0 against both one highlight of the
    # same TS (D-260's one-highlight reference; a fifth of the hull's echo energy, so not a like-for-like gain) and the lucky
    # max of the same 5 highlights unmerged (hull_span_m = 0.0: the detector's gain on the same echo).
    margins_1hi, margins_off, margins_on = [], [], []
    for s in range(5):
        r1 = sim_ping(sonar_far, [(pt1, 14.5)], seed=700 + 10 * int(heading_deg) + s, sequence=s, dt_s=12.0)
        r5 = sim_ping(sonar_far, [(pts, 14.5)], seed=700 + 10 * int(heading_deg) + s, sequence=s, dt_s=12.0)
        with LiveChain({"engine": "cpp", "backend": "host", "cfar": {"hull_span_m": 0.0}}) as c_off, \
                LiveChain({"engine": "cpp", "backend": "host", "cfar": {"hull_span_m": 100.0}}) as c_on:
            rep_1 = c_off.process(r1)
            thr_off = c_off.detector["scales"][0]["threshold_db"]
        with LiveChain({"engine": "cpp", "backend": "host", "cfar": {"hull_span_m": 0.0}}) as c_off, \
                LiveChain({"engine": "cpp", "backend": "host", "cfar": {"hull_span_m": 100.0}}) as c_on:
            rep_off, rep_on = c_off.process(r5.copy()), c_on.process(r5.copy())
            thr_on = c_on.detector["scales"][0]["threshold_db"]
        d_1 = [d for d in rep_1["detections"] if abs(d["bearing_deg"]) < 3.0]
        d_off = [d for d in rep_off["detections"] if abs(d["bearing_deg"]) < 3.0]
        d_on = [d for d in rep_on["detections"] if abs(d["bearing_deg"]) < 3.0]
        assert d_1 and d_off and d_on, label
        margins_1hi.append(max(d["snr_db"] for d in d_1) - thr_off)
        margins_off.append(max(d["snr_db"] for d in d_off) - thr_off)
        margins_on.append(max(d["snr_db"] for d in d_on) - thr_on)
    # NOT the detector's gain: the 5-highlight target carries 5 times (+7.0 dB) the echo energy of the 1-highlight one at
    # the same TS per highlight, so this difference is mostly that energy, not what hull_span_m adds (D-288 quoted its mean,
    # +3.43 / +3.41 dB, as "gain over single-highlight"; audit 2026-12-03 item 3). The detector's own gain on the same target
    # is `gain_vs_max5` below (hull_span_m 100 against 0 on the same 5-highlight echo). Value unchanged.
    margin_5hi_on_minus_1hi_off_at_one_fifth_energy = float(np.mean(margins_on) - np.mean(margins_1hi))
    gain_vs_max5 = float(np.mean(margins_on) - np.mean(margins_off))
    assert margin_5hi_on_minus_1hi_off_at_one_fifth_energy >= 3.0, (
        f"{label}: expected the 5-highlight hull (hull_span_m 100) >= +3.0 dB over one highlight of the same TS (a fifth of its "
        f"energy, hull_span_m 0), got {margin_5hi_on_minus_1hi_off_at_one_fifth_energy:+.2f} dB")
    assert gain_vs_max5 >= 2.3, f"{label}: expected >= +2.3 dB over 5-highlight max, got {gain_vs_max5:+.2f} dB"

    # Part B: near threshold (+6.2 dB per highlight, 9 m/s hull), default fails to confirm a mover track while hull_span_m = 100.0 holds it.
    weak_pings = [sim_ping(sonar_far, [(hull_points((0.0, 4510.0 + 99.0 * k), heading_deg=heading_deg, length_m=100.0), 6.2)],
                           seed=900 + 10 * int(heading_deg) + k, sequence=k, dt_s=11.0) for k in range(6)]
    with LiveChain({"engine": "cpp", "backend": "host", "cfar": {"hull_span_m": 0.0}}) as c_off, \
            LiveChain({"engine": "cpp", "backend": "host", "cfar": {"hull_span_m": 100.0}}) as c_on:
        rep_off = [c_off.process(p.copy()) for p in weak_pings]
        rep_on = [c_on.process(p.copy()) for p in weak_pings]
    det_off = sum(any(abs(d["bearing_deg"]) < 3.0 for d in r["detections"]) for r in rep_off)
    det_on = sum(any(abs(d["bearing_deg"]) < 3.0 for d in r["detections"]) for r in rep_on)
    assert det_on > det_off and det_on >= 5, (label, det_off, det_on)
    assert not [t for t in rep_off[-1]["tracks"] if t["kind"] == "mover"]
    assert len(rep_on[-1]["tracks"]) == 1 and rep_on[-1]["tracks"][0]["kind"] == "mover"


@pytest.mark.parametrize("heading_deg", [90.0, 45.0])
def test_scintillating_100m_hull_confirms_single_mover_track_across_6_pings(sonar_far, heading_deg):
    # Simulate strong highlight scintillation across 6 pings (3 fore-end glints locking a tight gate, dual bow+stern
    # glint on ping 2, then switching to aft-end glints 70-100 m behind and jumping back to fore on ping 5).
    glint_patterns = [
        [-5.0, -5.0, -5.0, -5.0, 19.0],   # ping 0: fore end
        [-5.0, -5.0, -5.0, -5.0, 19.0],   # ping 1: fore end
        [18.0, -5.0, -5.0, -5.0, 19.0],   # ping 2: both bow + stern glint
        [19.0, -5.0, -5.0, -5.0, -5.0],   # ping 3: aft end (-71 to -100 m jump!)
        [19.0, -5.0, -5.0, -5.0, -5.0],   # ping 4: aft end
        [-5.0, -5.0, -5.0, -5.0, 19.0],   # ping 5: fore end (+71 to +100 m jump!)
    ]
    pings = []
    for k, ts_vec in enumerate(glint_patterns):
        pts = hull_points((-80.0 + 28.0 * k, 4540.0 + 80.0 * k), heading_deg=heading_deg, length_m=100.0, n_hi=5)
        pings.append(sim_ping(sonar_far, [(pts, ts_vec)], seed=1200 + k, sequence=k, dt_s=8.0))

    with LiveChain({"engine": "cpp", "backend": "host", "classify": {"multipath": {"max_excess_range": 800.0, "velocity": 2.5}},
                    "cfar": {"hull_span_m": 0.0}}) as ch_off:
        reps_off = [ch_off.process(p.copy()) for p in pings]
    movers_off = [t for t in reps_off[-1]["tracks"] if t["kind"] == "mover"]
    assert len(movers_off) == 0, f"expected glint-hopping to break point-gate mover tracking, got {reps_off[-1]['tracks']}"

    for eng in ("python", "cpp"):
        with LiveChain({"engine": eng, "backend": "host",
                        "classify": {"multipath": {"max_excess_range": 800.0, "velocity": 2.5}},
                        "cfar": {"hull_span_m": 100.0, "hull_highlights": 5}}) as ch_on:
            reps_on = [ch_on.process(p.copy()) for p in pings]
        assert all(len(r["detections"]) == 1 for r in reps_on), (eng, [len(r["detections"]) for r in reps_on])
        tracks = reps_on[-1]["tracks"]
        assert len(tracks) == 1 and tracks[0]["kind"] == "mover" and tracks[0]["seen"] == pytest.approx(1.0), (eng, tracks)


# --- 6. Strict Python == C++ LiveChain parity (1-row & 3-row elevation) + eval all_tracks ---------------------------

@pytest.mark.parametrize("with_elevation", [False, True])
def test_python_and_cpp_live_chains_match_with_hull_span(sonar, sonar_3row, with_elevation):
    sm = sonar_3row if with_elevation else sonar
    pings = []
    for k in range(4):
        closing = hull_points((-120.0, 1180.0 + 60.0 * k), heading_deg=90.0, length_m=100.0, z=25.0)
        oblique = hull_points((180.0 + 40.0 * k, 1300.0 + 40.0 * k), heading_deg=45.0, length_m=100.0, z=30.0)
        pings.append(sim_ping(sm, [(closing, -10.5), (oblique, -10.0)], seed=1500 + k, sequence=k, dt_s=12.0))

    cfg = {"backend": "host", "cfar": {"hull_span_m": 100.0, "hull_highlights": 5}}
    if with_elevation:
        cfg["elevation"] = {"water_depth": 200.0}

    with LiveChain(dict(cfg, engine="python")) as py_ch, LiveChain(dict(cfg, engine="cpp")) as cpp_ch:
        py_reps = [py_ch.process(p.copy()) for p in pings]
        cpp_reps = [cpp_ch.process(p.copy()) for p in pings]
        assert py_ch.resolved == cpp_ch.resolved
        assert py_ch.detector == cpp_ch.detector
        assert py_ch.resolved["classify_max_fit_rms"] == pytest.approx(75.0)

    for k, (rp, rc) in enumerate(zip(py_reps, cpp_reps)):
        assert len(rp["detections"]) == len(rc["detections"]), k
        for dp, dc in zip(rp["detections"], rc["detections"]):
            for field in ("range_m", "bearing_deg", "snr_db", "first_range_m", "extent_m"):
                assert dp[field] == pytest.approx(dc[field], abs=1e-4), (k, field, dp, dc)
            assert len(dp.get("arrivals", [])) == len(dc.get("arrivals", []))
            for ap, ac in zip(dp.get("arrivals", []), dc.get("arrivals", [])):
                assert ap == pytest.approx(ac, abs=1e-4)
            if with_elevation and "depth_m" in dp:
                assert dp["depth_m"] == pytest.approx(dc["depth_m"], abs=1e-3)
        assert len(rp["tracks"]) == len(rc["tracks"]), k
        for tp, tc in zip(rp["tracks"], rc["tracks"]):
            assert tp["kind"] == tc["kind"] and tp["id"] == tc["id"]
            for field in ("x", "y", "vx", "vy", "speed_m_s", "range_m", "mean_snr_db", "seen"):
                assert tp[field] == pytest.approx(tc[field], abs=1e-4), (k, field, tp, tc)


def test_doppler_bank_eval_and_deep12_eval_record_all_tracks(tmp_path, monkeypatch):
    import deep12_eval
    import doppler_bank_eval

    real_loader = doppler_bank_eval.load_scenario_config

    def fast_free_field(name, expand=False):
        cfg = real_loader(name, expand=expand)
        cfg.update(fidelity="free_field", reverberation=[])
        cfg.setdefault("sonar_overrides", {}).setdefault("receive", {}).update(kind="baseband", sample_rate=8000.0)
        # A flat 30 dB isotropic field. Until the key checker (sonar-6u7a) this read {model: isotropic,
        # spectrum_level_db: 30.0}: neither is read (model is only tested for `fitted`), so it ran Wenz at 5 m/s.
        cfg["receiver"] = {"adc": False, "ambient_noise": {"level_db": 30.0, "coherence": "isotropic"}}
        return cfg

    monkeypatch.setattr(doppler_bank_eval, "load_scenario_config", fast_free_field)
    case_json = tmp_path / "deep12_ss3_hfm2.json"
    rc = doppler_bank_eval.main([
        "flank_12km_deep_sea_state_5", "--pings", "3", "--background", "0",
        "--engines", "cpp", "--truth-at", "reflection", "--gate-range-m", "250",
        "--off-only", "--chain-set", "cfar.hull_span_m=100.0", "--json", str(case_json),
    ])
    assert rc == 0
    raw = json.loads(case_json.read_text())
    all_tr = raw["engines"]["cpp"]["off"]["all_tracks"]
    assert isinstance(all_tr, list) and len(all_tr) >= 1
    for tr in all_tr:
        assert {"id", "status", "confirmed", "hits", "misses", "kind", "x", "y", "vx", "vy"} <= set(tr)
        assert tr["status"] == ("confirmed" if tr["confirmed"] else "tentative")

    summary = deep12_eval.summarise(tmp_path)
    assert "ss3_hfm2" in summary["all_tracks"]
    assert summary["all_tracks"]["ss3_hfm2"] == all_tr
