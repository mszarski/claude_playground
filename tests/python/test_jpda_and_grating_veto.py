"""Multi-target JPDA association, SNR-adaptive bearing sigma (sonar-tlc) and sub-band grating-lobe veto (sonar-68e)."""

import hashlib
import json

import numpy as np
import pytest

import gpusonar as gs
from gpusonar import classify, detect, live
from gpusonar.live import LiveChain
from gpusonar.sim import Scene, make_pose, simulate_ping
from gpusonar.sonar import SonarModel

core = gs.core


def _report_hash(reports: list[dict]) -> str:
    lines = "\n".join(
        json.dumps({k: v for k, v in r.items() if k != "processing_seconds"}, allow_nan=False, sort_keys=True)
        for r in reports
    )
    return hashlib.sha256(lines.encode()).hexdigest()


def _popoto_grating_pings(pitch_m: float, waveform: dict, strong_bearing_deg: float, n_pings: int = 5):
    """Simulate a 32-element Popoto stave steered over [-60, +60] deg with a bright target (+20 dB TS) whose 6 kHz
    grating lobe aliases beyond -42 deg, plus a weaker real target (+4 dB TS) at +50 deg."""
    overrides = {
        "array": {"count": 32, "pitch": pitch_m},
        "transmit": {"waveform": waveform},
        "receive": {"sample_rate": 24000.0, "window": {"range": [120.0, 480.0]}},
    }
    sonar = SonarModel.load("popoto_long_range", overrides)
    records = []
    th_s = np.radians(strong_bearing_deg)
    th_w = np.radians(50.0)
    r_s0, r_w0 = 250.0, 340.0
    for k in range(n_pings):
        t = 2.0 * k
        # Array axis is +x (North), boresight is +y (East): bearing theta from +y towards +x -> (R sin th, R cos th).
        xs = r_s0 * np.sin(th_s) + 1.8 * t
        ys = r_s0 * np.cos(th_s) + 0.4 * t
        xw = r_w0 * np.sin(th_w) - 1.5 * t
        yw = r_w0 * np.cos(th_w) + 0.5 * t
        scene = (
            Scene()
            .add_points([[xs, ys, 20.0]], velocity=(1.8, 0.4, 0.0), target_strength_db=20.0)
            .add_points([[xw, yw, 20.0]], velocity=(-1.5, 0.5, 0.0), target_strength_db=4.0)
        )
        rec = simulate_ping(
            sonar,
            make_pose(position=(0.0, 0.0, 20.0)),
            scene,
            environment={"sound_speed": 1500.0},
            noise_rms=3.0e-3,
            adc=False,
            absorption_model="none",
            time_ns=int(round(t * 1e9)),
            sequence=k,
            rng=np.random.default_rng(100 + k),
        )
        records.append(rec)
    return records


def test_defaults_remain_bit_identical_when_jpda_and_grating_veto_are_off():
    """When association is not 'jpda', bearing_sigma_snr is False, and grating_veto is off (None, False, or
    {enabled: False}), option dicts and report JSON hashes are bit-for-bit identical to the default chain."""
    assert "tracker_jpda_pd" not in live.cpp_chain_options({})
    assert "tracker_jpda_clutter_density" not in live.cpp_chain_options({})
    assert "tracker_bearing_sigma_snr" not in live.cpp_chain_options({})
    assert "grating_veto" not in live.cpp_chain_options({})
    cpp_opts = json.loads(core.LiveChainCpp(live.cpp_chain_options({})).options())
    assert not any(k.startswith("grating_veto") for k in cpp_opts)
    assert "tracker_jpda_pd" not in cpp_opts
    assert "tracker_bearing_sigma_snr" not in cpp_opts

    recs = _popoto_grating_pings(
        0.15,
        {"type": "hfm", "f_start": 4.0e+3, "f_stop": 6.0e+3, "duration": 0.04, "source_level_db_rms": 197.0},
        strong_bearing_deg=56.0,
        n_pings=2,
    )
    base_cfg = {"bearings_deg": [-60.0, 60.0, 1.0], "backend": "host"}
    for engine in ("python", "cpp"):
        with LiveChain(dict(base_cfg, engine=engine)) as c_def:
            r_def = c_def.run([r.copy() for r in recs])
        with LiveChain(dict(base_cfg, engine=engine, grating_veto=False)) as c_false:
            r_false = c_false.run([r.copy() for r in recs])
        with LiveChain(dict(base_cfg, engine=engine, grating_veto={"enabled": False, "min_ratio_db": -8.0})) as c_dict_off:
            r_dict_off = c_dict_off.run([r.copy() for r in recs])
        assert all("grating_vetoed" not in r for r in r_def)
        assert _report_hash(r_def) == _report_hash(r_false) == _report_hash(r_dict_off)


def test_snr_adaptive_bearing_sigma_scales_monotonically_and_matches_cpp():
    """sonar-tlc: bearing_sigma_snr tightens high-SNR direct arrivals down to 0.25 * sigma_0 and widens weak arrivals
    up to 2.0 * sigma_0, identically in detect.Tracker and core.LiveTracker."""
    sig0 = np.radians(1.2)
    kw = dict(range_sigma=2.0, bearing_sigma=sig0, bearing_sigma_snr=True, confirm_hits=2)
    py_tr = detect.Tracker(**kw)
    cpp_tr = core.LiveTracker(**kw)

    # 23 dB -> snr_lin ~ 199.5 -> /10 = 19.95 -> /sqrt(19.95) = 0.2239 -> clamped to 0.25 * sig0.
    d_hi = detect.Detection(500.0, 0.0, 23.0, 3)
    # 10 dB -> snr_lin = 10 -> /10 = 1.0 -> 1.0 * sig0.
    d_mid = detect.Detection(500.0, 0.2, 10.0, 2)
    # 0 dB -> snr_lin = 1 -> /10 = 0.1 -> clamped to 0.25 -> /sqrt(0.25) = 2.0 * sig0.
    d_lo = detect.Detection(500.0, -0.2, 0.0, 1)
    # NaN SNR -> unchanged sig0.
    d_nan = detect.Detection(500.0, 0.4, float("nan"), 1)

    assert py_tr._effective_bearing_sigma(d_hi) == pytest.approx(0.25 * sig0, rel=1e-12)
    assert py_tr._effective_bearing_sigma(d_mid) == pytest.approx(sig0, rel=1e-12)
    assert py_tr._effective_bearing_sigma(d_lo) == pytest.approx(2.0 * sig0, rel=1e-12)
    assert py_tr._effective_bearing_sigma(d_nan) == pytest.approx(sig0, rel=1e-12)

    dets = [d_hi, d_mid, d_lo, d_nan]
    raw = [(d.range, d.bearing, d.snr_db, d.cells) for d in dets]
    py_tr.update(0.0, dets)
    cpp_tr.update(0.0, raw)
    a = py_tr.update(1.0, dets)
    b = cpp_tr.update(1.0, raw)
    assert len(a) == len(b) == 4
    # Cross-range variance at bearing=0 (x-axis) is strictly smaller for 23 dB (track 1) than 0 dB (track 3).
    assert a[0].cov[0, 0] < 0.05 * a[2].cov[0, 0]
    for tr, cr in zip(a, b):
        np.testing.assert_allclose(tr.state, cr["state"], atol=1e-10)
        np.testing.assert_allclose(tr.cov, np.asarray(cr["cov"]).reshape(4, 4), rtol=1e-10, atol=1e-10)


def _crossing_multipath_benchmark(association: str, bearing_sigma_snr: bool):
    """Two crossing targets over 18 pings (dt = 1 s) embedded in a dense 12-arrival multipath/reverberation cluster:
    23 dB direct arrivals (unresolved/merged on pings 7-8 at the crossing) plus 10-11 low-SNR multipath arrivals."""
    rng = np.random.default_rng(21)
    opts = dict(
        process_noise=0.08,
        range_sigma=2.0,
        bearing_sigma=np.radians(1.0),
        gate=3.5,
        confirm_hits=3,
        max_misses=2,
        initial_speed_sigma=8.0,
        association=association,
        jpda_pd=0.90,
        jpda_clutter_density=1.0e-3,
        bearing_sigma_snr=bearing_sigma_snr,
    )
    py_tr = detect.Tracker(**opts)
    cpp_tr = core.LiveTracker(**opts)
    py_tr.tap = True
    cpp_tr.set_tap(True)

    truth_a, truth_b = [], []
    for k in range(18):
        t = float(k)
        xa, ya = -32.0 + 4.0 * t, 500.0 + 0.5 * t
        xb, yb = 32.0 - 4.0 * t, 500.4 + 0.5 * t
        truth_a.append((xa, ya))
        truth_b.append((xb, yb))

        raw_dets = []
        if k in (7, 8):
            xm, ym = 0.5 * (xa + xb), 0.5 * (ya + yb)
            raw_dets.append((float(np.hypot(xm, ym)), float(np.arctan2(xm, ym)), 24.0, 5))
        else:
            for xt, yt in ((xa, ya), (xb, yb)):
                rt, bt = float(np.hypot(xt, yt)), float(np.arctan2(xt, yt))
                raw_dets.append((rt + 1.4 * rng.standard_normal(), bt + np.radians(0.08) * rng.standard_normal(), 23.0, 4))

        if k >= 3:
            n_mp = 11 if k in (7, 8) else 10
            for m in range(n_mp):
                cx = 0.0 if k in (7, 8, 9) else (xa if m % 2 == 0 else xb)
                cy = 500.2 + 0.5 * t
                rc, bc = float(np.hypot(cx, cy)), float(np.arctan2(cx, cy))
                raw_dets.append((
                    rc + float(rng.uniform(-3.5, 6.5)),
                    bc + float(np.radians(rng.uniform(-1.8, 1.8))),
                    float(rng.uniform(5.5, 8.5)),
                    1,
                ))

        py_confirmed = py_tr.update(t, [detect.Detection(*d) for d in raw_dets])
        cpp_confirmed = cpp_tr.update(t, raw_dets)

        # Exact C++ == Python parity on every ping!
        assert [tr.id for tr in py_confirmed] == [cr["id"] for cr in cpp_confirmed]
        for tr, cr in zip(py_confirmed, cpp_confirmed):
            np.testing.assert_allclose(tr.state, cr["state"], atol=1e-8)
            np.testing.assert_allclose(tr.cov, np.asarray(cr["cov"]).reshape(4, 4), rtol=1e-8, atol=1e-8)
            np.testing.assert_allclose(np.asarray(tr.history), np.asarray(cr["history"]), atol=1e-8)
            np.testing.assert_allclose(np.asarray(tr.measured), np.asarray(cr["measured"]), atol=1e-8, equal_nan=True)
        assert py_tr.last_tap["association"] == cpp_tr.last_tap()["association"] == association
        assert py_tr.last_tap["took"] == cpp_tr.last_tap()["took"]

    py_cls = classify.classify_tracks(py_confirmed, min_speed=1.0, max_fit_rms=15.0, time=17.0)
    cpp_cls = cpp_tr.classify(min_speed=1.0, max_fit_rms=15.0, time=17.0)
    assert [(c.id, c.kind) for c in py_cls] == [(c["id"], c["kind"]) for c in cpp_cls]

    by_id = {tr.id: tr for tr in py_confirmed}
    metrics = {"born_ids_alive": int(1 in by_id) + int(2 in by_id), "swapped": True, "rms_m": float("inf"),
               "end_err_m": float("inf")}
    if 1 in by_id and 2 in by_id:
        t1, t2 = by_id[1], by_id[2]
        end_1a = float(np.hypot(t1.state[0] - truth_a[-1][0], t1.state[1] - truth_a[-1][1]))
        end_2b = float(np.hypot(t2.state[0] - truth_b[-1][0], t2.state[1] - truth_b[-1][1]))
        end_1b = float(np.hypot(t1.state[0] - truth_b[-1][0], t1.state[1] - truth_b[-1][1]))
        end_2a = float(np.hypot(t2.state[0] - truth_a[-1][0], t2.state[1] - truth_a[-1][1]))
        metrics["swapped"] = bool((end_1b + end_2a) < (end_1a + end_2b))
        metrics["end_err_m"] = 0.5 * (end_1a + end_2b)
        errs = [
            (hx - tx) ** 2 + (hy - ty) ** 2
            for tr, truth in ((t1, truth_a), (t2, truth_b))
            for (_, hx, hy), (tx, ty) in zip(tr.history, truth)
        ]
        metrics["rms_m"] = float(np.sqrt(np.mean(errs)))
    return metrics


def test_jpda_crossing_targets_with_dense_multipath_cluster_beats_greedy_and_matches_cpp():
    """sonar-tlc: on two crossing targets in a 12-arrival multipath cluster, JPDA + bearing_sigma_snr=True keeps both
    target IDs continuous without swap and cuts RMS and endpoint position error by >2.5x vs greedy likelihood."""
    before = _crossing_multipath_benchmark("likelihood", bearing_sigma_snr=False)
    after = _crossing_multipath_benchmark("jpda", bearing_sigma_snr=True)

    assert after["born_ids_alive"] == 2
    assert not after["swapped"]
    assert after["rms_m"] < 2.0
    assert after["end_err_m"] < 1.5
    assert before["rms_m"] > 2.5 * after["rms_m"], (before, after)
    assert before["end_err_m"] > 4.0 * after["end_err_m"], (before, after)


def test_jpda_giant_component_sinkhorn_fallback_and_soft_miss_match_cpp():
    """sonar-tlc: >8 tracks in a single connected validation component uses the 20-iteration Sinkhorn/SPA solver in
    O(K * D) identically in Python and C++, and soft-miss / range_rate gating match between engines."""
    opts = dict(
        process_noise=0.2,
        range_sigma=6.0,
        bearing_sigma=np.radians(2.5),
        gate=5.0,
        confirm_hits=2,
        max_misses=3,
        initial_speed_sigma=8.0,
        association="jpda",
        jpda_pd=0.85,
        jpda_clutter_density=2.0e-5,
        bearing_sigma_snr=True,
    )
    py_tr = detect.Tracker(**opts)
    cpp_tr = core.LiveTracker(**opts)

    # Ping 0: spawn 10 closely spaced tracks so their gates overlap into a single connected component of K = 10 > 8.
    init_dets = [(300.0 + 2.5 * k, np.radians(-4.5 + 1.0 * k), 18.0, 3) for k in range(10)]
    py_tr.update(0.0, [detect.Detection(*d) for d in init_dets])
    cpp_tr.update(0.0, init_dets)

    rng = np.random.default_rng(7)
    for step in range(1, 5):
        t = float(step)
        dets = [
            (300.0 + 2.5 * k + 0.4 * rng.standard_normal(), np.radians(-4.5 + 1.0 * k + 0.15 * rng.standard_normal()),
             14.0 + 6.0 * rng.random(), 3)
            for k in range(10)
        ]
        for k in range(9):
            dets.append((301.25 + 2.5 * k, np.radians(-4.0 + 1.0 * k), 11.0, 2))
        a = py_tr.update(t, [detect.Detection(*d) for d in dets])
        b = cpp_tr.update(t, dets)
        assert len(a) == len(b) == 10
        for tr, cr in zip(a, b):
            np.testing.assert_allclose(tr.state, cr["state"], atol=1e-8)
            np.testing.assert_allclose(tr.cov, np.asarray(cr["cov"]).reshape(4, 4), rtol=1e-8, atol=1e-8)

    # Soft-miss regime: 0.25 <= 1 - beta_t0 < 0.5 (track state updated via moment matching, misses incremented, measured NaN).
    soft_opts = dict(
        process_noise=0.1, range_sigma=2.0, bearing_sigma=np.radians(1.0), gate=4.0, initial_speed_sigma=2.0,
        confirm_hits=2, max_misses=3, association="jpda", jpda_pd=0.45, jpda_clutter_density=2.5e-3,
    )
    py_soft = detect.Tracker(**soft_opts)
    cpp_soft = core.LiveTracker(**soft_opts)
    for t0 in (0.0, 1.0):
        py_soft.update(t0, [detect.Detection(200.0, 0.0, 18.0, 2)])
        cpp_soft.update(t0, [(200.0, 0.0, 18.0, 2)])
    # At t=2.0, offset detection inside gate produces 0.25 <= 1 - beta_t0 < 0.5.
    a_soft = py_soft.update(2.0, [detect.Detection(205.5, 0.01, 15.0, 2)])
    b_soft = cpp_soft.update(2.0, [(205.5, 0.01, 15.0, 2)])
    assert len(a_soft) == len(b_soft) == 1
    assert a_soft[0].misses == b_soft[0]["misses"] == 1
    assert a_soft[0].state[1] > 200.2  # moment-matching pulled state toward 205.5 m despite soft miss
    np.testing.assert_allclose(a_soft[0].state, b_soft[0]["state"], atol=1e-9)
    np.testing.assert_allclose(np.asarray(a_soft[0].measured), np.asarray(b_soft[0]["measured"]), atol=1e-9, equal_nan=True)


@pytest.mark.parametrize(
    "pitch_m,waveform,strong_bearing_deg,beamformer,cell_stat",
    [
        (0.15, {"type": "hfm", "f_start": 4.0e+3, "f_stop": 6.0e+3, "duration": 0.04, "source_level_db_rms": 197.0}, 56.0, "backprojection", "mean"),
        (0.18, {"type": "lfm", "f_start": 2.0e+3, "f_stop": 6.0e+3, "duration": 0.04, "source_level_db_rms": 197.0}, 36.0, "farfield", "peak"),
    ],
)
def test_popoto_6khz_grating_lobe_veto_suppresses_alias_and_preserves_50deg_target(
    pitch_m, waveform, strong_bearing_deg, beamformer, cell_stat
):
    """sonar-68e: on Popoto 0.15 m (4-6 kHz HFM) and 0.18 m (2-6 kHz LFM) staves steered across [-60, +60] deg, a
    strong target creates a ~20 dB 6 kHz grating-lobe detection/track beyond -42 deg when grating_veto is off; enabling
    grating_veto eliminates 100% of grating-lobe detections/tracks while preserving 100% of detections on both the
    strong target and a weaker real target at +50 deg, identically in Python and C++."""
    recs = _popoto_grating_pings(pitch_m, waveform, strong_bearing_deg, n_pings=5)
    base_cfg = {
        "bearings_deg": [-60.0, 60.0, 0.5],
        "beamformer": beamformer,
        "cell_statistic": cell_stat,
        "backend": "host",
        "min_snr_db": 10.0,
        "tracker": {"confirm_hits": 3, "max_misses": 2, "association": "jpda", "bearing_sigma_snr": True},
    }

    with LiveChain(dict(base_cfg, engine="python", grating_veto=None)) as py_off:
        rep_off = py_off.run([r.copy() for r in recs])
    with LiveChain(dict(base_cfg, engine="python", grating_veto=True)) as py_on:
        rep_py = py_on.run([r.copy() for r in recs])
    with LiveChain(dict(base_cfg, engine="cpp", grating_veto=True)) as cpp_on:
        rep_cpp = cpp_on.run([r.copy() for r in recs])

    # Before (grating_veto off): false 6 kHz grating-lobe detections appear beyond -42 deg on every ping and confirm a ghost track.
    false_dets_before = sum(1 for r in rep_off for d in r["detections"] if d["bearing_deg"] < -42.0)
    false_tracks_before = sum(1 for tr in rep_off[-1]["tracks"] if tr["x"] < -50.0)
    assert false_dets_before == 5, [r["detections"] for r in rep_off]
    assert false_tracks_before >= 1, rep_off[-1]["tracks"]

    # After (grating_veto on): 0 false grating-lobe detections beyond -42 deg, 0 ghost tracks, real +50 deg target kept on all 5 pings!
    false_dets_after = sum(1 for r in rep_py for d in r["detections"] if d["bearing_deg"] < -42.0)
    false_tracks_after = sum(1 for tr in rep_py[-1]["tracks"] if tr["x"] < -50.0)
    weak_50deg_recalls = sum(
        1 for r in rep_py if any(abs(d["bearing_deg"] - 50.0) < 3.5 and 320.0 < d["range_m"] < 360.0 for d in r["detections"])
    )
    strong_recalls = sum(
        1 for r in rep_py if any(abs(d["bearing_deg"] - strong_bearing_deg) < 3.5 and 235.0 < d["range_m"] < 275.0 for d in r["detections"])
    )
    assert false_dets_after == 0, [r["detections"] for r in rep_py]
    assert false_tracks_after == 0, rep_py[-1]["tracks"]
    assert weak_50deg_recalls == 5
    assert strong_recalls == 5
    assert sum(r["grating_vetoed"] for r in rep_py) >= 5
    assert len(rep_py[-1]["tracks"]) == 2

    # Exact C++ == Python parity on grating_vetoed, detections, and JPDA tracks.
    for rp, rc in zip(rep_py, rep_cpp):
        assert rp["grating_vetoed"] == rc["grating_vetoed"]
        assert len(rp["detections"]) == len(rc["detections"])
        for dp, dc in zip(rp["detections"], rc["detections"]):
            assert dp["range_m"] == pytest.approx(dc["range_m"], abs=0.05)
            assert dp["bearing_deg"] == pytest.approx(dc["bearing_deg"], abs=0.05)
            assert dp["snr_db"] == pytest.approx(dc["snr_db"], abs=0.05)
        assert [(t["id"], t["kind"]) for t in rp["tracks"]] == [(t["id"], t["kind"]) for t in rc["tracks"]]
        for tp, tc in zip(rp["tracks"], rc["tracks"]):
            assert tp["x"] == pytest.approx(tc["x"], abs=0.1)
            assert tp["y"] == pytest.approx(tc["y"], abs=0.1)


def test_validation_refuses_invalid_jpda_and_grating_veto_options_in_both_engines():
    """Invalid JPDA or grating_veto settings are refused consistently across Python and C++ entry points."""
    for bad_pd in (0.0, 1.0, -0.2, float("nan"), True):
        with pytest.raises((ValueError, TypeError)):
            detect.Tracker(jpda_pd=bad_pd)
        with pytest.raises((ValueError, TypeError)):
            core.LiveTracker(jpda_pd=bad_pd)
        with pytest.raises(ValueError, match="jpda_pd"):
            LiveChain({"tracker": {"jpda_pd": bad_pd}})

    for bad_lc in (0.0, -1.0, float("nan"), False):
        with pytest.raises((ValueError, TypeError)):
            detect.Tracker(jpda_clutter_density=bad_lc)
        with pytest.raises((ValueError, TypeError)):
            core.LiveTracker(jpda_clutter_density=bad_lc)
        with pytest.raises(ValueError, match="jpda_clutter_density"):
            LiveChain({"tracker": {"jpda_clutter_density": bad_lc}})

    with pytest.raises(ValueError, match="bearing_sigma_snr"):
        detect.Tracker(bearing_sigma_snr=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        core.LiveTracker(bearing_sigma_snr="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tracker_bearing_sigma_snr"):
        core.LiveChainCpp({"tracker_bearing_sigma_snr": 1})
    with pytest.raises(ValueError, match="bearing_sigma_snr"):
        LiveChain({"tracker": {"bearing_sigma_snr": 1}})

    for bad_gv in ("yes", {"unknown_key": 1}, {"gate_samples": 4}, {"min_bandwidth_hz": -1.0}, {"min_ratio_db": float("nan")}, {"enabled": 1}):
        with pytest.raises(ValueError, match="grating_veto"):
            LiveChain({"grating_veto": bad_gv})
        with pytest.raises(ValueError, match="grating_veto"):
            core.LiveChainCpp({"grating_veto": bad_gv})

    for bad_line in ("tracker_association=gnn", "tracker_jpda_pd=1.0", "tracker_jpda_clutter_density=0", "grating_veto_gate_samples=4"):
        with pytest.raises(ValueError):
            core.live_options_from_text(bad_line)
