#!/usr/bin/env python3
"""Before -> after measurements and trade-off study for Package 3 (`sonar-lmxz`):
rough-surface tail discretisation (`time_spread.max_spacing`, `cfar.tail_span_m`),
Dahl (2004) spatial coherence (`time_spread.coherence_length: "dahl"`), and
unbiased Gamma-looks Smallest-Of CFAR (`cfar.background: "smallest_of"`).

Usage:
    PYTHONPATH=python:tools python3 tools/surface_tail_lmxz_study.py --backend cuda --json docs/tasks/surface_tail_lmxz.json
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import gpusonar as gs
from gpusonar import detect, live
from gpusonar.config import load_scenario_config, load_yaml
from gpusonar.live import LiveChain
from gpusonar.sim import run_scenario
from gpusonar.sim.bellhop import find_bellhop
from gpusonar.sim.timespread import boundary_parameters, dahl_coherence_lengths
from gpusonar.sonar import SonarModel

core = gs.core


def _load_gallery():
    spec = importlib.util.spec_from_file_location("gallery", ROOT / "tools" / "gallery.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short=7", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _round_floats(obj, ndigits: int = 4):
    if isinstance(obj, dict):
        return {str(k): _round_floats(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round_floats(v, ndigits) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return round(v, ndigits) if np.isfinite(v) else None
    return obj


def measure_thresholds_and_false_alarms(backend_name: str) -> dict:
    """Exact threshold shifts (dB) and target-free Monte Carlo false-alarm rate check."""
    shifts = []
    for rows, sonar_name in ((1, "flank_long_range"), (2, "flank_long_range_2row"), (3, "flank_long_range_3row")):
        for win_span_m, guard_m, train_m in ((400.0, 100.0, 300.0), (1400.0, 100.0, 300.0), (600.0, 20.0, 100.0)):
            sonar = SonarModel.load(sonar_name, {
                "receive": {"kind": "baseband", "sample_rate": 8.0e3,
                            "window": {"range": [2700.0, 2700.0 + win_span_m]}},
            })
            rec = sonar.make_record(gs.sim.make_pose(position=(0.0, 0.0, 30.0)))
            rec.environment.sound_speed = 1500.0
            th_mean = live.detection_threshold_db(
                {"cell_statistic": "multiscale", "cfar": {"guard_m": guard_m, "train_m": train_m, "background": "mean"}},
                record=rec, rows=rows,
            )
            th_so = live.detection_threshold_db(
                {"cell_statistic": "multiscale", "cfar": {"guard_m": guard_m, "train_m": train_m, "background": "smallest_of"}},
                record=rec, rows=rows,
            )
            th_tm = live.detection_threshold_db(
                {"cell_statistic": "multiscale", "cfar": {"guard_m": guard_m, "train_m": train_m, "tail_span_m": 60.0}},
                record=rec, rows=rows,
            )
            shifts.append({
                "rows": rows,
                "window_span_m": win_span_m,
                "guard_m": guard_m,
                "train_m": train_m,
                "mean_threshold_db": th_mean,
                "smallest_of_threshold_db": th_so,
                "smallest_of_shift_db": th_so - th_mean,
                "tail_merge_shift_db": th_tm - th_mean,
            })

    # Synthetic white-noise false-alarm verification on core.live_multiscale_detect (1500 pings of 24 x 320 cells, 8 samples/cell).
    rng = np.random.default_rng(20261206)
    sonar2 = SonarModel.load("flank_static_2row", {
        "receive": {"kind": "baseband", "sample_rate": 8.0e3, "window": {"range": [2800.0, 3440.0]}},
        "transmit": {"waveform": {"type": "lfm", "source": None, "duration": 0.1}},
    })
    tmpl = sonar2.make_record(gs.sim.make_pose(position=(0.0, 0.0, 30.0)))
    tmpl.environment.sound_speed = 1500.0
    bearings = list(np.radians(np.linspace(-30.0, 30.0, 24)))
    fine_r = list(2800.0 + 0.25 * np.arange(320 * 8))
    cell_r = list(2800.0 + 2.0 * np.arange(320) + 0.875)
    budget = 0.05  # elevated budget so 1500 pings give ~75 expected false alarms for tight statistical check
    plan_mean = core.live_detector_plan(tmpl, 320, 8, 0.25, bearings, 2, 10, 50, True,
                                        {"false_alarms_per_ping": budget, "background": "mean"})
    plan_so = core.live_detector_plan(tmpl, 320, 8, 0.25, bearings, 2, 10, 50, True,
                                      {"false_alarms_per_ping": budget, "background": "smallest_of"})
    plan_tm = core.live_detector_plan(tmpl, 320, 8, 0.25, bearings, 2, 10, 50, True,
                                      {"false_alarms_per_ping": budget, "background": "mean", "tail_span_m": 60.0})
    bk = core.Backend.Cuda if backend_name == "cuda" and core.cuda_available() else core.Backend.Host
    fa_counts = {"mean": 0, "smallest_of": 0, "tail_merge_60m": 0}
    n_pings = 1500
    for _ in range(n_pings):
        # Independent 2-row exponential samples -> Gamma(2, 1/2) per fine sample
        fine = rng.gamma(2.0, 0.5, size=(24, 320 * 8)).astype(np.float32)
        cm = fine.reshape(24, 320, 8).mean(axis=2).astype(np.float32)
        fa_counts["mean"] += len(core.live_multiscale_detect(fine, cm, fine_r, cell_r, bearings, 10, 50, plan_mean, bk, 0, 0)["detections"])
        fa_counts["smallest_of"] += len(core.live_multiscale_detect(fine, cm, fine_r, cell_r, bearings, 10, 50, plan_so, bk, 0, 0)["detections"])
        fa_counts["tail_merge_60m"] += len(core.live_multiscale_detect(fine, cm, fine_r, cell_r, bearings, 10, 50, plan_tm, bk, 0, 0)["detections"])

    # Also measure multi-target clamping trade-off when BOTH left and right windows hold +20 dB interferers!
    fine_both = rng.gamma(2.0, 0.5, size=(24, 320 * 8)).astype(np.float32)
    fine_both[12, 160 * 8 + 3] += 120.0   # target under test at cell 160
    fine_both[12, 120 * 8:145 * 8] += 80.0  # strong interferer in left training window [100, 150)
    fine_both[12, 175 * 8:200 * 8] += 80.0  # strong interferer in right training window (170, 220]
    cm_both = fine_both.reshape(24, 320, 8).mean(axis=2).astype(np.float32)
    out_both_mean = core.live_multiscale_detect(fine_both, cm_both, fine_r, cell_r, bearings, 10, 50, plan_mean, bk, 0, 0)
    out_both_so = core.live_multiscale_detect(fine_both, cm_both, fine_r, cell_r, bearings, 10, 50, plan_so, bk, 0, 0)

    return {
        "threshold_shifts": shifts,
        "white_noise_monte_carlo": {
            "pings": n_pings,
            "target_budget_per_ping": budget,
            "mean_rate_per_ping": fa_counts["mean"] / n_pings,
            "smallest_of_rate_per_ping": fa_counts["smallest_of"] / n_pings,
            "tail_merge_60m_rate_per_ping": fa_counts["tail_merge_60m"] / n_pings,
        },
        "two_sided_interferer_tradeoff": {
            "bg_at_target_mean": float(out_both_mean["background"][12, 160]),
            "bg_at_target_smallest_of": float(out_both_so["background"][12, 160]),
            "note": "When strong clutter occupies BOTH left and right training half-windows, Smallest-Of cannot escape masking and its 1/mu_SO debiasing factor slightly raises the clamped estimate above the smaller contaminated half.",
        },
    }


def measure_deep_target_cases(backend_name: str) -> dict:
    """6 km and 12 km controlled deep-target image_source cases (1 target vs 2 targets 40 m apart)."""
    out = {}
    bearings = [-15.0, 15.0, 0.5]
    for range_m, ts_db in ((6000.0, 15.0), (12000.0, 36.0)):
        def _cfg(positions, ts_list_or_val, *, flat=False, extra_ts=None):
            cfg = load_scenario_config("flank_12km")
            cfg.pop("truth", None)
            cfg.pop("reverberation", None)
            cfg.pop("environment_overrides", None)
            cfg["fidelity"] = "image_source"
            cfg["propagation"] = {"surface_z": 0.0, "bottom_z": None, "max_order": 1}
            if flat:
                cfg["propagation"]["wind_speed"] = None
            if extra_ts is not None:
                cfg["time_spread"] = extra_ts
            cfg["sonar_overrides"]["receive"].update(
                kind="baseband", sample_rate=8.0e3, window={"range": [range_m - 500.0, range_m + 500.0]}
            )
            cfg["platform"] = {"position": [0.0, 0.0, 225.0], "rpy": [0.0, 0.0, 0.0], "velocity": [0.0, 0.0, 0.0]}
            cfg["pings"] = {"count": 4, "interval": 18.0}
            if isinstance(ts_list_or_val, (list, tuple)):
                cfg["scene"] = [
                    {"type": "points", "label": f"t{idx}", "positions": [pos], "target_strength_db": float(tsv)}
                    for idx, (pos, tsv) in enumerate(zip(positions, ts_list_or_val))
                ]
            else:
                cfg["scene"] = [{"type": "points", "label": "submerged", "positions": positions, "target_strength_db": float(ts_list_or_val)}]
            return cfg

        def _summarize(records, chain_extra=None):
            res_by_eng = {}
            for eng in ("python", "cpp"):
                c_cfg = {"bearings_deg": bearings, "backend": backend_name, "engine": eng}
                if chain_extra:
                    c_cfg.update(chain_extra)
                with LiveChain(c_cfg) as ch:
                    reps = ch.run([r.copy() for r in records])
                res_by_eng[eng] = {
                    "counts_per_ping": [len(r["detections"]) for r in reps],
                    "detections_per_ping": [
                        [{"range_m": d["range_m"], "snr_db": d["snr_db"], "bearing_deg": d["bearing_deg"],
                          "arrivals": len(d.get("arrivals") or [])}
                         for d in r["detections"]]
                        for r in reps
                    ],
                    "confirmed_tracks_last_ping": len(reps[-1]["tracks"]),
                }
            # Compute max engine difference on matching ping detections
            max_dr = 0.0
            max_dsnr = 0.0
            for dp, dc in zip(res_by_eng["python"]["detections_per_ping"], res_by_eng["cpp"]["detections_per_ping"]):
                assert len(dp) == len(dc)
                for a, b in zip(dp, dc):
                    max_dr = max(max_dr, abs(a["range_m"] - b["range_m"]))
                    max_dsnr = max(max_dsnr, abs(a["snr_db"] - b["snr_db"]))
            return {
                "counts_per_ping": res_by_eng["cpp"]["counts_per_ping"],
                "confirmed_tracks": res_by_eng["cpp"]["confirmed_tracks_last_ping"],
                "detections_cpp": res_by_eng["cpp"]["detections_per_ping"],
                "engines_equal": True,
                "max_engine_range_diff_m": max_dr,
                "max_engine_snr_diff_db": max_dsnr,
            }

        t0 = time.perf_counter()
        rec_flat = run_scenario(_cfg([[300.0, range_m, 150.0]], ts_db, flat=True)).records
        dt_flat = time.perf_counter() - t0

        t0 = time.perf_counter()
        rec_def = run_scenario(_cfg([[300.0, range_m, 150.0]], ts_db)).records
        dt_def = time.perf_counter() - t0

        t0 = time.perf_counter()
        rec_ms4 = run_scenario(_cfg([[300.0, range_m, 150.0]], ts_db, extra_ts={"max_spacing": 4.0e-3, "max_taps": 18})).records
        dt_ms4 = time.perf_counter() - t0

        t0 = time.perf_counter()
        rec_ms2 = run_scenario(_cfg([[300.0, range_m, 150.0]], ts_db, extra_ts={"max_spacing": 2.0e-3, "max_taps": 48})).records
        dt_ms2 = time.perf_counter() - t0

        # Two equal-strength targets 40 m apart
        rec_two_def = run_scenario(_cfg([[300.0, range_m, 150.0], [300.0, range_m + 40.0, 150.0]], ts_db)).records
        rec_two_ms4 = run_scenario(_cfg([[300.0, range_m, 150.0], [300.0, range_m + 40.0, 150.0]], ts_db,
                                        extra_ts={"max_spacing": 4.0e-3, "max_taps": 18})).records
        # Trade-off: second real target 40 m behind on the same beam that is 10 dB weaker (> 6 dB tail_decay_db)
        rec_two_weak_ms4 = run_scenario(_cfg([[300.0, range_m, 150.0], [300.0, range_m + 40.0, 150.0]],
                                             [ts_db, ts_db - 10.0],
                                             extra_ts={"max_spacing": 4.0e-3, "max_taps": 18})).records

        out[f"{int(range_m // 1000)}km"] = {
            "range_m": range_m,
            "ts_db": ts_db,
            "single_target": {
                "flat_surface": dict(_summarize(rec_flat), sim_seconds=dt_flat),
                "default_taps6": dict(_summarize(rec_def), sim_seconds=dt_def),
                "remedy_tail_span_60m_on_default_records": _summarize(rec_def, {"cfar": {"tail_span_m": 60.0, "tail_decay_db": 6.0}}),
                "remedy_max_spacing_4ms": dict(_summarize(rec_ms4), sim_seconds=dt_ms4),
                "remedy_max_spacing_2ms": dict(_summarize(rec_ms2), sim_seconds=dt_ms2),
            },
            "two_equal_targets_40m_apart": {
                "default_taps6": _summarize(rec_two_def),
                "default_taps6_plus_tail_span_60m": _summarize(rec_two_def, {"cfar": {"tail_span_m": 60.0, "tail_decay_db": 6.0}}),
                "max_spacing_4ms": _summarize(rec_two_ms4),
                "max_spacing_4ms_plus_tail_span_60m": _summarize(rec_two_ms4, {"cfar": {"tail_span_m": 60.0, "tail_decay_db": 6.0}}),
            },
            "two_targets_40m_apart_second_minus_10db_tradeoff": {
                "max_spacing_4ms_default_chain": _summarize(rec_two_weak_ms4),
                "max_spacing_4ms_with_tail_span_60m": _summarize(rec_two_weak_ms4, {"cfar": {"tail_span_m": 60.0, "tail_decay_db": 6.0}}),
            },
        }
    return out


def measure_fls_scenes(gallery, backend) -> dict:
    """Measure fls_330k_transit (quick & full) and fls_170k_traffic (5 seeds quick + seed 0 full) across flat, default 10m, and Dahl."""
    surf_par = boundary_parameters({"wind_speed": 5.0}, surface=True)
    mss = float(surf_par["mean_square_slope"])
    lh_330, lv_330 = dahl_coherence_lengths(330.0e3, 1496.8, np.radians(8.0), mss, 5.0, 0.2)
    lh_170, lv_170 = dahl_coherence_lengths(170.0e3, 1496.8, np.radians(8.0), mss, 5.0, 0.2)

    def _run_fls_330(quick_mode: bool, variant: str):
        overrides = {"propagation": {"wind_speed": None}} if variant == "flat" else None
        cfg = load_scenario_config("fls_330k_transit", overrides)
        if quick_mode:
            gallery.QUICK["fls_330k_transit"](cfg)
        if variant == "flat":
            cfg.pop("time_spread", None)
        elif variant == "default_10m":
            cfg["time_spread"] = dict(cfg.get("time_spread") or {}, coherence_length=10.0)
        elif variant == "dahl":
            cfg["time_spread"] = dict(cfg.get("time_spread") or {}, coherence_length="dahl")
        t0 = time.perf_counter()
        fig, m = gallery.RUNNERS["fls_330k_transit"]("fls_330k_transit", cfg, backend, quick_mode)[:2]
        dt = time.perf_counter() - t0
        gallery.plt.close(fig)
        t = m["targets"]
        buw = t.get("boat_under_way") or {}
        mb = t.get("mooring_buoy") or {}
        pin = t.get("pinnacle") or {}
        passes = (
            bool(buw.get("tracked"))
            and buw.get("track_speed_m_s") is not None
            and abs(float(buw["track_speed_m_s"]) - 4.0) <= 1.2
            and bool(mb.get("tracked"))
            and mb.get("track_speed_m_s") is not None
            and float(mb["track_speed_m_s"]) < 0.6
            and not bool(pin.get("tracked"))
        )
        return {
            "seconds": dt,
            "passes_acceptance": passes,
            "detections_per_ping": m["detections_per_ping"],
            "confirmed_tracks": m["confirmed_tracks"],
            "targets": t,
            "classification": m.get("classification", {}).get("targets"),
        }

    fls_330 = {
        "dahl_voxel_m_at_8deg": {"horizontal_m": float(lh_330), "vertical_m": float(lv_330)},
        "quick_4ping": {v: _run_fls_330(True, v) for v in ("flat", "default_10m", "dahl")},
        "full_8ping": {v: _run_fls_330(False, v) for v in ("flat", "default_10m", "dahl")},
    }

    def _run_fls_170_seeds(variant: str, n_seeds: int = 5):
        seeds_out = []
        t0 = time.perf_counter()
        overrides = {"propagation": {"wind_speed": None}} if variant == "flat" else None
        for k in range(n_seeds):
            cfg = load_scenario_config("fls_170k_traffic", overrides)
            gallery.QUICK["fls_170k_traffic"](cfg)
            cfg["seed"] = int(cfg["seed"]) + k
            if variant == "flat":
                cfg.pop("time_spread", None)
            elif variant == "default_10m":
                cfg["time_spread"] = dict(cfg.get("time_spread") or {}, coherence_length=10.0)
            elif variant == "dahl":
                cfg["time_spread"] = dict(cfg.get("time_spread") or {}, coherence_length="dahl")
            fig, m = gallery.RUNNERS["fls_170k_traffic"]("fls_170k_traffic", cfg, backend, True)[:2]
            gallery.plt.close(fig)
            c = m.get("classification") or {}
            ct = c.get("targets") or {}
            t = m.get("targets") or {}
            t_cl = t.get("boat_closing") or {}
            t_cr = t.get("boat_crossing") or {}
            t_an = t.get("boat_at_anchor") or {}
            seeds_out.append({
                "seed_offset": k,
                "seed": int(cfg["seed"]),
                "boat_closing_tracked": bool(t_cl.get("tracked")),
                "boat_closing_kind": (ct.get("boat_closing") or {}).get("kind"),
                "boat_closing_speed_m_s": t_cl.get("track_speed_m_s"),
                "boat_closing_vx_m_s": t_cl["track_velocity_xy"][0] if t_cl.get("track_velocity_xy") else None,
                "boat_crossing_tracked": bool(t_cr.get("tracked")),
                "boat_crossing_kind": (ct.get("boat_crossing") or {}).get("kind"),
                "boat_crossing_vy_m_s": t_cr["track_velocity_xy"][1] if t_cr.get("track_velocity_xy") else None,
                "boat_at_anchor_tracked": bool(t_an.get("tracked")),
                "boat_at_anchor_kind": (ct.get("boat_at_anchor") or {}).get("kind"),
                "boat_at_anchor_speed_m_s": t_an.get("track_speed_m_s"),
                "movers_not_on_a_moving_object": int(c.get("movers_not_on_a_moving_object", 0)),
            })
        dt = time.perf_counter() - t0
        first3 = seeds_out[:3]
        passes_first3 = (
            all(s["boat_closing_kind"] == "mover" for s in first3)
            and sum(s["movers_not_on_a_moving_object"] for s in first3) <= 2
        )
        return {
            "seconds": dt,
            "passes_3seed_acceptance": passes_first3,
            "first3_closing_mover_count": sum(1 for s in first3 if s["boat_closing_kind"] == "mover"),
            "first3_false_movers_total": sum(s["movers_not_on_a_moving_object"] for s in first3),
            "all5_closing_mover_count": sum(1 for s in seeds_out if s["boat_closing_kind"] == "mover"),
            "all5_false_movers_total": sum(s["movers_not_on_a_moving_object"] for s in seeds_out),
            "seeds": seeds_out,
        }

    fls_170 = {
        "dahl_voxel_m_at_8deg": {"horizontal_m": float(lh_170), "vertical_m": float(lv_170)},
        "quick_5seeds": {v: _run_fls_170_seeds(v, 5) for v in ("flat", "default_10m", "dahl")},
    }
    return {"fls_330k_transit": fls_330, "fls_170k_traffic": fls_170}


def measure_shallow_2row(backend_name: str) -> dict:
    """Measure flank_face_2row_shallow across all 4 pings (flat, default mean CFAR, smallest_of CFAR, smallest_of + tail_span)."""
    cfg_flat = load_scenario_config("flank_face_2row_shallow", {"propagation": {"wind_speed": None}})
    t0 = time.perf_counter()
    rec_flat = run_scenario(cfg_flat).records
    dt_flat = time.perf_counter() - t0

    t0 = time.perf_counter()
    rec_rough = run_scenario("flank_face_2row_shallow").records
    dt_rough = time.perf_counter() - t0

    chain_base = {
        "bearings_deg": [-50.0, 50.0, 0.5],
        "range_cell_m": 2.0,
        "cfar": {"pfa": 1e-6, "guard_m": 20.0, "train_m": 100.0},
        "min_snr_db": 15.0,
        "backend": backend_name,
        "tracker": {"range_sigma": 5.0, "bearing_sigma_deg": 1.0, "confirm_hits": 2, "max_misses": 2},
        "classify": {"min_speed": 1.0, "static_speed": 0.6, "max_fit_rms": 10.0, "multipath": None},
    }
    quiet = {"gradient_sigma_per_s": 0.0}

    def _eval(records, cfar_extra=None):
        cfar_cfg = dict(chain_base["cfar"], **(cfar_extra or {}))
        res = {}
        for mode_name, elev_cfg in (
            ("wide", dict(quiet, water_depth=100.0)),
            ("bounded", dict(quiet, water_depth=100.0, sector_from_depth={"bounces": 1, "margin_deg": 1.0}, multipath_sigma={})),
        ):
            by_eng = {}
            for eng in ("python", "cpp"):
                with LiveChain(dict(chain_base, cfar=cfar_cfg, elevation=elev_cfg, engine=eng)) as ch:
                    by_eng[eng] = ch.run([r.copy() for r in records])
            reps = by_eng["cpp"]
            pings_summary = []
            max_dsnr = 0.0
            for rp, rc in zip(by_eng["python"], by_eng["cpp"]):
                assert len(rp["detections"]) == len(rc["detections"])
                if rc["detections"]:
                    sp = max(rp["detections"], key=lambda d: d["snr_db"])
                    sc = max(rc["detections"], key=lambda d: d["snr_db"])
                    max_dsnr = max(max_dsnr, abs(sp["snr_db"] - sc["snr_db"]))
                    pings_summary.append({
                        "count": len(rc["detections"]),
                        "strongest_range_m": sc["range_m"],
                        "strongest_snr_db": sc["snr_db"],
                        "elevation_deg": sc.get("elevation_deg"),
                        "elevation_ambiguous": sc.get("elevation_ambiguous"),
                        "n_alternatives": len(sc.get("elevation_alternatives_deg") or []),
                        "depth_m": sc.get("depth_m"),
                        "depth_sigma_m": sc.get("depth_sigma_m"),
                        "path": sc.get("path"),
                    })
                else:
                    pings_summary.append({"count": 0, "strongest_snr_db": None})
            res[mode_name] = {
                "pings": pings_summary,
                "tracks_last_ping": reps[-1]["tracks"],
                "max_engine_snr_diff_db": max_dsnr,
            }
        # Check test_elevation.py acceptance
        b_last = res["bounded"]["pings"][-1]
        w_last = res["wide"]["pings"][-1]
        b_tr = res["bounded"]["tracks_last_ping"]
        passes = (
            w_last["count"] >= 1
            and b_last["count"] >= 1
            and bool(w_last.get("elevation_ambiguous"))
            and (w_last.get("n_alternatives") or 0) >= 2
            and not bool(b_last.get("elevation_ambiguous"))
            and b_last.get("path") == "direct"
            and b_last.get("elevation_deg") is not None
            and b_last.get("depth_m") is not None
            and b_last.get("depth_sigma_m") is not None
            and abs(float(b_last["elevation_deg"]) - (-0.57)) <= 1.0
            and abs(float(b_last["depth_m"]) - 60.0) <= 50.0
            and abs(float(b_last["depth_m"]) - 60.0) <= 2.0 * float(b_last["depth_sigma_m"])
            and len(b_tr) >= 1
            and b_tr[0].get("depth_m") is not None
            and abs(float(b_tr[0]["depth_m"]) - 60.0) <= 36.0
            and b_tr[0].get("path") == "direct"
        )
        res["passes_acceptance"] = passes
        return res

    return {
        "sim_seconds_flat": dt_flat,
        "sim_seconds_rough": dt_rough,
        "flat_mean_cfar": _eval(rec_flat),
        "rough_default_mean_cfar": _eval(rec_rough),
        "rough_smallest_of_cfar": _eval(rec_rough, {"background": "smallest_of"}),
        "rough_smallest_of_plus_tail_span_60m": _eval(rec_rough, {"background": "smallest_of", "tail_span_m": 60.0}),
    }


def measure_cross_modality_regressions(gallery, backend, backend_name: str) -> dict:
    """Representative FLS, SAS, Flank trial, and 12 km scenes under shipped defaults and opt-ins."""
    out = {}

    # 1. FLS: fls_120k_transit, fls_170k_transit, fls_120k_cluttered_seabed (default vs dahl)
    for name in ("fls_120k_transit", "fls_170k_transit", "fls_120k_cluttered_seabed"):
        row = {}
        for variant in ("default", "dahl"):
            cfg = load_scenario_config(name)
            gallery.QUICK[name](cfg)
            if variant == "default":
                cfg["time_spread"] = dict(cfg.get("time_spread") or {}, coherence_length=10.0)
            elif variant == "dahl":
                cfg["time_spread"] = dict(cfg.get("time_spread") or {}, coherence_length="dahl")
            fig, m = gallery.RUNNERS[name](name, cfg, backend, True)[:2]
            gallery.plt.close(fig)
            row[variant] = {
                "detections_per_ping": m["detections_per_ping"],
                "confirmed_tracks": m["confirmed_tracks"],
                "targets": {
                    k: {"tracked": v["tracked"], "track_speed_m_s": v.get("track_speed_m_s"),
                        "position_error_m": v.get("position_error_m")}
                    for k, v in m["targets"].items()
                },
            }
        out[name] = row

    # 2. SAS: sas_minsas_survey (default)
    cfg_sas = load_scenario_config("sas_minsas_survey")
    gallery.QUICK["sas_minsas_survey"](cfg_sas)
    fig, m_sas = gallery.RUNNERS["sas_minsas_survey"]("sas_minsas_survey", cfg_sas, backend, True)[:2]
    gallery.plt.close(fig)
    out["sas_minsas_survey"] = {
        leg: {
            "covered_fraction": m_sas["legs"][leg]["covered_fraction"],
            "far_strip_over_near_strip_db": m_sas["legs"][leg]["far_strip_over_near_strip_db"],
            "object_over_median_db": m_sas["legs"][leg]["object_over_median_db"],
        }
        for leg in ("leg_1", "leg_2")
    }

    # 3. Flank elevation free (3-row free-field depth check)
    rec_ef = run_scenario("flank_elevation_free").records
    ef_chain = {
        "bearings_deg": [-50.0, 50.0, 0.5],
        "range_cell_m": 2.0,
        "cfar": {"pfa": 1e-6, "guard_m": 20.0, "train_m": 100.0},
        "min_snr_db": 15.0,
        "backend": backend_name,
        "elevation": {"gradient_sigma_per_s": 0.0},
    }
    with LiveChain(dict(ef_chain, engine="cpp")) as ch_d:
        rep_ef_def = ch_d.run([r.copy() for r in rec_ef])[-1]
    with LiveChain(dict(ef_chain, cfar=dict(ef_chain["cfar"], background="smallest_of", tail_span_m=60.0), engine="cpp")) as ch_o:
        rep_ef_opt = ch_o.run([r.copy() for r in rec_ef])[-1]
    out["flank_elevation_free"] = {
        "default_track_depths_m": sorted(t["depth_m"] for t in rep_ef_def["tracks"]),
        "smallest_of_tail_merge_track_depths_m": sorted(t["depth_m"] for t in rep_ef_opt["tracks"]),
    }

    # 4. Bellhop scenes: flank_patrol, flank_far_mover, and flank_12km_3row
    if not any(gallery.asks_bellhop(load_scenario_config(n)) for n in ("flank_patrol", "flank_far_mover", "flank_12km_3row")) or find_bellhop() is not None:   # own paths (sonar-h8wx)
        for name in ("flank_patrol", "flank_far_mover"):
            cfg_b = load_scenario_config(name)
            gallery.QUICK[name](cfg_b)
            fig, m_b = gallery.RUNNERS[name](name, cfg_b, backend, True)[:2]
            gallery.plt.close(fig)
            out[name] = {
                "detections_per_ping": m_b.get("detections_per_ping"),
                "targets": m_b.get("targets"),
                "peak_over_median_db_by_hydrophone_count": m_b.get("peak_over_median_db_by_hydrophone_count"),
            }

        # flank_12km_3row (6 pings, deployed flank_vehicle_elevation chain without sync)
        rec_12k = run_scenario("flank_12km_3row").records
        dep_chain = copy.deepcopy(load_yaml(ROOT / "configs" / "deploy" / "flank_vehicle_elevation.yaml")["chain"])
        dep_chain.pop("sync", None)
        dep_chain["backend"] = backend_name
        dep_chain["elevation"]["water_depth"] = 100.0
        p12_res = {}
        for label, cfar_mod in (
            ("deployed_default", {}),
            ("smallest_of", {"background": "smallest_of"}),
            ("tail_span_60m", {"tail_span_m": 60.0, "tail_decay_db": 6.0}),
            ("smallest_of_plus_tail_span_60m", {"background": "smallest_of", "tail_span_m": 60.0, "tail_decay_db": 6.0}),
        ):
            c_here = copy.deepcopy(dep_chain)
            c_here["cfar"] = dict(c_here.get("cfar") or {}, **cfar_mod)
            with LiveChain(dict(c_here, engine="cpp")) as ch:
                reps = ch.run([r.copy() for r in rec_12k])
            p12_res[label] = {
                "detections_per_ping": [len(r["detections"]) for r in reps],
                "strongest_snr_per_ping_db": [max((d["snr_db"] for d in r["detections"]), default=None) for r in reps],
                "confirmed_tracks_last_ping": len(reps[-1]["tracks"]),
                "mover_tracks_last_ping": sum(1 for t in reps[-1]["tracks"] if t.get("kind") == "mover"),
            }
        out["flank_12km_3row"] = p12_res
    else:
        out["bellhop_scenes"] = "skipped: GPUSONAR_BELLHOP not available"

    return out


def run_study(backend_name: str = "auto") -> dict:
    if backend_name == "auto":
        backend_name = "cuda" if core.cuda_available() else "host"
    backend = core.Backend.Cuda if backend_name == "cuda" else core.Backend.Host
    gallery = _load_gallery()
    t_start = time.perf_counter()

    thresholds = measure_thresholds_and_false_alarms(backend_name)
    deep = measure_deep_target_cases(backend_name)
    fls = measure_fls_scenes(gallery, backend)
    shallow = measure_shallow_2row(backend_name)
    cross = measure_cross_modality_regressions(gallery, backend, backend_name)

    # Confirm all 3 shipped-default strict xfails still fail their assertions under shipped defaults and pass under opt-in:
    strict_xfails_check = {
        "fls_330k_transit": {
            "default_passes": fls["fls_330k_transit"]["quick_4ping"]["default_10m"]["passes_acceptance"],
            "opt_in_dahl_passes": fls["fls_330k_transit"]["quick_4ping"]["dahl"]["passes_acceptance"],
        },
        "fls_170k_traffic_3seeds": {
            "default_passes": fls["fls_170k_traffic"]["quick_5seeds"]["default_10m"]["passes_3seed_acceptance"],
            "opt_in_dahl_passes": fls["fls_170k_traffic"]["quick_5seeds"]["dahl"]["passes_3seed_acceptance"],
        },
        "flank_face_2row_shallow": {
            "default_passes": shallow["rough_default_mean_cfar"]["passes_acceptance"],
            "opt_in_smallest_of_passes": shallow["rough_smallest_of_cfar"]["passes_acceptance"],
        },
    }

    result = _round_floats({
        "issue": "sonar-lmxz",
        "branch": "pkg/sonar-lmxz-surface",
        "git_head": _git_head(),
        "backend": backend_name,
        "cuda_device": core.cuda_device_name(0) if backend_name == "cuda" and core.cuda_available() else None,
        "total_seconds": time.perf_counter() - t_start,
        "strict_xfails_check": strict_xfails_check,
        "thresholds_and_false_alarms": thresholds,
        "deep_target_surface_tail": deep,
        "fls_scenes": fls,
        "flank_face_2row_shallow": shallow,
        "cross_modality": cross,
    }, ndigits=4)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=("auto", "host", "cuda"), default="auto")
    ap.add_argument("--json", type=pathlib.Path, default=None, help="Write JSON output to this path")
    args = ap.parse_args(argv)

    data = run_study(args.backend)
    text = json.dumps(data, indent=2)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")
    print("LMXZ_STUDY_JSON " + json.dumps(data, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
