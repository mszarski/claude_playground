#!/usr/bin/env python3
"""Runnable Ping-1 cold-start and warm-cache benchmark for `LiveChain` (`ImagingProfile` & `Coverage`).

Measures cold-start (`GPUSONAR_PROFILE_TABLE_CACHE=0`) and warm-cache (`GPUSONAR_PROFILE_TABLE_CACHE=1`)
latencies across:
1. 3-row 12.7 km curved `temperate_climatology` `ImagingProfile` build (`4,043,016` map pixels across 3 rows),
2. Tilted FLS `fls_120k_live_thermocline` `ImagingProfile` + `LiveChain` Ping 1,
3. 11-depth shallow-water boundary-reverberation `Coverage` own-depth sweep (`workers=1` vs auto `workers=0`),
across `Backend.Host` (and `Backend.Cuda` / `Backend.Metal` when available on the machine).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

import gpusonar as gs
from gpusonar import coverage
from gpusonar.config import load_yaml
from gpusonar.live import LiveChain
from gpusonar.sim import make_pose, run_scenario
from gpusonar.sonar import SonarModel

core = gs.core

TEMPERATE_CLIMATOLOGY = {
    "depth": [0.0, 50.0, 200.0, 600.0, 1000.0],
    "speed": [1510.0, 1509.0, 1492.0, 1486.0, 1492.0],
}
FLS_THERMOCLINE = {
    "depth": [0.0, 18.0, 25.0, 60.0],
    "speed": [1512.0, 1512.3, 1497.3, 1497.0],
}


def _make_flank_3row_12km_record() -> gs.PingRecord:
    overrides = {
        "nominal_sound_speed": 1491.3,
        "array": {
            "layout": "stacked_lines",
            "count": 32,
            "pitch": 0.15,
            "axis": [1, 0, 0],
            "boresight": [0, 1, 0],
            "rows": [
                {"up": -0.75, "out": 0.0},
                {"up": -0.20, "out": 0.0},
                {"up": 0.75, "out": 0.0},
            ],
        },
        "transmit": {
            "kind": "point",
            "lever_arm": [0.0, 0.0, 1.0],
            "waveform": {
                "type": "lfm",
                "f_start": 4.0e+3,
                "f_stop": 6.0e+3,
                "duration": 1.0,
                "window_alpha": 0.05,
                "source_level_db_rms": 197.0,
            },
        },
        "receive": {
            "kind": "baseband",
            "sample_rate": 4.0e+3,
            "window": {"range": [11300.0, 12700.0]},
        },
    }
    sonar = SonarModel.load("flank_32", overrides)
    return sonar.make_record(make_pose(position=(0.0, 0.0, 225.0)), environment={"sound_speed": 1491.3})


def run_benchmark() -> dict:
    rec_3row = _make_flank_3row_12km_record()
    bearings = np.radians(np.arange(-60.0, 60.0 + 0.25, 0.5))
    fine_r = (11302.0 + 0.25 * np.arange(699 * 8)).tolist()
    dirs = np.column_stack([np.cos(bearings), np.sin(bearings), np.zeros_like(bearings)])
    rx_pos = rec_3row.rx_positions()
    row_origins = [rx_pos[r * 32:(r + 1) * 32].mean(axis=0) for r in range(3)]

    # 1. 3-row 12.7 km curved temperate_climatology ImagingProfile table build (4,043,016 pixels across 3 rows)
    os.environ["GPUSONAR_PROFILE_TABLE_CACHE"] = "0"
    t0 = time.perf_counter()
    cold_tbl_12k = core.live_profile_table(
        TEMPERATE_CLIMATOLOGY["depth"], TEMPERATE_CLIMATOLOGY["speed"], float("nan"),
        [224.25, 224.80, 225.75], 1491.3, 12700.0, 224.20, 224.80,
    )
    cold_12k_table_ms = (time.perf_counter() - t0) * 1e3

    os.environ["GPUSONAR_PROFILE_TABLE_CACHE"] = "1"
    _ = core.live_profile_table(
        TEMPERATE_CLIMATOLOGY["depth"], TEMPERATE_CLIMATOLOGY["speed"], float("nan"),
        [224.25, 224.80, 225.75], 1491.3, 12700.0, 224.20, 224.80,
    )
    t0 = time.perf_counter()
    _ = core.live_profile_table(
        TEMPERATE_CLIMATOLOGY["depth"], TEMPERATE_CLIMATOLOGY["speed"], float("nan"),
        [224.25, 224.80, 225.75], 1491.3, 12700.0, 224.20, 224.80,
    )
    warm_12k_table_ms = (time.perf_counter() - t0) * 1e3

    # 3-row LiveImagingProfile cold vs warm (zero-copy finalized shared_ptr reuse)
    os.environ["GPUSONAR_PROFILE_TABLE_CACHE"] = "0"
    prof_cold = core.LiveImagingProfile(TEMPERATE_CLIMATOLOGY["depth"], TEMPERATE_CLIMATOLOGY["speed"])
    t0 = time.perf_counter()
    fb_cold = 0
    for r_idx, org in enumerate(row_origins):
        sub_rec = rec_3row.copy()
        g = sub_rec.geometry
        g.rx = list(g.rx)[r_idx * 32:(r_idx + 1) * 32]
        sub_rec.geometry = g
        _ = prof_cold.table_for_grid(sub_rec, org, dirs, fine_r)
        fb_cold += prof_cold.fallbacks_for_grid(sub_rec, org, dirs, fine_r)
    cold_3row_live_ms = (time.perf_counter() - t0) * 1e3

    os.environ["GPUSONAR_PROFILE_TABLE_CACHE"] = "1"
    prof_seed = core.LiveImagingProfile(TEMPERATE_CLIMATOLOGY["depth"], TEMPERATE_CLIMATOLOGY["speed"])
    sub_recs = []
    for r_idx, org in enumerate(row_origins):
        sub_rec = rec_3row.copy()
        g = sub_rec.geometry
        g.rx = list(g.rx)[r_idx * 32:(r_idx + 1) * 32]
        sub_rec.geometry = g
        sub_recs.append((sub_rec, org))
        _ = prof_seed.table_for_grid(sub_rec, org, dirs, fine_r)

    prof_warm = core.LiveImagingProfile(TEMPERATE_CLIMATOLOGY["depth"], TEMPERATE_CLIMATOLOGY["speed"])
    t0 = time.perf_counter()
    fb_warm = 0
    for sub_rec, org in sub_recs:
        _ = prof_warm.table_for_grid(sub_rec, org, dirs, fine_r)
        fb_warm += prof_warm.fallbacks_for_grid(sub_rec, org, dirs, fine_r)
    warm_3row_live_ms = (time.perf_counter() - t0) * 1e3
    assert fb_cold == fb_warm
    assert 0 <= fb_cold <= 4_043_016

    # 2. Tilted FLS fls_120k_live_thermocline table + LiveChain Ping-1 cold vs warm
    os.environ["GPUSONAR_PROFILE_TABLE_CACHE"] = "0"
    t0 = time.perf_counter()
    _ = core.live_profile_table(
        FLS_THERMOCLINE["depth"], FLS_THERMOCLINE["speed"], 60.0,
        [23.9, 24.0], 1499.443, 250.0, 20.0, 28.0,
    )
    cold_fls_table_ms = (time.perf_counter() - t0) * 1e3

    fls_pings = run_scenario(str(REPO_ROOT / "tests" / "python" / "data" / "scenes" / "fls_120k_live_thermocline.yaml")).records
    fls_base = dict(
        load_yaml(REPO_ROOT / "configs" / "deploy" / "fls_120k.yaml")["chain"],
        bearings_deg=[-10.0, 40.0, 0.4],
        imaging_profile={"mode": "scene", "ssp": FLS_THERMOCLINE, "water_depth_m": 60.0},
    )

    backends = ["host"]
    if core.cuda_available():
        backends.append("cuda")
    if core.metal_compiled() and core.metal_available():
        backends.append("metal")

    fls_chain_timings = {}
    for backend in backends:
        os.environ["GPUSONAR_PROFILE_TABLE_CACHE"] = "0"
        with LiveChain(dict(fls_base, engine="cpp", backend=backend)) as ch_cold:
            t0 = time.perf_counter()
            rep_c = ch_cold.process(fls_pings[0].copy())
            ping1_cold_ms = (time.perf_counter() - t0) * 1e3

        os.environ["GPUSONAR_PROFILE_TABLE_CACHE"] = "1"
        with LiveChain(dict(fls_base, engine="cpp", backend=backend)) as ch_seed:
            _ = ch_seed.process(fls_pings[0].copy())
        with LiveChain(dict(fls_base, engine="cpp", backend=backend)) as ch_warm:
            t0 = time.perf_counter()
            rep_w = ch_warm.process(fls_pings[0].copy())
            ping1_warm_ms = (time.perf_counter() - t0) * 1e3
            t0 = time.perf_counter()
            _ = ch_warm.process(fls_pings[1].copy())
            ping2_steady_ms = (time.perf_counter() - t0) * 1e3

        assert rep_c["detections"] == rep_w["detections"]
        fls_chain_timings[backend] = {
            "ping1_cold_ms": round(ping1_cold_ms, 2),
            "ping1_warm_cache_ms": round(ping1_warm_ms, 2),
            "ping2_steady_ms": round(ping2_steady_ms, 2),
            "detections": len(rep_c["detections"]),
            "fallback_pixels": int(rep_c["imaging_fallback_pixels"]),
        }

    # 3. 11-depth shallow-water boundary-reverberation Coverage sweep
    cov_cfg = {
        "classes": [
            {"name": "ship", "ts_db": 25.0, "depth_m": [2.0, 6.0]},
            {"name": "xl_auv", "ts_db": 5.0, "depth_m": [20.0, 200.0]},
            {"name": "large_submerged", "ts_db": 25.0, "depth_m": [30.0, 300.0]},
        ],
        "budget": {
            "source_level_db": 197.0,
            "noise_spectrum_db": 51.46,
            "array_gain_db": 13.83,
            "absorption_db_per_km": 0.32,
        },
        "water_depth_m": 100.0,
        "bottom": {"speed": 1650.0, "density": 1.9, "attenuation": 0.8},
        "surface": {"rms_height_m": 0.134},
        "reverberation": {
            "items": [
                {"model": "lambert", "mu_db": -27.0, "boundary": "bottom"},
                {"model": "chapman_harris", "wind_speed": 5.0, "boundary": "surface"},
            ],
            "frequency_hz": 5000.0,
            "steer_deg": 60.0,
            "rows_gain_db": 4.06,
        },
        "own_depth_limits_m": [5.0, 500.0],
        "bottom_clearance_m": 10.0,
    }
    w = coverage.water(TEMPERATE_CLIMATOLOGY["depth"], TEMPERATE_CLIMATOLOGY["speed"], rung="supplied")
    sonar_d = {"f_centre": 5000.0, "bandwidth": 2000.0, "pulse": 1.0, "beam_integral": 0.12}
    snr_grid = list(coverage.PD_SNR_DB)
    pd_grid = [float(1.0 / (1.0 + 10.0 ** ((12.2 - s) / 3.0))) for s in snr_grid]

    t0 = time.perf_counter()
    cov_w1 = coverage.summary(w, 100.0, 50.0, dict(cov_cfg, workers=1), sonar_d, (snr_grid, pd_grid), (750.0, 12700.0), 0.4)
    cov_1thread_ms = (time.perf_counter() - t0) * 1e3

    t0 = time.perf_counter()
    cov_auto = coverage.summary(w, 100.0, 50.0, cov_cfg, sonar_d, (snr_grid, pd_grid), (750.0, 12700.0), 0.4)
    cov_auto_ms = (time.perf_counter() - t0) * 1e3

    return {
        "cpu_cores": os.cpu_count() or 1,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "auto"),
        "backends_tested": backends,
        "flank_12p7km_3row_temperate_climatology": {
            "table_floats": int(cold_tbl_12k["excess"].size),
            "map_pixels_3rows": 4_043_016,
            "cold_profile_table_ms": round(cold_12k_table_ms, 2),
            "warm_profile_table_ms": round(warm_12k_table_ms, 2),
            "cold_3row_live_imaging_ms": round(cold_3row_live_ms, 2),
            "warm_3row_live_imaging_ms": round(warm_3row_live_ms, 3),
            "fallback_pixels": int(fb_cold),
        },
        "fls_120k_live_thermocline": {
            "cold_tilted_table_ms": round(cold_fls_table_ms, 2),
            "live_chain_by_backend": fls_chain_timings,
        },
        "coverage_11_own_depths_12p7km": {
            "workers_1_ms": round(cov_1thread_ms, 2),
            "workers_auto_ms": round(cov_auto_ms, 2),
            "recommended_own_depth_m": cov_auto["recommend"]["own_depth_m"],
            "recommended_gain_m": cov_auto["recommend"]["gain_m"],
            "parity_workers1_eq_auto": (
                {k: v for k, v in cov_w1.items() if k != "seconds"}
                == {k: v for k, v in cov_auto.items() if k != "seconds"}
            ),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    res = run_benchmark()
    txt = json.dumps(res, indent=2)
    print(txt)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
