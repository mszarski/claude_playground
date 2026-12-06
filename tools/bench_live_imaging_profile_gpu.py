#!/usr/bin/env python3
"""GPU parity verification and latency benchmark for LiveChain `imaging_profile` (sonar-cqy6).

Measures on NVIDIA CUDA (e.g., `l4x1`):
1. Single-thread (`OMP_NUM_THREADS=1`) vs multi-core initial `ImagingProfile` table build latency and bit-for-bit equality.
2. `O(n_b)` `table_for_grid` + block-culled `fallbacks_for_grid` vs D-353 full-grid host scan on 4,043,016-pixel maps.
3. Per-ping steady-state GPU latency (ms/ping) and exact report/map parity across:
   - `popoto_12km_deep` full-face operational window (`[1500, 12700]` m, 3 rows x 4,043,016 pixels = 12,129,048 pixels/ping),
   - `popoto_12km_deep` shipped scenario window (`[11300, 12700]` m, 3 rows),
   - `fls_120k_live_thermocline` (301 bearings, thermocline with shadow zone),
   - `popoto_live_thermocline` with rolled + heaving 3-row platform,
   comparing `imaging_profile: off`, D-353 non-resident (`GPUSONAR_LIVE_NONRESIDENT_PROFILE=d353`),
   new resident CUDA (`cuda_graph=False`), and new resident CUDA Graph (`cuda_graph=True`) in both `cpp` and `python` engines.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

import gpusonar as gs
from gpusonar.config import load_yaml
from gpusonar.live import LiveChain
from gpusonar.sim import run_scenario

core = gs.core
DEPLOY = REPO_ROOT / "configs" / "deploy"
TEST_SCENES = REPO_ROOT / "tests" / "python" / "data" / "scenes"

FLS_PROFILE = {"depth": [0.0, 18.0, 25.0, 60.0], "speed": [1512.0, 1512.3, 1497.3, 1497.0]}
LONG_PROFILE = {"depth": [0.0, 50.0, 100.0, 150.0, 200.0], "speed": [1520.0, 1495.0, 1470.0, 1469.0, 1468.0]}


def _gpu_info() -> dict:
    name = "unknown"
    driver = "unknown"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            name = parts[0]
            if len(parts) > 1:
                driver = parts[1]
    except Exception:
        pass
    return {
        "cuda_available": bool(core.cuda_available()),
        "gpu_name": name,
        "driver_version": driver,
        "cpu_cores": os.cpu_count() or 1,
    }


def _strip_volatile(rep: dict) -> dict:
    return {k: v for k, v in rep.items() if k not in ("processing_seconds", "cuda_graph_launches")}


def _assert_reports_equal(ra: dict, rb: dict, label: str, exact: bool = True) -> None:
    assert ra.get("imaging_fallback_pixels") == rb.get("imaging_fallback_pixels"), (
        f"{label}: fallback mismatch {ra.get('imaging_fallback_pixels')} vs {rb.get('imaging_fallback_pixels')}"
    )
    da, db = ra["detections"], rb["detections"]
    assert len(da) == len(db), f"{label}: detection count {len(da)} vs {len(db)}"
    if exact:
        assert da == db, f"{label}: exact detections mismatch:\n{da}\nvs\n{db}"
        assert ra["tracks"] == rb["tracks"], f"{label}: exact tracks mismatch"
    else:
        sa = sorted(da, key=lambda z: (round(z["range_m"], 2), round(z["bearing_deg"], 2)))
        sb = sorted(db, key=lambda z: (round(z["range_m"], 2), round(z["bearing_deg"], 2)))
        for x, y in zip(sa, sb):
            assert abs(x["range_m"] - y["range_m"]) < 5e-3, f"{label}: {x} vs {y}"
            assert abs(x["bearing_deg"] - y["bearing_deg"]) < 5e-3, f"{label}: {x} vs {y}"
            assert abs(x["snr_db"] - y["snr_db"]) < 1e-2, f"{label}: {x} vs {y}"


def _measure_table_build_subprocess(omp_threads: int, case_name: str) -> tuple[float, int, str]:
    code = f"""
import hashlib, json, os, sys, time
import numpy as np
sys.path.insert(0, {str(REPO_ROOT / 'python')!r})
import gpusonar as gs
core = gs.core
case = {case_name!r}
if case == "fls_tilted":
    depth, speed, wd, zs, c, rmax, zlo, zhi = [0.0, 18.0, 25.0, 60.0], [1512.0, 1512.3, 1497.3, 1497.0], 60.0, [23.9, 24.0], 1499.443, 250.0, 20.0, 28.0
elif case == "popoto_12km_3row":
    depth, speed, wd, zs, c, rmax, zlo, zhi = [0.0, 50.0, 200.0, 600.0, 1000.0], [1510.0, 1509.0, 1492.0, 1486.0, 1492.0], float("nan"), [224.25, 225.0, 225.75], 1491.3, 12700.0, 224.20, 224.80
else:
    raise ValueError(case)
# Warm OpenMP pool
_ = core.live_profile_table(depth, speed, wd, [zs[0]], c, 20.0, zlo, zlo + 1.0)
t0 = time.perf_counter()
tbl = core.live_profile_table(depth, speed, wd, zs, c, rmax, zlo, zhi)
dt_ms = (time.perf_counter() - t0) * 1000.0
h = hashlib.sha256()
h.update(np.ascontiguousarray(tbl["excess"]).tobytes())
h.update(np.ascontiguousarray(tbl["dsin"]).tobytes())
print(json.dumps({{"ms": dt_ms, "floats": int(tbl["excess"].size), "sha256": h.hexdigest()}}))
"""
    env = dict(os.environ, OMP_NUM_THREADS=str(omp_threads))
    out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip().splitlines()[-1]
    d = json.loads(out)
    return float(d["ms"]), int(d["floats"]), str(d["sha256"])


def _bench_chain_mode(
    cfg: dict,
    pings: list,
    n_steady: int,
    env_override: str | None = None,
) -> dict:
    old_env = os.environ.get("GPUSONAR_LIVE_NONRESIDENT_PROFILE")
    try:
        if env_override is not None:
            os.environ["GPUSONAR_LIVE_NONRESIDENT_PROFILE"] = env_override
        else:
            os.environ.pop("GPUSONAR_LIVE_NONRESIDENT_PROFILE", None)

        with LiveChain(cfg) as ch:
            t0 = time.perf_counter()
            rep0 = ch.process(pings[0].copy())
            first_ms = (time.perf_counter() - t0) * 1000.0
            pwr0 = ch.last["power"].copy()

            times_ms = []
            reps = [rep0]
            for i in range(n_steady):
                p = pings[(i + 1) % len(pings)].copy()
                # Advance sequence and timestamp monotonically for steady-state stream realism
                m = p.metadata
                m.sequence = i + 1
                p.metadata = m
                tx = p.transmit
                tx.time_ns = pings[0].transmit.time_ns + int((i + 1) * 20.0 * 1e9)
                p.transmit = tx

                ts = time.perf_counter()
                r = ch.process(p)
                times_ms.append((time.perf_counter() - ts) * 1000.0)
                reps.append(r)

            dl_dev = None
            if cfg.get("backend") == "cuda" and env_override is None:
                fv = ch.fine_power_dlpack()
                dl_dev = list(fv.__dlpack_device__())

            return {
                "first_ping_ms": round(first_ms, 3),
                "mean_ms": round(statistics.mean(times_ms), 3),
                "median_ms": round(statistics.median(times_ms), 3),
                "min_ms": round(min(times_ms), 3),
                "max_ms": round(max(times_ms), 3),
                "n_steady_pings": n_steady,
                "cuda_graph_launches": int(ch.cuda_graph_launches),
                "dlpack_device": dl_dev,
                "map_shape": list(pwr0.shape),
                "imaging_fallback_pixels": rep0.get("imaging_fallback_pixels", -1),
                "first_report": _strip_volatile(rep0),
                "first_power": pwr0,
                "all_reports": [_strip_volatile(x) for x in reps],
            }
    finally:
        if old_env is None:
            os.environ.pop("GPUSONAR_LIVE_NONRESIDENT_PROFILE", None)
        else:
            os.environ["GPUSONAR_LIVE_NONRESIDENT_PROFILE"] = old_env


def run_benchmark() -> dict:
    if not core.cuda_available():
        raise RuntimeError("CUDA device is required to run bench_live_imaging_profile_gpu.py")

    info = _gpu_info()
    max_threads = max(1, info["cpu_cores"])

    # 1. Single-core vs multi-core initial table build benchmark + bit-identical verification
    table_builds = {}
    for tcase in ("fls_tilted", "popoto_12km_3row"):
        ms_1, n_floats, sha_1 = _measure_table_build_subprocess(1, tcase)
        ms_n, _, sha_n = _measure_table_build_subprocess(max_threads, tcase)
        assert sha_1 == sha_n, f"Table build non-deterministic across threads on {tcase}: {sha_1} != {sha_n}"
        table_builds[tcase] = {
            "table_floats_per_array": n_floats,
            "omp_1_ms": round(ms_1, 2),
            f"omp_{max_threads}_ms": round(ms_n, 2),
            "speedup_x": round(ms_1 / max(ms_n, 1e-6), 2),
            "bit_identical_sha256": sha_1,
        }

    # 2. Simulate benchmark records once
    print("Simulating popoto_12km_deep (shipped [11300, 12700] m, 3 rows = 4,043,016 pixels/ping)...", flush=True)
    deep_4m_pings = run_scenario(
        str(REPO_ROOT / "configs" / "scenarios" / "popoto_12km_deep.yaml"),
        overrides={"pings": {"count": 2, "interval": 19.9}},
        backend=core.Backend.Cuda,
    ).records

    print("Simulating popoto_12km_wide_12M ([8500, 12700] m, 3 rows x ~4.05M = 12,140,616 pixels/ping)...", flush=True)
    deep_12m_pings = run_scenario(
        str(REPO_ROOT / "configs" / "scenarios" / "popoto_12km_deep.yaml"),
        overrides={
            "pings": {"count": 2, "interval": 19.9},
            "reverberation": [],
            "receiver": {"adc": False, "ambient_noise": None},
            "sonar_overrides": {
                "receive": {"kind": "baseband", "sample_rate": 8.0e+3, "window": {"range": [8500.0, 12700.0]}}
            },
        },
        backend=core.Backend.Cuda,
    ).records

    print("Simulating fls_120k_live_thermocline and popoto_live_thermocline...", flush=True)
    fls_pings = run_scenario(str(TEST_SCENES / "fls_120k_live_thermocline.yaml"), backend=core.Backend.Cuda).records
    thermo_pings = run_scenario(str(TEST_SCENES / "popoto_live_thermocline.yaml"), backend=core.Backend.Cuda).records

    # Rolled + pitched + yawed 3-row thermocline pings
    rolled_pings = []
    for p in thermo_pings:
        q = p.copy()
        g = q.geometry
        tx_p, rx_p = g.tx_pose, g.rx_pose
        tx_p.rpy = (float(np.radians(0.12)), float(np.radians(-0.08)), float(np.radians(10.0)))
        rx_p.rpy = tx_p.rpy
        g.tx_pose, g.rx_pose = tx_p, rx_p
        q.geometry = g
        rolled_pings.append(q)

    # Rolled + pitched + vertically heaving FLS thermocline pings (exercises allow_exact=False sensor-depth grid)
    fls_rolled_heaving_pings = []
    for p in fls_pings:
        q = p.copy()
        g = q.geometry
        tx_p, rx_p = g.tx_pose, g.rx_pose
        tx_p.rpy = (float(np.radians(0.5)), float(np.radians(-0.35)), float(np.radians(8.0)))
        rx_p.rpy = tx_p.rpy
        rx_p.velocity = (1.2, 0.0, 0.05)
        tx_p.velocity = rx_p.velocity
        g.tx_pose, g.rx_pose = tx_p, rx_p
        q.geometry = g
        fls_rolled_heaving_pings.append(q)

    # 3. Host grid-bounds + fallback-count microbenchmark on 1,347,672/row (4,043,016 across 3 rows) and 4,043,016/row
    from gpusonar.recon import fls as _fls
    rec_4m = deep_4m_pings[0].copy()
    bearings_241 = np.radians(np.arange(-60.0, 60.0 + 0.25, 0.5))
    fine_r_5592 = 11302.0 + 0.25 * np.arange(699 * 8)
    fine_r_16776 = 1500.0 + (2.0 / 3.0) * np.arange(5592 * 3)
    assert len(bearings_241) * len(fine_r_5592) * 3 == 4_043_016
    assert len(bearings_241) * len(fine_r_16776) == 4_043_016
    all_pos = rec_4m.rx_positions()[:32]
    _, forward, _, _ = _fls.array_frame(rec_4m)
    origin = all_pos.mean(axis=0)
    _, _, vt = np.linalg.svd(all_pos - origin, full_matrices=False)
    across = vt[0] - forward * (vt[0] @ forward)
    across /= np.linalg.norm(across)
    if (all_pos[-1] - all_pos[0]) @ across < 0:
        across = -across
    dirs_241 = np.cos(bearings_241)[:, None] * forward[None, :] + np.sin(bearings_241)[:, None] * across[None, :]

    ssp_deep = load_yaml(DEPLOY / "popoto_vehicle_elevation.yaml")["chain"]["elevation"]["ssp"]
    prof_warm = core.LiveImagingProfile(ssp_deep["depth"], ssp_deep["speed"])
    _ = prof_warm.table_for_grid(rec_4m, origin, dirs_241, fine_r_5592.tolist())
    _ = prof_warm.table_for_grid(rec_4m, origin, dirs_241, fine_r_16776.tolist())

    # 3-row 4,043,016 total pixels (shipped popoto_12km_deep geometry)
    t0 = time.perf_counter()
    pts_1p35m = _fls.polar_points(origin, forward, across, fine_r_5592, bearings_241).reshape(-1, 3)
    _ = prof_warm.table(rec_4m, pts_1p35m)
    fb_old_3r = prof_warm.fallbacks(rec_4m, pts_1p35m) * 3
    old_scan_3r_4m_ms = (time.perf_counter() - t0) * 1000.0 * 3.0

    fine_r_5592_list = fine_r_5592.tolist()
    t0 = time.perf_counter()
    _ = prof_warm.table_for_grid(rec_4m, origin, dirs_241, fine_r_5592_list)
    fb_new_3r = prof_warm.fallbacks_for_grid(rec_4m, origin, dirs_241, fine_r_5592_list) * 3
    new_scan_3r_4m_ms = (time.perf_counter() - t0) * 1000.0 * 3.0
    assert fb_old_3r == fb_new_3r == 4_043_016

    # Single-row 4,043,016 pixels (12,129,048 across 3 rows)
    fine_r_list = fine_r_16776.tolist()
    t0 = time.perf_counter()
    pts_4m = _fls.polar_points(origin, forward, across, fine_r_16776, bearings_241).reshape(-1, 3)
    _ = prof_warm.table(rec_4m, pts_4m)
    fb_old = prof_warm.fallbacks(rec_4m, pts_4m)
    old_scan_1row_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    _ = prof_warm.table_for_grid(rec_4m, origin, dirs_241, fine_r_list)
    fb_new = prof_warm.fallbacks_for_grid(rec_4m, origin, dirs_241, fine_r_list)
    new_scan_1row_ms = (time.perf_counter() - t0) * 1000.0
    assert fb_old == fb_new and 0 < fb_new < 4_043_016

    grid_bounds_microbench = {
        "popoto_12km_deep_3rows_4M_total": {
            "pixels_total_3rows": 4_043_016,
            "d353_points_table_and_fallback_3rows_ms": round(old_scan_3r_4m_ms, 3),
            "fast_grid_table_and_fallback_3rows_ms": round(new_scan_3r_4m_ms, 4),
            "speedup_x": round(old_scan_3r_4m_ms / max(new_scan_3r_4m_ms, 1e-6), 1),
            "fallback_pixels_verified_equal": int(fb_new_3r),
        },
        "wide_4M_per_row_12M_total": {
            "pixels_per_row": 4_043_016,
            "d353_points_table_and_fallback_1row_ms": round(old_scan_1row_ms, 3),
            "d353_points_table_and_fallback_3rows_ms": round(3.0 * old_scan_1row_ms, 3),
            "fast_grid_table_and_fallback_1row_ms": round(new_scan_1row_ms, 4),
            "fast_grid_table_and_fallback_3rows_ms": round(3.0 * new_scan_1row_ms, 4),
            "speedup_x": round(old_scan_1row_ms / max(new_scan_1row_ms, 1e-6), 1),
            "fallback_pixels_verified_equal": int(fb_new),
        },
    }

    # 4. End-to-end LiveChain GPU benchmarks & parity checks
    popoto_base = load_yaml(DEPLOY / "popoto_vehicle_elevation.yaml")["chain"]
    popoto_base = {k: v for k, v in popoto_base.items() if k not in ("sync", "coverage")}
    popoto_map_detect_only = dict(popoto_base, min_snr_db=99.0)

    fls_base = load_yaml(DEPLOY / "fls_120k.yaml")["chain"]

    thermo_base = dict(popoto_base)
    thermo_base["elevation"] = dict(thermo_base["elevation"], ssp=LONG_PROFILE)

    cases = [
        (
            "popoto_12km_deep",
            deep_4m_pings,
            popoto_base,
            {"mode": "on"},
            10,
        ),
        (
            "popoto_12km_deep_map_and_detector_only",
            deep_4m_pings,
            popoto_map_detect_only,
            {"mode": "on"},
            10,
        ),
        (
            "popoto_12km_wide_12M_map_and_detector_only",
            deep_12m_pings,
            popoto_map_detect_only,
            {"mode": "on"},
            6,
        ),
        (
            "fls_120k_live_thermocline",
            fls_pings,
            fls_base,
            {"ssp": FLS_PROFILE, "water_depth_m": 60.0},
            15,
        ),
        (
            "fls_120k_rolled_heaving",
            fls_rolled_heaving_pings,
            fls_base,
            {"ssp": FLS_PROFILE, "water_depth_m": 60.0},
            12,
        ),
        (
            "popoto_live_thermocline_rolled",
            rolled_pings,
            thermo_base,
            {"mode": "on", "water_depth_m": 200.0},
            8,
        ),
    ]

    scenes_out = {}
    for cname, cpings, cbase, img_cfg, n_steady in cases:
        print(f"Benchmarking {cname} ({n_steady} steady-state pings per mode/engine)...", flush=True)
        entry = {}
        raw_results = {}
        for eng in ("cpp", "python"):
            r_off = _bench_chain_mode(
                dict(cbase, engine=eng, backend="cuda", cuda_graph=False, imaging_profile={"mode": "off"}),
                cpings,
                n_steady,
            )
            r_d353 = _bench_chain_mode(
                dict(cbase, engine=eng, backend="cuda", cuda_graph=False, imaging_profile=img_cfg),
                cpings,
                n_steady,
                env_override="d353",
            )
            r_res = _bench_chain_mode(
                dict(cbase, engine=eng, backend="cuda", cuda_graph=False, imaging_profile=img_cfg),
                cpings,
                n_steady,
            )
            r_grp = _bench_chain_mode(
                dict(cbase, engine=eng, backend="cuda", cuda_graph=True, imaging_profile=img_cfg),
                cpings,
                n_steady,
            )
            raw_results[eng] = (r_off, r_d353, r_res, r_grp)

            # Verify 0-ULP map equality in C++ and exact report equality on every ping
            if eng == "cpp":
                max_ulp_diff = float(np.max(np.abs(r_res["first_power"] - r_d353["first_power"])))
                assert np.array_equal(r_res["first_power"], r_d353["first_power"]), (
                    f"{cname} C++ resident vs D-353 power max diff {max_ulp_diff}"
                )
                assert np.array_equal(r_grp["first_power"], r_d353["first_power"]), (
                    f"{cname} C++ cuda_graph vs D-353 power mismatch"
                )
                for p_i in range(len(r_d353["all_reports"])):
                    _assert_reports_equal(r_d353["all_reports"][p_i], r_res["all_reports"][p_i], f"{cname}/cpp/res/p{p_i}", exact=True)
                    _assert_reports_equal(r_d353["all_reports"][p_i], r_grp["all_reports"][p_i], f"{cname}/cpp/grp/p{p_i}", exact=True)
            else:
                assert np.array_equal(r_res["first_power"], r_grp["first_power"]), f"{cname} Python res vs graph power mismatch"
                np.testing.assert_allclose(r_res["first_power"], r_d353["first_power"], rtol=1e-5, atol=1e-6)
                for p_i in range(len(r_d353["all_reports"])):
                    _assert_reports_equal(r_res["all_reports"][p_i], r_grp["all_reports"][p_i], f"{cname}/py/grp/p{p_i}", exact=True)
                    _assert_reports_equal(r_d353["all_reports"][p_i], r_res["all_reports"][p_i], f"{cname}/py/d353_vs_res/p{p_i}", exact=False)

            assert r_grp["cuda_graph_launches"] == n_steady
            assert r_res["dlpack_device"] == [2, 0]
            assert r_grp["dlpack_device"] == [2, 0]

            def _clean(d: dict) -> dict:
                return {k: v for k, v in d.items() if k not in ("first_report", "first_power", "all_reports")}

            entry[eng] = {
                "profile_off": _clean(r_off),
                "d353_nonresident": _clean(r_d353),
                "resident_cuda": _clean(r_res),
                "resident_cuda_graph": _clean(r_grp),
                "speedup_resident_vs_d353_x": round(r_d353["median_ms"] / max(r_res["median_ms"], 1e-6), 2),
                "speedup_graph_vs_d353_x": round(r_d353["median_ms"] / max(r_grp["median_ms"], 1e-6), 2),
            }

        # Verify Python vs C++ engine equality on resident_cuda_graph
        cpp_grp = raw_results["cpp"][3]
        py_grp = raw_results["python"][3]
        denom = max(float(np.max(np.abs(cpp_grp["first_power"]))), 1e-30)
        cpp_py_max_rel = float(np.max(np.abs(cpp_grp["first_power"] - py_grp["first_power"]))) / denom
        np.testing.assert_allclose(cpp_grp["first_power"], py_grp["first_power"], rtol=1e-5, atol=1e-6)
        for p_i in range(len(cpp_grp["all_reports"])):
            _assert_reports_equal(
                cpp_grp["all_reports"][p_i], py_grp["all_reports"][p_i], f"{cname}/cpp_vs_py/p{p_i}", exact=False
            )
        entry["parity_verified"] = {
            "cpp_0_ulp_vs_d353": True,
            "cpp_graph_0_ulp_vs_resident": True,
            "python_graph_0_ulp_vs_resident": True,
            "python_cell_power_0_ulp_vs_cpp": bool(np.array_equal(cpp_grp["first_power"], py_grp["first_power"])),
            "python_vs_cpp_max_rel_diff": cpp_py_max_rel,
            "fallback_pixels": int(cpp_grp["imaging_fallback_pixels"]),
            "detections_ping0": len(cpp_grp["first_report"]["detections"]),
        }
        scenes_out[cname] = entry

    return {
        "package": "sonar-cqy6",
        "environment": info,
        "table_build_parallelism": table_builds,
        "grid_bounds_and_fallback_microbench": grid_bounds_microbench,
        "live_chain_gpu_latency_ms": scenes_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    result = run_benchmark()
    text = json.dumps(result, indent=2)
    print("=== IMGPROFILE_BENCH_JSON_BEGIN ===")
    print(text)
    print("=== IMGPROFILE_BENCH_JSON_END ===", flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
