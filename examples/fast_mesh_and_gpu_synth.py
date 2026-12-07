#!/usr/bin/env python3
"""Benchmark NumPy vs C++20 + OpenMP mesh Kirchhoff PO + SBR + LBVH seabed shadows on a
shipwreck mesh, and verify two-stage zero-atomic tiled echo synthesis parity (`D-367`)."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

import gpusonar as gs
from gpusonar import _gpusonar as core
from gpusonar.sim import mesh_targets as mt, run_scenario


def _rel_err(a: np.ndarray, b: np.ndarray) -> float:
    denom = max(float(np.max(np.abs(b))), 1e-30)
    return float(np.max(np.abs(a - b))) / denom


def run_benchmark(n_seabed: int = 50_000, repeats: int = 3) -> dict:
    c = 1500.0
    freq_hz = 120.0e3
    k_wave = 2.0 * np.pi * freq_hz / c

    ship = mt.TriangleMesh.ship_hull(length_m=18.0, beam_m=4.5, depth_m=3.0).subdivide(0.95)
    shape = mt.MeshShape(ship, sbr_bounces=2, sbr_max_edge_m=0.80)
    tx = np.array([-5.0, -45.0, -14.0], dtype=float)
    rx = np.array([-4.3, -45.0, -14.0], dtype=float)

    rng = np.random.default_rng(2026)
    seabed = np.column_stack([
        rng.uniform(-18.0, 18.0, size=n_seabed),
        rng.uniform(-6.0, 42.0, size=n_seabed),
        np.zeros(n_seabed),
    ])
    q_batch = rng.normal(scale=80.0, size=(ship.n_faces, 3))

    # Warm up both engines so lazy BVH construction is excluded from steady-state timings.
    _ = mt.triangle_phase_integral(ship.v0, ship.v1, ship.v2, ship.areas, q_batch, engine="cpp")
    _ = shape.evaluate(tx, rx, k_wave, engine="cpp")
    _ = ship.bvh.occluded(tx, seabed[:512], engine="cpp")
    _ = ship.bvh._ensure_numpy()

    def best_of(fn):
        best = float("inf")
        out = None
        for _ in range(repeats):
            t0 = time.perf_counter()
            out = fn()
            best = min(best, time.perf_counter() - t0)
        return best, out

    t_pi_np, pi_np = best_of(
        lambda: mt.triangle_phase_integral(ship.v0, ship.v1, ship.v2, ship.areas, q_batch, engine="numpy")
    )
    t_pi_cpp, pi_cpp = best_of(
        lambda: mt.triangle_phase_integral(ship.v0, ship.v1, ship.v2, ship.areas, q_batch, engine="cpp")
    )

    t_eval_np, (pts_np, amp_np) = best_of(lambda: shape.evaluate(tx, rx, k_wave, engine="numpy"))
    t_eval_cpp, (pts_cpp, amp_cpp) = best_of(lambda: shape.evaluate(tx, rx, k_wave, engine="cpp"))

    t_occ_np, occ_np = best_of(lambda: ship.bvh.occluded(tx, seabed, engine="numpy"))
    t_occ_cpp, occ_cpp = best_of(lambda: ship.bvh.occluded(tx, seabed, engine="cpp"))

    pi_err = _rel_err(pi_cpp, pi_np)
    pts_err = _rel_err(pts_cpp, pts_np)
    amp_err = _rel_err(amp_cpp, amp_np)
    ray_mismatches = int(np.sum(occ_cpp != occ_np))

    assert pi_err < 1e-12, f"phase integral rel_err={pi_err}"
    assert pts_err < 1e-12, f"MeshShape points rel_err={pts_err}"
    assert amp_err < 1e-12, f"MeshShape amp rel_err={amp_err}"
    assert ray_mismatches == 0, f"ray_mismatches={ray_mismatches}"

    tot_np = t_pi_np + t_eval_np + t_occ_np
    tot_cpp = t_pi_cpp + t_eval_cpp + t_occ_cpp

    # Long-range flank HFM synthesis check (Host, plus CUDA / Metal when available)
    synth_cfg = {
        "name": "flank_hfm_synth_parity",
        "sonar": "sas_auv",
        "fidelity": "free_field",
        "sonar_overrides": {
            "transmit": {"waveform": {"type": "hfm", "f_start": 90.0e+3, "f_stop": 110.0e+3, "duration": 0.008}},
            "receive": {"kind": "baseband", "sample_rate": 50.0e+3, "window": {"range": [30.0, 55.0]}},
        },
        "environment": {"sound_speed": c, "absorption": "francois_garrison"},
        "platform": {"position": [0.0, 0.0, 20.0], "rpy": [0.0, 0.0, 0.0], "velocity": [2.0, 0.0, 0.0]},
        "pings": {"count": 1, "interval": 0.5},
        "scene": [
            {
                "type": "points",
                "positions": [[4.0, 40.0, 25.0], [-3.0, 44.0, 28.0]],
                "amplitude": 2.0,
                "velocity": [-2.0, 0.5, 0.0],
            },
        ],
        "receiver": {"noise_rms": 0.0, "adc": False},
        "seed": 5,
    }
    t_s0 = time.perf_counter()
    rec_host_a = run_scenario(synth_cfg, backend=core.Backend.Host).records[0].samples.array
    t_synth_host = time.perf_counter() - t_s0
    rec_host_b = run_scenario(synth_cfg, backend=core.Backend.Host).records[0].samples.array
    assert np.array_equal(rec_host_a, rec_host_b)

    synth_summary = {
        "host_time_s": round(t_synth_host, 4),
        "host_deterministic": True,
        "cuda_available": bool(core.cuda_available()),
        "metal_available": bool(core.metal_available()),
    }
    if core.cuda_available():
        t_c0 = time.perf_counter()
        rec_cuda_a = run_scenario(synth_cfg, backend=core.Backend.Cuda).records[0].samples.array
        t_synth_cuda = time.perf_counter() - t_c0
        rec_cuda_b = run_scenario(synth_cfg, backend=core.Backend.Cuda).records[0].samples.array
        cuda_rel = _rel_err(rec_cuda_a, rec_host_a)
        assert np.array_equal(rec_cuda_a, rec_cuda_b)
        assert cuda_rel < 1e-7
        synth_summary["cuda_time_s"] = round(t_synth_cuda, 4)
        synth_summary["cuda_vs_host_rel_err"] = cuda_rel
        synth_summary["cuda_deterministic_0_ulp"] = True
    if core.metal_available():
        t_m0 = time.perf_counter()
        rec_metal_a = run_scenario(synth_cfg, backend=core.Backend.Metal).records[0].samples.array
        t_synth_metal = time.perf_counter() - t_m0
        rec_metal_b = run_scenario(synth_cfg, backend=core.Backend.Metal).records[0].samples.array
        assert np.array_equal(rec_metal_a, rec_metal_b)
        synth_summary["metal_time_s"] = round(t_synth_metal, 4)
        synth_summary["metal_deterministic_0_ulp"] = True

    summary = {
        "mesh_faces_po": ship.n_faces,
        "mesh_tubes_sbr": shape.n_sbr,
        "seabed_rays": n_seabed,
        "parity": {
            "triangle_phase_integral_rel_err": pi_err,
            "mesh_shape_points_rel_err": pts_err,
            "mesh_shape_amp_rel_err": amp_err,
            "bvh_ray_mismatches": ray_mismatches,
        },
        "timings_ms": {
            "phase_integral_numpy_ms": round(1e3 * t_pi_np, 3),
            "phase_integral_cpp_ms": round(1e3 * t_pi_cpp, 3),
            "phase_integral_speedup": round(t_pi_np / max(t_pi_cpp, 1e-9), 2),
            "po_sbr_numpy_ms": round(1e3 * t_eval_np, 3),
            "po_sbr_cpp_ms": round(1e3 * t_eval_cpp, 3),
            "po_sbr_speedup": round(t_eval_np / max(t_eval_cpp, 1e-9), 2),
            "bvh_shadow_numpy_ms": round(1e3 * t_occ_np, 3),
            "bvh_shadow_cpp_ms": round(1e3 * t_occ_cpp, 3),
            "bvh_shadow_speedup": round(t_occ_np / max(t_occ_cpp, 1e-9), 2),
            "total_numpy_ms": round(1e3 * tot_np, 3),
            "total_cpp_ms": round(1e3 * tot_cpp, 3),
            "total_speedup": round(tot_np / max(tot_cpp, 1e-9), 2),
        },
        "synth": synth_summary,
    }

    print(
        f"Shipwreck mesh ({ship.n_faces} PO facets, {shape.n_sbr} SBR tubes, {n_seabed} shadow rays):\n"
        f"  triangle_phase_integral : {1e3 * t_pi_np:7.2f} ms (NumPy) -> {1e3 * t_pi_cpp:6.2f} ms (C++ OpenMP)  "
        f"[{summary['timings_ms']['phase_integral_speedup']:5.1f}x, rel_err={pi_err:.2e}]\n"
        f"  Kirchhoff PO + 2-SBR    : {1e3 * t_eval_np:7.2f} ms (NumPy) -> {1e3 * t_eval_cpp:6.2f} ms (C++ OpenMP)  "
        f"[{summary['timings_ms']['po_sbr_speedup']:5.1f}x, rel_err={amp_err:.2e}]\n"
        f"  MeshBVH seabed shadows  : {1e3 * t_occ_np:7.2f} ms (NumPy) -> {1e3 * t_occ_cpp:6.2f} ms (C++ OpenMP)  "
        f"[{summary['timings_ms']['bvh_shadow_speedup']:5.1f}x, mismatches={ray_mismatches}]\n"
        f"  TOTAL mesh pipeline     : {1e3 * tot_np:7.2f} ms (NumPy) -> {1e3 * tot_cpp:6.2f} ms (C++ OpenMP)  "
        f"[{summary['timings_ms']['total_speedup']:5.1f}x]"
    )
    print("Echo synthesis check:", json.dumps(synth_summary))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seabed-rays", type=int, default=50_000, help="Number of seabed shadow rays")
    ap.add_argument("--repeats", type=int, default=3, help="Best-of-N timing repeats")
    ap.add_argument("--json", default=None, help="Optional JSON output path")
    args = ap.parse_args()
    res = run_benchmark(n_seabed=args.seabed_rays, repeats=args.repeats)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
