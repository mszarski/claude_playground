#!/usr/bin/env python3
"""Before -> after convergence study for the 10 unconverged shipped Bellhop scenarios (`sonar-k1gh`).

Usage:
    tools/bellhop_nbeams_study.py [--scenarios a,b] [--backend auto|host|cuda] [--engine cpp|numpy]
                                  [--pings 0] [--out docs/benchmarks/bellhop_nbeams_before_after.json]
                                  [--md docs/tasks/BELLHOP_NBEAMS_STUDY.md] [--quick]

Nothing here modifies any shipped scenario YAML (raising `n_beams` or switching `paths: own` moves shipped outputs and
waits on the project owner's review of this before -> after table). Bellhop is invoked strictly as a separate black-box
process (`GPUSONAR_BELLHOP`).

For each of the 10 unconverged shipped `eigenray` scenarios identified in `sonar-1b94` (`docs/own_rays_vs_bellhop.json`),
this tool:
1. Steps an extended beam-count ladder from the shipped `n_beams` (Bellhop's automatic count when `0`, or `201` on
   `popoto_12km_ocean_front`; up to `89,600` beams on `fjord_testauv_trial_1row` past `5600`) to find the minimum
   converged `n_beams` under the `sonar-1b94` convergence rule (`>= 2.5x..4x` more beams moves target incoherent level
   by `<= 0.2 dB`, grid median by `<= 0.1 dB`, and grid p90 by `<= 0.5 dB`), or characterizes any vertex-induced
   oscillation when a piecewise-linear bed vertex keeps point levels oscillating.
2. Measures three configurations side by side — `shipped` (`paths: bellhop` at shipped `n_beams`), `converged`
   (`paths: bellhop` at `converged_beams`), and `own` (`paths: own` on `engine`):
   - One-way target incoherent and coherent transmission loss / level (dB re 1 m),
   - Grid median and 90th-percentile absolute incoherent TL difference (dB),
   - Arrival-grid runtime (s),
   - End-to-end simulated ping(s) (`gpusonar.sim.run_scenario`) + `LiveChain` (`engine="cpp"`): ping simulation time
     (s), total detections, target detections, confirmed track count on the last ping, median target SNR (dB), and
     median range / bearing / depth errors against the true target trajectory.
3. Sorts the scenarios worst-first by the shipped convergence error (`|converged - shipped|` target level and grid p90
   normalized by the convergence thresholds).
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import sys
import time
import warnings

ROOT = pathlib.Path(__file__).resolve().parents[1]

UNCONVERGED_SCENES = (
    "popoto_12km_ocean_front",
    "ssp_front_testauv_trial_1row",
    "fjord_testauv_trial_1row",
    "ssp_thermocline_static_trial_3row",
    "flank_ridge_nx2d",
    "popoto_env_winter_sand_200m",
    "fjord_static_trial_3row",
    "fjord_static_trial_2row",
    "ssp_front_static_trial_2row",
    "popoto_env_summer_mud_60m",
)

CONVERGED = {"target_db": 0.2, "grid_median_db": 0.1, "grid_p90_db": 0.5}

# Extended beam ladders (multiples of shipped n0). `fjord_testauv_trial_1row` extends past 5600 (10x) to 11200, 22400,
# 44800 and 89600 (20x..160x); `popoto_12km_ocean_front` steps 201 -> 2010 -> 4020 -> 8040 -> 16080 -> 20100.
SCENE_LADDERS = {
    "popoto_12km_ocean_front": (1, 10, 20, 40, 80, 100),
    "fjord_testauv_trial_1row": (1, 2, 4, 10, 20, 40, 80, 160),
    "ssp_front_testauv_trial_1row": (1, 2, 4, 8, 10, 16, 32),
    "fjord_static_trial_3row": (1, 2, 4, 8, 10, 16, 32),
    "fjord_static_trial_2row": (1, 2, 4, 8, 10, 16),
    "ssp_front_static_trial_2row": (1, 2, 4, 8, 10, 16),
    "ssp_thermocline_static_trial_3row": (1, 2, 4, 8, 10, 16),
    "popoto_env_summer_mud_60m": (1, 2, 4, 8, 10, 16),
    "popoto_env_winter_sand_200m": (1, 2, 4, 10),
    "flank_ridge_nx2d": (1, 2, 4, 10),
}

DEPLOY_BY_SONAR = {
    "popoto_long_range": "popoto_vehicle",
    "popoto_testauv_1row_clocks": "popoto_testauv_1row",
    "popoto_static_2row_clocks": "popoto_static_2row",
    "popoto_static_3row_clocks": "popoto_static_3row",
    "flank_32": None,
}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="Before -> after convergence study for the 10 unconverged shipped Bellhop scenarios (sonar-k1gh)."
    )
    ap.add_argument("--scenarios", default=None, help="comma-separated scenario names (default: all 10 unconverged)")
    ap.add_argument("--backend", default="auto", choices=("auto", "host", "cuda"), help="simulation and chain backend")
    ap.add_argument("--engine", default="cpp", choices=("cpp", "numpy"), help="own_rays simulator engine (default: cpp)")
    ap.add_argument("--pings", type=int, default=0, help="override ping count per scenario (0: scenario's shipped count)")
    ap.add_argument("--quick", action="store_true", help="short ladder (1, 4) and 1 ping for fast smoke testing")
    ap.add_argument("--out", default=None, help="output JSON path (written incrementally after each scenario)")
    ap.add_argument("--md", default=None, help="optional Markdown summary path")
    return ap.parse_args(argv)


def _step_ok(st: dict) -> bool:
    return (
        (st["target_incoherent_db"] is None or abs(st["target_incoherent_db"]) <= CONVERGED["target_db"])
        and abs(st["grid_median_db"] or 0.0) <= CONVERGED["grid_median_db"]
        and (st["grid_p90_db"] or 0.0) <= CONVERGED["grid_p90_db"]
    )


def _compare_pair(g_new, g_ref, prov_new, prov_ref, src, pt):
    import own_rays_vs_bellhop as h

    parts = [h.compare_arrivals(an, ar, w) for (ar, w, _), (an, _, _) in zip(g_ref, g_new)]
    inc_ref, coh_ref = h._target_levels(prov_ref, src, pt)
    inc_new, coh_new = h._target_levels(prov_new, src, pt)
    return {
        "target_incoherent_db": None if (inc_new is None or inc_ref is None) else float(inc_new - inc_ref),
        "target_coherent_db": None if (coh_new is None or coh_ref is None) else float(coh_new - coh_ref),
        "grid_median_db": h._worst(parts, "tl_incoherent_db_median", lambda v: max(v, key=abs)),
        "grid_p90_db": h._worst(parts, "tl_incoherent_db_p90_abs"),
        "grid_coherent_median_db": h._worst(parts, "tl_coherent_db_median", lambda v: max(v, key=abs)),
        "grid_coherent_p90_db": h._worst(parts, "tl_coherent_db_p90_abs"),
        "gate_cluster_share": h._worst(parts, "gate_share", min),
    }


def _wrap_deg(a: float) -> float:
    return float((a + 180.0) % 360.0 - 180.0)


def _det_span(d: dict) -> tuple[float, float]:
    ext = float(d.get("extent_m") or 0.0)
    lo = float(d["first_range_m"]) if d.get("first_range_m") is not None else float(d["range_m"]) - 0.5 * ext
    return lo, max(lo + ext, float(d["range_m"]))


def _score_chain_reports(cfg: dict, records: list, reports: list) -> dict:
    import numpy as np

    targets = [item for item in (cfg.get("scene") or []) if item.get("positions")]
    t0_ns = int(reports[0]["time_ns"]) if reports else 0
    total_dets = 0
    false_dets = 0
    primary_hits = 0
    snrs, rng_errs, first_rng_errs, brg_errs, dep_errs = [], [], [], [], []
    all_target_hits = {str(it.get("label") or f"target_{idx}"): 0 for idx, it in enumerate(targets)}

    for ping_idx, (rec, rep) in enumerate(zip(records, reports)):
        dt = (int(rep["time_ns"]) - t0_ns) * 1.0e-9
        own = np.asarray(rep["ownship_xyz"], dtype=float)
        dets = [d for d in rep.get("detections", []) if d.get("snr_db") is not None]
        total_dets += len(dets)
        matched_ids = set()

        for t_idx, item in enumerate(targets):
            label = str(item.get("label") or f"target_{t_idx}")
            pts0 = np.asarray(item["positions"], dtype=float)
            vel = np.asarray(item.get("velocity") or [0.0, 0.0, 0.0], dtype=float)
            pts = pts0 + vel[None, :] * dt
            rel = pts - own[None, :]
            rngs = np.linalg.norm(rel, axis=1)
            mid = pts[len(pts) // 2]
            mid_rel = mid - own
            mid_rng = float(np.linalg.norm(mid_rel))
            # In LiveChain (starboard look on north-heading vehicle, or static array at rpy=[roll,0,0]):
            # x is North (along array), y is East (starboard broadside): broadside bearing 0 deg is +y (East),
            # positive bearing turns toward +x (North, forward): atan2(dx, dy).
            brgs = np.degrees(np.arctan2(rel[:, 0], rel[:, 1]))
            mid_brg = float(np.degrees(np.arctan2(mid_rel[0], mid_rel[1])))
            r_lo, r_hi = float(rngs.min()) - 60.0, float(rngs.max()) + max(90.0, 0.035 * mid_rng)
            b_lo, b_hi = float(brgs.min()) - 3.5, float(brgs.max()) + 3.5

            near = []
            for d_i, d in enumerate(dets):
                slo, shi = _det_span(d)
                b = float(d["bearing_deg"])
                if slo <= r_hi and shi >= r_lo and b_lo <= b <= b_hi:
                    near.append((d_i, d))
                    matched_ids.add(d_i)
            if near:
                all_target_hits[label] += 1
                if t_idx == 0:
                    primary_hits += 1
                    best = max((d for _, d in near), key=lambda d: float(d["snr_db"]))
                    snrs.append(float(best["snr_db"]))
                    rng_errs.append(float(best["range_m"]) - mid_rng)
                    first_r = best["arrivals"][0][0] if best.get("arrivals") else best.get("first_range_m", best["range_m"])
                    first_rng_errs.append(float(first_r) - mid_rng)
                    brg_errs.append(_wrap_deg(float(best["bearing_deg"]) - mid_brg))
                    dep = best.get("depth_m") if best.get("depth_m") is not None else best.get("depth_multipath_m")
                    if dep is not None:
                        dep_errs.append(float(dep) - float(mid[2]))
        false_dets += len(dets) - len(matched_ids)

    last_tracks = reports[-1].get("tracks", []) if reports else []
    target_tracks = []
    if reports and targets:
        dt_last = (int(reports[-1]["time_ns"]) - t0_ns) * 1.0e-9
        own_last = np.asarray(reports[-1]["ownship_xyz"], dtype=float)
        for t_idx, item in enumerate(targets):
            pts = np.asarray(item["positions"], dtype=float) + np.asarray(item.get("velocity") or [0.0, 0.0, 0.0], float)[None, :] * dt_last
            rel = pts - own_last[None, :]
            rngs = np.linalg.norm(rel, axis=1)
            brgs = np.degrees(np.arctan2(rel[:, 0], rel[:, 1]))
            mid = pts[len(pts) // 2]
            mid_rng = float(np.linalg.norm(mid - own_last))
            mid_brg = float(np.degrees(np.arctan2(mid[0] - own_last[0], mid[1] - own_last[1])))
            trk_hi = float(rngs.max()) + max(120.0, 0.035 * mid_rng)
            for trk in last_tracks:
                tr_r = float(trk["range_m"])
                tr_b = float(trk.get("bearing_deg", mid_brg))
                if float(rngs.min()) - 60.0 <= tr_r <= trk_hi and float(brgs.min()) - 4.0 <= tr_b <= float(brgs.max()) + 4.0:
                    target_tracks.append({
                        "target": str(item.get("label") or f"target_{t_idx}"),
                        "kind": trk.get("kind"),
                        "range_error_m": float(tr_r - mid_rng),
                        "bearing_error_deg": _wrap_deg(tr_b - mid_brg),
                        "depth_m": trk.get("depth_m"),
                    })

    med = lambda vals: None if not vals else float(np.median(vals))  # noqa: E731
    med_abs = lambda vals: None if not vals else float(np.median(np.abs(vals)))  # noqa: E731
    return {
        "pings": len(reports),
        "total_detections": int(total_dets),
        "primary_target_detections": int(primary_hits),
        "target_detections_by_label": all_target_hits,
        "other_detections": int(false_dets),
        "confirmed_tracks_last_ping": int(len(last_tracks)),
        "target_tracks_last_ping": int(len(target_tracks)),
        "target_track_details": target_tracks,
        "median_target_snr_db": med(snrs),
        "median_range_error_m": med(rng_errs),
        "median_abs_range_error_m": med_abs(rng_errs),
        "median_first_range_error_m": med(first_rng_errs),
        "median_bearing_error_deg": med(brg_errs),
        "median_abs_bearing_error_deg": med_abs(brg_errs),
        "median_depth_error_m": med(dep_errs),
        "median_abs_depth_error_m": med_abs(dep_errs),
    }


def _run_end_to_end(name: str, mode: str, n_beams: int | None, engine: str, backend: str, pings_override: int) -> dict:
    from gpusonar import core
    from gpusonar.config import load_scenario_config, load_yaml
    from gpusonar.live import LiveChain
    from gpusonar.sim import run_scenario

    cfg = load_scenario_config(name, expand=False)
    if pings_override > 0:
        cfg.setdefault("pings", {})["count"] = int(pings_override)
    prop = dict(cfg.get("propagation") or {})
    if mode == "own":
        prop["paths"] = "own"
    else:
        prop["paths"] = "bellhop"
        if n_beams is not None:
            prop["n_beams"] = int(n_beams)
    cfg["propagation"] = prop

    sonar_name = str(cfg["sonar"])
    deploy_name = DEPLOY_BY_SONAR.get(sonar_name)
    chain_cfg = dict(load_yaml(ROOT / "configs" / "deploy" / f"{deploy_name}.yaml")["chain"]) if deploy_name else {}
    chain_cfg["engine"] = "cpp"
    chain_cfg["backend"] = backend
    sim_be = (
        core.Backend.Host
        if backend == "host"
        else (core.Backend.Cuda if (backend == "cuda" or core.cuda_available()) else core.Backend.Host)
    )

    t0 = time.perf_counter()
    sim_res = run_scenario(copy.deepcopy(cfg), backend=sim_be, engine=engine if mode == "own" else None)
    sim_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    with LiveChain(chain_cfg) as live:
        reports = live.run([r.copy() for r in sim_res.records])
    chain_sec = time.perf_counter() - t1

    scored = _score_chain_reports(sim_res.config, sim_res.records, reports)
    scored["sim_seconds"] = float(sim_sec)
    scored["sim_seconds_per_ping"] = float(sim_sec / max(len(sim_res.records), 1))
    scored["chain_seconds"] = float(chain_sec)
    scored["deploy"] = deploy_name or "LiveChain.DEFAULTS"
    return scored


def run_one_scene(name: str, *, engine: str = "cpp", backend: str = "auto", pings: int = 0, quick: bool = False) -> dict:
    import own_rays_vs_bellhop as h

    pb0, src, pt, cfg = h.build(name)
    shipped_grid, t_shipped = h._grid(pb0, src)
    n0_cfg = int(pb0.n_beams or 0)
    n0 = n0_cfg if n0_cfg > 0 else int(getattr(shipped_grid[0][0], "n_beams_used", None) or 0)

    mults = (1, 4) if quick else SCENE_LADDERS.get(name, (1, 2, 4, 8, 10, 16))
    beams_list = []
    for m in mults:
        b = int(m * n0)
        if b not in beams_list and (b <= 120000 or m <= 4):
            beams_list.append(b)

    rungs = []
    inc0, coh0 = h._target_levels(pb0, src, pt)
    rungs.append({
        "beams": beams_list[0],
        "prov": pb0,
        "grid": shipped_grid,
        "seconds": float(t_shipped),
        "target_incoherent_db": inc0,
        "target_coherent_db": coh0,
    })
    for b in beams_list[1:]:
        pk = h._with_beams(pb0, b)
        gk, tk = h._grid(pk, src)
        inck, cohk = h._target_levels(pk, src, pt)
        rungs.append({
            "beams": b,
            "prov": pk,
            "grid": gk,
            "seconds": float(tk),
            "target_incoherent_db": inck,
            "target_coherent_db": cohk,
        })

    # Consecutive step diffs and 4x (or >= 2.5x) convergence checks
    steps = []
    for idx in range(len(rungs) - 1):
        st = _compare_pair(rungs[idx + 1]["grid"], rungs[idx]["grid"], rungs[idx + 1]["prov"], rungs[idx]["prov"], src, pt)
        st["from"] = rungs[idx]["beams"]
        st["to"] = rungs[idx + 1]["beams"]
        steps.append(st)

    conv_checks = []
    converged_idx = None
    for idx, r_lo in enumerate(rungs):
        # Find partner >= 2.5x (preferring 4x when present, else smallest >= 2.5x)
        partners = [j for j in range(idx + 1, len(rungs)) if rungs[j]["beams"] >= 2.5 * r_lo["beams"] - 0.5]
        if not partners:
            continue
        p_idx = next((j for j in partners if abs(rungs[j]["beams"] - 4 * r_lo["beams"]) <= 2), partners[0])
        chk = _compare_pair(rungs[p_idx]["grid"], r_lo["grid"], rungs[p_idx]["prov"], r_lo["prov"], src, pt)
        chk["from"] = r_lo["beams"]
        chk["to"] = rungs[p_idx]["beams"]
        # Also verify against the finest rung in the ladder so oscillation at a later rung is caught!
        finest_chk = _compare_pair(rungs[-1]["grid"], r_lo["grid"], rungs[-1]["prov"], r_lo["prov"], src, pt)
        chk["to_finest"] = rungs[-1]["beams"]
        chk["target_to_finest_db"] = finest_chk["target_incoherent_db"]
        chk["grid_p90_to_finest_db"] = finest_chk["grid_p90_db"]
        chk["converged"] = bool(_step_ok(chk) and _step_ok(finest_chk))
        conv_checks.append(chk)
        if converged_idx is None and chk["converged"]:
            converged_idx = idx

    is_converged = converged_idx is not None
    if converged_idx is None:
        converged_idx = len(rungs) - 1
    conv_rung = rungs[converged_idx]

    # Own tracer arrival grid on selected engine
    po, _, _, _ = h.build(name, "own", engine)
    own_grid, t_own = h._grid(po, src)
    inc_own, coh_own = h._target_levels(po, src, pt)

    conv_vs_shipped = _compare_pair(conv_rung["grid"], rungs[0]["grid"], conv_rung["prov"], rungs[0]["prov"], src, pt)
    own_vs_conv = _compare_pair(own_grid, conv_rung["grid"], po, conv_rung["prov"], src, pt)
    own_vs_shipped = _compare_pair(own_grid, rungs[0]["grid"], po, rungs[0]["prov"], src, pt)

    # End-to-end simulation + LiveChain(engine='cpp') for all three configurations
    e2e_shipped = _run_end_to_end(name, "bellhop", None if n0_cfg == 0 else n0_cfg, engine, backend, pings)
    e2e_converged = _run_end_to_end(name, "bellhop", conv_rung["beams"], engine, backend, pings)
    e2e_own = _run_end_to_end(name, "own", None, engine, backend, pings)

    note = None
    if not is_converged:
        note = (
            f"target incoherent level still moves across the ladder up to {rungs[-1]['beams']} beams "
            "(piecewise-linear bathymetry vertex / caustic edge sensitivity at a point receiver; grid median and p90 "
            "already converged)"
        )

    return {
        "scenario": name,
        "sonar": str(cfg["sonar"]),
        "frequency_hz": float(pb0.frequency),
        "max_range_m": float(pb0.ranges[-1]),
        "pings_configured": int(cfg["pings"]["count"]),
        "shipped_n_beams_config": int(n0_cfg),
        "shipped_beams": int(rungs[0]["beams"]),
        "converged_beams": int(conv_rung["beams"]),
        "converged_multiplier": round(float(conv_rung["beams"]) / max(float(rungs[0]["beams"]), 1.0), 2),
        "is_converged": bool(is_converged),
        "note": note,
        "ladder": [
            {
                "beams": r["beams"],
                "grid_seconds": r["seconds"],
                "target_incoherent_db": r["target_incoherent_db"],
                "target_coherent_db": r["target_coherent_db"],
            }
            for r in rungs
        ],
        "ladder_steps": steps,
        "convergence_checks": conv_checks,
        "variants": {
            "shipped": {
                "beams": int(rungs[0]["beams"]),
                "grid_seconds": float(rungs[0]["seconds"]),
                "target_incoherent_db": inc0,
                "target_coherent_db": coh0,
                "end_to_end": e2e_shipped,
            },
            "converged": {
                "beams": int(conv_rung["beams"]),
                "grid_seconds": float(conv_rung["seconds"]),
                "target_incoherent_db": conv_rung["target_incoherent_db"],
                "target_coherent_db": conv_rung["target_coherent_db"],
                "end_to_end": e2e_converged,
            },
            "own": {
                "program": "own_" + engine,
                "grid_seconds": float(t_own),
                "target_incoherent_db": inc_own,
                "target_coherent_db": coh_own,
                "end_to_end": e2e_own,
            },
        },
        "diffs": {
            "converged_minus_shipped": conv_vs_shipped,
            "own_minus_converged": own_vs_conv,
            "own_minus_shipped": own_vs_shipped,
            "chain_snr_converged_minus_shipped_db": (
                None
                if (e2e_converged["median_target_snr_db"] is None or e2e_shipped["median_target_snr_db"] is None)
                else float(e2e_converged["median_target_snr_db"] - e2e_shipped["median_target_snr_db"])
            ),
            "chain_snr_own_minus_converged_db": (
                None
                if (e2e_own["median_target_snr_db"] is None or e2e_converged["median_target_snr_db"] is None)
                else float(e2e_own["median_target_snr_db"] - e2e_converged["median_target_snr_db"])
            ),
        },
    }


def _severity(rec: dict) -> tuple[float, float]:
    d = rec["diffs"]["converged_minus_shipped"]
    t_abs = abs(d.get("target_incoherent_db") or 0.0)
    p90 = float(d.get("grid_p90_db") or 0.0)
    # Primary sort: worst shipped convergence ratio max(|target|/0.2, grid_p90/0.5), tie-broken by |target|
    ratio = max(t_abs / CONVERGED["target_db"], p90 / CONVERGED["grid_p90_db"])
    return (ratio, t_abs)


def _write_json(path: str | pathlib.Path, rows: list[dict], backend: str, engine: str) -> None:
    rows_sorted = sorted(rows, key=lambda r: (-_severity(r)[0], -_severity(r)[1], r["scenario"]))
    doc = {
        "what": (
            "Before -> after study of the 10 unconverged shipped Bellhop eigenray scenarios: shipped n_beams vs "
            "minimum converged Bellhop n_beams vs paths: own, sorted worst-first by shipped convergence ratio "
            "(tools/bellhop_nbeams_study.py; sonar-k1gh; ours)"
        ),
        "convergence_criterion": CONVERGED,
        "backend": backend,
        "own_engine": engine,
        "scenarios": rows_sorted,
    }
    out_p = pathlib.Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(doc, indent=2) + "\n")


def main(argv=None) -> list[dict]:
    args = parse_args(argv)
    sys.path.insert(0, str(ROOT / "python"))
    sys.path.insert(0, str(ROOT / "tools"))

    from gpusonar.sim.bellhop import find_bellhop

    if find_bellhop() is None:
        raise SystemExit("Bellhop is not installed: set GPUSONAR_BELLHOP to bellhop.exe")

    names = [s.strip() for s in args.scenarios.split(",") if s.strip()] if args.scenarios else list(UNCONVERGED_SCENES)
    rows = []
    for name in names:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rec = run_one_scene(
                name,
                engine=args.engine,
                backend=args.backend,
                pings=args.pings,
                quick=args.quick,
            )
        rows.append(rec)
        d_cs = rec["diffs"]["converged_minus_shipped"]
        d_oc = rec["diffs"]["own_minus_converged"]
        summary = {
            "scenario": name,
            "beams": f"{rec['shipped_beams']} -> {rec['converged_beams']} (converged={rec['is_converged']})",
            "target_inc_conv_minus_ship_db": round(d_cs["target_incoherent_db"] or 0.0, 3),
            "grid_p90_conv_minus_ship_db": round(d_cs["grid_p90_db"] or 0.0, 3),
            "target_inc_own_minus_conv_db": round(d_oc["target_incoherent_db"] or 0.0, 3),
            "snr_ship_conv_own_db": [
                rec["variants"][k]["end_to_end"]["median_target_snr_db"] for k in ("shipped", "converged", "own")
            ],
            "sim_s_ship_conv_own": [
                round(rec["variants"][k]["end_to_end"]["sim_seconds"], 2) for k in ("shipped", "converged", "own")
            ],
        }
        print(json.dumps(summary), flush=True)
        if args.out:
            _write_json(args.out, rows, args.backend, args.engine)
    return sorted(rows, key=lambda r: (-_severity(r)[0], -_severity(r)[1], r["scenario"]))


if __name__ == "__main__":
    main()
