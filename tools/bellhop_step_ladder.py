#!/usr/bin/env python3
"""Bellhop's own step convergence on eigenray scenes (sonar-qp1m, sonar-nye6): the Bellhop program run at its automatic
STEP and at fixed steps, at the scene's reference beam count (docs/own_rays_vs_bellhop.json `reference_beams`), each
compared with our tracer (`paths: own`) by the gate's measures (tools/own_rays_vs_bellhop.py `compare_arrivals`:
clusters, delays, grid incoherent p90; the one-way level at the target) and, where the water is a depth-only profile
over a level bed, both compared with the EXACT closed form (sim/refraction.py `solve`, 40 random wet nodes, seed 7;
tests/python/test_own_rays_vs_bellhop.py `_closed_form_cluster_share`). Bellhop runs as a separate program.

    tools/bellhop_step_ladder.py --scenarios a,b [--steps 0,5,2,1,0.5] [--out FILE.json]

Prints one JSON line per (scene, step) as it goes, and with --out the whole list (written after every scene).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import warnings

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests" / "python"))


def _closed_form_applies(pb) -> bool:
    e = pb.env
    return e.bathymetry is None and e.ssp_range is None and e.altimetry is None and e.layers is None and not e.brc


def ladder(name: str, steps, engine: str = "cpp") -> list:
    import own_rays_vs_bellhop as h
    committed = {r["scenario"]: r for r in json.loads((ROOT / "docs" / "own_rays_vs_bellhop.json").read_text())["scenarios"]}
    pb0, src, pt, _ = h.build(name)
    row = committed.get(name)
    beams = int(row["bellhop"]["reference_beams"]) if row and "error" not in row else int(pb0.n_beams or 0)
    po, _, _, _ = h.build(name, "own", engine)
    go, t_own = h._grid(po, src)
    to = h._target_levels(po, src, pt)[0]
    zs = float(src[2])
    exact = _closed_form_applies(pb0)
    nodes = None
    if exact:
        from test_own_rays_vs_bellhop import _closed_form_cluster_share
        rng = np.random.default_rng(7)
        cand = np.argwhere(h._wet_nodes(pb0))
        nodes = [tuple(v) for v in cand[rng.choice(len(cand), min(40, len(cand)), replace=False)]]
        own_ex, n_ex, dt_own = _closed_form_cluster_share(pb0.env, pb0.frequency, zs, po.arrivals_for(zs), nodes)
    out = []
    for st in steps:
        pb = h._with_beams(pb0, beams)
        pb.env = __import__("copy").copy(pb0.env)
        pb.env.bellhop_step = float(st)
        t = time.perf_counter()
        gb, _ = h._grid(pb, src)
        sec = time.perf_counter() - t
        parts = [h.compare_arrivals(ao, ab, w) for (ao, _, _), (ab, w, _) in zip(go, gb)]
        tb = h._target_levels(pb, src, pt)[0]
        rec = {"scenario": name, "bellhop_step_m": float(st), "beams": beams, "bellhop_seconds": round(sec, 1),
               "target_own_minus_bellhop_db": None if tb is None or to is None else round(float(to - tb), 3),
               "bellhop_target_db": None if tb is None else round(float(tb), 3),
               "share": round(min(p["gate_share"] if p["gate_share"] is not None else 1.0 for p in parts), 4),
               "grid_inc_p90_db": round(max(p["tl_incoherent_db_p90_abs"] or 0.0 for p in parts), 3),
               "delay_us_p50": round(1e6 * max(p["delay_s_p50"] or 0.0 for p in parts), 2),
               "delay_us_p95": round(1e6 * max(p["delay_s_p95"] or 0.0 for p in parts), 2),
               "sections": [round(p["gate_share"], 4) if p["gate_share"] is not None else None for p in parts]}
        if exact:
            from test_own_rays_vs_bellhop import _closed_form_cluster_share
            bh_ex, _, dt_bh = _closed_form_cluster_share(pb0.env, pb0.frequency, zs, pb.arrivals_for(zs), nodes)
            rec.update(exact_arrivals=n_ex, own_vs_exact=round(own_ex, 4), own_worst_delay_us=round(1e6 * dt_own, 2),
                       bellhop_vs_exact=round(bh_ex, 4), bellhop_worst_delay_us=round(1e6 * dt_bh, 2))
        print(json.dumps(rec), flush=True)
        out.append(rec)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scenarios", required=True)
    ap.add_argument("--steps", default="0,5,2,1,0.5", help="Bellhop STEP values in m (0: its automatic step)")
    ap.add_argument("--engine", default="cpp", choices=("numpy", "cpp"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    steps = [float(s) for s in args.steps.split(",")]
    rows = []
    for name in args.scenarios.split(","):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                rows += ladder(name, steps, args.engine)
            except Exception as exc:                       # a refusal is a result
                rows.append({"scenario": name, "error": f"{type(exc).__name__}: {exc}"})
                print(json.dumps(rows[-1]), flush=True)
        if args.out:
            pathlib.Path(args.out).write_text(json.dumps(rows, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
