#!/usr/bin/env python3
"""The opt-in `propagation.own_delay: full` against the default `normal` on every `eigenray` scene (sonar-pygu), for the
owner's decision; nothing here changes a scenario or a default.

    tools/own_delay_full_compare.py [--scenarios a,b] [--engine cpp|numpy] [--out FILE.json]

Each scene's own provider is built as the simulator builds it (`tools/own_rays_vs_bellhop.py` `build`), once with each
setting, and makes the arrivals for the platform's depth on the tier's range-depth grid (with `ocean_3d`, on the sections
of four bearings, as that harness). With `full` the second-order delay of a beam at a receiver changes, so the joining of
beams into arrivals can change and the two arrival lists need not line up: they are compared NODE BY NODE, never arrival
by arrival (ours, all):

- level: coherent and incoherent transmission loss at the scene's frequency (dB re 1 m, `own_rays.tl_from_arrivals`) on
  the nodes in the water (above the local bed by a depth step), full minus normal: the largest and the median |change|,
  and the 90th percentile;
- first-arrival delay: the earliest arrival within 20 dB of its node's strongest, full minus normal (s): largest and median
  |change|;
- the nodes whose arrival count changed (joining);
- at the target (the scene's first positioned item, its middle point): the one-way incoherent and coherent level and the
  first-arrival delay of the eigenrays the tier keeps, full minus normal.

The JSON is sorted worst first by the 90th percentile of |coherent change| on the grid (a coherent level next to an
interference null swings far for a small phase change, so its largest change is printed but not the sort key).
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

FLOOR_DB = 20.0


def _flat(arr):
    """Per arrival: node index, amplitude, delay; and the node count."""
    nd, nr = len(arr.depths), len(arr.ranges)
    counts = np.array([len(arr.amplitude[iz][ir]) for iz in range(nd) for ir in range(nr)], dtype=np.int64)
    node = np.repeat(np.arange(nd * nr), counts)
    if counts.sum():
        a = np.concatenate([np.asarray(arr.amplitude[iz][ir], complex) for iz in range(nd) for ir in range(nr)])
        t = np.concatenate([np.asarray(arr.delay[iz][ir], float) for iz in range(nd) for ir in range(nr)])
    else:
        a, t = np.zeros(0, complex), np.zeros(0)
    return node, a, t, counts


def first_delay(arr) -> np.ndarray:
    """[n_depth, n_range]: the earliest delay among the arrivals within FLOOR_DB of the node's strongest (NaN: none)."""
    node, a, t, counts = _flat(arr)
    n = len(counts)
    mag = np.abs(a)
    top = np.zeros(n)
    np.maximum.at(top, node, mag)
    keep = mag >= 10.0 ** (-FLOOR_DB / 20.0) * top[node]
    first = np.full(n, np.inf)
    np.minimum.at(first, node[keep], t[keep])
    first[~np.isfinite(first)] = np.nan
    return first.reshape(len(arr.depths), len(arr.ranges))


def compare_grids(a_n, a_f, wet) -> dict:
    from gpusonar.sim.own_rays import tl_from_arrivals
    out = {}
    for mode in ("coherent", "incoherent"):
        d = tl_from_arrivals(a_f, mode) - tl_from_arrivals(a_n, mode)
        d = np.abs(d[wet & np.isfinite(d)])
        out[mode] = {"max_db": float(d.max()) if len(d) else None, "median_db": float(np.median(d)) if len(d) else None,
                     "p90_db": float(np.percentile(d, 90)) if len(d) else None, "nodes": int(len(d))}
    dt = first_delay(a_f) - first_delay(a_n)
    dt = np.abs(dt[wet & np.isfinite(dt)])
    out["first_delay"] = {"max_s": float(dt.max()) if len(dt) else None, "median_s": float(np.median(dt)) if len(dt) else None}
    cn, cf = _flat(a_n)[3], _flat(a_f)[3]
    out["nodes_with_changed_count"] = int(np.sum((cn != cf).reshape(wet.shape) & wet))
    return out


def _target(prov, src, pt):
    if pt is None:
        return None
    es = prov.eigenrays(src, pt[None, :])
    a = np.where(es.valid, es.amplitude, 0.0)[0]
    f = prov.frequency
    mag = np.abs(a)
    keep = es.valid[0] & (mag >= 10.0 ** (-FLOOR_DB / 20.0) * (mag.max() if len(mag) else 0.0))
    return {"incoherent_db": float(10 * np.log10(max(np.sum(mag ** 2), 1e-300))),
            "coherent_db": float(20 * np.log10(max(abs(np.sum(a * np.exp(-2j * np.pi * f * es.delay[0]))), 1e-300))),
            "first_delay_s": float(es.delay[0][keep].min()) if keep.any() else None}


def run_scene(name, engine="cpp") -> dict:
    from own_rays_vs_bellhop import _sections, _wet_nodes, build
    rec = {"scenario": name, "engine": engine}
    grids, targets = {}, {}
    for setting in ("normal", "full"):
        prov, src, pt, _ = build(name, "own", engine)
        prov.own_delay = setting
        t0 = time.perf_counter()
        grids[setting] = [(sp.arrivals_for(src[2]), _wet_nodes(sp), b) for sp, b in _sections(prov, src)]
        rec[f"seconds_{setting}"] = time.perf_counter() - t0
        targets[setting] = _target(prov, src, pt)
    parts = []
    for (an, wet, b), (af, _, _) in zip(grids["normal"], grids["full"]):
        part = compare_grids(an, af, wet)
        part["bearing_deg"] = None if b is None else b
        parts.append(part)
    rec["sections"] = parts
    worst = max(parts, key=lambda p: p["coherent"]["p90_db"] or 0.0)
    rec["grid"] = worst
    tn, tf = targets["normal"], targets["full"]
    if tn is not None:
        rec["target"] = {"normal": tn, "full": tf,
                         "incoherent_change_db": tf["incoherent_db"] - tn["incoherent_db"],
                         "coherent_change_db": tf["coherent_db"] - tn["coherent_db"],
                         "first_delay_change_s": (None if tn["first_delay_s"] is None or tf["first_delay_s"] is None
                                                  else tf["first_delay_s"] - tn["first_delay_s"])}
    return rec


def _summary(rec):
    if "error" in rec:
        return rec
    g = rec["grid"]
    return {"scenario": rec["scenario"], "coherent_p90_db": g["coherent"]["p90_db"], "coherent_max_db": g["coherent"]["max_db"],
            "incoherent_p90_db": g["incoherent"]["p90_db"], "incoherent_max_db": g["incoherent"]["max_db"],
            "first_delay_max_s": g["first_delay"]["max_s"], "nodes_with_changed_count": g["nodes_with_changed_count"],
            "target": None if "target" not in rec else {k: rec["target"][k] for k in
                                                         ("incoherent_change_db", "coherent_change_db", "first_delay_change_s")}}


def _write(path, rows):
    rows = sorted(rows, key=lambda r: -1e9 if "error" in r else -(r["grid"]["coherent"]["p90_db"] or 0.0))
    doc = {"what": "own tracer, propagation.own_delay full minus normal on the eigenray scenes, node by node, worst first by "
                   "the 90th percentile of |coherent TL change| (tools/own_delay_full_compare.py; sonar-pygu; ours)",
           "scenarios": rows}
    pathlib.Path(path).write_text(json.dumps(doc, indent=1) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scenarios", default=None, help="comma-separated names (default: every eigenray scene)")
    ap.add_argument("--engine", default="cpp", choices=("numpy", "cpp"))
    ap.add_argument("--out", default=None, help="write the JSON here (after every scene)")
    args = ap.parse_args(argv)
    from own_rays_vs_bellhop import eigenray_scenarios
    names = args.scenarios.split(",") if args.scenarios else eigenray_scenarios()
    out = []
    for name in names:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                rec = run_scene(name, args.engine)
            except Exception as exc:          # a refusal is a result
                rec = {"scenario": name, "error": f"{type(exc).__name__}: {exc}"}
        out.append(rec)
        print(json.dumps(_summary(rec)), flush=True)
        if args.out:
            _write(args.out, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
