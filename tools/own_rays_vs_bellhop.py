#!/usr/bin/env python3
"""The own eigenray tracer (`propagation.paths: own`, sim/own_rays.py; sonar-1b94) against Bellhop on every scenario
at the `eigenray` tier. A permanent acceptance harness (the owner, 2026-12-04: "Keep bellhop support though, for
credibility"): Bellhop is run as a separate program (GPL-3, a black box), never read.

    tools/own_rays_vs_bellhop.py [--scenarios a,b] [--engine numpy|cpp] [--out docs/own_rays_vs_bellhop.json]

Each scenario's provider is built as sim/simulator.py builds it (`make_provider` on the resolved `propagation`), once
with the Bellhop program and once with `paths: own`, and both make the arrivals for the platform's depth on the
tier's own range-depth grid (with `ocean_3d`, on the sections of four bearings). Per scenario (ours, all):

- arrivals: grid nodes in the water (above the local bed by a depth step), every Bellhop arrival within 20 dB of its
  node's strongest matched to an own arrival with the same surface and bottom bounce counts and the nearest delay;
  |delay| (s), |level| (dB) and |phase| (deg) differences at the 50th and 95th percentiles, the share matched;
- transmission loss: coherent and incoherent (dB re 1 m) at the scene's frequency on those nodes, own minus Bellhop:
  median and 90th percentile of the absolute difference;
- at the target: the one-way level from the platform to the first target point through each provider (incoherent and
  coherent sums of the eigenrays the tier keeps, dB re 1 m), own minus Bellhop; a two-way echo moves by about twice;
- seconds: Bellhop's program run against the own tracer's arrivals (one source depth).

The JSON is sorted worst first (largest |coherent level difference at the target|). Nothing here changes a scenario.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import pathlib
import sys
import time
import warnings

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))


def eigenray_scenarios():
    from eigenray_tl_check import eigenray_scenarios as names
    return names()


def build(name, paths="bellhop", engine=None):
    """(provider, platform position, target point, cfg) as sim/simulator.py builds them, with `paths` set."""
    from gpusonar import acoustics
    from gpusonar import environment as site
    from gpusonar.config import load_scenario_config
    from gpusonar.sim.propagation import make_provider
    from gpusonar.sonar import SonarModel
    cfg = acoustics.resolve_sea_state(load_scenario_config(name, None, expand=False))
    sonar = SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides"))
    env = site.resolve(cfg.get("environment"), strict=True)
    cfg = site.apply_to_scenario(cfg, env, sonar)
    prop = dict(cfg.get("propagation") or {})
    if paths != "bellhop":
        prop["paths"] = paths
    provider = make_provider(cfg.get("fidelity"), env["sound_speed"], prop, engine=engine)
    item = next((i for i in cfg.get("scene") or [] if i.get("positions")), None)
    pt = None if item is None else np.asarray(item["positions"], dtype=float)[len(item["positions"]) // 2]
    return provider, np.asarray(cfg["platform"]["position"], dtype=float), pt, cfg


def _wet_nodes(prov):
    """[n_depth, n_range] True where the node lies in the water by at least one depth step."""
    dz = prov.depths[1] - prov.depths[0] if len(prov.depths) > 1 else 1.0
    bed = prov.env.depth_at(prov.ranges)
    return prov.depths[:, None] < (bed[None, :] - dz)


def compare_arrivals(a_own, a_bh, wet, floor_db: float = 20.0):
    """Per-arrival and transmission-loss differences of two Arrivals on one grid (module docstring)."""
    dt, dl, dp = [], [], []
    n_bh = n_matched = 0
    tl = {"coh": [], "inc": []}
    f = a_bh.frequency
    for iz in range(len(a_bh.depths)):
        for ir in range(len(a_bh.ranges)):
            if not wet[iz, ir]:
                continue
            ab, ao = a_bh.amplitude[iz][ir], a_own.amplitude[iz][ir]
            tb, to = a_bh.delay[iz][ir], a_own.delay[iz][ir]
            pb = abs(np.sum(ab * np.exp(-2j * np.pi * f * tb)))
            po = abs(np.sum(ao * np.exp(-2j * np.pi * f * to)))
            ib, io_ = np.sqrt(np.sum(np.abs(ab) ** 2)), np.sqrt(np.sum(np.abs(ao) ** 2))
            if ib > 0 and io_ > 0:
                tl["inc"].append(20 * np.log10(io_ / ib))
            if pb > 0 and po > 0:
                tl["coh"].append(20 * np.log10(po / pb))
            if len(ab) == 0:
                continue
            strong = np.abs(ab) >= 10 ** (-floor_db / 20) * np.abs(ab).max()
            for k in np.flatnonzero(strong):
                n_bh += 1
                m = (a_own.n_surface[iz][ir] == a_bh.n_surface[iz][ir][k]) & (a_own.n_bottom[iz][ir] == a_bh.n_bottom[iz][ir][k])
                if not m.any():
                    continue
                j = np.flatnonzero(m)[np.argmin(np.abs(to[m] - tb[k]))]
                if abs(to[j] - tb[k]) > 1e-3:
                    continue
                n_matched += 1
                dt.append(abs(to[j] - tb[k]))
                dl.append(abs(20 * np.log10(abs(ao[j]) / abs(ab[k]))))
                dp.append(abs(np.degrees(np.angle(ao[j] / ab[k]))))

    def pct(v, q):
        return None if not v else float(np.percentile(np.abs(v), q))
    return {
        "arrivals_compared": n_bh, "matched_share": (n_matched / n_bh) if n_bh else None,
        "delay_s_p50": pct(dt, 50), "delay_s_p95": pct(dt, 95),
        "level_db_p50": pct(dl, 50), "level_db_p95": pct(dl, 95),
        "phase_deg_p50": pct(dp, 50), "phase_deg_p95": pct(dp, 95),
        "tl_coherent_db_median": None if not tl["coh"] else float(np.median(tl["coh"])),
        "tl_coherent_db_p90_abs": pct(tl["coh"], 90),
        "tl_incoherent_db_median": None if not tl["inc"] else float(np.median(tl["inc"])),
        "tl_incoherent_db_p90_abs": pct(tl["inc"], 90),
    }


def _target_levels(prov, src, pt):
    es = prov.eigenrays(src, pt[None, :])
    a = np.where(es.valid, es.amplitude, 0.0)[0]
    f = prov.frequency
    inc = 10 * np.log10(max(np.sum(np.abs(a) ** 2), 1e-300))
    coh = 20 * np.log10(max(abs(np.sum(a * np.exp(-2j * np.pi * f * es.delay[0]))), 1e-300))
    return inc, coh


def run_scenario(name, engine="numpy"):
    from gpusonar.sim import bellhop as bh
    pb, src, pt, cfg = build(name)
    po, _, _, _ = build(name, "own", engine)
    rec = {"scenario": name, "frequency_hz": pb.frequency, "max_range_m": float(pb.ranges[-1]),
           "grid": [int(len(pb.depths)), int(len(pb.ranges))], "source_depth_m": float(src[2]),
           "target": pt.tolist(), "engine": engine}
    e = pb.env
    rec["features"] = [k for k, v in (("range_dependent_ssp", e.ssp_range is not None), ("bathymetry", e.bathymetry is not None),
                                      ("altimetry", e.altimetry is not None), ("layered_bottom", e.layers is not None or e.brc),
                                      ("elastic_bottom", bool(e.bottom_shear_speed)), ("ocean_3d", pb.ocean_3d is not None),
                                      ("wind", pb.wind_speed > 0)) if v]
    sections = [(pb, po, None)]
    if pb.ocean_3d is not None and pb.ocean_3d.is_active:
        sections = []
        for b in (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi):
            sections.append((pb.sector_provider_for(src[:2], b), po.sector_provider_for(src[:2], b), float(np.degrees(b))))
    parts = []
    t_bh = t_own = 0.0
    for sb, so, bearing in sections:
        t0 = time.perf_counter()
        ab = sb.arrivals_for(src[2])
        t_bh += time.perf_counter() - t0
        t0 = time.perf_counter()
        ao = so.arrivals_for(src[2])
        t_own += time.perf_counter() - t0
        part = compare_arrivals(ao, ab, _wet_nodes(sb))
        part["bearing_deg"] = bearing
        parts.append(part)
    rec["sections"] = parts
    rec.update({k: v for k, v in parts[0].items() if k != "bearing_deg"})
    if len(parts) > 1:
        for k in rec:
            if k.endswith(("_p95", "_p90_abs", "_p50")) and all(p.get(k) is not None for p in parts):
                rec[k] = max(p[k] for p in parts)
    rec["seconds_bellhop"] = t_bh
    rec["seconds_own"] = t_own
    ib, cb = _target_levels(pb, src, pt)
    io_, co = _target_levels(po, src, pt)
    rec["target_incoherent_db_own_minus_bellhop"] = float(io_ - ib)
    rec["target_coherent_db_own_minus_bellhop"] = float(co - cb)
    rec["target_incoherent_db_bellhop"] = float(ib)
    rec["bellhop_program"] = pb.program
    del bh
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scenarios", default=None)
    ap.add_argument("--engine", default="numpy", choices=("numpy", "cpp"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    names = args.scenarios.split(",") if args.scenarios else eigenray_scenarios()
    out = []
    for name in names:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                rec = run_scenario(name, args.engine)
            except Exception as exc:      # a refusal is a result: the scene cannot switch
                rec = {"scenario": name, "error": f"{type(exc).__name__}: {exc}"}
        out.append(rec)
        print(json.dumps({k: rec.get(k) for k in ("scenario", "error", "target_coherent_db_own_minus_bellhop",
                                                  "target_incoherent_db_own_minus_bellhop", "tl_incoherent_db_median",
                                                  "level_db_p95", "delay_s_p95", "phase_deg_p95", "matched_share",
                                                  "seconds_bellhop", "seconds_own")}), flush=True)
        if args.out:                       # written after every scenario: a long run stopped part way keeps its rows
            _write(args.out, out)
    return out


def _key(r):
    return -abs(r.get("target_coherent_db_own_minus_bellhop") or (1e9 if "error" in r else 0.0))


def _write(path, rows):
    rows = sorted(rows, key=_key)
    doc = {"what": "own eigenray tracer (paths: own) against Bellhop on the eigenray scenarios; worst first by the "
                   "coherent one-way level at the target (tools/own_rays_vs_bellhop.py; sonar-1b94; ours)",
           "scenarios": rows}
    pathlib.Path(path).write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    main()
