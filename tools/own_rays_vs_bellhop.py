#!/usr/bin/env python3
"""The own eigenray tracer (`propagation.paths: own`, sim/own_rays.py; sonar-1b94) against Bellhop on every scenario
at the `eigenray` tier. A permanent acceptance harness (the owner, 2026-12-04: "Keep bellhop support though, for
credibility"): Bellhop is run as a separate program (GPL-3, a black box), never read.

    tools/own_rays_vs_bellhop.py [--scenarios a,b] [--engine numpy|cpp] [--out docs/own_rays_vs_bellhop.json]
    tools/own_rays_vs_bellhop.py --constructions hat --own-delay both --engine cpp --out FILE.json

`--own-delay full` (or `both`) runs the own tracer with the opt-in `propagation.own_delay: full` too (its rows keyed
`<construction>_full`; sonar-pygu), for the owner's decision on that option.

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

An own-only option of a scene (`own_construction`, `own_source_pattern`, ...: a new-physics twin's) is not given to
Bellhop, whose provider has no form for it; Bellhop runs the scene's default and the record lists the options left out
(`own_only_options_not_given_to_bellhop`), so such a row measures the option against Bellhop's default run.

Rows that are not scenario files (`HARNESS_VARIANTS`, sonar-nye6) run when named with `--scenarios`:
`flank_env_summer_mud_60m_pchip` is the spline twin with the PCHIP profile ('P') given to both programs.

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


# Comparison rows that are not scenario files (sonar-nye6): name -> (the scenario it is built from, {dotted key: value}).
# Run only when named (`--scenarios`); not in the committed table, which holds the eigenray scenes.
HARNESS_VARIANTS = {
    # the spline twin's profile with Bellhop's PCHIP option ('P') on both sides
    "flank_env_summer_mud_60m_pchip": ("flank_env_summer_mud_60m_spline", {"propagation.environment.ssp_interpolation": "P"}),
}


def build(name, paths="bellhop", engine=None):
    """(provider, platform position, target point, cfg) as sim/simulator.py builds them, with `paths` set."""
    from gpusonar import acoustics
    from gpusonar import environment as site
    from gpusonar.config import load_scenario_config
    from gpusonar.sim.propagation import make_provider
    from gpusonar.sonar import SonarModel
    if name in HARNESS_VARIANTS:
        base, edits = HARNESS_VARIANTS[name]
        cfg = copy.deepcopy(load_scenario_config(base, None, expand=False))
        cfg["name"] = name
        for dotted, value in edits.items():
            node = cfg
            *path, last = dotted.split(".")
            for key in path:
                node = node.setdefault(key, {})
            node[last] = value
        cfg = acoustics.resolve_sea_state(cfg)
    else:
        cfg = acoustics.resolve_sea_state(load_scenario_config(name, None, expand=False))
    sonar = SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides"))
    env = site.resolve(cfg.get("environment"), strict=True)
    cfg = site.apply_to_scenario(cfg, env, sonar)
    prop = dict(cfg.get("propagation") or {})
    prop["paths"] = paths
    if paths == "bellhop":
        # an own-only option (a new-physics twin's `own_construction: gaussian`, `own_source_pattern`, ...) has no form in
        # the Bellhop provider's arrival run: Bellhop runs the scene without it, and the record says so
        # (`own_only_options_not_given_to_bellhop`); such a twin's rows compare its option against Bellhop's default run
        from gpusonar.sim.own_rays import OWN_ONLY_KEYS
        dropped = [k for k in OWN_ONLY_KEYS if k in prop]
        for k in dropped:
            prop.pop(k)
        cfg["_own_only_dropped"] = dropped
    provider = make_provider(cfg.get("fidelity"), env["sound_speed"], prop, engine=engine)
    if paths == "bellhop" and (name in BELLHOP_STEP_BY_SCENE or BELLHOP_STEP_ALL):
        # the Bellhop program's own step convergence (sonar-nye6, sonar-qp1m; BELLHOP_STEP_BY_SCENE, or --bellhop-step
        # for every scene): the bearing sections copy it
        provider.env.bellhop_step = BELLHOP_STEP_BY_SCENE.get(name, BELLHOP_STEP_ALL)
    item = next((i for i in cfg.get("scene") or [] if i.get("positions")), None)
    pt = None if item is None else np.asarray(item["positions"], dtype=float)[len(item["positions"]) // 2]
    return provider, np.asarray(cfg["platform"]["position"], dtype=float), pt, cfg


def _wet_nodes(prov):
    """[n_depth, n_range] True where the node lies in the water by at least one depth step."""
    dz = prov.depths[1] - prov.depths[0] if len(prov.depths) > 1 else 1.0
    bed = prov.env.depth_at(prov.ranges)
    return prov.depths[:, None] < (bed[None, :] - dz)


# The gate (the owner, 2026-12-05: "why doesnt our tracer match bellhop always (to some tolerance)? It should. I think
# that should be the gate"): against CONVERGED Bellhop, the one-way incoherent level at the target within 0.5 dB, the
# grid's node-by-node incoherent level within 1.0 dB at the 90th percentile, and at least 95 % of Bellhop's arrivals
# within 10 dB of their node's strongest matched by an own arrival of the same surface and bottom bounce counts within
# a tenth of a period in delay and 1 dB in level, compared as CLUSTERS (all arrivals of that bounce history within the
# delay tolerance, summed coherently, on each side: proposed in place of arrival by arrival because the two programs
# join beams into arrivals differently; the arrival-by-arrival share is kept as `single_arrival_share`). Bellhop is converged at a beam count when 4 times as many beams
# move its target level by at most 0.2 dB and its grid by at most 0.1 dB at the median and 0.5 dB at the 90th
# percentile (ours).
GATE = {"target_db": 0.5, "grid_p90_db": 1.0, "arrival_share": 0.95, "arrival_floor_db": 10.0, "arrival_level_db": 1.0,
        "delay_periods": 0.1}
CONVERGED = {"target_db": 0.2, "grid_median_db": 0.1, "grid_p90_db": 0.5}
LADDER = (1, 4, 10)
# A scene whose shipped beam count is far from converged gets a longer ladder (its rungs: multiples of the shipped count)
LADDER_BY_SCENE = {
    "flank_12km_ocean_front": (1, 10, 40, 100),
    "fjord_testauv_trial_1row": (1, 4, 10, 20, 40, 80),
    # sonar-nye6: at STEP 0.5 m Bellhop's 4x -> 10x still moves its target 0.53 dB and its grid 0.81 dB (p90)
    "flank_env_summer_mud_60m_spline": (1, 4, 10, 20, 40),
    "flank_env_summer_mud_60m_pchip": (1, 4, 10, 20, 40),
}

# The Bellhop program's STEP (m) where its automatic step is not converged (sonar-nye6), applied by `build` to every
# Bellhop provider of the scene (its bearing sections copy it), so the gate test uses it too. Measured (this machine,
# 2026-12-09; ours): on the summer-mud spline the automatic step moved Bellhop's own incoherent TL by 1.14 dB (p90 node by
# node) against STEP 0.5 m; ours agreed with Bellhop at 0.5 m to 0.51 dB, with the automatic step to 2.30 dB. A row run
# with a step records it (`bellhop.step_m`).
# The refracting scenes below (sonar-qp1m): a property of the REFERENCE, not a tuning of the gate (its thresholds do not
# change): with its automatic step Bellhop's arrival DELAYS in a refracting profile are tens of microseconds off (the
# gate's delay tolerance is a tenth of a period, 20 us at 5 kHz) while its levels agree. Measured (this machine,
# 2026-12-09, tools/bellhop_step_ladder.py at each scene's reference beams; clusters own vs Bellhop, automatic -> 2 m;
# Bellhop vs the exact closed form of the water, sim/refraction.py `solve`, 40 nodes, automatic -> 2 m; ours vs exact):
#   flank_12km_summer_profile            0.215 -> 0.989   27.1 -> 98.8 %   ours 98.6 %
#   flank_12km_woa_boston_mass_bay_summer 0.597 -> 0.994   75.9 -> 95.2 %   ours 98.2 %
#   flank_12km_ocean_front               0.744 -> 0.994 (worst of four sections)   99.1 -> 99.3 % (local water)   ours 99.3 %
#   flank_env_deep_silt_1000m            0.751 -> 0.998   75.4 -> 100.0 %  ours 100.0 %
#   flank_deep_chen_millero              0.817 -> 1.000   84.1 -> 100.0 %  ours 100.0 %
#   flank_env_deep_silt_1000m_woa        0.885 -> 0.989   91.1 -> 98.8 %   ours 99.4 %
#   flank_12km_woa_giuk_denmark_strait_winter 0.986 -> 0.996; target -0.72 -> -0.27 dB; 100 -> 100 %; ours 100 %
# Twins whose rays are their bases' (wind, the record's profile knowledge) take their bases' step.
BELLHOP_STEP_ALL = 0.0      # --bellhop-step: a fixed Bellhop STEP for every scene not in the table (0: its automatic step)
BELLHOP_STEP_BY_SCENE = {
    "flank_env_summer_mud_60m_spline": 0.5,
    "flank_env_summer_mud_60m_pchip": 0.5,
    "flank_12km_summer_profile": 2.0,
    "flank_12km_summer_profile_unmeasured": 2.0,
    "flank_12km_woa_boston_mass_bay_summer": 2.0,
    "flank_12km_ocean_front": 2.0,
    "flank_12km_ocean_front_wind": 2.0,
    "flank_env_deep_silt_1000m": 2.0,
    "flank_env_deep_silt_1000m_wind": 2.0,
    "flank_deep_chen_millero": 2.0,
    "flank_env_deep_silt_1000m_woa": 2.0,
    "flank_12km_woa_giuk_denmark_strait_winter": 2.0,
}


def compare_arrivals(a_own, a_bh, wet, floor_db: float = 20.0):
    """Per-arrival and grid differences of two Arrivals on one grid (module docstring), and the gate's arrival
    share (`gate_share`: Bellhop's arrivals within GATE floor of their node's strongest matched in delay within
    GATE periods and level within GATE dB)."""
    dt, dl, dp = [], [], []
    n_bh = n_matched = 0
    n_gate = n_gate_ok = n_single_ok = 0
    tl = {"coh": [], "inc": []}
    f = a_bh.frequency
    t_tol = GATE["delay_periods"] / f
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
            top = np.abs(ab).max()
            strong = np.abs(ab) >= 10 ** (-floor_db / 20) * top
            gate = np.abs(ab) >= 10 ** (-GATE["arrival_floor_db"] / 20) * top
            for k in np.flatnonzero(strong | gate):
                m = (a_own.n_surface[iz][ir] == a_bh.n_surface[iz][ir][k]) & (a_own.n_bottom[iz][ir] == a_bh.n_bottom[iz][ir][k])
                j = np.flatnonzero(m)[np.argmin(np.abs(to[m] - tb[k]))] if m.any() else None
                if gate[k]:
                    n_gate += 1
                    if j is not None and abs(to[j] - tb[k]) <= t_tol and abs(20 * np.log10(abs(ao[j]) / abs(ab[k]))) <= GATE["arrival_level_db"]:
                        n_single_ok += 1
                    # the cluster: every arrival of this bounce history within the delay tolerance, on each side,
                    # summed coherently at the centre frequency (how beams are joined into "arrivals" differs
                    # between the two programs; the cluster's field does not)
                    mb = (a_bh.n_surface[iz][ir] == a_bh.n_surface[iz][ir][k]) & (a_bh.n_bottom[iz][ir] == a_bh.n_bottom[iz][ir][k]) \
                        & (np.abs(tb - tb[k]) <= t_tol)
                    mo = m & (np.abs(to - tb[k]) <= t_tol)
                    if mo.any():
                        cb = abs(np.sum(ab[mb] * np.exp(-2j * np.pi * f * (tb[mb] - tb[k]))))
                        co = abs(np.sum(ao[mo] * np.exp(-2j * np.pi * f * (to[mo] - tb[k]))))
                        if cb > 0 and co > 0 and abs(20 * np.log10(co / cb)) <= GATE["arrival_level_db"]:
                            n_gate_ok += 1
                if not strong[k]:
                    continue
                n_bh += 1
                if j is None or abs(to[j] - tb[k]) > 1e-3:
                    continue
                n_matched += 1
                dt.append(abs(to[j] - tb[k]))
                dl.append(abs(20 * np.log10(abs(ao[j]) / abs(ab[k]))))
                dp.append(abs(np.degrees(np.angle(ao[j] / ab[k]))))

    def pct(v, q):
        return None if not v else float(np.percentile(np.abs(v), q))
    return {
        "arrivals_compared": n_bh, "matched_share": (n_matched / n_bh) if n_bh else None,
        "gate_arrivals": n_gate, "gate_share": (n_gate_ok / n_gate) if n_gate else None,
        "single_arrival_share": (n_single_ok / n_gate) if n_gate else None,
        "delay_s_p50": pct(dt, 50), "delay_s_p95": pct(dt, 95),
        "level_db_p50": pct(dl, 50), "level_db_p95": pct(dl, 95),
        "phase_deg_p50": pct(dp, 50), "phase_deg_p95": pct(dp, 95),
        "tl_coherent_db_median": None if not tl["coh"] else float(np.median(tl["coh"])),
        "tl_coherent_db_p90_abs": pct(tl["coh"], 90),
        "tl_incoherent_db_median": None if not tl["inc"] else float(np.median(tl["inc"])),
        "tl_incoherent_db_p90_abs": pct(tl["inc"], 90),
    }


def _target_levels(prov, src, pt):
    if pt is None:
        return None, None
    es = prov.eigenrays(src, pt[None, :])
    a = np.where(es.valid, es.amplitude, 0.0)[0]
    f = prov.frequency
    inc = 10 * np.log10(max(np.sum(np.abs(a) ** 2), 1e-300))
    coh = 20 * np.log10(max(abs(np.sum(a * np.exp(-2j * np.pi * f * es.delay[0]))), 1e-300))
    return inc, coh


def _with_beams(prov, n):
    """A copy of a Bellhop provider at n beams (its caches empty)."""
    p = copy.copy(prov)
    p.n_beams = int(n)
    p._cache, p._sector_cache = {}, {}
    p.arrivals_used, p.truncation, p.dropped_energy = None, None, 0.0
    return p


def _sections(prov, src):
    if prov.ocean_3d is not None and prov.ocean_3d.is_active:
        return [(prov.sector_provider_for(src[:2], b), float(np.degrees(b))) for b in (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi)]
    return [(prov, None)]


def _grid(prov, src):
    t0 = time.perf_counter()
    secs = [(sp.arrivals_for(src[2]), _wet_nodes(sp), bearing) for sp, bearing in _sections(prov, src)]
    return secs, time.perf_counter() - t0


def _worst(parts, key, fn=max):
    vals = [p[key] for p in parts if p.get(key) is not None]
    return fn(vals) if vals else None


def run_scenario(name, engine="numpy", ladder=None, constructions=("pair", "hat"), own_delays=("normal",)):
    """One scene: Bellhop at its shipped beam count and at `ladder` multiples of it (its own convergence), and the
    own tracer with each arrival construction, against the most-beams Bellhop (the reference)."""
    ladder = ladder or LADDER_BY_SCENE.get(name, LADDER)
    pb, src, pt, cfg = build(name)
    rec = {"scenario": name, "frequency_hz": pb.frequency, "max_range_m": float(pb.ranges[-1]),
           "grid": [int(len(pb.depths)), int(len(pb.ranges))], "source_depth_m": float(src[2]),
           "target": None if pt is None else pt.tolist(), "engine": engine}
    e = pb.env
    rec["features"] = [k for k, v in (("range_dependent_ssp", e.ssp_range is not None), ("bathymetry", e.bathymetry is not None),
                                      ("altimetry", e.altimetry is not None), ("layered_bottom", e.layers is not None or e.brc),
                                      ("elastic_bottom", bool(e.bottom_shear_speed)), ("ocean_3d", pb.ocean_3d is not None),
                                      ("wind", pb.wind_speed > 0)) if v]
    # Bellhop's ladder
    shipped, t_bh = _grid(pb, src)
    n0 = int(pb.n_beams) if pb.n_beams else (getattr(shipped[0][0], "n_beams_used", None) or 0)
    rungs = [(1, pb, shipped, t_bh)]
    for k in ladder[1:]:
        pk = _with_beams(pb, k * n0)
        g, t = _grid(pk, src)
        rungs.append((k, pk, g, t))
    bh = {"beams": [k * n0 for k, *_ in rungs], "seconds": [t for *_, t in rungs],
          "target_incoherent_db": [_target_levels(p, src, pt)[0] for _, p, _, _ in rungs], "step": [],
          "step_m": float(pb.env.bellhop_step)}
    ti = bh["target_incoherent_db"]
    for n in range(len(rungs) - 1):
        (k1, _, g1, _), (k2, _, g2, _) = rungs[n], rungs[n + 1]
        parts = [compare_arrivals(a2, a1, w) for (a1, w, _), (a2, _, _) in zip(g1, g2)]
        bh["step"].append({"from": k1 * n0, "to": k2 * n0,
                           "grid_median_db": _worst(parts, "tl_incoherent_db_median", lambda v: max(v, key=abs)),
                           "grid_p90_db": _worst(parts, "tl_incoherent_db_p90_abs"),
                           "target_db": None if ti[0] is None else float(ti[n + 1] - ti[n])})

    def ok(st):
        return (st["target_db"] is None or abs(st["target_db"]) <= CONVERGED["target_db"]) and \
            abs(st["grid_median_db"] or 0.0) <= CONVERGED["grid_median_db"] and (st["grid_p90_db"] or 0.0) <= CONVERGED["grid_p90_db"]
    bh["shipped_converged"] = bool(bh["step"] and ok(bh["step"][0]))
    bh["reference_converged"] = bool(len(bh["step"]) > 1 and ok(bh["step"][-1]))
    # the gate test's reference: the fewest beams from which the next rung moves nothing beyond CONVERGED
    first_ok = next((n for n, st in enumerate(bh["step"]) if ok(st)), len(rungs) - 1)
    bh["reference_beams"] = int(bh["beams"][first_ok])
    rec["bellhop"] = bh
    ref_prov, ref_grid = rungs[-1][1], rungs[-1][2]
    ref_target = bh["target_incoherent_db"][-1]
    rec["own"] = {}
    for c, od in ((c, od) for c in constructions for od in own_delays):
        po, _, _, _ = build(name, "own", engine)
        po.own_construction = c
        po.own_delay = od
        g, t_own = _grid(po, src)
        parts = []
        for (ao, _, bearing), (ab, w, _) in zip(g, ref_grid):
            part = compare_arrivals(ao, ab, w)
            part["bearing_deg"] = bearing
            parts.append(part)
        o = {"seconds": t_own, "sections": parts}
        for key in ("gate_share", "matched_share"):
            o[key] = _worst(parts, key, min)
        for key in ("tl_incoherent_db_p90_abs", "level_db_p95", "delay_s_p95", "phase_deg_p95", "level_db_p50", "delay_s_p50"):
            o[key] = _worst(parts, key)
        o["tl_incoherent_db_median"] = _worst(parts, "tl_incoherent_db_median", lambda v: max(v, key=abs))
        io_, co = _target_levels(po, src, pt)
        o["target_incoherent_db_own_minus_bellhop"] = None if io_ is None else float(io_ - ref_target)
        o["target_incoherent_db_own_minus_shipped_bellhop"] = None if io_ is None else float(io_ - bh["target_incoherent_db"][0])
        o["gate"] = {"target": o["target_incoherent_db_own_minus_bellhop"] is None or abs(o["target_incoherent_db_own_minus_bellhop"]) <= GATE["target_db"],
                     "grid": (o["tl_incoherent_db_p90_abs"] or 0.0) <= GATE["grid_p90_db"],
                     "arrivals": (o["gate_share"] if o["gate_share"] is not None else 1.0) >= GATE["arrival_share"]}
        o["passes"] = all(o["gate"].values())
        rec["own"][c if od == "normal" else f"{c}_full"] = o
    rec["bellhop_program"] = pb.program
    rec["own_only_options_not_given_to_bellhop"] = cfg.get("_own_only_dropped", [])
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scenarios", default=None)
    ap.add_argument("--engine", default="numpy", choices=("numpy", "cpp"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--constructions", default="pair,hat", help="own constructions compared (default pair,hat)")
    ap.add_argument("--own-delay", default="normal", choices=("normal", "full", "both"),
                    help="the own tracer's propagation.own_delay (both: each; the full rows keyed <construction>_full)")
    ap.add_argument("--bellhop-step", type=float, default=0.0,
                    help="a fixed Bellhop STEP (m) for every scene not in BELLHOP_STEP_BY_SCENE (default 0: its automatic step)")
    args = ap.parse_args(argv)
    global BELLHOP_STEP_ALL
    BELLHOP_STEP_ALL = float(args.bellhop_step)
    cons = tuple(args.constructions.split(","))
    delays = ("normal", "full") if args.own_delay == "both" else (args.own_delay,)
    names = args.scenarios.split(",") if args.scenarios else eigenray_scenarios()
    out = []
    for name in names:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                rec = run_scenario(name, args.engine, constructions=cons, own_delays=delays)
            except Exception as exc:      # a refusal is a result: the scene cannot switch
                rec = {"scenario": name, "error": f"{type(exc).__name__}: {exc}"}
        out.append(rec)
        print(json.dumps(_summary(rec)), flush=True)
        if args.out:                       # written after every scenario: a long run stopped part way keeps its rows
            _write(args.out, out)
    return out


def _summary(rec):
    if "error" in rec:
        return {"scenario": rec["scenario"], "error": rec["error"]}
    out = {"scenario": rec["scenario"], "bellhop_beams": rec["bellhop"]["beams"],
           "bellhop_target": rec["bellhop"]["target_incoherent_db"], "shipped_converged": rec["bellhop"]["shipped_converged"],
           "reference_converged": rec["bellhop"]["reference_converged"]}
    for c, o in rec["own"].items():
        out[c] = {k: o.get(k) for k in ("passes", "target_incoherent_db_own_minus_bellhop", "tl_incoherent_db_p90_abs",
                                        "gate_share", "tl_incoherent_db_median")}
    return out


def _badness(rec, c="pair"):
    if "error" in rec:
        return 1e9
    o = rec["own"].get(c) or next(iter(rec["own"].values()))
    t = abs(o.get("target_incoherent_db_own_minus_bellhop") or 0.0) / GATE["target_db"]
    g = (o.get("tl_incoherent_db_p90_abs") or 0.0) / GATE["grid_p90_db"]
    a = (1.0 - (o.get("gate_share") if o.get("gate_share") is not None else 1.0)) / (1.0 - GATE["arrival_share"])
    return max(t, g, a)


def _key(r):
    return -_badness(r)


def _write(path, rows):
    rows = sorted(rows, key=_key)
    doc = {"what": "own eigenray tracer (paths: own) against converged Bellhop on the eigenray scenarios, worst first by "
                   "the largest gate ratio (tools/own_rays_vs_bellhop.py; sonar-1b94; ours)",
           "gate": GATE, "converged": CONVERGED, "ladder": list(LADDER), "scenarios": rows}
    pathlib.Path(path).write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    main()
