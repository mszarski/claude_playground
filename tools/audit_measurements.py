#!/usr/bin/env python3
"""The measurements behind POP-3's headline claims (issue sonar-esy9; docs/tasks/AUDIT_MEASUREMENTS.md): the job outputs
reduced to one small JSON, and that JSON's tables for the document.

    tools/audit_measurements.py --false-alarm FA.json [FA.json ...] --fa-jobs ID [ID ...] --deep12 DIR --deep12-job ID
                                --tree COMMIT --json docs/tasks/audit_measurements.json
    tools/audit_measurements.py --markdown [--json docs/tasks/audit_measurements.json]    the document's tables
    tools/audit_measurements.py --check                                                    the document holds them (exit 1 if not)

Inputs (ours; the deep site at 12 km, `popoto_12km_deep_sea_state_5`, an illustrative site with assumed target strengths):

- FA.json: tools/detector_search_factor.py --at-default --scene ... --builds ... (GPUSONAR_JOB=falsealarm): a build's false
  detections on the scene's target-free pings through its deployed chain. Kept: the counts, the intervals, the window,
  the thresholds, the seeds and whether the run stopped early; the per-detection list is summarised (strongest snr).
- DIR: a deep12 run with the deployed chain and arms (GPUSONAR_DOPPLER_DEEP12_CHAIN=build, GPUSONAR_DOPPLER_DEEP12_ARMS):
  DIR/builds/<build>/<arm>/deep12_<case>_s<seed>.json. Per build, arm and target over the seeds: pings detected, the mean
  margin (snr_db less the single-sample test's threshold, tools/doppler_bank_eval.py; with the hull scale a detection's
  snr_db is the larger of its strongest sample's and the hull test's value mapped onto the single-sample test's scale,
  gpusonar.detect.multiscale), per seed; the acceptance per seed (every
  target on half its pings or more); the target-free pings' false detections. Per build and target of the arm `hull`
  (the build as deployed, own depth 225 m): the stacked-row depth against the truth, with N_SIGMA = 2 honesty and the
  operational call (tools/depth_range_sweep.judge).
A seed or arm with no JSON is listed under `not_run`, never estimated.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))

JSON = ROOT / "docs" / "tasks" / "audit_measurements.json"
DOC = ROOT / "docs" / "tasks" / "AUDIT_MEASUREMENTS.md"
TARGETS = ("closing", "oblique", "crossing", "ship", "point")
HULLS = ("closing", "oblique")
CASES = {"popoto_face_3x32": "ss3_baseline", "popoto_face_3x32_ss5": "ss5_baseline"}
SEA_STATE = {"popoto_face_3x32": 3, "popoto_face_3x32_ss5": 5}
SEEDS = (61, 62, 63, 64, 65)
BEGIN, END = "<!-- audit_measurements.py: begin {} -->", "<!-- audit_measurements.py: end {} -->"


def scene_window(scene: str) -> list:
    """The scene's receive window (sonar_overrides.receive.window.range), m."""
    from gpusonar.config import load_scenario_config
    cfg = load_scenario_config(scene, expand=False)
    return [float(x) for x in cfg["sonar_overrides"]["receive"]["window"]["range"]]


def _rates(found: int, pings: int) -> dict:
    from detector_search_factor import poisson_interval, poisson_upper_one_sided
    lo, hi = poisson_interval(found)
    return {"found": found, "pings": pings, "per_ping": found / pings, "rate_95": [lo / pings, hi / pings],
            "rate_upper_95_one_sided": poisson_upper_one_sided(found) / pings}


def deep12_timing(log: str, job: str, flavor: str) -> list:
    """Per build, from a deep12 job's log: the simulator's seconds a ping ("N pings simulated in S s", the targets' runs only,
    whole seconds, the run's setup included; runs read from the cache, 0 s, left out) and each engine's chain seconds a ping
    ("<engine> bank off: S s a ping", the median over a run's pings after the first)."""
    out, cur, sims, chains = [], None, {}, {}
    for line in Path(log).read_text().splitlines():
        m = re.search(r"--chain-build (\S+)", line)
        if line.startswith("=== doppler deep12 (limit") and m:
            cur = m.group(1)
        m = re.search(r"(\d+) pings simulated in (\d+) s, (\d+) channels", line)
        if m and cur and int(m.group(2)) > 0 and int(m.group(1)) == 6:
            sims.setdefault(cur, []).append((int(m.group(2)) / int(m.group(1)), int(m.group(3))))
        m = re.search(r"(python|cpp) bank off: ([\d.]+) s a ping", line)
        if m and cur:
            chains.setdefault((cur, m.group(1)), []).append(float(m.group(2)))
    for build, v in sims.items():
        out.append({"job": job, "flavor": flavor, "build": build, "channels": v[0][1], "what": "deep12, scene with its five targets",
                    "simulate_s_a_ping": float(np.median([a for a, _ in v])), "runs": len(v),
                    "chain_s_a_ping": {e: float(np.median(chains[(build, e)])) for e in ("cpp", "python") if (build, e) in chains}})
    return out


def reduce_false_alarm(paths, jobs, flavors=None) -> tuple:
    """(pooled, runs): per build, the runs on the scene as it is (its reverberation kept) pooled (counts added: every run
    draws new pings), and every run (the scene as it is or changed by --set) with its own counts, the attribution where run
    (--attribute: the same pings without the hull scale) and the detections reported above the 9 dB floor."""
    runs = []
    for path, job, flavor in zip(paths, jobs, flavors or [None] * len(paths)):
        for build, r in json.loads(Path(path).read_text()).items():
            snr = [d["snr_db"] for d in r["detections"] if d.get("snr_db") is not None]
            run = {k: r[k] for k in ("scene", "sonar", "set", "pings", "asked", "batches", "batch", "seeds", "backend", "budget", "window_m",
                                     "channels", "thresholds_db", "found", "per_ping", "rate_95", "rate_upper_95_one_sided", "found_floor_0db",
                                     "per_ping_floor_0db", "rate_95_floor_0db", "rate_upper_95_one_sided_floor_0db", "pings_by_count",
                                     "seconds", "stopped_early")}
            run["build"] = build
            if "record_span_m" not in r:            # written before the tool reported the scene's window: it gave the record's span
                run["record_span_m"], run["window_m"] = r["window_m"], scene_window(r["scene"])
            else:
                run["record_span_m"] = r["record_span_m"]
            for k in ("found_no_hull", "found_no_hull_floor_0db"):
                if r.get(k) is not None:
                    run[k] = r[k]
            if "found_no_hull" in run:
                run["no_hull"] = _rates(run["found_no_hull"], run["pings"])
            rep = [d for d in r["detections"] if d.get("reported")]
            for k in ("simulate_seconds", "chain_seconds", "chains_a_ping"):
                if r.get(k) is not None:
                    run[k] = r[k]
            run.setdefault("chains_a_ping", 4 if "found_no_hull" in run else 2)
            run.update(flavor=flavor, job=job, chain_cfar=r["chain"].get("cfar"), chain_bearings_deg=r["chain"].get("bearings_deg"),
                       reverberation_kept=not any(x.startswith("reverberation=") for x in r["set"]),
                       strongest_floor_0db_snr_db=max(snr) if snr else None,
                       reported_extent_over_10_m=sum(1 for d in rep if (d.get("extent_m") or 0.0) > 10.0),
                       reported_detections=[{k: d.get(k) for k in ("ping", "seed", "range_m", "bearing_deg", "snr_db", "extent_m")} for d in rep])
            runs.append(run)
    pooled = {}
    for build in dict.fromkeys(r["build"] for r in runs):
        mine = [r for r in runs if r["build"] == build and r["reverberation_kept"]]
        if not mine:
            continue
        n, k, k0 = sum(r["pings"] for r in mine), sum(r["found"] for r in mine), sum(r["found_floor_0db"] for r in mine)
        pooled[build] = {**_rates(k, n), "found_floor_0db": k0, **{f"{a}_floor_0db": b for a, b in _rates(k0, n).items() if a != "found" and a != "pings"},
                         "runs": len(mine), "jobs": [r["job"] for r in mine], "window_m": mine[0]["window_m"], "budget": mine[0]["budget"],
                         "chain_cfar": mine[0]["chain_cfar"], "scene": mine[0]["scene"], "set": mine[0]["set"],
                         "reported_extent_over_10_m": sum(r["reported_extent_over_10_m"] for r in mine), "stopped_early": any(r["stopped_early"] for r in mine)}
    return pooled, runs


def reduce_noise_runs(paths, jobs, flavors, labels) -> list:
    """sonar-cl0q (docs/tasks/AUDIT_MEASUREMENTS.md, "The false alarms at the deep site"): each run of
    tools/detector_search_factor.py --at-default --scene ... --attribute --variant ... reduced to its chains' counts on the
    same pings: as deployed, without the hull scale (--attribute) and each --variant, at the chain's floor (9 dB) and at
    0 dB, with exact intervals; the looks each ping measured where the variant has cfar.noise_model map."""
    out = []
    for path, job, flavor, label in zip(paths, jobs, flavors, labels):
        for build, r in json.loads(Path(path).read_text()).items():
            n = r["pings"]
            chains = {"deployed": {"sets": [], "at_floor": _rates(r["found"], n), "at_0db": _rates(r["found_floor_0db"], n),
                                   "thresholds_db": r["thresholds_db"]}}
            if r.get("found_no_hull") is not None:
                chains["nohull"] = {"sets": ["cfar.hull_span_m=0.0"], "at_floor": _rates(r["found_no_hull"], n),
                                    "at_0db": _rates(r["found_no_hull_floor_0db"], n)}
            for name, v in (r.get("variants") or {}).items():
                c = {"sets": v["sets"], "at_floor": _rates(v["found"], n), "at_0db": _rates(v["found_floor_0db"], n),
                     "thresholds_db": v["thresholds_db"], "hull_threshold_db": (v.get("hull") or {}).get("threshold_db"),
                     "extent_over_10_m_at_floor": sum(1 for d in v["detections"] if (d.get("snr_db") or 0.0) > v["min_snr_db"]
                                                      and (d.get("extent_m") or 0.0) > 10.0)}
                if v.get("noise_looks"):
                    c["noise_looks"] = v["noise_looks"]
                chains[name] = c
            out.append({"build": build, "background": label, "set": r["set"], "pings": n, "asked": r["asked"], "seeds": r["seeds"],
                        "stopped_early": r["stopped_early"], "job": job, "flavor": flavor, "window_m": r["window_m"],
                        "simulate_seconds": r.get("simulate_seconds"), "chain_seconds": r.get("chain_seconds"),
                        "chains_a_ping": r.get("chains_a_ping"), "floor_check": r.get("floor_check"), "chains": chains})
    return out


def reduce_deep12(folder, job) -> tuple:
    import deep12_eval
    import depth_range_sweep
    folder = Path(folder)
    runs, not_run, depth, depth_engines = {}, [], {}, {}
    for build, case in CASES.items():
        bdir = folder / "builds" / build
        arms = sorted(p.name for p in bdir.iterdir() if p.is_dir()) if bdir.exists() else []
        for arm in arms:
            per = {lb: {"detected": 0, "pings": 0, "margins": [], "detected_by_seed": {}, "margin_db_by_seed": {}} for lb in TARGETS}
            acc, fa, bgp, seeds, own, chain_set, py = {}, 0, 0, [], None, None, None
            for seed in SEEDS:
                p = bdir / arm / f"deep12_{case}_s{seed}.json"
                if not p.exists():
                    not_run.append({"build": build, "arm": arm, "seed": seed})
                    continue
                res = json.loads(p.read_text())
                seeds.append(seed)
                own, chain_set = res.get("own_depth_m"), res.get("chain_set")
                m = deep12_eval.measured(res, False)
                for lb in TARGETS:
                    x = m[lb]
                    per[lb]["detected"] += x["detected"]
                    per[lb]["pings"] += x["pings"]
                    per[lb]["margins"] += [v for v in x["margin_pings_db"] if v is not None]
                    per[lb]["detected_by_seed"][str(seed)] = x["detected"]
                    per[lb]["margin_db_by_seed"][str(seed)] = x["margin_db"]
                    if x.get("engines_max_difference_db") is not None:
                        py = max(py or 0.0, x["engines_max_difference_db"])
                acc[str(seed)] = all(2 * m[lb]["detected"] >= m[lb]["pings"] for lb in TARGETS)
                bg = (res.get("background") or {}).get("default") or {}
                fa += int(bg.get("off") or 0)
                bgp += int(bg.get("pings") or 0)
                if arm == "hull" and "python" in res["engines"]:     # the two engines' depths and sigmas on the same pings
                    for lb, t in res["engines"]["cpp"]["off"]["targets"].items():
                        for q, w in zip(t["pings"], res["engines"]["python"]["off"]["targets"][lb]["pings"]):
                            if q.get("depth_m") is not None and w.get("depth_m") is not None:
                                dd = max(abs(q["depth_m"] - w["depth_m"]), abs(q["depth_sigma_m"] - w["depth_sigma_m"]))
                                depth_engines[build] = max(depth_engines.get(build, 0.0), dd)
                if arm == "hull":
                    for lb, t in res["engines"]["cpp"]["off"]["targets"].items():
                        for q in t["pings"]:
                            if q["snr_db"] is None:
                                continue
                            j = depth_range_sweep.judge(q.get("depth_m"), q.get("depth_sigma_m"), float(q["true_depth_m"]))
                            depth.setdefault(build, {}).setdefault(lb, []).append({"seed": seed, "depth_m": q.get("depth_m"), "sigma_m": q.get("depth_sigma_m"),
                                                                                   "true_m": q["true_depth_m"], **j})
            if not seeds:
                continue
            runs.setdefault(build, {})[arm] = {
                "case": case, "own_depth_m": own, "chain_set": chain_set, "seeds": seeds,
                "targets": {lb: {"detected": v["detected"], "pings": v["pings"], "margin_db": float(np.mean(v["margins"])) if v["margins"] else None,
                                 "detected_by_seed": v["detected_by_seed"], "margin_db_by_seed": v["margin_db_by_seed"]} for lb, v in per.items()},
                "accepted_by_seed": acc, "false_detections": fa, "target_free_pings": bgp, "engines_max_difference_db": py}
    depths = {}
    for build, by in depth.items():
        depths[build] = {"engines_max_difference_m": depth_engines.get(build)}
        for lb, rows in by.items():
            got = [r for r in rows if r["depth_m"] is not None and r["sigma_m"] is not None]
            err = np.abs([r["depth_m"] - r["true_m"] for r in got])
            sig = [r["sigma_m"] for r in got]
            depths[build][lb] = {"true_depth_m": rows[0]["true_m"], "pings_detected": len(rows), "pings_with_depth": len(got),
                                 "depth_median_m": float(np.median([r["depth_m"] for r in got])) if got else None,
                                 "abs_error_median_m": float(np.median(err)) if got else None,
                                 "abs_error_quartiles_m": [float(np.percentile(err, 25)), float(np.percentile(err, 75))] if got else None,
                                 "abs_error_range_m": [float(err.min()), float(err.max())] if got else None,
                                 "sigma_median_m": float(np.median(sig)) if got else None,
                                 "honest": sum(1 for r in got if r["honest"]),
                                 "calls": {c: sum(1 for r in got if r["call"] == c) for c in ("submerged", "surface", "undecided")},
                                 "wrong_calls": sum(1 for r in got if r["call_right"] is False),
                                 "abs_error_median_by_seed_m": {str(s): float(np.median([abs(r["depth_m"] - r["true_m"]) for r in got if r["seed"] == s]))
                                                                for s in sorted({r["seed"] for r in got})}}
    return {"job": job, "runs": runs}, depths, not_run


def planner_depths() -> dict:
    """The planner's own depths at the measured site (the deep site with the sea-state-5 site's bubble law, at each build's sea
    state; as tools/reference_plan.py requirement_designs): each class's recommended own depth and margin, and the depth
    that holds both together best (`depthplan.plan` "together": the largest margin of the weaker class). Ours."""
    import copy
    import reference_plan as rp
    from gpusonar import buildspec as bs
    from gpusonar import depthplan, environment
    envs = environment.load_list("illustrative")
    law = next((e.get("bubble_model") for e in envs if e["name"] == rp.SEA_STATE_SITE), None)
    deep = next(e for e in envs if e["name"] == "deep_no_bottom_return")
    out = {}
    for build, n in SEA_STATE.items():
        env = {**{k: v for k, v in copy.deepcopy(deep).items() if k not in ("wind_speed_m_s", "sea_state", "bubble_model")},
               "name": f"deep_no_bottom_return__ss{n}__{law}", "sea_state": int(n), "bubble_model": law}
        spec = bs.load(build)
        pl = depthplan.plan(bs.derive(spec), env, bs.target_classes_of(spec, range_m=12000.0))
        both = pl["together"]["ship + large_submerged"] if "ship + large_submerged" in pl["together"] else pl["together"]["large_submerged + ship"]
        out[build] = {"sea_state": n, "bubble_law": law,
                      "own_depth_m": {c: pl["classes"][c]["recommended"]["own_depth_m"] for c in ("large_submerged", "ship")},
                      "margin_db": {c: pl["classes"][c]["recommended"]["margin_db"] for c in ("large_submerged", "ship")},
                      "together_own_depth_m": both["best_own_depth_m"], "together_weaker_margin_db": both["margin_of_the_weaker_db"],
                      "together_held_band_m": both["held_band_m"]}
    return out


def f(v, fmt="+.2f"):
    return "-" if v is None else format(v, fmt)


def table_false_alarm(J: dict) -> str:
    L = ["| Build | Sea state | Background | Target-free pings | False detections as deployed (9 dB floor) | Rate a ping | 95 % interval | 95 % upper bound (one-sided) | Of them hull-scale detections (extent > 10 m) | Without the hull scale, same pings | Detector's own (0 dB floor) | Seeds | Job |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in J.get("false_alarm_runs", []):
        nh = r.get("no_hull")
        L.append(f"| `{r['build']}` | {SEA_STATE.get(r['build'], '-')} | {'as the scene has it' if r['reverberation_kept'] else 'no boundary reverberation (`reverberation=[]`)'} | "
                 f"{r['pings']}{' (stopped early)' if r['stopped_early'] else ''} | {r['found']} | {r['per_ping']:.1e} | {r['rate_95'][0]:.1e} to {r['rate_95'][1]:.1e} | "
                 f"{r['rate_upper_95_one_sided']:.1e} | {r['reported_extent_over_10_m']} | "
                 + (f"{nh['found']} ({nh['per_ping']:.1e}; {nh['rate_95'][0]:.1e} to {nh['rate_95'][1]:.1e})" if nh else "not run") + " | "
                 f"{r['found_floor_0db']} ({r['per_ping_floor_0db']:.1e}) | {r['seeds'][0]} to {r['seeds'][1]} | `{r['job']}` |")
    for b, r in J.get("false_alarm", {}).items():
        L.append(f"| `{b}`, pooled | {SEA_STATE.get(b, '-')} | as the scene has it | {r['pings']} | {r['found']} | {r['per_ping']:.1e} | "
                 f"{r['rate_95'][0]:.1e} to {r['rate_95'][1]:.1e} | {r['rate_upper_95_one_sided']:.1e} | {r['reported_extent_over_10_m']} | | "
                 f"{r['found_floor_0db']} ({r['per_ping_floor_0db']:.1e}) | | {', '.join(f'`{j}`' for j in r['jobs'])} |")
    return "\n".join(L)


def table_arms(J: dict, build: str, arms) -> str:
    runs = J["deep12"]["runs"].get(build, {})
    L = ["| Arm | Own depth (m) | Seeds | " + " | ".join(f"`{t}` hits / pings (margin dB)" for t in TARGETS) + " | Seeds failing the acceptance | False detections / target-free pings |",
         "| --- | --- | --- | " + " | ".join("---" for _ in TARGETS) + " | --- | --- |"]
    for arm in arms:
        a = runs.get(arm)
        if a is None:
            L.append(f"| {arm} | not run | | " + " | ".join("" for _ in TARGETS) + " | | |")
            continue
        fails = [s for s, ok in a["accepted_by_seed"].items() if not ok]
        L.append(f"| {arm} | {a['own_depth_m']:.0f} | {len(a['seeds'])} | " + " | ".join(
            f"{a['targets'][t]['detected']} / {a['targets'][t]['pings']} ({f(a['targets'][t]['margin_db'])})" for t in TARGETS)
            + f" | {', '.join(fails) if fails else 'none'} | {a['false_detections']} / {a['target_free_pings']} |")
    return "\n".join(L)


def table_hull_by_seed(J: dict, build: str) -> str:
    runs = J["deep12"]["runs"].get(build, {})
    on, off = runs.get("hull"), runs.get("nohull")
    if not (on and off):
        return "(not run)"
    L = ["| Seed | " + " | ".join(f"`{t}` with / without (hits of 6)" for t in HULLS) + " | " + " | ".join(f"`{t}` margin with / without (dB)" for t in HULLS) + " |",
         "| --- | " + " | ".join("---" for _ in range(2 * len(HULLS))) + " |"]
    for s in map(str, on["seeds"]):
        L.append(f"| {s} | " + " | ".join(f"{on['targets'][t]['detected_by_seed'].get(s)} / {off['targets'][t]['detected_by_seed'].get(s)}" for t in HULLS)
                 + " | " + " | ".join(f"{f(on['targets'][t]['margin_db_by_seed'].get(s))} / {f(off['targets'][t]['margin_db_by_seed'].get(s))}" for t in HULLS) + " |")
    return "\n".join(L)


def table_depth(J: dict) -> str:
    L = ["| Build | Target | True depth (m) | Pings with a depth | Median depth (m) | Median abs error (m) | Quartiles of abs error (m) | Range (m) | Median sigma (m) | Honest (2 sigma) | Calls: submerged / surface / undecided (wrong) | Median abs error by seed (m) |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for b, by in J["depth_12km"].items():
        for t in TARGETS:
            d = by.get(t)
            if not d or d["abs_error_median_m"] is None:
                L.append(f"| `{b}` | `{t}` | | 0 | | | | | | | | |")
                continue
            c = d["calls"]
            L.append(f"| `{b}` | `{t}` | {d['true_depth_m']:.0f} | {d['pings_with_depth']} | {d['depth_median_m']:.1f} | {d['abs_error_median_m']:.1f} | "
                     f"{d['abs_error_quartiles_m'][0]:.1f} to {d['abs_error_quartiles_m'][1]:.1f} | {d['abs_error_range_m'][0]:.1f} to {d['abs_error_range_m'][1]:.1f} | "
                     f"{d['sigma_median_m']:.1f} | {d['honest']} of {d['pings_with_depth']} | {c['submerged']} / {c['surface']} / {c['undecided']} ({d['wrong_calls']}) | "
                     + ", ".join(f"{s}: {v:.1f}" for s, v in d["abs_error_median_by_seed_m"].items()) + " |")
    return "\n".join(L)


def table_timing(J: dict) -> str:
    L = ["| Job | Flavor | Scene, build (channels) | Pings | Seconds a ping, as the log prints it | What it includes | Simulator alone | Chain alone |",
         "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in J.get("false_alarm_runs", []):
        whole = r["seconds"] / r["pings"]
        sim = f"{r['simulate_seconds'] / r['pings']:.2f}" if "simulate_seconds" in r else "not separated"
        ch = f"{r['chain_seconds'] / r['pings']:.2f} ({r['chains_a_ping']} chains)" if "chain_seconds" in r else "not separated"
        L.append(f"| `{r['job']}` | {r['flavor']} | `{r['scene']}`{'' if r['reverberation_kept'] else ' without boundary reverberation'}, target-free, "
                 f"`{r['build']}` ({r['channels']}) | {r['pings']} | {whole:.2f} | simulation (25 pings a call) and {r['chains_a_ping']} C++ chains on every ping "
                 f"(as deployed and with a 0 dB floor{'; and both again without the hull scale (--attribute)' if r['chains_a_ping'] == 4 else ''}) | {sim} | {ch} |")
    for t in J.get("deep12_timing", []):
        L.append(f"| `{t['job']}` | {t['flavor']} | `popoto_12km_deep_sea_state_5` with its five targets, `{t['build']}` ({t['channels']}) | 6 a run, {t['runs']} runs | - | "
                 f"the parts apart | {t['simulate_s_a_ping']:.2f} (whole seconds over 6 pings, the run's setup included) | "
                 + ", ".join(f"{e} {v:.2f}" for e, v in t["chain_s_a_ping"].items()) + " (one chain, median over a run's pings after the first) |")
    return "\n".join(L)


NOISE_CHAINS = (("deployed", "as deployed (`replica`, hull scale on)"), ("nohull", "without the hull scale"),
                ("fix", "`cfar.noise_model: map`"), ("fix_nohull", "`noise_model: map`, without the hull scale"),
                ("fix_b5e4", "`noise_model: map`, budget 5e-4"), ("fix_b2e4", "`noise_model: map`, budget 2e-4"), ("fix_b1e4", "`noise_model: map`, budget 1e-4"),
                ("b1e4", "`replica`, budget 1e-4"), ("el0", "`elevation: {}` (rows added, no elevation settings)"),
                ("b40", "bearings -40 to 40 degrees"))


NOISE_ARMS = ("hull", "fix", "fix_b2e4", "fix_b1e4")      # as deployed; noise_model map; and with budgets 2e-4, 1e-4


def table_noise_runs(J: dict) -> str:
    L = ["| Build | Background | Pings (seeds) | Chain | False detections at 9 dB | Rate a ping (95 % interval) | 95 % upper bound | At 0 dB (rate) | Measured looks a row (mean, min to max) | Job |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in (J.get("noise_model") or {}).get("runs", []):
        for name, words in NOISE_CHAINS:
            c = r["chains"].get(name)
            if c is None:
                continue
            a, z = c["at_floor"], c["at_0db"]
            lk = c.get("noise_looks")
            L.append(f"| `{r['build']}` | {r['background']} | {r['pings']}{' (stopped early)' if r['stopped_early'] else ''} ({r['seeds'][0]} to {r['seeds'][1]}) | "
                     f"{words} | {a['found']} | {a['per_ping']:.1e} ({a['rate_95'][0]:.1e} to {a['rate_95'][1]:.1e}) | {a['rate_upper_95_one_sided']:.1e} | "
                     f"{z['found']} ({z['per_ping']:.1e}) | " + (f"{lk['mean']:.2f} ({lk['min']:.2f} to {lk['max']:.2f})" if lk else "-") + f" | `{r['job']}` |")
    return "\n".join(L)


PROOF_DIR = ROOT / "docs" / "tasks" / "falsealarm_d349"     # D-349's 10 000-ping proof: four parts and the two pools


def _verdict(q: dict, limit: str) -> str:
    if q[f"shows_{limit}_95"]:
        return "shown"
    return "over (interval wholly above)" if q[f"contradicts_{limit}_95"] else "not shown"


def table_proof_d349() -> str:
    """D-349's proof (docs/tasks/falsealarm_d349/): each part and each build's pool, the deployed chain (noise_model map, 2e-4) at
    the 9 dB floor against POP-3's 1e-3 and the budget of 2e-4, and the detector before D-349 on the same pings. Empty without the files."""
    if not (PROOF_DIR / "jobs.json").exists():
        return ""
    jobs = json.loads((PROOF_DIR / "jobs.json").read_text())["parts"]
    L = ["| Build | Sea state | Part | Pings (seeds) | False detections at 9 dB | Rate a ping (95 % interval) | 95 % upper bound (one-sided) | POP-3, 1e-3 | Budget, 2e-4 | At 0 dB | Before D-349 at 9 dB (rate) | Job |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for pool, names in (("pooled_base.json", ("base_a", "base_b")), ("pooled_alt.json", ("alt_a", "alt_b"))):
        rows = []
        for n in names:
            d = json.loads((PROOF_DIR / f"{n}.json").read_text())
            rows.append((n, d[jobs[n]["build"]], jobs[n]))
        P = json.loads((PROOF_DIR / pool).read_text())[rows[0][2]["build"]]
        for n, r, j in rows + [("pooled", P, rows[0][2])]:
            q, b = r["proof"], r["variants"]["before"]
            seeds = (f"{r['seeds'][0]} to {r['seeds'][1]}" if n != "pooled" else
                     " and ".join(f"{x['seeds'][0]} to {x['seeds'][1]}" for x in r["parts"]))
            job = f"`{j['job']}`" if n != "pooled" else "both"
            name = f"**{n}**" if n == "pooled" else n
            L.append(f"| `{j['build']}` | {j['sea_state']} | {name} | {q['pings']} ({seeds}) | {q['found']} | {q['rate']:.1e} "
                     f"({q['rate_95'][0]:.1e} to {q['rate_95'][1]:.1e}) | {q['rate_upper_95_one_sided']:.1e} | {_verdict(q, 'requirement')} | "
                     f"{_verdict(q, 'budget')} | {r['found_floor_0db']} | {b['found']} ({b['proof']['rate']:.1e}) | {job} |")
    return "\n".join(L)


def blocks(J: dict) -> dict:
    extra = {}
    if J.get("noise_model"):
        extra = {"noise_runs": table_noise_runs(J)}
        if (J["noise_model"].get("deep12") or {}).get("runs"):
            D = {"deep12": J["noise_model"]["deep12"]}
            extra["noise_deep12_baseline"] = table_arms(D, "popoto_face_3x32", NOISE_ARMS)
            extra["noise_deep12_alternate"] = table_arms(D, "popoto_face_3x32_ss5", NOISE_ARMS)
    if table_proof_d349():
        extra["proof_d349"] = table_proof_d349()
    return {**extra, "false_alarm": table_false_alarm(J), "timing": table_timing(J),
            "baseline_arms": table_arms(J, "popoto_face_3x32", ("hull", "nohull", "z325")),
            "alternate_arms": table_arms(J, "popoto_face_3x32_ss5", ("hull", "nohull", "z190", "z395")),
            "hull_by_seed_baseline": table_hull_by_seed(J, "popoto_face_3x32"),
            "hull_by_seed_alternate": table_hull_by_seed(J, "popoto_face_3x32_ss5"),
            "depth": table_depth(J)}


def check(J: dict, text: str) -> list:
    """The blocks that the document does not hold exactly as generated."""
    bad = []
    for name, body in blocks(J).items():
        m = re.search(re.escape(BEGIN.format(name)) + r"\n(.*?)\n" + re.escape(END.format(name)), text, re.S)
        if m is None or m.group(1) != body:
            bad.append(name)
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--false-alarm", nargs="*", default=[])
    ap.add_argument("--fa-jobs", nargs="*", default=[])
    ap.add_argument("--deep12")
    ap.add_argument("--deep12-job")
    ap.add_argument("--fa-flavors", nargs="*", default=[], help="the Hugging Face flavor of each --false-alarm job")
    ap.add_argument("--deep12-log", help="the deep12 job's log, for its timings")
    ap.add_argument("--deep12-flavor", default="l4x1")
    ap.add_argument("--tree")
    ap.add_argument("--planner", action="store_true", help="also compute the planner's own depths at the measured site (about a minute)")
    ap.add_argument("--noise-runs", nargs="*", default=[], help="sonar-cl0q: detector_search_factor.py JSONs with --variant chains")
    ap.add_argument("--noise-jobs", nargs="*", default=[])
    ap.add_argument("--noise-flavors", nargs="*", default=[])
    ap.add_argument("--noise-labels", nargs="*", default=[], help="each run's background, as the table says it")
    ap.add_argument("--noise-deep12", help="sonar-cl0q: a deep12 run with the arms hull and fix")
    ap.add_argument("--noise-deep12-job")
    ap.add_argument("--noise-tree")
    ap.add_argument("--json", default=str(JSON))
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--write", action="store_true", help="--markdown: put the blocks into the document")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.false_alarm or a.deep12 or a.planner or a.noise_runs or a.noise_deep12:
        prev = json.loads(Path(a.json).read_text()) if Path(a.json).exists() else {}
        J = {"what": "tools/audit_measurements.py: the measurements behind POP-3's headline claims (sonar-esy9); ours; the deep site at 12 km "
                     "(illustrative, assumed target strengths), simulator and chain on an NVIDIA L4", "tree": a.tree or prev.get("tree"),
             "false_alarm": prev.get("false_alarm", {}), "deep12": prev.get("deep12", {}), "depth_12km": prev.get("depth_12km", {}),
             "not_run": prev.get("not_run", []), "planner": prev.get("planner", {}), "false_alarm_runs": prev.get("false_alarm_runs", []),
             "deep12_timing": prev.get("deep12_timing", []), **({"noise_model": prev["noise_model"]} if prev.get("noise_model") else {}),
             **({"notes": prev["notes"]} if prev.get("notes") else {})}   # dated notes, appended by hand (D-349)
        if a.planner:
            J["planner"] = planner_depths()
        if a.false_alarm:
            J["false_alarm"], J["false_alarm_runs"] = reduce_false_alarm(a.false_alarm, a.fa_jobs or [None] * len(a.false_alarm), a.fa_flavors or None)
        if a.deep12_log:
            J["deep12_timing"] = deep12_timing(a.deep12_log, a.deep12_job, a.deep12_flavor)
        if a.deep12:
            J["deep12"], J["depth_12km"], J["not_run"] = reduce_deep12(a.deep12, a.deep12_job)
        if a.noise_runs or a.noise_deep12:
            nm = dict(J.get("noise_model") or {}, what="sonar-cl0q: the false alarms at the deep site, their cause by controlled replay, "
                                                      "and cfar.noise_model map (opt-in); ours, simulated; tree " + str(a.noise_tree))
            if a.noise_runs:
                nm["runs"] = reduce_noise_runs(a.noise_runs, a.noise_jobs, a.noise_flavors, a.noise_labels)
            if a.noise_deep12:
                d, _, nr = reduce_deep12(a.noise_deep12, a.noise_deep12_job)
                nm["deep12"], nm["deep12_not_run"] = d, nr
            J["noise_model"] = nm
        Path(a.json).write_text(json.dumps(J, indent=1, default=float) + "\n")
    J = json.loads(Path(a.json).read_text())
    if a.check:
        bad = check(J, DOC.read_text())
        print("the document holds every table" if not bad else f"not as generated: {', '.join(bad)}")
        return 1 if bad else 0
    if a.markdown:
        B = blocks(J)
        if a.write:
            text = DOC.read_text()
            for name, body in B.items():
                text = re.sub(re.escape(BEGIN.format(name)) + r"\n.*?\n" + re.escape(END.format(name)),
                              lambda _m, n=name, b=body: f"{BEGIN.format(n)}\n{b}\n{END.format(n)}", text, flags=re.S)
            DOC.write_text(text)
        else:
            for name, body in B.items():
                print(f"{BEGIN.format(name)}\n{body}\n{END.format(name)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
