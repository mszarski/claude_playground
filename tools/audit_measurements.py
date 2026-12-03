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


def reduce_false_alarm(paths, jobs) -> dict:
    out = {}
    for path, job in zip(paths, jobs):
        for build, r in json.loads(Path(path).read_text()).items():
            snr = [d["snr_db"] for d in r["detections"] if d.get("snr_db") is not None]
            out[build] = {k: r[k] for k in ("scene", "sonar", "set", "pings", "asked", "batches", "batch", "seeds", "backend", "budget", "window_m",
                                            "channels", "thresholds_db", "found", "per_ping", "rate_95", "rate_upper_95_one_sided", "found_floor_0db",
                                            "per_ping_floor_0db", "rate_95_floor_0db", "rate_upper_95_one_sided_floor_0db", "pings_by_count",
                                            "seconds", "stopped_early")}
            if "record_span_m" not in r:            # written before the tool reported the scene's window: it gave the record's span
                out[build]["record_span_m"] = r["window_m"]
                out[build]["window_m"] = scene_window(r["scene"])
            else:
                out[build]["record_span_m"] = r["record_span_m"]
            out[build].update(job=job, chain_cfar=r["chain"].get("cfar"), chain_bearings_deg=r["chain"].get("bearings_deg"),
                              strongest_floor_0db_snr_db=max(snr) if snr else None,
                              reported_detections=[{k: d[k] for k in ("ping", "seed", "range_m", "bearing_deg", "snr_db")} for d in r["detections"] if d.get("reported")])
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
    L = ["| Build | Sea state | Target-free pings (asked) | Window (m) | False detections, as deployed (9 dB floor) | Rate | 95 % interval (two-sided) | 95 % upper bound (one-sided) | Detector's own (0 dB floor) | Its 95 % upper bound | Thresholds (dB) | Seeds | Job |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for b, r in J["false_alarm"].items():
        L.append(f"| `{b}` | {SEA_STATE.get(b, '-')} | {r['pings']} ({r['asked']}{', stopped early' if r['stopped_early'] else ''}) | "
                 f"{r['window_m'][0]:.0f} to {r['window_m'][1]:.0f} | {r['found']} | {r['per_ping']:.2e} | {r['rate_95'][0]:.2e} to {r['rate_95'][1]:.2e} | "
                 f"{r['rate_upper_95_one_sided']:.2e} | {r['found_floor_0db']} | {r['rate_upper_95_one_sided_floor_0db']:.2e} | "
                 f"{', '.join(f'{t:.2f}' for t in r['thresholds_db'])} | {r['seeds'][0]} to {r['seeds'][1]} | `{r['job']}` |")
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


def blocks(J: dict) -> dict:
    return {"false_alarm": table_false_alarm(J),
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
    ap.add_argument("--tree")
    ap.add_argument("--planner", action="store_true", help="also compute the planner's own depths at the measured site (about a minute)")
    ap.add_argument("--json", default=str(JSON))
    ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--write", action="store_true", help="--markdown: put the blocks into the document")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.false_alarm or a.deep12 or a.planner:
        prev = json.loads(Path(a.json).read_text()) if Path(a.json).exists() else {}
        J = {"what": "tools/audit_measurements.py: the measurements behind POP-3's headline claims (sonar-esy9); ours; the deep site at 12 km "
                     "(illustrative, assumed target strengths), simulator and chain on an NVIDIA L4", "tree": a.tree or prev.get("tree"),
             "false_alarm": prev.get("false_alarm", {}), "deep12": prev.get("deep12", {}), "depth_12km": prev.get("depth_12km", {}),
             "not_run": prev.get("not_run", []), "planner": prev.get("planner", {})}
        if a.planner:
            J["planner"] = planner_depths()
        if a.false_alarm:
            J["false_alarm"].update(reduce_false_alarm(a.false_alarm, a.fa_jobs or [None] * len(a.false_alarm)))
        if a.deep12:
            J["deep12"], J["depth_12km"], J["not_run"] = reduce_deep12(a.deep12, a.deep12_job)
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
