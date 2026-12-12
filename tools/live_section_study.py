"""D-420. Compare identical recorded pings with chain.environment off and auto.

One synthetic ping per scene unless --all-pings is set. Errors are distances
to scene centres, not outline errors. A miss is never counted as zero error.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from gpusonar.config import load_scenario_config, load_yaml  # noqa: E402
from gpusonar.live import LiveChain  # noqa: E402
from gpusonar.recon.fls import array_frame  # noqa: E402
from gpusonar.sim import run_scenario  # noqa: E402
from gallery import object_outline, outline_distance, scene_truth  # noqa: E402


def deployments():
    return {cfg["source"]["sonar"]: path.stem
            for path in sorted((ROOT / "configs/deploy").glob("*.yaml"))
            if (cfg := load_yaml(path)).get("source", {}).get("sonar") and "chain" in cfg}


def candidates():
    keys = {"profile_by_range", "ocean_3d", "front", "internal_waves", "bathymetry",
            "bottom_slope", "geoacoustics_by_range", "ssp_range"}
    for path in sorted((ROOT / "configs/scenarios").glob("*.yaml")):
        cfg = load_scenario_config(path.stem)
        if not cfg["sonar"].startswith(("flank", "fls")) or "passive" in path.stem:
            continue
        prop = cfg.get("propagation") or {}
        if any(keys.intersection(obj) for obj in (cfg, cfg["environment"], prop, prop.get("environment") or {})):
            yield path.stem


def score(report, record, truth, time, gate, *, diagnostic_gate=None):
    """Use the recorded fan axes, with at most one detection per scene item."""
    origin, forward, across, _ = array_frame(record)
    det = report["detections"]
    centres = np.array([pos + time * vel for pos, vel in truth.values()])
    labels = list(truth)
    errors = np.empty((len(det), len(labels)))
    if det and truth:
        theta = np.radians([d["bearing_deg"] for d in det])[:, None]
        dirs = np.cos(theta) * forward + np.sin(theta) * across
        dirs = dirs[:, :2] / np.maximum(1.e-12, np.linalg.norm(dirs[:, :2], axis=1)[:, None])
        xy = origin[:2] + np.array([d["range_m"] for d in det])[:, None] * dirs
        errors = np.linalg.norm(xy[:, None, :] - centres[None, :, :2], axis=2)

    def assign(radius):
        matches = {}
        cost = np.where(errors <= radius, errors, radius * (1 + len(det)))
        for i, j in zip(*linear_sum_assignment(cost)):
            if errors[i, j] <= radius:
                z = det[i].get("depth_m")
                matches[labels[j]] = dict(xy_m=float(errors[i, j]),
                                          depth_m=None if z is None else abs(float(z - centres[j, 2])))
        return matches

    matches = assign(gate)
    result = dict(detections=len(det), missed=sorted(set(truth) - matches.keys()), matches=matches,
                  range_mapping=sorted({d.get("range_mapping", "off") for d in det}),
                  checks=sorted({d.get("environment_check", "none") for d in det}))
    # A nearest return can be clutter or shared between labels. Keep this
    # diagnostic independent of the one-to-one assignments at either radius.
    result["nearest_error"] = {}
    for j, label in enumerate(labels):
        result["nearest_error"][label] = None
        if not det:
            continue
        i = int(errors[:, j].argmin())
        target = centres[j, :2] - origin[:2]
        distance = np.linalg.norm(target)
        delta = xy[i] - centres[j, :2]
        actual = np.linalg.norm(xy[i] - origin[:2])
        outline_m, _ = outline_distance(xy[i], object_outline(truth[label], time))
        parts = dict(outline_m=outline_m, xy_m=float(errors[i, j]), range_bias_m=float(actual - distance),
                     along_m=None, cross_m=None, bearing_error_deg=None)
        if distance > 0:
            unit = target / distance
            along = float(unit @ delta)
            cross = float(unit[0] * delta[1] - unit[1] * delta[0])
            parts.update(along_m=along, cross_m=cross)
            if actual > 0:
                parts["bearing_error_deg"] = float(np.degrees(np.arctan2(cross, distance + along)))
        result["nearest_error"][label] = parts
    if diagnostic_gate is not None:
        nearest = {key: float(errors[:, j].min()) if det else None for j, key in enumerate(labels)}
        result["diagnostic"] = dict(gate_m=diagnostic_gate, matches=assign(diagnostic_gate), nearest_xy_m=nearest)
    return result


def compare(name, args, deploys):
    cfg = load_scenario_config(name)
    sonar = cfg["sonar"]
    deploy = deploys.get(sonar, sonar.removesuffix("_cross").removesuffix("_clocks"))
    if not (ROOT / f"configs/deploy/{deploy}.yaml").is_file():
        if not sonar.startswith("flank"):
            raise ValueError(f"no deployment for {sonar}")
        deploy = "flank_vehicle"
    chain = load_yaml(ROOT / f"configs/deploy/{deploy}.yaml")["chain"]
    overrides = {}  # Exercise the simulator default and respect explicit opt-outs.
    if not args.all_pings:
        overrides["pings"] = {"count": 1}
    if args.no_reverb:
        overrides["reverberation"] = []
    sim = run_scenario(name, overrides=overrides)
    missing = [i for i, rec in enumerate(sim.records, 1) if rec.environment.section.empty()]
    if not sim.records or missing:
        return dict(scene=name, status="no section", missing_pings=missing, pings=len(sim.records))
    truth = scene_truth(sim.config)
    if not truth:
        raise ValueError("no labelled centres")
    gate = 60. if sonar.startswith("flank") else 10.
    diagnostic_gate = args.flank_diagnostic_gate_m if sonar.startswith("flank") else None
    row = dict(scene=name, deployment=deploy, gate_m=gate, status="measured")
    for mode in ("off", "auto"):
        with LiveChain(dict(chain, engine=args.engine, backend=args.backend, environment={"mode": mode})) as live:
            reports = live.run([rec.copy() for rec in sim.records])
        row[mode] = [score(rep, rec, truth, float(t), gate, diagnostic_gate=diagnostic_gate)
                     for rep, rec, t in zip(reports, sim.records, sim.times, strict=True)]
    row["flat_no_bed_pings"] = [i for i, ping in enumerate(row["auto"], 1)
                                if "flat_no_bed" in ping["range_mapping"]]
    diffs = [a["matches"][k]["xy_m"] - b["matches"][k]["xy_m"]
             for b, a in zip(row["off"], row["auto"]) for k in a["matches"].keys() & b["matches"].keys()]
    row["worst_xy_change_m"] = max(diffs, default=None)
    row["lost"] = sum(len(set(a["missed"]) - set(b["missed"])) for b, a in zip(row["off"], row["auto"]))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scenes", nargs="*")
    ap.add_argument("--backend", choices=["host", "cuda"], default="host")
    ap.add_argument("--engine", choices=["cpp", "python"], default="cpp")
    ap.add_argument("--all-pings", action="store_true")
    ap.add_argument("--no-reverb", action="store_true")
    ap.add_argument("--flank-diagnostic-gate-m", type=float,
                    help="Also score Flank detections at a wider radius, preserving the primary 60 m score.")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    radius = args.flank_diagnostic_gate_m
    if radius is not None and (not np.isfinite(radius) or radius <= 60):
        ap.error("--flank-diagnostic-gate-m must be finite and greater than 60")
    rows = []
    deploys = deployments()
    for name in args.scenes or candidates():
        try:
            row = compare(name, args, deploys)
        except Exception as exc:
            row = dict(scene=name, status="error", reason=str(exc))
        print(json.dumps(row), flush=True)
        rows.append(row)
        rows.sort(key=lambda r: (r["status"] == "error", r.get("lost", 0),
                                 r.get("worst_xy_change_m") if r.get("worst_xy_change_m") is not None else -np.inf),
                  reverse=True)
        args.out.write_text(json.dumps({"options": vars(args), "results": rows}, default=str, indent=2, allow_nan=False) + "\n")
    return int(any(r["status"] == "error" for r in rows))


if __name__ == "__main__":
    sys.exit(main())
