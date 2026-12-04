#!/usr/bin/env python3
"""The echo kernel's HFM re-seed interval (sonar-td8u; default 8 on host and CUDA, 4 on Metal): time a ping, record difference and chain results.

    tools/hfm_reseed_study.py --scene popoto_12km_3row --pings 4 --sim-backend cuda --intervals 4 default 16 --chain --json out.json
    tools/hfm_reseed_study.py --scene popoto_12km --pings 2 --sim-backend host --intervals 4 default

For each interval the scene (`configs/scenarios/NAME.yaml`, its own seed, `--pings` pings; the eigenray scenes need
GPUSONAR_BELLHOP) is simulated with `synthesis.hfm_reseed_interval` set and the stage timers on. `--intervals` takes
1, 2, 4, 8, 16 and `default` (the key left out: the backend's own, 8 on host and CUDA, 4 on Metal since the owner's
decision of 2026-12-04; printed with the value it resolves to). The reference is always interval 4 given explicitly,
the records every backend made before that decision. Printed per interval: the median seconds of the later pings (the
first holds the Bellhop run), the synthesis call's seconds (`echo_synthesis.synthesize_into`), and each ping's
difference from the interval-4 records: the largest |x - x4| over the largest |x4| of that ping, and the rms of x - x4
over the rms of x4. `--repeat-default` simulates interval 4 a second time ("4_repeat"): on CUDA that is the kernel's
own run-to-run rounding (atomic adds), the floor any other difference is read against; on the host it must be 0.
`--set KEY=VALUE` changes the scene (dotted key, YAML value; as tools/sim_stage_timing.py), e.g. an HFM pulse on a
sonar that ships another.

`--chain` runs the records of every interval through the C++ chain with the deployment file of the scene's row count
and scores the ship as tools/popoto_12km_study.py `measure` does (the same function, given these records): pings
detected, SNR over the local background, detections, the ping a track is confirmed, the track's kind and speed error.
Popoto 12 km scenes only (popoto_12km, popoto_12km_2row, popoto_12km_3row, popoto_12km_deep; on the deep scene the
scored mover is the scene's first, `closing`). `--json FILE` writes everything.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))


def _study():
    spec = importlib.util.spec_from_file_location("popoto_12km_study", ROOT / "tools" / "popoto_12km_study.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _digest(a) -> str:
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def differences(records, reference) -> list[dict]:
    """Per ping: largest |x - x4| / largest |x4|, and rms(x - x4) / rms(x4), of the samples as stored."""
    import numpy as np
    out = []
    for r, r0 in zip(records, reference):
        x = np.asarray(r.samples.array).astype(np.complex128 if np.iscomplexobj(r.samples.array) else np.float64)
        y = np.asarray(r0.samples.array).astype(x.dtype)
        d = x - y
        peak, rms = float(np.max(np.abs(y))), float(np.sqrt(np.mean(np.abs(y) ** 2)))
        out.append({"max_over_peak": float(np.max(np.abs(d))) / peak if peak > 0 else 0.0,
                    "rms_over_rms": float(np.sqrt(np.mean(np.abs(d) ** 2))) / rms if rms > 0 else 0.0})
    return out


def simulate(cfg: dict, interval: int | None, backend: str):
    """Records, per-ping wall seconds and per-ping synthesis seconds with `synthesis.hfm_reseed_interval` = interval."""
    from gpusonar import core
    from gpusonar.sim import run_scenario
    cfg = copy.deepcopy(cfg)
    if interval is not None:
        cfg.setdefault("synthesis", {})["hfm_reseed_interval"] = int(interval)
    else:
        (cfg.get("synthesis") or {}).pop("hfm_reseed_interval", None)
    os.environ["GPUSONAR_SIM_TIMINGS"] = "1"
    be = {"host": core.Backend.Host, "cuda": core.Backend.Cuda, "metal": core.Backend.Metal}[backend]
    t0 = time.time()
    res = run_scenario(cfg, backend=be)
    wall = time.time() - t0
    t = res.timings or {}
    pings = t.get("pings") or []
    ping_s = [float(p.get("wall_s", 0.0)) for p in pings]
    synth_s = [float((p.get("detail") or {}).get("echo_synthesis.synthesize_into", 0.0)) for p in pings]
    return res.records, ping_s, synth_s, wall


def _median(v):
    import numpy as np
    return float(np.median(v)) if len(v) else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--pings", type=int, default=2)
    ap.add_argument("--sim-backend", choices=("host", "cuda", "metal"), default="host")
    ap.add_argument("--intervals", nargs="+", default=["4", "default", "16"], help="1, 2, 4, 8, 16 or default")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="change the scene (dotted key, YAML value)")
    ap.add_argument("--repeat-default", action="store_true", help="simulate interval 4 twice (run-to-run floor)")
    ap.add_argument("--chain", action="store_true", help="the records through the chain (Popoto 12 km scenes)")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    warnings.simplefilter("ignore")

    from gpusonar.config import load_scenario_config
    from gpusonar import core
    sys.path.insert(0, str(ROOT / "tools"))
    from sim_stage_timing import apply_sets
    cfg = apply_sets(load_scenario_config(args.scene, expand=False), args.set)
    cfg["pings"] = dict(cfg.get("pings") or {}, count=args.pings)
    be = {"host": core.Backend.Host, "cuda": core.Backend.Cuda, "metal": core.Backend.Metal}[args.sim_backend]
    used_default = int(core.synth_hfm_reseed_default(be))
    runs = {}
    order = ["4"] + [str(i) for i in args.intervals if str(i) != "4"]
    if args.repeat_default:
        order.insert(1, "4_repeat")
    for key in order:
        interval = None if key == "default" else 4 if key == "4_repeat" else int(key)   # 4: given explicitly
        records, ping_s, synth_s, wall = simulate(cfg, interval, args.sim_backend)
        runs[key] = {"records": records, "ping_s": ping_s, "synth_s": synth_s, "wall_s": wall}
        later = ping_s[1:] or ping_s
        later_synth = synth_s[1:] or synth_s
        if key == "default":
            runs[key]["resolves_to"] = used_default
        print(f"RESEED {args.scene} {args.sim_backend} interval {key}{f' (= {used_default})' if key == 'default' else ''}: later ping {_median(later):.2f} s "
              f"(synthesis call {_median(later_synth):.2f} s); pings {[round(s, 2) for s in ping_s]}; "
              f"digests {[_digest(r.samples.array)[:16] for r in records]}", flush=True)
    ref = runs["4"]["records"]
    summary = {"scene": args.scene, "pings": args.pings, "sim_backend": args.sim_backend, "set": args.set,
               "default_resolves_to": used_default, "intervals": {}}
    for key, run in runs.items():
        diff = differences(run["records"], ref)
        later, later_synth = run["ping_s"][1:] or run["ping_s"], run["synth_s"][1:] or run["synth_s"]
        summary["intervals"][str(key)] = {
            "ping_s": run["ping_s"], "synthesis_s": run["synth_s"], "later_ping_median_s": _median(later),
            "later_synthesis_median_s": _median(later_synth), "wall_s": run["wall_s"],
            "digests": [_digest(r.samples.array) for r in run["records"]], "difference_from_4": diff,
            "max_over_peak": max(d["max_over_peak"] for d in diff), "rms_over_rms": max(d["rms_over_rms"] for d in diff)}
        print(f"RESEED_DIFF {args.scene} {args.sim_backend} interval {key}: max |x - x4| / peak "
              f"{summary['intervals'][str(key)]['max_over_peak']:.3e}, rms ratio {summary['intervals'][str(key)]['rms_over_rms']:.3e}",
              flush=True)
    if args.chain:
        study = _study()
        rows = {"popoto_12km": 1, "popoto_12km_2row": 2, "popoto_12km_3row": 3, "popoto_12km_deep": 3}[args.scene]
        study.SIM_BACKEND = args.sim_backend
        summary["chain"] = {}
        scored = [copy.deepcopy(cfg)]
        if args.scene == "popoto_12km_deep":
            # No bottom at the deep site: the chain is told no water depth (study.water_depth reads bottom_z None). Each
            # of the scene's two movers is scored in turn (measure scores the scene's first item).
            scored[0].setdefault("propagation", {})["bottom_z"] = None
            other = copy.deepcopy(scored[0])
            other["scene"] = [other["scene"][1], other["scene"][0]] + other["scene"][2:]
            scored.append(other)
        for key, run in runs.items():
            # measure() simulates with run_scenario; hand it these records instead (the same scene, the same seeds).
            study.run_scenario = lambda _cfg, backend=None, _r=run["records"]: type("R", (), {"records": _r})()
            ms = []
            for c in scored:
                m = study.measure(copy.deepcopy(c), rows)
                ms.append(m)
                label = c["scene"][0].get("label", "target")
                print(f"RESEED_CHAIN {args.scene} interval {key} [{label}]: pings detected {m['pings_detected']}/{m['pings']}, "
                      f"SNR {[None if r['snr_db'] is None else round(r['snr_db'], 4) for r in m['per_ping']]} dB, "
                      f"detections {[r['detections'] for r in m['per_ping']]}, depth {[r.get('depth_m') for r in m['per_ping']]}, "
                      f"track confirmed at ping {m['track_confirmed_at_ping']}, track {m.get('track')}, "
                      f"track kinds {m['track_kinds']}", flush=True)
            summary["chain"][str(key)] = ms[0] if len(ms) == 1 else ms
    if args.json:
        args.json.write_text(json.dumps(summary, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
