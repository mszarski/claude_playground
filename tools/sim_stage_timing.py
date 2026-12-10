#!/usr/bin/env python3
"""Where the simulator spends a ping's wall time, stage by stage (sonar-0kor; sim/stage_timer.py).

    tools/sim_stage_timing.py --scene flank_12km_3row --pings 2 --sim-backend cuda --json out.json
    tools/sim_stage_timing.py --scene flank_12km_3row --pings 2 --set sonar=flank_long_range_3x40
    tools/sim_stage_timing.py --scene fls_120k_transit --pings 3 --sim-backend host --check-off

Simulates `configs/scenarios/NAME.yaml` (its own seed; `--pings` pings; the eigenray scenes need GPUSONAR_BELLHOP)
with the stage timers on (GPUSONAR_SIM_TIMINGS) and prints a table: for each stage of `simulate_ping` the first
ping's seconds and the median of the later pings, with their share of the ping's wall time (the stages partition it
exactly), then the nested detail (the Bellhop program and the arrivals reader, the eigenray lookup, the
reverberation's power setup, draws, C++/CUDA sum and finish, the synthesis call), each a split of the stage it falls
in, and the run's own laps (configuration and provider, scene, the pings, writing). The stages run one after
another on the calling thread; inside a stage OpenMP threads, parallel_normal's threads or the device work while it
waits, so no two stages overlap and a stage's seconds include that work.

`--sim-backend` host, cuda or metal (metal: written to the same interface, not run on Apple hardware here).
`--engine` cpp or numpy (default: sim/engine.py's). `--set KEY=VALUE` changes the scene (dotted key, YAML value; an integer part indexes a list, e.g.
`--set scene.0.synthesis=convolution`;
tools/doppler_tone_eval.py --set). `--json FILE` writes the timings, the per-ping record digests and the run's
settings. `--digest` prints a SHA-256 of each record's samples (to compare two trees' records bit for bit).
`--check-off` simulates again with the timers off and says whether the records are bit for bit the same.
`--leg-pings N` keeps a track scene's first leg, cut to N pings (SAS scenes: `--pings` does not cut a track).
`--synth-kernel rows|ordered|fixed|lanes` picks the CUDA echo kernel's Stage B (sonar-7n1z; GPUSONAR_SYNTH_KERNEL).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))


def apply_sets(cfg: dict, sets) -> dict:
    """KEY=VALUE pairs into the scenario (dotted KEY, VALUE read as YAML), as tools/doppler_tone_eval.py --set."""
    import yaml
    for item in sets or []:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"--set {item!r}: KEY=VALUE")
        *path, last = key.split(".")
        node = cfg
        for k in path:
            # A list (e.g. `scene`) is indexed by an integer key: --set scene.0.synthesis=convolution (sonar-lnnh).
            node = node[int(k)] if isinstance(node, list) else node.setdefault(k, {})
        if isinstance(node, list):
            node[int(last)] = yaml.safe_load(value)
        else:
            node[last] = yaml.safe_load(value)
    return cfg


def digest(record) -> str:
    import numpy as np
    a = np.ascontiguousarray(record.samples.array)
    return hashlib.sha256(a.tobytes()).hexdigest()


def simulate(cfg: dict, backend: str, engine: str | None, timed: bool):
    from gpusonar import core
    from gpusonar.sim.simulator import run_scenario
    be = {"host": core.Backend.Host, "cuda": core.Backend.Cuda, "metal": getattr(core.Backend, "Metal", None)}[backend]
    if be is None:
        raise SystemExit("this build has no Metal backend")
    old = os.environ.get("GPUSONAR_SIM_TIMINGS")
    os.environ["GPUSONAR_SIM_TIMINGS"] = "1" if timed else "0"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t = time.perf_counter()
            res = run_scenario(copy.deepcopy(cfg), backend=be, engine=engine)
            wall = time.perf_counter() - t
    finally:
        if old is None:
            os.environ.pop("GPUSONAR_SIM_TIMINGS", None)
        else:
            os.environ["GPUSONAR_SIM_TIMINGS"] = old
    return res, wall


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True, help="configs/scenarios/NAME.yaml")
    ap.add_argument("--pings", type=int, default=2, help="pings simulated (default 2)")
    ap.add_argument("--sim-backend", choices=["host", "cuda", "metal"], default="host", help="the simulator's backend")
    ap.add_argument("--engine", choices=["cpp", "numpy"], help="the simulator's engine (default: sim/engine.py's)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="change the scene (dotted key, YAML value)")
    ap.add_argument("--json", help="write timings, digests and settings to this file")
    ap.add_argument("--digest", action="store_true", help="print a SHA-256 of each record's samples")
    ap.add_argument("--check-off", action="store_true", help="simulate again with the timers off and compare the records")
    ap.add_argument("--leg-pings", type=int, help="a scene with platform legs (SAS tracks): keep the first leg only, cut "
                    "to this many pings (--pings does not cut a track)")
    ap.add_argument("--synth-kernel", choices=["rows", "ordered", "fixed", "lanes"],
                    help="the CUDA echo kernel's Stage B (sonar-7n1z): rows (the default), ordered (one pair at a "
                    "time, the kernel of before), fixed (fixed-point sums) or lanes (a partial tile per warp); sets "
                    "GPUSONAR_SYNTH_KERNEL")
    args = ap.parse_args(argv)
    if args.synth_kernel:
        os.environ["GPUSONAR_SYNTH_KERNEL"] = args.synth_kernel
    from gpusonar.config import load_scenario_config
    from gpusonar.sim import stage_timer
    cfg = apply_sets(load_scenario_config(args.scene, expand=False), args.set)
    cfg["pings"] = dict(cfg.get("pings", {}), count=int(args.pings))
    if args.leg_pings is not None:
        legs = (cfg.get("platform") or {}).get("legs")
        if not legs:
            raise SystemExit(f"--leg-pings: {args.scene} has no platform legs")
        cfg["platform"]["legs"] = [dict(legs[0], pings=int(args.leg_pings))]
    res, wall = simulate(cfg, args.sim_backend, args.engine, timed=True)
    timings = res.timings
    digests = [digest(r) for r in res.records]
    print(f"scene {args.scene}  pings {args.pings}  backend {args.sim_backend}  engine {args.engine or 'default'}  "
          f"set {args.set}  channels {res.records[0].samples.n_channels}  samples {res.records[0].samples.n_samples}  "
          f"run_scenario wall {wall:.3f} s")
    print(stage_timer.table(timings))
    sums = [sum(p["stages"].values()) for p in timings["pings"]]
    print("ping wall s: " + ", ".join(f"{p['wall_s']:.3f}" for p in timings["pings"])
          + "  (sum of stages: " + ", ".join(f"{x:.3f}" for x in sums) + ")")
    if args.digest:
        for i, d in enumerate(digests):
            print(f"DIGEST {i} {d}")
    out = {"scene": args.scene, "pings": args.pings, "sim_backend": args.sim_backend, "engine": args.engine, "set": args.set,
           "channels": int(res.records[0].samples.n_channels), "n_samples": int(res.records[0].samples.n_samples),
           "run_scenario_wall_s": round(wall, 4), "timings": timings, "summary": stage_timer.summarise(timings),
           "digests": digests}
    if args.check_off:
        import numpy as np
        res_off, wall_off = simulate(cfg, args.sim_backend, args.engine, timed=False)
        same = [digest(r) == d for r, d in zip(res_off.records, digests)]
        worst = max(float(np.max(np.abs(np.asarray(a.samples.array) - np.asarray(b.samples.array))) /
                        max(float(np.max(np.abs(np.asarray(b.samples.array)))), 1e-300))
                    for a, b in zip(res_off.records, res.records))
        print(f"CHECK_OFF records bit for bit: {all(same)} ({same}); largest |difference| / peak {worst:.3g}; "
              f"run_scenario wall with timers off {wall_off:.3f} s")
        out.update(check_off={"bit_for_bit": all(same), "per_ping": same, "max_rel_diff": worst, "wall_s": round(wall_off, 4)})
    print("STAGE_TIMING " + json.dumps({k: out[k] for k in ("scene", "pings", "sim_backend", "set", "run_scenario_wall_s")}
                                       | {"summary": out["summary"], "run": timings.get("run"), "run_detail": timings.get("run_detail")}))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
