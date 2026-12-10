#!/usr/bin/env python3
"""Where a SAS scene's simulation time goes (sonar-43ov): the stage timers, the pairs that reach the echo kernel,
and the cost per (pair x pulse sample), for the point seabed and for `synthesis: convolution`.

Runs a few pings of a shipped scene (the first leg, optionally moved along the track) with
sim/stage_timer.py collecting, and prints, per bed method:
  - the stage table (setup, scene_evaluate, paths, beam_floor, echo_synthesis, fast_seabed, noise, ...);
  - scatterers in the scene, paths handed to the echo kernel per ping, channels, pulse samples per pair
    (T fs) and seconds per (path x channel x pulse sample), the kernel's cost constant;
  - for the convolution bed: bed points, points kept after the beam floor and shadows, pairs synthesised.

Usage:
  tools/sas_synth_cost.py --scene sas_minsas_speckle --pings 3 --start-x 4.0 [--backend host|cuda]
                          [--bed points,convolution] [--stub-points] [--json out.json]

`--stub-points` replaces the echo kernel by a counter (host stages and pair counts only, no samples).
`--density-scale f` multiplies every seafloor density (a thinner bed for a quick look).
`--compare` turns the receiver noise off and prints, per ping, each later method's record error energy (over the first
method's record energy, dB) and largest difference over the peak (sonar-lnnh: point bed against convolution bed).
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--scene", default="sas_minsas_speckle")
    ap.add_argument("--pings", type=int, default=3)
    ap.add_argument("--start-x", type=float, default=None, help="first ping's x (m); default: the scene's")
    ap.add_argument("--backend", choices=("host", "cuda"), default="host")
    ap.add_argument("--bed", default="points,convolution", help="comma list of seafloor synthesis methods")
    ap.add_argument("--stub-points", action="store_true", help="count the echo kernel's pairs, do not run it")
    ap.add_argument("--density-scale", type=float, default=1.0)
    ap.add_argument("--json", default=None)
    ap.add_argument("--compare", action="store_true",
                    help="receiver noise off; print each later bed method's record error against the first's, per ping")
    args = ap.parse_args(argv)

    import numpy as np
    from gpusonar import _gpusonar as core
    from gpusonar.config import load_scenario_config
    from gpusonar.sim import fast_seabed, simulator, stage_timer

    base = copy.deepcopy(load_scenario_config(args.scene, None, expand=False))
    if (base.get("platform") or {}).get("legs"):
        leg = dict(base["platform"]["legs"][0])
        leg["pings"] = int(args.pings)
        if args.start_x is not None:
            leg["start"] = [float(args.start_x)] + list(leg["start"][1:])
        base["platform"]["legs"] = [leg]
    else:                                   # a scene without legs (wreck_sas, minefield_sas, rail_objects): its ping count
        base.setdefault("pings", {})["count"] = int(args.pings)
    if args.compare:
        rcv = dict(base.get("receiver") or {})
        rcv.pop("ambient_noise", None)
        rcv["adc"] = False
        base["receiver"] = rcv
    kept_records = {}
    backend = core.Backend.Cuda if args.backend == "cuda" else core.Backend.Host
    results = {}
    orig = core.synthesize_into
    for method in [m.strip() for m in args.bed.split(",") if m.strip()]:
        cfg = copy.deepcopy(base)
        for item in cfg.get("scene", []):
            if item.get("type") == "seafloor":
                item["synthesis"] = method
                item["density"] = float(item["density"]) * args.density_scale
        calls = []

        def counted(record, q, p, amp, *a, **k):
            t = time.perf_counter()
            if not args.stub_points:
                orig(record, q, p, amp, *a, **k)
            s = record.samples
            calls.append({"paths": int(len(q)), "channels": int(s.n_channels),
                          "pulse_samples": float(record.transmit.waveform.duration * s.sample_rate),
                          "seconds": time.perf_counter() - t})
        simulator.core.synthesize_into = counted
        fast_stats = {}
        orig_add = fast_seabed.add_fast_beds

        def add_counted(*a, **k):
            k["stats"] = fast_stats
            return orig_add(*a, **k)
        fast_seabed.add_fast_beds = add_counted
        try:
            t0 = time.perf_counter()
            with stage_timer.collect() as tc:
                res = simulator.run_scenario(cfg, backend=backend)
            wall = time.perf_counter() - t0
        finally:
            simulator.core.synthesize_into = orig
            fast_seabed.add_fast_beds = orig_add
        timings = tc.as_dict()
        work = sum(c["paths"] * c["channels"] * c["pulse_samples"] for c in calls)
        ksec = sum(c["seconds"] for c in calls)
        out = {"scene": args.scene, "bed": method, "backend": args.backend, "pings": len(res.records), "wall_s": wall,
               "scatterers_in_point_list": int(len(res.scene)) if hasattr(res, "scene") else None,
               "kernel_calls": calls, "kernel_sample_updates": work, "kernel_s": ksec,
               "kernel_ns_per_sample_update": (1e9 * ksec / work) if work and not args.stub_points else None,
               "fast_bed": fast_stats, "summary": stage_timer.summarise(timings)}
        results[method] = out
        if args.compare:
            kept_records[method] = [np.array(r.samples.array) for r in res.records]
            first = next(iter(kept_records))
            if method != first:
                errs = []
                for a, b in zip(kept_records[first], kept_records[method]):
                    e = float(np.sum(np.abs(a.astype(complex) - b.astype(complex)) ** 2))
                    errs.append((10.0 * np.log10(e / float(np.sum(np.abs(a.astype(complex)) ** 2))) if e > 0 else -np.inf,
                                 float(np.max(np.abs(a.astype(complex) - b.astype(complex)))) / float(np.max(np.abs(a)))))
                out["record_error_vs_" + first] = [{"error_energy_db": d, "max_diff_over_peak": m} for d, m in errs]
                print(f"COMPARE {args.scene} {method} vs {first}: per ping error energy (dB) "
                      + ", ".join(f"{d:.1f}" for d, _ in errs) + "; max |diff| / peak " + ", ".join(f"{m:.3g}" for _, m in errs))
        print(f"== {args.scene}, seabed synthesis: {method}, backend {args.backend}, {len(res.records)} pings, "
              f"wall {wall:.1f} s")
        print(stage_timer.table(timings))
        if calls:
            c = calls[-1]
            print(f"echo kernel, last ping: {c['paths']} paths x {c['channels']} channels x {c['pulse_samples']:.0f} "
                  f"pulse samples = {c['paths'] * c['channels'] * c['pulse_samples']:.3e} sample-updates in {c['seconds']:.3f} s"
                  + ("" if args.stub_points or not work else f"; {1e9 * ksec / work:.2f} ns per sample-update over the run"))
        if fast_stats:
            print("fast bed (sum over pings): " + ", ".join(f"{k} {v}" for k, v in fast_stats.items()))
        sys.stdout.flush()
        del res
        _ = np  # noqa
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
