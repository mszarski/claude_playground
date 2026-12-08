#!/usr/bin/env python3
"""Simulate one ping of a small scene and save its 3-D view, as any simulation can (sonar-0wl2).

    PYTHONPATH=python python3 examples/save_scene_view.py [--out DIR] [--scenario NAME] [--three inline|cdn]

Writes DIR/<scenario>.html (one self-contained interactive page: the sea surface and the bed, the projector and the
hydrophones, the targets, the eigenrays coloured by path family with their bounces, the formed receive beams and a
"what you are looking at" panel; with `--three inline`, the default, three.js is embedded and the page works offline)
and DIR/<scenario>.scene.json (the sidecar: the scene trace and the explanation, kind `gpusonar.scene_view`, for other
viewers). It also checks the two things the API promises: the simulated records are bit for bit those of the same run
without the view, and the sidecar reads back. A few seconds on a CPU for the default scene (`sst_echo_level`, the
image tier; `fls_120k_thermocline` shows the refracted tier's curved rays, `flank_trial_100m` the own 2-D tracer).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))

from gpusonar.sim.simulator import run_scenario  # noqa: E402
from gpusonar.viz import load_scene_view, run_scenario_with_view  # noqa: E402

# One ping, no reverberation and no noise: a small, quick picture (the view is the same with them: rays and beams).
QUICK = {"pings": {"count": 1}, "reverberation": [], "receiver": {"ambient_noise": {"level_db": 0.0}}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="scene_view_out", help="output directory (default ./scene_view_out)")
    ap.add_argument("--scenario", default="sst_echo_level", help="a scenario under configs/scenarios")
    ap.add_argument("--three", default="inline", help="inline (embedded three.js, offline), cdn, or a local file")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{args.scenario}.html")
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_scenario_with_view(args.scenario, path, overrides=QUICK, three=args.three)
        plain = run_scenario(args.scenario, overrides=QUICK)
    info = result.scene_view
    same = all(np.array_equal(np.asarray(a.samples.array), np.asarray(b.samples.array))
               for a, b in zip(result.records, plain.records))
    doc = load_scene_view(info["sidecar"])
    print(f"page    {info['path']} ({info['bytes']:,} bytes; three.js {info['three']})")
    print(f"sidecar {info['sidecar']} ({info['sidecar_bytes']:,} bytes; {doc['kind']} v{doc['version']})")
    print(f"tier {info['tier']}: rays made by {info['rays_by']['text']}")
    print(f"{info['rays']} rays and {info['pairs']} two-way pairs drawn; records unchanged by the view: {same}")
    for line in doc["explain"]["text"]:
        print("  -", line)
    print(f"{time.perf_counter() - t0:.1f} s")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
