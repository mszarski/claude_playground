#!/usr/bin/env python3
"""tools/live_chain_timing.py with every external program it starts timed: seconds and calls by program name.

    GPUSONAR_BELLHOP=<program> tools/sim_timing.py --scene popoto_12km --scene-pings 4 --sim-backend cuda --backend cuda --engine cpp

What it measures (ours, sonar-249n): the arguments go to tools/live_chain_timing.py unchanged (its TIMING lines: the
chain's seconds a ping); in addition every `subprocess.run` of the process (the simulator's Bellhop runs) is timed, and
one line `EXTERNAL {"wall_s": the whole run, "bellhop_program": GPUSONAR_BELLHOP, "programs": {name: {"s", "calls"}}}`
gives the seconds spent inside each program, so the simulation's Bellhop share can be told from the rest. It is how
docs/RESULTS.md "Bellhop programs: seconds per scene" was measured (Fortran Bellhop, bellhopcxx2d, bellhopcuda2d).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
_real = subprocess.run
ACC = {}


def _timed(*a, **k):
    t = time.perf_counter()
    try:
        return _real(*a, **k)
    finally:
        cmd = a[0] if a else k.get("args")
        name = os.path.basename(cmd[0] if isinstance(cmd, (list, tuple)) else str(cmd).split()[0])
        e = ACC.setdefault(name, [0.0, 0])
        e[0] += time.perf_counter() - t
        e[1] += 1


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "-h" in argv or "--help" in argv:
        print(__doc__)                     # then live_chain_timing's own usage (its arguments are taken as they are)
    subprocess.run = _timed
    import live_chain_timing
    t0 = time.perf_counter()
    rc = live_chain_timing.main(argv)
    print("EXTERNAL " + json.dumps({"wall_s": round(time.perf_counter() - t0, 2), "bellhop_program": os.environ.get("GPUSONAR_BELLHOP"),
                                    "programs": {k: {"s": round(v[0], 2), "calls": v[1]} for k, v in ACC.items()}}), flush=True)
    return rc or 0


if __name__ == "__main__":
    sys.exit(main())
