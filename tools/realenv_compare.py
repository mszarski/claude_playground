#!/usr/bin/env python3
"""Base against realistic-environment twin (sonar-umqd): run a scenario and its `<base>_realenv` twin and print one JSON
line each: run time, record energy per ping (dB), the record's sound speed, the eigenrays from the transmitter (or, for a
one-way source, the array) to the first target or source (count within 30 dB of the strongest, first arrival, spread,
strongest and summed level), and for a transmitting long-range scene the beamformed output SNR of
tests/python/test_long_range.py. Ours; nothing is written.

    PYTHONPATH=python python3 tools/realenv_compare.py flank_trial_1000m_realenv           # base and twin, every ping
    PYTHONPATH=python python3 tools/realenv_compare.py fls_120k_transit_realenv --pings 1 --backend cuda
    PYTHONPATH=python python3 tools/realenv_compare.py --all --pings 1                     # the nine twins
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def output_snr_db(record, target, bearings_deg=(-1.0, 0.0, 1.0)):
    """tests/python/test_long_range.py's measure: beamform at the target's bearing; peak in the echo's window over the
    mean power elsewhere on the same beam."""
    import numpy as np
    from gpusonar import flank
    bm = flank.farfield_beamform(record, np.radians(bearings_deg)).valid()
    row = np.abs(bm.data[1])
    tx = np.array(record.tx_position())
    centre = record.rx_positions().mean(axis=0)
    tau = (np.linalg.norm(target - tx) + np.linalg.norm(target - centre)) / record.environment.sound_speed
    fs = 1.0 / (bm.times[1] - bm.times[0])
    i = int(round((tau - bm.times[0]) * fs))
    peak = row[max(i - 5, 0):i + int(0.06 * fs)].max()
    quiet = np.r_[0:max(i - int(0.2 * fs), 1), min(i + int(0.25 * fs), len(row) - 1):len(row)]
    return float(10 * np.log10(peak ** 2 / np.mean(row[quiet] ** 2)))


def measure(name: str, pings: int | None = None, backend: str = "host") -> dict:
    import numpy as np
    from gpusonar import _gpusonar as core
    from gpusonar.config import load_scenario_config
    from gpusonar.sim import run_scenario
    from gpusonar.sim.propagation import make_provider
    ov = {"pings": {"count": int(pings)}} if pings else None
    cfg = load_scenario_config(name, ov)
    be = core.Backend.Cuda if backend == "cuda" or (backend == "auto" and core.cuda_available()) else core.Backend.Host
    out = {"name": name, "tier": cfg.get("fidelity", "free_field"), "backend": str(be)}
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = run_scenario(cfg, backend=be)
    out["seconds"] = round(time.time() - t0, 1)
    out["pings"] = len(r.records)
    out["energy_db"] = [round(10 * np.log10(float(np.sum(np.abs(np.asarray(x.samples.array)) ** 2)) + 1e-300), 2) for x in r.records]
    rec = r.records[0]
    out["c_record"] = round(float(rec.environment.sound_speed), 2)
    one_way = bool(cfg.get("sources"))
    src = np.asarray(rec.rx_positions(), dtype=float).mean(axis=0) if one_way else np.asarray(rec.tx_position(), dtype=float)
    tgt = (np.asarray(cfg["sources"][0]["origin"], dtype=float) if one_way
           else (np.asarray(r.scene.positions[0], dtype=float) if len(r.scene.positions) else None))
    if tgt is not None:
        prov = make_provider(out["tier"], cfg["environment"]["sound_speed"], cfg.get("propagation"))
        es = prov.eigenrays(src, tgt[None, :])
        d, a = np.asarray(es.delay)[0], np.abs(np.asarray(es.amplitude)[0])
        ok = np.isfinite(d) & (a > 0)
        d, a = d[ok], a[ok]
        if len(a):
            adb = 20 * np.log10(a)
            keep = adb > adb.max() - 30.0
            o = np.argsort(d[keep])
            out["arrivals"] = {"to": [round(float(v), 1) for v in tgt], "n_within_30db": int(keep.sum()),
                               "first_ms": round(1e3 * float(d[keep][o][0]), 3),
                               "spread_ms": round(1e3 * float(np.ptp(d[keep])), 3),
                               "strongest_db": round(float(adb.max()), 2),
                               "sum_db": round(float(10 * np.log10(np.sum(a ** 2))), 2),
                               "first12": [[round(1e3 * float(x), 3), round(float(y), 1)] for x, y in zip(d[keep][o], adb[keep][o])][:12]}
    if (not one_way and str(cfg.get("sonar", "")).startswith("flank") and len(r.scene.positions)
            and (cfg.get("pings") or {}).get("transmit", True)):
        out["output_snr_db"] = round(output_snr_db(rec, np.asarray(r.scene.positions[0], dtype=float)), 2)
    return out


def twins() -> list:
    return sorted(p.stem for p in (ROOT / "configs" / "scenarios").glob("*_realenv.yaml"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("twins", nargs="*", help="twin names (`<base>_realenv`); each is run after its base")
    ap.add_argument("--all", action="store_true", help="every `*_realenv` scenario")
    ap.add_argument("--pings", type=int, default=None, help="run only the first N pings of each (default: all)")
    ap.add_argument("--backend", choices=("host", "cuda", "auto"), default="auto")
    ap.add_argument("--twin-only", action="store_true", help="do not run the bases")
    a = ap.parse_args(argv)
    names = twins() if a.all else a.twins
    if not names:
        ap.error("name a twin or give --all")
    for t in names:
        for n in ([t] if a.twin_only else [t[: -len("_realenv")], t]):
            print(json.dumps(measure(n, a.pings, a.backend)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
