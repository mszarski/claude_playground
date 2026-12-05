#!/usr/bin/env python3
"""Before -> after of the sonar-kvjc equivalence fixes on the shipped scenes (the owner's decision of 2026-12-04: the
fixes are on by default; this is the record of what moved, for docs/RESULTS.md and D-351).

    PYTHONPATH=python OMP_NUM_THREADS=1 python3 tools/equivalence_evidence.py            # writes docs/benchmarks/equivalence_kvjc.json
    PYTHONPATH=python OMP_NUM_THREADS=1 python3 tools/equivalence_evidence.py --print    # the table only

For every shipped scenario whose expanded configuration differs between a fix on (the default now) and the fix's
opt-out key, at the scene's targets (every scatterer that is not a seabed, rock field, sea surface or wake), at ping 0,
from the platform's start position:
- `level_change_db`: the two-way received level at the targets (incoherent sum of |amplitude|^2 over every target
  scatterer and every eigenray pair of the scene's tier, spreading and boundary reflections, before beam patterns,
  absorption and the pulse), after minus before;
- `strongest_path_change_db`: the strongest single pair (the peak a matched filter sees before the beams), after minus
  before;
- `surface_paths_change_db`: the pairs with at least one surface bounce (the time-spread taps included), summed, after
  minus before;
- `coherent_surface_change_db`: the strongest pair with a surface bounce (its coherent arrival), after minus before.
One representative case (the worst by level) is also run end to end (`--full <name>`, one ping, both settings):
record RMS and peak sample in the target's delay window. Every number here is ours, from this tool at the commit
named in the JSON.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

NOT_TARGETS = ("seafloor", "rocks", "sea_surface", "ship_wake", "polar_grid", "seabed_patch")

# fix -> (what it is, the opt-out overrides given to the loader)
FIXES = {
    "wind_on_image_source": ("finding 2 (step A form): the site's wind as time_spread.surface on the image_source paths",
                             {"propagation": {"wind_speed": None}}),
    "per_path": ("findings 7 and 8: rigid targets and shadows per eigenray pair",
                 {"synthesis": {"per_path_targets": False, "per_path_shadows": False}}),
}


def per_path_scenes():
    """The shipped scenes that sim/perpath.py changes: a tier with more than the straight leg (not refracted) and a
    rigid target or an occluder in the scene."""
    from gpusonar.config import list_configs
    from gpusonar.sim.perpath import PER_PATH_TIERS
    from gpusonar.sim.scene import build_scene
    out = []
    for name in list_configs("scenarios"):
        cfg = _expanded(name)
        if cfg.get("fidelity") not in PER_PATH_TIERS:
            continue
        sc = build_scene(cfg.get("scene") or [], np.random.default_rng(0))
        if any(hasattr(o, "pose") for _f, _n, o in sc.modifiers) or sc.occluders:
            out.append(name)
    return out


def _expanded(name, overrides=None):
    from gpusonar.config import load_scenario_config
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_scenario_config(name, overrides)


def _targets(cfg):
    from gpusonar.sim.scene import build_scene
    items = [i for i in cfg.get("scene") or [] if i.get("type") not in NOT_TARGETS]
    if not items:
        return None
    return build_scene(items, np.random.default_rng(int(cfg.get("seed", 0))))


def levels(cfg):
    from gpusonar.sim.propagation import make_provider
    env = cfg["environment"]
    from gpusonar.sonar import SonarModel
    fc = float(SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides")).center_frequency)
    prov = make_provider(cfg.get("fidelity", "free_field"), env["sound_speed"], cfg.get("propagation"), engine="numpy")
    if cfg.get("time_spread"):
        # the default surface since sonar-kvjc step A is time_spread.surface: its coherent arrival and its incoherent taps
        from gpusonar.sim import timespread
        spread = dict(cfg["time_spread"])
        spread.setdefault("seed", int(cfg.get("seed", 0)))
        prov = timespread.wrap(prov, spread, frequency=fc)
    scene = _targets(cfg)
    if scene is None:
        return None
    plat = cfg.get("platform") or {}
    pos = np.asarray(plat.get("position") or (plat.get("legs") or [{}])[0].get("start") or [0.0, 0.0, 0.0], dtype=float)
    pts, amps, _ = scene.evaluate(0.0, pos, pos, frequency=fc,
                                  sound_speed=env["sound_speed"])
    out = prov.eigenrays(pos, pts)
    a = np.where(out.valid, out.amplitude, 0.0)
    pair = (amps[:, None, None] * a[:, :, None] * a[:, None, :])                     # monostatic: back = out
    surf = (out.n_surface[:, :, None] + out.n_surface[:, None, :]) > 0
    p = np.abs(pair) ** 2
    return {"level": float(p.sum()), "strongest": float(p.max()), "surface": float(p[surf].sum()),
            "surface_peak": float(p[surf].max()) if np.any(surf) else 0.0}


def db(after, before):
    return None if before <= 0.0 or after <= 0.0 else round(10.0 * np.log10(after / before), 3)


def table(names=None):
    from gpusonar.config import list_configs
    rows = []
    for fix, (what, opt_out) in FIXES.items():
        if fix == "per_path":
            continue                                   # needs the simulation: `full`
        for name in names or list_configs("scenarios"):
            try:
                on = _expanded(name)
                if on.get("fidelity") != "image_source":
                    continue                               # the fix acts on the image_source tier only
                off = _expanded(name, opt_out)
                if on.get("propagation") == off.get("propagation") and on.get("time_spread") == off.get("time_spread"):
                    continue
                a, b = levels(on), levels(off)
            except Exception as exc:                      # noqa: BLE001 (a scene this tool cannot evaluate: said)
                rows.append({"fix": fix, "scenario": name, "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
                continue
            if a is None:
                rows.append({"fix": fix, "scenario": name, "note": "no target scatterers (only seabed, surface or wakes)"})
                continue
            rows.append({"fix": fix, "scenario": name, "tier": on.get("fidelity"),
                         "wind_m_s": on["propagation"].get("wind_speed"),
                         "time_spread_surface": (on.get("time_spread") or {}).get("surface"),
                         "level_change_db": db(a["level"], b["level"]),
                         "strongest_path_change_db": db(a["strongest"], b["strongest"]),
                         "surface_paths_change_db": db(a["surface"], b["surface"]),
                         "coherent_surface_change_db": db(a["surface_peak"], b["surface_peak"])})
    rows.sort(key=lambda r: (r.get("level_change_db") is None, r.get("level_change_db") or 0.0, r["scenario"]))
    return rows


def full(name, fix="wind_on_image_source"):
    """One ping of `name` with the fix on and off (NumPy engine, host): record RMS and peak over all channels, dB, and
    the largest sample difference re the peak."""
    from gpusonar.sim.simulator import run_scenario
    res = {}
    for label, over in (("on", {}), ("off", FIXES[fix][1])):
        cfg = _expanded(name, {**over, "pings": {"count": 1}})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rec = run_scenario(cfg, engine="numpy").records[0]
        x = np.asarray(rec.samples.array)
        x = x.astype(float) if not np.iscomplexobj(x) else np.abs(x)
        res[label] = {"rms": float(np.sqrt(np.mean(x ** 2))), "peak": float(np.max(np.abs(x))), "x": x}
    diff = float(np.max(np.abs(res["on"]["x"] - res["off"]["x"]))) / max(res["off"]["peak"], 1e-300)
    return {"scenario": name, "fix": fix, "record_rms_change_db": db(res["on"]["rms"] ** 2, res["off"]["rms"] ** 2),
            "record_peak_change_db": db(res["on"]["peak"] ** 2, res["off"]["peak"] ** 2),
            "largest_sample_change_re_peak": round(diff, 6)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--print", action="store_true", help="print the table, write nothing")
    ap.add_argument("--full", nargs="*", default=None, help="also run these scenarios end to end, one ping each")
    ap.add_argument("--names", nargs="*", default=None, help="only these scenarios")
    ap.add_argument("--per-path", action="store_true", help="also run every scene that sim/perpath.py changes, one ping each")
    args = ap.parse_args(argv)
    rows = table(args.names)
    full_rows = [full(n) for n in (args.full or [])]
    if args.per_path:
        full_rows += [full(n, "per_path") for n in per_path_scenes()]
    for r in rows:
        print(json.dumps(r))
    for r in full_rows:
        print(json.dumps(r))
    if not args.print:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        out = ROOT / "docs" / "benchmarks" / "equivalence_kvjc.json"
        out.write_text(json.dumps({"generated_by": "tools/equivalence_evidence.py", "commit": commit,
                                   "command": "PYTHONPATH=python OMP_NUM_THREADS=1 python3 tools/equivalence_evidence.py "
                                              + " ".join(argv if argv is not None else sys.argv[1:]),
                                   "rows": rows, "full": full_rows}, indent=1) + "\n")
        print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
