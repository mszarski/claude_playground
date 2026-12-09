#!/usr/bin/env python3
"""The site's wind on a scene's eigenrays, before -> after (sonar-h8wx, the owner, 2026-12-08: "Add wind").

    tools/eigenray_wind_paths.py [SCENE ...] [--json docs/benchmarks/eigenray_wind_h8wx.json]

For each scene (default: the 24 long-range `eigenray` scenes that reflect their eigenrays from a flat surface by a
stated override; they are kept so as controls, and seven have a `_wind` twin) the scene's own provider, built as
`run_scenario` builds it (environment applied, `time_spread` wrapper), gives the one-way eigenrays from the platform to
the first scene point twice:

    before   the scene as shipped (`propagation.wind_speed: 0.0` under `environment_overrides`: the flat surface)
    after    the same with that override dropped, as in its `_wind` twin (the site's wind: D-351's time_spread.surface,
             coherent part on the ray, rest in taps)

Reported (dB, after - before; ours, simulated): the coherent intensity of the arrivals that touch the surface, the
coherent intensity of all arrivals, all intensity including the incoherent taps, and the arrivals without a surface
bounce (0 by construction). The wrapper's first K columns are the provider's own K arrivals (coherent), the rest are
taps (sim/timespread.py `TimeSpreadProvider.eigenrays`). One-way, incoherent sums of |amplitude|^2: phase is not
counted. No compiled simulation runs; a few seconds a scene.
"""
import argparse
import copy
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

SCENES = ("fjord_static_trial_2row", "fjord_static_trial_3row", "fjord_testauv_trial_1row", "flank_12km", "flank_12km_2row",
          "flank_12km_3row", "flank_12km_doppler", "flank_12km_large_submerged", "flank_12km_large_submerged_tone",
          "flank_12km_ocean_front", "flank_12km_two_ships", "flank_env_deep_silt_1000m", "flank_env_gravel_30m",
          "flank_env_summer_mud_60m", "flank_env_winter_sand_200m", "flank_far_mover", "flank_far_mover_doppler", "flank_patrol",
          "flank_patrol_doppler", "flank_patrol_doppler_tone", "flank_patrol_doppler_underway", "ssp_front_static_trial_2row",
          "ssp_front_testauv_trial_1row", "ssp_thermocline_static_trial_3row")
def windy(cfg: dict) -> dict:
    """The scene with its flat-surface override dropped, as its `_wind` twin: the surface takes the site's wind."""
    c = copy.deepcopy(cfg)
    (c.get("propagation") or {}).pop("wind_speed", None)
    over = c.get("environment_overrides") or {}
    over.pop("propagation.wind_speed", None)
    if not over:
        c.pop("environment_overrides", None)
    return c


def provider_of(cfg: dict):
    from gpusonar import acoustics
    from gpusonar import environment as site
    from gpusonar.sim import timespread
    from gpusonar.sim.propagation import make_provider
    from gpusonar.sonar import SonarModel
    cfg = acoustics.resolve_sea_state(cfg)
    sonar = SonarModel.load(cfg["sonar"], cfg.get("sonar_overrides"))
    env = site.resolve(cfg.get("environment"), strict=True)
    cfg = site.apply_to_scenario(cfg, env, sonar)
    p = make_provider(cfg.get("fidelity"), env["sound_speed"], cfg.get("propagation"))
    if cfg.get("time_spread"):
        spread = dict(cfg["time_spread"])
        spread.setdefault("seed", int(cfg.get("seed", 0)))
        p = timespread.wrap(p, spread, frequency=sonar.center_frequency)
    return p, cfg


def first_point(cfg: dict) -> list:
    s = cfg["scene"][0]
    if "positions" in s:
        return [float(v) for v in s["positions"][0]]
    for key in ("origin", "position", "center"):
        if key in s:
            return [float(v) for v in s[key]]
    raise KeyError(f"scene[0] of {cfg.get('name')!r} has no position")


def _db(x) -> float:
    return float(10.0 * np.log10(max(float(x), 1e-300)))


def compare(name: str) -> dict:
    from gpusonar.config import load_scenario_config
    raw = load_scenario_config(name, expand=False)
    src, tgt = [float(v) for v in raw["platform"]["position"]], first_point(raw)
    out, k = {"source": src, "target": tgt}, None
    for tag, cfg in (("before", raw), ("after", windy(raw))):
        t0 = time.time()
        p, full = provider_of(cfg)
        es = p.eigenrays(np.asarray(src), np.asarray([tgt]))
        a2 = np.abs(es.amplitude[0]) ** 2 * es.valid[0]
        ns = es.n_surface[0]
        k = a2.shape[0] if k is None else k
        own, s_own = a2[:k], ns[:k]
        out[tag] = {"site_wind_on_paths_m_s": float(((full.get("time_spread") or {}).get("surface") or {}).get("wind_speed", 0.0)),
                    "arrivals": int((own > 0).sum()), "surface_arrivals": int(((own > 0) & (s_own > 0)).sum()),
                    "most_surface_bounces": int(s_own[own > 0].max(initial=0)),
                    "surface_coherent_db": _db(own[s_own > 0].sum()), "coherent_db": _db(own.sum()), "all_db": _db(a2.sum()),
                    "no_surface_db": _db(own[s_own == 0].sum()), "seconds": round(time.time() - t0, 1)}
    out["delta_db"] = {key: round(out["after"][key] - out["before"][key], 2)
                       for key in ("surface_coherent_db", "coherent_db", "all_db", "no_surface_db")}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenes", nargs="*", help="scenario names (default: the 24 flat-surface eigenray scenes)")
    ap.add_argument("--json", help="write the results here")
    args = ap.parse_args(argv)
    res = {"what": "one-way eigenray intensities platform -> first scene point, after (site wind) - before (flat surface); ours, simulated",
           "tool": "tools/eigenray_wind_paths.py", "scenes": {}}
    for name in args.scenes or SCENES:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = res["scenes"][name] = compare(name)
        d = r["delta_db"]
        print(f"{name:36s} wind {r['after']['site_wind_on_paths_m_s']:4.1f} m/s  arrivals {r['before']['arrivals']:3d} "
              f"(surface {r['before']['surface_arrivals']:3d}, up to {r['before']['most_surface_bounces']:2d} bounces)  "
              f"surface coherent {d['surface_coherent_db']:+6.2f} dB  coherent {d['coherent_db']:+6.2f} dB  all {d['all_db']:+5.2f} dB", flush=True)
        if args.json:
            Path(args.json).write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
