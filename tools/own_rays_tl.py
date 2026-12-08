#!/usr/bin/env python3
"""Transmission loss on a range-depth grid from our own 2-D ray tracer (`sim/own_rays.py`, sonar-pygu): coherent,
incoherent and semicoherent, with a plot (the field with the bed and the surface drawn, and TL against range at one
depth). Opt-in: nothing in the simulator calls it.

    tools/own_rays_tl.py --scenario flank_12km [--modes coherent,incoherent] [--construction hat|gaussian]
                         [--max-range 13000] [--range-step 25] [--depth-step 1] [--line-depth 4]
                         [--absorption none|site|thorp|francois_garrison|ainslie_mccolm]
                         [--out docs/figures/own_tracer/flank_12km_tl.png] [--json tl.json] [--bellhop]

`--scenario` takes any `eigenray` scenario: its ocean (profile, bathymetry, bottom), its band centre and the platform
depth as the source; the scene's first target depth is the line depth unless `--line-depth` is given (the target
range is marked). `--bellhop` also runs Fortran Bellhop's TL ('C', 'I', 'S' with the same beam letter) as a separate
program and prints the range-averaged difference (needs GPUSONAR_BELLHOP or the CMake build's program).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))

BELLHOP_LETTER = {"coherent": "C", "incoherent": "I", "semicoherent": "S"}
BEAM_LETTER = {"hat": "G", "gaussian": "B", "pair": "G"}


def scenario_case(name: str):
    """(OceanEnvironment, frequency Hz, source depth m, target [range m, depth m] or None, angles) of a scenario."""
    from own_rays_vs_bellhop import build
    prov, src, pt, cfg = build(name, "own", "numpy")
    target = None
    if pt is not None:
        target = (float(np.hypot(pt[0] - src[0], pt[1] - src[1])), float(pt[2]))
    return prov.env, float(prov.frequency), float(src[2]), target, tuple(prov.angles), cfg


def absorption(cfg: dict, frequency: float, model: str) -> float:
    """dB/m of the scenario's water at `frequency`: `none`, `site` (the scenario's absorption model), or a model name."""
    if model == "none":
        return 0.0
    from gpusonar import environment as site
    env = site.resolve(cfg.get("environment"), strict=True)
    return float(site.absorption_db_per_m(env, frequency, None if model == "site" else model))


def plot_tl(path, rd, rr, fields: dict, env, line_depth=None, title="", target=None, vmin=None, vmax=None):
    """A PNG: one range-depth image per mode (TL dB re 1 m; the bed and the surface drawn) and, when `line_depth` is
    given, TL against range at that depth for every mode."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    modes = [m for m in fields]
    rows = len(modes) + (1 if line_depth is not None else 0)
    fig, axes = plt.subplots(rows, 1, figsize=(8.0, 2.4 * rows + 0.4), squeeze=False)
    km = rr / 1000.0
    finite = np.concatenate([v[np.isfinite(v)] for v in fields.values()]) if fields else np.zeros(1)
    lo = vmin if vmin is not None else float(np.percentile(finite, 2)) if finite.size else 40.0
    hi = vmax if vmax is not None else float(np.percentile(finite, 98)) if finite.size else 100.0
    rb = np.linspace(0.0, max(float(rr.max()), 1.0), 400)
    bed = env.depth_at(rb)
    top = np.interp(rb, *np.asarray(env.altimetry, float).T) if env.altimetry is not None else np.zeros_like(rb)
    for ax, m in zip(axes[:, 0], modes):
        im = ax.pcolormesh(km, rd, fields[m], shading="nearest", cmap="viridis_r", vmin=lo, vmax=hi)
        ax.plot(rb / 1000.0, bed, color="saddlebrown", lw=1.5)
        ax.fill_between(rb / 1000.0, bed, max(float(rd.max()), float(bed.max())) * 1.02, color="tan", alpha=0.6)
        ax.plot(rb / 1000.0, top, color="steelblue", lw=1.0)
        if target is not None:
            ax.plot(target[0] / 1000.0, target[1], marker="*", color="red", ms=9, ls="none", label="target")
            ax.legend(loc="lower left", fontsize=7)
        if line_depth is not None:
            ax.axhline(line_depth, color="white", lw=0.6, ls="--")
        ax.set_ylim(max(float(rd.max()), float(bed.max())) * 1.02, min(0.0, float(top.min())))
        ax.set_ylabel("depth (m)")
        ax.set_title(f"{title} {m}", fontsize=9)
        fig.colorbar(im, ax=ax, label="TL (dB re 1 m)")
    if line_depth is not None:
        ax = axes[-1, 0]
        iz = int(np.argmin(np.abs(rd - line_depth)))
        for m in modes:
            ax.plot(km, fields[m][iz], lw=0.8, label=m)
        ax.invert_yaxis()
        ax.set_ylabel("TL (dB re 1 m)")
        ax.set_title(f"TL against range at {rd[iz]:g} m", fontsize=9)
        ax.legend(fontsize=7)
        if target is not None:
            ax.axvline(target[0] / 1000.0, color="red", lw=0.6)
    axes[-1, 0].set_xlabel("range (km)")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=64)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", required=True, help="an eigenray scenario (its ocean, band centre and platform depth)")
    ap.add_argument("--modes", default="coherent,incoherent", help="comma-separated: coherent, incoherent, semicoherent")
    ap.add_argument("--construction", default="hat", choices=["hat", "gaussian", "pair"])
    ap.add_argument("--frequency", type=float, help="Hz (default: the scenario's band centre)")
    ap.add_argument("--source-depth", type=float, help="m (default: the platform depth)")
    ap.add_argument("--max-range", type=float, help="m (default: 1.08 x the target range, else the scenario's)")
    ap.add_argument("--range-step", type=float, default=25.0)
    ap.add_argument("--depth-step", type=float, default=1.0)
    ap.add_argument("--line-depth", type=float, help="m: the depth of the TL-against-range line (default: the target's)")
    ap.add_argument("--rays", type=int, default=0, help="rays in the fan (0: the tracer's default)")
    ap.add_argument("--engine", default="numpy", choices=["numpy", "cpp"])
    ap.add_argument("--out", help="PNG to write")
    ap.add_argument("--json", help="JSON summary to write (TL at the line depth per mode)")
    ap.add_argument("--absorption", default="none", choices=["none", "site", "thorp", "francois_garrison", "ainslie_mccolm"],
                    help="volume absorption added along each path (default none, as Bellhop's TL without 'T' / 'F'; site: the "
                         "scenario's model and water)")
    ap.add_argument("--bellhop", action="store_true", help="also run Bellhop's TL (separate program) and compare")
    args = ap.parse_args(argv)

    from gpusonar.sim import own_rays as orr
    env, f, zs, target, angles, cfg = scenario_case(args.scenario)
    f = args.frequency or f
    zs = args.source_depth if args.source_depth is not None else zs
    r_max = args.max_range or (1.08 * target[0] if target else 10000.0)
    rr = np.arange(args.range_step, r_max + 1e-6, args.range_step)
    rd = np.arange(args.depth_step * 0.5, float(env.depth), args.depth_step)
    modes = tuple(m.strip() for m in args.modes.split(",") if m.strip())
    alpha = absorption(cfg, f, args.absorption)
    t0 = time.perf_counter()
    out = orr.transmission_loss(env, f, zs, rd, rr, modes=modes, construction=args.construction, n_rays=args.rays,
                                angles=angles, engine=args.engine, absorption_db_per_m=alpha)
    secs = time.perf_counter() - t0
    line = args.line_depth if args.line_depth is not None else (target[1] if target else zs)
    iz = int(np.argmin(np.abs(rd - line)))
    summary = {"scenario": args.scenario, "frequency_hz": f, "source_depth_m": zs, "construction": args.construction, "absorption_db_per_km": round(1000.0 * alpha, 4),
               "line_depth_m": float(rd[iz]), "seconds": round(secs, 2), "target": target, "modes": {}}
    for m in modes:
        row = out[m][iz]
        rec = {"tl_db_at_ranges_m": {str(int(r)): round(float(v), 2) for r, v in zip(rr[::max(len(rr) // 20, 1)], row[::max(len(rr) // 20, 1)])}}
        if target is not None:
            it = int(np.argmin(np.abs(rr - target[0])))
            w = (rr > target[0] - 250.0) & (rr < target[0] + 250.0)
            rec["tl_db_at_target"] = round(float(out[m][iz, it]), 2)
            rec["tl_db_target_window_mean"] = round(float(-10 * np.log10(np.nanmean(10 ** (-row[w] / 10)))), 2)
        summary["modes"][m] = rec
    if args.bellhop:
        from gpusonar.sim import bellhop as bh
        for m in modes:
            vol = {"none": "", "thorp": "T"}.get(args.absorption)   # Bellhop's 'F' needs a water line not written here
            if vol is None:
                raise SystemExit(f"--bellhop with --absorption {args.absorption}: compared for none and thorp only")
            b = bh.run_bellhop_tl(env, f, zs, rd, rr, BELLHOP_LETTER[m] + BEAM_LETTER[args.construction], 0, angles,
                                  volume_attenuation=vol)
            ok = np.isfinite(out[m]) & np.isfinite(b)
            # range-averaged (intensity over the depths of the water at each range), then the median over ranges
            mean_o = -10 * np.log10(np.nanmean(np.where(ok, 10 ** (-out[m] / 10), np.nan), axis=0))
            mean_b = -10 * np.log10(np.nanmean(np.where(ok, 10 ** (-b / 10), np.nan), axis=0))
            d = mean_o - mean_b
            summary["modes"][m]["own_minus_bellhop_db_median"] = round(float(np.nanmedian(d)), 3)
            summary["modes"][m]["own_minus_bellhop_db_p90_abs"] = round(float(np.nanpercentile(np.abs(d), 90)), 3)
    if args.out:
        plot_tl(args.out, rd, rr, {m: out[m] for m in modes}, env, line_depth=float(rd[iz]),
                title=f"{args.scenario} {f:g} Hz, source {zs:g} m, own tracer ({args.construction})", target=target)
    if args.json:
        Path(args.json).write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return summary


if __name__ == "__main__":
    main()
