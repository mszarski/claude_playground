#!/usr/bin/env python3
"""A flank-array scene with a cubic-spline sound-speed profile, traced as the cubic itself (sonar-nye6;
docs/tasks/OWN_TRACER_CAPABILITIES.md "Curved profiles").

The scene is `flank_env_summer_mud_60m_spline` (the flank_long_range array at 10 m, a ship of 18 dB at about 4.08 km,
60 m of summer water over mud, 5 kHz) against its parent `flank_env_summer_mud_60m`: the same four profile knots
(1522, 1520, 1492, 1490 m/s at 0, 15, 30, 60 m), c-linear in the parent, a not-a-knot cubic spline in the twin. The
spline overshoots its knots: up to 1526.4 m/s at 6.3 m and down to 1470.5 m/s at 47.3 m (the caution Bellhop's
documentation gives about splines: a spline through sparse knots can wiggle). Shown, each under linear and spline:

  1. the profile: the knots, c-linear, the spline, the overshoot marked;
  2. rays from the array's depth (a fan of launch angles to 5 km);
  3. incoherent transmission loss over the scene's range-depth grid, and the difference;
  4. the arrivals at the ship (the eigenray tier's provider, one way from the array);
  5. the chain: simulate `--pings` pings of each scene and run the C++ live chain with the flank vehicle's deployment
     file, with the ship where the scene has it (4.08 km: detected under neither, as docs/RESULTS.md records for the
     parent) and moved along its bearing to 1.5 and 2.5 km (in memory; the scene files are unchanged); the ship's
     detection SNR and its range error. The range is the chain's one-speed range (the deployment file's sound speed;
     this branch has no profile-aware range mapping), so a profile changes what is detected, not how a delay becomes
     a range.

No Bellhop: every number is our tracer's (`paths: own`). The figure goes to --out (default docs/figures/own_tracer/);
--json writes the numbers; --quick thins the grids and skips the chain (a test runs it).

Run:
    python3 examples/flank_spline_profile.py [--out docs/figures/own_tracer] [--pings 2] [--quick] [--json FILE]
"""
from __future__ import annotations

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
sys.path.insert(0, str(ROOT / "tools"))

from gpusonar.sim import own_rays as orr  # noqa: E402

TWIN, BASE = "flank_env_summer_mud_60m_spline", "flank_env_summer_mud_60m"
FAN_DEG = (-12.0, -6.0, -3.0, -2.5, -2.33, -2.2, -1.0, 1.0, 3.0, 6.0, 12.0)


def scene(name):
    """(provider, array position, ship point, cfg) as the simulator builds them, with our tracer."""
    from own_rays_vs_bellhop import build
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build(name, "own", "cpp")


def profile_numbers(env):
    """The knots, the curve on a fine grid, the c-linear curve, and the curve's interior extremes (depth, speed)."""
    zk, ck = (np.asarray(v, float) for v in env.profile())
    zq = np.linspace(zk[0], zk[-1], 1201)
    cs = orr.profile_curve(zk, ck, env.ssp_interpolation, zq)
    cl = np.interp(zq, zk, ck)
    g, a, b, _ = orr.cubic_profile_coefficients(zk, ck, env.ssp_interpolation)
    ext = []
    for k in range(len(zk) - 1):
        h = zk[k + 1] - zk[k]
        for t in np.atleast_1d(np.roots([0.5 * b[k], a[k], g[k]])):
            if np.isreal(t) and 0.0 < float(np.real(t)) < h:
                z = zk[k] + float(np.real(t))
                ext.append((z, float(orr.profile_curve(zk, ck, env.ssp_interpolation, [z])[0])))
    i = int(np.argmax(np.abs(cs - cl)))
    return {"z_knots": zk.tolist(), "c_knots": ck.tolist(), "zq": zq, "spline": cs, "linear": cl,
            "extremes": [{"depth_m": round(z, 2), "speed_m_s": round(c, 2)} for z, c in ext],
            "largest_difference_m_s": round(float(cs[i] - cl[i]), 2), "at_depth_m": round(float(zq[i]), 2)}


def rays(env, zs, r_max, angles=FAN_DEG):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return orr.trace_polylines(env, 5000.0, zs, r_max, list(angles))


def tl_field(env, f, zs, rd, rr):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        o = orr.transmission_loss(env, f, zs, rd, rr, modes=("incoherent",), engine="cpp")
    return o["incoherent"]


def arrivals_at_ship(prov, src, pt, within_db=20.0):
    """The eigenrays the tier keeps from the array to the ship: rows (delay s, level dB re 1 m, surface, bottom),
    strongest first, within `within_db` of the strongest; and the incoherent one-way level."""
    es = prov.eigenrays(src, pt[None, :])
    ok = es.valid[0]
    a, d = es.amplitude[0][ok], es.delay[0][ok]
    ns, nb = es.n_surface[0][ok], es.n_bottom[0][ok]
    order = np.argsort(-np.abs(a))
    keep = [k for k in order if np.abs(a[k]) >= np.abs(a[order[0]]) * 10 ** (-within_db / 20.0)] if len(order) else []
    rows = [{"delay_s": round(float(d[k]), 6), "level_db": round(float(20 * np.log10(abs(a[k]))), 2),
             "n_surface": int(ns[k]), "n_bottom": int(nb[k])} for k in keep]
    level = float(10 * np.log10(max(np.sum(np.abs(a) ** 2), 1e-300)))
    return rows, level, int(ok.sum())


CHAIN_RANGES_M = (1500.0, 2500.0, None)      # the ship moved to these ranges on its bearing; None: where the scene has it


def chain(name, pings, ship_range=None):
    """Simulate `pings` pings of the scene and run the C++ live chain (tools/flank_12km_study.py `measure`; the flank
    vehicle's deployment file). With `ship_range` the ship is moved along its bearing to that range from the array's
    start and the receive window and the eigenray grid follow it (in memory only: the scene file is not changed)."""
    from gpusonar.config import load_scenario_config
    from flank_12km_study import measure
    cfg = copy.deepcopy(load_scenario_config(name, None, expand=False))
    cfg["pings"] = dict(cfg["pings"], count=int(pings))
    item = cfg["scene"][0]
    p = np.asarray(item["positions"], dtype=float)
    mid = p[len(p) // 2]
    if ship_range is not None:
        u = mid[:2] / np.hypot(*mid[:2])
        p[:, :2] = p[:, :2] - mid[:2] + u * float(ship_range)
        item["positions"] = p.tolist()
        cfg["sonar_overrides"]["receive"] = dict(cfg["sonar_overrides"]["receive"],
                                                 window={"range": [float(ship_range) - 700.0, float(ship_range) + 700.0]})
        cfg["propagation"]["max_range"] = float(ship_range) + 1200.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = measure(cfg, 1)
    pp = m["per_ping"]
    return {"ship_range_m": round(float(np.hypot(*p[len(p) // 2][:2])), 1), "pings": m["pings"],
            "detected": m["pings_detected"], "median_snr_db": None if m["median_snr_db"] is None else round(m["median_snr_db"], 2),
            "range_error_m": [None if e is None else round(e, 1) for e in (q["range_error_m"] for q in pp)],
            "simulate_seconds": m["simulate_seconds"]}


def figure(path, prof, ray_sets, tl, rd, rr, pt_range, pt_depth):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(13.0, 9.0))
    gs = fig.add_gridspec(3, 3, width_ratios=[0.8, 1.6, 1.6])
    ax = fig.add_subplot(gs[:, 0])
    ax.plot(prof["linear"], prof["zq"], "C0-", label="c-linear (parent)")
    ax.plot(prof["spline"], prof["zq"], "C3-", label="not-a-knot spline (twin)")
    ax.plot(prof["c_knots"], prof["z_knots"], "ko", label="knots")
    for e in prof["extremes"]:
        ax.annotate(f"overshoot {e['speed_m_s']:.1f} m/s\nat {e['depth_m']:.1f} m", (e["speed_m_s"], e["depth_m"]),
                    xytext=(10, 0), textcoords="offset points", fontsize=8, color="C3",
                    arrowprops=dict(arrowstyle="-", color="C3"))
        ax.plot(e["speed_m_s"], e["depth_m"], "C3x")
    ax.invert_yaxis()
    ax.set_xlabel("sound speed (m/s)")
    ax.set_ylabel("depth (m)")
    ax.set_title("profile")
    ax.legend(fontsize=8, loc="lower left")
    for col, (label, rs) in enumerate(ray_sets):
        axr = fig.add_subplot(gs[0, 1 + col])
        for r in rs:
            axr.plot(r["rz"][:, 0] / 1000.0, r["rz"][:, 1], color="C3" if col else "C0", lw=0.5)
        axr.invert_yaxis()
        axr.set_ylim(60.0, 0.0)
        axr.set_title(f"rays from 10 m, {label}")
        axr.set_xlabel("range (km)")
        axr.set_ylabel("depth (m)")
    ext = [rr[0] / 1000.0, rr[-1] / 1000.0, rd[-1], rd[0]]
    for col, key in enumerate(("linear", "spline")):
        axt = fig.add_subplot(gs[1, 1 + col])
        im = axt.imshow(tl[key], aspect="auto", extent=ext, cmap="viridis_r", vmin=60, vmax=110)
        axt.plot(pt_range / 1000.0, pt_depth, "r*", ms=10)
        axt.set_title(f"incoherent TL (dB), {key}")
        axt.set_xlabel("range (km)")
        axt.set_ylabel("depth (m)")
        fig.colorbar(im, ax=axt)
    axd = fig.add_subplot(gs[2, 1:])
    im = axd.imshow(tl["spline"] - tl["linear"], aspect="auto", extent=ext, cmap="RdBu_r", vmin=-20, vmax=20)
    axd.plot(pt_range / 1000.0, pt_depth, "k*", ms=10)
    axd.set_title("spline minus linear TL (dB; positive: more loss with the spline)")
    axd.set_xlabel("range (km)")
    axd.set_ylabel("depth (m)")
    fig.colorbar(im, ax=axd)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def run(out: Path, pings: int = 2, quick: bool = False):
    t0 = time.time()
    res = {}
    pt_twin, pt_base = scene(TWIN), scene(BASE)
    (pt_prov, src, pt, _), (pb_prov, _, _, _) = pt_twin, pt_base
    env_s, env_c = pt_prov.env, pb_prov.env
    assert env_s.ssp_interpolation == "S" and env_c.ssp_interpolation == "C"
    prof = profile_numbers(env_s)
    res["profile"] = {k: prof[k] for k in ("z_knots", "c_knots", "extremes", "largest_difference_m_s", "at_depth_m")}
    res["curved_step_m"] = round(float(orr.curved_step(orr.Medium(env_s, 5000.0))), 2)
    zs = float(src[2])
    r_max = 5000.0
    ray_sets = [("linear", rays(env_c, zs, r_max)), ("spline", rays(env_s, zs, r_max))]
    f = float(pt_prov.frequency)
    step_r, step_z = (100.0, 3.0) if quick else (20.0, 1.0)
    rr = np.arange(step_r, r_max + 1.0, step_r)
    rd = np.arange(step_z, 60.0 - 0.5 * step_z, step_z)
    tl = {"linear": tl_field(env_c, f, zs, rd, rr), "spline": tl_field(env_s, f, zs, rd, rr)}
    d = tl["spline"] - tl["linear"]
    fin = np.isfinite(d)
    res["tl_spline_minus_linear_db"] = {"median": round(float(np.median(d[fin])), 2),
                                        "p90_abs": round(float(np.percentile(np.abs(d[fin]), 90)), 2)}
    pr = float(np.hypot(*(pt[:2] - src[:2])))
    res["ship"] = {"range_m": round(pr, 1), "depth_m": float(pt[2])}
    for key, prov in (("linear", pb_prov), ("spline", pt_prov)):
        rows, level, n = arrivals_at_ship(prov, src, pt)
        res.setdefault("arrivals", {})[key] = {"one_way_incoherent_db": round(level, 2), "eigenrays": n, "strongest": rows[:6]}
    res["arrivals"]["spline_minus_linear_db"] = round(res["arrivals"]["spline"]["one_way_incoherent_db"]
                                                      - res["arrivals"]["linear"]["one_way_incoherent_db"], 2)
    if not quick:
        res["chain"] = {"cases": [{"linear": chain(BASE, pings, r), "spline": chain(TWIN, pings, r)} for r in CHAIN_RANGES_M],
                        "range": "one-speed (the deployment file's sound speed); no profile-aware range mapping on this branch"}
    figure(out / "flank_spline_profile.png", prof, ray_sets, tl, rd, rr, pr, float(pt[2]))
    res["seconds"] = round(time.time() - t0, 1)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(ROOT / "docs" / "figures" / "own_tracer"))
    ap.add_argument("--pings", type=int, default=2, help="pings of each scene through the chain (default 2)")
    ap.add_argument("--quick", action="store_true", help="coarse grids, no chain (for the test)")
    ap.add_argument("--json", default=None, help="write the numbers here")
    args = ap.parse_args(argv)
    res = run(Path(args.out), pings=args.pings, quick=args.quick)
    text = json.dumps(res, indent=1)
    print(text)
    if args.json:
        Path(args.json).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
