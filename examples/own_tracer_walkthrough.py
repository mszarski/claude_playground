#!/usr/bin/env python3
"""Our own 2-D ray tracer (`sim/own_rays.py`, the `eigenray` tier's default) taken through the sequence of a public
tutorial on Bellhop, with our own numbers (sonar-pygu; docs/tasks/OWN_TRACER_CAPABILITIES.md):

  1. a 25 kHz, 30 m shallow case: a 5-point profile (1540 m/s at 0 m, 1530 at 10, 1532 at 20, 1533 at 25, 1535 at
     30), a bed 30 m at 0, 20 m at 300 m, 25 m at 1 km, source 15 m, bottom 1450 m/s, density 1.2, 1 dB/wavelength;
  2. eigenrays and the arrival table to a receiver at 1 km, 10 m; its impulse response at 96 kHz;
  3. the transmission-loss field, coherent and incoherent, over 0-1 km x 0-30 m;
  4. the same with a directional source (angle deg against level dB; an illustrative pattern, ours);
  5. the same with a swell surface z = 0.5 + 0.5 sin(2 pi 0.005 r); eigenrays and arrivals at 800 m, 15 m;
  6. an N x 2-D fan over a 3-D bathymetry: a deep Munk 50 Hz case, source 1000 m, a seamount (ours) on radials.

Every number printed is computed here; nothing is copied from the tutorial. Figures go to --out (default
docs/figures/own_tracer/). `--quick` thins the grids and the N x 2-D fan (a test runs it).

Run:
    python3 examples/own_tracer_walkthrough.py [--out docs/figures/own_tracer] [--quick] [--nx2d-range 100000]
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

from gpusonar.sim import bellhop as bh  # noqa: E402
from gpusonar.sim import own_rays as orr  # noqa: E402

FREQ = 25.0e+3
SOURCE_DEPTH = 15.0
PROFILE = ([0.0, 10.0, 20.0, 25.0, 30.0], [1540.0, 1530.0, 1532.0, 1533.0, 1535.0])
BATHY = [[0.0, 30.0], [300.0, 20.0], [1000.0, 25.0]]
BOTTOM = dict(bottom_speed=1450.0, bottom_density=1.2, bottom_attenuation=1.0)
# An illustrative source pattern (ours, not a device's): 0 dB on the horizontal, -3 dB at +-10 deg, -40 dB beyond 40 deg
PATTERN = [[-90.0, -40.0], [-40.0, -40.0], [-20.0, -12.0], [-10.0, -3.0], [0.0, 0.0], [10.0, -3.0], [20.0, -12.0],
           [40.0, -40.0], [90.0, -40.0]]


def swell(r_max=1000.0, step=5.0):
    r = np.arange(0.0, r_max + step, step)
    return [[float(v), float(0.5 + 0.5 * np.sin(2.0 * np.pi * 0.005 * v))] for v in r]


def shallow_env(altimetry=None):
    return bh.OceanEnvironment(depth=30.0, ssp_depth=PROFILE[0], ssp_speed=PROFILE[1], bathymetry=BATHY,
                               altimetry=altimetry, **BOTTOM)


def arrival_table(arr, iz=0, ir=0, within_db=40.0):
    """Rows (delay s, level dB re 1 m, phase deg, launch deg, arrival deg, surface, bottom), strongest first, those
    within `within_db` of the strongest."""
    a = arr.amplitude[iz][ir]
    order = np.argsort(-np.abs(a))
    order = order[np.abs(a[order]) >= np.abs(a[order[0]]) * 10.0 ** (-within_db / 20.0)] if len(order) else order
    return [{"delay_s": round(float(arr.delay[iz][ir][k]), 7), "level_db": round(float(20 * np.log10(abs(a[k]))), 2),
             "phase_deg": round(float(np.degrees(np.angle(a[k]))), 1),
             "launch_deg": round(float(np.degrees(arr.launch_angle[iz][ir][k])), 2),
             "arrival_deg": round(float(np.degrees(arr.arrival_angle[iz][ir][k])), 2),
             "n_surface": int(arr.n_surface[iz][ir][k]), "n_bottom": int(arr.n_bottom[iz][ir][k])} for k in order]


def impulse_response(arr, fs=96.0e+3, iz=0, ir=0):
    """Complex baseband impulse response at `fs` (each arrival a band-limited impulse, sinc of the sample rate, at its
    delay; ours): (t, h)."""
    d, a = arr.delay[iz][ir], arr.amplitude[iz][ir]
    t0, t1 = d.min() - 2e-3, d.max() + 4e-3
    t = np.arange(t0, t1, 1.0 / fs)
    h = np.sum(a[None, :] * np.sinc((t[:, None] - d[None, :]) * fs), axis=1)
    return t, h


def plot_eigenrays(path, env, zr_r, rays, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.0, 3.0))
    rb = np.linspace(0.0, zr_r[0] * 1.02, 300)
    ax.fill_between(rb, env.depth_at(rb), 32.0, color="tan")
    if env.altimetry is not None:
        a = np.asarray(env.altimetry, float)
        ax.plot(a[:, 0], a[:, 1], color="steelblue")
    for ray in rays:
        col = "k" if ray["n_top"] == 0 and ray["n_bottom"] == 0 else ("b" if ray["n_bottom"] == 0 else ("r" if ray["n_top"] == 0 else "g"))
        ax.plot(ray["rz"][:, 0], ray["rz"][:, 1], color=col, lw=0.6)
    ax.plot(*zr_r, marker="o", color="m", ls="none")
    ax.set_ylim(32.0, -0.5)
    ax.set_xlabel("range (m)")
    ax.set_ylabel("depth (m)")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def eigenrays_at(env, r, z, n_rays, out_png, title):
    arr = orr.arrivals(env, FREQ, SOURCE_DEPTH, [z], [r], n_rays)
    table = arrival_table(arr)
    launch = [row["launch_deg"] for row in table]
    rays = orr.trace_polylines(env, FREQ, SOURCE_DEPTH, r, launch)
    plot_eigenrays(out_png, env, (r, z), rays, title)
    return arr, table


def plot_impulse(path, t, h, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.0, 2.4))
    ax.plot(1e3 * t, 20 * np.log10(np.maximum(np.abs(h), 1e-9)), lw=0.7)
    ax.set_ylim(-110.0, -40.0)
    ax.set_xlabel("delay (ms)")
    ax.set_ylabel("|h| (dB re 1 m)")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def munk_seamount_nx2d(out_png, r_max, n_bearings, quick):
    """N x 2-D over a 3-D bed: Munk profile 5000 m, 50 Hz, source 1000 m; a Gaussian seamount (ours: 3500 m high,
    10 km wide, centred 40 km east) cut along each bearing into a 2-D bathymetry and traced on its own. Returns the
    plan view of TL at 1000 m depth."""
    z, c = bh.munk_profile(5000.0, 51)
    bearings = np.radians(np.linspace(0.0, 360.0, n_bearings, endpoint=False))
    rr = np.arange(500.0, r_max + 1.0, 1000.0 if quick else 500.0)
    rd = np.array([1000.0])
    tl = np.full((n_bearings, len(rr)), np.nan)
    for ib, th in enumerate(bearings):
        rs = np.linspace(0.0, r_max * 1.05, 211)
        x, y = rs * np.cos(th), rs * np.sin(th)
        depth = 5000.0 - 3500.0 * np.exp(-((x - 40.0e+3) ** 2 + y ** 2) / (2.0 * 10.0e+3 ** 2))
        env = bh.OceanEnvironment(depth=5000.0, ssp_depth=z, ssp_speed=c, bathymetry=np.column_stack([rs, depth]).tolist(),
                                  bottom_speed=1600.0, bottom_density=1.8, bottom_attenuation=0.8)
        o = orr.transmission_loss(env, 50.0, 1000.0, rd, rr, modes=("incoherent",), n_rays=1001 if quick else 2001,
                                  angles=(-20.0, 20.0), engine="cpp" if _cpp() else "numpy")
        tl[ib] = o["incoherent"][0]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=(5.0, 4.4))
    th_edges = np.concatenate([bearings, [2 * np.pi]]) - np.pi / n_bearings
    m = ax.pcolormesh(th_edges, np.concatenate([rr - (rr[1] - rr[0]) / 2, [rr[-1] + (rr[1] - rr[0]) / 2]]) / 1000.0,
                      tl.T, cmap="viridis_r", vmin=70.0, vmax=110.0, shading="flat")
    ax.set_title("N x 2-D: Munk 50 Hz, source 1000 m,\nincoherent TL at 1000 m (km radial; seamount 40 km east)", fontsize=8)
    fig.colorbar(m, ax=ax, label="TL (dB re 1 m)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=80)
    plt.close(fig)
    return bearings, rr, tl


def _cpp():
    from gpusonar.sim import engine as e
    return bool(getattr(e, "HAVE_CPP", False)) and hasattr(e.core, "sim_own_rays_trace")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "docs" / "figures" / "own_tracer"), help="directory for the figures")
    ap.add_argument("--quick", action="store_true", help="coarse grids and a small N x 2-D fan (for the test)")
    ap.add_argument("--nx2d-range", type=float, default=100.0e+3, help="m: the N x 2-D radials' length")
    ap.add_argument("--nx2d-bearings", type=int, default=12)
    ap.add_argument("--skip-nx2d", action="store_true")
    args = ap.parse_args(argv)
    from own_rays_tl import plot_tl
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    env = shallow_env()
    t0 = time.perf_counter()
    # 2. eigenrays and arrivals at 1 km, 10 m; the impulse response at 96 kHz
    arr, table = eigenrays_at(env, 1000.0, 10.0, 0, out / "eigenrays_1km_10m.png",
                              "own tracer: eigenrays to 1 km, 10 m (k direct, b surface, r bottom, g both)")
    report["arrivals_1km_10m"] = table
    t, h = impulse_response(arr)
    plot_impulse(out / "impulse_1km_10m.png", t, h, "impulse response at 96 kHz, 1 km, 10 m (own tracer)")
    # 3. TL coherent and incoherent
    step_r, step_z = (10.0, 0.5) if args.quick else (2.0, 0.25)
    rr = np.arange(step_r, 1000.0 + 1e-6, step_r)
    rd = np.arange(step_z, 30.0, step_z)
    base = orr.transmission_loss(env, FREQ, SOURCE_DEPTH, rd, rr, modes=("coherent", "incoherent"))
    plot_tl(out / "tl_shallow.png", rd, rr, {m: base[m] for m in ("coherent", "incoherent")}, env, line_depth=10.0,
            title="25 kHz, source 15 m", vmin=40.0, vmax=90.0)
    # 4. a directional source
    beam = orr.transmission_loss(env, FREQ, SOURCE_DEPTH, rd, rr, modes=("coherent", "incoherent"), source_pattern=PATTERN)
    plot_tl(out / "tl_shallow_pattern.png", rd, rr, {m: beam[m] for m in ("coherent", "incoherent")}, env,
            line_depth=10.0, title="25 kHz, directional source", vmin=40.0, vmax=90.0)
    _plot_pattern(out / "source_pattern.png")
    # 5. a swell surface
    wavy = shallow_env(altimetry=swell())
    sw = orr.transmission_loss(wavy, FREQ, SOURCE_DEPTH, rd, rr, modes=("coherent", "incoherent"))
    plot_tl(out / "tl_shallow_swell.png", rd, rr, {m: sw[m] for m in ("coherent", "incoherent")}, wavy, line_depth=10.0,
            title="25 kHz, swell surface", vmin=40.0, vmax=90.0)
    _, table800 = eigenrays_at(wavy, 800.0, 15.0, 0, out / "eigenrays_swell_800m_15m.png",
                               "own tracer, swell surface: eigenrays to 800 m, 15 m")
    report["arrivals_swell_800m_15m"] = table800
    iz = int(np.argmin(np.abs(rd - 10.0)))
    w = rr > 500.0

    def mean_db(tl):
        return round(float(-10 * np.log10(np.nanmean(10 ** (-tl[iz, w] / 10)))), 2)
    report["tl_10m_500_1000m_mean_db"] = {"flat_incoherent": mean_db(base["incoherent"]),
                                          "pattern_incoherent": mean_db(beam["incoherent"]),
                                          "swell_incoherent": mean_db(sw["incoherent"]),
                                          "flat_coherent": mean_db(base["coherent"])}
    report["shallow_seconds"] = round(time.perf_counter() - t0, 1)
    # 6. N x 2-D
    if not args.skip_nx2d:
        t1 = time.perf_counter()
        r_max = min(args.nx2d_range, 30.0e+3) if args.quick else args.nx2d_range
        nb = 4 if args.quick else args.nx2d_bearings
        _, rr2, tl2 = munk_seamount_nx2d(out / "nx2d_munk_seamount.png", r_max, nb, args.quick)
        report["nx2d"] = {"range_m": r_max, "bearings": nb, "seconds": round(time.perf_counter() - t1, 1),
                          "tl_1000m_at_range_end_db_by_bearing": [round(float(v), 1) for v in tl2[:, -1]]}
    print(json.dumps(report, indent=1))
    return report


def _plot_pattern(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = np.asarray(PATTERN)
    fig, ax = plt.subplots(figsize=(4.0, 2.4))
    ax.plot(p[:, 0], p[:, 1], marker="o")
    ax.set_xlabel("launch angle (deg, + down)")
    ax.set_ylabel("level (dB)")
    ax.set_title("source pattern (illustrative, ours)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


if __name__ == "__main__":
    main()
