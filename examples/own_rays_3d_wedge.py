#!/usr/bin/env python3
"""Horizontal refraction with our own 3-D ray tracer (`propagation.paths: own3d`, sim/own_rays3d.py; sonar-0r95).

Two panels, over the Gaussian seamount of `flank_seamount_3d` (180 m high in 200 m of water, 2.5 km east of the source;
ILLUSTRATIVE relief), source 50 m deep, 8 kHz, sand:

1. a plan view of rays launched east at 3 to 12 degrees down, traced in full 3-D: those that reflect off the seamount's
   flanks leave their vertical plane (the N x 2-D rays would stay on their straight bearing lines);
2. the one-way incoherent level at 50 m depth, full 3-D minus N x 2-D (dB), on a bearing x range grid, both from ONE
   provider (`transmission_loss(..., mode="3d" / "nx2d")`): negative behind the flanks, where 3-D is quieter.

Run (about 3 to 6 minutes on one CPU core, NumPy engine):
    python3 examples/own_rays_3d_wedge.py [--out docs/figures/own_rays_3d/seamount_horizontal_refraction.png]
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "docs/figures/own_rays_3d/seamount_horizontal_refraction.png"),
                    help="the figure (PNG)")
    ap.add_argument("--alpha", type=int, default=121, help="base declinations of the fan (default 121)")
    ap.add_argument("--beta", type=int, default=181, help="azimuths of the fan (default 181)")
    a = ap.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from gpusonar.sim import own_rays3d as o3
    from gpusonar.sim.bathymetry import seamount
    from gpusonar.sim.bellhop import OceanEnvironment

    bed = seamount(200.0, 180.0, (300.0, 2500.0), 500.0)
    env = OceanEnvironment(depth=200.0, sound_speed=1496.8, bottom_speed=1600.0, bottom_density=1.8, bottom_attenuation=0.5)
    src = (0.0, 0.0, 50.0)
    f = 8000.0

    # 1. rays in plan view
    launch = np.array([3.0, 6.0, 9.0, 12.0])
    az = np.arange(70.0, 111.0, 4.0)
    tr = o3.trace3d(env, f, src, [6000.0], bathymetry=bed, n_alpha=launch, n_beta=az,
                    keep_paths=np.arange(len(launch) * len(az)), max_crossings=1)
    # 2. 3-D minus N x 2-D on a bearing x range grid, one provider
    prov = o3.OwnRays3DProvider(env, f, 6500.0, bathymetry=bed, range_step=25.0, depth_step=4.0, azimuth_span=80.0,
                                own3d_alpha=a.alpha, own3d_beta=a.beta)
    bearings = np.arange(66.0, 115.0, 2.0)
    ranges = np.arange(1000.0, 6001.0, 500.0)
    tl3 = prov.transmission_loss(src, bearings, [50.0], ranges, kind="I", mode="3d")[:, 0, :]
    tl2 = prov.transmission_loss(src, bearings, [50.0], ranges, kind="I", mode="nx2d")[:, 0, :]
    diff = -(tl3 - tl2)                                       # level difference: 3-D minus N x 2-D

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    g = np.linspace(-2500.0, 2500.0, 201)
    ge = np.linspace(0.0, 6000.0, 241)
    X, Y = np.meshgrid(g, ge, indexing="ij")
    cs = ax[0].contourf(Y / 1e3, X / 1e3, bed.depth(X, Y), levels=12, cmap="Blues")
    fig.colorbar(cs, ax=ax[0], label="bed depth (m)")
    for path in tr["paths"].values():
        p = np.asarray(path)
        ax[0].plot(p[:, 1] / 1e3, p[:, 0] / 1e3, lw=0.6, color="k")
    ax[0].set(xlabel="east (km)", ylabel="north (km)", title="3-D rays over a seamount (plan view)", aspect="equal",
              xlim=(0, 6), ylim=(-2.5, 2.5))
    lim = max(1.0, float(np.nanmax(np.abs(diff[np.isfinite(diff)]))))
    im = ax[1].pcolormesh(ranges / 1e3, bearings, np.where(np.isfinite(diff), diff, np.nan), cmap="RdBu_r", vmin=-lim,
                          vmax=lim, shading="nearest")
    fig.colorbar(im, ax=ax[1], label="3-D minus N x 2-D (dB)")
    ax[1].set(xlabel="range (km)", ylabel="bearing (deg from north)", title="One-way level at 50 m: horizontal refraction")
    fig.tight_layout()
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=90)
    finite = diff[np.isfinite(diff)]
    print(f"wrote {out}; 3-D minus N x 2-D: {finite.min():+.2f} to {finite.max():+.2f} dB over {finite.size} cells")
    return 0


if __name__ == "__main__":
    sys.exit(main())
