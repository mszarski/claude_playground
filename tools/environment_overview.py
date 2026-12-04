#!/usr/bin/env python3
"""Build two environments in Python, propagate in them, compute the ambient noise, and draw the overview figures.

The example of docs/handoff/EXAMPLES.md ("Environment, noise and figures from Python"; sonar-z5oc). Everything comes from
gpusonar.envbuild (the environment), the tree's image-source tier or Bellhop (the field), gpusonar.ambient (the noise)
and gpusonar.viz.environment (the figures). Both sites are ILLUSTRATIVE: no site was measured.

  deep_munk     5000 m of water with the canonical Munk profile over clay, 7 m/s wind. Its field needs Bellhop
                (the image-source tier has one sound speed): with GPUSONAR_BELLHOP set it is drawn, else said.
  shallow_sand  50 m of water from a temperature/salinity cast (Mackenzie) over medium sand, 5 m/s wind: the image-source
                tier, and Bellhop beside it when GPUSONAR_BELLHOP is set (the comparison panels).

Writes <out>/environment_overview_shallow.png, <out>/environment_overview_deep.png (with Bellhop),
<out>/ambient_noise.png, <out>/tl_compare_shallow.png (with Bellhop) and prints what it did. CPU: seconds; Bellhop runs
are a few seconds each on this machine.

Usage:
    tools/environment_overview.py --out docs/figures/environment
    GPUSONAR_BELLHOP=<path>/bellhop.exe tools/environment_overview.py --out /tmp/env_fig --dpi 100
"""

from __future__ import annotations

import argparse
import pathlib
import sys


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="environment_overview.py", description=__doc__.split("\n\n")[0])
    p.add_argument("--out", required=True, help="output directory for the PNG figures")
    p.add_argument("--dpi", type=int, default=80, help="figure resolution (default 80: small files)")
    p.add_argument("--frequency", type=float, default=1000.0, help="frequency of the fields, Hz (default 1000)")
    p.add_argument("--no-bellhop", action="store_true", help="do not run Bellhop even when GPUSONAR_BELLHOP is set")
    args = p.parse_args(argv)

    import os
    import warnings

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python"))
    from gpusonar import ambient
    from gpusonar import envbuild as eb
    from gpusonar.sim.bellhop import find_bellhop
    from gpusonar.viz import environment as V

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bellhop = None if args.no_bellhop else (find_bellhop() if os.environ.get("GPUSONAR_BELLHOP") else None)
    f = float(args.frequency)

    deep = eb.build("deep_munk", title="Munk profile over clay (illustrative)", water_depth_m=5000.0, water=eb.munk(),
                    bottom=eb.seabed("clay"), wind_speed_m_s=7.0, shipping=0.5)
    shallow = eb.build("shallow_sand", title="50 m over sand, a summer cast (illustrative)", water_depth_m=50.0,
                       water=eb.from_temperature_salinity([0.0, 10.0, 20.0, 30.0, 50.0], [16.0, 15.5, 12.0, 11.0, 10.8], 35.0),
                       bottom=eb.seabed("sand"), wind_speed_m_s=5.0, shipping=0.5)

    # shallow: image source (and Bellhop)
    r = np.linspace(20.0, 3000.0, 150)
    z = np.linspace(1.0, 49.0, 49)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tl_img = V.transmission_loss_grid(shallow, f, 15.0, r, z, tier="image_source", max_order=40)
    fig = V.overview(shallow, r, z, tl_img, sources=[(0.0, 15.0)], receivers=[(2000.0, 30.0)],
                     title=f"shallow_sand, {f:g} Hz, image-source tier")
    fig.savefig(out / "environment_overview_shallow.png", dpi=args.dpi)
    plt.close(fig)
    print(f"shallow_sand: image-source TL {tl_img.min():.1f} to {tl_img.max():.1f} dB on {tl_img.shape}")
    if bellhop:
        tl_bh = V.transmission_loss_grid(shallow, f, 15.0, r, z, tier="bellhop")
        axes = V.compare_maps(r, z, {"image source": tl_img, "Bellhop": tl_bh}, env=shallow)
        axes[0].figure.savefig(out / "tl_compare_shallow.png", dpi=args.dpi)
        plt.close(axes[0].figure)
        i = int(np.argmin(np.abs(z - 30.0)))
        ax = V.compare_cuts(r, {"image source": tl_img[i], "Bellhop": tl_bh[i]}, depth_m=float(z[i]))
        ax.figure.savefig(out / "tl_cut_shallow.png", dpi=args.dpi)
        plt.close(ax.figure)
        print(f"shallow_sand: Bellhop TL at 30 m differs from the image source by {np.median(np.abs(tl_bh[i] - tl_img[i])):.1f} dB (median)")

    # deep: Bellhop only
    if bellhop:
        rd = np.linspace(500.0, 100.0e3, 120)
        zd = np.linspace(10.0, 4990.0, 60)
        tl_deep = V.transmission_loss_grid(deep, f / 4.0, 1000.0, rd, zd, tier="bellhop")
        fig = V.overview(deep, rd, zd, tl_deep, sources=[(0.0, 1000.0)], track_lat_lon=None, title=f"deep_munk, {f / 4.0:g} Hz, Bellhop")
        fig.savefig(out / "environment_overview_deep.png", dpi=args.dpi)
        plt.close(fig)
        print(f"deep_munk: Bellhop TL {np.nanmin(tl_deep):.1f} to {np.nanmax(tl_deep):.1f} dB")
    else:
        print("deep_munk: no field drawn (the image-source tier has one sound speed; set GPUSONAR_BELLHOP for Bellhop)")

    # ambient noise of the shallow site, with the decidecade levels printed
    ax = V.noise_spectrum(wind_speed=5.0, shipping=0.5)
    ax.figure.savefig(out / "ambient_noise.png", dpi=args.dpi)
    plt.close(ax.figure)
    spec = lambda fr: ambient.ambient_spectrum_db(fr, 5.0, 0.5)   # noqa: E731
    fc, lv = ambient.decidecade_levels_db(spec, 100.0, 10.0e3)
    print("decidecade band levels (dB re 1 uPa^2), wind 5 m/s, shipping 0.5: " + ", ".join(f"{a:.0f} Hz {b:.1f}" for a, b in zip(fc[::5], lv[::5])))
    print(f"wrote {', '.join(sorted(p.name for p in out.glob('*.png')))} to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
