#!/usr/bin/env python3
"""The SAS image of a shipped scene with the point seabed against the convolution seabed (sonar-lnnh).

    tools/conv_bed_image_check.py --scene sas_minsas_survey --backend cuda --leg-pings 80 --json out.json
    tools/conv_bed_image_check.py --scene sas_minsas_mesh_shipwreck --backend cuda

Simulates the scene twice (first leg, `--leg-pings` pings; receiver noise and ADC off; the scene's own seed), once
with every `type: seafloor` item as shipped (`synthesis: points`, the reference) and once with `synthesis:
convolution`, forms each image as the gallery does (tools/gallery.py `run_sas_survey`: Hamming pulse compression,
linear interpolation, 1.6 beamwidths, directivity weighting; `--pixel` m pixels over the bed's extent or `--box`)
and prints, per bed and between them (the quantities of docs/tasks/SAS_IMAGE_QUALITY.md section 14.2's table):
  - bare-bed intensity std / mean (exponential speckle: 1.0), amplitude std / mean (Rayleigh: 0.52), median over mean;
  - the speckle grain: half-width at half maximum of the amplitude autocorrelation along x and y (cm);
  - each labelled object's mean power over the bare-bed mean (dB); the shadow: the darkest 10 % of the bare-bed
    mask's 0.5 m cells over the bare-bed mean (dB);
  - the raw records' difference energy over all pings (dB, before recon.prepare); the bed mean, convolution over point (dB); the complex image correlation; the difference energy over the point
    image's energy (dB); the simulation wall time of each.
`--static` compares `synthesis.static_scatterers: points` against `convolution` (sonar-lnnh, opt-in) with the
beds as the scenario has them. Bare bed: pixels the beams reached that lie more than `--clear` m from every scatterer of a non-seafloor item.
Wall time on a GPU: the survey's point bed is about 14 s a ping on an A10G.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))


def _db(x):
    return float(10.0 * np.log10(x))


def grain_cm(amp, pixel):
    """Half-width at half maximum of the mean-removed amplitude's autocorrelation along each axis (cm)."""
    a = amp - amp.mean()
    f = np.fft.fft2(a, s=(2 * a.shape[0], 2 * a.shape[1]))
    ac = np.real(np.fft.ifft2(np.abs(f) ** 2))
    ac /= ac[0, 0]
    out = []
    for line in (ac[:, 0], ac[0, :]):
        k = int(np.argmax(line[: len(line) // 2] < 0.5))
        lo, hi = line[k - 1], line[k]
        out.append(100.0 * pixel * ((k - 1) + (lo - 0.5) / (lo - hi)) if k > 0 else float("nan"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True)
    ap.add_argument("--backend", choices=("host", "cuda"), default="cuda")
    ap.add_argument("--leg-pings", type=int, default=None, help="pings of the first leg (default: all of it)")
    ap.add_argument("--pixel", type=float, default=None,
                    help="pixel (m); default 2 cm, or 1/200 of the bed's smaller side when that is less (rail_objects)")
    ap.add_argument("--box", default=None, help="x0,x1,y0,y1 of the image (m); default: the seafloor items' extent")
    ap.add_argument("--clear", type=float, default=None,
                    help="bare bed: this far from every non-seafloor scatterer (m); default 1 m, or a tenth of the bed's "
                         "smaller side when that is less")
    ap.add_argument("--static", action="store_true",
                    help="compare synthesis.static_scatterers points against convolution instead (the beds as the scenario "
                         "has them: the SAS default)")
    ap.add_argument("--fov-factor", type=float, default=1.6, help="beamwidths of aperture a pixel takes (gallery: 1.6)")
    ap.add_argument("--density-scale", type=float, default=1.0, help="multiply the seafloor densities (a quick look)")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    from scipy.spatial import cKDTree

    from gpusonar import _gpusonar as core
    from gpusonar import recon
    from gpusonar.config import load_scenario_config
    from gpusonar.sim import run_scenario

    base = copy.deepcopy(load_scenario_config(args.scene, None, expand=False))
    legs = (base.get("platform") or {}).get("legs")
    if legs:
        leg = dict(legs[0])
        if args.leg_pings:
            leg["pings"] = int(args.leg_pings)
        base["platform"]["legs"] = [leg]
    elif args.leg_pings:
        base.setdefault("pings", {})["count"] = int(args.leg_pings)
    rcv = dict(base.get("receiver") or {})
    rcv.pop("ambient_noise", None)
    rcv["adc"] = False
    base["receiver"] = rcv
    beds = [it for it in base["scene"] if it.get("type") == "seafloor"]
    if not beds:
        raise SystemExit(f"{args.scene}: no seafloor item")
    if args.box:
        x0, x1, y0, y1 = (float(v) for v in args.box.split(","))
    else:
        x0, x1 = min(b["x_range"][0] for b in beds), max(b["x_range"][1] for b in beds)
        y0, y1 = min(b["y_range"][0] for b in beds), max(b["y_range"][1] for b in beds)
    side = min(x1 - x0, y1 - y0)
    if args.pixel is None:
        args.pixel = min(0.02, side / 200.0)
    if args.clear is None:
        args.clear = min(1.0, side / 10.0)
    z = float(beds[0].get("depth", 0.0))                                  # the image on the (first) bed's plane
    for it in beds:
        it["density"] = float(it["density"]) * args.density_scale
    backend = core.Backend.Cuda if args.backend == "cuda" else core.Backend.Host
    x = np.arange(x0, x1, args.pixel)
    y = np.arange(y0, y1, args.pixel)
    X, Y = np.meshgrid(x, y, indexing="ij")
    grid = np.stack([X, Y, np.full_like(X, z)], axis=-1)
    images, walls, scenes, n_pings, recs = {}, {}, {}, 0, {}
    for method in ("points", "convolution"):
        cfg = copy.deepcopy(base)
        if args.static:
            cfg.setdefault("synthesis", {})["static_scatterers"] = method
        else:
            for it in cfg["scene"]:
                if it.get("type") == "seafloor":
                    it["synthesis"] = method
        t = time.perf_counter()
        res = run_scenario(cfg, backend=backend)
        walls[method] = time.perf_counter() - t
        recs[method] = [np.array(r.samples.array) for r in res.records]
        recon.prepare(res.records, window="hamming", backend=backend)
        images[method] = np.asarray(recon.sas_image(res.records, grid, interp="linear", fov_factor=args.fov_factor, directivity_weight=True,
                                                    replica_window="hamming", backend=backend))
        scenes[method] = res.scene
        n_pings = len(res.records)
        print(f"{args.scene} {method}: {len(res.records)} pings simulated in {walls[method]:.1f} s ({args.backend})", flush=True)
    a, b = images["points"], images["convolution"]
    covered = (np.abs(a) > 0) & (np.abs(b) > 0)
    # Bare bed: far from every scatterer of the point list that is not a seafloor item (the convolution run's list).
    sc = scenes["convolution"]
    others = sc.positions[:, :2] if len(sc) else np.zeros((0, 2))
    bare = covered.copy()
    if len(others):
        d, _ = cKDTree(others).query(np.column_stack([X.ravel(), Y.ravel()]), k=1)
        bare &= d.reshape(X.shape) > args.clear
    out = {"scene": args.scene, "backend": args.backend, "pings": n_pings,
           "pixel_m": args.pixel, "box": [x0, x1, y0, y1], "bare_pixels": int(bare.sum()), "wall_s": walls, "beds": {}}
    if bare.sum() < 100:
        raise SystemExit("too few bare-bed pixels; pass --box or a smaller --clear")
    # The largest bare rectangle row band for the grain: the bounding box of the bare pixels' middle half.
    ii, jj = np.nonzero(bare)
    i0, i1 = np.percentile(ii, [25, 75]).astype(int)
    j0, j1 = np.percentile(jj, [25, 75]).astype(int)
    for method, im in images.items():
        p = np.abs(im) ** 2
        amp = np.abs(im)
        pb, ab = p[bare], amp[bare]
        mean = float(pb.mean())
        cells = []
        n_cell = max(int(round(min(0.5, side / 8.0) / args.pixel)), 1)   # 0.5 m cells, smaller on a small bed
        for i in range(0, p.shape[0] - n_cell + 1, n_cell):
            for j in range(0, p.shape[1] - n_cell + 1, n_cell):
                m = bare[i:i + n_cell, j:j + n_cell]
                if m.mean() > 0.9:
                    cells.append(float(p[i:i + n_cell, j:j + n_cell][m].mean()))
        cells = np.sort(np.asarray(cells))
        sub = np.where(bare[i0:i1, j0:j1], amp[i0:i1, j0:j1], ab.mean())   # objects and shadows out of the grain
        g = grain_cm(sub, args.pixel) if min(sub.shape) > 8 else [float("nan")] * 2
        objs = {}
        for label, mask in sc.label_masks().items():
            pts = sc.positions[mask]
            ix = np.rint((pts[:, 0] - x[0]) / args.pixel).astype(int)
            iy = np.rint((pts[:, 1] - y[0]) / args.pixel).astype(int)
            ok = (ix >= 0) & (ix < len(x)) & (iy >= 0) & (iy < len(y))
            if ok.sum() >= 3:
                ok[ok] &= covered[ix[ok], iy[ok]]                      # pixels no beam of the run reached: no level
                objs[label] = _db(float(p[ix[ok], iy[ok]].mean()) / mean) if ok.sum() >= 3 else None
        out["beds"][method] = {
            "intensity_std_over_mean": float(pb.std() / mean), "amplitude_std_over_mean": float(ab.std() / ab.mean()),
            "median_over_mean_db": _db(float(np.median(pb)) / mean),
            "grain_hwhm_cm_x_y": g,
            "darkest_10pct_cells_over_mean_db": _db(float(cells[: max(len(cells) // 10, 1)].mean()) / mean) if len(cells) else None,
            "objects_over_bed_mean_db": objs, "bed_mean": mean}
    va, vb = a[covered].astype(np.complex128), b[covered].astype(np.complex128)
    num = sum(float(np.sum(np.abs(a_.astype(complex) - b_.astype(complex)) ** 2)) for a_, b_ in zip(recs["points"], recs["convolution"]))
    den = sum(float(np.sum(np.abs(a_.astype(complex)) ** 2)) for a_ in recs["points"])
    out["record_difference_energy_db"] = _db(num / den) if num > 0 else float("-inf")
    out["bed_mean_conv_over_point_db"] = _db(out["beds"]["convolution"]["bed_mean"] / out["beds"]["points"]["bed_mean"])
    out["complex_correlation"] = float(np.abs(np.vdot(va, vb)) / np.sqrt(np.vdot(va, va).real * np.vdot(vb, vb).real))
    out["difference_energy_db"] = _db(float(np.sum(np.abs(va - vb) ** 2) / np.sum(np.abs(va) ** 2)))
    for method in ("points", "convolution"):
        r = out["beds"][method]
        print(f"IMAGECHECK {args.scene} {method}: intensity std/mean {r['intensity_std_over_mean']:.3f}, amplitude std/mean "
              f"{r['amplitude_std_over_mean']:.3f}, median/mean {r['median_over_mean_db']:.2f} dB, grain x/y "
              f"{r['grain_hwhm_cm_x_y'][0]:.2f}/{r['grain_hwhm_cm_x_y'][1]:.2f} cm, darkest 10 % cells "
              + (f"{r['darkest_10pct_cells_over_mean_db']:.2f} dB" if r['darkest_10pct_cells_over_mean_db'] is not None else "none")
              + "; objects " + ", ".join(f"{k} {v:+.2f}" if v is not None else f"{k} not covered"
                                   for k, v in r["objects_over_bed_mean_db"].items()))
    print(f"IMAGECHECK {args.scene}: records (raw, all pings) difference energy {out['record_difference_energy_db']:.1f} dB")
    print(f"IMAGECHECK {args.scene}: bed mean conv/point {out['bed_mean_conv_over_point_db']:+.3f} dB, complex correlation "
          f"{out['complex_correlation']:.7f}, difference energy {out['difference_energy_db']:.1f} dB, wall point "
          f"{walls['points']:.1f} s, convolution {walls['convolution']:.1f} s, bare pixels {out['bare_pixels']}")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
