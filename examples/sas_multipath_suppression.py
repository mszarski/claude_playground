#!/usr/bin/env python3
"""Runnable SAS & 2-row InSAS surface/seabed multipath suppression demonstration (D-368 / sonar-ya2c).

Simulates a compact 28-ping shallow-water stripmap SAS pass (sonar at 10 m depth, medium-sand
seabed at 25 m depth, sea surface at 0 m, proud/mid-water point targets 1 m and 3 m above the
bed over a Lambert seafloor) in both 1-row (`sas_auv`) and 2-row interferometric (`stacked_lines`,
vertical baseline B = 15 mm = 2 lambda) configurations, and prints before -> after ghost
suppression (dB), target-to-ghost ratio (dB), mainlobe -3 dB width, and image sharpness.
"""
from __future__ import annotations

import argparse
import copy
import warnings

import numpy as np

import gpusonar as gs
from gpusonar import recon
from gpusonar.config import load_scenario_config
from gpusonar.metrics import width_at_level
from gpusonar.sim import run_scenario

HOST = gs.core.Backend.Host


def sharpness(power: np.ndarray) -> float:
    p = np.asarray(power, dtype=np.float64)
    return float((p**2).sum() / (p.sum() ** 2 + 1e-300) * p.size)


def peak_at(power: np.ndarray, x: np.ndarray, y: np.ndarray, x0: float, y0: float,
            dx: float = 0.08, dy: float = 0.08) -> float:
    mx = np.abs(x - x0) <= dx
    my = np.abs(y - y0) <= dy
    return float(power[np.ix_(mx, my)].max())


def build_compact_multipath_configs() -> tuple[dict, dict, dict, dict]:
    """Return (1-row free, 1-row multipath, 2-row free, 2-row multipath) 30-ping scenario dicts."""
    base = load_scenario_config("sas_auv_multipath")
    c1_mp = copy.deepcopy(base)
    c1_mp["pings"] = {"count": 30, "interval": 0.2}
    c1_mp["scene"] = [
        {"type": "seafloor", "label": "seabed", "x_range": [0.0, 9.5], "y_range": [36.0, 49.0],
         "density": 1.0, "lambert_mu_db": -27.0, "depth": 25.0, "slope": [0.0, 0.0]},
        {"type": "points", "label": "point_1m", "positions": [[4.3, 38.0, 24.0]], "target_strength_db": 0.0},
        {"type": "points", "label": "point_3m", "positions": [[5.0, 43.0, 22.0]], "target_strength_db": 0.0},
    ]
    c1_fr = copy.deepcopy(c1_mp)
    c1_fr["fidelity"] = "free_field"

    c2_mp = copy.deepcopy(c1_mp)
    c2_mp["sonar_overrides"] = copy.deepcopy(c1_mp["sonar_overrides"])
    c2_mp["sonar_overrides"]["array"] = {
        "layout": "stacked_lines",
        "count": 16,
        "pitch": 0.04,
        "axis": [1, 0, 0],
        "boresight": [0, 0.9396926, 0.3420201],
        "element_width": 0.04,
        "element_height": 0.03,
        "rows": [{"up": 0.0075}, {"up": -0.0075}],
    }
    c2_fr = copy.deepcopy(c2_mp)
    c2_fr["fidelity"] = "free_field"
    return c1_fr, c1_mp, c2_fr, c2_mp


def main(out_png: str | None = None) -> dict:
    c1_fr, c1_mp, c2_fr, c2_mp = build_compact_multipath_configs()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r1_fr = run_scenario(c1_fr, backend=HOST).records
        r1_mp = run_scenario(c1_mp, backend=HOST).records
        r2_fr = run_scenario(c2_fr, backend=HOST).records
        r2_mp = run_scenario(c2_mp, backend=HOST).records

    x = np.arange(3.9, 5.4, 0.025)
    y = np.arange(37.0, 48.2, 0.025)
    X, Y = np.meshgrid(x, y, indexing="ij")
    pts = np.stack([X, Y, np.full_like(X, 25.0)], axis=-1)

    # Exact ground-range positions on z = 25 m plane for point_3m at (5.0, 43.0, 22.0), sonar z = 10 m (H = 15 m):
    rho_d = float(np.hypot(43.0, 12.0))
    rho_b = float(np.hypot(43.0, 18.0))
    rho_s = float(np.hypot(43.0, 32.0))
    y_direct = float(np.sqrt(rho_d**2 - 15.0**2))
    y_mixed = float(np.sqrt((0.5 * (rho_d + rho_b)) ** 2 - 15.0**2))
    y_both = float(np.sqrt(rho_b**2 - 15.0**2))
    y_surf = float(np.sqrt((0.5 * (rho_d + rho_s)) ** 2 - 15.0**2))

    # 1-row evaluation (`subaperture` selected by `"auto"`)
    p1_fr = np.abs(recon.sas_image(r1_fr, pts, interp="linear", backend=HOST)) ** 2
    g1_mp = recon.sas_multipath_gate(r1_mp, pts, interp="linear", backend=HOST, multipath_suppression="auto")
    p1_off, p1_on = np.abs(g1_mp.raw_image) ** 2, np.abs(g1_mp.image) ** 2

    # 2-row InSAS evaluation (`combined` = `insas_gate` + `subaperture` selected by `"auto"`)
    p2_fr = np.abs(recon.sas_image(r2_fr, pts, interp="linear", backend=HOST)) ** 2
    g2_mp = recon.sas_multipath_gate(r2_mp, pts, interp="linear", backend=HOST, multipath_suppression="auto")
    p2_off, p2_on = np.abs(g2_mp.raw_image) ** 2, np.abs(g2_mp.image) ** 2

    # Fine 1 mm along-track -3 dB width check on point_3m direct echo
    xf = 5.0 + np.arange(-0.20, 0.2005, 0.001)
    pts_cut = np.column_stack([xf, np.full_like(xf, y_direct), np.full_like(xf, 25.0)])[:, None, :]
    w3_off = width_at_level(xf, np.abs(recon.sas_image(r2_mp, pts_cut, cull_block=0, backend=HOST)[:, 0]), -3.0)
    w3_on = width_at_level(xf, np.abs(recon.sas_image(r2_mp, pts_cut, cull_block=0, backend=HOST,
                                                      multipath_suppression="auto")[:, 0]), -3.0)

    d1_off, d1_on = peak_at(p1_off, x, y, 5.0, y_direct), peak_at(p1_on, x, y, 5.0, y_direct)
    s1_off, s1_on = peak_at(p1_off, x, y, 5.0, y_surf), peak_at(p1_on, x, y, 5.0, y_surf)

    d2_off, d2_on = peak_at(p2_off, x, y, 5.0, y_direct), peak_at(p2_on, x, y, 5.0, y_direct)
    m2_off, m2_on = peak_at(p2_off, x, y, 5.0, y_mixed), peak_at(p2_on, x, y, 5.0, y_mixed)
    b2_off, b2_on = peak_at(p2_off, x, y, 5.0, y_both), peak_at(p2_on, x, y, 5.0, y_both)
    s2_off, s2_on = peak_at(p2_off, x, y, 5.0, y_surf), peak_at(p2_on, x, y, 5.0, y_surf)

    ix3 = int(np.argmin(np.abs(x - 5.0)))
    iy3 = int(np.argmin(np.abs(y - y_direct)))
    h_meas = float(g2_mp.interferometric_height_m[ix3, iy3])

    summary = {
        "1row_sharpness_free": sharpness(p1_fr),
        "1row_sharpness_before": sharpness(p1_off),
        "1row_sharpness_after": sharpness(p1_on),
        "1row_direct_delta_db": float(10.0 * np.log10(d1_on / d1_off)),
        "1row_surface_ghost_delta_db": float(10.0 * np.log10(s1_on / s1_off)),
        "2row_sharpness_free": sharpness(p2_fr),
        "2row_sharpness_before": sharpness(p2_off),
        "2row_sharpness_after": sharpness(p2_on),
        "2row_measured_height_m": h_meas,
        "2row_direct_delta_db": float(10.0 * np.log10(d2_on / d2_off)),
        "2row_bed_mixed_delta_db": float(10.0 * np.log10(m2_on / m2_off)),
        "2row_bed_both_delta_db": float(10.0 * np.log10(b2_on / b2_off)),
        "2row_surface_ghost_delta_db": float(10.0 * np.log10(s2_on / s2_off)),
        "along_track_3db_mm_before": float(w3_off * 1e3),
        "along_track_3db_mm_after": float(w3_on * 1e3),
    }

    print("=== SAS Multipath Suppression Summary (point_3m, 3.0 m above medium-sand bed) ===")
    print(f"1-Row SAS (`subaperture`): sharpness {summary['1row_sharpness_before']:.1f} -> {summary['1row_sharpness_after']:.1f} "
          f"(free-field {summary['1row_sharpness_free']:.1f})")
    print(f"  direct peak: {summary['1row_direct_delta_db']:+.2f} dB | surface-mixed ghost: {summary['1row_surface_ghost_delta_db']:+.2f} dB")
    print(f"2-Row InSAS (`auto` = `insas_gate` + `subaperture`): sharpness {summary['2row_sharpness_before']:.1f} -> "
          f"{summary['2row_sharpness_after']:.1f} (free-field {summary['2row_sharpness_free']:.1f})")
    print(f"  interferometric height at direct echo: {h_meas:+.2f} m (truth +3.00 m)")
    print(f"  direct peak: {summary['2row_direct_delta_db']:+.2f} dB | bed-mixed ghost: {summary['2row_bed_mixed_delta_db']:+.2f} dB | "
          f"bed-both ghost: {summary['2row_bed_both_delta_db']:+.2f} dB | surface-mixed ghost: {summary['2row_surface_ghost_delta_db']:+.2f} dB")
    print(f"  along-track -3 dB width: {summary['along_track_3db_mm_before']:.2f} mm -> {summary['along_track_3db_mm_after']:.2f} mm (D/2 = 20.00 mm)")

    if out_png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ref = float(np.median(p2_fr))
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5), sharey=True, constrained_layout=True)
        for ax, im, title in [
            (axes[0], p2_fr, f"Free-field twin (sharpness {summary['2row_sharpness_free']:.0f})"),
            (axes[1], p2_off, f"Multipath off (sharpness {summary['2row_sharpness_before']:.0f})"),
            (axes[2], p2_on, f"Multipath 'auto' (sharpness {summary['2row_sharpness_after']:.0f})"),
        ]:
            db = 10.0 * np.log10(np.maximum(im, 1e-30) / max(ref, 1e-30))
            m = ax.imshow(db, origin="upper", extent=[y[0], y[-1], x[-1], x[0]], cmap="inferno",
                          vmin=-10.0, vmax=65.0, aspect="auto")
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("Ground range y (m)")
        axes[0].set_ylabel("Along-track x (m)")
        fig.colorbar(m, ax=axes, label="dB re free-field median seabed", shrink=0.88)
        fig.savefig(out_png, dpi=140)
        plt.close(fig)

    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None, help="Optional output PNG comparison path")
    main(ap.parse_args().out)
